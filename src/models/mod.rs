//! Supported models. To add one: write `src/models/<name>.rs` exporting `pub const ENTRY: Entry`,
//! implement [`Engine`], and add it to [`MODELS`] below. Everything else (GGUF parsing, split
//! shards, HTTP/disk sources, the weight pipe, kernels, KV stores, attention) is shared.
use crate::gguf::{Gguf, Pipe, R, Source};
use crate::quant::{Acts, dequant_row, matmul};
use std::time::Duration;

pub mod deepseek41;
pub mod gemma4;
pub mod kimi_k31;
pub mod kv;
pub mod mistral5;
pub mod muse_glimmer;
pub mod qwen4;

pub use kv::{KvStore, KvType, kv_store};

/// Registry: matched against `general.architecture` in the GGUF.
pub const MODELS: &[Entry] = &[gemma4::ENTRY, deepseek41::ENTRY, kimi_k31::ENTRY, muse_glimmer::ENTRY, qwen4::ENTRY, mistral5::ENTRY];

pub struct Opts {
    pub mem: usize,
    pub threads: usize,
    pub conns: usize,
    /// Keep per-layer state (KV caches, recurrent state) in files here instead of RAM.
    pub state: Option<String>,
    /// How cached K/V rows are stored (f16 by default).
    pub kv: KvType,
}

/// One chat message, as the OpenAI API (and every chat template) sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Msg {
    /// `system`, `user` or `assistant`.
    pub role: String,
    pub content: String,
}

impl Msg {
    pub fn new(role: &str, content: &str) -> Msg {
        Msg { role: role.into(), content: content.into() }
    }
}

#[derive(Default)]
pub struct Stats {
    pub waited: Duration,
    pub experts: u64,
    pub resident: usize,
}

pub trait Engine {
    /// Run `toks` through every layer; logits for the last token if asked.
    fn pass(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>>;
    /// Tokens already run through the model (the next token gets this absolute position).
    fn pos(&self) -> usize;
    /// Forget the whole context: caches and recurrent state go back to the freshly loaded model.
    fn reset(&mut self) -> R<()>;
    /// Tokens one pass may carry under the memory budget.
    fn block(&self) -> usize;
    fn stats(&self) -> Stats;
    /// Validate that every tensor the model needs exists; describe the per-token cost. Fetches no weights.
    fn check(&self) -> R<String>;
}

pub type Load = for<'a> fn(&'a dyn Source, &'a Gguf, Opts) -> R<Box<dyn Engine + 'a>>;

pub struct Entry {
    pub arch: &'static str,
    pub about: &'static str,
    /// Render a conversation in the model's chat template, ending where the assistant starts talking.
    pub chat: fn(&[Msg]) -> String,
    /// End-of-turn token ids (used when no tokenizer is loaded).
    pub eos: &'static [u32],
    pub load: Load,
}

pub fn find(arch: &str) -> Option<&'static Entry> {
    MODELS.iter().find(|e| e.arch == arch)
}

pub fn arch(g: &Gguf) -> String {
    match g.kv.get("general.architecture") {
        Some(crate::gguf::V::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------- shared math

pub fn rms(x: &mut [f32], dim: usize, w: Option<&[f32]>, eps: f32) {
    for r in x.chunks_exact_mut(dim) {
        let s = (r.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps).sqrt().recip();
        match w {
            Some(w) => r.iter_mut().zip(w).for_each(|(v, w)| *v *= s * w),
            None => r.iter_mut().for_each(|v| *v *= s),
        }
    }
}

pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// Rotate the (i, i + n/2) pairs of `x` by `pos * inv[i]` (NeoX / split-half layout).
pub fn rope(x: &mut [f32], pos: usize, inv: &[f32]) {
    let h = inv.len();
    for (i, f) in inv.iter().enumerate() {
        let (s, c) = (pos as f32 * f).sin_cos();
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * c - b * s;
        x[i + h] = b * c + a * s;
    }
}

/// Multiply `a` by weight tensor `name` as it streams through `pipe`; result is `[a.b][rows]`.
pub fn mm(g: &Gguf, threads: usize, pipe: &mut Pipe, name: &str, a: &Acts, rows: usize) -> R<Vec<f32>> {
    let ty = g.t(name.split('@').next().unwrap())?.ty;
    let mut out = vec![0f32; a.b * rows];
    if a.b == 0 {
        pipe.each(name, |_, _, _| {})?; // still consume the job so the pipe stays in step
        return Ok(out);
    }
    pipe.each(name, |r0, n, data| matmul(ty, data, n, a, threads, &mut out, rows, r0))?;
    Ok(out)
}

/// Grouped matmul: weight rows are `accs.len()` consecutive blocks, block `g` multiplies `accs[g]`
/// (every group has its own input vectors). Result is `[b][groups * rows_per_group]`.
pub fn mm_groups(g: &Gguf, threads: usize, pipe: &mut Pipe, name: &str, accs: &[Acts]) -> R<Vec<f32>> {
    let t = g.t(name)?;
    let (ty, rb, total) = (t.ty, t.row_bytes(), t.rows());
    let (ng, b) = (accs.len(), accs[0].b);
    let per = total / ng;
    let mut y = vec![0f32; b * total];
    pipe.each(name, |r0, n, data| {
        let mut r = 0;
        while r < n {
            let grp = (r0 + r) / per;
            let end = ((grp + 1) * per - r0).min(n);
            if b > 0 {
                matmul(ty, &data[r * rb..end * rb], end - r, &accs[grp], threads, &mut y, total, r0 + r);
            }
            r = end;
        }
    })?;
    Ok(y)
}

/// A small F32 tensor streamed through the pipe and returned as-is (e.g. convolution kernels).
pub fn raw_f32(pipe: &mut Pipe, name: &str) -> R<Vec<f32>> {
    let mut v = vec![];
    pipe.each(name, |_, _, d| v.extend(d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))))?;
    Ok(v)
}

/// A small tensor of any weight type streamed through the pipe and returned dequantized.
pub fn dense(g: &Gguf, pipe: &mut Pipe, name: &str) -> R<Vec<f32>> {
    let t = g.t(name)?;
    let (ty, rb, ne0) = (t.ty, t.row_bytes(), t.dims[0] as usize);
    let mut v = vec![0f32; t.rows() * ne0];
    pipe.each(name, |r0, n, data| {
        for i in 0..n {
            dequant_row(ty, &data[i * rb..(i + 1) * rb], &mut v[(r0 + i) * ne0..(r0 + i + 1) * ne0]);
        }
    })?;
    Ok(v)
}

/// One delta-rule update of a linear-attention head's state `m` (one row of `k.len()` floats per
/// value dim): decay it, then learn the value `v` under the key `k` at rate `beta`.
pub fn delta_step(m: &mut [f32], decay: f32, k: &[f32], v: &[f32], beta: f32) {
    for (row, v) in m.chunks_exact_mut(k.len()).zip(v) {
        row.iter_mut().for_each(|x| *x *= decay);
        let d = (v - dot(row, k)) * beta;
        row.iter_mut().zip(k).for_each(|(x, k)| *x += d * k);
    }
}

/// Unit-length `x` (llama.cpp's `build_gdn_l2_norm`: the epsilon sits inside the square root).
pub fn l2_unit(x: &mut [f32], eps: f32) {
    let s = (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt().recip();
    x.iter_mut().for_each(|v| *v *= s);
}

/// Causal depthwise conv over `[history | inputs]` of `width` channels (`w` is `[width][kernel]`),
/// then SiLU. `hist` holds the last `kernel - 1` input rows and is moved past `x`.
pub fn causal_conv_silu(hist: &mut Vec<f32>, x: &[f32], w: &[f32], width: usize) -> Vec<f32> {
    let kern = w.len() / width;
    let mut full = std::mem::take(hist);
    full.extend_from_slice(x);
    let mut out = vec![0f32; x.len()];
    for (t, row) in out.chunks_exact_mut(width).enumerate() {
        for (ch, o) in row.iter_mut().enumerate() {
            let y: f32 = (0..kern).map(|j| w[ch * kern + j] * full[(t + j) * width + ch]).sum();
            *o = y * sigmoid(y);
        }
    }
    *hist = full.split_off(x.len());
    out
}

/// Run `f(head, state, out)` for every head of equally sized `state` and `out` chunks, the heads
/// spread over `threads`.
pub fn par_heads(state: &mut [f32], per_state: usize, out: &mut [f32], per_out: usize, threads: usize, f: impl Fn(usize, &mut [f32], &mut [f32]) + Sync) {
    let per = (state.len() / per_state).div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (ci, (st, o)) in state.chunks_mut(per * per_state).zip(out.chunks_mut(per * per_out)).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, (st, o)) in st.chunks_mut(per_state).zip(o.chunks_mut(per_out)).enumerate() {
                    f(ci * per + i, st, o);
                }
            });
        }
    });
}

/// The persistent state of one linear-attention layer: a causal conv's history and the per-head
/// delta-rule matrices. With a state file it is resident only while its layer runs; a file left
/// over from an earlier run is never read.
#[derive(Default)]
pub struct Recurrent {
    pub conv: Vec<f32>,
    pub s: Vec<f32>,
    saved: bool,
}

impl Recurrent {
    /// Make `conv` / `s` hold the state: zeros at the start of a context.
    pub fn load(&mut self, path: Option<&str>, conv: usize, s: usize) -> R<()> {
        if !self.s.is_empty() {
            return Ok(());
        }
        match path {
            Some(path) if self.saved => {
                let raw = std::fs::read(path)?;
                if raw.len() != (conv + s) * 4 {
                    return Err(format!("{path}: recurrent state has the wrong size").into());
                }
                self.conv = raw[..conv * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                self.s = raw[conv * 4..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            }
            _ => (self.conv, self.s) = (vec![0.0; conv], vec![0.0; s]),
        }
        Ok(())
    }

    /// With a state file, write the state out and drop it.
    pub fn save(&mut self, path: Option<&str>) -> R<()> {
        if let Some(path) = path {
            if let Some(dir) = std::path::Path::new(path).parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(path, self.conv.iter().chain(&self.s).flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            (self.conv, self.s, self.saved) = (vec![], vec![], true);
        }
        Ok(())
    }
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Rotate adjacent pairs (x[2i], x[2i+1]) of `x` by `pos * inv[i]`; `back` undoes the rotation.
pub fn rope_pairs(x: &mut [f32], pos: usize, inv: &[f32], back: bool) {
    for (i, f) in inv.iter().enumerate() {
        let (mut s, c) = (pos as f32 * f).sin_cos();
        if back {
            s = -s;
        }
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}

// ---------------------------------------------------------------- flash-style attention

/// Which cached positions a query attends to.
pub enum Sel<'a> {
    /// Absolute positions `lo..=hi`.
    Range(usize, usize),
    /// An explicit list (sparse / indexer-selected attention).
    List(&'a [usize]),
}

pub struct Attn<'a> {
    pub nh: usize,
    pub nkv: usize,
    /// K head dim and V head dim (they differ for absorbed MLA).
    pub hk: usize,
    pub hv: usize,
    pub scale: f32,
    /// Per-head attention-sink logits: extra softmax mass that carries no value.
    pub sinks: Option<&'a [f32]>,
    /// Rows read from the store at a time.
    pub block: usize,
    /// Threads the blocks of one query may be spread over (1 = serial; results are bit-identical).
    pub threads: usize,
}

/// Dot product with eight independent accumulators: a plain `.sum()` is one serial dependency
/// chain that the compiler may not reorder, this form turns into SIMD multiply-adds.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// Queries with less work than this (positions x heads x head dims) are not worth waking threads for.
const PAR_WORK: usize = 1 << 18;

/// Exact softmax attention for one query (`q` is `[nh][hk]`, `out` is `[nh][hv]`), computed
/// FlashAttention-style: K/V stream through in blocks while a running max, sum and weighted
/// value accumulator are updated, so no score vector is ever materialised and the cache can live
/// on disk. Heads share K/V rows in groups of `nh / nkv`.
pub fn attend(st: &dyn KvStore, a: &Attn, q: &[f32], sel: &Sel, out: &mut [f32]) -> R<()> {
    attend_parts(&[(st, sel)], a, q, out)
}

/// Softmax state of every head over some set of rows: running max, sum of exponentials, and the
/// weighted value sum (relative to the max). Partials over disjoint rows combine exactly.
struct Partial {
    m: Vec<f32>,
    z: Vec<f32>,
    o: Vec<f32>,
}

/// Fold `n` cached rows (`kb`, `vb`) into one head's running softmax state `(m, z, o)`.
#[allow(clippy::too_many_arguments)]
fn head_block(a: &Attn, qh: &[f32], kb: &[f32], vb: &[f32], n: usize, kvh: usize, m: &mut f32, z: &mut f32, o: &mut [f32], sc: &mut Vec<f32>) {
    let (hk, hv) = (a.hk, a.hv);
    sc.clear();
    let mut bm = *m;
    for j in 0..n {
        let s = a.scale * dot(qh, &kb[j * a.nkv * hk + kvh * hk..][..hk]);
        bm = bm.max(s);
        sc.push(s);
    }
    let corr = (*m - bm).exp();
    o.iter_mut().for_each(|x| *x *= corr);
    *z *= corr;
    for (j, s) in sc.iter().enumerate() {
        let p = (s - bm).exp();
        *z += p;
        let v = &vb[j * a.nkv * hv + kvh * hv..][..hv];
        o.iter_mut().zip(v).for_each(|(o, v)| *o += p * v);
    }
    *m = bm;
}

/// Read the runs of consecutive rows (one store read each) and attend to them from scratch.
fn partial(st: &dyn KvStore, runs: &[(usize, usize)], a: &Attn, q: &[f32], buf: &mut (Vec<f32>, Vec<f32>, Vec<f32>)) -> R<Partial> {
    let (kb, vb, sc) = buf;
    kb.clear();
    vb.clear();
    for &(p, n) in runs {
        st.read(p, n, kb, vb)?;
    }
    let n: usize = runs.iter().map(|r| r.1).sum();
    let (nh, hk, hv) = (a.nh, a.hk, a.hv);
    let mut p = Partial { m: vec![f32::NEG_INFINITY; nh], z: vec![0.0; nh], o: vec![0.0; nh * hv] };
    for h in 0..nh {
        head_block(a, &q[h * hk..(h + 1) * hk], kb, vb, n, h / (nh / a.nkv), &mut p.m[h], &mut p.z[h], &mut p.o[h * hv..(h + 1) * hv], sc);
    }
    Ok(p)
}

/// `acc += p`, rescaling both to their common maximum.
fn merge(acc: &mut Partial, p: &Partial, hv: usize) {
    for h in 0..acc.m.len() {
        if p.m[h] == f32::NEG_INFINITY {
            continue; // nothing attended
        }
        let o = &mut acc.o[h * hv..(h + 1) * hv];
        if acc.m[h] == f32::NEG_INFINITY {
            (acc.m[h], acc.z[h]) = (p.m[h], p.z[h]);
            o.copy_from_slice(&p.o[h * hv..(h + 1) * hv]);
            continue;
        }
        let mx = acc.m[h].max(p.m[h]);
        let (ca, cp) = ((acc.m[h] - mx).exp(), (p.m[h] - mx).exp());
        acc.z[h] = acc.z[h] * ca + p.z[h] * cp;
        o.iter_mut().zip(&p.o[h * hv..(h + 1) * hv]).for_each(|(x, y)| *x = *x * ca + y * cp);
        acc.m[h] = mx;
    }
}

/// Same, over several (store, selection) parts folded into one softmax, e.g. a sliding window of
/// raw rows plus a handful of selected compressed rows.
///
/// The cache is cut into blocks of `a.block` rows (a fixed partition, whatever the thread count).
/// Every block yields a [`Partial`]; the partials are merged in block order. With `a.threads > 1`
/// the blocks are read, decoded and attended by different threads (split-K, "flash-decoding"), so
/// long contexts scale with cores; the result is bit-identical to the serial run.
pub fn attend_parts(parts: &[(&dyn KvStore, &Sel)], a: &Attn, q: &[f32], out: &mut [f32]) -> R<()> {
    let (nh, hk, hv) = (a.nh, a.hk, a.hv);
    let block = a.block.max(1);
    // (store, runs of consecutive rows) per block; scattered rows are read one by one
    let mut tasks: Vec<(&dyn KvStore, Vec<(usize, usize)>)> = vec![];
    for (st, sel) in parts {
        match sel {
            Sel::Range(lo, hi) if lo <= hi => tasks.extend((*lo..=*hi).step_by(block).map(|s| (*st, vec![(s, block.min(hi - s + 1))]))),
            Sel::Range(..) => {}
            Sel::List(l) => {
                for chunk in l.chunks(block) {
                    let mut runs: Vec<(usize, usize)> = vec![];
                    for &p in chunk {
                        match runs.last_mut() {
                            Some(r) if p == r.0 + r.1 => r.1 += 1,
                            _ => runs.push((p, 1)),
                        }
                    }
                    tasks.push((*st, runs));
                }
            }
        }
    }
    // the sinks start the softmax off with some mass that carries no value
    let mut acc = Partial { m: vec![f32::NEG_INFINITY; nh], z: vec![0.0; nh], o: vec![0.0; nh * hv] };
    if let Some(s) = a.sinks {
        acc.m.copy_from_slice(&s[..nh]);
        acc.z.fill(1.0);
    }
    let rows: usize = tasks.iter().map(|t| t.1.iter().map(|r| r.1).sum::<usize>()).sum();
    let nt = if a.threads > 1 && tasks.len() > 1 && rows * nh * (hk + hv) >= PAR_WORK { a.threads.min(tasks.len()) } else { 1 };
    if nt == 1 {
        let mut buf = Default::default();
        for (st, runs) in &tasks {
            merge(&mut acc, &partial(*st, runs, a, q, &mut buf)?, hv);
        }
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut done: Vec<(usize, Result<Partial, String>)> = std::thread::scope(|s| {
            let workers: Vec<_> = (0..nt)
                .map(|_| {
                    s.spawn(|| {
                        let (mut buf, mut mine) = (Default::default(), vec![]);
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some((st, runs)) = tasks.get(i) else { break };
                            let r = partial(*st, runs, a, q, &mut buf).map_err(|e| e.to_string());
                            let failed = r.is_err();
                            mine.push((i, r));
                            if failed {
                                next.store(tasks.len(), std::sync::atomic::Ordering::Relaxed);
                                break;
                            }
                        }
                        mine
                    })
                })
                .collect();
            workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
        });
        done.sort_by_key(|d| d.0);
        for (_, p) in done {
            merge(&mut acc, &p?, hv);
        }
    }
    for h in 0..nh {
        let o = &mut out[h * hv..(h + 1) * hv];
        if acc.z[h] > 0.0 {
            o.iter_mut().zip(&acc.o[h * hv..(h + 1) * hv]).for_each(|(x, y)| *x = y / acc.z[h]);
        } else {
            o.fill(0.0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::kv::{DiskKv, RamKv};
    use super::*;

    fn fill(n: usize, seed: u32) -> Vec<f32> {
        (0..n).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 1000) as f32 / 500.0 - 1.0).collect()
    }

    /// Reference: materialise every score, softmax once.
    fn naive(a: &Attn, kr: &[f32], vr: &[f32], q: &[f32], pos: &[usize], base: usize) -> Vec<f32> {
        let grp = a.nh / a.nkv;
        let mut out = vec![0f32; a.nh * a.hv];
        for h in 0..a.nh {
            let kvh = h / grp;
            let mut s: Vec<f32> = pos.iter().map(|&p| a.scale * (0..a.hk).map(|d| q[h * a.hk + d] * kr[(p - base) * a.nkv * a.hk + kvh * a.hk + d]).sum::<f32>()).collect();
            let mut m = s.iter().fold(f32::MIN, |m, v| m.max(*v));
            if let Some(sk) = a.sinks {
                m = m.max(sk[h]);
            }
            s.iter_mut().for_each(|x| *x = (*x - m).exp());
            let z: f32 = s.iter().sum::<f32>() + a.sinks.map_or(0.0, |sk| (sk[h] - m).exp());
            for (j, &p) in pos.iter().enumerate() {
                for d in 0..a.hv {
                    out[h * a.hv + d] += s[j] / z * vr[(p - base) * a.nkv * a.hv + kvh * a.hv + d];
                }
            }
        }
        out
    }

    /// Compare against materialising every score, for all three KV types, RAM and disk.
    #[test]
    fn flash_attention_equals_naive_ram_and_disk() {
        let dir = std::env::temp_dir().join(format!("straw-kv-{}", std::process::id()));
        // GQA (4 heads over 2 kv heads), distinct K and V head dims (as in absorbed MLA), sinks
        for (ty, tol) in [(KvType::F32, 1e-5), (KvType::F16, 3e-3), (KvType::Q8, 3e-2)] {
            for (nh, nkv, hk, hv, sinks) in [(4, 2, 8, 6, false), (4, 2, 8, 6, true), (6, 1, 5, 5, true), (2, 2, 4, 4, false)] {
                let sk = fill(nh, 9);
                let a = Attn { nh, nkv, hk, hv, scale: 0.37, sinks: sinks.then_some(&sk[..]), block: 7, threads: 1 };
                let (kd, vd, n) = (nkv * hk, nkv * hv, 40);
                let (kr, vr) = (fill(n * kd, 1), fill(n * vd, 2));
                let mut ram = RamKv::new(ty, kd, vd);
                let mut disk = DiskKv::new(ty, &format!("{}/t{}{nh}{nkv}{sinks}.kv", dir.to_str().unwrap(), ty.name()), kd, vd).unwrap();
                for r in 0..n {
                    ram.push(&kr[r * kd..(r + 1) * kd], &vr[r * vd..(r + 1) * vd]).unwrap();
                    disk.push(&kr[r * kd..(r + 1) * kd], &vr[r * vd..(r + 1) * vd]).unwrap();
                }
                let q = fill(nh * hk, 5);
                let scattered = [3usize, 4, 5, 11, 12, 30, 39];
                for (sel, pos) in [(Sel::Range(0, n - 1), (0..n).collect::<Vec<_>>()), (Sel::Range(25, 39), (25..40).collect()), (Sel::List(&scattered), scattered.to_vec())] {
                    let want = naive(&a, &kr, &vr, &q, &pos, 0);
                    let (mut o1, mut o2) = (vec![0f32; nh * hv], vec![0f32; nh * hv]);
                    attend(&ram, &a, &q, &sel, &mut o1).unwrap();
                    attend(&disk, &a, &q, &sel, &mut o2).unwrap();
                    assert_eq!(o1, o2, "{ty:?}: disk and RAM stores must be bit-identical");
                    for (x, y) in o1.iter().zip(&want) {
                        assert!((x - y).abs() < tol, "{ty:?}: {x} vs {y}");
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The delta rule written out on `S[key][value]`: decay, error of the stored value, outer update.
    #[test]
    fn delta_step_matches_the_rule_written_out() {
        let (nk, nv) = (4, 3);
        let mut m = fill(nv * nk, 1); // row j holds column j of S
        let mut s: Vec<f32> = (0..nk * nv).map(|x| m[(x % nv) * nk + x / nv]).collect();
        let (k, v, decay, beta) = (fill(nk, 2), fill(nv, 3), 0.8f32, 0.6f32);
        s.iter_mut().for_each(|x| *x *= decay);
        let delta: Vec<f32> = (0..nv).map(|j| beta * (v[j] - (0..nk).map(|i| s[i * nv + j] * k[i]).sum::<f32>())).collect();
        for i in 0..nk {
            for j in 0..nv {
                s[i * nv + j] += k[i] * delta[j];
            }
        }
        delta_step(&mut m, decay, &k, &v, beta);
        for i in 0..nk {
            for j in 0..nv {
                assert!((m[j * nk + i] - s[i * nv + j]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn causal_conv_carries_history_across_blocks() {
        let w = [0.5, -1.0, 2.0, 0.25, 0.0, 1.0]; // 2 channels, kernel 3
        let x = fill(8, 4); // 4 rows
        let mut whole = vec![0.0; 4];
        let a = causal_conv_silu(&mut whole, &x, &w, 2);
        let mut split = vec![0.0; 4];
        let mut b = causal_conv_silu(&mut split, &x[..2], &w, 2);
        b.extend(causal_conv_silu(&mut split, &x[2..], &w, 2));
        assert_eq!((a.clone(), whole), (b, split));
        let y = 2.0 * x[0]; // channel 0, first row: only the current-input tap sees anything
        assert!((a[0] - y * sigmoid(y)).abs() < 1e-6);
    }

    #[test]
    fn recurrent_state_round_trips_and_ignores_leftovers() {
        let path = std::env::temp_dir().join(format!("straw-rec-{}", std::process::id()));
        let path = path.to_str().unwrap();
        std::fs::write(path, [1u8; 12]).unwrap(); // left over from an earlier run
        let mut r = Recurrent::default();
        r.load(Some(path), 1, 2).unwrap();
        assert_eq!((&r.conv[..], &r.s[..]), (&[0.0][..], &[0.0, 0.0][..]));
        (r.conv[0], r.s[1]) = (2.0, 3.0);
        r.save(Some(path)).unwrap();
        assert!(r.s.is_empty(), "dropped from memory once on disk");
        r.load(Some(path), 1, 2).unwrap();
        assert_eq!((&r.conv[..], &r.s[..]), (&[2.0][..], &[0.0, 3.0][..]));
        let _ = std::fs::remove_file(path);
    }

    /// Spreading the heads over threads must not change a single bit.
    #[test]
    fn threaded_attention_is_bit_identical_to_serial() {
        let (nh, nkv, hk, hv, n) = (8, 2, 64, 48, 700);
        assert!(n * nh * (hk + hv) >= PAR_WORK, "the test must actually take the threaded path");
        let (kd, vd) = (nkv * hk, nkv * hv);
        let (kr, vr) = (fill(n * kd, 1), fill(n * vd, 2));
        let sk = fill(nh, 4);
        for ty in [KvType::F32, KvType::F16, KvType::Q8] {
            let mut st = RamKv::new(ty, kd, vd);
            for r in 0..n {
                st.push(&kr[r * kd..(r + 1) * kd], &vr[r * vd..(r + 1) * vd]).unwrap();
            }
            let q = fill(nh * hk, 5);
            let scattered: Vec<usize> = (0..n).filter(|i| i % 3 != 1).collect();
            for sel in [Sel::Range(0, n - 1), Sel::Range(100, 600), Sel::List(&scattered)] {
                let run = |threads| {
                    let a = Attn { nh, nkv, hk, hv, scale: 0.125, sinks: Some(&sk), block: 128, threads };
                    let mut o = vec![0f32; nh * hv];
                    attend(&st, &a, &q, &sel, &mut o).unwrap();
                    o
                };
                let serial = run(1);
                assert!(serial.iter().all(|x| x.is_finite()));
                for t in [2, 3, 8, 64] {
                    assert_eq!(run(t), serial, "{ty:?} with {t} threads");
                }
            }
        }
    }

    #[test]
    fn dot_matches_a_plain_sum() {
        for n in [0usize, 1, 7, 8, 9, 64, 100, 513] {
            let (a, b) = (fill(n, 1), fill(n, 2));
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!((dot(&a, &b) - want).abs() < 1e-3, "n={n}");
        }
    }

    /// `cargo test --release -- --ignored --nocapture bench_attention`: timings, not assertions.
    #[test]
    #[ignore]
    fn bench_attention() {
        use std::time::Instant;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        // the serial dependency chain this replaced vs the eight-accumulator dot
        let (a, b) = (fill(256, 1), fill(256, 2));
        let reps = 2_000_000;
        let t = Instant::now();
        let mut sink = 0f32;
        for i in 0..reps {
            sink += a.iter().zip(&b).map(|(x, y)| x * y + i as f32 * 0.0).sum::<f32>();
        }
        let old = t.elapsed().as_secs_f64();
        let t = Instant::now();
        for i in 0..reps {
            sink += dot(&a, &b) + i as f32 * 0.0;
        }
        let new = t.elapsed().as_secs_f64();
        println!("dot(256): old {:.1} ns, new {:.1} ns ({:.1}x)  [{sink}]", old / reps as f64 * 1e9, new / reps as f64 * 1e9, old / new);
        let (nh, nkv, hd) = (16, 4, 256);
        let kd = nkv * hd;
        for n in [4096usize, 16384] {
            let row = fill(kd, 1);
            for ty in [KvType::F32, KvType::F16, KvType::Q8] {
                let mut st = RamKv::new(ty, kd, kd);
                for _ in 0..n {
                    st.push(&row, &row).unwrap();
                }
                let q = fill(nh * hd, 5);
                let mut line = format!("ctx {n:>5} {:>3}: {:>6.1} MB/layer |", ty.name(), n as f64 * (ty.row_bytes(kd) * 2) as f64 / 1e6);
                for threads in [1, cores] {
                    let a = Attn { nh, nkv, hk: hd, hv: hd, scale: 0.0625, sinks: None, block: 1024, threads };
                    let mut o = vec![0f32; nh * hd];
                    attend(&st, &a, &q, &Sel::Range(0, n - 1), &mut o).unwrap();
                    let t = Instant::now();
                    for _ in 0..5 {
                        attend(&st, &a, &q, &Sel::Range(0, n - 1), &mut o).unwrap();
                    }
                    line += &format!(" {threads:>2} thr: {:>6.2} ms", t.elapsed().as_secs_f64() / 5.0 * 1e3);
                }
                println!("{line}");
            }
        }
    }
}
