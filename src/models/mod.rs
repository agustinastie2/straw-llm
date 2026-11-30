//! Supported models. To add one: write `src/models/<name>.rs` exporting `pub const ENTRY: Entry`,
//! implement [`Engine`], and add it to [`MODELS`] below. Everything else (GGUF parsing, split
//! shards, HTTP/disk sources, the weight pipe, kernels, KV stores, attention) is shared.
use crate::gguf::{Gguf, Pipe, R, Source};
use crate::quant::{Acts, matmul};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Mutex;
use std::time::Duration;

pub mod deepseek41;
pub mod gemma4;
pub mod kimi_k31;

/// Registry: matched against `general.architecture` in the GGUF.
pub const MODELS: &[Entry] = &[gemma4::ENTRY, deepseek41::ENTRY, kimi_k31::ENTRY];

pub struct Opts {
    pub mem: usize,
    pub threads: usize,
    pub conns: usize,
    /// Keep per-layer state (KV caches, recurrent state) in files here instead of RAM.
    pub state: Option<String>,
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
    /// Wrap a user prompt in the model's chat template.
    pub chat: fn(&str) -> String,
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

// ---------------------------------------------------------------- KV stores

/// Per-layer attention cache: rows of (K, V) addressed by absolute position. RAM or disk.
pub trait KvStore: Send {
    /// Absolute position of the first stored row, and how many rows are stored.
    fn base(&self) -> usize;
    fn len(&self) -> usize;
    fn push(&mut self, k: &[f32], v: &[f32]) -> R<()>;
    /// Rows `[pos, pos + n)` appended to `k` / `v`.
    fn read(&self, pos: usize, n: usize, k: &mut Vec<f32>, v: &mut Vec<f32>) -> R<()>;
    /// Forget rows before absolute position `keep_from`.
    fn trim(&mut self, keep_from: usize) -> R<()>;
}

pub fn kv_store(o: &Opts, name: &str, kd: usize, vd: usize) -> R<Box<dyn KvStore>> {
    Ok(match &o.state {
        None => Box::new(RamKv { kd, vd, k: vec![], v: vec![], base: 0 }),
        Some(dir) => Box::new(DiskKv::new(&format!("{dir}/{name}.kv"), kd, vd)?),
    })
}

pub struct RamKv {
    kd: usize,
    vd: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    base: usize,
}

impl KvStore for RamKv {
    fn base(&self) -> usize {
        self.base
    }
    fn len(&self) -> usize {
        self.k.len() / self.kd
    }
    fn push(&mut self, k: &[f32], v: &[f32]) -> R<()> {
        self.k.extend_from_slice(k);
        self.v.extend_from_slice(v);
        Ok(())
    }
    fn read(&self, pos: usize, n: usize, k: &mut Vec<f32>, v: &mut Vec<f32>) -> R<()> {
        let r = pos - self.base;
        k.extend_from_slice(&self.k[r * self.kd..(r + n) * self.kd]);
        v.extend_from_slice(&self.v[r * self.vd..(r + n) * self.vd]);
        Ok(())
    }
    fn trim(&mut self, keep_from: usize) -> R<()> {
        let drop = keep_from.saturating_sub(self.base).min(self.len());
        self.k.drain(..drop * self.kd);
        self.v.drain(..drop * self.vd);
        self.base += drop;
        Ok(())
    }
}

/// Rows stored back to back in one file (`k` then `v` per row). Trimming only moves a cursor;
/// the file is rewritten once more than half of it is dead.
pub struct DiskKv {
    path: String,
    f: Mutex<File>,
    kd: usize,
    vd: usize,
    base: usize,  // absolute position of the first live row
    pbase: usize, // absolute position of the first physical row
    rows: usize,  // physical rows
}

impl DiskKv {
    fn new(path: &str, kd: usize, vd: usize) -> R<DiskKv> {
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d)?;
        }
        let f = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
        Ok(DiskKv { path: path.into(), f: Mutex::new(f), kd, vd, base: 0, pbase: 0, rows: 0 })
    }
    fn rb(&self) -> usize {
        (self.kd + self.vd) * 4
    }
}

impl KvStore for DiskKv {
    fn base(&self) -> usize {
        self.base
    }
    fn len(&self) -> usize {
        self.pbase + self.rows - self.base
    }
    fn push(&mut self, k: &[f32], v: &[f32]) -> R<()> {
        let mut b = Vec::with_capacity(self.rb());
        k.iter().chain(v).for_each(|x| b.extend(x.to_le_bytes()));
        let mut f = self.f.lock().unwrap();
        f.seek(SeekFrom::Start((self.rows * self.rb()) as u64))?;
        f.write_all(&b)?;
        self.rows += 1;
        Ok(())
    }
    fn read(&self, pos: usize, n: usize, k: &mut Vec<f32>, v: &mut Vec<f32>) -> R<()> {
        let mut b = vec![0u8; n * self.rb()];
        {
            let mut f = self.f.lock().unwrap();
            f.seek(SeekFrom::Start(((pos - self.pbase) * self.rb()) as u64))?;
            f.read_exact(&mut b)?;
        }
        for row in b.chunks_exact(self.rb()) {
            let fl = |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            k.extend(row[..self.kd * 4].chunks_exact(4).map(fl));
            v.extend(row[self.kd * 4..].chunks_exact(4).map(fl));
        }
        Ok(())
    }
    fn trim(&mut self, keep_from: usize) -> R<()> {
        self.base = keep_from.clamp(self.base, self.pbase + self.rows);
        let dead = self.base - self.pbase;
        if dead > 1024 && dead * 2 > self.rows {
            let mut f = self.f.lock().unwrap();
            let mut live = vec![0u8; (self.rows - dead) * self.rb()];
            f.seek(SeekFrom::Start((dead * self.rb()) as u64))?;
            f.read_exact(&mut live)?;
            f.set_len(0)?;
            f.seek(SeekFrom::Start(0))?;
            f.write_all(&live)?;
            self.rows -= dead;
            self.pbase = self.base;
        }
        Ok(())
    }
}

impl Drop for DiskKv {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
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
}

/// Exact softmax attention for one query (`q` is `[nh][hk]`, `out` is `[nh][hv]`), computed
/// FlashAttention-style: K/V stream through in blocks while a running max, sum and weighted
/// value accumulator are updated, so no score vector is ever materialised and the cache can live
/// on disk. Heads share K/V rows in groups of `nh / nkv`.
pub fn attend(st: &dyn KvStore, a: &Attn, q: &[f32], sel: &Sel, out: &mut [f32]) -> R<()> {
    attend_parts(&[(st, sel)], a, q, out)
}

/// Same, over several (store, selection) parts folded into one softmax, e.g. a sliding window of
/// raw rows plus a handful of selected compressed rows.
pub fn attend_parts(parts: &[(&dyn KvStore, &Sel)], a: &Attn, q: &[f32], out: &mut [f32]) -> R<()> {
    let (nh, hk, hv) = (a.nh, a.hk, a.hv);
    let grp = nh / a.nkv;
    let (mut m, mut z) = (vec![f32::NEG_INFINITY; nh], vec![0f32; nh]);
    if let Some(s) = a.sinks {
        m.copy_from_slice(&s[..nh]);
        z.iter_mut().for_each(|z| *z = 1.0);
    }
    out[..nh * hv].fill(0.0);
    let (mut kb, mut vb, mut sc) = (vec![], vec![], vec![]);
    for (st, sel) in parts {
        let positions: Vec<usize> = match sel {
            Sel::Range(lo, hi) if lo <= hi => (*lo..=*hi).collect(),
            Sel::Range(..) => vec![],
            Sel::List(l) => l.to_vec(),
        };
        for chunk in positions.chunks(a.block.max(1)) {
            kb.clear();
            vb.clear();
            // consecutive runs are one read, scattered rows are read one by one
            let mut i = 0;
            while i < chunk.len() {
                let mut j = i + 1;
                while j < chunk.len() && chunk[j] == chunk[j - 1] + 1 {
                    j += 1;
                }
                st.read(chunk[i], j - i, &mut kb, &mut vb)?;
                i = j;
            }
            let n = chunk.len();
            for h in 0..nh {
                let (qh, kvh) = (&q[h * hk..(h + 1) * hk], h / grp);
                sc.clear();
                let mut bm = m[h];
                for j in 0..n {
                    let k = &kb[j * a.nkv * hk + kvh * hk..][..hk];
                    let s = a.scale * qh.iter().zip(k).map(|(x, y)| x * y).sum::<f32>();
                    bm = bm.max(s);
                    sc.push(s);
                }
                let corr = (m[h] - bm).exp();
                let o = &mut out[h * hv..(h + 1) * hv];
                o.iter_mut().for_each(|x| *x *= corr);
                z[h] *= corr;
                for (j, s) in sc.iter().enumerate() {
                    let p = (s - bm).exp();
                    z[h] += p;
                    let v = &vb[j * a.nkv * hv + kvh * hv..][..hv];
                    o.iter_mut().zip(v).for_each(|(o, v)| *o += p * v);
                }
                m[h] = bm;
            }
        }
    }
    for h in 0..nh {
        if z[h] > 0.0 {
            out[h * hv..(h + 1) * hv].iter_mut().for_each(|x| *x /= z[h]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn flash_attention_equals_naive_ram_and_disk() {
        let dir = std::env::temp_dir().join(format!("straw-kv-{}", std::process::id()));
        let o = Opts { mem: 1 << 20, threads: 1, conns: 1, state: Some(dir.to_str().unwrap().into()) };
        // GQA (4 heads over 2 kv heads), distinct K and V head dims (as in absorbed MLA), sinks
        for (nh, nkv, hk, hv, sinks) in [(4, 2, 8, 6, false), (4, 2, 8, 6, true), (6, 1, 5, 5, true), (2, 2, 4, 4, false)] {
            let sk = fill(nh, 9);
            let a = Attn { nh, nkv, hk, hv, scale: 0.37, sinks: sinks.then_some(&sk[..]), block: 7 };
            let (kd, vd, n) = (nkv * hk, nkv * hv, 40);
            let (kr, vr) = (fill(n * kd, 1), fill(n * vd, 2));
            let mut ram = RamKv { kd, vd, k: vec![], v: vec![], base: 0 };
            let mut disk = DiskKv::new(&format!("{}/t{nh}{nkv}.kv", dir.to_str().unwrap()), kd, vd).unwrap();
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
                assert_eq!(o1, o2, "disk and RAM stores must be bit-identical");
                for (x, y) in o1.iter().zip(&want) {
                    assert!((x - y).abs() < 1e-5, "{x} vs {y}");
                }
            }
        }
        let _ = o;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn disk_trim_compacts_and_keeps_positions() {
        let path = std::env::temp_dir().join(format!("straw-trim-{}.kv", std::process::id()));
        let mut d = DiskKv::new(path.to_str().unwrap(), 2, 1).unwrap();
        for i in 0..3000 {
            d.push(&[i as f32, -(i as f32)], &[i as f32 * 2.0]).unwrap();
        }
        d.trim(2500).unwrap(); // > 1024 dead and more than half: compacts
        assert_eq!((d.base(), d.len()), (2500, 500));
        let (mut k, mut v) = (vec![], vec![]);
        d.read(2999, 1, &mut k, &mut v).unwrap();
        assert_eq!((k, v), (vec![2999.0, -2999.0], vec![5998.0]));
    }
}
