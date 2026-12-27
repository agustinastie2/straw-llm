//! Qwen4 (GGUF arch `qwen4exp`, e.g. Qwen4-35B-A3B), ported from llama.cpp's `qwen4exp.cpp`.
//!
//! Hyper-connections replace the layer norms: four residual streams run in parallel, are mixed down
//! to one before each sub-block and take its output back with a weight each. Three layers in four are
//! gated delta-rule linear attention (a causal conv and a 128x128 state per value head, no KV cache).
//! The fourth is grouped-query attention with a sigmoid output gate over the cells a small indexer
//! picks from pooled blocks of 4 tokens (every cell until a context outgrows the budget of 2048).
//! One layer adds per-layer n-gram hash embeddings (PLE) to the streams; the feed-forward is a sparse
//! MoE with a gated shared expert. Layer-major like the others: weights stream through once per block
//! of tokens, and only the experts that block routes to are fetched.
use super::{Attn, Engine, Entry, KvStore, Msg, Opts, Recurrent, Sel, Stats, attend, delta_step, dense, dot, kv_store, l2_unit, mm, rms, rope, sigmoid, softplus};
use crate::gguf::{Gguf, Job, Pipe, R, Source, par_read};
use crate::quant::{Acts, dequant_row};
use std::collections::{BTreeMap, HashMap};
use std::thread::Scope;
use std::time::Duration;

pub const ENTRY: Entry = Entry {
    arch: ARCH,
    about: "Qwen4 (35B-A3B MoE: linear + sparse attention, hyper-connections, n-gram embeddings)",
    chat,
    eos: &[248046, 248044],
    load,
};

const ARCH: &str = "qwen4exp";

/// The template with reasoning effort `off`: the reply starts right after an empty think block.
fn chat(msgs: &[Msg]) -> String {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    for m in msgs {
        out.push_str(&match m.role.as_str() {
            "assistant" => format!("<|im_start|>assistant\n<think></think>{}<|im_end|>\n", m.content.trim()),
            "system" | "developer" => format!("<|im_start|>system\n{}<|im_end|>\n", m.content),
            _ => format!("<|im_start|>user\n{}<|im_end|>\n", m.content),
        });
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    out
}

fn load<'a>(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Box<dyn Engine + 'a>> {
    Ok(Box::new(Model::load(src, g, o)?))
}

struct Cfg {
    nl: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    eps: f32,
    ne: usize,
    nu: usize,
    ffe: usize,
    // hyper-connections
    hc: usize,
    lr: usize,
    // linear attention: `nk` query/key heads and `nv` value heads of `khd`
    recr: Vec<bool>,
    conv: usize,
    khd: usize,
    nk: usize,
    nv: usize,
    // rotary angles of the leading `2 * inv.len()` dims of a head
    inv: Vec<f32>,
    // indexer: pool size per layer (0 = plain dense attention), and the budget in cells
    ix_h: usize,
    ix_d: usize,
    ix_k: usize,
    pool: Vec<usize>,
    ple: Option<Ple>,
}

/// The n-gram hash embeddings: which layer, the table layout and the hash constants.
struct Ple {
    layer: usize,
    dim: usize,
    ngram: usize,
    per: usize,
    kern: usize,
    eos: u32,
    mult: Vec<u64>,
    off: Vec<u64>,
    size: Vec<u64>,
}

impl Cfg {
    fn load(g: &Gguf) -> R<Cfg> {
        let k = |s: &str| format!("{ARCH}.{s}");
        let num = |s: &str| g.num(&k(s));
        let u = |s: &str| num(s).map(|x| x as usize);
        let ints = |s: &str| -> R<Vec<u64>> { Ok(g.nums(&k(s))?.iter().map(|&x| x as u64).collect()) };
        let nl = u("block_count")?;
        let recr = match g.nums(&k("attention.recurrent_layers")) {
            Ok(v) => v.iter().map(|&x| x != 0.0).collect(),
            Err(_) => {
                let every = u("full_attention_interval").unwrap_or(4).max(1);
                (0..nl).map(|l| (l + 1) % every != 0).collect::<Vec<_>>()
            }
        };
        if recr.len() < nl {
            return Err("attention.recurrent_layers does not cover every layer".into());
        }
        let ple = match g.nums(&k("ple.layers")) {
            Ok(layers) if !layers.is_empty() => {
                if layers.len() != 1 {
                    return Err("qwen4exp: only one PLE layer is supported".into());
                }
                let p = Ple {
                    layer: layers[0] as usize,
                    dim: u("embedding_length_per_layer_input")?,
                    ngram: u("ple.ngram_size")?,
                    per: u("ple.heads_per_ngram")?,
                    kern: u("ple.conv_kernel")?,
                    eos: num("ple.eos_token_id")? as u32,
                    mult: ints("ple.layer_multipliers")?,
                    off: ints("ple.head_offsets")?,
                    size: ints("ple.head_vocab_sizes")?,
                };
                let heads = (p.ngram.max(1) - 1) * p.per;
                if p.mult.len() < p.ngram || p.off.len() < heads || p.size.len() < heads || p.size.contains(&0) || p.layer >= nl {
                    return Err("qwen4exp: inconsistent PLE metadata".into());
                }
                Some(p)
            }
            _ => None,
        };
        let (hd, khd, nv) = (u("attention.key_length")?, u("ssm.state_size")?, u("ssm.time_step_rank")?);
        let (hc, rd, ne) = (u("hyper_connection.count")?, u("rope.dimension_count")?, u("expert_count")?);
        if ne == 0 || hc < 2 || rd > hd {
            return Err("qwen4exp: expected experts, several hyper-connection streams and rope within a head".into());
        }
        let base = num("rope.freq_base")?;
        let d = u("embedding_length")?;
        if ple.as_ref().is_some_and(|p| (p.ngram - 1) * p.per * p.dim != d) {
            return Err("qwen4exp: the PLE heads must add up to the embedding length".into());
        }
        Ok(Cfg {
            nl,
            d,
            nh: u("attention.head_count")?,
            nkv: u("attention.head_count_kv")?,
            hd,
            eps: num("attention.layer_norm_rms_epsilon")? as f32,
            ne,
            nu: u("expert_used_count")?,
            ffe: u("expert_feed_forward_length")?,
            hc,
            lr: u("hyper_connection.low_rank")?,
            recr,
            conv: u("ssm.conv_kernel")?,
            khd,
            nk: u("ssm.group_count")?,
            nv,
            inv: (0..rd / 2).map(|i| base.powf(-2.0 * i as f64 / rd as f64) as f32).collect(),
            ix_h: u("attention.indexer.head_count")?,
            ix_d: u("attention.indexer.key_length")?,
            ix_k: u("attention.indexer.top_k")?,
            pool: g.per_layer(&k("attention.compress_ratios"), nl).unwrap_or_else(|_| vec![0; nl]),
            ple,
        })
    }
}

pub struct Model<'a> {
    src: &'a dyn Source,
    g: &'a Gguf,
    o: Opts,
    c: Cfg,
    norms: HashMap<String, Vec<f32>>,
    recr: Vec<Recurrent>,
    kv: Vec<Option<Box<dyn KvStore>>>,
    /// One normed and rotated indexer key per complete block of tokens.
    pools: Vec<Option<Box<dyn KvStore>>>,
    /// Raw indexer keys of each layer's incomplete block.
    tail: Vec<Vec<f32>>,
    /// Input history of the PLE convolution.
    ple_hist: Vec<f32>,
    /// The last `ngram - 1` tokens, oldest first: the context of the next n-gram hash.
    recent: Vec<u32>,
    pos: usize,
    waited: Duration,
    expert_loads: u64,
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// The table rows of each token's n-grams, `(ngram - 1) * per` of them per token, hashed exactly as
/// llama.cpp does it: a missing or end-of-text predecessor cuts off everything before it.
fn ple_rows(p: &Ple, recent: &[u32], toks: &[u32]) -> Vec<u64> {
    let history: Vec<u32> = recent.iter().chain(toks).copied().collect();
    let mut rows = Vec::with_capacity(toks.len() * (p.ngram - 1) * p.per);
    for (i, &t) in toks.iter().enumerate() {
        let at = recent.len() + i;
        let mut ctx = vec![t as u64];
        let mut cut = false;
        for back in 1..p.ngram {
            let prev = (at >= back).then(|| history[at - back]);
            cut |= prev.is_none_or(|x| x == p.eos);
            ctx.push(if cut { p.eos } else { history[at - back] } as u64);
        }
        for n in 2..=p.ngram {
            let mixed = (0..n).fold(0u64, |m, j| m ^ ctx[j].wrapping_mul(p.mult[j]));
            for h in (n - 2) * p.per..(n - 1) * p.per {
                rows.push(mixed % p.size[h] + p.off[h]);
            }
        }
    }
    rows
}

/// RMS-norm every stream of `[b][streams][d]` on its own, each stream with its own gains.
fn stream_norm(x: &mut [f32], w: &[f32], d: usize, eps: f32) {
    let streams = w.len() / d;
    for (i, r) in x.chunks_exact_mut(d).enumerate() {
        rms(r, d, Some(&w[(i % streams) * d..][..d]), eps);
    }
}

/// Add a sub-block's output back into every residual stream, each with its own weight.
fn combine(res: &mut [f32], cur: &[f32], w: &[f32], d: usize) {
    let hc = res.len() / cur.len();
    for ((r, c), w) in res.chunks_exact_mut(hc * d).zip(cur.chunks_exact(d)).zip(w.chunks_exact(hc)) {
        for (r, w) in r.chunks_exact_mut(d).zip(w) {
            r.iter_mut().zip(c).for_each(|(r, c)| *r += w * c);
        }
    }
}

/// The pooled blocks a query scores highest (sum over heads of the rectified dot products), then the
/// tail of the incomplete block: the cells the query at `pos` attends to, in order.
fn select(q: &[f32], pooled: &[f32], n_top: usize, pool: usize, pos: usize) -> Vec<usize> {
    let kd = pooled.len() / ((pos + 1) / pool);
    let scores: Vec<f32> = pooled.chunks_exact(kd).map(|k| q.chunks_exact(kd).map(|qh| dot(qh, k).max(0.0)).sum()).collect();
    let mut top: Vec<usize> = (0..scores.len()).collect();
    top.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    top.truncate(n_top);
    top.sort_unstable();
    top.iter().flat_map(|&b| b * pool..(b + 1) * pool).chain(scores.len() * pool..=pos).collect()
}

impl<'a> Model<'a> {
    pub fn load(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Model<'a>> {
        let c = Cfg::load(g)?;
        // norms, scales and routers of the shared expert are tiny: keep them resident
        let names: Vec<&String> = g.tensors.iter().filter(|(n, t)| t.ty == 0 && (t.dims.len() == 1 || n.contains("norm"))).map(|(n, _)| n).collect();
        let reqs: Vec<_> = names.iter().map(|n| (g.tensors[*n].off, g.tensors[*n].row_bytes() * g.tensors[*n].rows())).collect();
        let data = par_read(src, &reqs, 16)?;
        let norms = names.into_iter().zip(data).map(|(n, d)| (n.clone(), d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())).collect();
        let kv = (0..c.nl).map(|l| (!c.recr[l]).then(|| kv_store(&o, &format!("qwen4-{l}"), c.nkv * c.hd, c.nkv * c.hd)).transpose()).collect::<R<Vec<_>>>()?;
        let pools = (0..c.nl).map(|l| (!c.recr[l] && c.pool[l] > 0).then(|| kv_store(&o, &format!("qwen4-pool-{l}"), c.ix_d, 0)).transpose()).collect::<R<Vec<_>>>()?;
        let (recr, tail) = ((0..c.nl).map(|_| Recurrent::default()).collect(), vec![vec![]; c.nl]);
        let ple_hist = c.ple.as_ref().map_or(vec![], |p| vec![0.0; (p.kern - 1) * p.ngram * c.hc * c.d]);
        Ok(Model { src, g, o, c, norms, recr, kv, pools, tail, ple_hist, recent: vec![], pos: 0, waited: Duration::ZERO, expert_loads: 0 })
    }

    fn nrm(&self, name: &str) -> R<&[f32]> {
        self.norms.get(name).map(|v| &v[..]).ok_or_else(|| format!("missing tensor {name}").into())
    }

    fn has(&self, name: &str) -> bool {
        self.g.tensors.contains_key(name)
    }

    /// Recurrent state lives in a file under `--state` and is resident only while its layer runs.
    fn state_path(&self, l: usize) -> Option<String> {
        self.o.state.as_ref().map(|d| format!("{d}/qwen4-linear-{l}.bin"))
    }

    /// `name@e` jobs are slices of a stacked expert tensor; `rows` are rows of that slice.
    fn job(&self, name: &str, r0: usize, rows: Option<usize>) -> R<Job> {
        let t = self.g.t(name.split('@').next().unwrap())?;
        let rb = t.row_bytes();
        Ok(Job { name: name.into(), off: t.off + (r0 * rb) as u64, rows: rows.unwrap_or(t.rows()), row_bytes: rb })
    }

    fn mm(&self, pipe: &mut Pipe, name: &str, a: &Acts, rows: usize) -> R<Vec<f32>> {
        mm(self.g, self.o.threads, pipe, name, a, rows)
    }

    /// Weight jobs of one hyper-connection mixer. llama.cpp's converter stores the two matrices that
    /// read the streams as one (`_down_inject`); the split form works too.
    fn mix_jobs(&self, p: &str, inject: bool, jobs: &mut Vec<Job>) -> R<()> {
        let merged = format!("{p}_down_inject.weight");
        let names = if inject && self.has(&merged) {
            vec![merged, format!("{p}_up.weight")]
        } else {
            let mut v = vec![format!("{p}_down.weight"), format!("{p}_up.weight")];
            v.extend(inject.then(|| format!("{p}_inject.weight")));
            v
        };
        for n in names {
            jobs.push(self.job(&n, 0, None)?);
        }
        Ok(())
    }

    /// Mix the residual streams of every token down to one: per-stream RMS norm, a low-rank gate over
    /// all of them, then the mean of the gated streams. With `inject`, also each token's weights for
    /// adding the sub-block's output back.
    fn mix(&self, pipe: &mut Pipe, p: &str, res: &[f32], b: usize, inject: bool) -> R<(Vec<f32>, Vec<f32>)> {
        let (d, hc, lr) = (self.c.d, self.c.hc, self.c.lr);
        let mut xn = res.to_vec();
        stream_norm(&mut xn, self.nrm(&format!("{p}_norm.weight"))?, d, self.c.eps);
        let xa = Acts::new(xn.clone(), hc * d, b);
        let merged = format!("{p}_down_inject.weight");
        let (mut lo, mut inj) = (vec![], vec![]);
        if inject && self.has(&merged) {
            for r in self.mm(pipe, &merged, &xa, lr + hc)?.chunks_exact(lr + hc) {
                lo.extend_from_slice(&r[..lr]);
                inj.extend_from_slice(&r[lr..]);
            }
        } else {
            lo = self.mm(pipe, &format!("{p}_down.weight"), &xa, lr)?;
        }
        lo.iter_mut().for_each(|x| *x = silu(*x / hc as f32));
        let gate = self.mm(pipe, &format!("{p}_up.weight"), &Acts::new(lo, lr, b), hc * d)?;
        let mut out = vec![0f32; b * d];
        for ((o, x), g) in out.chunks_exact_mut(d).zip(xn.chunks_exact(hc * d)).zip(gate.chunks_exact(hc * d)) {
            for (x, g) in x.chunks_exact(d).zip(g.chunks_exact(d)) {
                o.iter_mut().zip(x.iter().zip(g)).for_each(|(o, (x, g))| *o += x * sigmoid(*g));
            }
            o.iter_mut().for_each(|o| *o /= hc as f32);
        }
        if inject && inj.is_empty() {
            inj = self.mm(pipe, &format!("{p}_inject.weight"), &xa, hc)?;
        }
        inj.iter_mut().for_each(|w| *w = 2.0 * sigmoid(*w / hc as f32));
        Ok((out, inj))
    }

    /// Whether a block ending before `end` needs layer `l`'s indexer query (more blocks than budget).
    fn selects(&self, l: usize, end: usize) -> bool {
        self.c.pool[l] > 0 && end / self.c.pool[l] > self.c.ix_k / self.c.pool[l]
    }

    /// Weight jobs of layer `l`, in exactly the order `layer()` consumes them (experts excepted:
    /// those are decided by the router and get their own pipe).
    fn layer_jobs(&self, l: usize, select: bool, jobs: &mut Vec<Job>) -> R<()> {
        let c = &self.c;
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let mut names = vec![];
        if c.ple.as_ref().is_some_and(|x| x.layer == l) {
            names.extend([p("ple_key"), p("ple_value"), p("ple_conv1d")]);
        }
        for n in names.drain(..) {
            jobs.push(self.job(&n, 0, None)?);
        }
        self.mix_jobs(&format!("blk.{l}.hc_attn"), true, jobs)?;
        if c.recr[l] {
            if self.has(&p("attn_qkv_gate")) {
                names.push(p("attn_qkv_gate"));
            } else {
                names.extend([p("attn_qkv"), p("attn_gate")]);
            }
            names.push(p("ssm_conv1d"));
            if self.has(&p("ssm_beta_alpha")) {
                names.push(p("ssm_beta_alpha"));
            } else {
                names.extend([p("ssm_beta"), p("ssm_alpha")]);
            }
            names.push(p("ssm_out"));
        } else {
            names.extend([p("attn_q"), p("attn_k"), p("attn_v")]);
            if c.pool[l] > 0 {
                names.push(p("indexer.k_proj"));
                if select {
                    names.push(p("indexer.q_proj"));
                }
            }
            names.push(p("attn_output"));
        }
        for n in names.drain(..) {
            jobs.push(self.job(&n, 0, None)?);
        }
        self.mix_jobs(&format!("blk.{l}.hc_ffn"), true, jobs)?;
        for n in ["ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"] {
            jobs.push(self.job(&p(n), 0, None)?);
        }
        Ok(())
    }

    fn head_jobs(&self, jobs: &mut Vec<Job>) -> R<()> {
        self.mix_jobs("output_hc", false, jobs)?;
        jobs.push(self.job(self.head(), 0, None)?);
        Ok(())
    }

    fn head(&self) -> &'static str {
        if self.has("output.weight") { "output.weight" } else { "token_embd.weight" }
    }

    fn max_tokens(&self) -> usize {
        let c = &self.c;
        let per_token = (4 * c.hc * c.d + 3 * (2 * c.nk + c.nv) * c.khd + 8 * c.d + 3 * c.nh * c.hd) * 21 / 4; // f32 copies + Q8 shadows
        ((self.o.mem / 2) / per_token).max(1)
    }

    /// The embeddings of each token's n-grams, `[b][d]`: a few table rows each, fetched on their own.
    fn ple_embed(&self, toks: &[u32]) -> R<Vec<f32>> {
        let Some(p) = &self.c.ple else { return Ok(vec![]) };
        let t = self.g.t("per_layer_token_embd.weight")?;
        let rb = t.row_bytes();
        let ids = ple_rows(p, &self.recent, toks);
        if ids.iter().any(|&r| r as usize >= t.rows()) {
            return Err("per_layer_token_embd.weight has too few rows for the PLE heads".into());
        }
        let reqs: Vec<_> = ids.iter().map(|&r| (t.off + r * rb as u64, rb)).collect();
        let rows = par_read(self.src, &reqs, 16)?;
        let mut emb = vec![0f32; ids.len() * p.dim];
        for (out, row) in emb.chunks_exact_mut(p.dim).zip(&rows) {
            dequant_row(t.ty, row, out);
        }
        // a table kept in its checkpoint's 8-bit form carries one scale
        if let Some(s) = self.norms.get("per_layer_token_embd.scale") {
            emb.iter_mut().for_each(|x| *x *= s[0]);
        }
        Ok(emb)
    }

    fn run(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        let (b, d, hc, nl) = (toks.len(), self.c.d, self.c.hc, self.c.nl);
        let g = self.g;
        let emb = g.t("token_embd.weight")?;
        let erb = emb.row_bytes();
        let mut reqs = vec![];
        for &t in toks {
            if t as usize >= emb.rows() {
                return Err(format!("token id {t} out of range").into());
            }
            reqs.push((emb.off + t as u64 * erb as u64, erb));
        }
        let rows = par_read(self.src, &reqs, 16)?;
        // every residual stream starts as a copy of the embedding
        let mut res = vec![0f32; b * hc * d];
        for (r, row) in res.chunks_exact_mut(hc * d).zip(&rows) {
            dequant_row(emb.ty, row, &mut r[..d]);
            (1..hc).for_each(|s| r.copy_within(..d, s * d));
        }
        let ple = self.ple_embed(toks)?;
        let pos0 = self.pos;
        let select: Vec<bool> = (0..nl).map(|l| !self.c.recr[l] && self.selects(l, pos0 + b)).collect();
        let mut jobs = vec![];
        for l in 0..nl {
            self.layer_jobs(l, select[l], &mut jobs)?;
        }
        if logits {
            self.head_jobs(&mut jobs)?;
        }
        let conns = self.o.conns.max(1);
        let chunk = (self.o.mem / 4 / (conns + 1)).max(64 << 10);
        let src = self.src;
        let out = std::thread::scope(|sc| -> R<Option<Vec<f32>>> {
            let mut pipe = Pipe::new(sc, src, jobs, chunk, conns);
            for l in 0..nl {
                self.layer(sc, l, &mut pipe, chunk, &mut res, &ple, b, select[l])?;
            }
            self.waited += pipe.waited;
            if !logits {
                return Ok(None);
            }
            // the last mixer is the output norm
            let (x, _) = self.mix(&mut pipe, "output_hc", &res[(b - 1) * hc * d..], 1, false)?;
            let head = self.head();
            let lg = self.mm(&mut pipe, head, &Acts::new(x, d, 1), self.g.t(head)?.rows())?;
            self.waited += pipe.waited;
            Ok(Some(lg))
        })?;
        if let Some(p) = &self.c.ple {
            self.recent.extend_from_slice(toks);
            let keep = self.recent.len().saturating_sub(p.ngram - 1);
            self.recent.drain(..keep);
        }
        self.pos += b;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, l: usize, pipe: &mut Pipe, chunk: usize, res: &mut [f32], ple: &[f32], b: usize, select: bool) -> R<()>
    where
        'a: 's,
    {
        let d = self.c.d;
        let src: &'a dyn Source = self.src;
        if self.c.ple.as_ref().is_some_and(|p| p.layer == l) {
            self.ple_layer(pipe, l, ple, res, b)?;
        }
        let (x, w) = self.mix(pipe, &format!("blk.{l}.hc_attn"), res, b, true)?;
        let out = if self.c.recr[l] { self.linear(pipe, l, &x, b)? } else { self.attention(pipe, l, &x, b, select)? };
        combine(res, &out, &w, d);
        let (x, w) = self.mix(pipe, &format!("blk.{l}.hc_ffn"), res, b, true)?;
        let out = self.moe(sc, src, pipe, chunk, l, &x, b)?;
        combine(res, &out, &w, d);
        Ok(())
    }

    /// Per-layer n-gram embeddings: gated per stream by how well they match it, then smoothed by a
    /// dilated causal convolution; both are added to the streams.
    fn ple_layer(&mut self, pipe: &mut Pipe, l: usize, emb: &[f32], res: &mut [f32], b: usize) -> R<()> {
        let (d, hc, eps) = (self.c.d, self.c.hc, self.c.eps);
        let (kern, dil) = self.c.ple.as_ref().map_or((0, 0), |p| (p.kern, p.ngram));
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let width = hc * d;
        let ea = Acts::new(emb.to_vec(), d, b);
        let mut key = self.mm(pipe, &p("ple_key"), &ea, width)?;
        let value = self.mm(pipe, &p("ple_value"), &ea, d)?;
        let conv = dense(self.g, pipe, &p("ple_conv1d"))?;
        stream_norm(&mut key, self.nrm(&p("ple_norm_key"))?, d, eps);
        let mut query = res.to_vec();
        stream_norm(&mut query, self.nrm(&p("ple_norm_query"))?, d, eps);
        let mut gated = vec![0f32; b * width];
        for (i, (g, (k, q))) in gated.chunks_exact_mut(d).zip(key.chunks_exact(d).zip(query.chunks_exact(d))).enumerate() {
            let s = dot(k, q) / (d as f32).sqrt();
            let s = if s == 0.0 { 0.0 } else { s.signum() * s.abs().max(1e-6).sqrt() };
            let gate = sigmoid(s);
            g.iter_mut().zip(&value[i / hc * d..][..d]).for_each(|(g, v)| *g = v * gate);
        }
        let mut normed = gated.clone();
        stream_norm(&mut normed, self.nrm(&p("ple_norm_conv"))?, d, eps);
        let hist = self.ple_hist.len() / width;
        let mut full = std::mem::take(&mut self.ple_hist);
        full.extend_from_slice(&normed);
        for t in 0..b {
            for ch in 0..width {
                let y: f32 = (0..kern).map(|j| conv[ch * kern + j] * full[(t + hist - (kern - 1 - j) * dil) * width + ch]).sum();
                res[t * width + ch] += gated[t * width + ch] + silu(y);
            }
        }
        self.ple_hist = full.split_off(b * width);
        Ok(())
    }

    /// Gated delta-rule linear attention: causal conv, then per value head one decayed delta-rule
    /// update and read per token, RMS norm and a sigmoid gate.
    fn linear(&mut self, pipe: &mut Pipe, l: usize, x: &[f32], b: usize) -> R<Vec<f32>> {
        let c = &self.c;
        let (d, khd, nk, nv, kern, eps) = (c.d, c.khd, c.nk, c.nv, c.conv, c.eps);
        let (kd, vd) = (nk * khd, nv * khd);
        let cd = 2 * kd + vd;
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);
        let (mut qkv, mut z) = (vec![], vec![]);
        if self.has(&p("attn_qkv_gate")) {
            for r in self.mm(pipe, &p("attn_qkv_gate"), &xa, cd + vd)?.chunks_exact(cd + vd) {
                qkv.extend_from_slice(&r[..cd]);
                z.extend_from_slice(&r[cd..]);
            }
        } else {
            qkv = self.mm(pipe, &p("attn_qkv"), &xa, cd)?;
            z = self.mm(pipe, &p("attn_gate"), &xa, vd)?;
        }
        let w = dense(self.g, pipe, &p("ssm_conv1d"))?;
        let (beta, alpha) = if self.has(&p("ssm_beta_alpha")) {
            let ba = self.mm(pipe, &p("ssm_beta_alpha"), &xa, 2 * nv)?;
            (ba.chunks_exact(2 * nv).flat_map(|r| r[..nv].to_vec()).collect(), ba.chunks_exact(2 * nv).flat_map(|r| r[nv..].to_vec()).collect::<Vec<f32>>())
        } else {
            (self.mm(pipe, &p("ssm_beta"), &xa, nv)?, self.mm(pipe, &p("ssm_alpha"), &xa, nv)?)
        };
        let beta: Vec<f32> = beta.iter().map(|&v: &f32| sigmoid(v)).collect();
        let (dt, a) = (self.nrm(&format!("blk.{l}.ssm_dt.bias"))?, self.nrm(&format!("blk.{l}.ssm_a"))?);
        let decay: Vec<f32> = alpha.iter().enumerate().map(|(i, &v)| (softplus(v + dt[i % nv]) * a[i % nv]).exp()).collect();

        let spill = self.state_path(l);
        self.recr[l].load(spill.as_deref(), (kern - 1) * cd, nv * khd * khd)?;
        // causal depthwise conv over [history | new inputs], then SiLU
        let mut full = std::mem::take(&mut self.recr[l].conv);
        full.extend_from_slice(&qkv);
        for t in 0..b {
            for ch in 0..cd {
                let y: f32 = (0..kern).map(|j| w[ch * kern + j] * full[(t + j) * cd + ch]).sum();
                qkv[t * cd + ch] = silu(y);
            }
        }
        self.recr[l].conv = full.split_off(b * cd);
        for r in qkv.chunks_exact_mut(cd) {
            r[..2 * kd].chunks_exact_mut(khd).for_each(|h| l2_unit(h, eps));
        }

        // value heads are independent: run each through the whole block, heads spread over threads
        let scale = (khd as f32).sqrt().recip();
        let head = |h: usize, m: &mut [f32], o: &mut [f32]| {
            for (t, o) in o.chunks_exact_mut(khd).enumerate() {
                let r = &qkv[t * cd..(t + 1) * cd];
                let (q, k) = (&r[(h % nk) * khd..][..khd], &r[kd + (h % nk) * khd..][..khd]);
                delta_step(m, decay[t * nv + h], k, &r[2 * kd + h * khd..][..khd], beta[t * nv + h]);
                o.iter_mut().zip(m.chunks_exact(khd)).for_each(|(o, row)| *o = dot(row, q) * scale);
            }
        };
        let per = nv.div_ceil(self.o.threads.max(1));
        let mut by_head = vec![0f32; nv * b * khd];
        std::thread::scope(|s| {
            for (ci, (m, o)) in self.recr[l].s.chunks_mut(per * khd * khd).zip(by_head.chunks_mut(per * b * khd)).enumerate() {
                let head = &head;
                s.spawn(move || {
                    for (i, (m, o)) in m.chunks_mut(khd * khd).zip(o.chunks_mut(b * khd)).enumerate() {
                        head(ci * per + i, m, o);
                    }
                });
            }
        });
        self.recr[l].save(spill.as_deref())?;

        let gain = self.nrm(&p("ssm_norm"))?;
        let mut out = vec![0f32; b * vd];
        for t in 0..b {
            for h in 0..nv {
                let o = &mut out[t * vd + h * khd..][..khd];
                o.copy_from_slice(&by_head[(h * b + t) * khd..][..khd]);
                rms(o, khd, Some(gain), eps);
            }
        }
        out.iter_mut().zip(&z).for_each(|(o, z)| *o *= sigmoid(*z));
        self.mm(pipe, &p("ssm_out"), &Acts::new(out, vd, b), d)
    }

    /// Grouped-query attention with a sigmoid gate per head, over the cells the indexer selects.
    fn attention(&mut self, pipe: &mut Pipe, l: usize, x: &[f32], b: usize, selecting: bool) -> R<Vec<f32>> {
        let c = &self.c;
        let (d, nh, nkv, hd, eps, pool) = (c.d, c.nh, c.nkv, c.hd, c.eps, c.pool[l]);
        let (ih, id, pos0) = (c.ix_h, c.ix_d, self.pos);
        let rd = 2 * c.inv.len();
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);
        let qg = self.mm(pipe, &p("attn_q"), &xa, nh * 2 * hd)?; // per head [query | gate]
        let mut k = self.mm(pipe, &p("attn_k"), &xa, nkv * hd)?;
        let v = self.mm(pipe, &p("attn_v"), &xa, nkv * hd)?;
        let (mut ik, mut iq) = (vec![], vec![]);
        if pool > 0 {
            ik = self.mm(pipe, &p("indexer.k_proj"), &xa, id)?;
            if selecting {
                iq = self.mm(pipe, &p("indexer.q_proj"), &xa, ih * id)?;
            }
        }
        let (mut q, mut gate) = (vec![], vec![]);
        for r in qg.chunks_exact(2 * hd) {
            q.extend_from_slice(&r[..hd]);
            gate.extend_from_slice(&r[hd..]);
        }
        rms(&mut q, hd, Some(self.nrm(&p("attn_q_norm"))?), eps);
        rms(&mut k, hd, Some(self.nrm(&p("attn_k_norm"))?), eps);
        for i in 0..b {
            q[i * nh * hd..(i + 1) * nh * hd].chunks_exact_mut(hd).for_each(|r| rope(&mut r[..rd], pos0 + i, &c.inv));
            k[i * nkv * hd..(i + 1) * nkv * hd].chunks_exact_mut(hd).for_each(|r| rope(&mut r[..rd], pos0 + i, &c.inv));
        }
        for i in 0..b {
            self.kv[l].as_mut().unwrap().push(&k[i * nkv * hd..(i + 1) * nkv * hd], &v[i * nkv * hd..(i + 1) * nkv * hd])?;
        }
        if pool > 0 {
            // a block's key is the mean of its raw keys, rotated to its first position
            let gain = self.nrm(&p("indexer.k_norm"))?.to_vec();
            for (i, raw) in ik.chunks_exact(id).enumerate() {
                self.tail[l].extend_from_slice(raw);
                if self.tail[l].len() == pool * id {
                    let mut key = vec![0f32; id];
                    for r in self.tail[l].chunks_exact(id) {
                        key.iter_mut().zip(r).for_each(|(a, b)| *a += b / pool as f32);
                    }
                    rms(&mut key, id, Some(&gain), eps);
                    rope(&mut key[..rd], pos0 + i + 1 - pool, &self.c.inv);
                    self.pools[l].as_mut().unwrap().push(&key, &[])?;
                    self.tail[l].clear();
                }
            }
        }
        if !iq.is_empty() {
            rms(&mut iq, id, Some(self.nrm(&p("indexer.q_norm"))?), eps);
            for (i, t) in iq.chunks_exact_mut(ih * id).enumerate() {
                t.chunks_exact_mut(id).for_each(|r| rope(&mut r[..rd], pos0 + i, &self.c.inv));
            }
        }

        let c = &self.c;
        let block = ((self.o.mem / 16) / (nkv * hd * 8)).clamp(16, 1024);
        let at = Attn { nh, nkv, hk: hd, hv: hd, scale: (hd as f32).sqrt().recip(), sinks: None, block, threads: self.o.threads };
        let kv = &**self.kv[l].as_ref().unwrap();
        let mut ctx = vec![0f32; b * nh * hd];
        for i in 0..b {
            let pos = pos0 + i;
            let n_top = if pool > 0 { c.ix_k / pool } else { 0 };
            let cells = if pool > 0 && (pos + 1) / pool > n_top {
                let (mut pooled, mut none) = (vec![], vec![]);
                self.pools[l].as_ref().unwrap().read(0, (pos + 1) / pool, &mut pooled, &mut none)?;
                Some(select(&iq[i * ih * id..(i + 1) * ih * id], &pooled, n_top, pool, pos))
            } else {
                None
            };
            let sel = cells.as_deref().map_or(Sel::Range(0, pos), Sel::List);
            attend(kv, &at, &q[i * nh * hd..(i + 1) * nh * hd], &sel, &mut ctx[i * nh * hd..(i + 1) * nh * hd])?;
        }
        ctx.iter_mut().zip(&gate).for_each(|(c, g)| *c *= sigmoid(*g));
        self.mm(pipe, &p("attn_output"), &Acts::new(ctx, nh * hd, b), d)
    }

    /// Softmax router over the experts (top `nu`, renormalised) plus a sigmoid-gated shared expert.
    #[allow(clippy::too_many_arguments)]
    fn moe<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, src: &'s dyn Source, pipe: &mut Pipe, chunk: usize, l: usize, x: &[f32], b: usize) -> R<Vec<f32>>
    where
        'a: 's,
    {
        let (d, ne, nu, ffe) = (self.c.d, self.c.ne, self.c.nu, self.c.ffe);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);
        let lg = self.mm(pipe, &p("ffn_gate_inp"), &xa, ne)?;
        let mut by: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for (i, r) in lg.chunks_exact(ne).enumerate() {
            let m = r.iter().fold(f32::MIN, |m, v| m.max(*v));
            let pr: Vec<f32> = r.iter().map(|v| (v - m).exp()).collect(); // the normaliser cancels below
            let mut ix: Vec<usize> = (0..ne).collect();
            ix.sort_by(|&a, &c| pr[c].total_cmp(&pr[a]).then(a.cmp(&c)));
            ix.truncate(nu);
            let z: f32 = ix.iter().map(|&e| pr[e]).sum();
            for &e in &ix {
                by.entry(e).or_default().push((i, pr[e] / z));
            }
        }
        let (gn, un, dn) = (p("ffn_gate_exps"), p("ffn_up_exps"), p("ffn_down_exps"));
        let mut jobs = vec![];
        for &e in by.keys() {
            for n in [&gn, &un, &dn] {
                let rows = self.g.t(n)?.rows() / ne;
                jobs.push(Job { name: format!("{n}@{e}"), ..self.job(n, e * rows, Some(rows))? });
            }
        }
        self.expert_loads += by.len() as u64;
        let mut ep = Pipe::new(sc, src, jobs, chunk, self.o.conns.max(1));

        // the shared expert while the routed ones stream in
        let ffs = self.g.t(&p("ffn_gate_shexp"))?.rows();
        let mut act = self.mm(pipe, &p("ffn_gate_shexp"), &xa, ffs)?;
        let up = self.mm(pipe, &p("ffn_up_shexp"), &xa, ffs)?;
        act.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
        let mut out = self.mm(pipe, &p("ffn_down_shexp"), &Acts::new(act, ffs, b), d)?;
        let router = self.nrm(&p("ffn_gate_inp_shexp"))?;
        for (o, r) in out.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
            let g = sigmoid(dot(router, r));
            o.iter_mut().for_each(|o| *o *= g);
        }
        for (e, toks) in &by {
            let sub: Vec<f32> = toks.iter().flat_map(|&(t, _)| x[t * d..(t + 1) * d].iter().copied()).collect();
            let sa = Acts::new(sub, d, toks.len());
            let mut act = self.mm(&mut ep, &format!("{gn}@{e}"), &sa, ffe)?;
            let up = self.mm(&mut ep, &format!("{un}@{e}"), &sa, ffe)?;
            act.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
            let y = self.mm(&mut ep, &format!("{dn}@{e}"), &Acts::new(act, ffe, toks.len()), d)?;
            for (ti, &(t, w)) in toks.iter().enumerate() {
                out[t * d..(t + 1) * d].iter_mut().zip(&y[ti * d..(ti + 1) * d]).for_each(|(a, y)| *a += w * y);
            }
        }
        self.waited += ep.waited;
        Ok(out)
    }
}

impl Engine for Model<'_> {
    fn pass(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        self.run(toks, logits)
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn reset(&mut self) -> R<()> {
        for st in self.kv.iter_mut().chain(self.pools.iter_mut()).flatten() {
            st.clear()?;
        }
        self.recr.iter_mut().for_each(|r| *r = Recurrent::default());
        self.tail.iter_mut().for_each(Vec::clear);
        self.ple_hist.fill(0.0);
        self.recent.clear();
        self.pos = 0;
        Ok(())
    }
    fn block(&self) -> usize {
        self.max_tokens()
    }
    fn stats(&self) -> Stats {
        Stats { waited: self.waited, experts: self.expert_loads, resident: self.norms.values().map(|v| v.len() * 4).sum() }
    }
    fn check(&self) -> R<String> {
        let c = &self.c;
        let mut jobs = vec![];
        let mut experts = 0u64;
        for l in 0..c.nl {
            self.layer_jobs(l, true, &mut jobs)?;
            let p = |s: &str| format!("blk.{l}.{s}.weight");
            let mut need = vec![p("hc_attn_norm"), p("hc_ffn_norm"), p("ffn_gate_inp_shexp")];
            if c.recr[l] {
                need.extend([p("ssm_norm"), format!("blk.{l}.ssm_a"), format!("blk.{l}.ssm_dt.bias")]);
            } else {
                need.extend([p("attn_q_norm"), p("attn_k_norm")]);
                if c.pool[l] > 0 {
                    need.extend([p("indexer.q_norm"), p("indexer.k_norm")]);
                }
            }
            if c.ple.as_ref().is_some_and(|x| x.layer == l) {
                need.extend([p("ple_norm_key"), p("ple_norm_query"), p("ple_norm_conv")]);
            }
            for n in need {
                self.nrm(&n)?;
            }
            for n in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                let t = self.g.t(&p(n))?;
                experts += c.nu as u64 * (t.rows() / c.ne * t.row_bytes()) as u64;
            }
        }
        self.g.t("token_embd.weight")?;
        if c.ple.is_some() {
            self.g.t("per_layer_token_embd.weight")?;
        }
        self.nrm("output_hc_norm.weight")?;
        self.head_jobs(&mut jobs)?;
        let dense: u64 = jobs.iter().map(|j| (j.rows * j.row_bytes) as u64).sum();
        let gb = |x: u64| x as f64 / 1e9;
        let linear = c.recr[..c.nl].iter().filter(|&&r| r).count();
        Ok(format!("qwen4exp ok: {} layers ({linear} linear, {} sparse attention); a decoded token reads ~{:.1} GB ({:.1} GB dense + {:.1} GB routed experts)", c.nl, c.nl - linear, gb(dense + experts), gb(dense), gb(experts)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ple() -> Ple {
        Ple { layer: 0, dim: 4, ngram: 3, per: 2, kern: 4, eos: 9, mult: vec![23703573157769, 20109073645365, 8052911324071], off: vec![0, 101, 204, 311], size: vec![101, 103, 107, 109] }
    }

    #[test]
    fn ngram_context_is_cut_at_end_of_text_and_at_the_start() {
        let p = ple();
        let last = |recent: &[u32], toks: &[u32]| ple_rows(&p, recent, toks)[(toks.len() - 1) * 4..].to_vec();
        assert_eq!(last(&[], &[5, 9, 7]), last(&[], &[6, 9, 7]), "nothing before an end of text matters");
        assert_eq!(last(&[], &[9, 7]), last(&[], &[7]), "a missing predecessor reads as end of text");
        assert_eq!(last(&[3, 5], &[7]), last(&[], &[3, 5, 7]), "earlier blocks count");
        assert_ne!(last(&[3, 5], &[7]), last(&[4, 5], &[7]), "two predecessors back still matters");
        // 2-grams only see one predecessor
        assert_eq!(last(&[3, 5], &[7])[..2], last(&[4, 5], &[7])[..2]);
        // the end-of-text token itself keeps its own context
        assert_ne!(last(&[3, 5], &[9]), last(&[4, 6], &[9]));
        for (h, r) in ple_rows(&p, &[], &[1, 2, 3]).iter().enumerate() {
            assert!(*r >= p.off[h % 4] && *r < p.off[h % 4] + p.size[h % 4]);
        }
    }

    #[test]
    fn selection_keeps_the_best_blocks_and_the_open_tail() {
        // blocks of 2 cells with 1-head 2-d keys; position 8 leaves cell 8 in the open block
        let pooled = [1.0, 0.0, 0.0, 1.0, 3.0, 0.0, -5.0, 0.0];
        assert_eq!(select(&[1.0, 0.0], &pooled, 2, 2, 8), [0, 1, 4, 5, 8]);
    }

    #[test]
    fn streams_are_normed_and_recombined_on_their_own() {
        let mut x = vec![3.0, 4.0, 0.0, 2.0]; // one token, two streams of 2
        stream_norm(&mut x, &[1.0, 1.0, 2.0, 2.0], 2, 0.0);
        assert!((x[0] - 3.0 / 12.5f32.sqrt()).abs() < 1e-6 && (x[3] - 2.0 * 2.0 / 2f32.sqrt()).abs() < 1e-6);
        let mut res = vec![1.0; 4];
        combine(&mut res, &[10.0, 20.0], &[1.0, 0.5], 2);
        assert_eq!(res, [11.0, 21.0, 6.0, 11.0]);
    }

    #[test]
    fn chat_skips_thinking() {
        let out = chat(&[Msg::new("user", "Hi"), Msg::new("assistant", " Hello "), Msg::new("user", "Bye")]);
        assert_eq!(out, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think></think>");
    }
}
