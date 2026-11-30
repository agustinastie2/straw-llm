//! DeepSeek-V4.1-Flash (GGUF arch `deepseek41`), ported from the reference `inference/model.py`.
//!
//! Residual stream of `hc` parallel copies (hyper-connections, Sinkhorn-mixed); MQA attention with
//! low-rank q and a grouped low-rank output; a sliding window of raw KV plus top-k *compressed* KV
//! rows picked by an indexer; sqrt-softplus routed MoE with one shared expert; n-gram "engram"
//! lookups written into the stream. Only the experts a block routes to are ever fetched.
use super::{Attn, Engine, Entry, KvStore, Msg, Opts, Sel, Stats, attend_parts, kv_store, mm, rms, rope_pairs, sigmoid, softplus};
use crate::gguf::{Gguf, Job, Pipe, R, Source, par_read};
use crate::quant::{Acts, dequant_row, matmul};
use std::collections::{BTreeMap, HashMap};
use std::thread::Scope;
use std::time::Duration;

pub const ENTRY: Entry = Entry {
    arch: "deepseek41",
    about: "DeepSeek V4.1 Flash (384 experts, hyper-connections, compressed sparse attention, engram)",
    chat,
    eos: &[1],
    load,
};

/// `<｜begin▁of▁sentence｜>[system]<｜User｜>…<｜Assistant｜></think>…<｜end▁of▁sentence｜>…` (non-thinking mode).
/// The single-turn form is verified; earlier assistant turns follow the same pattern and are best-effort.
fn chat(msgs: &[Msg]) -> String {
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    let sys: Vec<&str> = msgs.iter().filter(|m| matches!(m.role.as_str(), "system" | "developer")).map(|m| m.content.trim()).collect();
    out.push_str(&sys.join("\n\n"));
    for m in msgs.iter().filter(|m| !matches!(m.role.as_str(), "system" | "developer")) {
        match m.role.as_str() {
            "assistant" => out.push_str(&format!("<｜Assistant｜></think>{}<｜end▁of▁sentence｜>", m.content.trim())),
            _ => out.push_str(&format!("<｜User｜>{}", m.content.trim())),
        }
    }
    out.push_str("<｜Assistant｜></think>");
    out
}

fn load<'a>(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Box<dyn Engine + 'a>> {
    Ok(Box::new(Model::load(src, g, o)?))
}

struct Cfg {
    nl: usize,
    d: usize,
    nh: usize,
    hd: usize,
    rd: usize,
    qlr: usize,
    og: usize,
    olr: usize,
    win: usize,
    ne: usize,
    nu: usize,
    ffe: usize,
    rscale: f32,
    rnorm: bool,
    clamp: Vec<f32>,
    clamp_sh: Vec<f32>,
    ix_h: usize,
    ix_d: usize,
    ix_k: usize,
    ratios: Vec<usize>,
    kv_src: Vec<i64>,
    is_kv: Vec<bool>,
    is_ix: Vec<bool>,
    cand: i64,
    cand_blocks: usize,
    cand_bs: usize,
    hc: usize,
    sink_iters: usize,
    hc_eps: f32,
    eps: f32,
    eng: Vec<usize>,
    ngram: usize,
    eheads: usize,
    ehd: usize,
    mult: Vec<u64>,
    offs: Vec<u64>,
    primes: Vec<u64>,
    pad: usize,
    tmap: Vec<i64>,
}

impl Cfg {
    fn load(g: &Gguf) -> R<Cfg> {
        let k = |s: &str| format!("deepseek41.{s}");
        let n = |s: &str| g.num(&k(s));
        let u = |s: &str| n(s).map(|x| x as usize);
        let nl = u("block_count")?;
        let list = |s: &str| -> Vec<usize> { g.nums(&k(s)).map(|v| v.iter().map(|&x| x as usize).collect()).unwrap_or_default() };
        let ratios = list("attention.compress_ratios");
        let (kv_list, ix_list) = (list("attention.kv_source_layers"), list("attention.indexer.source_layers"));
        let per = |s: &str| g.nums(&k(s)).map(|v| v.iter().map(|&x| x as f32).collect::<Vec<_>>());
        let clamp = per("swiglu_clamp_exp").unwrap_or_else(|_| vec![0.0; nl]);
        let clamp_sh = per("swiglu_clamp_shexp").unwrap_or_else(|_| clamp.clone());
        if ratios.len() < nl {
            return Err("compress_ratios is shorter than block_count".into());
        }
        // each compressed layer reads the KV / top-k rows of the latest source layer at or before it
        let mut kv_src = vec![-1i64; nl];
        let (mut last_kv, mut last_ix) = (-1i64, -1i64);
        for l in 0..nl {
            if kv_list.contains(&l) {
                last_kv = l as i64;
            }
            if ix_list.contains(&l) {
                last_ix = l as i64;
            }
            if ratios[l] > 0 {
                if last_kv < 0 || last_ix < last_kv {
                    return Err(format!("layer {l}: compress ratio {} without a kv/index source", ratios[l]).into());
                }
                kv_src[l] = last_kv;
            }
        }
        let eng = list("ple.layers");
        let ngram = u("ple.ngram_size").unwrap_or(0);
        let tmap = g.nums(&k("engram.token_map")).map(|v| v.iter().map(|&x| x as i64).collect()).unwrap_or_default();
        let u64s = |s: &str| g.nums(&k(s)).map(|v| v.iter().map(|&x| x as u64).collect::<Vec<_>>()).unwrap_or_default();
        Ok(Cfg {
            nl,
            d: u("embedding_length")?,
            nh: u("attention.head_count")?,
            hd: u("attention.key_length")?,
            rd: u("rope.dimension_count")?,
            qlr: u("attention.q_lora_rank")?,
            og: u("attention.output_group_count")?,
            olr: u("attention.output_lora_rank")?,
            win: u("attention.sliding_window")?,
            ne: u("expert_count")?,
            nu: u("expert_used_count")?,
            ffe: u("expert_feed_forward_length")?,
            rscale: n("expert_weights_scale")? as f32,
            rnorm: n("expert_weights_norm").map_or(true, |x| x != 0.0),
            clamp,
            clamp_sh,
            ix_h: u("attention.indexer.head_count")?,
            ix_d: u("attention.indexer.key_length")?,
            ix_k: u("attention.indexer.top_k")?,
            is_kv: (0..nl).map(|l| kv_list.contains(&l)).collect(),
            is_ix: (0..nl).map(|l| ix_list.contains(&l)).collect(),
            ratios,
            kv_src,
                    cand: n("attention.indexer.candidate_source_layer").map_or(-1, |x| x as i64),
            cand_blocks: u("attention.indexer.candidate_top_k_blocks").unwrap_or(0),
            cand_bs: u("attention.indexer.candidate_block_size").unwrap_or(1).max(1),
            hc: u("hyper_connection.count")?,
            sink_iters: u("hyper_connection.sinkhorn_iterations")?,
            hc_eps: n("hyper_connection.epsilon")? as f32,
            eps: n("attention.layer_norm_rms_epsilon")? as f32,
            eheads: u("ple.heads_per_ngram").unwrap_or(0),
            ehd: u("embedding_length_per_layer_input").unwrap_or(0),
            mult: u64s("ple.layer_multipliers"),
            offs: u64s("ple.head_offsets"),
            primes: u64s("ple.head_vocab_sizes"),
            pad: u("engram.pad_token_id").unwrap_or(0),
            tmap,
            eng,
            ngram,
        })
    }
    fn cols(&self) -> usize {
        self.ngram.saturating_sub(1) * self.eheads
    }
}

pub struct Model<'a> {
    src: &'a dyn Source,
    g: &'a Gguf,
    o: Opts,
    c: Cfg,
    norms: HashMap<String, Vec<f32>>,
    win: Vec<Box<dyn KvStore>>,
    comp: Vec<Option<Box<dyn KvStore>>>,
    ik: Vec<Option<Box<dyn KvStore>>>,
    cstate: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    inv: [Vec<f32>; 2], // [plain rope, YaRN rope for compressed layers]
    hist: Vec<u32>,
    pos: usize,
    waited: Duration,
    expert_loads: u64,
}

/// Rotary frequencies for `rd` dims; `yarn` = (factor, original context, beta_fast, beta_slow).
fn rope_table(rd: usize, base: f64, yarn: Option<(f64, f64, f64, f64)>) -> Vec<f32> {
    let mut f: Vec<f64> = (0..rd / 2).map(|i| 1.0 / base.powf(2.0 * i as f64 / rd as f64)).collect();
    if let Some((factor, orig, bf, bs)) = yarn {
        let corr = |rot: f64| rd as f64 * (orig / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
        let low = corr(bf).floor().max(0.0);
        let high = corr(bs).ceil().min(rd as f64 - 1.0);
        for (i, x) in f.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *x = *x / factor * (1.0 - smooth) + *x * smooth;
        }
    }
    f.into_iter().map(|x| x as f32).collect()
}

/// Split one token's hyper-connection mixes into (pre, post, comb) with Sinkhorn normalisation.
fn hc_split(m: &[f32], scale: &[f32], base: &[f32], hc: usize, iters: usize, eps: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let pre = (0..hc).map(|j| sigmoid(m[j] * scale[0] + base[j]) + eps).collect();
    let post = (0..hc).map(|j| 2.0 * sigmoid(m[hc + j] * scale[1] + base[hc + j])).collect();
    let mut c: Vec<f32> = (0..hc * hc).map(|i| m[2 * hc + i] * scale[2] + base[2 * hc + i]).collect();
    for r in c.chunks_exact_mut(hc) {
        let mx = r.iter().fold(f32::MIN, |a, b| a.max(*b));
        r.iter_mut().for_each(|x| *x = (*x - mx).exp());
        let s: f32 = r.iter().sum();
        r.iter_mut().for_each(|x| *x = *x / s + eps);
    }
    let col = |c: &mut [f32]| {
        let sums: Vec<f32> = (0..hc).map(|k| (0..hc).map(|j| c[j * hc + k]).sum()).collect();
        for j in 0..hc {
            for k in 0..hc {
                c[j * hc + k] /= sums[k] + eps;
            }
        }
    };
    col(&mut c);
    for _ in 1..iters {
        for r in c.chunks_exact_mut(hc) {
            let s: f32 = r.iter().sum();
            r.iter_mut().for_each(|x| *x /= s + eps);
        }
        col(&mut c);
    }
    (pre, post, c)
}

/// Engram hash ids for one token: `cols` row indices into the table (see `engram.py`).
fn engram_hash(c: &Cfg, e: usize, hist: &[u32], pos: usize) -> Vec<usize> {
    let cid = |t: u32| c.tmap.get(t as usize).copied().unwrap_or(-1);
    let pad = c.tmap.get(c.pad).copied().unwrap_or(0) as u64;
    let mut toks = vec![0u64; c.ngram];
    let mut blocked = false;
    for s in 0..c.ngram {
        let id = if pos < s { -1 } else { cid(hist[pos - s]) };
        blocked |= id < 0;
        toks[s] = if blocked { pad } else { id as u64 };
    }
    let mult = &c.mult[e * c.ngram..];
    let mut rolling = toks[0].wrapping_mul(mult[0]);
    let mut out = vec![];
    for o in 1..c.ngram {
        rolling ^= toks[o].wrapping_mul(mult[o]);
        for h in 0..c.eheads {
            let col = (o - 1) * c.eheads + h;
            out.push((rolling % c.primes[e * c.cols() + col] + c.offs[e * c.cols() + col]) as usize);
        }
    }
    out
}

/// Level one of the two-level top-k: mark the positions inside the `blocks` best blocks (the block
/// holding the newest visible position is always kept).
fn candidate_mask(scores: &[f32], blocks: usize, bs: usize) -> Vec<bool> {
    let n = scores.len();
    let nb = n.div_ceil(bs);
    let mut bsc: Vec<f32> = (0..nb).map(|b| scores[b * bs..((b + 1) * bs).min(n)].iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b))).collect();
    if n > 0 {
        bsc[(n - 1) / bs] = f32::INFINITY;
    }
    let mut ix: Vec<usize> = (0..nb).collect();
    ix.sort_by(|&a, &b| bsc[b].total_cmp(&bsc[a]).then(a.cmp(&b)));
    let mut keep = vec![false; nb];
    for &b in ix.iter().take(blocks) {
        keep[b] = bsc[b] > f32::NEG_INFINITY;
    }
    (0..n).map(|i| keep[i / bs]).collect()
}

impl<'a> Model<'a> {
    pub fn load(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Model<'a>> {
        let c = Cfg::load(g)?;
        let names: Vec<&String> = g.tensors.iter().filter(|(n, t)| t.ty == 0 && (t.dims.len() == 1 || n.contains("engram_gate"))).map(|(n, _)| n).collect();
        let reqs: Vec<_> = names.iter().map(|n| (g.tensors[*n].off, g.tensors[*n].row_bytes() * g.tensors[*n].rows())).collect();
        let data = par_read(src, &reqs, 16)?;
        let norms = names
            .into_iter()
            .zip(data)
            .map(|(n, d)| (n.clone(), d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()))
            .collect::<HashMap<String, Vec<f32>>>();
        let yarn = (g.num("deepseek41.rope.scaling.factor")?, g.num("deepseek41.rope.scaling.original_context_length")?, g.num("deepseek41.rope.scaling.yarn_beta_fast")?, g.num("deepseek41.rope.scaling.yarn_beta_slow")?);
        let inv = [rope_table(c.rd, g.num("deepseek41.rope.freq_base")?, None), rope_table(c.rd, g.num("deepseek41.attention.compress_rope_freq_base")?, Some(yarn))];
        let mk = |name: String, kd, vd| kv_store(&o, &name, kd, vd);
        let win = (0..c.nl).map(|l| mk(format!("ds-win-{l}"), c.hd, c.hd)).collect::<R<Vec<_>>>()?;
        let comp = (0..c.nl).map(|l| c.is_kv[l].then(|| mk(format!("ds-comp-{l}"), c.hd, c.hd)).transpose()).collect::<R<Vec<_>>>()?;
        let ik = (0..c.nl).map(|l| c.is_kv[l].then(|| mk(format!("ds-ik-{l}"), c.ix_d, 0)).transpose()).collect::<R<Vec<_>>>()?;
        let cstate = (0..c.nl).map(|l| (c.is_kv[l] && c.ratios[l] > 1).then(|| (vec![0f32; c.ratios[l] * c.hd], vec![0f32; c.ratios[l] * c.hd]))).collect();
        Ok(Model { src, g, o, c, norms, win, comp, ik, cstate, inv, hist: vec![], pos: 0, waited: Duration::ZERO, expert_loads: 0 })
    }

    fn nrm(&self, name: &str) -> R<&[f32]> {
        self.norms.get(name).map(|v| &v[..]).ok_or_else(|| format!("missing tensor {name}").into())
    }

    fn job(&self, name: &str, r0: usize, rows: Option<usize>) -> R<Job> {
        let t = self.g.t(name.split('@').next().unwrap())?;
        let rb = t.row_bytes();
        Ok(Job { name: name.into(), off: t.off + (r0 * rb) as u64, rows: rows.unwrap_or(t.rows()), row_bytes: rb })
    }

    fn mm(&self, pipe: &mut Pipe, name: &str, a: &Acts, rows: usize) -> R<Vec<f32>> {
        mm(self.g, self.o.threads, pipe, name, a, rows)
    }

    /// The main pipe's weight jobs for layer `l`, in exactly the order `layer()` consumes them.
    fn layer_jobs(&self, l: usize, jobs: &mut Vec<Job>) -> R<()> {
        let c = &self.c;
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let mut push = |n: String| -> R<()> {
            jobs.push(self.job(&n, 0, None)?);
            Ok(())
        };
        if c.eng.contains(&l) {
            push(p("engram_kv"))?;
        }
        push(p("hc_attn_fn"))?;
        push(p("attn_q_a"))?;
        push(p("attn_q_b"))?;
        push(p("attn_kv"))?;
        if c.is_kv[l] {
            push(p("attn_compressor_kv"))?;
            if c.ratios[l] > 1 {
                push(p("attn_compressor_gate"))?;
            }
            push(p("indexer.attn_k"))?;
        }
        if c.is_ix[l] {
            push(p("indexer.attn_q_b"))?;
            push(p("indexer.proj"))?;
        }
        push(p("attn_output_a"))?;
        push(p("attn_output_b"))?;
        push(p("hc_ffn_fn"))?;
        push(p("ffn_gate_inp"))?;
        for n in ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"] {
            push(p(n))?;
        }
        Ok(())
    }

    fn max_tokens(&self) -> usize {
        let c = &self.c;
        let per_token = (c.hc * c.d * 4 + 2 * c.nh * c.hd + 4 * c.d + 3 * c.ffe + c.qlr) * 21 / 4;
        ((self.o.mem / 2) / per_token).max(1)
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
        let mut h = vec![0f32; b * hc * d];
        let mut e = vec![0f32; d];
        for i in 0..b {
            dequant_row(emb.ty, &rows[i], &mut e);
            for k in 0..hc {
                h[(i * hc + k) * d..][..d].copy_from_slice(&e);
            }
        }
        let pos0 = self.pos;
        self.hist.extend_from_slice(toks);

        let mut jobs = vec![];
        for l in 0..nl {
            self.layer_jobs(l, &mut jobs)?;
        }
        if logits {
            jobs.push(self.job("output.weight", 0, None)?);
        }
        let conns = self.o.conns.max(1);
        let chunk = (self.o.mem / 4 / (conns + 1)).max(64 << 10);
        let src = self.src;
        let out = std::thread::scope(|sc| -> R<Option<Vec<f32>>> {
            let mut pipe = Pipe::new(sc, src, jobs, chunk, conns);
            // the first attention block collapses with an identity pre-mix (copy 0)
            let mut pre_mix = vec![0f32; b * hc];
            (0..b).for_each(|i| pre_mix[i * hc] = 1.0);
            let mut sh = Shared { tk: vec![vec![]; b], cand: vec![vec![]; b] };
            for l in 0..nl {
                self.layer(sc, l, &mut pipe, chunk, &mut h, &mut pre_mix, &mut sh, b, pos0)?;
            }
            self.waited += pipe.waited;
            if !logits {
                return Ok(None);
            }
            let i = b - 1;
            let mut x = self.hc_pre(&h[i * hc * d..(i + 1) * hc * d], &pre_mix[i * hc..(i + 1) * hc]);
            rms(&mut x, d, Some(self.nrm("output_norm.weight")?), self.c.eps);
            let a = Acts::new(x, d, 1);
            let lg = self.mm(&mut pipe, "output.weight", &a, self.g.t("output.weight")?.rows())?;
            self.waited += pipe.waited;
            Ok(Some(lg))
        })?;
        self.pos += b;
        let keep = self.pos.saturating_sub(self.c.win);
        for l in 0..nl {
            self.win[l].trim(keep)?;
        }
        Ok(out)
    }

    fn hc_pre(&self, h: &[f32], pre: &[f32]) -> Vec<f32> {
        let d = self.c.d;
        let mut y = vec![0f32; d];
        for (c, p) in pre.iter().enumerate() {
            y.iter_mut().zip(&h[c * d..(c + 1) * d]).for_each(|(y, x)| *y += p * x);
        }
        y
    }

    /// New stream copy `k` = post[k] * x + sum_a comb[a][k] * resid[a].
    fn hc_post(&self, x: &[f32], resid: &[f32], post: &[f32], comb: &[f32]) -> Vec<f32> {
        let (d, hc) = (self.c.d, self.c.hc);
        let mut y = vec![0f32; hc * d];
        for k in 0..hc {
            for dd in 0..d {
                let mut s = post[k] * x[dd];
                for a in 0..hc {
                    s += comb[a * hc + k] * resid[a * d + dd];
                }
                y[k * d + dd] = s;
            }
        }
        y
    }

    /// Hyper-connection coefficients (pre, post, comb) for every token of the block.
    fn hc_mixes(&self, pipe: &mut Pipe, l: usize, which: &str, h: &[f32], b: usize) -> R<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let c = &self.c;
        let (n, mix) = (c.hc * c.d, (2 + c.hc) * c.hc);
        let mut m = self.mm(pipe, &format!("blk.{l}.{which}_fn.weight"), &Acts::new(h.to_vec(), n, b), mix)?;
        let scale = self.nrm(&format!("blk.{l}.{which}_scale.weight"))?;
        let base = self.nrm(&format!("blk.{l}.{which}_base.weight"))?;
        let (mut pre, mut post, mut comb) = (vec![], vec![], vec![]);
        for i in 0..b {
            let x = &h[i * n..(i + 1) * n];
            let rs = (x.iter().map(|v| v * v).sum::<f32>() / n as f32 + c.eps).sqrt().recip();
            m[i * mix..(i + 1) * mix].iter_mut().for_each(|v| *v *= rs);
            let (p, q, k) = hc_split(&m[i * mix..(i + 1) * mix], scale, base, c.hc, c.sink_iters, c.hc_eps);
            pre.extend(p);
            post.extend(q);
            comb.extend(k);
        }
        Ok((pre, post, comb))
    }

    #[allow(clippy::too_many_arguments)]
    fn layer<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, l: usize, pipe: &mut Pipe, chunk: usize, h: &mut Vec<f32>, pre_mix: &mut Vec<f32>, sh: &mut Shared, b: usize, pos0: usize) -> R<()>
    where
        'a: 's,
    {
        let (d, hc, eps) = (self.c.d, self.c.hc, self.c.eps);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let src: &'a dyn Source = self.src;

        if let Some(e) = self.c.eng.iter().position(|&x| x == l) {
            self.engram(pipe, l, e, h, b, pos0)?;
        }

        // ---- attention sub-block
        let (apre, apost, acomb) = self.hc_mixes(pipe, l, "hc_attn", h, b)?;
        let mut x = vec![0f32; b * d];
        for i in 0..b {
            x[i * d..(i + 1) * d].copy_from_slice(&self.hc_pre(&h[i * hc * d..(i + 1) * hc * d], &pre_mix[i * hc..(i + 1) * hc]));
        }
        rms(&mut x, d, Some(self.nrm(&p("attn_norm"))?), eps);
        let ao = self.attention(pipe, l, &x, sh, b, pos0)?;
        for i in 0..b {
            let y = self.hc_post(&ao[i * d..(i + 1) * d], &h[i * hc * d..(i + 1) * hc * d], &apost[i * hc..(i + 1) * hc], &acomb[i * hc * hc..(i + 1) * hc * hc]);
            h[i * hc * d..(i + 1) * hc * d].copy_from_slice(&y);
        }

        // ---- feed-forward sub-block: its own mixes feed the *next* layer's attention
        let (fpre, fpost, fcomb) = self.hc_mixes(pipe, l, "hc_ffn", h, b)?;
        let mut x = vec![0f32; b * d];
        for i in 0..b {
            x[i * d..(i + 1) * d].copy_from_slice(&self.hc_pre(&h[i * hc * d..(i + 1) * hc * d], &apre[i * hc..(i + 1) * hc]));
        }
        rms(&mut x, d, Some(self.nrm(&p("ffn_norm"))?), eps);
        let mo = self.moe(sc, src, pipe, chunk, l, &x, b)?;
        for i in 0..b {
            let y = self.hc_post(&mo[i * d..(i + 1) * d], &h[i * hc * d..(i + 1) * hc * d], &fpost[i * hc..(i + 1) * hc], &fcomb[i * hc * hc..(i + 1) * hc * hc]);
            h[i * hc * d..(i + 1) * hc * d].copy_from_slice(&y);
        }
        *pre_mix = fpre;
        Ok(())
    }

    /// Engram: n-gram table rows -> keys/values; a normalised key.stream dot gates the value into each copy.
    fn engram(&self, pipe: &mut Pipe, l: usize, e: usize, h: &mut [f32], b: usize, pos0: usize) -> R<()> {
        let c = &self.c;
        let (d, hc, cols) = (c.d, c.hc, c.cols());
        let t = self.g.t("per_layer_token_embd.weight")?;
        let rb = t.row_bytes();
        let mut reqs = vec![];
        for i in 0..b {
            for id in engram_hash(c, e, &self.hist, pos0 + i) {
                reqs.push((t.off + (id * rb) as u64, rb));
            }
        }
        let raw = par_read(self.src, &reqs, 16)?;
        let mut rows = vec![0f32; b * cols * c.ehd];
        for (r, bytes) in raw.iter().enumerate() {
            dequant_row(t.ty, bytes, &mut rows[r * c.ehd..(r + 1) * c.ehd]);
        }
        let kv = self.mm(pipe, &format!("blk.{l}.engram_kv.weight"), &Acts::new(rows, cols * c.ehd, b), d * (hc + 1))?;
        let w = self.nrm(&format!("blk.{l}.engram_gate.weight"))?;
        for i in 0..b {
            let (key, value) = (&kv[i * d * (hc + 1)..][..hc * d], &kv[i * d * (hc + 1) + hc * d..][..d]);
            for k in 0..hc {
                let hv = &mut h[(i * hc + k) * d..][..d];
                let kk = &key[k * d..(k + 1) * d];
                let ms = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>() / d as f32;
                let rstd = (ms(hv) + c.eps).sqrt().recip() * (ms(kk) + c.eps).sqrt().recip();
                let dot = hv.iter().zip(&w[k * d..]).zip(kk).map(|((a, w), k)| a * w * k).sum::<f32>() * rstd * (d as f32).powf(-0.5);
                let gate = sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot));
                hv.iter_mut().zip(value).for_each(|(a, v)| *a += gate * v);
            }
        }
        Ok(())
    }

    /// Latent attention over (sliding window of raw KV) + (top-k compressed rows from the indexer).
    fn attention(&mut self, pipe: &mut Pipe, l: usize, x: &[f32], sh: &mut Shared, b: usize, pos0: usize) -> R<Vec<f32>> {
        let c = &self.c;
        let (d, nh, hd, rd, eps) = (c.d, c.nh, c.hd, c.rd, c.eps);
        let ratio = c.ratios[l];
        let tab = self.inv[(ratio > 0) as usize].clone();
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);

        let mut qr = self.mm(pipe, &p("attn_q_a"), &xa, c.qlr)?;
        rms(&mut qr, c.qlr, Some(self.nrm(&p("attn_q_a_norm"))?), eps);
        let qra = Acts::new(qr, c.qlr, b);
        let mut q = self.mm(pipe, &p("attn_q_b"), &qra, nh * hd)?;
        for i in 0..b {
            for hh in 0..nh {
                rope_pairs(&mut q[(i * nh + hh) * hd + hd - rd..][..rd], pos0 + i, &tab, false);
            }
        }
        let mut kv = self.mm(pipe, &p("attn_kv"), &xa, hd)?;
        rms(&mut kv, hd, Some(self.nrm(&p("attn_kv_a_norm"))?), eps);
        for i in 0..b {
            rope_pairs(&mut kv[i * hd + hd - rd..][..rd], pos0 + i, &tab, false);
            self.win[l].push(&kv[i * hd..(i + 1) * hd], &kv[i * hd..(i + 1) * hd])?;
        }

        // compressor: pool `ratio` consecutive tokens into one latent (kv-source layers only)
        if c.is_kv[l] {
            let ckv = self.mm(pipe, &p("attn_compressor_kv"), &xa, hd)?;
            let csc = if ratio > 1 { self.mm(pipe, &p("attn_compressor_gate"), &xa, hd)? } else { vec![] };
            let cn = self.nrm(&p("attn_compressor_norm"))?.to_vec();
            let mut latents: Vec<(usize, Vec<f32>)> = vec![];
            for i in 0..b {
                let pos = pos0 + i;
                if ratio == 1 {
                    let mut v = ckv[i * hd..(i + 1) * hd].to_vec();
                    rms(&mut v, hd, Some(&cn), eps);
                    latents.push((pos, v));
                    continue;
                }
                let (kvs, scs) = self.cstate[l].as_mut().unwrap();
                let slot = pos % ratio;
                kvs[slot * hd..(slot + 1) * hd].copy_from_slice(&ckv[i * hd..(i + 1) * hd]);
                scs[slot * hd..(slot + 1) * hd].copy_from_slice(&csc[i * hd..(i + 1) * hd]);
                if (pos + 1) % ratio == 0 {
                    let mut v = vec![0f32; hd];
                    for f in 0..hd {
                        let m = (0..ratio).map(|s| scs[s * hd + f]).fold(f32::MIN, f32::max);
                        let z: f32 = (0..ratio).map(|s| (scs[s * hd + f] - m).exp()).sum();
                        v[f] = (0..ratio).map(|s| kvs[s * hd + f] * (scs[s * hd + f] - m).exp() / z).sum();
                    }
                    rms(&mut v, hd, Some(&cn), eps);
                    latents.push((pos / ratio, v));
                }
            }
            // index keys come from the RoPE-free latent; a latent stands for the first token of its group
            let flat: Vec<f32> = latents.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            let ikk = self.mm(pipe, &p("indexer.attn_k"), &Acts::new(flat, hd, latents.len()), c.ix_d)?;
            let ikn = self.nrm(&p("indexer.k_norm"))?.to_vec();
            for (n, (j, v)) in latents.iter().enumerate() {
                let mut k = ikk[n * c.ix_d..(n + 1) * c.ix_d].to_vec();
                rms(&mut k, c.ix_d, Some(&ikn), eps);
                rope_pairs(&mut k[c.ix_d - rd..], j * ratio, &tab, false);
                self.ik[l].as_mut().unwrap().push(&k, &[])?;
                let mut row = v.clone();
                rope_pairs(&mut row[hd - rd..], j * ratio, &tab, false);
                self.comp[l].as_mut().unwrap().push(&row, &row)?;
            }
        }

        // indexer: score the compressed rows, keep the best `ix_k` per token (two-level when a candidate source exists)
        if c.is_ix[l] {
            let iq = self.mm(pipe, &p("indexer.attn_q_b"), &qra, c.ix_h * c.ix_d)?;
            let iw = self.mm(pipe, &p("indexer.proj"), &xa, c.ix_h)?;
            let ks = c.kv_src[l] as usize;
            let store = self.ik[ks].as_ref().unwrap();
            let wscale = (c.ix_d as f32).powf(-0.5) * (c.ix_h as f32).powf(-0.5);
            for i in 0..b {
                let pos = pos0 + i;
                let cl = (pos + 1) / ratio;
                let mut sc = vec![0f32; cl];
                let (mut kb, mut vb) = (vec![], vec![]);
                let mut qh = iq[i * c.ix_h * c.ix_d..(i + 1) * c.ix_h * c.ix_d].to_vec();
                for hh in 0..c.ix_h {
                    rope_pairs(&mut qh[hh * c.ix_d + c.ix_d - rd..][..rd], pos, &tab, false);
                }
                let mut t0 = 0;
                while t0 < cl {
                    let n = (cl - t0).min(2048);
                    kb.clear();
                    store.read(t0, n, &mut kb, &mut vb)?;
                    for t in 0..n {
                        let k = &kb[t * c.ix_d..(t + 1) * c.ix_d];
                        sc[t0 + t] = (0..c.ix_h).map(|hh| qh[hh * c.ix_d..(hh + 1) * c.ix_d].iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.0) * iw[i * c.ix_h + hh] * wscale).sum();
                    }
                    t0 += n;
                }
                if c.cand >= 0 && l as i64 == c.cand {
                    sh.cand[i] = candidate_mask(&sc, c.cand_blocks, c.cand_bs);
                } else if c.cand >= 0 && (c.cand as usize) < l {
                    for (t, s) in sc.iter_mut().enumerate() {
                        if !sh.cand[i].get(t).copied().unwrap_or(false) {
                            *s = f32::NEG_INFINITY;
                        }
                    }
                }
                let mut ix: Vec<usize> = (0..cl).collect();
                ix.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
                ix.truncate(c.ix_k.min(cl));
                ix.sort_unstable();
                sh.tk[i] = ix;
            }
        }

        // attention proper: one latent KV head (K = V), per-head sink, scale hd^-0.5
        let sinks = self.nrm(&p("attn_sinks"))?.to_vec();
        let at = Attn { nh, nkv: 1, hk: hd, hv: hd, scale: (hd as f32).powf(-0.5), sinks: Some(&sinks), block: ((self.o.mem / 16) / (hd * 8)).clamp(16, 1024), threads: self.o.threads };
        let mut o = vec![0f32; b * nh * hd];
        let ks = c.kv_src[l];
        for i in 0..b {
            let pos = pos0 + i;
            let wstore = &*self.win[l];
            let wsel = Sel::Range((pos + 1).saturating_sub(c.win).max(wstore.base()), pos);
            let cl = if ratio > 0 { (pos + 1) / ratio } else { 0 };
            let list: Vec<usize> = if ratio > 0 { sh.tk[i].iter().copied().filter(|&t| t < cl).collect() } else { vec![] };
            let csel = Sel::List(&list);
            let mut parts: Vec<(&dyn KvStore, &Sel)> = vec![(wstore, &wsel)];
            if !list.is_empty() {
                parts.push((&**self.comp[ks as usize].as_ref().unwrap(), &csel));
            }
            attend_parts(&parts, &at, &q[i * nh * hd..(i + 1) * nh * hd], &mut o[i * nh * hd..(i + 1) * nh * hd])?;
            for hh in 0..nh {
                rope_pairs(&mut o[(i * nh + hh) * hd + hd - rd..][..rd], pos, &tab, true);
            }
        }

        // grouped low-rank output: group g's heads go through their own slice of wo_a
        let (og, olr) = (c.og, c.olr);
        let gin = nh * hd / og;
        let accs: Vec<Acts> = (0..og).map(|g| Acts::new((0..b).flat_map(|i| o[i * nh * hd + g * gin..][..gin].to_vec()).collect(), gin, b)).collect();
        let name = p("attn_output_a");
        let (ty, rb) = (self.g.t(&name)?.ty, self.g.t(&name)?.row_bytes());
        let mut y = vec![0f32; b * og * olr];
        let threads = self.o.threads;
        pipe.each(&name, |r0, n, data| {
            let mut r = 0;
            while r < n {
                let g = (r0 + r) / olr;
                let end = ((g + 1) * olr - r0).min(n);
                matmul(ty, &data[r * rb..end * rb], end - r, &accs[g], threads, &mut y, og * olr, r0 + r);
                r = end;
            }
        })?;
        self.mm(pipe, &p("attn_output_b"), &Acts::new(y, og * olr, b), d)
    }

    /// Routed experts (fetched on demand through their own pipe) plus the shared expert.
    #[allow(clippy::too_many_arguments)]
    fn moe<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, src: &'s dyn Source, pipe: &mut Pipe, chunk: usize, l: usize, x: &[f32], b: usize) -> R<Vec<f32>>
    where
        'a: 's,
    {
        let c = &self.c;
        let (d, ne, nu, ffe) = (c.d, c.ne, c.nu, c.ffe);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);
        // router in f32: sqrt(softplus(logits)); the bias only steers which experts are picked
        let lg = self.mm(pipe, &p("ffn_gate_inp"), &xa, ne)?;
        let bias = self.nrm(&format!("blk.{l}.exp_probs_b.bias"))?.to_vec();
        let mut by: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for i in 0..b {
            let s: Vec<f32> = lg[i * ne..(i + 1) * ne].iter().map(|&v| softplus(v).sqrt()).collect();
            let mut ix: Vec<usize> = (0..ne).collect();
            ix.sort_by(|&a, &c2| (s[c2] + bias[c2]).total_cmp(&(s[a] + bias[a])).then(a.cmp(&c2)));
            ix.truncate(nu);
            let z: f32 = ix.iter().map(|&e| s[e]).sum::<f32>() + 1e-20;
            for &e in &ix {
                let w = if c.rnorm && nu > 1 { s[e] / z } else { s[e] } * c.rscale;
                by.entry(e).or_default().push((i, w));
            }
        }
        let (gn, un, dn) = (p("ffn_gate_exps"), p("ffn_up_exps"), p("ffn_down_exps"));
        let (gr, ur, dr) = (self.g.t(&gn)?.rows() / ne, self.g.t(&un)?.rows() / ne, self.g.t(&dn)?.rows() / ne);
        let mut jobs = vec![];
        for &e in by.keys() {
            for (n, r) in [(&gn, gr), (&un, ur), (&dn, dr)] {
                jobs.push(Job { name: format!("{n}@{e}"), ..self.job(n, e * r, Some(r))? });
            }
        }
        self.expert_loads += by.len() as u64;
        let mut ep = Pipe::new(sc, src, jobs, chunk, self.o.conns.max(1));

        // shared expert while the routed ones stream in
        let (cl, cs) = (c.clamp[l], c.clamp_sh[l]);
        let swiglu = |g: f32, u: f32, lim: f32| {
            let (g, u) = if lim > 0.0 { (g.min(lim), u.clamp(-lim, lim)) } else { (g, u) };
            g / (1.0 + (-g).exp()) * u
        };
        let sg = self.mm(pipe, &p("ffn_gate_shexp"), &xa, self.g.t(&p("ffn_gate_shexp"))?.rows())?;
        let su = self.mm(pipe, &p("ffn_up_shexp"), &xa, self.g.t(&p("ffn_up_shexp"))?.rows())?;
        let sf = sg.len() / b;
        let act: Vec<f32> = sg.iter().zip(&su).map(|(&g, &u)| swiglu(g, u, cs)).collect();
        let mut out = self.mm(pipe, &p("ffn_down_shexp"), &Acts::new(act, sf, b), d)?;

        for (e, toks) in &by {
            let sub: Vec<f32> = toks.iter().flat_map(|&(t, _)| x[t * d..(t + 1) * d].iter().copied()).collect();
            let sa = Acts::new(sub, d, toks.len());
            let g1 = self.mm(&mut ep, &format!("{gn}@{e}"), &sa, ffe)?;
            let u1 = self.mm(&mut ep, &format!("{un}@{e}"), &sa, ffe)?;
            let act: Vec<f32> = g1.iter().zip(&u1).map(|(&g, &u)| swiglu(g, u, cl)).collect();
            let y = self.mm(&mut ep, &format!("{dn}@{e}"), &Acts::new(act, ffe, toks.len()), d)?;
            for (ti, &(t, w)) in toks.iter().enumerate() {
                out[t * d..(t + 1) * d].iter_mut().zip(&y[ti * d..(ti + 1) * d]).for_each(|(a, y)| *a += w * y);
            }
        }
        self.waited += ep.waited;
        Ok(out)
    }
}

/// What layers hand down the stack within one pass (the reference's `shared_attn`).
struct Shared {
    tk: Vec<Vec<usize>>,
    cand: Vec<Vec<bool>>,
}

impl Engine for Model<'_> {
    fn pass(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        self.run(toks, logits)
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn reset(&mut self) -> R<()> {
        self.win.iter_mut().try_for_each(|k| k.clear())?;
        for st in self.comp.iter_mut().chain(self.ik.iter_mut()).flatten() {
            st.clear()?;
        }
        for (l, st) in self.cstate.iter_mut().enumerate() {
            if st.is_some() {
                *st = Some((vec![0f32; self.c.ratios[l] * self.c.hd], vec![0f32; self.c.ratios[l] * self.c.hd]));
            }
        }
        self.hist.clear();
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
        for l in 0..c.nl {
            self.layer_jobs(l, &mut jobs)?;
            let p = |s: &str| format!("blk.{l}.{s}.weight");
            let mut need = vec![p("attn_norm"), p("attn_sinks"), p("attn_q_a_norm"), p("attn_kv_a_norm"), p("ffn_norm"), p("hc_attn_base"), p("hc_attn_scale"), p("hc_ffn_base"), p("hc_ffn_scale"), format!("blk.{l}.exp_probs_b.bias")];
            if c.is_kv[l] {
                need.extend([p("attn_compressor_norm"), p("indexer.k_norm")]);
            }
            if c.eng.contains(&l) {
                need.push(p("engram_gate"));
            }
            for n in need {
                if !self.norms.contains_key(&n) {
                    return Err(format!("missing norm/scale tensor {n}").into());
                }
            }
            for n in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                self.g.t(&p(n))?;
            }
        }
        for n in ["token_embd.weight", "output_norm.weight", "per_layer_token_embd.weight"] {
            if !c.eng.is_empty() || n != "per_layer_token_embd.weight" {
                self.g.t(n)?;
            }
        }
        jobs.push(self.job("output.weight", 0, None)?);
        let dense: u64 = jobs.iter().map(|j| (j.rows * j.row_bytes) as u64).sum();
        let mut exp = 0u64;
        for l in 0..c.nl {
            for n in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                let t = self.g.t(&format!("blk.{l}.{n}.weight"))?;
                exp += c.nu as u64 * (t.rows() / c.ne * t.row_bytes()) as u64;
            }
        }
        let gb = |x: u64| x as f64 / 1e9;
        Ok(format!("deepseek41 ok: {} layers; a decoded token reads ~{:.2} GB ({:.2} GB dense + {:.2} GB routed experts)", c.nl, gb(dense + exp), gb(dense), gb(exp)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinkhorn_gives_a_doubly_stochastic_comb() {
        let m: Vec<f32> = (0..24).map(|i| ((i * 7 % 11) as f32 - 5.0) / 3.0).collect();
        let (pre, post, comb) = hc_split(&m, &[1.0, 0.7, 1.3], &[0.1; 24], 4, 20, 1e-6);
        assert!(pre.iter().all(|&p| p > 0.0 && p < 1.01) && post.iter().all(|&p| p > 0.0 && p < 2.0));
        for j in 0..4 {
            assert!((comb[j * 4..j * 4 + 4].iter().sum::<f32>() - 1.0).abs() < 1e-3, "row {j}");
            assert!(((0..4).map(|r| comb[r * 4 + j]).sum::<f32>() - 1.0).abs() < 1e-3, "col {j}");
        }
    }

    #[test]
    fn yarn_keeps_high_frequencies_and_slows_low_ones() {
        let plain = rope_table(64, 160000.0, None);
        let yarn = rope_table(64, 160000.0, Some((16.0, 65536.0, 32.0, 1.0)));
        assert_eq!(plain[0], yarn[0], "the fastest dimension is untouched");
        assert!((yarn[31] - plain[31] / 16.0).abs() < 1e-9, "the slowest is divided by the factor");
        assert!(yarn.iter().zip(&plain).all(|(y, p)| y <= p));
    }

    #[test]
    fn candidate_blocks_pin_the_newest_and_keep_the_best() {
        let sc = [0.1, 0.2, 5.0, 4.0, 0.3, 0.0, 0.5, 0.4, 0.2];
        let m = candidate_mask(&sc, 2, 2); // blocks: {0.1,0.2} {5,4} {0.3,0} {0.5,0.4} {0.2}
        assert_eq!(m, [false, false, true, true, false, false, false, false, true]); // best block + pinned last
    }
}
