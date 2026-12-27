//! Mistral 5 Flash and Nano (GGUF arch `nemochonk`), ported from llama.cpp's `nemochonk.cpp`.
//!
//! Hyper-connections: three residual streams, read as one through a weight per stream before each
//! sub-block and updated through a mixing matrix and a write weight after it. Most layers are gated
//! delta-rule linear attention (a causal conv, then three delta updates per token on a 128x128 state
//! per value head, no KV cache); the rest are grouped-query attention with one KV head over the 2048
//! cells an indexer picks. The feed-forward is squared clamped ReLU: plain in the outer layers, and
//! elsewhere a sigmoid-routed MoE working in a smaller latent width beside a shared expert, routed
//! from the streams as they were before the layer's attention. The MTP head (the last block) is not
//! used.
use super::{Attn, Engine, Entry, KvStore, Msg, Opts, Recurrent, Sel, Stats, attend, causal_conv_silu, delta_step, dense, dot, kv_store, l2_unit, mm, par_heads, rms, sigmoid, softplus};
use crate::gguf::{Gguf, Job, Pipe, R, Source, par_read};
use crate::quant::{Acts, dequant_row};
use std::collections::{BTreeMap, HashMap};
use std::thread::Scope;
use std::time::Duration;

pub const ENTRY: Entry = Entry {
    arch: ARCH,
    about: "Mistral 5 Nano / Flash (latent MoE: linear + sparse attention, hyper-connections)",
    chat,
    eos: &[2],
    load,
};

const ARCH: &str = "nemochonk";
/// Delta-rule updates per token.
const UPDATES: usize = 3;
/// Value width of a linear-attention head.
const VHD: usize = 64;
const CLAMP: f32 = 16.0;

/// The reply starts here: the model has no setting without thinking (it opens a `[THINK]` block even
/// at effort `low`), so straw hands it one that is already closed.
const NO_THINK: &str = "[THINK][/THINK]";

/// The official template at reasoning effort `low`, with every assistant turn starting after an empty
/// think block (earlier ones too, so a resent conversation matches what was run). Consecutive messages
/// of one role form one turn; the tokenizer adds `<s>`.
fn chat(msgs: &[Msg]) -> String {
    let role = |m: &Msg| if m.role == "developer" { "system".to_string() } else { m.role.clone() };
    let mut out = String::new();
    let (mut first_user, mut wrote) = (true, false);
    for (i, m) in msgs.iter().enumerate() {
        let r = role(m);
        let first = i == 0 || role(&msgs[i - 1]) != r;
        let last = i + 1 == msgs.len() || role(&msgs[i + 1]) != r;
        if first || r == "system" {
            wrote = false;
        }
        let mut content = |out: &mut String| {
            if !m.content.is_empty() {
                out.push_str(if wrote { "\n\n" } else { "" });
                out.push_str(&m.content);
                wrote = true;
            }
        };
        match r.as_str() {
            "system" => {
                out.push_str("[SYSTEM_PROMPT]");
                content(&mut out);
                out.push_str("[/SYSTEM_PROMPT]");
            }
            "assistant" => {
                if first {
                    out.push_str(NO_THINK);
                }
                content(&mut out);
                if last {
                    out.push_str("</s>");
                }
            }
            _ => {
                if std::mem::take(&mut first_user) {
                    out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]");
                }
                if first {
                    out.push_str("[INST]");
                }
                content(&mut out);
                if last {
                    out.push_str("[/INST]");
                }
            }
        }
    }
    out.push_str(NO_THINK);
    out
}

fn load<'a>(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Box<dyn Engine + 'a>> {
    Ok(Box::new(Model::load(src, g, o)?))
}

struct Cfg {
    /// Trunk layers: the MTP block that follows them is left alone.
    nl: usize,
    d: usize,
    nh: usize,
    hd: usize,
    eps: f32,
    ln_eps: f32,
    /// Per layer: linear attention, dense FFN width, expert width (one of the two widths is 0).
    recr: Vec<bool>,
    ff: Vec<usize>,
    ffe: Vec<usize>,
    ne: usize,
    nu: usize,
    latent: usize,
    scale: f32,
    renorm: bool,
    bias_on_logits: bool,
    streams: usize,
    // linear attention: `nv` heads with a `khd`-wide key
    conv: usize,
    khd: usize,
    nv: usize,
    decay_min: f32,
    // indexer
    ix_h: usize,
    ix_d: usize,
    ix_k: usize,
}

impl Cfg {
    fn load(g: &Gguf) -> R<Cfg> {
        let k = |s: &str| format!("{ARCH}.{s}");
        let num = |s: &str| g.num(&k(s));
        let u = |s: &str| num(s).map(|x| x as usize);
        let all = u("block_count")?;
        let nl = all.saturating_sub(u("nextn_predict_layers").unwrap_or(0));
        let per = |s: &str| -> R<Vec<usize>> { Ok(g.per_layer(&k(s), all)?[..nl].to_vec()) };
        let kvh = per("attention.head_count_kv")?;
        if kvh.iter().any(|&n| n > 1) {
            return Err("nemochonk: expected one KV head in the attention layers".into());
        }
        let bias = match g.kv.get(&k("router_bias_space")) {
            Some(crate::gguf::V::Str(s)) if s == "score" || s == "logit" => s == "logit",
            _ => return Err("nemochonk: unsupported router bias space".into()),
        };
        let (khd, nv, streams) = (u("ssm.state_size")?, u("ssm.group_count")?, u("hyper_connection.count")?);
        let (nh, hd) = (u("attention.head_count")?, u("attention.key_length")?);
        if u("ssm.time_step_rank")? != nv || u("ssm.inner_size")? != VHD * nv || khd < VHD || u("expert_shared_count")? != 1 {
            return Err("nemochonk: unsupported linear-attention or expert shape".into());
        }
        if u("expert_gating_func")? != 2 {
            return Err("nemochonk: expected a sigmoid router".into());
        }
        let (ne, nu) = (u("expert_count")?, u("expert_used_count")?);
        if nl == 0 || ne == 0 || nu == 0 || nu > ne || streams == 0 {
            return Err("nemochonk: inconsistent metadata".into());
        }
        Ok(Cfg {
            nl,
            d: u("embedding_length")?,
            nh,
            hd,
            eps: num("attention.layer_norm_rms_epsilon")? as f32,
            ln_eps: num("attention.layer_norm_epsilon")? as f32,
            recr: kvh.iter().map(|&n| n == 0).collect(),
            ff: per("feed_forward_length")?,
            ffe: per("expert_feed_forward_length")?,
            ne,
            nu,
            latent: u("moe_latent_size")?,
            scale: num("expert_weights_scale").unwrap_or(1.0) as f32,
            renorm: num("expert_weights_norm").unwrap_or(0.0) != 0.0,
            bias_on_logits: bias,
            streams,
            conv: u("ssm.conv_kernel")?,
            khd,
            nv,
            decay_min: num("ssm.decay_min").unwrap_or(0.0) as f32,
            ix_h: u("attention.indexer.head_count")?,
            ix_d: u("attention.indexer.key_length")?,
            ix_k: u("attention.indexer.top_k")?,
        })
    }

    /// Input channels of a linear layer's conv: the query, then every update's keys and values.
    fn channels(&self) -> usize {
        self.nv * (self.khd + UPDATES * (self.khd + VHD))
    }
}

pub struct Model<'a> {
    src: &'a dyn Source,
    g: &'a Gguf,
    o: Opts,
    c: Cfg,
    /// Norms, stream weights and other tiny tensors.
    small: HashMap<String, Vec<f32>>,
    recr: Vec<Recurrent>,
    kv: Vec<Option<Box<dyn KvStore>>>,
    /// One normed indexer key per cached token of each attention layer.
    keys: Vec<Option<Box<dyn KvStore>>>,
    pos: usize,
    waited: Duration,
    expert_loads: u64,
}

/// `relu(limit * tanh(x / limit))^2`, llama.cpp's clamped squared ReLU.
fn act(x: f32) -> f32 {
    let y = (CLAMP * (x / CLAMP).tanh()).max(0.0);
    y * y
}

/// Every row of `width` to zero mean and unit variance, then a gain and a bias per column.
fn layer_norm(x: &mut [f32], w: &[f32], bias: &[f32], eps: f32) {
    let width = w.len();
    for r in x.chunks_exact_mut(width) {
        let mean = r.iter().sum::<f32>() / width as f32;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let s = (var + eps).sqrt().recip();
        r.iter_mut().zip(w.iter().zip(bias)).for_each(|(v, (w, b))| *v = (*v - mean) * s * w + b);
    }
}

/// The residual streams of each token (`[b][streams][d]`) as one input: weighted sum, RMS norm.
fn read_streams(res: &[f32], w: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let d = gain.len();
    let mut out = vec![0f32; res.len() / w.len()];
    for (o, r) in out.chunks_exact_mut(d).zip(res.chunks_exact(w.len() * d)) {
        for (r, &w) in r.chunks_exact(d).zip(w) {
            o.iter_mut().zip(r).for_each(|(o, r)| *o += w * r);
        }
    }
    rms(&mut out, d, Some(gain), eps);
    out
}

/// A sub-block's output goes back into every stream: `stream = mix[stream] . streams + w[stream] * cur`.
fn write_streams(res: &mut [f32], cur: &[f32], mix: &[f32], w: &[f32], d: usize) {
    let n = w.len();
    let mut old = vec![0f32; n];
    for (r, c) in res.chunks_exact_mut(n * d).zip(cur.chunks_exact(d)) {
        for i in 0..d {
            old.iter_mut().enumerate().for_each(|(s, o)| *o = r[s * d + i]);
            for s in 0..n {
                r[s * d + i] = dot(&mix[s * n..][..n], &old) + w[s] * c[i];
            }
        }
    }
}

/// The experts of one token and their weights: the best `nu` by biased score, weighted by the
/// unbiased sigmoid.
fn route(logits: &[f32], bias: &[f32], c_nu: usize, on_logits: bool, renorm: bool, scale: f32) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
    let score: Vec<f32> = (if on_logits { logits } else { &probs }).iter().zip(bias).map(|(a, b)| a + b).collect();
    let mut ix: Vec<usize> = (0..logits.len()).collect();
    ix.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    ix.truncate(c_nu);
    let z = if renorm { ix.iter().map(|&e| probs[e]).sum::<f32>().max(6.103_515_6e-5) } else { 1.0 };
    let scale = if scale == 0.0 { 1.0 } else { scale };
    ix.iter().map(|&e| (e, probs[e] / z * scale)).collect()
}

/// The `n_top` cached cells a query scores highest (per head rectified dot, weighted), in order.
fn select(q: &[f32], weights: &[f32], keys: &[f32], n_top: usize) -> Vec<usize> {
    let kd = q.len() / weights.len();
    let scores: Vec<f32> = keys.chunks_exact(kd).map(|k| q.chunks_exact(kd).zip(weights).map(|(q, w)| dot(q, k).max(0.0) * w).sum()).collect();
    let mut top: Vec<usize> = (0..scores.len()).collect();
    top.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    top.truncate(n_top);
    top.sort_unstable();
    top
}

impl<'a> Model<'a> {
    pub fn load(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Model<'a>> {
        let c = Cfg::load(g)?;
        // some of these are BF16 (the official files store the mixing matrices that way)
        let tiny = |n: &str, ty: u32, dims: usize| matches!(ty, 0 | 1 | 30) && (dims == 1 || n.contains("norm") || n.contains("hc_"));
        let names: Vec<&String> = g.tensors.iter().filter(|(n, t)| tiny(n, t.ty, t.dims.len())).map(|(n, _)| n).collect();
        let reqs: Vec<_> = names.iter().map(|n| (g.tensors[*n].off, g.tensors[*n].row_bytes() * g.tensors[*n].rows())).collect();
        let data = par_read(src, &reqs, 16)?;
        let small = names
            .into_iter()
            .zip(data)
            .map(|(n, d)| {
                let t = &g.tensors[n];
                let mut v = vec![0f32; t.rows() * t.dims[0] as usize];
                d.chunks_exact(t.row_bytes()).zip(v.chunks_exact_mut(t.dims[0] as usize)).for_each(|(d, v)| dequant_row(t.ty, d, v));
                (n.clone(), v)
            })
            .collect();
        let kv = (0..c.nl).map(|l| (!c.recr[l]).then(|| kv_store(&o, &format!("mistral5-{l}"), c.hd, c.hd)).transpose()).collect::<R<Vec<_>>>()?;
        let keys = (0..c.nl).map(|l| (!c.recr[l]).then(|| kv_store(&o, &format!("mistral5-index-{l}"), c.ix_d, 0)).transpose()).collect::<R<Vec<_>>>()?;
        let recr = (0..c.nl).map(|_| Recurrent::default()).collect();
        Ok(Model { src, g, o, c, small, recr, kv, keys, pos: 0, waited: Duration::ZERO, expert_loads: 0 })
    }

    fn tiny(&self, name: &str) -> R<&[f32]> {
        self.small.get(name).map(|v| &v[..]).ok_or_else(|| format!("missing tensor {name}").into())
    }

    fn weight(&self, l: usize, s: &str) -> R<&[f32]> {
        self.tiny(&format!("blk.{l}.{s}.weight"))
    }

    /// Recurrent state lives in a file under `--state` and is resident only while its layer runs.
    fn state_path(&self, l: usize) -> Option<String> {
        self.o.state.as_ref().map(|d| format!("{d}/mistral5-linear-{l}.bin"))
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

    /// Weight jobs of layer `l`, in exactly the order `layer()` consumes them (experts excepted:
    /// those are decided by the router and get their own pipe).
    fn layer_jobs(&self, l: usize, selecting: bool, jobs: &mut Vec<Job>) -> R<()> {
        let c = &self.c;
        let mut names = vec!["attn_q", "attn_k", "attn_v"];
        if c.recr[l] {
            names.extend(["ssm_conv1d", "attn_gate", "ssm_beta", "ssm_alpha"]);
        } else {
            names.push("indexer.attn_k");
            if selecting {
                names.extend(["indexer.attn_q_b", "indexer.proj"]);
            }
        }
        names.push("attn_output");
        if c.ffe[l] > 0 {
            names.extend(["ffn_gate_inp", "ffn_latent_down", "ffn_up_shexp", "ffn_down_shexp", "ffn_latent_up"]);
        } else if c.ff[l] > 0 {
            names.extend(["ffn_up", "ffn_down"]);
        }
        for n in names {
            jobs.push(self.job(&format!("blk.{l}.{n}.weight"), 0, None)?);
        }
        Ok(())
    }

    fn head(&self) -> &'static str {
        if self.g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" }
    }

    fn max_tokens(&self) -> usize {
        let c = &self.c;
        let per_token = (c.streams * c.d + 2 * c.channels() + 8 * c.d + c.nh * c.hd) * 21 / 4; // f32 copies + Q8 shadows
        ((self.o.mem / 2) / per_token).max(1)
    }

    fn run(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        let (b, d, n, nl) = (toks.len(), self.c.d, self.c.streams, self.c.nl);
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
        let mut res = vec![0f32; b * n * d];
        for (r, row) in res.chunks_exact_mut(n * d).zip(&rows) {
            dequant_row(emb.ty, row, &mut r[..d]);
            (1..n).for_each(|s| r.copy_within(..d, s * d));
        }
        // the indexer only has to choose once the cache holds more cells than its budget
        let selecting = self.pos + b > self.c.ix_k;
        let mut jobs = vec![];
        for l in 0..nl {
            self.layer_jobs(l, selecting, &mut jobs)?;
        }
        if logits {
            jobs.push(self.job(self.head(), 0, None)?);
        }
        let conns = self.o.conns.max(1);
        let chunk = (self.o.mem / 4 / (conns + 1)).max(64 << 10);
        let src = self.src;
        let out = std::thread::scope(|sc| -> R<Option<Vec<f32>>> {
            let mut pipe = Pipe::new(sc, src, jobs, chunk, conns);
            for l in 0..nl {
                self.layer(sc, l, &mut pipe, chunk, &mut res, b, selecting)?;
            }
            self.waited += pipe.waited;
            if !logits {
                return Ok(None);
            }
            let x = read_streams(&res[(b - 1) * n * d..], self.tiny("hc_head_read.weight")?, self.tiny("output_norm.weight")?, self.c.eps);
            let head = self.head();
            let lg = self.mm(&mut pipe, head, &Acts::new(x, d, 1), self.g.t(head)?.rows())?;
            self.waited += pipe.waited;
            Ok(Some(lg))
        })?;
        self.pos += b;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, l: usize, pipe: &mut Pipe, chunk: usize, res: &mut [f32], b: usize, selecting: bool) -> R<()>
    where
        'a: 's,
    {
        let (d, eps) = (self.c.d, self.c.eps);
        let src: &'a dyn Source = self.src;
        let x = read_streams(res, self.weight(l, "hc_attn_read")?, self.weight(l, "attn_norm")?, eps);
        // the router's input is taken before attention writes into the streams
        let routed = match self.c.ffe[l] {
            0 => vec![],
            _ => read_streams(res, self.weight(l, "hc_moe_read")?, self.weight(l, "ffn_pre_exp_norm")?, eps),
        };
        let out = if self.c.recr[l] { self.linear(pipe, l, &x, b)? } else { self.attention(pipe, l, &x, b, selecting)? };
        write_streams(res, &out, self.weight(l, "hc_attn_mix")?, self.weight(l, "hc_attn_write")?, d);
        if self.c.ffe[l] == 0 && self.c.ff[l] == 0 {
            return Ok(());
        }
        let x = read_streams(res, self.weight(l, "hc_ffn_read")?, self.weight(l, "ffn_norm")?, eps);
        let out = if self.c.ffe[l] > 0 {
            self.moe(sc, src, pipe, chunk, l, &x, &routed, b)?
        } else {
            let ff = self.c.ff[l];
            let mut h = self.mm(pipe, &format!("blk.{l}.ffn_up.weight"), &Acts::new(x, d, b), ff)?;
            h.iter_mut().for_each(|v| *v = act(*v));
            self.mm(pipe, &format!("blk.{l}.ffn_down.weight"), &Acts::new(h, ff, b), d)?
        };
        write_streams(res, &out, self.weight(l, "hc_ffn_mix")?, self.weight(l, "hc_ffn_write")?, d);
        Ok(())
    }

    /// Gated delta-rule linear attention: causal conv, then per head three delta-rule updates per
    /// token (the decay with the first, the read after the last), a SiLU gate and an RMS norm.
    fn linear(&mut self, pipe: &mut Pipe, l: usize, x: &[f32], b: usize) -> R<Vec<f32>> {
        let c = &self.c;
        let (d, khd, nv, kern, eps, cd) = (c.d, c.khd, c.nv, c.conv, c.eps, c.channels());
        let (kd, vd, decay_min) = (nv * khd, nv * VHD, c.decay_min);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);
        let q = self.mm(pipe, &p("attn_q"), &xa, kd)?;
        let k = self.mm(pipe, &p("attn_k"), &xa, UPDATES * kd)?;
        let v = self.mm(pipe, &p("attn_v"), &xa, UPDATES * vd)?;
        let mut qkv = Vec::with_capacity(b * cd);
        for t in 0..b {
            qkv.extend_from_slice(&q[t * kd..(t + 1) * kd]);
            qkv.extend_from_slice(&k[t * UPDATES * kd..(t + 1) * UPDATES * kd]);
            qkv.extend_from_slice(&v[t * UPDATES * vd..(t + 1) * UPDATES * vd]);
        }
        let w = dense(self.g, pipe, &p("ssm_conv1d"))?;
        let z = self.mm(pipe, &p("attn_gate"), &xa, vd)?;
        let beta: Vec<f32> = self.mm(pipe, &p("ssm_beta"), &xa, UPDATES * nv)?.iter().map(|&v| sigmoid(v)).collect();
        let alpha = self.mm(pipe, &p("ssm_alpha"), &xa, nv)?;
        let (dt, a) = (self.tiny(&format!("blk.{l}.ssm_dt.bias"))?, self.weight(l, "ssm_a")?);
        let decay: Vec<f32> = alpha
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let g = softplus(v + dt[i % nv]) * a[i % nv];
                if decay_min < 0.0 { g.clamp(decay_min, 0.0) } else { g }.exp()
            })
            .collect();

        let spill = self.state_path(l);
        self.recr[l].load(spill.as_deref(), (kern - 1) * cd, nv * VHD * khd)?;
        let mut qkv = causal_conv_silu(&mut self.recr[l].conv, &qkv, &w, cd);
        for r in qkv.chunks_exact_mut(cd) {
            r[..(1 + UPDATES) * kd].chunks_exact_mut(khd).for_each(|h| l2_unit(h, 1e-6));
        }

        // heads are independent: run each through the whole block, heads spread over threads
        let scale = (khd as f32).sqrt().recip();
        let head = |h: usize, m: &mut [f32], o: &mut [f32]| {
            for (t, o) in o.chunks_exact_mut(VHD).enumerate() {
                let r = &qkv[t * cd..(t + 1) * cd];
                for u in 0..UPDATES {
                    let at = u * nv + h;
                    let key = &r[kd + at * khd..][..khd];
                    let val = &r[(1 + UPDATES) * kd + at * VHD..][..VHD];
                    delta_step(m, if u == 0 { decay[t * nv + h] } else { 1.0 }, key, val, beta[t * UPDATES * nv + at]);
                }
                let q = &r[h * khd..][..khd];
                o.iter_mut().zip(m.chunks_exact(khd)).for_each(|(o, row)| *o = dot(row, q) * scale);
            }
        };
        let mut by_head = vec![0f32; nv * b * VHD];
        par_heads(&mut self.recr[l].s, VHD * khd, &mut by_head, b * VHD, self.o.threads, head);
        self.recr[l].save(spill.as_deref())?;

        let gain = self.weight(l, "ssm_norm")?;
        let mut out = vec![0f32; b * vd];
        for t in 0..b {
            for h in 0..nv {
                let o = &mut out[t * vd + h * VHD..][..VHD];
                o.copy_from_slice(&by_head[(h * b + t) * VHD..][..VHD]);
                o.iter_mut().zip(&z[t * vd + h * VHD..][..VHD]).for_each(|(o, z)| *o *= z * sigmoid(*z));
                rms(o, VHD, None, eps);
                o.iter_mut().zip(&gain[h * VHD..]).for_each(|(o, g)| *o *= g);
            }
        }
        self.mm(pipe, &p("attn_output"), &Acts::new(out, vd, b), d)
    }

    /// Grouped-query attention with one KV head and no position rotation, over the cells the indexer
    /// selects (all of them while there are no more than its budget).
    fn attention(&mut self, pipe: &mut Pipe, l: usize, x: &[f32], b: usize, selecting: bool) -> R<Vec<f32>> {
        let c = &self.c;
        let (d, nh, hd, ln_eps, pos0) = (c.d, c.nh, c.hd, c.ln_eps, self.pos);
        let (ih, id, ix_k) = (c.ix_h, c.ix_d, c.ix_k);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);
        let q = self.mm(pipe, &p("attn_q"), &xa, nh * hd)?;
        let k = self.mm(pipe, &p("attn_k"), &xa, hd)?;
        let v = self.mm(pipe, &p("attn_v"), &xa, hd)?;
        let mut ik = self.mm(pipe, &p("indexer.attn_k"), &xa, id)?;
        layer_norm(&mut ik, self.weight(l, "indexer.k_norm")?, self.tiny(&format!("blk.{l}.indexer.k_norm.bias"))?, ln_eps);
        let (mut iq, mut iw) = (vec![], vec![]);
        if selecting {
            let mut xn = x.to_vec();
            layer_norm(&mut xn, self.weight(l, "indexer.q_norm")?, self.tiny(&format!("blk.{l}.indexer.q_norm.bias"))?, ln_eps);
            iq = self.mm(pipe, &p("indexer.attn_q_b"), &Acts::new(xn, d, b), ih * id)?;
            iw = self.mm(pipe, &p("indexer.proj"), &xa, ih)?;
            let s = ((ih * id) as f32).sqrt().recip();
            iw.iter_mut().for_each(|w| *w *= s);
        }
        for i in 0..b {
            self.kv[l].as_mut().unwrap().push(&k[i * hd..(i + 1) * hd], &v[i * hd..(i + 1) * hd])?;
            self.keys[l].as_mut().unwrap().push(&ik[i * id..(i + 1) * id], &[])?;
        }

        let block = ((self.o.mem / 16) / (hd * 8)).clamp(16, 1024);
        let at = Attn { nh, nkv: 1, hk: hd, hv: hd, scale: (hd as f32).sqrt().recip(), sinks: None, block, threads: self.o.threads };
        let kv = &**self.kv[l].as_ref().unwrap();
        let mut ctx = vec![0f32; b * nh * hd];
        for i in 0..b {
            let pos = pos0 + i;
            let cells = if pos + 1 > ix_k {
                let (mut keys, mut none) = (vec![], vec![]);
                self.keys[l].as_ref().unwrap().read(0, pos + 1, &mut keys, &mut none)?;
                Some(select(&iq[i * ih * id..(i + 1) * ih * id], &iw[i * ih..(i + 1) * ih], &keys, ix_k))
            } else {
                None
            };
            let sel = cells.as_deref().map_or(Sel::Range(0, pos), Sel::List);
            attend(kv, &at, &q[i * nh * hd..(i + 1) * nh * hd], &sel, &mut ctx[i * nh * hd..(i + 1) * nh * hd])?;
        }
        self.mm(pipe, &p("attn_output"), &Acts::new(ctx, nh * hd, b), d)
    }

    /// Sigmoid-routed experts in the latent width, plus the shared expert at full width.
    #[allow(clippy::too_many_arguments)]
    fn moe<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, src: &'s dyn Source, pipe: &mut Pipe, chunk: usize, l: usize, x: &[f32], routed: &[f32], b: usize) -> R<Vec<f32>>
    where
        'a: 's,
    {
        let (d, ne, nu, ffe, latent) = (self.c.d, self.c.ne, self.c.nu, self.c.ffe[l], self.c.latent);
        let (on_logits, renorm, scale) = (self.c.bias_on_logits, self.c.renorm, self.c.scale);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let ra = Acts::new(routed.to_vec(), d, b);
        let lg = self.mm(pipe, &p("ffn_gate_inp"), &ra, ne)?;
        let bias = self.tiny(&format!("blk.{l}.exp_probs_b.bias"))?;
        let mut by: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for (i, r) in lg.chunks_exact(ne).enumerate() {
            for (e, w) in route(r, bias, nu, on_logits, renorm, scale) {
                by.entry(e).or_default().push((i, w));
            }
        }
        let (un, dn) = (p("ffn_up_exps"), p("ffn_down_exps"));
        let mut jobs = vec![];
        for &e in by.keys() {
            for n in [&un, &dn] {
                let rows = self.g.t(n)?.rows() / ne;
                jobs.push(Job { name: format!("{n}@{e}"), ..self.job(n, e * rows, Some(rows))? });
            }
        }
        self.expert_loads += by.len() as u64;
        let mut ep = Pipe::new(sc, src, jobs, chunk, self.o.conns.max(1));

        // the dense matrices while the routed experts stream in
        let lat = self.mm(pipe, &p("ffn_latent_down"), &ra, latent)?;
        let xa = Acts::new(x.to_vec(), d, b);
        let mut h = self.mm(pipe, &p("ffn_up_shexp"), &xa, ffe)?;
        h.iter_mut().for_each(|v| *v = act(*v));
        let mut out = self.mm(pipe, &p("ffn_down_shexp"), &Acts::new(h, ffe, b), d)?;
        let mut mixed = vec![0f32; b * latent];
        for (e, toks) in &by {
            let sub: Vec<f32> = toks.iter().flat_map(|&(t, _)| lat[t * latent..(t + 1) * latent].iter().copied()).collect();
            let mut h = self.mm(&mut ep, &format!("{un}@{e}"), &Acts::new(sub, latent, toks.len()), ffe)?;
            h.iter_mut().for_each(|v| *v = act(*v));
            let y = self.mm(&mut ep, &format!("{dn}@{e}"), &Acts::new(h, ffe, toks.len()), latent)?;
            for (ti, &(t, w)) in toks.iter().enumerate() {
                mixed[t * latent..(t + 1) * latent].iter_mut().zip(&y[ti * latent..(ti + 1) * latent]).for_each(|(a, y)| *a += w * y);
            }
        }
        rms(&mut mixed, latent, Some(self.weight(l, "ffn_routed_norm")?), self.c.eps);
        let up = self.mm(pipe, &p("ffn_latent_up"), &Acts::new(mixed, latent, b), d)?;
        out.iter_mut().zip(&up).for_each(|(o, u)| *o += u);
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
        for st in self.kv.iter_mut().chain(self.keys.iter_mut()).flatten() {
            st.clear()?;
        }
        self.recr.iter_mut().for_each(|r| *r = Recurrent::default());
        self.pos = 0;
        Ok(())
    }
    fn block(&self) -> usize {
        self.max_tokens()
    }
    fn stats(&self) -> Stats {
        Stats { waited: self.waited, experts: self.expert_loads, resident: self.small.values().map(|v| v.len() * 4).sum() }
    }
    fn check(&self) -> R<String> {
        let c = &self.c;
        let mut jobs = vec![];
        let mut experts = 0u64;
        for l in 0..c.nl {
            self.layer_jobs(l, true, &mut jobs)?;
            let mut need = vec!["attn_norm", "hc_attn_read", "hc_attn_write", "hc_attn_mix"];
            if c.recr[l] {
                need.extend(["ssm_a", "ssm_norm"]);
                self.tiny(&format!("blk.{l}.ssm_dt.bias"))?;
            } else {
                need.extend(["indexer.q_norm", "indexer.k_norm"]);
                for n in ["indexer.q_norm", "indexer.k_norm"] {
                    self.tiny(&format!("blk.{l}.{n}.bias"))?;
                }
            }
            if c.ffe[l] > 0 || c.ff[l] > 0 {
                need.extend(["ffn_norm", "hc_ffn_read", "hc_ffn_write", "hc_ffn_mix"]);
            }
            if c.ffe[l] > 0 {
                need.extend(["hc_moe_read", "ffn_pre_exp_norm", "ffn_routed_norm"]);
                self.tiny(&format!("blk.{l}.exp_probs_b.bias"))?;
                for n in ["ffn_up_exps", "ffn_down_exps"] {
                    let t = self.g.t(&format!("blk.{l}.{n}.weight"))?;
                    experts += c.nu as u64 * (t.rows() / c.ne * t.row_bytes()) as u64;
                }
            }
            for n in need {
                self.weight(l, n)?;
            }
        }
        self.g.t("token_embd.weight")?;
        self.tiny("output_norm.weight")?;
        self.tiny("hc_head_read.weight")?;
        jobs.push(self.job(self.head(), 0, None)?);
        let dense: u64 = jobs.iter().map(|j| (j.rows * j.row_bytes) as u64).sum();
        let gb = |x: u64| x as f64 / 1e9;
        let linear = c.recr.iter().filter(|&&r| r).count();
        Ok(format!("nemochonk ok: {} layers ({linear} linear, {} sparse attention); a decoded token reads ~{:.1} GB ({:.1} GB dense + {:.1} GB routed experts)", c.nl, c.nl - linear, gb(dense + experts), gb(dense), gb(experts)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_template_merges_turns_and_sets_the_effort_once() {
        let m = Msg::new;
        assert_eq!(chat(&[m("user", "Hi")]), "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]");
        assert_eq!(
            chat(&[m("developer", "Be brief."), m("user", "a"), m("user", "b"), m("assistant", "c"), m("user", "d")]),
            "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]a\n\nb[/INST][THINK][/THINK]c</s>[INST]d[/INST][THINK][/THINK]"
        );
    }

    #[test]
    fn streams_are_read_as_one_and_written_through_the_mix() {
        // one token, two streams of 2; the RMS of [3, 4] is sqrt(12.5)
        let mut res = vec![1.0, 2.0, 4.0, 4.0];
        let x = read_streams(&res, &[1.0, 0.5], &[1.0, 1.0], 0.0);
        assert!((x[0] - 3.0 / 12.5f32.sqrt()).abs() < 1e-6 && (x[1] - 4.0 / 12.5f32.sqrt()).abs() < 1e-6);
        // the mix is [to][from]: stream 0 takes stream 1, stream 1 keeps half of itself
        write_streams(&mut res, &[10.0, 20.0], &[0.0, 1.0, 0.0, 0.5], &[0.0, 1.0], 2);
        assert_eq!(res, [4.0, 4.0, 12.0, 22.0]);
    }

    #[test]
    fn router_selects_on_the_biased_score_and_weighs_by_the_plain_one() {
        let logits = [0.0, 2.0, -2.0];
        let picked = |bias: [f32; 3], on_logits| route(&logits, &bias, 2, on_logits, true, 2.0);
        let r = picked([0.0; 3], false);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 0]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 2.0).abs() < 1e-6, "weights sum to the scale");
        // +1 lifts expert 2 over the others in probability space (0.12 + 1), but not in logit space (-1)
        assert_eq!(picked([0.0, 0.0, 1.0], false)[0].0, 2);
        assert_eq!(picked([0.0, 0.0, 1.0], true).iter().map(|x| x.0).collect::<Vec<_>>(), [1, 0]);
        let lifted = picked([0.0, 0.0, 1.0], false);
        assert!(lifted[0].1 < lifted[1].1, "the bias does not reach the weight");
    }

    #[test]
    fn indexer_weighs_rectified_head_scores() {
        // two heads of 2: head 0 looks along x, head 1 along -y
        let (q, keys) = ([1.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, -1.0, 0.0, 5.0, 0.5, 0.0]);
        assert_eq!(select(&q, &[1.0, 3.0], &keys, 2), [0, 1], "scores 1, 3, 0, 0.5");
        assert_eq!(select(&q, &[3.0, 1.0], &keys, 2), [0, 3], "scores 3, 1, 0, 1.5");
    }

    #[test]
    fn activation_and_layer_norm() {
        assert_eq!(act(-3.0), 0.0);
        assert!((act(1.0) - (16.0 * (1f32 / 16.0).tanh()).powi(2)).abs() < 1e-6);
        assert!(act(1e6) <= 256.0 && act(1e6) > 255.9);
        let mut x = vec![1.0, 3.0];
        layer_norm(&mut x, &[2.0, 2.0], &[0.0, 1.0], 0.0);
        assert_eq!(x, [-2.0, 3.0]);
    }
}
