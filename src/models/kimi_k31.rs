//! Kimi-K3.1-Pro (GGUF arch `kimi-k31`), ported from llama.cpp's `kimi-k31.cpp`.
//!
//! 93 layers: most are KDA (gated delta-rule linear attention: a causal conv + a per-head
//! 128x128 recurrent state, no KV cache), every fourth is MLA served absorbed from a 512-d latent
//! with no RoPE at all, restricted to the top-k cells a lightning indexer picks. A cross-layer
//! residual stack mixes banked layer inputs by softmax scores, and the feed-forward is a latent MoE
//! (experts run in a smaller space, SiTU activation) plus shared experts.
use super::{Attn, Engine, Entry, KvStore, Msg, Opts, Sel, Stats, attend_parts, kv_store, mm, mm_groups, raw_f32, rms, sigmoid, softplus};
use crate::gguf::{Gguf, Job, Pipe, R, Source, par_read};
use crate::quant::{Acts, dequant_row};
use std::collections::{BTreeMap, HashMap};
use std::thread::Scope;
use std::time::Duration;

pub const ENTRY: Entry = Entry {
    arch: "kimi-k31",
    about: "Kimi K3.1 Pro (2.8T MoE: KDA linear attention, nope-MLA + DSA, latent experts)",
    chat,
    eos: &[163586],
    load,
};

/// One `message` per turn. The single-turn form is verified; earlier assistant turns (which carry their
/// reply inside a `response` block) follow the same pattern and are best-effort.
fn chat(msgs: &[Msg]) -> String {
    let mut out = String::new();
    for m in msgs {
        let c = m.content.trim();
        out.push_str(&match m.role.as_str() {
            "system" | "developer" => format!("<|open|>message role=\"system\"<|sep|>{c}<|close|>message<|sep|><|end_of_msg|>"),
            "assistant" => format!("<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>{c}<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"),
            _ => format!("<|open|>message role=\"user\"<|sep|>{c}<|close|>message<|sep|><|end_of_msg|>"),
        });
    }
    out.push_str("<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>");
    out
}

fn load<'a>(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Box<dyn Engine + 'a>> {
    Ok(Box::new(Model::load(src, g, o)?))
}

struct Cfg {
    nl: usize,
    d: usize,
    nh: usize,
    eps: f32,
    ff: usize,
    ne: usize,
    nu: usize,
    ffe: usize,
    lead: usize,
    escale: f32,
    enorm: bool,
    lat: usize,
    // KDA
    khd: usize,
    conv: usize,
    lb: f32,
    // MLA
    qlr: usize,
    kvr: usize,
    hk: usize,
    hv: usize,
    rd: usize,
    // indexer
    ix_h: usize,
    ix_d: usize,
    ix_k: usize,
    ix_eps: f32,
    ix_own: Vec<bool>,
    // activations / residual stack
    situ: f32,
    situ_lin: f32,
    res: usize,
    kda: Vec<bool>,
}

impl Cfg {
    fn load(g: &Gguf) -> R<Cfg> {
        let k = |s: &str| format!("kimi-k31.{s}");
        let n = |s: &str| g.num(&k(s));
        let u = |s: &str| n(s).map(|x| x as usize);
        let nl = u("block_count")?;
        let kv = g.per_layer(&k("attention.head_count_kv"), nl)?;
        let own = g.nums(&k("attention.indexer.types")).map(|v| v.iter().map(|&x| x != 0.0).collect()).unwrap_or_else(|_| vec![true; nl]);
        if g.num(&k("expert_gating_func"))? as i64 != 2 {
            return Err("kimi-k31: only sigmoid expert gating is implemented".into());
        }
        Ok(Cfg {
            nl,
            d: u("embedding_length")?,
            nh: u("attention.head_count")?,
            eps: n("attention.layer_norm_rms_epsilon")? as f32,
            ff: u("feed_forward_length")?,
            ne: u("expert_count")?,
            nu: u("expert_used_count")?,
            ffe: u("expert_feed_forward_length")?,
            lead: u("leading_dense_block_count").unwrap_or(0),
            escale: n("expert_weights_scale").unwrap_or(1.0) as f32,
            enorm: n("expert_weights_norm").map_or(true, |x| x != 0.0),
            lat: u("expert_latent_length").unwrap_or(0),
            khd: u("kda.head_dim")?,
            conv: u("ssm.conv_kernel")?,
            lb: n("kda.gate_lower_bound").map_or(f32::NEG_INFINITY, |x| x as f32),
            qlr: u("attention.q_lora_rank")?,
            kvr: u("attention.kv_lora_rank")?,
            hk: u("attention.key_length_mla")?,
            hv: u("attention.value_length_mla")?,
            rd: u("rope.dimension_count")?,
            ix_h: u("attention.indexer.head_count")?,
            ix_d: u("attention.indexer.key_length")?,
            ix_k: u("attention.indexer.top_k")?,
            ix_eps: n("attention.layer_norm_eps").map_or(1e-5, |x| x as f32),
            ix_own: own,
            situ: n("activation.situ_beta")? as f32,
            situ_lin: n("activation.situ_linear_beta")? as f32,
            res: u("attn_res.block_size").unwrap_or(0),
            kda: kv.iter().map(|&x| x == 0).collect(),
        })
    }
}

/// Persistent state of one KDA layer: the last `conv - 1` projected inputs of q, k, v and the
/// per-head `khd x khd` delta-rule state (`s[h][i][j]`, i = key dim, j = value dim).
#[derive(Default)]
struct Kda {
    conv: [Vec<f32>; 3], // [conv - 1][d_inner] each
    s: Vec<f32>,
}

impl Kda {
    /// With a state file the big matrix is only resident while its layer runs.
    fn load(&mut self, path: Option<&str>) {
        if let (true, Some(path)) = (self.s.is_empty(), path) {
            if let Ok(raw) = std::fs::read(path) {
                self.s = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            }
        }
    }
    fn save(&mut self, path: Option<&str>) -> R<()> {
        if let Some(path) = path {
            if let Some(dir) = std::path::Path::new(path).parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(path, self.s.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            self.s = vec![];
        }
        Ok(())
    }
}

pub struct Model<'a> {
    src: &'a dyn Source,
    g: &'a Gguf,
    o: Opts,
    c: Cfg,
    norms: HashMap<String, Vec<f32>>,
    kda: Vec<Option<Kda>>,
    mla: Vec<Option<Box<dyn KvStore>>>,
    ik: Vec<Option<Box<dyn KvStore>>>,
    pos: usize,
    waited: Duration,
    expert_loads: u64,
}

/// situ(gate, up) = beta tanh(gate/beta) sigmoid(gate) * lin tanh(up/lin)
fn situ(g: f32, u: f32, beta: f32, lin: f32) -> f32 {
    let a = beta * (g / beta).tanh() * sigmoid(g);
    a * if lin > 0.0 { lin * (u / lin).tanh() } else { u }
}

fn l2_norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / x.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    x.iter_mut().for_each(|v| *v *= s);
}

fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let s = (var + eps).sqrt().recip();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * s * w[i] + b[i];
    }
}

/// Cross-layer residual attention: softmax over [score(bank_1) .. score(bank_n), score(cur)] with
/// score(x) = sum(rms_norm(x) * w); the output mixes the *raw* banked streams and `cur`.
fn res_mix(stack: &[Vec<f32>], cur: &[f32], w: &[f32], d: usize, b: usize, eps: f32) -> Vec<f32> {
    if stack.is_empty() {
        return cur.to_vec();
    }
    let score = |x: &[f32]| -> f32 {
        let s = (x.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt().recip();
        x.iter().zip(w).map(|(v, w)| v * s * w).sum()
    };
    let mut out = vec![0f32; b * d];
    for i in 0..b {
        let mut sc: Vec<f32> = stack.iter().map(|c| score(&c[i * d..(i + 1) * d])).collect();
        sc.push(score(&cur[i * d..(i + 1) * d]));
        let m = sc.iter().fold(f32::MIN, |a, b| a.max(*b));
        let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
        let z: f32 = e.iter().sum();
        let o = &mut out[i * d..(i + 1) * d];
        for (c, p) in stack.iter().zip(&e) {
            o.iter_mut().zip(&c[i * d..(i + 1) * d]).for_each(|(o, v)| *o += p / z * v);
        }
        o.iter_mut().zip(&cur[i * d..(i + 1) * d]).for_each(|(o, v)| *o += e[stack.len()] / z * v);
    }
    out
}

impl<'a> Model<'a> {
    pub fn load(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Model<'a>> {
        let c = Cfg::load(g)?;
        let names: Vec<&String> = g.tensors.iter().filter(|(_, t)| t.ty == 0 && t.dims.len() == 1).map(|(n, _)| n).collect();
        let reqs: Vec<_> = names.iter().map(|n| (g.tensors[*n].off, g.tensors[*n].row_bytes() * g.tensors[*n].rows())).collect();
        let data = par_read(src, &reqs, 16)?;
        let norms = names
            .into_iter()
            .zip(data)
            .map(|(n, d)| (n.clone(), d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()))
            .collect::<HashMap<String, Vec<f32>>>();
        let (kv_d, ik_d) = (c.kvr + c.rd, c.ix_d);
        let mla = (0..c.nl).map(|l| (!c.kda[l]).then(|| kv_store(&o, &format!("kimi-mla-{l}"), kv_d, c.kvr)).transpose()).collect::<R<Vec<_>>>()?;
        let ik = (0..c.nl).map(|l| (!c.kda[l] && c.ix_own[l]).then(|| kv_store(&o, &format!("kimi-ik-{l}"), ik_d, 0)).transpose()).collect::<R<Vec<_>>>()?;
        let kda = (0..c.nl).map(|l| c.kda[l].then(Kda::default)).collect();
        Ok(Model { src, g, o, c, norms, kda, mla, ik, pos: 0, waited: Duration::ZERO, expert_loads: 0 })
    }

    /// KDA layer state lives in a file under `--state` and is resident only while its layer runs.
    fn kda_path(&self, l: usize) -> Option<String> {
        self.o.state.as_ref().map(|d| format!("{d}/kimi-kda-{l}.bin"))
    }

    fn nrm(&self, name: &str) -> R<&[f32]> {
        self.norms.get(name).map(|v| &v[..]).ok_or_else(|| format!("missing tensor {name}").into())
    }

    fn has(&self, name: &str) -> bool {
        self.g.tensors.contains_key(name)
    }

    fn job(&self, name: &str, r0: usize, rows: Option<usize>) -> R<Job> {
        let t = self.g.t(name.split('@').next().unwrap())?;
        let rb = t.row_bytes();
        Ok(Job { name: name.into(), off: t.off + (r0 * rb) as u64, rows: rows.unwrap_or(t.rows()), row_bytes: rb })
    }

    fn mm(&self, pipe: &mut Pipe, name: &str, a: &Acts, rows: usize) -> R<Vec<f32>> {
        mm(self.g, self.o.threads, pipe, name, a, rows)
    }

    fn layer_jobs(&self, l: usize, jobs: &mut Vec<Job>) -> R<()> {
        let c = &self.c;
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let mut push = |n: String| -> R<()> {
            jobs.push(self.job(&n, 0, None)?);
            Ok(())
        };
        if c.kda[l] {
            for n in ["attn_q", "attn_k", "attn_v", "ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v", "ssm_f_a", "ssm_f_b", "ssm_beta", "ssm_g", "attn_output"] {
                push(p(n))?;
            }
        } else {
            for n in ["attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_k_b"] {
                push(p(n))?;
            }
            if c.ix_own[l] && self.has(&p("indexer.attn_q_b")) {
                for n in ["indexer.attn_q_b", "indexer.attn_k", "indexer.proj"] {
                    push(p(n))?;
                }
            }
            for n in ["attn_v_b", "attn_gate", "attn_output"] {
                push(p(n))?;
            }
        }
        if l < c.lead {
            for n in ["ffn_gate", "ffn_up", "ffn_down"] {
                push(p(n))?;
            }
        } else {
            for n in ["ffn_routed_down", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_routed_up"] {
                if self.has(&p(n)) {
                    push(p(n))?;
                }
            }
        }
        Ok(())
    }

    fn max_tokens(&self) -> usize {
        let c = &self.c;
        let d_inner = c.nh * c.khd;
        let per_token = (c.d * (8 + 10) + d_inner * 8 + c.nh * (c.kvr + c.rd) * 2 + 3 * c.ff.max(c.ffe * 2)) * 21 / 4;
        ((self.o.mem / 2) / per_token).max(1)
    }

    fn run(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        let (b, d, nl) = (toks.len(), self.c.d, self.c.nl);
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
        let mut h = vec![0f32; b * d];
        for i in 0..b {
            dequant_row(emb.ty, &rows[i], &mut h[i * d..(i + 1) * d]);
        }
        let pos0 = self.pos;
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
            let mut stack: Vec<Vec<f32>> = vec![];
            let mut sel: Vec<Vec<usize>> = vec![vec![]; b];
            for l in 0..nl {
                self.layer(sc, l, &mut pipe, chunk, &mut h, &mut stack, &mut sel, b, pos0)?;
            }
            self.waited += pipe.waited;
            if !logits {
                return Ok(None);
            }
            let c = &self.c;
            let i = b - 1;
            let last: Vec<Vec<f32>> = stack.iter().map(|s| s[i * d..(i + 1) * d].to_vec()).collect();
            let mut x = if c.res > 0 { res_mix(&last, &h[i * d..(i + 1) * d], self.nrm("output_res_score.weight")?, d, 1, c.eps) } else { h[i * d..(i + 1) * d].to_vec() };
            rms(&mut x, d, Some(self.nrm("output_norm.weight")?), c.eps);
            let lg = self.mm(&mut pipe, "output.weight", &Acts::new(x, d, 1), self.g.t("output.weight")?.rows())?;
            self.waited += pipe.waited;
            Ok(Some(lg))
        })?;
        self.pos += b;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, l: usize, pipe: &mut Pipe, chunk: usize, h: &mut Vec<f32>, stack: &mut Vec<Vec<f32>>, sel: &mut Vec<Vec<usize>>, b: usize, pos0: usize) -> R<()>
    where
        'a: 's,
    {
        let (d, eps, res) = (self.c.d, self.c.eps, self.c.res);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let src: &'a dyn Source = self.src;

        // ---- attention sub-block. The stack mixes the banked layer inputs; a banked layer then restarts
        // the running sum from its attention output alone.
        let mut cur = if res > 0 { res_mix(stack, h, self.nrm(&p("attn_res_score"))?, d, b, eps) } else { h.clone() };
        let banked = res > 0 && l % res == 0;
        if banked {
            stack.push(h.clone());
        }
        rms(&mut cur, d, Some(self.nrm(&p("attn_norm"))?), eps);
        let ao = if self.c.kda[l] { self.kda_layer(pipe, l, &cur, b)? } else { self.dsa_layer(pipe, l, &cur, sel, b, pos0)? };
        if banked {
            *h = ao;
        } else {
            h.iter_mut().zip(&ao).for_each(|(a, b)| *a += b);
        }

        // ---- feed-forward sub-block
        let mut cur = if res > 0 { res_mix(stack, h, self.nrm(&p("ffn_res_score"))?, d, b, eps) } else { h.clone() };
        rms(&mut cur, d, Some(self.nrm(&p("ffn_norm"))?), eps);
        let fo = if l < self.c.lead { self.dense(pipe, l, &cur, b)? } else { self.latent_moe(sc, src, pipe, chunk, l, &cur, b)? };
        h.iter_mut().zip(&fo).for_each(|(a, b)| *a += b);
        Ok(())
    }

    fn dense(&self, pipe: &mut Pipe, l: usize, x: &[f32], b: usize) -> R<Vec<f32>> {
        let c = &self.c;
        let xa = Acts::new(x.to_vec(), c.d, b);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let gt = self.mm(pipe, &p("ffn_gate"), &xa, c.ff)?;
        let up = self.mm(pipe, &p("ffn_up"), &xa, c.ff)?;
        let act: Vec<f32> = gt.iter().zip(&up).map(|(&g, &u)| situ(g, u, c.situ, c.situ_lin)).collect();
        self.mm(pipe, &p("ffn_down"), &Acts::new(act, c.ff, b), c.d)
    }

    /// Gated delta-rule linear attention (no KV cache): conv -> decay gate -> recurrence -> gated output.
    fn kda_layer(&mut self, pipe: &mut Pipe, l: usize, x: &[f32], b: usize) -> R<Vec<f32>> {
        let c = &self.c;
        let (nh, hd, di, kc) = (c.nh, c.khd, c.nh * c.khd, c.conv);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), c.d, b);
        let mut qkv = vec![];
        for n in ["attn_q", "attn_k", "attn_v"] {
            qkv.push(self.mm(pipe, &p(n), &xa, di)?);
        }
        let convw: Vec<Vec<f32>> = ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"].iter().map(|n| raw_f32(pipe, &p(n))).collect::<R<_>>()?;
        let f_a = self.mm(pipe, &p("ssm_f_a"), &xa, hd)?;
        let mut g1 = self.mm(pipe, &p("ssm_f_b"), &Acts::new(f_a, hd, b), di)?;
        let beta = self.mm(pipe, &p("ssm_beta"), &xa, nh)?;
        let g2 = self.mm(pipe, &p("ssm_g"), &xa, di)?;

        // persistent state for this layer
        let spill = self.kda_path(l);
        self.kda[l].as_mut().unwrap().load(spill.as_deref());
        let st = self.kda[l].as_mut().unwrap();
        if st.s.is_empty() {
            st.s = vec![0f32; nh * hd * hd];
            st.conv.iter_mut().for_each(|v| *v = vec![0f32; (kc - 1) * di]);
        }
        // causal depthwise conv over [history | new inputs], then SiLU
        let mut conv_out: Vec<Vec<f32>> = vec![];
        for (n, inp) in qkv.iter().enumerate() {
            let hist = &mut st.conv[n];
            let mut full = hist.clone();
            full.extend_from_slice(inp);
            let mut o = vec![0f32; b * di];
            for t in 0..b {
                for ch in 0..di {
                    let w = &convw[n][ch * kc..(ch + 1) * kc];
                    let s: f32 = (0..kc).map(|i| w[i] * full[(t + i) * di + ch]).sum();
                    o[t * di + ch] = s * sigmoid(s);
                }
            }
            *hist = full[b * di..].to_vec();
            conv_out.push(o);
        }
        // decay gate: g = lower_bound * sigmoid(-(a_h * (f_b(f_a x) + dt_bias))); beta = sigmoid(.)
        let dt = self.nrm(&p("ssm_dt").replace(".weight", ".bias"))?.to_vec();
        let a = self.nrm(&format!("blk.{l}.ssm_a"))?.to_vec();
        for t in 0..b {
            for ch in 0..di {
                let z = (g1[t * di + ch] + dt[ch]) * a[ch / hd];
                g1[t * di + ch] = if c.lb.is_finite() { c.lb * sigmoid(-z) } else { softplus(g1[t * di + ch] + dt[ch]) * a[ch / hd] };
            }
        }
        let mut out = vec![0f32; b * di];
        let scale = (hd as f32).powf(-0.5);
        let threads = self.o.threads.max(1);
        let st = self.kda[l].as_mut().unwrap();
        for t in 0..b {
            let (q, k, v) = (&conv_out[0][t * di..(t + 1) * di], &conv_out[1][t * di..(t + 1) * di], &conv_out[2][t * di..(t + 1) * di]);
            let (gt, bt) = (&g1[t * di..(t + 1) * di], &beta[t * nh..(t + 1) * nh]);
            let o = &mut out[t * di..(t + 1) * di];
            let step = |hh: usize, s: &mut [f32], o: &mut [f32]| {
                let (mut qh, mut kh) = (q[hh * hd..(hh + 1) * hd].to_vec(), k[hh * hd..(hh + 1) * hd].to_vec());
                l2_norm(&mut qh, c.eps);
                l2_norm(&mut kh, c.eps);
                let bh = sigmoid(bt[hh]);
                for i in 0..hd {
                    let dec = gt[hh * hd + i].exp();
                    s[i * hd..(i + 1) * hd].iter_mut().for_each(|x| *x *= dec);
                }
                let mut delta = vec![0f32; hd];
                for j in 0..hd {
                    let sj: f32 = (0..hd).map(|i| s[i * hd + j] * kh[i]).sum();
                    delta[j] = (v[hh * hd + j] - sj) * bh;
                }
                for i in 0..hd {
                    for j in 0..hd {
                        s[i * hd + j] += kh[i] * delta[j];
                    }
                }
                for j in 0..hd {
                    o[j] = (0..hd).map(|i| s[i * hd + j] * qh[i]).sum::<f32>() * scale;
                }
            };
            let per = nh.div_ceil(threads);
            std::thread::scope(|sc2| {
                for (ci, (s, o)) in st.s.chunks_mut(per * hd * hd).zip(o.chunks_mut(per * hd)).enumerate() {
                    let step = &step;
                    sc2.spawn(move || {
                        for (hi, (s, o)) in s.chunks_mut(hd * hd).zip(o.chunks_mut(hd)).enumerate() {
                            step(ci * per + hi, s, o);
                        }
                    });
                }
            });
        }
        // per-head RMSNorm, sigmoid gate from a full-rank projection, output projection
        let on = self.nrm(&p("ssm_norm"))?.to_vec();
        for t in 0..b {
            for hh in 0..nh {
                let o = &mut out[t * di + hh * hd..][..hd];
                rms(o, hd, Some(&on), c.eps);
            }
        }
        out.iter_mut().zip(&g2).for_each(|(o, g)| *o *= sigmoid(*g));
        self.kda[l].as_mut().unwrap().save(spill.as_deref())?;
        self.mm(pipe, &p("attn_output"), &Acts::new(out, di, b), c.d)
    }

    /// Nope-MLA served absorbed from the latent, over the top-k cells of the lightning indexer.
    fn dsa_layer(&mut self, pipe: &mut Pipe, l: usize, x: &[f32], sel: &mut [Vec<usize>], b: usize, pos0: usize) -> R<Vec<f32>> {
        let c = &self.c;
        let (nh, kvr, rd, hk, hv) = (c.nh, c.kvr, c.rd, c.hk, c.hv);
        let nope = hk - rd;
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), c.d, b);
        let mut qr = self.mm(pipe, &p("attn_q_a"), &xa, c.qlr)?;
        rms(&mut qr, c.qlr, Some(self.nrm(&p("attn_q_a_norm"))?), c.eps);
        let qra = Acts::new(qr, c.qlr, b);
        let q = self.mm(pipe, &p("attn_q_b"), &qra, nh * hk)?;
        let kvp = self.mm(pipe, &p("attn_kv_a_mqa"), &xa, kvr + rd)?;
        // absorb W_k_b into the query: per head, [128] nope part -> [512] latent space
        let accs: Vec<Acts> = (0..nh).map(|h| Acts::new((0..b).flat_map(|t| q[t * nh * hk + h * hk..][..nope].to_vec()).collect(), nope, b)).collect();
        let qabs = mm_groups(self.g, self.o.threads, pipe, &p("attn_k_b"), &accs)?; // [b][nh * kvr]

        // cache rows: K = [normed latent ; k_pe], V = latent
        let kvn = self.nrm(&p("attn_kv_a_norm"))?.to_vec();
        for t in 0..b {
            let mut lat = kvp[t * (kvr + rd)..][..kvr].to_vec();
            rms(&mut lat, kvr, Some(&kvn), c.eps);
            let mut krow = lat.clone();
            krow.extend_from_slice(&kvp[t * (kvr + rd) + kvr..][..rd]);
            self.mla[l].as_mut().unwrap().push(&krow, &lat)?;
        }

        // lightning indexer: top-k cells per token; layers without their own indexer reuse the last selection
        if c.ix_own[l] && self.has(&p("indexer.attn_q_b")) {
            let iq = self.mm(pipe, &p("indexer.attn_q_b"), &qra, c.ix_h * c.ix_d)?;
            let mut ik = self.mm(pipe, &p("indexer.attn_k"), &xa, c.ix_d)?;
            let iw = self.mm(pipe, &p("indexer.proj"), &xa, c.ix_h)?;
            let (kw, kb) = (self.nrm(&p("indexer.k_norm"))?.to_vec(), self.nrm(&format!("blk.{l}.indexer.k_norm.bias"))?.to_vec());
            for t in 0..b {
                layer_norm(&mut ik[t * c.ix_d..(t + 1) * c.ix_d], &kw, &kb, c.ix_eps);
                self.ik[l].as_mut().unwrap().push(&ik[t * c.ix_d..(t + 1) * c.ix_d], &[])?;
            }
            let store = self.ik[l].as_ref().unwrap();
            let wscale = ((c.ix_d * c.ix_h) as f32).powf(-0.5);
            for t in 0..b {
                let cells = pos0 + t + 1;
                let (mut kb2, mut vb) = (vec![], vec![]);
                store.read(0, cells, &mut kb2, &mut vb)?;
                let qh = &iq[t * c.ix_h * c.ix_d..(t + 1) * c.ix_h * c.ix_d];
                let mut sc: Vec<f32> = (0..cells)
                    .map(|j| {
                        let k = &kb2[j * c.ix_d..(j + 1) * c.ix_d];
                        (0..c.ix_h).map(|h| qh[h * c.ix_d..(h + 1) * c.ix_d].iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.0) * iw[t * c.ix_h + h] * wscale).sum()
                    })
                    .collect();
                let mut ix: Vec<usize> = (0..cells).collect();
                ix.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
                ix.truncate(c.ix_k.min(cells));
                ix.sort_unstable();
                sel[t] = ix;
                sc.clear();
            }
        }

        // attention over the selected cells: Q = [absorbed nope ; pe], one latent head, scale 1/sqrt(hk)
        let store = self.mla[l].as_ref().unwrap();
        let at = Attn { nh, nkv: 1, hk: kvr + rd, hv: kvr, scale: (hk as f32).powf(-0.5), sinks: None, block: ((self.o.mem / 16) / ((kvr + rd) * 8)).clamp(16, 1024), threads: self.o.threads };
        let mut ctx = vec![0f32; b * nh * kvr];
        for t in 0..b {
            let mut qq = vec![0f32; nh * (kvr + rd)];
            for h in 0..nh {
                qq[h * (kvr + rd)..][..kvr].copy_from_slice(&qabs[t * nh * kvr + h * kvr..][..kvr]);
                qq[h * (kvr + rd) + kvr..][..rd].copy_from_slice(&q[t * nh * hk + h * hk + nope..][..rd]);
            }
            let cells = pos0 + t + 1;
            let list: Vec<usize> = sel[t].iter().copied().filter(|&j| j < cells).collect();
            let s = Sel::List(&list);
            let all = Sel::Range(0, cells - 1);
            let parts: Vec<(&dyn KvStore, &Sel)> = vec![(&**store, if list.is_empty() { &all } else { &s })];
            attend_parts(&parts, &at, &qq, &mut ctx[t * nh * kvr..(t + 1) * nh * kvr])?;
        }
        // un-absorb the values per head ([512] latent -> [128]), gate, project out
        let accs: Vec<Acts> = (0..nh).map(|h| Acts::new((0..b).flat_map(|t| ctx[t * nh * kvr + h * kvr..][..kvr].to_vec()).collect(), kvr, b)).collect();
        let mut o = mm_groups(self.g, self.o.threads, pipe, &p("attn_v_b"), &accs)?; // [b][nh * hv]
        let gate = self.mm(pipe, &p("attn_gate"), &xa, nh * hv)?;
        o.iter_mut().zip(&gate).for_each(|(o, g)| *o *= sigmoid(*g));
        self.mm(pipe, &p("attn_output"), &Acts::new(o, nh * hv, b), c.d)
    }

    /// Routed experts run in the latent space (down-project, SiTU experts, norm, up-project); shared experts read x.
    #[allow(clippy::too_many_arguments)]
    fn latent_moe<'s, 'e>(&mut self, sc: &'s Scope<'s, 'e>, src: &'s dyn Source, pipe: &mut Pipe, chunk: usize, l: usize, x: &[f32], b: usize) -> R<Vec<f32>>
    where
        'a: 's,
    {
        let c = &self.c;
        let (d, ne, nu, ffe, lat) = (c.d, c.ne, c.nu, c.ffe, c.lat);
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let xa = Acts::new(x.to_vec(), d, b);
        let routed_in = if self.has(&p("ffn_routed_down")) { self.mm(pipe, &p("ffn_routed_down"), &xa, lat)? } else { x.to_vec() };
        let ld = if lat > 0 { lat } else { d };
        let lg = self.mm(pipe, &p("ffn_gate_inp"), &xa, ne)?;
        let bias = self.nrm(&format!("blk.{l}.exp_probs_b.bias"))?.to_vec();
        let mut by: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for i in 0..b {
            let pr: Vec<f32> = lg[i * ne..(i + 1) * ne].iter().map(|&v| sigmoid(v)).collect();
            let mut ix: Vec<usize> = (0..ne).collect();
            ix.sort_by(|&a, &c2| (pr[c2] + bias[c2]).total_cmp(&(pr[a] + bias[a])).then(a.cmp(&c2)));
            ix.truncate(nu);
            let z = ix.iter().map(|&e| pr[e]).sum::<f32>().max(6.103_515_6e-5);
            for &e in &ix {
                let w = if c.enorm { pr[e] / z } else { pr[e] } * c.escale;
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

        // shared experts while the routed ones stream in
        let mut shared = vec![0f32; b * d];
        if self.has(&p("ffn_gate_shexp")) {
            let sg = self.mm(pipe, &p("ffn_gate_shexp"), &xa, self.g.t(&p("ffn_gate_shexp"))?.rows())?;
            let su = self.mm(pipe, &p("ffn_up_shexp"), &xa, self.g.t(&p("ffn_up_shexp"))?.rows())?;
            let sf = sg.len() / b;
            let act: Vec<f32> = sg.iter().zip(&su).map(|(&g, &u)| situ(g, u, c.situ, c.situ_lin)).collect();
            shared = self.mm(pipe, &p("ffn_down_shexp"), &Acts::new(act, sf, b), d)?;
        }
        let mut acc = vec![0f32; b * ld];
        for (e, toks) in &by {
            let sub: Vec<f32> = toks.iter().flat_map(|&(t, _)| routed_in[t * ld..(t + 1) * ld].iter().copied()).collect();
            let sa = Acts::new(sub, ld, toks.len());
            let g1 = self.mm(&mut ep, &format!("{gn}@{e}"), &sa, ffe)?;
            let u1 = self.mm(&mut ep, &format!("{un}@{e}"), &sa, ffe)?;
            let act: Vec<f32> = g1.iter().zip(&u1).map(|(&g, &u)| situ(g, u, c.situ, c.situ_lin)).collect();
            let y = self.mm(&mut ep, &format!("{dn}@{e}"), &Acts::new(act, ffe, toks.len()), ld)?;
            for (ti, &(t, w)) in toks.iter().enumerate() {
                acc[t * ld..(t + 1) * ld].iter_mut().zip(&y[ti * ld..(ti + 1) * ld]).for_each(|(a, y)| *a += w * y);
            }
        }
        self.waited += ep.waited;
        let rn = format!("blk.{l}.ffn_routed_norm.weight");
        if self.norms.contains_key(&rn) {
            rms(&mut acc, ld, Some(&self.norms[&rn]), c.eps);
        }
        let mut out = if self.has(&p("ffn_routed_up")) { self.mm(pipe, &p("ffn_routed_up"), &Acts::new(acc, ld, b), d)? } else { acc };
        out.iter_mut().zip(&shared).for_each(|(a, s)| *a += s);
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
        for st in self.mla.iter_mut().chain(self.ik.iter_mut()).flatten() {
            st.clear()?;
        }
        for l in 0..self.c.nl {
            if self.kda[l].is_some() {
                self.kda[l] = Some(Kda::default());
                if let Some(path) = self.kda_path(l) {
                    let _ = std::fs::remove_file(path); // else `Kda::load` would resurrect the old state
                }
            }
        }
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
            let mut need = vec![p("attn_norm"), p("ffn_norm")];
            if c.res > 0 {
                need.extend([p("attn_res_score"), p("ffn_res_score")]);
            }
            if c.kda[l] {
                need.extend([p("ssm_norm"), format!("blk.{l}.ssm_a"), format!("blk.{l}.ssm_dt.bias")]);
            } else {
                need.extend([p("attn_q_a_norm"), p("attn_kv_a_norm")]);
                if c.ix_own[l] && self.has(&p("indexer.attn_q_b")) {
                    need.extend([p("indexer.k_norm"), format!("blk.{l}.indexer.k_norm.bias")]);
                }
            }
            if l >= c.lead {
                need.push(format!("blk.{l}.exp_probs_b.bias"));
                for n in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                    self.g.t(&p(n))?;
                }
            }
            for n in need {
                if !self.norms.contains_key(&n) {
                    return Err(format!("missing norm/scale tensor {n}").into());
                }
            }
        }
        for n in ["token_embd.weight", "output_norm.weight"] {
            self.g.t(n)?;
        }
        if c.res > 0 {
            self.nrm("output_res_score.weight")?;
        }
        jobs.push(self.job("output.weight", 0, None)?);
        let dense: u64 = jobs.iter().map(|j| (j.rows * j.row_bytes) as u64).sum();
        let mut exp = 0u64;
        for l in c.lead..c.nl {
            for n in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                let t = self.g.t(&format!("blk.{l}.{n}.weight"))?;
                exp += c.nu as u64 * (t.rows() / c.ne * t.row_bytes()) as u64;
            }
        }
        let gb = |x: u64| x as f64 / 1e9;
        Ok(format!("kimi-k31 ok: {} layers ({} KDA, {} MLA); a decoded token reads ~{:.1} GB ({:.1} GB dense + {:.1} GB routed experts)", c.nl, c.kda.iter().filter(|&&k| k).count(), c.kda.iter().filter(|&&k| !k).count(), gb(dense + exp), gb(dense), gb(exp)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn situ_is_silu_like_for_small_inputs() {
        // beta tanh(g/beta) ~ g for |g| << beta, so situ ~ silu(g) * u
        let (g, u) = (0.1f32, 0.7f32);
        let silu = g * sigmoid(g);
        assert!((situ(g, u, 4.0, 25.0) - silu * u).abs() < 1e-3);
        assert!(situ(50.0, 1.0, 4.0, 0.0).abs() <= 4.0 + 1e-3, "the gate saturates at beta");
    }

    #[test]
    fn residual_mix_is_a_convex_combination() {
        let d = 4;
        let stack = vec![vec![1.0, 2.0, 3.0, 4.0], vec![-1.0, 0.5, 0.0, 2.0]];
        let cur = vec![0.3, 0.3, 0.3, 0.3];
        let out = res_mix(&stack, &cur, &[1.0, -1.0, 0.5, 2.0], d, 1, 1e-6);
        for j in 0..d {
            let lo = [stack[0][j], stack[1][j], cur[j]].iter().cloned().fold(f32::MAX, f32::min);
            let hi = [stack[0][j], stack[1][j], cur[j]].iter().cloned().fold(f32::MIN, f32::max);
            assert!(out[j] >= lo - 1e-5 && out[j] <= hi + 1e-5);
        }
        assert_eq!(res_mix(&[], &cur, &[1.0; 4], d, 1, 1e-6), cur, "an empty stack passes the stream through");
    }

    #[test]
    fn l2_norm_gives_unit_vectors_and_layer_norm_zero_mean() {
        let mut v = vec![3.0, 4.0];
        l2_norm(&mut v, 1e-6);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut x = vec![1.0, 2.0, 3.0, 4.0];
        layer_norm(&mut x, &[1.0; 4], &[0.0; 4], 1e-5);
        assert!(x.iter().sum::<f32>().abs() < 1e-5);
    }
}
