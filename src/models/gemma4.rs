//! Gemma 4 forward pass: sliding/global GQA attention, optional KV sharing (E2B), optional
//! per-layer embeddings (E2B), optional dense+MoE feed-forward (26B A4B).
//! The pass is layer-major over a block of tokens: for every layer the weights stream through a
//! `Pipe`, are used for the whole block, and are dropped; only the hidden states and KV stay.
//! For MoE layers only the experts the block actually routes to are ever fetched.
use super::{Attn, Engine, Entry, KvStore, Msg, Opts, Sel, Stats, attend, gelu, kv_store, mm, rms, rope};
use crate::gguf::{Gguf, Job, Pipe, R, Source, par_read};
use crate::quant::{Acts, dequant_q6k};
use std::collections::{BTreeMap, HashMap};
use std::thread::Scope;
use std::time::Duration;

pub const ENTRY: Entry = Entry {
    arch: "gemma4",
    about: "Gemma 4 (E2B and the 26B A4B MoE)",
    chat,
    eos: &[1, 106],
    load,
};

/// `<|turn>user\n…<turn|>\n<|turn>model\n…`; a system prompt is folded into the first user turn.
fn chat(msgs: &[Msg]) -> String {
    let (mut out, mut sys) = (String::new(), String::new());
    for m in msgs {
        if matches!(m.role.as_str(), "system" | "developer") {
            sys.push_str(m.content.trim());
            sys.push_str("\n\n");
            continue;
        }
        let role = if m.role == "assistant" { "model" } else { "user" };
        out.push_str(&format!("<|turn>{role}\n"));
        if role == "user" {
            out.push_str(&std::mem::take(&mut sys));
        }
        out.push_str(&format!("{}<turn|>\n", m.content.trim()));
    }
    if !sys.is_empty() {
        out.push_str(&format!("<|turn>user\n{}<turn|>\n", sys.trim_end()));
    }
    out.push_str("<|turn>model\n");
    out
}

fn load<'a>(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Box<dyn Engine + 'a>> {
    Ok(Box::new(Model::load(src, g, o)?))
}

pub struct Model<'a> {
    src: &'a dyn Source,
    g: &'a Gguf,
    o: Opts,
    nl: usize,
    d: usize,
    nh: usize,
    nkv: Vec<usize>,
    ffn: Vec<usize>,
    hd: [usize; 2], // [sliding, global]
    win: usize,
    sliding: Vec<bool>,
    fs: usize, // first layer that reuses K/V (== nl when nothing is shared)
    ple: usize,
    n_exp: usize,
    n_used: usize,
    ff_exp: usize,
    cap: f32,
    eps: f32,
    inv: [Vec<f32>; 2],
    norms: HashMap<String, Vec<f32>>,
    kv: Vec<Box<dyn KvStore>>,
    pub pos: usize,
    pub waited: Duration,
    pub expert_loads: u64,
}

/// Gemma 4 router: softmax over all experts, keep the top `k`, renormalise those, then apply the
/// learned per-expert scale. Returns (expert ids, weights).
fn route(logits: &[f32], k: usize, scale: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let m = logits.iter().fold(f32::MIN, |m, v| m.max(*v));
    let p: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect(); // normalisation cancels below
    let mut ix: Vec<usize> = (0..p.len()).collect();
    ix.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    ix.truncate(k);
    let z: f32 = ix.iter().map(|&i| p[i]).sum();
    let w = ix.iter().map(|&i| p[i] / z * scale[i]).collect();
    (ix, w)
}

impl<'a> Model<'a> {
    pub fn load(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Model<'a>> {
        let nl = g.num("gemma4.block_count")? as usize;
        let sliding: Vec<bool> = g.nums("gemma4.attention.sliding_window_pattern")?.iter().map(|&x| x != 0.0).collect();
        let hd = [g.num("gemma4.attention.key_length_swa")? as usize, g.num("gemma4.attention.key_length")? as usize];
        // all 1-D F32 tensors (norms, scales, rope factors) are tiny: keep them resident.
        // 2-D F32 tensors (the MoE routers) are streamed like any other weight.
        let names: Vec<&String> = g.tensors.iter().filter(|(_, t)| t.ty == 0 && t.dims.len() == 1).map(|(n, _)| n).collect();
        let reqs: Vec<_> = names.iter().map(|n| (g.tensors[*n].off, g.tensors[*n].row_bytes() * g.tensors[*n].rows())).collect();
        let data = par_read(src, &reqs, 16)?;
        let norms = names
            .into_iter()
            .zip(data)
            .map(|(n, d)| (n.clone(), d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()))
            .collect::<HashMap<String, Vec<f32>>>();
        let table = |hd: usize, base: f64, fac: Option<&Vec<f32>>| -> Vec<f32> {
            (0..hd / 2).map(|i| (base.powf(-2.0 * i as f64 / hd as f64) / fac.map_or(1.0, |f| f[i] as f64)) as f32).collect()
        };
        let inv = [
            table(hd[0], g.num("gemma4.rope.freq_base_swa")?, None),
            table(hd[1], g.num("gemma4.rope.freq_base")?, norms.get("rope_freqs.weight")),
        ];
        let fs = nl - g.num("gemma4.attention.shared_kv_layers")? as usize;
        let opt = |k: &str| g.num(k).map_or(0, |x| x as usize);
        let nkv = g.per_layer("gemma4.attention.head_count_kv", nl)?;
        let kv = (0..fs)
            .map(|l| {
                let d = nkv[l] * hd[(!sliding[l]) as usize];
                kv_store(&o, &format!("gemma-{l}"), d, d)
            })
            .collect::<R<Vec<_>>>()?;
        Ok(Model {
            src,
            g,
            o,
            nl,
            d: g.num("gemma4.embedding_length")? as usize,
            nh: g.num("gemma4.attention.head_count")? as usize,
            nkv,
            ffn: g.per_layer("gemma4.feed_forward_length", nl)?,
            hd,
            win: g.num("gemma4.attention.sliding_window")? as usize,
            sliding,
            fs,
            ple: opt("gemma4.embedding_length_per_layer_input"),
            n_exp: opt("gemma4.expert_count"),
            n_used: opt("gemma4.expert_used_count"),
            ff_exp: opt("gemma4.expert_feed_forward_length"),
            cap: g.num("gemma4.final_logit_softcapping")? as f32,
            eps: g.num("gemma4.attention.layer_norm_rms_epsilon")? as f32,
            inv,
            norms,
            kv,
            pos: 0,
            waited: Duration::ZERO,
            expert_loads: 0,
        })
    }

    fn resident_bytes(&self) -> usize {
        self.norms.values().map(|v| v.len() * 4).sum()
    }

    /// How many tokens one pass may carry under the memory budget (about half of it is activations).
    fn max_tokens(&self) -> usize {
        let hdm = self.hd[0].max(self.hd[1]);
        let ffm = self.ffn.iter().copied().max().unwrap_or(0).max(self.ff_exp * 2);
        let per_token = (6 * self.d + 2 * self.nh * hdm + 3 * ffm) * 21 / 4; // f32 copies + Q8 shadows
        ((self.o.mem / 2) / per_token).max(1)
    }

    fn nrm(&self, name: &str) -> &[f32] {
        &self.norms[name]
    }

    fn has(&self, name: &str) -> bool {
        self.g.tensors.contains_key(name)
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
    fn layer_jobs(&self, l: usize, jobs: &mut Vec<Job>) -> R<()> {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        if self.ple > 0 {
            jobs.push(self.job("per_layer_model_proj.weight", l * self.ple, Some(self.ple))?);
        }
        jobs.push(self.job(&p("attn_q"), 0, None)?);
        if l < self.fs {
            jobs.push(self.job(&p("attn_k"), 0, None)?);
            if self.has(&p("attn_v")) {
                jobs.push(self.job(&p("attn_v"), 0, None)?);
            }
        }
        jobs.push(self.job(&p("attn_output"), 0, None)?);
        if self.has(&p("ffn_gate_inp")) {
            jobs.push(self.job(&p("ffn_gate_inp"), 0, None)?);
        }
        for n in ["ffn_gate", "ffn_up", "ffn_down"] {
            jobs.push(self.job(&p(n), 0, None)?);
        }
        if self.ple > 0 {
            jobs.push(self.job(&p("inp_gate"), 0, None)?);
            jobs.push(self.job(&p("proj"), 0, None)?);
        }
        Ok(())
    }

    /// Run `toks` through all layers. Returns logits for the last token if requested.
    fn run(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        let (b, d, nl) = (toks.len(), self.d, self.nl);
        let g = self.g;
        let emb = g.t("token_embd.weight")?;
        let pl = if self.ple > 0 { Some(g.t("per_layer_token_embd.weight")?) } else { None };
        let erb = emb.row_bytes();
        // 1. the per-token rows (embedding, plus per-layer embedding on E2B), fetched in parallel
        let mut reqs = vec![];
        for &t in toks {
            if t as usize >= emb.rows() {
                return Err(format!("token id {t} out of range").into());
            }
            reqs.push((emb.off + t as u64 * erb as u64, erb));
            if let Some(pl) = pl {
                reqs.push((pl.off + t as u64 * pl.row_bytes() as u64, pl.row_bytes()));
            }
        }
        let stride = if pl.is_some() { 2 } else { 1 };
        let rows = par_read(self.src, &reqs, 16)?;
        let mut h = vec![0f32; b * d];
        for i in 0..b {
            dequant_q6k(&rows[stride * i], &mut h[i * d..(i + 1) * d]);
        }
        h.iter_mut().for_each(|x| *x *= (d as f32).sqrt());
        let h0a = (self.ple > 0).then(|| Acts::new(h.clone(), d, b));

        // 2. the weight jobs of the dense/attention part, in the order the layers consume them
        let mut jobs = vec![];
        for l in 0..nl {
            self.layer_jobs(l, &mut jobs)?;
        }
        if logits {
            jobs.push(self.job("token_embd.weight", 0, None)?);
        }

        let conns = self.o.conns.max(1);
        let pipes = if self.n_exp > 0 { 4 } else { 2 }; // MoE runs two pipes at once
        let chunk = (self.o.mem / pipes / (conns + 1)).max(64 << 10);
        let src = self.src;
        let pos0 = self.pos;
        let out = std::thread::scope(|sc| -> R<Option<Vec<f32>>> {
            let mut pipe = Pipe::new(sc, src, jobs, chunk, conns);
            for l in 0..nl {
                self.layer(sc, l, &mut pipe, chunk, &mut h, h0a.as_ref(), &rows, b, pos0)?;
            }
            if !logits {
                self.waited += pipe.waited;
                return Ok(None);
            }
            let mut x = h[(b - 1) * d..].to_vec();
            rms(&mut x, d, Some(self.nrm("output_norm.weight")), self.eps);
            let a = Acts::new(x, d, 1);
            let mut lg = self.mm(&mut pipe, "token_embd.weight", &a, emb.rows())?;
            self.waited += pipe.waited;
            lg.iter_mut().for_each(|x| *x = self.cap * (*x / self.cap).tanh());
            Ok(Some(lg))
        })?;
        // sliding caches only ever need the last `win` positions
        self.pos += b;
        let keep = self.pos.saturating_sub(self.win);
        for l in 0..self.fs {
            if self.sliding[l] {
                self.kv[l].trim(keep)?;
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer<'s, 'e>(
        &mut self,
        sc: &'s Scope<'s, 'e>,
        l: usize,
        pipe: &mut Pipe,
        chunk: usize,
        h: &mut [f32],
        h0a: Option<&Acts>,
        rows: &[Vec<u8>],
        b: usize,
        pos0: usize,
    ) -> R<()>
    where
        'a: 's,
    {
        let (d, nh, ple, eps) = (self.d, self.nh, self.ple, self.eps);
        let sl = self.sliding[l];
        let (hd, inv) = (self.hd[!sl as usize], self.inv[!sl as usize].clone());
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let src: &'a dyn Source = self.src;

        // per-layer input (E2B): norm(proj(h0)) + token part, scaled
        let mut pli = vec![];
        if let Some(h0a) = h0a {
            pli = self.mm(pipe, "per_layer_model_proj.weight", h0a, ple)?;
            let pn = self.nrm("per_layer_proj_norm.weight").to_vec();
            let mut tok = vec![0f32; ple];
            for i in 0..b {
                let r = &mut pli[i * ple..(i + 1) * ple];
                r.iter_mut().for_each(|x| *x *= (d as f32).powf(-0.5));
                rms(r, ple, Some(&pn), eps);
                dequant_q6k(&rows[2 * i + 1][l * 210..(l + 1) * 210], &mut tok);
                for (x, t) in r.iter_mut().zip(&tok) {
                    *x = (*x + t * (ple as f32).sqrt()) * std::f32::consts::FRAC_1_SQRT_2;
                }
            }
        }

        // ---- attention (grouped-query: q head hh reads kv head hh / (nh / nkv))
        let mut x = h.to_vec();
        rms(&mut x, d, Some(self.nrm(&p("attn_norm"))), eps);
        let xa = Acts::new(x, d, b);
        let mut q = self.mm(pipe, &p("attn_q"), &xa, nh * hd)?;
        rms(&mut q, hd, Some(self.nrm(&p("attn_q_norm"))), eps);
        for i in 0..b {
            for hh in 0..nh {
                rope(&mut q[(i * nh + hh) * hd..][..hd], pos0 + i, &inv);
            }
        }
        let srcl = if l < self.fs {
            let nkv = self.nkv[l];
            let mut k = self.mm(pipe, &p("attn_k"), &xa, nkv * hd)?;
            // global MoE layers have no v_proj: V is the raw k_proj output (before k_norm and rope)
            let mut v = if self.has(&p("attn_v")) { self.mm(pipe, &p("attn_v"), &xa, nkv * hd)? } else { k.clone() };
            rms(&mut k, hd, Some(self.nrm(&p("attn_k_norm"))), eps);
            rms(&mut v, hd, None, eps);
            for i in 0..b {
                for kh in 0..nkv {
                    rope(&mut k[(i * nkv + kh) * hd..][..hd], pos0 + i, &inv);
                }
            }
            for i in 0..b {
                self.kv[l].push(&k[i * nkv * hd..(i + 1) * nkv * hd], &v[i * nkv * hd..(i + 1) * nkv * hd])?;
            }
            l
        } else {
            // reuse the last non-shared layer of the same attention type
            (0..self.fs).rev().find(|&j| self.sliding[j] == sl).ok_or("no K/V source layer")?
        };
        // flash-style attention over this layer's (possibly disk-backed) cache
        let nkv = self.nkv[srcl];
        let at = Attn { nh, nkv, hk: hd, hv: hd, scale: 1.0, sinks: None, block: ((self.o.mem / 16) / (nkv * hd * 8)).clamp(16, 1024), threads: self.o.threads };
        let kv = &*self.kv[srcl];
        let mut ctx = vec![0f32; b * nh * hd];
        for i in 0..b {
            let pos = pos0 + i;
            let lo = if sl { (pos + 1).saturating_sub(self.win).max(kv.base()) } else { kv.base() };
            attend(kv, &at, &q[i * nh * hd..(i + 1) * nh * hd], &Sel::Range(lo, pos), &mut ctx[i * nh * hd..(i + 1) * nh * hd])?;
        }
        let ca = Acts::new(ctx, nh * hd, b);
        let mut o = self.mm(pipe, &p("attn_output"), &ca, d)?;
        rms(&mut o, d, Some(self.nrm(&p("post_attention_norm"))), eps);
        h.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

        // ---- feed-forward: the dense GLU, plus (MoE layers) the routed experts in parallel
        let moe = self.has(&p("ffn_gate_inp"));
        let mut ep = None;
        let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        if moe {
            // the router sees the raw residual; start fetching exactly the experts it picks
            let mut rn = h.to_vec();
            rms(&mut rn, d, None, eps);
            let rs = self.nrm(&p("ffn_gate_inp").replace(".weight", ".scale"));
            for r in rn.chunks_exact_mut(d) {
                r.iter_mut().zip(rs).for_each(|(x, s)| *x *= s * (d as f32).powf(-0.5));
            }
            let lg = self.mm(pipe, &p("ffn_gate_inp"), &Acts::new(rn, d, b), self.n_exp)?;
            let es = self.nrm(&p("ffn_down_exps").replace(".weight", ".scale")).to_vec();
            for i in 0..b {
                let (ix, w) = route(&lg[i * self.n_exp..(i + 1) * self.n_exp], self.n_used, &es);
                for (e, w) in ix.into_iter().zip(w) {
                    by_expert.entry(e).or_default().push((i, w));
                }
            }
            let (gu, dn) = (p("ffn_gate_up_exps"), p("ffn_down_exps"));
            let (gur, dnr) = (self.g.t(&gu)?.rows() / self.n_exp, self.g.t(&dn)?.rows() / self.n_exp);
            let mut jobs = vec![];
            for &e in by_expert.keys() {
                jobs.push(Job { name: format!("{gu}@{e}"), ..self.job(&gu, e * gur, Some(gur))? });
                jobs.push(Job { name: format!("{dn}@{e}"), ..self.job(&dn, e * dnr, Some(dnr))? });
            }
            self.expert_loads += by_expert.len() as u64;
            ep = Some(Pipe::new(sc, src, jobs, chunk, self.o.conns.max(1)));
        }

        let mut x = h.to_vec();
        rms(&mut x, d, Some(self.nrm(&p("ffn_norm"))), eps);
        let xa = Acts::new(x, d, b);
        let ff = self.ffn[l];
        let mut gate = self.mm(pipe, &p("ffn_gate"), &xa, ff)?;
        let up = self.mm(pipe, &p("ffn_up"), &xa, ff)?;
        gate.iter_mut().zip(&up).for_each(|(g, u)| *g = gelu(*g) * u);
        drop(up);
        let ga = Acts::new(gate, ff, b);
        let mut dn = self.mm(pipe, &p("ffn_down"), &ga, d)?;
        if let Some(mut ep) = ep {
            rms(&mut dn, d, Some(self.nrm(&p("post_ffw_norm_1"))), eps);
            let mut x2 = h.to_vec();
            rms(&mut x2, d, Some(self.nrm(&p("pre_ffw_norm_2"))), eps);
            let (gu, dwn, fe) = (p("ffn_gate_up_exps"), p("ffn_down_exps"), self.ff_exp);
            let mut mo = vec![0f32; b * d];
            for (e, toks) in &by_expert {
                let sub: Vec<f32> = toks.iter().flat_map(|&(t, _)| x2[t * d..(t + 1) * d].iter().copied()).collect();
                let mut g2 = self.mm(&mut ep, &format!("{gu}@{e}"), &Acts::new(sub, d, toks.len()), 2 * fe)?;
                let act: Vec<f32> = g2.chunks_exact_mut(2 * fe).flat_map(|r| (0..fe).map(|j| gelu(r[j]) * r[fe + j]).collect::<Vec<_>>()).collect();
                let y = self.mm(&mut ep, &format!("{dwn}@{e}"), &Acts::new(act, fe, toks.len()), d)?;
                for (ti, &(t, w)) in toks.iter().enumerate() {
                    mo[t * d..(t + 1) * d].iter_mut().zip(&y[ti * d..(ti + 1) * d]).for_each(|(a, y)| *a += w * y);
                }
            }
            self.waited += ep.waited;
            rms(&mut mo, d, Some(self.nrm(&p("post_ffw_norm_2"))), eps);
            dn.iter_mut().zip(&mo).for_each(|(a, b)| *a += b);
        }
        rms(&mut dn, d, Some(self.nrm(&p("post_ffw_norm"))), eps);
        h.iter_mut().zip(&dn).for_each(|(a, b)| *a += b);

        // ---- per-layer embedding block (E2B only)
        if ple > 0 {
            let ha = Acts::new(h.to_vec(), d, b);
            let mut gt = self.mm(pipe, &p("inp_gate"), &ha, ple)?;
            gt.iter_mut().zip(&pli).for_each(|(g, p)| *g = gelu(*g) * p);
            let ga = Acts::new(gt, ple, b);
            let mut pr = self.mm(pipe, &p("proj"), &ga, d)?;
            rms(&mut pr, d, Some(self.nrm(&p("post_norm"))), eps);
            h.iter_mut().zip(&pr).for_each(|(a, b)| *a += b);
        }
        let scale = self.nrm(&p("layer_output_scale"))[0];
        h.iter_mut().for_each(|a| *a *= scale);
        Ok(())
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
        self.kv.iter_mut().try_for_each(|k| k.clear())?;
        self.pos = 0;
        Ok(())
    }
    fn block(&self) -> usize {
        self.max_tokens()
    }
    fn stats(&self) -> Stats {
        Stats { waited: self.waited, experts: self.expert_loads, resident: self.resident_bytes() }
    }
    fn check(&self) -> R<String> {
        let mut jobs = vec![];
        for l in 0..self.nl {
            self.layer_jobs(l, &mut jobs)?;
            let p = |s: &str| format!("blk.{l}.{s}.weight");
            let mut need = vec!["attn_norm", "attn_q_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "layer_output_scale"];
            if l < self.fs {
                need.push("attn_k_norm");
            }
            if self.has(&p("ffn_gate_inp")) {
                need.extend(["post_ffw_norm_1", "post_ffw_norm_2", "pre_ffw_norm_2"]);
            }
            for n in need {
                if !self.norms.contains_key(&p(n)) {
                    return Err(format!("missing norm/scale tensor {}", p(n)).into());
                }
            }
        }
        jobs.push(self.job("token_embd.weight", 0, None)?);
        let dense: u64 = jobs.iter().map(|j| (j.rows * j.row_bytes) as u64).sum();
        let mut exp = 0u64;
        for l in 0..self.nl {
            if self.has(&format!("blk.{l}.ffn_gate_inp.weight")) {
                let slab = |n: &str| -> R<u64> {
                    let t = self.g.t(&format!("blk.{l}.{n}.weight"))?;
                    Ok((t.rows() / self.n_exp * t.row_bytes()) as u64)
                };
                exp += self.n_used as u64 * (slab("ffn_gate_up_exps")? + slab("ffn_down_exps")?);
            }
        }
        let gb = |x: u64| x as f64 / 1e9;
        Ok(format!("gemma4 ok: {} layers; a decoded token reads ~{:.2} GB ({:.2} GB dense + {:.2} GB routed experts)", self.nl, gb(dense + exp), gb(dense), gb(exp)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_topk_renorm_and_scale() {
        let logits = [0.0, 2.0, 1.0, -1.0, 2.0];
        let scale = [1.0, 1.0, 2.0, 1.0, 0.5];
        let (ix, w) = route(&logits, 3, &scale);
        assert_eq!(ix, [1, 4, 2]); // ties broken by lower index
        let z = 2.0f32.exp() * 2.0 + 1.0f32.exp();
        let want = [2.0f32.exp() / z, 2.0f32.exp() / z * 0.5, 1.0f32.exp() / z * 2.0];
        for (a, b) in w.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn rms_without_weight_is_unit_rms() {
        let mut x = vec![3.0, -4.0, 0.0, 12.0];
        rms(&mut x, 4, None, 0.0);
        assert!((x.iter().map(|v| v * v).sum::<f32>() / 4.0 - 1.0).abs() < 1e-5);
    }
}
