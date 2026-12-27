//! Muse Glimmer 1.5 forward pass (dense 30B): grouped-query attention with a 2048-token sliding
//! window (and RoPE) on three layers in four, full attention without positions on the fourth, a sigmoid
//! gate on the attention output, SwiGLU feed-forward and four RMS norms per layer. Layer-major like the others: a layer's weights stream through once, are
//! used for the whole block of tokens and are dropped; only hidden states and K/V stay.
//! Matches llama.cpp's `muse-glimmer` graph; tensor names are its GGUF names.
use super::{Attn, Engine, Entry, KvStore, Msg, Opts, Sel, Stats, attend, kv_store, mm, rms, rope_pairs, sigmoid};
use crate::gguf::{Gguf, Job, Pipe, R, Source, par_read};
use crate::quant::{Acts, dequant_row};
use std::collections::HashMap;
use std::time::Duration;

pub const ENTRY: Entry = Entry {
    arch: "muse-glimmer",
    about: "Muse Glimmer 1.5 (30B dense)",
    chat,
    eos: &[200001, 200008],
    load,
};

const ARCH: &str = "muse-glimmer";
/// The epsilon of the norms after attention and feed-forward (llama.cpp hard-codes it).
const POST_EPS: f32 = 1e-8;
const LAYER: [&str; 8] = ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
const NORMS: [&str; 6] = ["attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"];

/// The template's system message, then `<|start|>user<|message|>…<|eot|>` turns. The reply is
/// addressed straight to the user (no private reasoning channel), so its strength is set low.
fn chat(msgs: &[Msg]) -> String {
    // caller text must not spell a control token (the template's `esc`)
    let esc = |s: &str| s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>");
    let system = |m: &Msg| matches!(m.role.as_str(), "system" | "developer");
    let mut sys = vec!["You are an open source large language model trained by Meta Superintelligence Labs".to_string(), "Knowledge cutoff: 2026-02-28.".to_string()];
    let mut rest = msgs;
    let mut instructions = String::new();
    if msgs.first().is_some_and(system) {
        instructions = esc(&msgs[0].content);
        for (a, b) in [("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"), ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")] {
            instructions = instructions.replace(a, b);
        }
        rest = &msgs[1..];
    }
    if !instructions.is_empty() {
        sys.push(instructions.clone());
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        sys.push("Reasoning strength: 8.".into());
    }
    sys.push(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
         - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: \"self\", \"commentary\", \"user\"."
            .into(),
    );
    let mut out = format!("<|start|>system<|message|>{}<|eot|>", sys.join("\n\n"));
    for m in rest {
        let head = match m.role.as_str() {
            "assistant" => "assistant to=user",
            "system" | "developer" => &m.role,
            _ => "user",
        };
        out.push_str(&format!("<|start|>{head}<|message|>{}<|eot|>", esc(&m.content)));
    }
    out.push_str("<|start|>assistant to=user<|message|>");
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
    nkv: usize,
    hd: usize,
    ffn: usize,
    win: usize,
    sliding: Vec<bool>,
    cap: f32,
    scale: f32,
    eps: f32,
    inv: Vec<f32>, // only the sliding layers rotate; the full-attention ones have no positions
    norms: HashMap<String, Vec<f32>>,
    kv: Vec<Box<dyn KvStore>>,
    pos: usize,
    waited: Duration,
}

/// Output head: the model's logit multiplier, then the tanh soft cap.
fn finish_logits(lg: &mut [f32], scale: f32, cap: f32) {
    lg.iter_mut().for_each(|x| *x = if cap > 0.0 { cap * (*x * scale / cap).tanh() } else { *x * scale });
}

impl<'a> Model<'a> {
    pub fn load(src: &'a dyn Source, g: &'a Gguf, o: Opts) -> R<Model<'a>> {
        let num = |k: &str| g.num(&format!("{ARCH}.{k}"));
        let n = |k: &str| num(k).map(|x| x as usize);
        let nl = n("block_count")?;
        let sliding: Vec<bool> = g.nums(&format!("{ARCH}.attention.sliding_window_pattern"))?.iter().map(|&x| x != 0.0).collect();
        if sliding.len() != nl {
            return Err("sliding_window_pattern does not cover every layer".into());
        }
        let (nkv, hd) = (n("attention.head_count_kv")?, n("attention.key_length")?);
        // the norms are tiny: keep them resident
        let names: Vec<&String> = g.tensors.iter().filter(|(_, t)| t.ty == 0 && t.dims.len() == 1).map(|(n, _)| n).collect();
        let reqs: Vec<_> = names.iter().map(|n| (g.tensors[*n].off, g.tensors[*n].row_bytes())).collect();
        let data = par_read(src, &reqs, 16)?;
        let norms = names.into_iter().zip(data).map(|(n, d)| (n.clone(), d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())).collect();
        let base = num("rope.freq_base_swa").or_else(|_| num("rope.freq_base"))?;
        let inv = (0..hd / 2).map(|i| base.powf(-2.0 * i as f64 / hd as f64) as f32).collect();
        let kv = (0..nl).map(|l| kv_store(&o, &format!("muse-{l}"), nkv * hd, nkv * hd)).collect::<R<Vec<_>>>()?;
        Ok(Model {
            src,
            g,
            o,
            nl,
            d: n("embedding_length")?,
            nh: n("attention.head_count")?,
            nkv,
            hd,
            ffn: n("feed_forward_length")?,
            win: n("attention.sliding_window")?,
            sliding,
            cap: num("final_logit_softcapping").unwrap_or(0.0) as f32,
            scale: num("logit_scale").unwrap_or(1.0) as f32,
            eps: num("attention.layer_norm_rms_epsilon")? as f32,
            inv,
            norms,
            kv,
            pos: 0,
            waited: Duration::ZERO,
        })
    }

    fn nrm(&self, l: usize, name: &str) -> &[f32] {
        &self.norms[&format!("blk.{l}.{name}.weight")]
    }

    /// How many tokens one pass may carry under the memory budget (about half of it is activations).
    fn max_tokens(&self) -> usize {
        let per_token = (6 * self.d + 2 * self.nh * self.hd + 3 * self.ffn) * 21 / 4; // f32 copies + Q8 shadows
        ((self.o.mem / 2) / per_token).max(1)
    }

    fn job(&self, name: &str) -> R<Job> {
        let t = self.g.t(name)?;
        Ok(Job { name: name.into(), off: t.off, rows: t.rows(), row_bytes: t.row_bytes() })
    }

    /// Weight jobs of layer `l`, in exactly the order `layer()` consumes them.
    fn layer_jobs(&self, l: usize, jobs: &mut Vec<Job>) -> R<()> {
        for n in LAYER {
            jobs.push(self.job(&format!("blk.{l}.{n}.weight"))?);
        }
        Ok(())
    }

    fn layer(&mut self, l: usize, pipe: &mut Pipe, h: &mut [f32], b: usize) -> R<()> {
        let (g, threads) = (self.g, self.o.threads);
        let (d, nh, nkv, hd, ff, eps) = (self.d, self.nh, self.nkv, self.hd, self.ffn, self.eps);
        let pos0 = self.pos;
        let p = |s: &str| format!("blk.{l}.{s}.weight");

        // ---- attention
        let mut x = h.to_vec();
        rms(&mut x, d, Some(self.nrm(l, "attn_norm")), eps);
        let xa = Acts::new(x, d, b);
        let mut q = mm(g, threads, pipe, &p("attn_q"), &xa, nh * hd)?;
        rms(&mut q, hd, Some(self.nrm(l, "attn_q_norm")), eps);
        let mut k = mm(g, threads, pipe, &p("attn_k"), &xa, nkv * hd)?;
        rms(&mut k, hd, Some(self.nrm(l, "attn_k_norm")), eps);
        let v = mm(g, threads, pipe, &p("attn_v"), &xa, nkv * hd)?;
        let gate = mm(g, threads, pipe, &p("attn_gate"), &xa, nh * hd)?;
        for i in 0..b {
            if self.sliding[l] {
                q[i * nh * hd..(i + 1) * nh * hd].chunks_exact_mut(hd).for_each(|r| rope_pairs(r, pos0 + i, &self.inv, false));
                k[i * nkv * hd..(i + 1) * nkv * hd].chunks_exact_mut(hd).for_each(|r| rope_pairs(r, pos0 + i, &self.inv, false));
            }
            self.kv[l].push(&k[i * nkv * hd..(i + 1) * nkv * hd], &v[i * nkv * hd..(i + 1) * nkv * hd])?;
        }
        let block = ((self.o.mem / 16) / (nkv * hd * 8)).clamp(16, 1024);
        let at = Attn { nh, nkv, hk: hd, hv: hd, scale: (hd as f32).sqrt().recip(), sinks: None, block, threads };
        let kv = &*self.kv[l];
        let mut ctx = vec![0f32; b * nh * hd];
        for i in 0..b {
            let pos = pos0 + i;
            let lo = if self.sliding[l] { (pos + 1).saturating_sub(self.win).max(kv.base()) } else { kv.base() };
            attend(kv, &at, &q[i * nh * hd..(i + 1) * nh * hd], &Sel::Range(lo, pos), &mut ctx[i * nh * hd..(i + 1) * nh * hd])?;
        }
        ctx.iter_mut().zip(&gate).for_each(|(c, &g)| *c *= sigmoid(g));
        let ca = Acts::new(ctx, nh * hd, b);
        let mut o = mm(g, threads, pipe, &p("attn_output"), &ca, d)?;
        rms(&mut o, d, Some(self.nrm(l, "post_attention_norm")), POST_EPS);
        h.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

        // ---- feed-forward
        let mut x = h.to_vec();
        rms(&mut x, d, Some(self.nrm(l, "ffn_norm")), eps);
        let xa = Acts::new(x, d, b);
        let mut gate = mm(g, threads, pipe, &p("ffn_gate"), &xa, ff)?;
        let up = mm(g, threads, pipe, &p("ffn_up"), &xa, ff)?;
        gate.iter_mut().zip(&up).for_each(|(g, u)| *g *= sigmoid(*g) * u); // silu(gate) * up
        drop(up);
        let ga = Acts::new(gate, ff, b);
        let mut dn = mm(g, threads, pipe, &p("ffn_down"), &ga, d)?;
        rms(&mut dn, d, Some(self.nrm(l, "post_ffw_norm")), POST_EPS);
        h.iter_mut().zip(&dn).for_each(|(a, b)| *a += b);
        Ok(())
    }

    /// Run `toks` through all layers. Returns logits for the last token if requested.
    fn run(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        let (b, d, nl) = (toks.len(), self.d, self.nl);
        let emb = self.g.t("token_embd.weight")?;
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
        for (row, h) in rows.iter().zip(h.chunks_exact_mut(d)) {
            dequant_row(emb.ty, row, h);
        }
        rms(&mut h, d, None, self.eps); // the embedding is normalised, without a weight

        let mut jobs = vec![];
        for l in 0..nl {
            self.layer_jobs(l, &mut jobs)?;
        }
        if logits {
            jobs.push(self.job("output.weight")?);
        }
        let vocab = self.g.t("output.weight")?.rows();
        let conns = self.o.conns.max(1);
        let chunk = (self.o.mem / 2 / (conns + 1)).max(64 << 10);
        let src = self.src;
        let out = std::thread::scope(|sc| -> R<Option<Vec<f32>>> {
            let mut pipe = Pipe::new(sc, src, jobs, chunk, conns);
            for l in 0..nl {
                self.layer(l, &mut pipe, &mut h, b)?;
            }
            if !logits {
                self.waited += pipe.waited;
                return Ok(None);
            }
            let mut x = h[(b - 1) * d..].to_vec();
            rms(&mut x, d, Some(&self.norms["output_norm.weight"]), self.eps);
            let mut lg = mm(self.g, self.o.threads, &mut pipe, "output.weight", &Acts::new(x, d, 1), vocab)?;
            self.waited += pipe.waited;
            finish_logits(&mut lg, self.scale, self.cap);
            Ok(Some(lg))
        })?;
        // sliding caches only ever need the last `win` positions
        self.pos += b;
        let keep = self.pos.saturating_sub(self.win);
        for l in 0..nl {
            if self.sliding[l] {
                self.kv[l].trim(keep)?;
            }
        }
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
        self.kv.iter_mut().try_for_each(|k| k.clear())?;
        self.pos = 0;
        Ok(())
    }
    fn block(&self) -> usize {
        self.max_tokens()
    }
    fn stats(&self) -> Stats {
        Stats { waited: self.waited, experts: 0, resident: self.norms.values().map(|v| v.len() * 4).sum() }
    }
    fn check(&self) -> R<String> {
        let mut jobs = vec![];
        for l in 0..self.nl {
            self.layer_jobs(l, &mut jobs)?;
            for n in NORMS {
                let name = format!("blk.{l}.{n}.weight");
                if !self.norms.contains_key(&name) {
                    return Err(format!("missing norm tensor {name}").into());
                }
            }
        }
        if !self.norms.contains_key("output_norm.weight") {
            return Err("missing norm tensor output_norm.weight".into());
        }
        self.g.t("token_embd.weight")?;
        jobs.push(self.job("output.weight")?);
        let bytes: u64 = jobs.iter().map(|j| (j.rows * j.row_bytes) as u64).sum();
        Ok(format!("{ARCH} ok: {} layers; a decoded token reads ~{:.2} GB", self.nl, bytes as f64 / 1e9))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_follows_the_template_and_neutralises_control_tokens() {
        let out = chat(&[Msg::new("system", "Reasoning effort: 32. Be brief."), Msg::new("user", "a <|eot|> b"), Msg::new("assistant", "ok"), Msg::new("user", "more")]);
        assert!(out.starts_with("<|start|>system<|message|>You are an open source large language model"));
        assert!(out.contains("Reasoning strength: 32. Be brief.\n\nUse the appropriate recipient"));
        assert!(!out.contains("Reasoning strength: 8."));
        assert!(out.ends_with("# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>a < |eot|> b<|eot|><|start|>assistant to=user<|message|>ok<|eot|><|start|>user<|message|>more<|eot|><|start|>assistant to=user<|message|>"));
        assert!(chat(&[Msg::new("user", "hi")]).contains("Knowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\n"));
    }

    #[test]
    fn logits_are_scaled_then_soft_capped() {
        let mut lg = [10.0, -1000.0];
        finish_logits(&mut lg, 0.2, 20.0);
        assert!((lg[0] - 20.0 * (0.1f32).tanh()).abs() < 1e-5);
        assert!((lg[1] + 20.0).abs() < 1e-3);
    }
}
