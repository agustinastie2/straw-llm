//! A generation session: one model context that survives between requests.
//!
//! The session remembers every token it has run through the engine. When the next prompt starts with
//! exactly that history (a chat client resending the conversation plus its new message), only the new
//! tokens are prefilled, so the layers' weights are not streamed again for text the model already saw.
use crate::gguf::R;
use crate::models::Engine;
use crate::sampler::sample;

/// The part of a tokenizer the session needs (so tests can use a toy one).
pub trait Codec {
    /// Token ids for `text` (with the model's BOS if it wants one).
    fn encode(&self, text: &str) -> Vec<u32>;
    /// The bytes a token stands for.
    fn bytes(&self, id: u32) -> Vec<u8>;
    /// Ids that end a turn.
    fn eos(&self) -> &[u32];
}

impl Codec for crate::tok::Tok {
    fn encode(&self, text: &str) -> Vec<u32> {
        crate::tok::Tok::encode(self, text, self.add_bos)
    }
    fn bytes(&self, id: u32) -> Vec<u8> {
        crate::tok::Tok::bytes(self, id)
    }
    fn eos(&self) -> &[u32] {
        &self.eos
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub max_tokens: usize,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// xorshift state (see `sampler::seed_state`)
    pub rng: u64,
    pub stop: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its turn, or a stop string appeared.
    Stop,
    /// `max_tokens` (or the context window) ran out.
    Length,
    /// The consumer of the text went away.
    Cancelled,
}

#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub finish: Finish,
    pub prompt_tokens: usize,
    /// Prompt tokens served from the previous context instead of being run again.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

pub struct Session<'a> {
    eng: Box<dyn Engine + 'a>,
    /// Every token the engine has run since its last reset, in order.
    ctx: Vec<u32>,
    /// Logits for the position after `ctx`, when the engine produced them.
    last: Option<Vec<f32>>,
}

/// Length of the longest suffix of `held` that starts one of the stop strings (it may yet complete).
fn partial_stop(held: &str, stop: &[String]) -> usize {
    let mut best = 0;
    for s in stop {
        for k in (best + 1..=s.len().min(held.len())).rev() {
            if s.is_char_boundary(k) && held.is_char_boundary(held.len() - k) && held.ends_with(&s[..k]) {
                best = k;
                break;
            }
        }
    }
    best
}

impl<'a> Session<'a> {
    pub fn new(eng: Box<dyn Engine + 'a>) -> Session<'a> {
        Session { eng, ctx: vec![], last: None }
    }

    /// Tokens currently held in the context.
    #[cfg(test)]
    pub fn context_len(&self) -> usize {
        self.ctx.len()
    }

    /// Forget everything (also the right response to any engine error: its state may be half-updated).
    pub fn reset(&mut self) {
        self.ctx.clear();
        self.last = None;
        let _ = self.eng.reset();
    }

    fn run(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
        self.last = None;
        match self.eng.pass(toks, logits) {
            Ok(l) => {
                self.ctx.extend_from_slice(toks);
                Ok(l)
            }
            Err(e) => {
                self.reset();
                Err(e)
            }
        }
    }

    /// Run `prompt`, then sample until the model stops, `p.max_tokens` is reached or `emit` returns
    /// false. `emit` gets text pieces that are always whole UTF-8 and never contain a stop string.
    /// `max_ctx` is the most tokens (prompt + output) the context may hold.
    pub fn generate(&mut self, codec: &dyn Codec, prompt: &[u32], p: &Params, max_ctx: usize, emit: &mut dyn FnMut(&str) -> bool) -> R<Outcome> {
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        let lcp = self.ctx.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let reusable = !self.ctx.is_empty() && lcp == self.ctx.len() && self.eng.pos() == self.ctx.len();
        let (mut cached, mut logits) = (0, None);
        if reusable && lcp == prompt.len() {
            // exactly the same context as last time: its next-token logits are still around
            logits = self.last.take();
            cached = if logits.is_some() { lcp } else { 0 };
        } else if reusable {
            cached = lcp;
        }
        if cached == 0 && logits.is_none() && (self.eng.pos() > 0 || !self.ctx.is_empty()) {
            self.reset();
        }
        if logits.is_none() {
            let rest = &prompt[cached..];
            let blk = self.eng.block().max(1);
            let n = rest.len().div_ceil(blk);
            for (i, c) in rest.chunks(blk).enumerate() {
                logits = self.run(c, i + 1 == n)?;
            }
        }
        let mut lg = logits.ok_or("the engine returned no logits")?;
        self.last = None;

        let budget = p.max_tokens.min(max_ctx.saturating_sub(prompt.len()));
        let mut rng = p.rng;
        let (mut pending, mut held, mut produced) = (Vec::<u8>::new(), String::new(), 0usize);
        let finish = loop {
            if produced >= budget {
                break Finish::Length;
            }
            let id = sample(&lg, p.temp, p.top_k, p.top_p, &mut rng);
            if codec.eos().contains(&id) {
                break Finish::Stop;
            }
            produced += 1;
            pending.extend(codec.bytes(id));
            let ok = match std::str::from_utf8(&pending) {
                Ok(s) => s.len(),
                Err(e) => e.valid_up_to(),
            };
            held.push_str(std::str::from_utf8(&pending[..ok]).unwrap_or(""));
            pending.drain(..ok);
            if let Some(at) = p.stop.iter().filter(|s| !s.is_empty()).filter_map(|s| held.find(s.as_str())).min() {
                if at > 0 && !emit(&held[..at]) {
                    break Finish::Cancelled;
                }
                held.clear();
                break Finish::Stop;
            }
            let safe = held.len() - partial_stop(&held, &p.stop);
            if safe > 0 {
                if !emit(&held[..safe]) {
                    break Finish::Cancelled;
                }
                held.drain(..safe);
            }
            if produced >= budget {
                break Finish::Length;
            }
            // the sampled token joins the context only once it has been run
            self.last = None;
            match self.run(&[id], true)? {
                Some(l) => lg = l,
                None => return Err("the engine returned no logits".into()),
            }
        };
        let cancelled = finish == Finish::Cancelled;
        if !cancelled && !held.is_empty() && !emit(&held) {
            return Ok(Outcome { finish: Finish::Cancelled, prompt_tokens: prompt.len(), cached_tokens: cached, completion_tokens: produced });
        }
        // `lg` belongs to the position after `ctx`, whichever way we stopped: keep it for an identical follow-up
        self.last = Some(lg);
        Ok(Outcome { finish, prompt_tokens: prompt.len(), cached_tokens: cached, completion_tokens: produced })
    }
}

#[cfg(test)]
pub mod toy {
    //! A model that spells the alphabet: after byte `b` it predicts `b + 1`, and after `z` it ends its turn.
    use super::*;
    use crate::models::Stats;
    use std::sync::{Arc, Mutex};

    pub const EOS: u32 = 256;

    pub struct ToyCodec;
    impl Codec for ToyCodec {
        fn encode(&self, text: &str) -> Vec<u32> {
            text.bytes().map(u32::from).collect()
        }
        fn bytes(&self, id: u32) -> Vec<u8> {
            if id < 256 { vec![id as u8] } else { vec![] }
        }
        fn eos(&self) -> &[u32] {
            &[EOS]
        }
    }

    /// Records the size of every pass so tests can see what was (not) recomputed.
    #[derive(Default)]
    pub struct Log {
        pub passes: Vec<usize>,
        pub resets: usize,
    }

    pub struct ToyEngine {
        pub pos: usize,
        pub last: u32,
        pub log: Arc<Mutex<Log>>,
        pub block: usize,
        pub fail_next: bool,
        pub delay: std::time::Duration,
    }

    impl ToyEngine {
        pub fn new(log: Arc<Mutex<Log>>) -> ToyEngine {
            ToyEngine { pos: 0, last: 0, log, block: 4, fail_next: false, delay: std::time::Duration::ZERO }
        }
    }

    impl Engine for ToyEngine {
        fn pass(&mut self, toks: &[u32], logits: bool) -> R<Option<Vec<f32>>> {
            if std::mem::take(&mut self.fail_next) {
                return Err("boom".into());
            }
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            self.log.lock().unwrap().passes.push(toks.len());
            self.pos += toks.len();
            self.last = *toks.last().unwrap();
            Ok(logits.then(|| {
                let mut l = vec![0f32; 257];
                let next = if self.last == b'z' as u32 { EOS } else { self.last + 1 };
                l[next as usize] = 10.0;
                l
            }))
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn reset(&mut self) -> R<()> {
            self.pos = 0;
            self.log.lock().unwrap().resets += 1;
            Ok(())
        }
        fn block(&self) -> usize {
            self.block
        }
        fn stats(&self) -> Stats {
            Stats::default()
        }
        fn check(&self) -> R<String> {
            Ok(String::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::toy::*;
    use super::*;
    use std::sync::{Arc, Mutex};

    fn params(max: usize, stop: &[&str]) -> Params {
        Params { max_tokens: max, temp: 0.0, top_k: 64, top_p: 1.0, rng: 1, stop: stop.iter().map(|s| s.to_string()).collect() }
    }

    fn run(s: &mut Session, prompt: &str, p: &Params) -> (String, Outcome) {
        let mut text = String::new();
        let o = s.generate(&ToyCodec, &ToyCodec.encode(prompt), p, 1000, &mut |t| {
            text.push_str(t);
            true
        });
        (text, o.unwrap())
    }

    fn session() -> (Session<'static>, Arc<Mutex<Log>>) {
        let log = Arc::new(Mutex::new(Log::default()));
        (Session::new(Box::new(ToyEngine::new(log.clone()))), log)
    }

    #[test]
    fn generates_until_the_model_ends_its_turn() {
        let (mut s, log) = session();
        let (t, o) = run(&mut s, "abcw", &params(100, &[]));
        assert_eq!(t, "xyz");
        assert_eq!((o.finish, o.prompt_tokens, o.cached_tokens, o.completion_tokens), (Finish::Stop, 4, 0, 3));
        assert_eq!(log.lock().unwrap().passes, vec![4, 1, 1, 1]); // prefill block, then one pass per kept token
        assert_eq!(s.context_len(), 7); // prompt + x, y, z (the end-of-turn token is never run)
    }

    #[test]
    fn max_tokens_and_context_window_cut_the_output() {
        let (mut s, _) = session();
        let (t, o) = run(&mut s, "a", &params(3, &[]));
        assert_eq!((t.as_str(), o.finish), ("bcd", Finish::Length));
        let mut text = String::new();
        let o = s.generate(&ToyCodec, &ToyCodec.encode("a"), &params(50, &[]), 4, &mut |t| {
            text.push_str(t);
            true
        });
        assert_eq!((text.as_str(), o.unwrap().finish), ("bcd", Finish::Length)); // 1 prompt + 3 = the whole window
    }

    #[test]
    fn a_continuation_only_runs_the_new_tokens() {
        let (mut s, log) = session();
        let (t1, _) = run(&mut s, "xy", &params(1, &[])); // generates "z", stops by length; "z" is not run
        assert_eq!(t1, "z");
        log.lock().unwrap().passes.clear();
        // the client resends history + reply + a new message: the shared prefix is the whole context
        let (t2, o) = run(&mut s, "xyzbc", &params(100, &[]));
        assert_eq!(t2, "d".to_string() + "efghijklmnopqrstuvwxyz");
        assert_eq!((o.cached_tokens, o.prompt_tokens), (2, 5), "xy was cached; z, b, c are new");
        assert_eq!(log.lock().unwrap().passes[0], 3);
        assert_eq!(log.lock().unwrap().resets, 0);
    }

    #[test]
    fn identical_prompt_reuses_the_saved_logits_and_a_different_one_resets() {
        let (mut s, log) = session();
        let (a, _) = run(&mut s, "xy", &params(10, &[])); // context is now "xyz" (z was run, then the turn ended)
        assert_eq!(a, "z");
        // "xy" is shorter than the context, not a continuation of it: start over
        let (b, o) = run(&mut s, "xy", &params(10, &[]));
        assert_eq!((b.as_str(), o.cached_tokens, log.lock().unwrap().resets), ("z", 0, 1));
        // "z" is answered with an immediate end of turn, so the context is exactly the prompt
        let (c, _) = run(&mut s, "z", &params(10, &[]));
        assert_eq!(c, "");
        assert_eq!(s.context_len(), 1);
        // the same prompt again needs no pass at all: the logits were kept
        log.lock().unwrap().passes.clear();
        let (d, o) = run(&mut s, "z", &params(10, &[]));
        assert_eq!((d.as_str(), o.cached_tokens, o.prompt_tokens), ("", 1, 1));
        assert!(log.lock().unwrap().passes.is_empty(), "{:?}", log.lock().unwrap().passes);
        // a diverging prompt starts over
        let resets = log.lock().unwrap().resets;
        let (_, o) = run(&mut s, "xq", &params(1, &[]));
        assert_eq!((o.cached_tokens, log.lock().unwrap().resets), (0, resets + 1));
    }

    #[test]
    fn stop_strings_are_cut_out_even_when_split_across_tokens() {
        let (mut s, _) = session();
        let (t, o) = run(&mut s, "a", &params(100, &["fgh"]));
        assert_eq!((t.as_str(), o.finish), ("bcde", Finish::Stop));
        let (t, _) = run(&mut s, "a", &params(100, &["fx", "e"]));
        assert_eq!(t, "bcd");
        // a stop string that never completes is released at the end instead of being swallowed
        let (t, o) = run(&mut s, "w", &params(100, &["zzz"]));
        assert_eq!((t.as_str(), o.finish), ("xyz", Finish::Stop));
    }

    #[test]
    fn engine_errors_reset_the_context() {
        let log = Arc::new(Mutex::new(Log::default()));
        let mut eng = ToyEngine::new(log.clone());
        eng.fail_next = true;
        let mut s = Session::new(Box::new(eng));
        let r = s.generate(&ToyCodec, &ToyCodec.encode("ab"), &params(5, &[]), 100, &mut |_| true);
        assert!(r.is_err());
        assert_eq!((s.context_len(), log.lock().unwrap().resets), (0, 1));
        let (t, _) = run(&mut s, "ab", &params(2, &[]));
        assert_eq!(t, "cd");
    }

    #[test]
    fn a_consumer_that_goes_away_cancels_generation() {
        let (mut s, log) = session();
        let mut got = 0;
        let o = s.generate(&ToyCodec, &ToyCodec.encode("a"), &params(100, &[]), 1000, &mut |_| {
            got += 1;
            got < 3
        });
        assert_eq!(o.unwrap().finish, Finish::Cancelled);
        assert!(log.lock().unwrap().passes.len() < 6, "it must stop early, not run to z");
    }

    #[test]
    fn partial_stop_finds_the_longest_pending_prefix() {
        let st = vec!["hello".to_string(), "lo!".to_string()];
        assert_eq!(partial_stop("say hel", &st), 3);
        assert_eq!(partial_stop("say lo", &st), 2);
        assert_eq!(partial_stop("say", &st), 0);
        assert_eq!(partial_stop("é", &["éa".to_string()]), 2);
    }
}
