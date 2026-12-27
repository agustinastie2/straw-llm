//! Tokenizers, as in llama.cpp, built straight from the GGUF vocab + merges: Gemma's SPM-style BPE
//! (spaces -> '▁', split on newlines, `<0xXX>` byte fallback) and byte-level (GPT-2 alphabet) BPE with
//! a per-model pre-tokenizer. Both merge the lowest rank first.
use crate::gguf::{Gguf, R, V};
use crate::unicode::{LETTER, LOWERCASE, MARK, NUMBER, PUNCT, SYMBOL, TITLECASE, UPPERCASE, flags, is_han, is_ws};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Gemma: spaces become '▁', split on newlines, `<0xXX>` byte fallback.
    Spm,
    /// GPT-2 style byte-level BPE with a model-specific pre-tokenizer.
    Bytes(Pre),
}

/// Pre-tokenizers (llama.cpp `tokenizer.ggml.pre`).
#[derive(Clone, Copy, PartialEq)]
pub enum Pre {
    Joyai,
    K2,
    /// The o200k pattern (`llama4`, Muse Glimmer).
    Llama4,
    /// `llama4`'s pattern with whole vocab words emitted as they are (Meta's own Muse Glimmer files).
    Inkling2,
    Qwen4,
    Tekken,
    /// Tekken with numbers split into groups of three, counted from the right (Mistral 5).
    TekkenNum3,
}

impl Pre {
    /// llama.cpp `ignore_merges`: a whole piece that is in the vocab is emitted without BPE.
    fn ignores_merges(self) -> bool {
        matches!(self, Pre::Inkling2 | Pre::Qwen4 | Pre::Tekken | Pre::TekkenNum3)
    }
}

pub struct Tok {
    kind: Kind,
    pub add_bos: bool,
    toks: Vec<String>,
    kinds: Vec<u8>,
    ids: HashMap<String, u32>,
    ranks: HashMap<String, u32>,
    special: Vec<u32>,
    pub bos: u32,
    pub eos: Vec<u32>,
}

impl Tok {
    pub fn new(g: &Gguf) -> R<Tok> {
        let toks = g.strs("tokenizer.ggml.tokens")?.to_vec();
        let kinds: Vec<u8> = g.nums("tokenizer.ggml.token_type")?.iter().map(|&x| x as u8).collect();
        let ids = toks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let ranks = g.strs("tokenizer.ggml.merges")?.iter().enumerate().map(|(i, m)| (m.clone(), i as u32)).collect();
        // control (3) and user-defined (4) tokens may appear literally in the prompt
        let mut special: Vec<u32> = (0..toks.len() as u32).filter(|&i| matches!(kinds[i as usize], 3 | 4)).collect();
        special.sort_by_key(|&i| std::cmp::Reverse(toks[i as usize].len()));
        let mut eos = vec![g.num("tokenizer.ggml.eos_token_id")? as u32];
        eos.extend(g.num("tokenizer.ggml.eot_token_id").ok().map(|i| i as u32));
        for t in ["<turn|>", "<end_of_turn>"] {
            eos.extend(toks.iter().position(|x| x == t).map(|i| i as u32));
        }
        let pre = |p: &str| match p {
            "joyai-llm" => Some(Pre::Joyai),
            "kimi-k2" => Some(Pre::K2),
            "llama4" => Some(Pre::Llama4),
            "inkling2" => Some(Pre::Inkling2),
            "qwen4" => Some(Pre::Qwen4),
            "tekken" => Some(Pre::Tekken),
            "tekken-num3" => Some(Pre::TekkenNum3),
            _ => None,
        };
        let kind = match (g.kv.get("tokenizer.ggml.model"), g.kv.get("tokenizer.ggml.pre")) {
            (Some(V::Str(m)), Some(V::Str(p))) if m == "gpt2" && pre(p).is_some() => Kind::Bytes(pre(p).unwrap()),
            (Some(V::Str(m)), _) if m == "gemma4" => Kind::Spm,
            (Some(V::Str(m)), p) => {
                let p = if let Some(V::Str(p)) = p { p.as_str() } else { "-" };
                return Err(format!("unsupported tokenizer {m:?} / pre-tokenizer {p:?}").into());
            }
            _ => return Err("GGUF has no tokenizer.ggml.model".into()),
        };
        let add_bos = match g.kv.get("tokenizer.ggml.add_bos_token") {
            Some(V::U(x)) => *x != 0,
            // byte-level BPE models only add BOS when the GGUF says so; Tekken defaults to adding it
            _ => matches!(kind, Kind::Spm | Kind::Bytes(Pre::Tekken | Pre::TekkenNum3)),
        };
        // Qwen has no BOS token at all (and adds none)
        let bos = g.num("tokenizer.ggml.bos_token_id").map_or(eos[0], |i| i as u32);
        Ok(Tok { kind, add_bos, toks, kinds, ids, ranks, special, bos, eos })
    }

    fn bpe(&self, seg: &str, out: &mut Vec<u32>) {
        let s = seg.replace(' ', "\u{2581}");
        if let Some(&i) = self.ids.get(&s) {
            if s.chars().all(|c| c == '\n') {
                return out.push(i);
            }
        }
        self.merge(&s, out);
    }

    /// Lowest-rank-first BPE over the characters of `s`.
    fn merge(&self, s: &str, out: &mut Vec<u32>) {
        let mut sy: Vec<String> = s.chars().map(String::from).collect();
        loop {
            let best = (0..sy.len().saturating_sub(1))
                .filter_map(|i| self.ranks.get(&format!("{} {}", sy[i], sy[i + 1])).map(|&r| (r, i)))
                .min();
            let Some((_, i)) = best else { break };
            let r = sy.remove(i + 1);
            sy[i].push_str(&r);
        }
        for p in sy {
            match self.ids.get(&p) {
                Some(&i) => out.push(i),
                None => out.extend(p.bytes().filter_map(|b| self.ids.get(&format!("<0x{b:02X}>")).copied())),
            }
        }
    }

    fn plain(&self, text: &str, out: &mut Vec<u32>) {
        if let Kind::Bytes(pre) = self.kind {
            for w in pre_split(pre, text) {
                let mapped: String = w.bytes().map(|b| byte_char(b)).collect();
                match self.ids.get(&mapped) {
                    Some(&i) if pre.ignores_merges() => out.push(i),
                    _ => self.merge(&mapped, out),
                }
            }
            return;
        }
        let mut rest = text;
        while !rest.is_empty() {
            let nl = rest.starts_with('\n');
            let end = rest.find(|c: char| (c == '\n') != nl).unwrap_or(rest.len());
            self.bpe(&rest[..end], out);
            rest = &rest[end..];
        }
    }

    pub fn encode(&self, text: &str, bos: bool) -> Vec<u32> {
        let mut out = if bos { vec![self.bos] } else { vec![] };
        let (mut i, mut start) = (0, 0);
        while i < text.len() {
            let hit = if text.as_bytes()[i] == b'<' || text.as_bytes()[i] == b'[' {
                self.special.iter().find(|&&t| text[i..].starts_with(self.toks[t as usize].as_str()))
            } else {
                None
            };
            match hit {
                Some(&t) => {
                    self.plain(&text[start..i], &mut out);
                    out.push(t);
                    i += self.toks[t as usize].len();
                    start = i;
                }
                None => i += text[i..].chars().next().map_or(1, char::len_utf8),
            }
        }
        self.plain(&text[start..], &mut out);
        out
    }

    /// Bytes of one token (control tokens print nothing).
    pub fn bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.toks[id as usize];
        if let Kind::Bytes(_) = self.kind {
            return match self.kinds[id as usize] {
                3 => vec![],
                // ordinary tokens spell their bytes in the GPT-2 alphabet; added tokens are literal text
                _ => t.chars().map(|c| char_byte(c)).collect::<Option<Vec<u8>>>().unwrap_or_else(|| t.clone().into_bytes()),
            };
        }
        match self.kinds[id as usize] {
            3 => vec![],
            6 => u8::from_str_radix(&t[3..5], 16).map(|b| vec![b]).unwrap_or_default(),
            _ => t.replace('\u{2581}', " ").into_bytes(),
        }
    }
}

/// GPT-2 `bytes_to_unicode`: printable bytes map to themselves, the rest to U+0100 upward.
fn byte_char(b: u8) -> char {
    let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    if keep {
        return b as char;
    }
    let n = (0..b).filter(|&x| !((33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x))).count();
    char::from_u32(256 + n as u32).unwrap()
}

fn char_byte(c: char) -> Option<u8> {
    (0..=255u8).find(|&b| byte_char(b) == c)
}

// Unicode classes exactly as llama.cpp flags them (see unicode.rs).
fn is_n(c: char) -> bool {
    flags(c) & NUMBER != 0
}
fn is_m(c: char) -> bool {
    flags(c) & MARK != 0
}
fn is_l(c: char) -> bool {
    flags(c) & LETTER != 0
}
fn is_ps(c: char) -> bool {
    flags(c) & (PUNCT | SYMBOL) != 0
}

/// Apply `f` (a "find all matches" splitter) to every piece, keeping the unmatched gaps as pieces.
fn resplit(pieces: Vec<Vec<char>>, f: &dyn Fn(&[char], usize) -> Option<usize>) -> Vec<Vec<char>> {
    let mut out = vec![];
    for p in pieces {
        let (mut pos, mut j) = (0, 0);
        while j < p.len() {
            match f(&p, j) {
                Some(e) if e > j => {
                    if pos < j {
                        out.push(p[pos..j].to_vec());
                    }
                    out.push(p[j..e].to_vec());
                    pos = e;
                    j = e;
                }
                _ => j += 1,
            }
        }
        if pos < p.len() {
            out.push(p[pos..].to_vec());
        }
    }
    out
}

/// Kimi K2: a port of llama.cpp's `unicode_regex_split_custom_kimi_k2` (Han runs; words with an
/// optional one-character prefix and contraction suffix; 1-3 digits; symbol runs; whitespace rules).
fn k2_split(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let at = |p: usize| (p < n).then(|| cs[p]);
    let han = |p: usize| at(p).is_some_and(is_han);
    let let_ = |p: usize| at(p).is_some_and(is_l);
    let num = |p: usize| at(p).is_some_and(is_n);
    let ws = |p: usize| at(p).is_some_and(is_ws);
    let lower = |c: char| c.to_lowercase().next().unwrap_or(c);
    let mut out = vec![];
    let (mut pos, mut start) = (0, 0);
    let mut cut = |end: usize, start: &mut usize| {
        if end > *start {
            out.push(cs[*start..end].iter().collect::<String>());
        }
        *start = end;
    };
    while pos < n {
        let c = cs[pos];
        // [\p{Han}]+
        if han(pos) {
            while han(pos) {
                pos += 1;
            }
            cut(pos, &mut start);
            continue;
        }
        // [^\r\n\p{L}\p{N}]?<letters>+(?i:'s|'t|'re|'ve|'m|'ll|'d)?   (letters exclude Han and marks)
        let lead = !(c == '\r' || c == '\n' || let_(pos) || num(pos));
        let letter_pattern = (let_(pos) && !han(pos)) || (lead && let_(pos + 1) && !han(pos + 1));
        if letter_pattern {
            let mut p = pos + lead as usize;
            let mut has = false;
            while let_(p) && !han(p) {
                has = true;
                p += 1;
            }
            if has || (!lead && let_(p) && !han(p)) {
                if !has {
                    p += 1;
                }
                while let_(p) && !han(p) {
                    p += 1;
                }
                if at(p) == Some('\'') && p + 1 < n {
                    let nx = lower(cs[p + 1]);
                    if matches!(nx, 's' | 't' | 'm' | 'd') {
                        p += 2;
                    } else if p + 2 < n {
                        let nn = lower(cs[p + 2]);
                        if matches!((nx, nn), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                            p += 3;
                        }
                    }
                }
                pos = p;
                cut(pos, &mut start);
                continue;
            }
        }
        // \p{N}{1,3}
        if num(pos) {
            let mut ini = pos;
            while num(pos) {
                pos += 1;
                if pos - ini >= 3 {
                    cut(pos, &mut start);
                    ini = pos;
                }
            }
            cut(pos, &mut start);
            continue;
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        let sym = |p: usize| p < n && !(ws(p) || let_(p) || num(p));
        let off = (c == ' ') as usize;
        if sym(pos + off) {
            pos += off;
            while sym(pos) {
                pos += 1;
            }
            while at(pos).is_some_and(|c| c == '\r' || c == '\n') {
                pos += 1;
            }
            cut(pos, &mut start);
            continue;
        }
        // \s*[\r\n]+ | \s+(?!\S) | \s+
        let (mut run, mut last_nl) = (0, 0);
        while ws(pos + run) {
            if matches!(cs[pos + run], '\r' | '\n') {
                last_nl = pos + run + 1;
            }
            run += 1;
        }
        if last_nl > 0 {
            pos = last_nl;
        } else if run > 1 && pos + run < n {
            pos += run - 1;
        } else if run > 0 {
            pos += run;
        } else {
            pos += 1;
        }
        cut(pos, &mut start);
    }
    cut(n, &mut start);
    out
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at `i`: where the contraction ends.
fn contraction(p: &[char], i: usize) -> Option<usize> {
    if p.get(i) != Some(&'\'') {
        return None;
    }
    let low = |k: usize| p.get(i + k).map(|c| c.to_ascii_lowercase());
    match (low(1)?, low(2)) {
        ('s' | 't' | 'm' | 'd', _) => Some(i + 2),
        ('r' | 'v', Some('e')) | ('l', Some('l')) => Some(i + 3),
        _ => None,
    }
}

/// The patterns of llama.cpp's `llama4` (o200k), `qwen4` and `tekken` pre-tokenizers: where the
/// match starting at `i` ends, trying the alternatives in the order the regex lists them.
fn regex_match(pre: Pre, p: &[char], i: usize) -> Option<usize> {
    let nl = |c: char| c == '\r' || c == '\n';
    let run = |from: usize, f: &dyn Fn(char) -> bool| p[from..].iter().take_while(|&&c| f(c)).count();
    // `[^\r\n\p{L}\p{N}]?` is greedy: try with that one-character prefix first, then without it
    let starts = [(!(nl(p[i]) || is_l(p[i]) || is_n(p[i]))).then_some(i + 1), Some(i)];
    let starts = starts.into_iter().flatten();
    if pre == Pre::Qwen4 {
        if let Some(end) = contraction(p, i) {
            return Some(end);
        }
        // <prefix>[\p{L}\p{M}]+
        for s in starts {
            let n = run(s, &|c| is_l(c) || is_m(c));
            if n > 0 {
                return Some(s + n);
            }
        }
    } else {
        // words split on case: <prefix>[upper]*[lower]+ | <prefix>[upper]+[lower]*
        let upper = |c: char| is_m(c) || (is_l(c) && flags(c) & LOWERCASE == 0);
        let lower = |c: char| is_m(c) || (is_l(c) && flags(c) & (UPPERCASE | TITLECASE) == 0);
        let suffixed = |end: usize| if matches!(pre, Pre::Llama4 | Pre::Inkling2) { contraction(p, end).unwrap_or(end) } else { end };
        for s in starts.clone() {
            // the two classes overlap (caseless letters, marks): back off until a lower one follows
            for k in (0..=run(s, &upper)).rev() {
                let n = run(s + k, &lower);
                if n > 0 {
                    return Some(suffixed(s + k + n));
                }
            }
        }
        for s in starts {
            let n = run(s, &upper);
            if n > 0 {
                return Some(suffixed(s + n + run(s + n, &lower)));
            }
        }
    }
    let digits = run(i, &is_n);
    if digits > 0 {
        return Some(i + match pre {
            Pre::Llama4 | Pre::Inkling2 => digits.min(3),
            // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the digits left over are a multiple of three
            Pre::TekkenNum3 => (digits - 1) % 3 + 1,
            _ => 1,
        });
    }
    // <space>?[^\s\p{L}\p{N}]+ then trailing newlines (Qwen also keeps marks out and '/' is no newline)
    let symbol = |c: char| !(is_ws(c) || is_l(c) || is_n(c) || (pre == Pre::Qwen4 && is_m(c)));
    let tail = |c: char| nl(c) || (c == '/' && pre != Pre::Qwen4);
    for s in [(p[i] == ' ').then_some(i + 1), Some(i)].into_iter().flatten() {
        let n = run(s, &symbol);
        if n > 0 {
            return Some(s + n + run(s + n, &tail));
        }
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    let n = run(i, &is_ws);
    if n == 0 {
        return None;
    }
    if let Some(last) = p[i..i + n].iter().rposition(|&c| nl(c)) {
        return Some(i + last + 1);
    }
    Some(if i + n < p.len() && n > 1 { i + n - 1 } else { i + n })
}

/// Split `text` into the pieces BPE runs on. `joyai-llm`: \p{N}{1,3} | CJK runs | the word /
/// punctuation / whitespace alternation from llama.cpp.
fn pre_split(pre: Pre, text: &str) -> Vec<String> {
    match pre {
        Pre::K2 => return k2_split(text),
        Pre::Joyai => {}
        _ => {
            let pieces = resplit(vec![text.chars().collect()], &|p, i| regex_match(pre, p, i));
            return pieces.into_iter().map(|p| p.into_iter().collect()).collect();
        }
    }
    let nl = |c: char| c == '\r' || c == '\n';
    let ascii_p = |c: char| "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".contains(c);
    let cjk = |c: char| matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF);
    let digits = |p: &[char], i: usize| -> Option<usize> {
        let n = p[i..].iter().take(3).take_while(|c| is_n(**c)).count();
        (n > 0).then_some(i + n)
    };
    let han = |p: &[char], i: usize| -> Option<usize> {
        let n = p[i..].iter().take_while(|c| cjk(**c)).count();
        (n > 0).then_some(i + n)
    };
    let words = |p: &[char], i: usize| -> Option<usize> {
        // 1. [punct][A-Za-z]+
        if ascii_p(p[i]) {
            let n = p[i + 1..].iter().take_while(|c| c.is_ascii_alphabetic()).count();
            if n > 0 {
                return Some(i + 1 + n);
            }
        }
        // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        let lm = |c: char| is_l(c) || is_m(c);
        let skip = (!nl(p[i]) && !is_l(p[i]) && !is_ps(p[i])) as usize;
        for st in [i + skip, i] {
            let n = p[st..].iter().take_while(|c| lm(**c)).count();
            if n > 0 && (st == i + skip) {
                return Some(st + n);
            }
        }
        // 3.  ?[\p{P}\p{S}]+[\r\n]*
        let st = i + (p[i] == ' ' && i + 1 < p.len()) as usize;
        for s in [st, i] {
            let n = p[s..].iter().take_while(|c| is_ps(**c)).count();
            if n > 0 {
                let m = p[s + n..].iter().take_while(|c| nl(**c)).count();
                return Some(s + n + m);
            }
        }
        // 4. \s*[\r\n]+  (whitespace run up to its last newline)
        let run = p[i..].iter().take_while(|c| is_ws(**c)).count();
        if let Some(last) = p[i..i + run].iter().rposition(|c| nl(*c)) {
            return Some(i + last + 1);
        }
        // 5. \s+(?!\S) and 6. \s+
        if run > 0 {
            let end = i + run;
            return Some(if end < p.len() && run > 1 { end - 1 } else { end });
        }
        None
    };
    let cs: Vec<char> = text.chars().collect();
    let mut pieces = vec![cs];
    pieces = resplit(pieces, &digits);
    pieces = resplit(pieces, &han);
    pieces = resplit(pieces, &words);
    pieces.into_iter().map(|p| p.into_iter().collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Tok {
        let toks: Vec<String> = ["<bos>", "▁", "h", "i", "▁h", "▁hi", "\n", "<0xC3>", "<0xA9>", "<|turn>"].iter().map(|s| s.to_string()).collect();
        let kinds = vec![3, 1, 1, 1, 1, 1, 1, 6, 6, 3];
        let ids = toks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let ranks = [("▁ h", 0), ("▁h i", 1)].iter().map(|(m, r)| (m.to_string(), *r)).collect();
        Tok { kind: Kind::Spm, add_bos: true, special: vec![9, 0], toks, kinds, ids, ranks, bos: 0, eos: vec![0] }
    }

    #[test]
    fn gpt2_byte_alphabet_roundtrips() {
        assert_eq!(byte_char(b'a'), 'a');
        assert_eq!(byte_char(b' '), '\u{120}'); // the famous Ġ
        assert_eq!(byte_char(b'\n'), '\u{10A}'); // Ċ
        assert!((0..=255u8).all(|b| char_byte(byte_char(b)) == Some(b)));
    }

    #[test]
    fn k2_pre_tokenizer_splits_like_llama_cpp() {
        let sp = |t: &str| pre_split(Pre::K2, t);
        assert_eq!(sp("Hello world"), ["Hello", " world"]);
        assert_eq!(sp("don't I'LL"), ["don't", " I'LL"]); // a contraction stays with its word
        assert_eq!(sp("abc 12345 xyz"), ["abc", " ", "123", "45", " xyz"]);
        assert_eq!(sp("x = (y);\n\nz"), ["x", " =", " (", "y", ");\n\n", "z"]);
        assert_eq!(sp("a  b"), ["a", " ", " b"]);
    }

    #[test]
    fn joyai_pre_tokenizer_splits_like_llama_cpp() {
        let sp = |t: &str| pre_split(Pre::Joyai, t);
        assert_eq!(sp("Hello world"), ["Hello", " world"]);
        assert_eq!(sp("abc 12345 xyz"), ["abc", " ", "123", "45", " xyz"]);
        assert_eq!(sp("a  b"), ["a", " ", " b"]); // \s+(?!\S) leaves the last space for the word
        assert_eq!(sp("end.\n\nNext"), ["end", ".\n\n", "Next"]);
        assert_eq!(sp("x = (y);"), ["x", " =", " (", "y", ");"]);
        assert_eq!(sp("日本語です"), ["日本語です"]);
        assert_eq!(sp("tab\there"), ["tab", "\there"]);
    }

    #[test]
    fn llama4_pre_tokenizer_splits_like_llama_cpp() {
        let sp = |t: &str| pre_split(Pre::Llama4, t);
        assert_eq!(sp("Hello world"), ["Hello", " world"]);
        assert_eq!(sp("camelCaseHTTPServer"), ["camel", "Case", "HTTPServer"]); // o200k splits on case
        assert_eq!(sp("we'RE done"), ["we'RE", " done"]);
        assert_eq!(sp("12345 ok"), ["123", "45", " ok"]);
        assert_eq!(sp("a/b //\n\nc  d"), ["a", "/b", " //\n\n", "c", " ", " d"]);
        assert_eq!(sp("日本語です"), ["日本語です"]); // caseless letters are both cases
    }

    #[test]
    fn qwen4_pre_tokenizer_splits_like_llama_cpp() {
        let sp = |t: &str| pre_split(Pre::Qwen4, t);
        assert_eq!(sp("I'm HereNow"), ["I", "'m", " HereNow"]);
        assert_eq!(sp("12 x=3;\n"), ["1", "2", " x", "=", "3", ";\n"]);
        assert_eq!(sp("a\u{301} !!"), ["a\u{301}", " !!"]); // marks belong to the word
    }

    #[test]
    fn tekken_pre_tokenizers_differ_in_how_they_split_numbers() {
        assert_eq!(pre_split(Pre::Tekken, "it's 1234"), ["it", "'s", " ", "1", "2", "3", "4"]);
        assert_eq!(pre_split(Pre::TekkenNum3, "1234567.5"), ["1", "234", "567", ".", "5"]);
        assert_eq!(pre_split(Pre::TekkenNum3, "x=12345;"), ["x", "=", "12", "345", ";"]);
    }

    #[test]
    fn merges_specials_newlines_and_byte_fallback() {
        let t = tiny();
        assert_eq!(t.encode(" hi", false), [5]); // ▁ h -> ▁h, ▁h i -> ▁hi
        assert_eq!(t.encode("<|turn>hi\n", true), [0, 9, 2, 3, 6]);
        assert_eq!(t.encode("é", false), [7, 8]); // not in vocab -> UTF-8 byte tokens
        let text: Vec<u8> = t.encode(" hi\né", false).iter().flat_map(|&i| t.bytes(i)).collect();
        assert_eq!(String::from_utf8(text).unwrap(), " hi\né");
    }
}
