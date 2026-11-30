#![forbid(unsafe_code)]
//! straw — run Gemma 4 through a straw: weights are streamed over HTTP, layer by layer.
mod gguf;
mod models;
mod quant;
mod tok;
mod unicode;

use gguf::{Cached, Gguf, Http, Local, R, Sharded, Source, Squeeze};
use models::Opts;
use std::io::Write;
use std::time::Instant;

const DEFAULT_URL: &str = "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/main/gemma-4-26B_q4_0-it.gguf";
const HELP: &str = "straw [SOURCE] [-p PROMPT | --ids 2,105,...] [options]
  SOURCE        GGUF url or path (default: Gemma 4 26B A4B MoE, QAT Q4_0, on Hugging Face; the small E2B-it-qat-q4_0-gguf also works)
  -p TEXT       prompt (wrapped in the chat template; --raw to skip it)
  --ids LIST    comma separated token ids instead of text (no tokenizer loaded; prints ids)
  -n N          max new tokens (default 64)        --temp T   sampling temperature (default 0 = greedy)
  --mem SIZE    working-memory budget, e.g. 4M, 256M, 2G (default 256M)
  --encode      print the prompt's token ids and exit (tokenize on a big machine, run --ids on a small one)
  --top K       debug: print the K best next tokens with logits and exit
  --cache FILE  keep fetched ranges in a sparse local file (reused across runs)
  --cache-max S stop adding to --cache once it holds S bytes (reads still work)
  --squeeze     lossy: serve every Q8_0 weight as Q4_0 (requantized on first read, cached), ~half the bytes
  --state DIR   keep KV caches / layer state in files instead of RAM
  --check       load the model header, verify every tensor it needs exists, print the per-token cost, and exit
  --logits FILE write the last prompt token's logits (f32 little-endian) to FILE and exit
  --conns N     parallel range requests (default 8)   --threads N   compute threads (default: all cores)   --topk K (default 64)   --seed S";

fn size(s: &str) -> usize {
    let (n, m) = s.split_at(s.find(|c: char| c.is_alphabetic()).unwrap_or(s.len()));
    let mul = match m.to_lowercase().trim_end_matches('b') {
        "k" => 1 << 10,
        "m" => 1 << 20,
        "g" => 1 << 30,
        _ => 1,
    };
    (n.parse::<f64>().unwrap_or(256.0) * mul as f64) as usize
}

fn peak_rss_mb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).unwrap_or(0) / 1024
}

fn sample(lg: &[f32], temp: f32, topk: usize, rng: &mut u64) -> u32 {
    if temp <= 0.0 {
        return lg.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
    }
    let mut idx: Vec<usize> = (0..lg.len()).collect();
    let k = topk.clamp(1, lg.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| lg[b].total_cmp(&lg[a]));
    let top = &idx[..k];
    let m = top.iter().fold(f32::MIN, |m, &i| m.max(lg[i]));
    let w: Vec<f32> = top.iter().map(|&i| ((lg[i] - m) / temp).exp()).collect();
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let mut r = (*rng >> 11) as f32 / (1u64 << 53) as f32 * w.iter().sum::<f32>();
    for (i, w) in top.iter().zip(&w) {
        r -= w;
        if r <= 0.0 {
            return *i as u32;
        }
    }
    top[0] as u32
}

fn run() -> R<()> {
    let mut a = std::env::args().skip(1);
    let (mut source, mut prompt, mut ids, mut cache) = (DEFAULT_URL.to_string(), String::new(), None::<Vec<u32>>, None);
    let (mut encode, mut top) = (false, 0usize);
    let (mut n, mut mem, mut temp, mut topk, mut raw) = (64usize, 256usize << 20, 0f32, 64usize, false);
    let (mut conns, mut state, mut check, mut logits_file) = (8usize, None::<String>, false, None::<String>);
    let (mut cache_max, mut squeeze) = (None::<u64>, false);
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut seed = 0x9E3779B97F4A7C15u64;
    while let Some(x) = a.next() {
        let mut v = || a.next().ok_or_else(|| format!("{x} needs a value"));
        match x.as_str() {
            "-p" => prompt = v()?,
            "--ids" => ids = Some(v()?.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse()).collect::<Result<_, _>>()?),
            "-n" => n = v()?.parse()?,
            "--mem" => mem = size(&v()?),
            "--temp" => temp = v()?.parse()?,
            "--topk" => topk = v()?.parse()?,
            "--seed" => seed = v()?.parse::<u64>()? | 1,
            "--threads" => threads = v()?.parse()?,
            "--conns" => conns = v()?.parse()?,
            "--cache" => cache = Some(v()?),
            "--state" => state = Some(v()?),
            "--cache-max" => cache_max = Some(size(&v()?) as u64),
            "--squeeze" => squeeze = true,
            "--check" => check = true,
            "--logits" => logits_file = Some(v()?),
            "--raw" => raw = true,
            "--encode" => encode = true,
            "--top" => top = v()?.parse()?,
            "-h" | "--help" => {
                println!("{HELP}\n\nsupported models:");
                models::MODELS.iter().for_each(|m| println!("  {:<12} {}", m.arch, m.about));
                return Ok(());
            }
            s if !s.starts_with('-') => source = s.to_string(),
            s => return Err(format!("unknown option {s}\n{HELP}").into()),
        }
    }
    let t0 = Instant::now();
    // a split GGUF (`…-00001-of-00006.gguf`) is opened as one virtual file
    let mut parts: Vec<Box<dyn Source>> = vec![];
    for n in gguf::shard_names(&source) {
        parts.push(if n.starts_with("http") { Box::new(Http::open(&n)?) } else { Box::new(Local::open(&n)?) });
    }
    let mut src: Box<dyn Source> = if parts.len() == 1 { parts.pop().unwrap() } else { Box::new(Sharded::new(parts)) };
    let mut g = Gguf::open(&*src, ids.is_none() && !check)?;
    if squeeze {
        let min = std::env::var("STRAW_SQUEEZE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20); // dev knob: smallest tensor worth squeezing
        let maps = g.squeeze_q8(src.size(), min);
        src = Box::new(Squeeze::new(src, maps));
    }
    if let Some(c) = &cache {
        src = Box::new(Cached::open(src, c, cache_max)?);
    }
    let arch = models::arch(&g);
    let entry = models::find(&arch).ok_or_else(|| format!("unsupported architecture {arch:?}; supported: {}", models::MODELS.iter().map(|m| m.arch).collect::<Vec<_>>().join(", ")))?;
    let tk = if ids.is_none() && !check { Some(tok::Tok::new(&g)?) } else { None };
    if let (true, Some(t)) = (encode, &tk) {
        let text = if raw { prompt.clone() } else { (entry.chat)(&prompt) };
        let ids: Vec<String> = t.encode(&text, t.add_bos).iter().map(u32::to_string).collect();
        return Ok(println!("{}", ids.join(",")));
    }
    let mut m = (entry.load)(&*src, &g, Opts { mem, threads, conns, state })?;
    let t_load = t0.elapsed();
    if check {
        return Ok(println!("{}", m.check()?));
    }

    let prompt_ids = match (&ids, &tk) {
        (Some(i), _) => i.clone(),
        (None, Some(t)) if raw => t.encode(&prompt, t.add_bos),
        (None, Some(t)) => t.encode(&(entry.chat)(&prompt), t.add_bos),
        _ => unreachable!(),
    };
    if prompt_ids.is_empty() {
        return Err("give a prompt with -p or token ids with --ids".into());
    }
    let eos: Vec<u32> = tk.as_ref().map_or(entry.eos.to_vec(), |t| t.eos.clone());

    // prefill: blocks of tokens share each weight fetch
    let t1 = Instant::now();
    let blk = m.block();
    let mut lg = None;
    for (i, c) in prompt_ids.chunks(blk).enumerate() {
        let last = (i + 1) * blk >= prompt_ids.len();
        lg = m.pass(c, last)?;
    }
    let t_prefill = t1.elapsed();
    if let (Some(f), Some(l)) = (&logits_file, &lg) {
        std::fs::write(f, l.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    if let (true, Some(l)) = (top > 0, &lg) {
        let mut ix: Vec<usize> = (0..l.len()).collect();
        ix.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        for &i in ix.iter().take(top) {
            let txt = tk.as_ref().map_or(String::new(), |t| format!("{:?}", String::from_utf8_lossy(&t.bytes(i as u32))));
            println!("{:8.3}  {i}  {txt}", l[i]);
        }
        return Ok(());
    }

    // decode
    let t2 = Instant::now();
    let (mut rng, mut pending, mut out_n) = (seed, Vec::<u8>::new(), 0);
    let mut stdout = std::io::stdout();
    while let Some(l) = lg.take() {
        let id = sample(&l, temp, topk, &mut rng);
        if eos.contains(&id) || out_n >= n {
            break;
        }
        out_n += 1;
        match &tk {
            Some(t) => {
                pending.extend(t.bytes(id));
                let ok = match std::str::from_utf8(&pending) {
                    Ok(s) => s.len(),
                    Err(e) => e.valid_up_to(),
                };
                stdout.write_all(&pending[..ok])?;
                pending.drain(..ok);
            }
            None => write!(stdout, "{id},")?,
        }
        stdout.flush()?;
        if out_n < n {
            lg = m.pass(&[id], true)?;
        }
    }
    println!();
    let t_dec = t2.elapsed().as_secs_f64();
    let st = m.stats();
    eprintln!(
        "[straw] prompt {} tok in {:.1}s | {} new in {:.1}s ({:.3} tok/s) | fetched {:.0} MB, net/disk wait {:.1}s | resident norms {:.1} MB | experts fetched {} | peak RSS {} MB | load {:.1}s | mem {} MB, block {}",
        prompt_ids.len(),
        t_prefill.as_secs_f64(),
        out_n,
        t_dec,
        out_n as f64 / t_dec.max(1e-9),
        src.fetched() as f64 / 1e6,
        st.waited.as_secs_f64(),
        st.resident as f64 / 1e6,
        st.experts,
        peak_rss_mb(),
        t_load.as_secs_f64(),
        mem >> 20,
        blk
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("straw: {e}");
        std::process::exit(1);
    }
}
