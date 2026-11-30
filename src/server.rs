//! An OpenAI-compatible HTTP server on `std::net` (no dependencies).
//!
//! Connections are handled by short-lived threads that parse the request and queue a job. The model
//! lives on the thread that called [`serve`]; it takes jobs one at a time (the engine has a single
//! context) and streams text back over a channel. A client that goes away makes the next send fail,
//! which cancels the generation.
use crate::gguf::R;
use crate::json::{Value, n, obj, s};
use crate::models::Msg;
use crate::sampler::seed_state;
use crate::session::{Codec, Finish, Outcome, Params, Session};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_HEAD: usize = 64 << 10;
const MAX_CONNECTIONS: usize = 128;

pub struct Config {
    /// Model id reported by the API.
    pub model: String,
    /// `Authorization: Bearer` key required on `/v1/*` when set.
    pub api_key: Option<String>,
    /// Most tokens (prompt + completion) one context may hold.
    pub n_ctx: usize,
    pub max_body: usize,
    /// Requests that may wait for the model.
    pub queue: usize,
    pub chat: fn(&[Msg]) -> String,
    /// Used when a request leaves them out.
    pub temp: f32,
    pub top_k: usize,
    pub seed: u64,
    /// Show requests on stderr.
    pub log: bool,
}

// ---------------------------------------------------------------- errors and HTTP plumbing

#[derive(Clone, Debug)]
pub struct ApiErr {
    pub status: u16,
    pub kind: &'static str,
    pub code: Option<&'static str>,
    pub msg: String,
}

impl ApiErr {
    fn new(status: u16, msg: impl Into<String>) -> ApiErr {
        let kind = match status {
            401 => "authentication_error",
            400 | 404 | 405 | 408 | 411 | 413 | 431 => "invalid_request_error",
            429 | 503 => "server_busy",
            _ => "server_error",
        };
        ApiErr { status, kind, code: None, msg: msg.into() }
    }
    fn code(mut self, c: &'static str) -> ApiErr {
        self.code = Some(c);
        self
    }
    fn body(&self) -> String {
        let code = self.code.map_or(Value::Null, s);
        obj([("error", obj([("message", s(&self.msg)), ("type", s(self.kind)), ("param", Value::Null), ("code", code)]))]).to_string()
    }
}

fn status_text(c: u16) -> &'static str {
    match c {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: authorization, content-type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

fn send(w: &mut impl Write, status: u16, ctype: &str, body: &[u8]) -> io::Result<()> {
    write!(w, "HTTP/1.1 {status} {}\r\n{CORS}Content-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", status_text(status), body.len())?;
    w.write_all(body)?;
    w.flush()
}

fn send_json(w: &mut impl Write, v: &Value) -> io::Result<()> {
    send(w, 200, "application/json", v.to_string().as_bytes())
}

fn send_err(w: &mut impl Write, e: &ApiErr) -> io::Result<()> {
    send(w, e.status, "application/json", e.body().as_bytes())
}

fn sse_head(w: &mut impl Write) -> io::Result<()> {
    write!(w, "HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    w.flush()
}

fn sse(w: &mut impl Write, data: &str) -> io::Result<()> {
    write!(w, "data: {data}\n\n")?;
    w.flush()
}

pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, k: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }
}

fn io_err(e: io::Error) -> ApiErr {
    match e.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => ApiErr::new(408, "timed out waiting for the request"),
        _ => ApiErr::new(400, format!("could not read the request: {e}")),
    }
}

/// Read one HTTP/1.1 request. Bodies need a `Content-Length` (chunked uploads are refused).
pub fn read_request<S: Read + Write>(st: &mut S, max_body: usize) -> Result<Request, ApiErr> {
    let (mut buf, mut tmp) = (Vec::with_capacity(4096), [0u8; 4096]);
    let end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        if buf.len() > MAX_HEAD {
            return Err(ApiErr::new(431, "request headers are too large"));
        }
        let got = st.read(&mut tmp).map_err(io_err)?;
        if got == 0 {
            return Err(ApiErr::new(400, "connection closed before the request was complete"));
        }
        buf.extend_from_slice(&tmp[..got]);
    };
    let head = std::str::from_utf8(&buf[..end]).map_err(|_| ApiErr::new(400, "request headers are not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let mut rl = lines.next().unwrap_or("").split(' ');
    let (method, target, version) = (rl.next().unwrap_or(""), rl.next().unwrap_or(""), rl.next().unwrap_or(""));
    if method.is_empty() || !target.starts_with('/') || !version.starts_with("HTTP/1.") || rl.next().is_some() {
        return Err(ApiErr::new(400, "malformed request line"));
    }
    let mut headers = vec![];
    for l in lines {
        let (k, v) = l.split_once(':').ok_or_else(|| ApiErr::new(400, "malformed header"))?;
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let mut req = Request { method: method.to_string(), path: target.split('?').next().unwrap_or("/").to_string(), headers, body: vec![] };
    if req.header("transfer-encoding").is_some() {
        return Err(ApiErr::new(411, "chunked request bodies are not supported; send a Content-Length"));
    }
    let mut lens = req.headers.iter().filter(|(k, _)| k == "content-length").map(|(_, v)| v.parse::<usize>());
    let len = match (lens.next(), lens.next()) {
        (None, _) => 0,
        (Some(Ok(a)), None) => a,
        (Some(Ok(a)), Some(Ok(b))) if a == b => a,
        _ => return Err(ApiErr::new(400, "bad Content-Length")),
    };
    if len > max_body {
        return Err(ApiErr::new(413, format!("request body is larger than {max_body} bytes")));
    }
    if len > 0 && req.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
        st.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(io_err)?;
    }
    let mut body = buf[end + 4..].to_vec();
    body.truncate(len);
    while body.len() < len {
        let got = st.read(&mut tmp).map_err(io_err)?;
        if got == 0 {
            return Err(ApiErr::new(400, "connection closed before the body was complete"));
        }
        body.extend_from_slice(&tmp[..got.min(len - body.len())]);
    }
    req.body = body;
    Ok(req)
}

/// Equality that takes the same time wherever the first difference is.
fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut d = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        d |= (a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0)) as usize;
    }
    d == 0
}

// ---------------------------------------------------------------- the API

enum Input {
    Chat(Vec<Msg>),
    Raw(String),
}

struct Spec {
    input: Input,
    stream: bool,
    include_usage: bool,
    max_tokens: Option<usize>,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: Option<u64>,
    stop: Vec<String>,
}

fn bad(m: impl Into<String>) -> ApiErr {
    ApiErr::new(400, m)
}

fn text_of(content: &Value) -> Result<String, ApiErr> {
    match content {
        Value::Null => Ok(String::new()),
        Value::Str(t) => Ok(t.clone()),
        Value::Arr(parts) => {
            let mut out = String::new();
            for p in parts {
                match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push_str(t),
                    _ => return Err(bad("only text content parts are supported")),
                }
            }
            Ok(out)
        }
        _ => Err(bad("`content` must be a string or an array of text parts")),
    }
}

fn parse_spec(v: &Value, chat: bool, cfg: &Config) -> Result<Spec, ApiErr> {
    if !matches!(v, Value::Obj(_)) {
        return Err(bad("the request body must be a JSON object"));
    }
    let input = if chat {
        let ms = v.get("messages").and_then(Value::as_arr).ok_or_else(|| bad("`messages` is required and must be an array"))?;
        if ms.is_empty() {
            return Err(bad("`messages` must not be empty"));
        }
        let mut out = vec![];
        for m in ms {
            let role = m.get("role").and_then(Value::as_str).ok_or_else(|| bad("every message needs a `role`"))?;
            if !matches!(role, "system" | "developer" | "user" | "assistant") {
                return Err(bad(format!("unsupported message role {role:?}")));
            }
            out.push(Msg { role: role.into(), content: text_of(m.get("content").unwrap_or(&Value::Null))? });
        }
        if v.get("tools").and_then(Value::as_arr).is_some_and(|t| !t.is_empty()) {
            return Err(bad("tool calling is not supported"));
        }
        Input::Chat(out)
    } else {
        match v.get("prompt") {
            Some(Value::Str(t)) => Input::Raw(t.clone()),
            Some(Value::Arr(a)) if a.len() == 1 && a[0].as_str().is_some() => Input::Raw(a[0].as_str().unwrap().into()),
            _ => return Err(bad("`prompt` must be a string")),
        }
    };
    let num = |k: &str, lo: f64, hi: f64| -> Result<Option<f64>, ApiErr> {
        match v.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(x) => x.as_f64().filter(|f| (lo..=hi).contains(f)).map(Some).ok_or_else(|| bad(format!("`{k}` must be a number between {lo} and {hi}"))),
        }
    };
    if num("n", 1.0, 1.0e9)?.is_some_and(|nn| nn != 1.0) {
        return Err(bad("only n = 1 is supported"));
    }
    let max_tokens = match (v.get("max_completion_tokens"), v.get("max_tokens")) {
        (Some(x), _) | (None, Some(x)) if !x.is_null() => Some(x.as_u64().filter(|&t| t >= 1).ok_or_else(|| bad("`max_tokens` must be a positive integer"))? as usize),
        _ => None,
    };
    let stop = match v.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::Str(t)) => vec![t.clone()],
        Some(Value::Arr(a)) if a.len() <= 4 && a.iter().all(|x| x.as_str().is_some()) => a.iter().map(|x| x.as_str().unwrap().to_string()).collect(),
        _ => return Err(bad("`stop` must be a string or an array of up to 4 strings")),
    };
    let top_k = match v.get("top_k") {
        None | Some(Value::Null) => cfg.top_k,
        Some(x) => x.as_u64().filter(|&k| k >= 1).ok_or_else(|| bad("`top_k` must be a positive integer"))? as usize,
    };
    let seed = match v.get("seed") {
        None | Some(Value::Null) => None,
        Some(x) => Some(x.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64 as u64).ok_or_else(|| bad("`seed` must be an integer"))?),
    };
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    Ok(Spec {
        input,
        stream,
        include_usage,
        max_tokens,
        temp: num("temperature", 0.0, 2.0)?.map_or(cfg.temp, |t| t as f32),
        top_k,
        top_p: num("top_p", 0.0, 1.0)?.filter(|p| *p > 0.0).map_or(1.0, |p| p as f32),
        seed,
        stop,
    })
}

enum Event {
    Text(String),
    Done(Outcome),
    Fail(ApiErr),
}

struct Job {
    spec: Spec,
    tx: Sender<Event>,
    /// Cleared when the connection handler gives up, so queued work for a gone client is skipped.
    alive: Arc<AtomicBool>,
    path: &'static str,
}

struct Alive(Arc<AtomicBool>);
impl Drop for Alive {
    fn drop(&mut self) {
        self.0.store(false, Relaxed);
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn finish_name(f: Finish) -> Value {
    match f {
        Finish::Length => s("length"),
        _ => s("stop"),
    }
}

fn usage(o: &Outcome) -> Value {
    obj([
        ("prompt_tokens", n(o.prompt_tokens as f64)),
        ("completion_tokens", n(o.completion_tokens as f64)),
        ("total_tokens", n((o.prompt_tokens + o.completion_tokens) as f64)),
        ("prompt_tokens_details", obj([("cached_tokens", n(o.cached_tokens as f64))])),
    ])
}

/// One streamed chunk. `delta` is the new text (and whether it is the first chunk, which also names the
/// role); `usage` makes it the trailing usage-only chunk.
fn chunk(id: &str, model: &str, chat: bool, delta: Option<(&str, bool)>, finish: Option<Finish>, usage: Option<Value>) -> String {
    let fin = finish.map_or(Value::Null, finish_name);
    let choices = if usage.is_some() {
        vec![]
    } else if chat {
        let d = match delta {
            Some((t, true)) => obj([("role", s("assistant")), ("content", s(t))]),
            Some((t, false)) => obj([("content", s(t))]),
            None => obj([]),
        };
        vec![obj([("index", n(0)), ("delta", d), ("finish_reason", fin)])]
    } else {
        vec![obj([("index", n(0)), ("text", s(delta.map_or("", |d| d.0))), ("logprobs", Value::Null), ("finish_reason", fin)])]
    };
    let mut o = vec![
        ("id", s(id)),
        ("object", s(if chat { "chat.completion.chunk" } else { "text_completion" })),
        ("created", n(now() as f64)),
        ("model", s(model)),
        ("choices", Value::Arr(choices)),
    ];
    if let Some(u) = usage {
        o.push(("usage", u));
    }
    Value::Obj(o.into_iter().map(|(k, v)| (k.to_string(), v)).collect()).to_string()
}

fn full_response(id: &str, model: &str, chat: bool, text: &str, o: &Outcome) -> Value {
    let choice = if chat {
        obj([("index", n(0)), ("message", obj([("role", s("assistant")), ("content", s(text))])), ("finish_reason", finish_name(o.finish))])
    } else {
        obj([("index", n(0)), ("text", s(text)), ("logprobs", Value::Null), ("finish_reason", finish_name(o.finish))])
    };
    obj([
        ("id", s(id)),
        ("object", s(if chat { "chat.completion" } else { "text_completion" })),
        ("created", n(now() as f64)),
        ("model", s(model)),
        ("choices", Value::Arr(vec![choice])),
        ("usage", usage(o)),
    ])
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Serve one completion request on `st`; the only errors returned are failed writes.
fn completion(cfg: &Config, jobs: &SyncSender<Job>, st: &mut TcpStream, req: &Request, chat: bool) -> io::Result<()> {
    let spec = match std::str::from_utf8(&req.body).map_err(|_| bad("the body is not UTF-8")).and_then(|b| Value::parse(b).map_err(bad)).and_then(|v| parse_spec(&v, chat, cfg)) {
        Ok(s) => s,
        Err(e) => return send_err(st, &e),
    };
    let (stream, include_usage) = (spec.stream, spec.include_usage);
    let (tx, rx): (Sender<Event>, Receiver<Event>) = mpsc::channel();
    let alive = Arc::new(AtomicBool::new(true));
    let _guard = Alive(alive.clone());
    let path = if chat { "/v1/chat/completions" } else { "/v1/completions" };
    match jobs.try_send(Job { spec, tx, alive, path }) {
        Ok(()) => {}
        Err(TrySendError::Full(_)) => return send_err(st, &ApiErr::new(503, "the model is busy and the queue is full; try again shortly").code("queue_full")),
        Err(TrySendError::Disconnected(_)) => return send_err(st, &ApiErr::new(503, "the server is shutting down")),
    }
    let id = format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, NEXT_ID.fetch_add(1, Relaxed));
    let model = cfg.model.as_str();
    let mut first = rx.recv();
    if !stream {
        let mut text = String::new();
        loop {
            match first {
                Ok(Event::Text(t)) => text.push_str(&t),
                Ok(Event::Done(o)) => return send_json(st, &full_response(&id, model, chat, &text, &o)),
                Ok(Event::Fail(e)) => return send_err(st, &e),
                Err(_) => return send_err(st, &ApiErr::new(500, "the model stopped before answering")),
            }
            first = rx.recv();
        }
    }
    // streaming: the status line waits for the first event, so early failures can still be proper errors
    if let Ok(Event::Fail(e)) = &first {
        return send_err(st, e);
    }
    sse_head(st)?;
    if chat {
        sse(st, &chunk(&id, model, true, Some(("", true)), None, None))?;
    }
    loop {
        match first {
            Ok(Event::Text(t)) => sse(st, &chunk(&id, model, chat, Some((&t, false)), None, None))?,
            Ok(Event::Done(o)) => {
                sse(st, &chunk(&id, model, chat, None, Some(o.finish), None))?;
                if include_usage {
                    sse(st, &chunk(&id, model, chat, None, None, Some(usage(&o))))?;
                }
                return sse(st, "[DONE]");
            }
            Ok(Event::Fail(e)) => {
                sse(st, &e.body())?;
                return sse(st, "[DONE]");
            }
            Err(_) => return sse(st, "[DONE]"),
        }
        first = rx.recv();
    }
}

fn route(cfg: &Config, jobs: &SyncSender<Job>, st: &mut TcpStream) -> io::Result<()> {
    let req = match read_request(st, cfg.max_body) {
        Ok(r) => r,
        Err(e) => return send_err(st, &e),
    };
    if req.method == "OPTIONS" {
        return send(st, 204, "text/plain", b"");
    }
    if req.path == "/health" || req.path == "/" {
        return send_json(st, &obj([("status", s("ok"))]));
    }
    if let (true, Some(key)) = (req.path.starts_with("/v1/"), &cfg.api_key) {
        let given = req.header("authorization").and_then(|a| a.strip_prefix("Bearer ").or_else(|| a.strip_prefix("bearer "))).unwrap_or("");
        if !ct_eq(given.trim(), key) {
            return send_err(st, &ApiErr::new(401, "invalid or missing API key; send `Authorization: Bearer <key>`").code("invalid_api_key"));
        }
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => {
            let m = obj([("id", s(&cfg.model)), ("object", s("model")), ("created", n(0)), ("owned_by", s("straw"))]);
            send_json(st, &obj([("object", s("list")), ("data", Value::Arr(vec![m]))]))
        }
        ("POST", "/v1/chat/completions") => completion(cfg, jobs, st, &req, true),
        ("POST", "/v1/completions") => completion(cfg, jobs, st, &req, false),
        (_, "/v1/models" | "/v1/chat/completions" | "/v1/completions") => send_err(st, &ApiErr::new(405, "method not allowed")),
        _ => send_err(st, &ApiErr::new(404, format!("unknown route {} {}", req.method, req.path)).code("not_found")),
    }
}

// ---------------------------------------------------------------- the model thread

fn work(cfg: &Config, sess: &mut Session, codec: &dyn Codec, seq: &mut u64, job: Job) {
    if !job.alive.load(Relaxed) {
        return; // the client left while it waited
    }
    let text = match &job.spec.input {
        Input::Chat(m) => (cfg.chat)(m),
        Input::Raw(t) => t.clone(),
    };
    let ids = codec.encode(&text);
    if ids.is_empty() {
        let _ = job.tx.send(Event::Fail(bad("the prompt is empty")));
        return;
    }
    if ids.len() >= cfg.n_ctx {
        let e = bad(format!("this model's context is {} tokens, but the prompt alone is {} tokens", cfg.n_ctx, ids.len())).code("context_length_exceeded");
        let _ = job.tx.send(Event::Fail(e));
        return;
    }
    *seq += 1;
    let sp = &job.spec;
    let rng = seed_state(sp.seed.unwrap_or(cfg.seed ^ seq.wrapping_mul(0x2545_F491_4F6C_DD1D)));
    let p = Params { max_tokens: sp.max_tokens.unwrap_or(usize::MAX), temp: sp.temp, top_k: sp.top_k, top_p: sp.top_p, rng, stop: sp.stop.clone() };
    let t0 = Instant::now();
    let res = sess.generate(codec, &ids, &p, cfg.n_ctx, &mut |t| job.tx.send(Event::Text(t.to_string())).is_ok());
    match res {
        Ok(o) => {
            if cfg.log {
                eprintln!(
                    "[straw] {} prompt {} tok ({} cached) -> {} tok in {:.1}s ({:?})",
                    job.path,
                    o.prompt_tokens,
                    o.cached_tokens,
                    o.completion_tokens,
                    t0.elapsed().as_secs_f64(),
                    o.finish
                );
            }
            let _ = job.tx.send(Event::Done(o));
        }
        Err(e) => {
            eprintln!("[straw] request failed: {e}");
            let _ = job.tx.send(Event::Fail(ApiErr::new(500, format!("generation failed: {e}"))));
        }
    }
}

/// Accept connections on `listener` and run the model on the calling thread until the process ends.
pub fn serve(listener: TcpListener, cfg: Config, sess: &mut Session, codec: &dyn Codec) -> R<()> {
    let cfg = Arc::new(cfg);
    let (jobs, queue) = mpsc::sync_channel::<Job>(cfg.queue.max(1));
    let open = Arc::new(AtomicUsize::new(0));
    {
        let (cfg, open) = (cfg.clone(), open.clone());
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut st) = conn else { continue };
                if open.fetch_add(1, Relaxed) >= MAX_CONNECTIONS {
                    open.fetch_sub(1, Relaxed);
                    let _ = send_err(&mut st, &ApiErr::new(503, "too many open connections"));
                    continue;
                }
                let (cfg, jobs, open) = (cfg.clone(), jobs.clone(), open.clone());
                std::thread::spawn(move || {
                    let _ = st.set_read_timeout(Some(Duration::from_secs(30)));
                    let _ = st.set_write_timeout(Some(Duration::from_secs(60)));
                    let _ = route(&cfg, &jobs, &mut st);
                    open.fetch_sub(1, Relaxed);
                });
            }
        });
    }
    let mut seq = 0;
    for job in queue {
        work(&cfg, sess, codec, &mut seq, job);
    }
    Ok(())
}

pub fn bind(addr: &str) -> R<TcpListener> {
    TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}").into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;
    use std::sync::Mutex;
    use crate::session::toy::{Log, ToyCodec, ToyEngine};

    // ------- request parsing, with a stream that hands out a few bytes at a time

    struct Fake {
        input: Vec<u8>,
        at: usize,
        step: usize,
        out: Vec<u8>,
    }
    impl Read for Fake {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            let n = self.step.min(b.len()).min(self.input.len() - self.at);
            b[..n].copy_from_slice(&self.input[self.at..self.at + n]);
            self.at += n;
            Ok(n)
        }
    }
    impl Write for Fake {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.out.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    fn fake(s: &str, step: usize) -> Fake {
        Fake { input: s.as_bytes().to_vec(), at: 0, step, out: vec![] }
    }

    #[test]
    fn parses_requests_however_the_bytes_arrive() {
        let raw = "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nExpect: 100-continue\r\nAuthorization: Bearer k\r\n\r\nhello";
        for step in [1, 3, 7, 4096] {
            let mut f = fake(raw, step);
            let r = read_request(&mut f, 100).unwrap();
            assert_eq!((r.method.as_str(), r.path.as_str(), &r.body[..]), ("POST", "/v1/chat/completions", &b"hello"[..]), "step {step}");
            assert_eq!(r.header("authorization"), Some("Bearer k"));
            assert!(String::from_utf8_lossy(&f.out).starts_with("HTTP/1.1 100 Continue"));
        }
        assert!(read_request(&mut fake("GET /health HTTP/1.1\r\n\r\n", 5), 10).unwrap().body.is_empty());
    }

    #[test]
    fn refuses_bad_oversized_and_truncated_requests() {
        let status = |s: &str| read_request(&mut fake(s, 64), 10).err().map(|e| e.status);
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\n"), Some(413));
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n"), Some(400));
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nxx"), Some(400));
        assert_eq!(status("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"), Some(411));
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nab"), Some(400)); // closed early
        assert_eq!(status("GARBAGE\r\n\r\n"), Some(400));
        assert_eq!(status("GET / HTTP/1.1\r\nno colon here\r\n\r\n"), Some(400));
        assert_eq!(status(&format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(70_000))), Some(431));
        assert!(ct_eq("secret", "secret") && !ct_eq("secret", "secreT") && !ct_eq("secret", "secre") && !ct_eq("", "x"));
    }

    // ------- the whole server over loopback, driven by the toy model (a -> b -> ... -> z -> end of turn)

    fn toy_chat(m: &[Msg]) -> String {
        m.iter().map(|m| m.content.as_str()).collect()
    }

    fn start(delay_ms: u64, tweak: impl FnOnce(&mut Config)) -> (String, Arc<Mutex<Log>>) {
        let log = Arc::new(Mutex::new(Log::default()));
        let mut cfg = Config { model: "toy".into(), api_key: None, n_ctx: 64, max_body: 1 << 16, queue: 1, chat: toy_chat, temp: 0.0, top_k: 64, seed: 7, log: false };
        tweak(&mut cfg);
        let l = crate::server::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let log2 = log.clone();
        std::thread::spawn(move || {
            let mut eng = ToyEngine::new(log2);
            eng.delay = Duration::from_millis(delay_ms);
            serve(l, cfg, &mut Session::new(Box::new(eng)), &ToyCodec).unwrap();
        });
        (addr, log)
    }

    fn http(addr: &str, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String) {
        let mut st = TcpStream::connect(addr).unwrap();
        let hs: String = headers.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
        write!(st, "{method} {path} HTTP/1.1\r\nHost: x\r\n{hs}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut out = String::new();
        st.read_to_string(&mut out).unwrap();
        let code = out.split(' ').nth(1).unwrap().parse().unwrap();
        (code, out.split_once("\r\n\r\n").map_or(String::new(), |(_, b)| b.to_string()))
    }

    fn chat(addr: &str, msgs: &[(&str, &str)], extra: &str) -> Value {
        let ms: Vec<String> = msgs.iter().map(|(r, c)| format!("{{\"role\":\"{r}\",\"content\":{}}}", json::quote(c))).collect();
        let (code, body) = http(addr, "POST", "/v1/chat/completions", &[], &format!("{{\"messages\":[{}]{extra}}}", ms.join(",")));
        assert_eq!(code, 200, "{body}");
        Value::parse(&body).unwrap()
    }

    #[test]
    fn chat_completion_returns_the_openai_shape() {
        let (addr, _) = start(0, |_| {});
        let r = chat(&addr, &[("user", "xy")], "");
        assert_eq!(r.get("object").unwrap().as_str(), Some("chat.completion"));
        assert_eq!(r.get("model").unwrap().as_str(), Some("toy"));
        let c = &r.get("choices").unwrap().as_arr().unwrap()[0];
        assert_eq!(c.get("message").unwrap().get("content").unwrap().as_str(), Some("z"));
        assert_eq!(c.get("message").unwrap().get("role").unwrap().as_str(), Some("assistant"));
        assert_eq!(c.get("finish_reason").unwrap().as_str(), Some("stop"));
        let u = r.get("usage").unwrap();
        assert_eq!((u.get("prompt_tokens").unwrap().as_u64(), u.get("completion_tokens").unwrap().as_u64(), u.get("total_tokens").unwrap().as_u64()), (Some(2), Some(1), Some(3)));
        let r = chat(&addr, &[("user", "a")], ",\"max_tokens\":3");
        assert_eq!(r.get("choices").unwrap().as_arr().unwrap()[0].get("finish_reason").unwrap().as_str(), Some("length"));
        let r = chat(&addr, &[("user", "a")], ",\"stop\":[\"e\"]");
        assert_eq!(r.get("choices").unwrap().as_arr().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str(), Some("bcd"));
        let (code, body) = http(&addr, "POST", "/v1/completions", &[], r#"{"prompt":"w","max_tokens":10}"#);
        let v = Value::parse(&body).unwrap();
        assert_eq!((code, v.get("object").unwrap().as_str(), v.get("choices").unwrap().as_arr().unwrap()[0].get("text").unwrap().as_str()), (200, Some("text_completion"), Some("xyz")));
        let (code, body) = http(&addr, "GET", "/v1/models", &[], "");
        assert_eq!((code, Value::parse(&body).unwrap().get("data").unwrap().as_arr().unwrap()[0].get("id").unwrap().as_str()), (200, Some("toy")));
        assert_eq!(http(&addr, "GET", "/health", &[], "").0, 200);
        assert_eq!(http(&addr, "OPTIONS", "/v1/chat/completions", &[], "").0, 204);
    }

    #[test]
    fn streaming_sends_sse_chunks_then_done() {
        let (addr, _) = start(0, |_| {});
        let (code, body) = http(&addr, "POST", "/v1/chat/completions", &[], r#"{"messages":[{"role":"user","content":"w"}],"stream":true,"stream_options":{"include_usage":true}}"#);
        assert_eq!(code, 200);
        let events: Vec<&str> = body.split("\n\n").filter(|e| !e.is_empty()).map(|e| e.strip_prefix("data: ").unwrap()).collect();
        assert_eq!(*events.last().unwrap(), "[DONE]");
        let parsed: Vec<Value> = events[..events.len() - 1].iter().map(|e| Value::parse(e).unwrap()).collect();
        let delta = |v: &Value| v.get("choices").unwrap().as_arr().unwrap().first().and_then(|c| c.get("delta")).cloned();
        assert_eq!(delta(&parsed[0]).unwrap().get("role").unwrap().as_str(), Some("assistant"));
        let text: String = parsed.iter().filter_map(|v| delta(v)?.get("content")?.as_str().map(String::from)).collect();
        assert_eq!(text, "xyz");
        assert!(parsed.iter().all(|v| v.get("object").unwrap().as_str() == Some("chat.completion.chunk")));
        let closing = &parsed[parsed.len() - 2];
        assert_eq!(closing.get("choices").unwrap().as_arr().unwrap()[0].get("finish_reason").unwrap().as_str(), Some("stop"));
        let last = parsed.last().unwrap();
        assert!(last.get("choices").unwrap().as_arr().unwrap().is_empty());
        assert_eq!(last.get("usage").unwrap().get("completion_tokens").unwrap().as_u64(), Some(3));
    }

    #[test]
    fn a_resent_conversation_only_runs_its_new_tokens() {
        let (addr, log) = start(0, |_| {});
        let r1 = chat(&addr, &[("user", "xy")], ",\"max_tokens\":1"); // "z", cut by length
        assert_eq!(r1.get("choices").unwrap().as_arr().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str(), Some("z"));
        log.lock().unwrap().passes.clear();
        let r2 = chat(&addr, &[("user", "xy"), ("assistant", "z"), ("user", "bc")], "");
        let u = r2.get("usage").unwrap();
        assert_eq!(u.get("prompt_tokens").unwrap().as_u64(), Some(5));
        assert_eq!(u.get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64(), Some(2));
        assert_eq!(log.lock().unwrap().passes[0], 3, "only z, b, c are prefilled");
        assert_eq!(log.lock().unwrap().resets, 0);
    }

    #[test]
    fn errors_use_the_openai_envelope() {
        let (addr, _) = start(0, |c| c.api_key = Some("sekret".into()));
        let err = |body: &str| -> (u16, Value) {
            let (c, b) = http(&addr, "POST", "/v1/chat/completions", &[("Authorization", "Bearer sekret")], body);
            (c, Value::parse(&b).unwrap())
        };
        let code_of = |v: &Value| v.get("error").unwrap().get("code").and_then(Value::as_str).map(String::from);
        let (c, v) = http(&addr, "POST", "/v1/chat/completions", &[], "{}");
        assert_eq!((c, code_of(&Value::parse(&v).unwrap()).as_deref()), (401, Some("invalid_api_key")));
        assert_eq!(http(&addr, "POST", "/v1/chat/completions", &[("Authorization", "Bearer nope")], "{}").0, 401);
        assert_eq!(http(&addr, "GET", "/health", &[], "").0, 200, "health needs no key");
        assert_eq!(err("{not json").0, 400);
        assert_eq!(err(r#"{"messages":[]}"#).0, 400);
        assert_eq!(err(r#"{"messages":[{"role":"user","content":"a"}],"n":2}"#).0, 400);
        assert_eq!(err(r#"{"messages":[{"role":"tool","content":"a"}]}"#).0, 400);
        assert_eq!(err(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}"#).0, 400);
        assert_eq!(err(r#"{"messages":[{"role":"user","content":"a"}],"temperature":9}"#).0, 400);
        assert_eq!(err(r#"{"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function"}]}"#).0, 400);
        let long = "a".repeat(70);
        let (c, v) = err(&format!(r#"{{"messages":[{{"role":"user","content":"{long}"}}]}}"#));
        assert_eq!((c, code_of(&v).as_deref()), (400, Some("context_length_exceeded")));
        let (c, v) = err(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"w"}]}]}"#);
        assert_eq!(c, 200, "{v}");
        assert_eq!(http(&addr, "GET", "/nope", &[], "").0, 404);
        assert_eq!(http(&addr, "GET", "/v1/chat/completions", &[("Authorization", "Bearer sekret")], "").0, 405);
    }

    #[test]
    fn a_full_queue_answers_503_and_a_gone_client_cancels_generation() {
        let (addr, log) = start(30, |_| {}); // 30 ms per token, queue of one
        let slow = |a: String| std::thread::spawn(move || http(&a, "POST", "/v1/completions", &[], r#"{"prompt":"a","max_tokens":20}"#));
        let first = slow(addr.clone()); // taken by the model
        std::thread::sleep(Duration::from_millis(150));
        let second = slow(addr.clone()); // waits in the queue
        std::thread::sleep(Duration::from_millis(150));
        let (code, body) = http(&addr, "POST", "/v1/completions", &[], r#"{"prompt":"a"}"#); // nowhere to go
        assert_eq!(code, 503, "{body}");
        assert_eq!(Value::parse(&body).unwrap().get("error").unwrap().get("code").unwrap().as_str(), Some("queue_full"));
        assert_eq!(first.join().unwrap().0, 200);
        assert_eq!(second.join().unwrap().0, 200);
        // a streaming client that hangs up after the first chunk must not keep the model busy
        let before = log.lock().unwrap().passes.len();
        let mut st = TcpStream::connect(&addr).unwrap();
        let body = r#"{"prompt":"a","stream":true}"#;
        write!(st, "POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut buf = [0u8; 256];
        let _ = st.read(&mut buf).unwrap();
        drop(st);
        std::thread::sleep(Duration::from_millis(900));
        let ran = log.lock().unwrap().passes.len() - before;
        assert!(ran < 20, "generation should stop soon after the client leaves, ran {ran} passes");
        assert_eq!(http(&addr, "POST", "/v1/completions", &[], r#"{"prompt":"y"}"#).0, 200, "the model must be free again");
    }
}
