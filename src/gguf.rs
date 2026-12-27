//! GGUF parsing, byte sources (HTTP range / local file / sparse disk cache) and the weight pipe.
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{Scope, sleep};
use std::time::{Duration, Instant};

pub type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Anything that can hand out a byte range of the model file.
pub trait Source: Send + Sync {
    fn read(&self, off: u64, len: usize) -> R<Vec<u8>>;
    fn size(&self) -> u64;
    /// Bytes actually pulled from the origin (network or disk) so far.
    fn fetched(&self) -> u64;
    /// For split GGUFs: every shard with its base offset in this source's address space.
    fn parts(&self) -> Option<Vec<(u64, &dyn Source)>> {
        None
    }
}

/// Shards of a split GGUF laid end to end in one virtual address space; a read never spans two.
pub struct Sharded(Vec<(u64, Box<dyn Source>)>, u64);

impl Sharded {
    pub fn new(parts: Vec<Box<dyn Source>>) -> Sharded {
        let mut base = 0;
        let v = parts
            .into_iter()
            .map(|p| {
                let b = base;
                base += p.size();
                (b, p)
            })
            .collect();
        Sharded(v, base)
    }
}

impl Source for Sharded {
    fn read(&self, off: u64, len: usize) -> R<Vec<u8>> {
        let i = self.0.partition_point(|(b, _)| *b <= off).saturating_sub(1);
        let (b, p) = &self.0[i];
        if off + len as u64 > b + p.size() {
            return Err(format!("read of {len} bytes at {off} spans two GGUF shards").into());
        }
        p.read(off - b, len)
    }
    fn size(&self) -> u64 {
        self.1
    }
    fn fetched(&self) -> u64 {
        self.0.iter().map(|(_, p)| p.fetched()).sum()
    }
    fn parts(&self) -> Option<Vec<(u64, &dyn Source)>> {
        Some(self.0.iter().map(|(b, p)| (*b, &**p)).collect())
    }
}

/// `…-00001-of-00006.gguf` -> all six shard names (a single file returns itself).
pub fn shard_names(name: &str) -> Vec<String> {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    if let Some(i) = stem.rfind("-of-") {
        let (head, total) = (&stem[..i], &stem[i + 4..]);
        if let (Some(j), Ok(n)) = (head.rfind('-'), total.parse::<usize>()) {
            if head[j + 1..].len() == total.len() && head[j + 1..].bytes().all(|c| c.is_ascii_digit()) {
                return (1..=n).map(|k| format!("{}-{:0w$}-of-{total}.gguf", &head[..j], k, w = total.len())).collect();
            }
        }
    }
    vec![name.to_string()]
}

// ---------------------------------------------------------------- HTTP

pub struct Http {
    agent: ureq::Agent,
    url: String,
    direct: Mutex<String>,
    token: Option<String>,
    size: u64,
    bytes: AtomicU64,
}

impl Http {
    pub fn open(url: &str) -> R<Http> {
        let mut tls = ureq::tls::TlsConfig::builder();
        if let Ok(pem) = std::env::var("SSL_CERT_FILE").map(std::fs::read) {
            let certs: Vec<_> = ureq::tls::parse_pem(&pem?)
                .filter_map(|i| match i {
                    Ok(ureq::tls::PemItem::Certificate(c)) => Some(c),
                    _ => None,
                })
                .collect();
            if !certs.is_empty() {
                tls = tls.root_certs(ureq::tls::RootCerts::new_with_certs(&certs));
            }
        }
        let cfg = ureq::Agent::config_builder()
            .tls_config(tls.build())
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(600)))
            .build();
        let mut h = Http {
            agent: ureq::Agent::new_with_config(cfg),
            url: url.into(),
            direct: Mutex::new(url.into()),
            token: std::env::var("HF_TOKEN").ok(),
            size: 0,
            bytes: AtomicU64::new(0),
        };
        let (u, size) = h.resolve()?;
        *h.direct.lock().unwrap() = u;
        h.size = size;
        Ok(h)
    }

    fn get(&self, url: &str, a: u64, b: u64) -> R<ureq::http::Response<ureq::Body>> {
        let mut rq = self.agent.get(url).header("Range", format!("bytes={a}-{b}"));
        if let (Some(t), true) = (&self.token, url == self.url) {
            rq = rq.header("Authorization", format!("Bearer {t}"));
        }
        Ok(rq.call()?)
    }

    /// Follow redirects once (HF -> CDN) so later range reads go straight to the CDN.
    fn resolve(&self) -> R<(String, u64)> {
        let mut url = self.url.clone();
        for _ in 0..6 {
            let r = self.get(&url, 0, 0)?;
            let st = r.status().as_u16();
            let hdr = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).map(String::from);
            if (300..400).contains(&st) {
                let loc = hdr("location").ok_or("redirect without location")?;
                url = match loc.starts_with('/') {
                    true => format!("{}{loc}", url.splitn(4, '/').take(3).collect::<Vec<_>>().join("/")),
                    false => loc,
                };
                continue;
            }
            if st != 206 && st != 200 {
                return Err(format!("HTTP {st} for {url}").into());
            }
            let size = hdr("content-range")
                .and_then(|c| c.rsplit('/').next().and_then(|n| n.parse().ok()))
                .or_else(|| hdr("content-length").and_then(|n| n.parse().ok()))
                .ok_or("server did not report the file size")?;
            return Ok((url, size));
        }
        Err("too many redirects".into())
    }

    fn try_read(&self, url: &str, off: u64, len: usize) -> R<Vec<u8>> {
        let r = self.get(url, off, off + len as u64 - 1)?;
        if r.status().as_u16() != 206 {
            return Err(format!("HTTP {} (range requests unsupported or link expired)", r.status()).into());
        }
        let mut v = vec![0u8; len];
        r.into_body().into_reader().read_exact(&mut v)?;
        Ok(v)
    }
}

impl Source for Http {
    fn read(&self, off: u64, len: usize) -> R<Vec<u8>> {
        let mut err: Box<dyn std::error::Error + Send + Sync> = "no attempt".into();
        for attempt in 0..5u32 {
            let url = self.direct.lock().unwrap().clone();
            match self.try_read(&url, off, len) {
                Ok(v) => {
                    self.bytes.fetch_add(len as u64, Relaxed);
                    return Ok(v);
                }
                Err(e) => err = e,
            }
            sleep(Duration::from_millis(500 << attempt));
            if let Ok((u, _)) = self.resolve() {
                *self.direct.lock().unwrap() = u; // signed CDN links expire
            }
        }
        Err(err)
    }
    fn size(&self) -> u64 {
        self.size
    }
    fn fetched(&self) -> u64 {
        self.bytes.load(Relaxed)
    }
}

// ---------------------------------------------------------------- local file

pub struct Local(Mutex<File>, u64, AtomicU64);

impl Local {
    pub fn open(path: &str) -> R<Local> {
        let f = File::open(path)?;
        let n = f.metadata()?.len();
        Ok(Local(Mutex::new(f), n, AtomicU64::new(0)))
    }
}

impl Source for Local {
    fn read(&self, off: u64, len: usize) -> R<Vec<u8>> {
        let mut v = vec![0u8; len];
        let mut f = self.0.lock().unwrap();
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(&mut v)?;
        self.2.fetch_add(len as u64, Relaxed);
        Ok(v)
    }
    fn size(&self) -> u64 {
        self.1
    }
    fn fetched(&self) -> u64 {
        self.2.load(Relaxed)
    }
}

// ---------------------------------------------------------------- sparse disk cache

const CH: u64 = 1 << 16;

/// Remembers every range it has seen in a sparse local file (+ `.map` sidecar).
pub struct Cached {
    inner: Box<dyn Source>,
    io: Mutex<(File, File, Vec<u8>)>,
    /// Stop storing new chunks once this many bytes are cached; reads still work, they just pass through.
    cap: u64,
    used: AtomicU64,
}

impl Cached {
    pub fn open(inner: Box<dyn Source>, path: &str, cap: Option<u64>) -> R<Cached> {
        let open = |p: &str| OpenOptions::new().read(true).write(true).create(true).truncate(false).open(p);
        let (data, map) = (open(path)?, open(&format!("{path}.map"))?);
        let n = inner.size().div_ceil(CH) as usize;
        data.set_len(inner.size())?;
        let mut have = vec![0u8; n];
        let mut m = &map;
        let _ = m.read(&mut have); // short/empty map = nothing cached yet
        let used = AtomicU64::new(have.iter().filter(|&&x| x != 0).count() as u64 * CH);
        Ok(Cached { inner, io: Mutex::new((data, map, have)), cap: cap.unwrap_or(u64::MAX), used })
    }
}

impl Cached {
    /// Read `[lo, hi)` from the origin, split wherever a split-GGUF shard ends (a chunk may straddle two).
    fn fetch(&self, lo: u64, hi: u64) -> R<Vec<u8>> {
        let bounds: Vec<u64> = self.inner.parts().map_or(vec![], |p| p.iter().map(|(b, _)| *b).collect());
        let (mut out, mut at) = (Vec::with_capacity((hi - lo) as usize), lo);
        while at < hi {
            let end = bounds.iter().copied().filter(|&b| b > at).min().map_or(hi, |b| b.min(hi));
            out.extend(self.inner.read(at, (end - at) as usize)?);
            at = end;
        }
        Ok(out)
    }
}

impl Source for Cached {
    fn read(&self, off: u64, len: usize) -> R<Vec<u8>> {
        let (a, b) = ((off / CH) as usize, ((off + len as u64 - 1) / CH) as usize);
        let missing: Vec<usize> = {
            let io = self.io.lock().unwrap();
            (a..=b).filter(|&c| io.2[c] == 0).collect()
        };
        let need = missing.len() as u64 * CH;
        if self.used.load(Relaxed) + need > self.cap && !missing.is_empty() {
            return self.read_mixed(off, len); // cache full: cached runs from disk, the rest straight from the origin
        }
        let mut i = 0;
        while i < missing.len() {
            let mut j = i;
            while j + 1 < missing.len() && missing[j + 1] == missing[j] + 1 {
                j += 1;
            }
            let (lo, hi) = (missing[i] as u64 * CH, ((missing[j] as u64 + 1) * CH).min(self.inner.size()));
            let d = self.fetch(lo, hi)?;
            let mut io = self.io.lock().unwrap();
            io.0.seek(SeekFrom::Start(lo))?;
            io.0.write_all(&d)?;
            for c in missing[i]..=missing[j] {
                io.2[c] = 1;
                io.1.seek(SeekFrom::Start(c as u64))?;
                io.1.write_all(&[1])?;
            }
            self.used.fetch_add(hi - lo, Relaxed);
            i = j + 1;
        }
        let mut io = self.io.lock().unwrap();
        let mut v = vec![0u8; len];
        io.0.seek(SeekFrom::Start(off))?;
        io.0.read_exact(&mut v)?;
        Ok(v)
    }
    fn size(&self) -> u64 {
        self.inner.size()
    }
    fn fetched(&self) -> u64 {
        self.inner.fetched()
    }
    fn parts(&self) -> Option<Vec<(u64, &dyn Source)>> {
        self.inner.parts()
    }
}

impl Cached {
    /// Serve `[off, off+len)` run by run: chunks already on disk locally, everything else from the origin (not stored).
    fn read_mixed(&self, off: u64, len: usize) -> R<Vec<u8>> {
        let end = off + len as u64;
        let mut v = vec![0u8; len];
        let mut at = off;
        while at < end {
            let cached = self.io.lock().unwrap().2[(at / CH) as usize] != 0;
            let mut stop = (at / CH + 1) * CH;
            while stop < end && (self.io.lock().unwrap().2[(stop / CH) as usize] != 0) == cached {
                stop += CH;
            }
            let stop = stop.min(end);
            let dst = &mut v[(at - off) as usize..(stop - off) as usize];
            if cached {
                let mut io = self.io.lock().unwrap();
                io.0.seek(SeekFrom::Start(at))?;
                io.0.read_exact(dst)?;
            } else {
                dst.copy_from_slice(&self.fetch(at, stop)?);
            }
            at = stop;
        }
        Ok(v)
    }
}

// ---------------------------------------------------------------- squeeze (Q8_0 -> Q4_0 view)

/// A virtual Q4_0 range `[virt, virt + blocks*18)` backed by real Q8_0 blocks at `real`.
pub struct SqMap {
    virt: u64,
    real: u64,
    blocks: u64,
}

/// Serves a Q4_0 copy of selected Q8_0 tensors. Blocks map 1:1 (32 weights each), so a byte range of
/// the virtual tensor translates to a block range of the real one, which is requantized on the fly.
/// Put a `Cached` on top and each tensor is fetched and requantized only once.
pub struct Squeeze {
    inner: Box<dyn Source>,
    maps: Vec<SqMap>,
    real: u64,
    total: u64,
}

impl Squeeze {
    pub fn new(inner: Box<dyn Source>, maps: Vec<SqMap>) -> Squeeze {
        let real = inner.size();
        let total = maps.last().map_or(real, |m| m.virt + m.blocks * 18);
        Squeeze { inner, maps, real, total }
    }
}

impl Source for Squeeze {
    fn read(&self, off: u64, len: usize) -> R<Vec<u8>> {
        let end = off + len as u64;
        let mut out = Vec::with_capacity(len);
        let mut at = off;
        while at < end {
            if at < self.real {
                let stop = end.min(self.real);
                out.extend(self.inner.read(at, (stop - at) as usize)?);
                at = stop;
                continue;
            }
            let i = self.maps.partition_point(|m| m.virt <= at).saturating_sub(1);
            let m = self.maps.get(i).filter(|m| at < m.virt + m.blocks * 18).ok_or("read outside the squeezed address space")?;
            let stop = end.min(m.virt + m.blocks * 18);
            let (b0, b1) = ((at - m.virt) / 18, (stop - m.virt).div_ceil(18));
            let raw = self.inner.read(m.real + b0 * 34, ((b1 - b0) * 34) as usize)?;
            let mut q4 = vec![0u8; ((b1 - b0) * 18) as usize];
            for (s, d) in raw.chunks_exact(34).zip(q4.chunks_exact_mut(18)) {
                crate::quant::q8_0_to_q4_0(s, d);
            }
            let skip = (at - m.virt - b0 * 18) as usize;
            out.extend_from_slice(&q4[skip..skip + (stop - at) as usize]);
            at = stop;
        }
        Ok(out)
    }
    fn size(&self) -> u64 {
        self.total
    }
    fn fetched(&self) -> u64 {
        self.inner.fetched()
    }
    fn parts(&self) -> Option<Vec<(u64, &dyn Source)>> {
        self.inner.parts()
    }
}

impl Gguf {
    /// Re-describe every large Q8_0 tensor as a Q4_0 tensor in a virtual address range after `base`.
    pub fn squeeze_q8(&mut self, base: u64, min_bytes: usize) -> Vec<SqMap> {
        let mut names: Vec<String> = self.tensors.iter().filter(|(_, t)| t.ty == 8 && t.n() % 32 == 0 && t.rows() * t.row_bytes() >= min_bytes).map(|(n, _)| n.clone()).collect();
        names.sort();
        let (mut maps, mut at) = (vec![], base);
        for n in names {
            let t = self.tensors.get_mut(&n).unwrap();
            let blocks = (t.rows() * t.n() / 32) as u64;
            maps.push(SqMap { virt: at, real: t.off, blocks });
            t.ty = 2;
            t.off = at;
            at += blocks * 18;
        }
        maps
    }
}

// ---------------------------------------------------------------- GGUF header

pub enum V {
    Str(String),
    U(u64),
    I(i64),
    F(f64),
    Strs(Vec<String>),
    Nums(Vec<f64>),
}

pub struct Tensor {
    pub dims: Vec<u64>,
    pub ty: u32,
    pub off: u64,
}

pub struct Gguf {
    pub kv: HashMap<String, V>,
    pub tensors: HashMap<String, Tensor>,
}

/// (elements per block, bytes per block) for the tensor types we support.
pub fn block(ty: u32) -> (usize, usize) {
    match ty {
        0 => (1, 4),
        1 => (1, 2),
        2 | 20 => (32, 18),
        8 => (32, 34),
        10 => (256, 84),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        30 => (1, 2),
        39 => (32, 17),
        _ => panic!("unsupported ggml type {ty} (straw handles F32, F16, BF16, Q4_0, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4)"),
    }
}

pub fn row_bytes(ty: u32, n: usize) -> usize {
    let (e, b) = block(ty);
    n / e * b
}

impl Tensor {
    pub fn n(&self) -> usize {
        self.dims[0] as usize
    }
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product::<u64>() as usize
    }
    pub fn row_bytes(&self) -> usize {
        row_bytes(self.ty, self.n())
    }
}

/// Windowed reader so the (30 MB, tokenizer-heavy) header is never held in memory at once.
struct Rd<'a> {
    src: &'a dyn Source,
    base: u64, // where this file starts inside `src`
    end: u64,  // and its length
    pos: u64,
    buf: Vec<u8>,
    boff: u64,
}

impl Rd<'_> {
    fn take(&mut self, n: usize) -> R<&[u8]> {
        let end = self.pos + n as u64;
        if self.pos < self.boff || end > self.boff + self.buf.len() as u64 {
            let want = n.max(1 << 20).min((self.end - self.pos) as usize);
            if want < n {
                return Err("truncated GGUF".into());
            }
            self.buf = self.src.read(self.base + self.pos, want)?;
            self.boff = self.pos;
        }
        let s = (self.pos - self.boff) as usize;
        self.pos = end;
        Ok(&self.buf[s..s + n])
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn str(&mut self) -> R<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn num(&mut self, t: u32) -> R<f64> {
        let w = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][t as usize];
        let b = self.take(w)?;
        let mut a = [0u8; 8];
        a[..w].copy_from_slice(b);
        let u = u64::from_le_bytes(a);
        Ok(match t {
            0 | 2 | 4 | 7 | 10 => u as f64,
            1 => u as u8 as i8 as f64,
            3 => u as u16 as i16 as f64,
            5 => u as u32 as i32 as f64,
            6 => f32::from_bits(u as u32) as f64,
            11 => u as i64 as f64,
            _ => f64::from_bits(u),
        })
    }
}

impl Gguf {
    /// `tok` = also keep the big tokenizer arrays (tokens, merges). Scores are never kept.
    pub fn open(src: &dyn Source, tok: bool) -> R<Gguf> {
        let first = src.parts().map_or(src.size(), |p| p[0].1.size());
        let mut g = Gguf::parse(src, tok, 0, first)?;
        let n = g.kv.get("split.count").map_or(1, |v| if let V::U(n) = v { *n as usize } else { 1 });
        if n > 1 {
            let parts = src.parts().ok_or("this GGUF is split; open it through a Sharded source")?;
            if parts.len() != n {
                return Err(format!("split GGUF has {n} shards but {} were given", parts.len()).into());
            }
            // the other shards only hold tensor tables: read them in parallel
            let rest: Vec<R<Gguf>> = std::thread::scope(|sc| {
                let hs: Vec<_> = parts[1..].iter().map(|&(base, p)| sc.spawn(move || Gguf::parse(src, false, base, p.size()))).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in rest {
                g.tensors.extend(r?.tensors);
            }
        }
        Ok(g)
    }

    /// Parse one GGUF file; tensor offsets are shifted by `base` (its position in a split source).
    fn parse(src: &dyn Source, tok: bool, base: u64, len: u64) -> R<Gguf> {
        let mut r = Rd { src, base, end: len, pos: 0, buf: vec![], boff: 0 };
        if r.take(4)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let ver = r.u32()?;
        if ver < 2 {
            return Err(format!("GGUF v{ver} unsupported").into());
        }
        let (nt, nk) = (r.u64()?, r.u64()?);
        let mut kv = HashMap::new();
        for _ in 0..nk {
            let k = r.str()?;
            let t = r.u32()?;
            let v = if t == 9 {
                let (et, n) = (r.u32()?, r.u64()? as usize);
                let keep = (n <= 4096 || tok || k.contains("engram")) && !k.ends_with("scores");
                if et == 8 {
                    let mut s = Vec::with_capacity(if keep { n } else { 0 });
                    for _ in 0..n {
                        let x = r.str()?;
                        if keep {
                            s.push(x);
                        }
                    }
                    V::Strs(s)
                } else {
                    let mut s = Vec::with_capacity(if keep { n } else { 0 });
                    for _ in 0..n {
                        let x = r.num(et)?;
                        if keep {
                            s.push(x);
                        }
                    }
                    V::Nums(s)
                }
            } else if t == 8 {
                V::Str(r.str()?)
            } else {
                let x = r.num(t)?;
                match t {
                    6 | 12 => V::F(x),
                    1 | 3 | 5 | 11 => V::I(x as i64),
                    _ => V::U(x as u64),
                }
            };
            kv.insert(k, v);
        }
        let mut info = vec![];
        for _ in 0..nt {
            let name = r.str()?;
            let nd = r.u32()? as usize;
            let mut dims = (0..nd).map(|_| r.u64()).collect::<R<Vec<_>>>()?;
            // llama-quantize writes every shape with four dimensions: [n, 1, 1, 1] is a vector
            while dims.len() > 1 && dims.last() == Some(&1) {
                dims.pop();
            }
            info.push((name, dims, r.u32()?, r.u64()?));
        }
        let align = match kv.get("general.alignment") {
            Some(V::U(a)) => *a,
            _ => 32,
        };
        let data = r.pos.div_ceil(align) * align;
        let tensors = info.into_iter().map(|(n, dims, ty, off)| (n, Tensor { dims, ty, off: base + data + off })).collect();
        Ok(Gguf { kv, tensors })
    }

    pub fn num(&self, k: &str) -> R<f64> {
        match self.kv.get(k) {
            Some(V::U(x)) => Ok(*x as f64),
            Some(V::I(x)) => Ok(*x as f64),
            Some(V::F(x)) => Ok(*x),
            _ => Err(format!("missing GGUF key {k}").into()),
        }
    }
    /// A per-layer value stored either as a list (one entry per layer) or as one scalar for all.
    pub fn per_layer(&self, k: &str, n: usize) -> R<Vec<usize>> {
        match self.kv.get(k) {
            Some(V::Nums(v)) if v.len() == n => Ok(v.iter().map(|&x| x as usize).collect()),
            Some(V::Nums(v)) => Err(format!("{k}: expected {n} entries, found {}", v.len()).into()),
            _ => Ok(vec![self.num(k)? as usize; n]),
        }
    }
    pub fn nums(&self, k: &str) -> R<&[f64]> {
        match self.kv.get(k) {
            Some(V::Nums(x)) => Ok(x),
            _ => Err(format!("missing GGUF array {k}").into()),
        }
    }
    pub fn strs(&self, k: &str) -> R<&[String]> {
        match self.kv.get(k) {
            Some(V::Strs(x)) => Ok(x),
            _ => Err(format!("missing GGUF array {k}").into()),
        }
    }
    pub fn t(&self, name: &str) -> R<&Tensor> {
        self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}").into())
    }
}

// ---------------------------------------------------------------- reading helpers

/// Many small reads in parallel (hides per-request latency).
pub fn par_read(src: &dyn Source, reqs: &[(u64, usize)], threads: usize) -> R<Vec<Vec<u8>>> {
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<Vec<u8>>> = reqs.iter().map(|_| Mutex::new(vec![])).collect();
    let err: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, reqs.len().max(1)) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(&(o, l)) = reqs.get(i) else { return };
                    match src.read(o, l) {
                        Ok(v) => *out[i].lock().unwrap() = v,
                        Err(e) => {
                            *err.lock().unwrap() = Some(e.to_string());
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e.into());
    }
    Ok(out.into_iter().map(|m| m.into_inner().unwrap()).collect())
}

// ---------------------------------------------------------------- the pipe

pub struct Job {
    pub name: String,
    pub off: u64,
    pub rows: usize,
    pub row_bytes: usize,
}

/// A background reader that walks a list of tensor jobs in order, in row-chunks of at most
/// `chunk` bytes. `depth` worker threads fetch chunks concurrently (parallel range requests hide
/// latency on slow links) but never run more than `depth` chunks ahead of the consumer, so memory
/// stays bounded by chunk * (depth + 1) while the network fetch overlaps the compute.
pub struct Pipe {
    sh: Arc<Shared>,
    names: Vec<String>,
    rows: Vec<usize>,
    rbs: Vec<usize>,
    cur: usize,
    idx: usize,
    pub waited: Duration,
}

struct St {
    next: usize,
    consumed: usize,
    stop: bool,
    done: HashMap<usize, R<Vec<u8>>>,
}

struct Shared {
    m: Mutex<St>,
    cv: Condvar,
}

impl Pipe {
    pub fn new<'s, 'e>(sc: &'s Scope<'s, 'e>, src: &'s dyn Source, jobs: Vec<Job>, chunk: usize, depth: usize) -> Pipe {
        let names = jobs.iter().map(|j| j.name.clone()).collect();
        let rows = jobs.iter().map(|j| j.rows).collect();
        // (job, first row, rows, byte offset, byte length) for every chunk, in consumption order
        let mut plan = vec![];
        for j in &jobs {
            let per = (chunk / j.row_bytes).max(1);
            for r in (0..j.rows).step_by(per) {
                let n = per.min(j.rows - r);
                plan.push((j.off + (r * j.row_bytes) as u64, n * j.row_bytes));
            }
        }
        let sh = Arc::new(Shared { m: Mutex::new(St { next: 0, consumed: 0, stop: false, done: HashMap::new() }), cv: Condvar::new() });
        let plan = Arc::new(plan);
        for _ in 0..depth.max(1) {
            let (sh, plan) = (sh.clone(), plan.clone());
            sc.spawn(move || {
                loop {
                    let idx = {
                        let mut st = sh.m.lock().unwrap();
                        while st.next >= st.consumed + depth.max(1) && !st.stop {
                            st = sh.cv.wait(st).unwrap();
                        }
                        if st.stop || st.next >= plan.len() {
                            return;
                        }
                        st.next += 1;
                        st.next - 1
                    };
                    let res = src.read(plan[idx].0, plan[idx].1);
                    let mut st = sh.m.lock().unwrap();
                    st.done.insert(idx, res);
                    sh.cv.notify_all();
                }
            });
        }
        let rbs = jobs.iter().map(|j| j.row_bytes).collect();
        Pipe { sh, names, rows, rbs, cur: 0, idx: 0, waited: Duration::ZERO }
    }

    /// Consume the next job (must be `name`), handing each arriving chunk to `f(row0, nrows, bytes)`.
    pub fn each(&mut self, name: &str, mut f: impl FnMut(usize, usize, &[u8])) -> R<()> {
        assert_eq!(self.names[self.cur], name, "weight pipe out of order");
        let mut got = 0;
        while got < self.rows[self.cur] {
            let t = Instant::now();
            let d = {
                let mut st = self.sh.m.lock().unwrap();
                loop {
                    if let Some(r) = st.done.remove(&self.idx) {
                        break r;
                    }
                    st = self.sh.cv.wait(st).unwrap();
                }
            };
            self.waited += t.elapsed();
            let d = d?;
            let n = d.len() / self.rbs[self.cur];
            f(got, n, &d);
            got += n;
            self.idx += 1;
            let mut st = self.sh.m.lock().unwrap();
            st.consumed = self.idx;
            self.sh.cv.notify_all();
        }
        self.cur += 1;
        Ok(())
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        self.sh.m.lock().unwrap().stop = true;
        self.sh.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem(Vec<u8>, AtomicU64);
    impl Source for Mem {
        fn read(&self, off: u64, len: usize) -> R<Vec<u8>> {
            self.1.fetch_add(len as u64, Relaxed);
            self.0.get(off as usize..off as usize + len).map(|s| s.to_vec()).ok_or_else(|| "out of range".into())
        }
        fn size(&self) -> u64 {
            self.0.len() as u64
        }
        fn fetched(&self) -> u64 {
            self.1.load(Relaxed)
        }
    }

    fn s(v: &mut Vec<u8>, x: &str) {
        v.extend((x.len() as u64).to_le_bytes());
        v.extend(x.as_bytes());
    }

    /// A tiny valid GGUF: one u32 key, one string array, one F32 tensor [4 x 3].
    fn tiny() -> Vec<u8> {
        let mut v = b"GGUF".to_vec();
        v.extend(3u32.to_le_bytes());
        v.extend(1u64.to_le_bytes()); // tensors
        v.extend(2u64.to_le_bytes()); // kv
        s(&mut v, "a.count");
        v.extend(4u32.to_le_bytes());
        v.extend(7u32.to_le_bytes());
        s(&mut v, "a.names");
        v.extend(9u32.to_le_bytes());
        v.extend(8u32.to_le_bytes());
        v.extend(2u64.to_le_bytes());
        s(&mut v, "x");
        s(&mut v, "yz");
        s(&mut v, "w");
        v.extend(2u32.to_le_bytes());
        v.extend(4u64.to_le_bytes());
        v.extend(3u64.to_le_bytes());
        v.extend(0u32.to_le_bytes());
        v.extend(0u64.to_le_bytes());
        v.resize(v.len().div_ceil(32) * 32, 0);
        v.extend((0..12u32).flat_map(|i| (i as f32).to_le_bytes()));
        v
    }


    /// One shard: `nk` u32 keys, one F32 [2 x 2] tensor named `name` filled with `fill`.
    fn shard(keys: &[(&str, u32)], name: &str, fill: f32) -> Vec<u8> {
        let mut v = b"GGUF".to_vec();
        v.extend(3u32.to_le_bytes());
        v.extend(1u64.to_le_bytes());
        v.extend((keys.len() as u64).to_le_bytes());
        for (k, x) in keys {
            s(&mut v, k);
            v.extend(4u32.to_le_bytes());
            v.extend(x.to_le_bytes());
        }
        s(&mut v, name);
        v.extend(2u32.to_le_bytes());
        v.extend(2u64.to_le_bytes());
        v.extend(2u64.to_le_bytes());
        v.extend(0u32.to_le_bytes());
        v.extend(0u64.to_le_bytes());
        v.resize(v.len().div_ceil(32) * 32, 0);
        v.extend((0..4).flat_map(|_| fill.to_le_bytes()));
        v
    }

    #[test]
    fn split_gguf_merges_tensor_tables_with_rebased_offsets() {
        let parts: Vec<Box<dyn Source>> = vec![
            Box::new(Mem(shard(&[("split.count", 2), ("a.count", 5)], "w0", 1.5), AtomicU64::new(0))),
            Box::new(Mem(shard(&[], "w1", 2.5), AtomicU64::new(0))),
        ];
        let sh = Sharded::new(parts);
        let g = Gguf::open(&sh, false).unwrap();
        assert_eq!(g.num("a.count").unwrap(), 5.0);
        for (name, want) in [("w0", 1.5f32), ("w1", 2.5)] {
            let t = g.t(name).unwrap();
            let raw = sh.read(t.off, 16).unwrap();
            assert_eq!(f32::from_le_bytes(raw[..4].try_into().unwrap()), want, "{name}");
        }
        assert!(sh.read(sh.0[1].0 - 4, 8).is_err(), "reads must not span shards");
    }

    #[test]
    fn cache_over_shards_splits_reads_at_shard_edges() {
        let a: Vec<u8> = (0..100_000u32).map(|i| (i % 253) as u8).collect();
        let b: Vec<u8> = (0..70_000u32).map(|i| (i % 241) as u8).collect();
        let mut all = a.clone();
        all.extend(&b);
        let sh = Sharded::new(vec![Box::new(Mem(a, AtomicU64::new(0))), Box::new(Mem(b, AtomicU64::new(0)))]);
        let path = std::env::temp_dir().join(format!("straw-shard-cache-{}", std::process::id()));
        let path = path.to_str().unwrap().to_string();
        let c = Cached::open(Box::new(sh), &path, None).unwrap();
        // a 64 KiB chunk (65536..131072) straddles the shard edge at 100000
        assert_eq!(c.read(99_000, 3_000).unwrap(), all[99_000..102_000]);
        assert_eq!(c.read(0, 169_999).unwrap(), all[..169_999]); // a read across the whole span works through the cache
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{path}.map"));
    }

    #[test]
    fn squeeze_serves_a_q4_0_view_of_q8_0_tensors_for_any_byte_range() {
        use crate::quant::{dequant_row, q8_0_to_q4_0};
        // two Q8_0 "tensors" of 64 and 96 blocks after 100 bytes of header
        let nb = [64usize, 96];
        let mut real = vec![7u8; 100];
        let mut starts = vec![];
        for &n in &nb {
            starts.push(real.len() as u64);
            for b in 0..n {
                real.extend(0x2C00u16.to_le_bytes());
                real.extend((0..32).map(|i| (((b * 5 + i * 3) % 61) as i32 - 30) as i8 as u8));
            }
        }
        let size = real.len() as u64;
        let maps = vec![SqMap { virt: size, real: starts[0], blocks: 64 }, SqMap { virt: size + 64 * 18, real: starts[1], blocks: 96 }];
        let mut want = real.clone();
        for (m, &n) in maps.iter().zip(&nb) {
            for b in 0..n {
                let mut q4 = [0u8; 18];
                q8_0_to_q4_0(&real[(m.real as usize + b * 34)..][..34], &mut q4);
                want.extend(q4);
            }
        }
        let sq = Squeeze::new(Box::new(Mem(real, AtomicU64::new(0))), maps);
        assert_eq!(sq.size(), want.len() as u64);
        // ranges inside the header, across the real/virtual edge, inside one tensor, across both tensors
        for (o, l) in [(10usize, 50usize), (size as usize - 20, 70), (size as usize + 5, 300), (size as usize + 1000, 700), (size as usize, want.len() - size as usize)] {
            assert_eq!(sq.read(o as u64, l).unwrap(), want[o..o + l], "range {o}+{l}");
        }
        let mut y = [0f32; 32];
        dequant_row(2, &want[size as usize..size as usize + 18], &mut y);
        assert!(y.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn shard_names_expand_siblings() {
        let n = shard_names("https://h/x/Model-Q2_K-00001-of-00003.gguf");
        assert_eq!(n, ["https://h/x/Model-Q2_K-00001-of-00003.gguf", "https://h/x/Model-Q2_K-00002-of-00003.gguf", "https://h/x/Model-Q2_K-00003-of-00003.gguf"]);
        assert_eq!(shard_names("/tmp/plain.gguf"), ["/tmp/plain.gguf"]);
        assert_eq!(shard_names("a-of-b.gguf"), ["a-of-b.gguf"]);
    }

    #[test]
    fn parses_header_and_tensor_table() {
        let m = Mem(tiny(), AtomicU64::new(0));
        let g = Gguf::open(&m, true).unwrap();
        assert_eq!(g.num("a.count").unwrap(), 7.0);
        assert_eq!(g.strs("a.names").unwrap(), ["x", "yz"]);
        let t = g.t("w").unwrap();
        assert_eq!((t.n(), t.rows(), t.row_bytes()), (4, 3, 16));
        let raw = m.read(t.off, 48).unwrap();
        assert_eq!(f32::from_le_bytes(raw[44..48].try_into().unwrap()), 11.0);
        assert!(Gguf::open(&Mem(b"nope".to_vec(), AtomicU64::new(0)), true).is_err());
    }

    #[test]
    fn pipe_delivers_chunks_in_order_whatever_the_depth() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i * 7 % 256) as u8).collect();
        let m = Mem(data.clone(), AtomicU64::new(0));
        for depth in [1, 3, 8] {
            let jobs = vec![
                Job { name: "a".into(), off: 0, rows: 10, row_bytes: 100 },
                Job { name: "b".into(), off: 1000, rows: 7, row_bytes: 64 },
            ];
            std::thread::scope(|sc| {
                let mut p = Pipe::new(sc, &m, jobs, 250, depth);
                let (mut a, mut b) = (vec![], vec![]);
                p.each("a", |r0, n, d| {
                    assert_eq!(r0 * 100, a.len());
                    assert_eq!(d.len(), n * 100);
                    a.extend_from_slice(d)
                })
                .unwrap();
                p.each("b", |_, _, d| b.extend_from_slice(d)).unwrap();
                assert_eq!(a, data[..1000]);
                assert_eq!(b, data[1000..1448]);
            });
        }
    }

    #[test]
    fn cache_reads_each_range_from_origin_once() {
        let data: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!("straw-test-{}", std::process::id()));
        let path = path.to_str().unwrap().to_string();
        let origin = Mem(data.clone(), AtomicU64::new(0));
        let c = Cached::open(Box::new(origin), &path, None).unwrap();
        assert_eq!(c.read(70_000, 5_000).unwrap(), data[70_000..75_000]);
        let first = c.fetched();
        assert_eq!(c.read(70_500, 4_000).unwrap(), data[70_500..74_500]);
        assert_eq!(c.fetched(), first, "second read must be served from disk");
        assert_eq!(c.read(299_000, 1_000).unwrap(), data[299_000..300_000]); // clamped last chunk
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(format!("{path}.map"));
    }
}
