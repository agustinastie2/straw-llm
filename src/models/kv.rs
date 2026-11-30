//! KV stores: per-layer attention caches (rows of K and V addressed by absolute position) held in
//! RAM or in a file, as f32, f16 or Q8. All three storage types share one row codec, so RAM and disk
//! stores return bit-identical values for the same type.
use super::Opts;
use crate::gguf::R;
use crate::quant::{f16, f16_slice_to_f32, to_f16, to_f16_sat};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Mutex;

/// How cached K/V rows are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvType {
    /// Exact, 4 bytes per value.
    F32,
    /// IEEE half, 2 bytes per value (relative error about 5e-4). The default.
    #[default]
    F16,
    /// Blocks of 32 values as an f16 scale plus i8 (about 1.06 bytes per value). Lossy.
    Q8,
}

impl KvType {
    pub fn parse(s: &str) -> Option<KvType> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "float" => Some(KvType::F32),
            "f16" | "half" => Some(KvType::F16),
            "q8" | "q8_0" => Some(KvType::Q8),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvType::F32 => "f32",
            KvType::F16 => "f16",
            KvType::Q8 => "q8",
        }
    }

    /// Bytes one row of `d` values takes.
    pub fn row_bytes(self, d: usize) -> usize {
        match self {
            KvType::F32 => d * 4,
            KvType::F16 => d * 2,
            KvType::Q8 => d + 2 * d.div_ceil(32),
        }
    }

    /// Append the encoding of `x` to `out`.
    pub fn encode(self, x: &[f32], out: &mut Vec<u8>) {
        match self {
            KvType::F32 => x.iter().for_each(|v| out.extend(v.to_le_bytes())),
            KvType::F16 => x.iter().for_each(|&v| out.extend(to_f16_sat(v).to_le_bytes())),
            KvType::Q8 => {
                for blk in x.chunks(32) {
                    let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                    // quantise with the scale as it will be stored (rounded to half)
                    let sh = to_f16((amax / 127.0).min(65504.0));
                    let d = f16(sh);
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    out.extend(sh.to_le_bytes());
                    out.extend(blk.iter().map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8 as u8));
                }
            }
        }
    }

    /// Append the `d` values encoded in `b` (exactly `row_bytes(d)` bytes) to `out`.
    pub fn decode(self, b: &[u8], d: usize, out: &mut Vec<f32>) {
        match self {
            KvType::F32 => out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
            KvType::F16 => f16_slice_to_f32(b, out),
            KvType::Q8 => {
                let mut at = 0;
                let mut left = d;
                while left > 0 {
                    let n = left.min(32);
                    let s = f16(u16::from_le_bytes([b[at], b[at + 1]]));
                    out.extend(b[at + 2..at + 2 + n].iter().map(|&q| q as i8 as f32 * s));
                    at += 2 + n;
                    left -= n;
                }
            }
        }
    }
}

/// Per-layer attention cache: rows of (K, V) addressed by absolute position. RAM or disk.
pub trait KvStore: Send + Sync {
    /// Absolute position of the first stored row, and how many rows are stored.
    fn base(&self) -> usize;
    fn len(&self) -> usize;
    fn push(&mut self, k: &[f32], v: &[f32]) -> R<()>;
    /// Rows `[pos, pos + n)` appended to `k` / `v`.
    fn read(&self, pos: usize, n: usize, k: &mut Vec<f32>, v: &mut Vec<f32>) -> R<()>;
    /// Forget rows before absolute position `keep_from`.
    fn trim(&mut self, keep_from: usize) -> R<()>;
    /// Forget everything and start again at absolute position 0.
    fn clear(&mut self) -> R<()>;
}

pub fn kv_store(o: &Opts, name: &str, kd: usize, vd: usize) -> R<Box<dyn KvStore>> {
    Ok(match &o.state {
        None => Box::new(RamKv::new(o.kv, kd, vd)),
        Some(dir) => Box::new(DiskKv::new(o.kv, &format!("{dir}/{name}.kv"), kd, vd)?),
    })
}

fn decode_rows(ty: KvType, b: &[u8], kd: usize, vd: usize, k: &mut Vec<f32>, v: &mut Vec<f32>) {
    let (kb, rb) = (ty.row_bytes(kd), ty.row_bytes(kd) + ty.row_bytes(vd));
    for row in b.chunks_exact(rb) {
        ty.decode(&row[..kb], kd, k);
        ty.decode(&row[kb..], vd, v);
    }
}

fn encode_row(ty: KvType, k: &[f32], v: &[f32], out: &mut Vec<u8>) {
    ty.encode(k, out);
    ty.encode(v, out);
}

pub struct RamKv {
    ty: KvType,
    kd: usize,
    vd: usize,
    rows: Vec<u8>, // `k bytes | v bytes` per row
    base: usize,
}

impl RamKv {
    pub fn new(ty: KvType, kd: usize, vd: usize) -> RamKv {
        RamKv { ty, kd, vd, rows: vec![], base: 0 }
    }
    fn rb(&self) -> usize {
        self.ty.row_bytes(self.kd) + self.ty.row_bytes(self.vd)
    }
}

impl KvStore for RamKv {
    fn base(&self) -> usize {
        self.base
    }
    fn len(&self) -> usize {
        self.rows.len() / self.rb().max(1)
    }
    fn push(&mut self, k: &[f32], v: &[f32]) -> R<()> {
        encode_row(self.ty, k, v, &mut self.rows);
        Ok(())
    }
    fn read(&self, pos: usize, n: usize, k: &mut Vec<f32>, v: &mut Vec<f32>) -> R<()> {
        let (r, rb) = (pos - self.base, self.rb());
        decode_rows(self.ty, &self.rows[r * rb..(r + n) * rb], self.kd, self.vd, k, v);
        Ok(())
    }
    fn trim(&mut self, keep_from: usize) -> R<()> {
        let drop = keep_from.saturating_sub(self.base).min(self.len());
        self.rows.drain(..drop * self.rb());
        self.base += drop;
        Ok(())
    }
    fn clear(&mut self) -> R<()> {
        self.rows.clear();
        self.base = 0;
        Ok(())
    }
}

/// Rows stored back to back in one file (`k` then `v` per row). Trimming only moves a cursor;
/// the file is rewritten once more than half of it is dead.
pub struct DiskKv {
    ty: KvType,
    path: String,
    f: Mutex<File>,
    kd: usize,
    vd: usize,
    base: usize,  // absolute position of the first live row
    pbase: usize, // absolute position of the first physical row
    rows: usize,  // physical rows
}

impl DiskKv {
    pub fn new(ty: KvType, path: &str, kd: usize, vd: usize) -> R<DiskKv> {
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d)?;
        }
        let f = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
        Ok(DiskKv { ty, path: path.into(), f: Mutex::new(f), kd, vd, base: 0, pbase: 0, rows: 0 })
    }
    fn rb(&self) -> usize {
        self.ty.row_bytes(self.kd) + self.ty.row_bytes(self.vd)
    }
}

impl KvStore for DiskKv {
    fn base(&self) -> usize {
        self.base
    }
    fn len(&self) -> usize {
        self.pbase + self.rows - self.base
    }
    fn push(&mut self, k: &[f32], v: &[f32]) -> R<()> {
        let mut b = Vec::with_capacity(self.rb());
        encode_row(self.ty, k, v, &mut b);
        let mut f = self.f.lock().unwrap();
        f.seek(SeekFrom::Start((self.rows * self.rb()) as u64))?;
        f.write_all(&b)?;
        self.rows += 1;
        Ok(())
    }
    fn read(&self, pos: usize, n: usize, k: &mut Vec<f32>, v: &mut Vec<f32>) -> R<()> {
        let mut b = vec![0u8; n * self.rb()];
        {
            let mut f = self.f.lock().unwrap();
            f.seek(SeekFrom::Start(((pos - self.pbase) * self.rb()) as u64))?;
            f.read_exact(&mut b)?;
        }
        decode_rows(self.ty, &b, self.kd, self.vd, k, v);
        Ok(())
    }
    fn trim(&mut self, keep_from: usize) -> R<()> {
        self.base = keep_from.clamp(self.base, self.pbase + self.rows);
        let dead = self.base - self.pbase;
        if dead > 1024 && dead * 2 > self.rows {
            let mut f = self.f.lock().unwrap();
            let mut live = vec![0u8; (self.rows - dead) * self.rb()];
            f.seek(SeekFrom::Start((dead * self.rb()) as u64))?;
            f.read_exact(&mut live)?;
            f.set_len(0)?;
            f.seek(SeekFrom::Start(0))?;
            f.write_all(&live)?;
            self.rows -= dead;
            self.pbase = self.base;
        }
        Ok(())
    }
    fn clear(&mut self) -> R<()> {
        self.f.lock().unwrap().set_len(0)?;
        (self.base, self.pbase, self.rows) = (0, 0, 0);
        Ok(())
    }
}

impl Drop for DiskKv {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(n: usize, seed: u32) -> Vec<f32> {
        (0..n).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 1000) as f32 / 500.0 - 1.0).collect()
    }

    #[test]
    fn codecs_round_trip_within_their_precision() {
        for d in [1usize, 5, 32, 33, 64, 100] {
            let x: Vec<f32> = fill(d, 3).iter().map(|v| v * 7.0).collect();
            for (ty, tol) in [(KvType::F32, 0.0), (KvType::F16, 1e-3), (KvType::Q8, 1.0 / 127.0 / 2.0 + 1e-3)] {
                let mut b = vec![];
                ty.encode(&x, &mut b);
                assert_eq!(b.len(), ty.row_bytes(d), "{ty:?} d={d}");
                let mut y = vec![];
                ty.decode(&b, d, &mut y);
                assert_eq!(y.len(), d);
                for blk in 0..d.div_ceil(32) {
                    let r = blk * 32..((blk + 1) * 32).min(d);
                    // f16 is relative, q8 is relative to the block's largest value
                    let amax = x[r.clone()].iter().fold(0f32, |m, v| m.max(v.abs()));
                    for i in r {
                        let bound = if ty == KvType::F16 { x[i].abs() * tol + 1e-6 } else { amax * tol };
                        assert!((x[i] - y[i]).abs() <= bound, "{ty:?} d={d} i={i}: {} vs {}", x[i], y[i]);
                    }
                }
            }
        }
    }

    #[test]
    fn f16_saturates_and_q8_survives_zeros_and_huge_values() {
        let mut b = vec![];
        KvType::F16.encode(&[1e9, -1e9, 0.0], &mut b);
        let mut y = vec![];
        KvType::F16.decode(&b, 3, &mut y);
        assert_eq!(y, vec![65504.0, -65504.0, 0.0]);
        let (mut b, mut y) = (vec![], vec![]);
        KvType::Q8.encode(&[0.0; 40], &mut b);
        KvType::Q8.decode(&b, 40, &mut y);
        assert!(y.iter().all(|v| *v == 0.0));
        let (mut b, mut y) = (vec![], vec![]);
        KvType::Q8.encode(&[60000.0, -60000.0], &mut b);
        KvType::Q8.decode(&b, 2, &mut y);
        assert!(y.iter().all(|v| v.is_finite()) && (y[0] - 60000.0).abs() < 500.0);
    }

    #[test]
    fn ram_and_disk_agree_trim_and_clear_work_for_every_type() {
        let dir = std::env::temp_dir().join(format!("straw-kvt-{}", std::process::id()));
        for ty in [KvType::F32, KvType::F16, KvType::Q8] {
            let path = format!("{}/{}.kv", dir.to_str().unwrap(), ty.name());
            let (mut ram, mut disk) = (RamKv::new(ty, 40, 7), DiskKv::new(ty, &path, 40, 7).unwrap());
            for i in 0..3000u32 {
                let (k, v) = (fill(40, i), fill(7, i + 1));
                ram.push(&k, &v).unwrap();
                disk.push(&k, &v).unwrap();
            }
            for s in [&mut ram as &mut dyn KvStore, &mut disk] {
                s.trim(2500).unwrap(); // > 1024 dead and more than half: the disk store compacts
                assert_eq!((s.base(), s.len()), (2500, 500));
            }
            let (mut k1, mut v1, mut k2, mut v2) = (vec![], vec![], vec![], vec![]);
            ram.read(2490 + 10, 490, &mut k1, &mut v1).unwrap();
            disk.read(2490 + 10, 490, &mut k2, &mut v2).unwrap();
            assert_eq!((&k1, &v1), (&k2, &v2), "{ty:?}: ram and disk must be bit-identical");
            let (mut k, mut v) = (vec![], vec![]);
            ram.read(2999, 1, &mut k, &mut v).unwrap();
            let want = fill(40, 2999);
            let tol = match ty {
                KvType::F32 => 0.0,
                KvType::F16 => 1e-3,
                KvType::Q8 => 1e-2,
            };
            assert!(k.iter().zip(&want).all(|(a, b)| (a - b).abs() <= tol + b.abs() * tol), "{ty:?}");
            for s in [&mut ram as &mut dyn KvStore, &mut disk] {
                s.clear().unwrap();
                assert_eq!((s.base(), s.len()), (0, 0));
                s.push(&fill(40, 1), &fill(7, 2)).unwrap();
                assert_eq!(s.len(), 1);
            }
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
