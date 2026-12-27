//! The only numeric kernels: integer dots of 4- and 5-bit weights against Q8 activations (Q4_0,
//! Q8_0, Q4_K, Q5_K, IQ4_NL, MXFP4), Q2_K, Q6_K and F16/BF16/F32 dots, all row-parallel.
use crate::gguf::row_bytes;

/// f32 -> IEEE half bits (round to nearest even; overflow saturates to infinity).
pub fn to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let (sign, e, m) = (((b >> 16) & 0x8000) as u16, ((b >> 23) & 0xFF) as i32 - 127, b & 0x7F_FFFF);
    if e > 15 {
        return sign | 0x7C00 | if e == 128 && m != 0 { 0x200 } else { 0 };
    }
    if e < -24 {
        return sign;
    }
    if e < -14 {
        let full = m | 0x80_0000;
        let shift = (-14 - e + 13) as u32;
        let half = (full >> shift) as u16;
        let rem = full & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        return sign | half + (rem > mid || (rem == mid && half & 1 == 1)) as u16;
    }
    let half = (((e + 15) as u32) << 10 | (m >> 13)) as u16;
    let rem = m & 0x1FFF;
    sign | half + (rem > 0x1000 || (rem == 0x1000 && half & 1 == 1)) as u16
}

/// Requantize one Q8_0 block (34 bytes) into a Q4_0 block (18 bytes) like ggml's reference quantizer.
pub fn q8_0_to_q4_0(src: &[u8], dst: &mut [u8]) {
    let d8 = f16(u16::from_le_bytes([src[0], src[1]]));
    let x: Vec<f32> = src[2..34].iter().map(|&q| q as i8 as f32 * d8).collect();
    let (mut amax, mut maxv) = (0f32, 0f32);
    for &v in &x {
        if v.abs() > amax {
            amax = v.abs();
            maxv = v;
        }
    }
    let d = maxv / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    dst[..2].copy_from_slice(&to_f16(d).to_le_bytes());
    for j in 0..16 {
        let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
        dst[2 + j] = q(x[j]) | (q(x[j + 16]) << 4);
    }
}

pub fn f16(h: u16) -> f32 {
    let (s, e, m) = (if h >> 15 == 1 { -1.0 } else { 1.0 }, (h >> 10) & 31, (h & 1023) as u32);
    match e {
        0 => s * m as f32 * (-24f32).exp2(),
        31 => s * if m == 0 { f32::INFINITY } else { f32::NAN },
        _ => f32::from_bits(((h as u32 & 0x8000) << 16) | ((e as u32 + 112) << 23) | (m << 13)),
    }
}

/// Branchless half -> f32 (bit-exact with [`f16`] for every input, NaN payloads aside). Written without
/// `match` so that decoding a slice vectorises; the multiply by 2^112 also normalises subnormals.
#[inline(always)]
pub fn f16_fast(h: u16) -> f32 {
    let h = h as u32;
    let mut o = f32::from_bits((h & 0x7FFF) << 13) * f32::from_bits(0x7780_0000);
    if h & 0x7C00 == 0x7C00 {
        o = f32::from_bits(0x7F80_0000 | ((h & 0x3FF) << 13)); // inf / NaN
    }
    f32::from_bits(o.to_bits() | ((h & 0x8000) << 16))
}

/// Append `src.len() / 2` little-endian halves, widened to f32, to `out`.
pub fn f16_slice_to_f32(src: &[u8], out: &mut Vec<f32>) {
    out.extend(src.chunks_exact(2).map(|b| f16_fast(u16::from_le_bytes([b[0], b[1]]))));
}

/// f32 -> half bits, clamped to the finite range so a cached value can never become infinity.
pub fn to_f16_sat(x: f32) -> u16 {
    to_f16(x.clamp(-65504.0, 65504.0))
}

/// A batch of `b` activation vectors of length `n`: f32 plus a Q8_0 copy (block scale + i8).
pub struct Acts {
    pub n: usize,
    pub b: usize,
    pub f: Vec<f32>,
    q: Vec<i8>,
    s: Vec<f32>,
}

impl Acts {
    pub fn new(f: Vec<f32>, n: usize, b: usize) -> Acts {
        assert!(n % 32 == 0 && f.len() == n * b);
        let mut q = vec![0i8; f.len()];
        let mut s = vec![0f32; f.len() / 32];
        for (i, blk) in f.chunks_exact(32).enumerate() {
            let d = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            s[i] = d;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            for (o, v) in q[i * 32..i * 32 + 32].iter_mut().zip(blk) {
                *o = (v * inv).round() as i8;
            }
        }
        Acts { n, b, f, q, s }
    }
}

fn dot_q4_0(row: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut acc = 0f32;
    for (i, b) in row.chunks_exact(18).enumerate() {
        let (lo, hi) = xq[i * 32..i * 32 + 32].split_at(16);
        let mut s = 0i32;
        for j in 0..16 {
            let q = b[2 + j];
            s += ((q & 15) as i32 - 8) * lo[j] as i32 + ((q >> 4) as i32 - 8) * hi[j] as i32;
        }
        acc += f16(u16::from_le_bytes([b[0], b[1]])) * xs[i] * s as f32;
    }
    acc
}

/// One 256-weight Q4_K (144 bytes) or Q5_K (176 bytes) super-block as eight groups of 32 weights:
/// calls `f(group, scale, min, quants)`, each weight being `scale * q - min`.
#[inline(always)]
fn qk_groups(b: &[u8], five: bool, mut f: impl FnMut(usize, f32, f32, &[u8; 32])) {
    let (d, dmin) = (le16(b), le16(&b[2..]));
    let sc = &b[4..16]; // eight 6-bit scales and eight 6-bit mins
    let (high, low) = b[16..].split_at(if five { 32 } else { 0 });
    for g in 0..8 {
        let (s, m) = match g {
            0..4 => (sc[g] & 63, sc[g + 4] & 63),
            _ => ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4), (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4)),
        };
        // groups 2j and 2j+1 are the low and high nibbles of the same 32 bytes
        let mut q = [0u8; 32];
        q.iter_mut().zip(&low[g / 2 * 32..]).for_each(|(q, &v)| *q = (v >> (g % 2 * 4)) & 15);
        if five {
            q.iter_mut().zip(high).for_each(|(q, &h)| *q |= ((h >> g) & 1) << 4);
        }
        f(g, d * s as f32, dmin * m as f32, &q);
    }
}

/// Q4_K / Q5_K against Q8 activations: a group has one scale and min and lines up with one
/// activation block, so `dot = x_scale * (scale * sum(q x) - min * sum(x))`.
fn dot_qk(row: &[u8], five: bool, xs: &[f32], xq: &[i8]) -> f32 {
    let mut acc = 0f32;
    for (i, b) in row.chunks_exact(if five { 176 } else { 144 }).enumerate() {
        qk_groups(b, five, |g, scale, min, q| {
            let at = i * 8 + g;
            let (mut qx, mut x) = (0i32, 0i32);
            for (&q, &v) in q.iter().zip(&xq[at * 32..at * 32 + 32]) {
                qx += q as i32 * v as i32;
                x += v as i32;
            }
            acc += xs[at] * (scale * qx as f32 - min * x as f32);
        });
    }
    acc
}

/// Dequantize one 256-element Q6_K super-block.
pub fn q6k_block(blk: &[u8], y: &mut [f32]) {
    let (ql, rest) = blk.split_at(128);
    let (qh, rest) = rest.split_at(64);
    let (sc, d) = rest.split_at(16);
    let d = f16(u16::from_le_bytes([d[0], d[1]]));
    for h in 0..2 {
        let (ql, qh, sc, y) = (&ql[h * 64..], &qh[h * 32..], &sc[h * 8..], &mut y[h * 128..]);
        for l in 0..32 {
            let is = l / 16;
            let q = |lo: u8, hi: u8| ((lo | (hi << 4)) as i32 - 32) as f32;
            y[l] = d * (sc[is] as i8 as f32) * q(ql[l] & 15, qh[l] & 3);
            y[l + 32] = d * (sc[is + 2] as i8 as f32) * q(ql[l + 32] & 15, (qh[l] >> 2) & 3);
            y[l + 64] = d * (sc[is + 4] as i8 as f32) * q(ql[l] >> 4, (qh[l] >> 4) & 3);
            y[l + 96] = d * (sc[is + 6] as i8 as f32) * q(ql[l + 32] >> 4, qh[l] >> 6);
        }
    }
}

pub fn dequant_q6k(row: &[u8], out: &mut [f32]) {
    for (b, y) in row.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        q6k_block(b, y);
    }
}

fn dot_q6k(row: &[u8], x: &[f32]) -> f32 {
    let mut y = [0f32; 256];
    let mut acc = 0f32;
    for (b, x) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
        q6k_block(b, &mut y);
        acc += y.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    }
    acc
}


const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// E8M0 block scale of MXFP4, already halved (the FP4 table holds doubled values).
fn e8m0_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { (e as u32 - 1) << 23 })
}

fn le16(b: &[u8]) -> f32 {
    f16(u16::from_le_bytes([b[0], b[1]]))
}

fn dot_q8_0(row: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut acc = 0f32;
    for (i, b) in row.chunks_exact(34).enumerate() {
        let s: i32 = b[2..].iter().zip(&xq[i * 32..i * 32 + 32]).map(|(&w, &x)| w as i8 as i32 * x as i32).sum();
        acc += le16(b) * xs[i] * s as f32;
    }
    acc
}

/// 4-bit codebook formats with 32-element blocks: (header bytes, scale of block, lookup table).
fn dot_lut4(row: &[u8], blk: usize, scale: impl Fn(&[u8]) -> f32, lut: &[i8; 16], xs: &[f32], xq: &[i8]) -> f32 {
    let mut acc = 0f32;
    for (i, b) in row.chunks_exact(blk).enumerate() {
        let (lo, hi) = xq[i * 32..i * 32 + 32].split_at(16);
        let mut s = 0i32;
        for j in 0..16 {
            let q = b[blk - 16 + j];
            s += lut[(q & 15) as usize] as i32 * lo[j] as i32 + lut[(q >> 4) as usize] as i32 * hi[j] as i32;
        }
        acc += scale(b) * xs[i] * s as f32;
    }
    acc
}

/// Dequantize one 256-element Q2_K super-block.
pub fn q2k_block(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (le16(&b[80..]), le16(&b[82..]));
    let (sc, qs) = (&b[..16], &b[16..80]);
    let mut o = 0;
    for n in 0..2 {
        let q = &qs[n * 32..];
        for j in 0..4 {
            for half in 0..2 {
                let s = sc[n * 8 + j * 2 + half];
                let (dl, ml) = (d * (s & 15) as f32, dmin * (s >> 4) as f32);
                for l in 0..16 {
                    y[o] = dl * ((q[l + 16 * half] >> (2 * j)) & 3) as f32 - ml;
                    o += 1;
                }
            }
        }
    }
}

fn dot_q2k(row: &[u8], x: &[f32]) -> f32 {
    let mut y = [0f32; 256];
    let mut acc = 0f32;
    for (b, x) in row.chunks_exact(84).zip(x.chunks_exact(256)) {
        q2k_block(b, &mut y);
        acc += y.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    }
    acc
}

/// Dequantize one row of any supported type into f32.
pub fn dequant_row(ty: u32, row: &[u8], out: &mut [f32]) {
    match ty {
        0 => row.chunks_exact(4).zip(out).for_each(|(b, o)| *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        1 => row.chunks_exact(2).zip(out).for_each(|(b, o)| *o = le16(b)),
        30 => row.chunks_exact(2).zip(out).for_each(|(b, o)| *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)),
        2 => {
            for (b, y) in row.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = le16(b);
                for j in 0..16 {
                    y[j] = ((b[2 + j] & 15) as f32 - 8.0) * d;
                    y[j + 16] = ((b[2 + j] >> 4) as f32 - 8.0) * d;
                }
            }
        }
        8 => {
            for (b, y) in row.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                y.iter_mut().zip(&b[2..]).for_each(|(o, &q)| *o = le16(b) * q as i8 as f32);
            }
        }
        20 => {
            for (b, y) in row.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = le16(b);
                for j in 0..16 {
                    y[j] = d * IQ4NL[(b[2 + j] & 15) as usize] as f32;
                    y[j + 16] = d * IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        39 => {
            for (b, y) in row.chunks_exact(17).zip(out.chunks_exact_mut(32)) {
                let d = e8m0_half(b[0]);
                for j in 0..16 {
                    y[j] = d * FP4[(b[1 + j] & 15) as usize] as f32;
                    y[j + 16] = d * FP4[(b[1 + j] >> 4) as usize] as f32;
                }
            }
        }
        10 => row.chunks_exact(84).zip(out.chunks_exact_mut(256)).for_each(|(b, y)| q2k_block(b, y)),
        12 | 13 => {
            for (b, y) in row.chunks_exact(crate::gguf::block(ty).1).zip(out.chunks_exact_mut(256)) {
                qk_groups(b, ty == 13, |g, scale, min, q| {
                    y[g * 32..g * 32 + 32].iter_mut().zip(q).for_each(|(o, &q)| *o = scale * q as f32 - min);
                });
            }
        }
        14 => dequant_q6k(row, out),
        _ => panic!("unsupported type {ty}"),
    }
}

fn dot(ty: u32, row: &[u8], a: &Acts, b: usize) -> f32 {
    let n = a.n;
    match ty {
        2 => dot_q4_0(row, &a.s[b * n / 32..(b + 1) * n / 32], &a.q[b * n..(b + 1) * n]),
        8 => dot_q8_0(row, &a.s[b * n / 32..(b + 1) * n / 32], &a.q[b * n..(b + 1) * n]),
        20 => dot_lut4(row, 18, le16, &IQ4NL, &a.s[b * n / 32..(b + 1) * n / 32], &a.q[b * n..(b + 1) * n]),
        39 => dot_lut4(row, 17, |b| e8m0_half(b[0]), &FP4, &a.s[b * n / 32..(b + 1) * n / 32], &a.q[b * n..(b + 1) * n]),
        10 => dot_q2k(row, &a.f[b * n..(b + 1) * n]),
        12 | 13 => dot_qk(row, ty == 13, &a.s[b * n / 32..(b + 1) * n / 32], &a.q[b * n..(b + 1) * n]),
        30 => row.chunks_exact(2).zip(&a.f[b * n..]).map(|(w, x)| f32::from_bits((u16::from_le_bytes([w[0], w[1]]) as u32) << 16) * x).sum(),
        14 => dot_q6k(row, &a.f[b * n..(b + 1) * n]),
        1 => row.chunks_exact(2).zip(&a.f[b * n..]).map(|(w, x)| f16(u16::from_le_bytes([w[0], w[1]])) * x).sum(),
        0 => row.chunks_exact(4).zip(&a.f[b * n..]).map(|(w, x)| f32::from_le_bytes([w[0], w[1], w[2], w[3]]) * x).sum(),
        _ => panic!("unsupported type {ty}"),
    }
}

/// `out[b * stride + row0 + r] = dot(W[r], x[b])` for the `rows` weight rows in `data`.
pub fn matmul(ty: u32, data: &[u8], rows: usize, a: &Acts, threads: usize, out: &mut [f32], stride: usize, row0: usize) {
    let rb = row_bytes(ty, a.n);
    let work = |lo: usize, hi: usize| -> Vec<f32> {
        let mut o = Vec::with_capacity((hi - lo) * a.b);
        for r in lo..hi {
            let row = &data[r * rb..(r + 1) * rb];
            o.extend((0..a.b).map(|b| dot(ty, row, a, b)));
        }
        o
    };
    let per = rows.div_ceil(threads.max(1)).max(1);
    let parts: Vec<(usize, Vec<f32>)> = if threads <= 1 || rows < 2 * threads {
        vec![(0, work(0, rows))]
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..rows).step_by(per).map(|lo| (lo, s.spawn(move || work(lo, (lo + per).min(rows))))).collect();
            hs.into_iter().map(|(lo, h)| (lo, h.join().unwrap())).collect()
        })
    };
    for (lo, v) in parts {
        for (i, c) in v.chunks_exact(a.b).enumerate() {
            for (b, x) in c.iter().enumerate() {
                out[b * stride + row0 + lo + i] = *x;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_encode_roundtrips_and_requant_error_is_bounded() {
        for x in [0.0f32, 1.0, -2.5, 0.0625, 65504.0, 1e-5, -3.14159, 0.1] {
            assert!((f16(to_f16(x)) - x).abs() <= x.abs() * 1e-3 + 1e-7, "{x}");
        }
        // a Q8_0 block of a smooth ramp becomes a Q4_0 block with error <= half a 4-bit step
        let mut b8 = to_f16(0.05).to_le_bytes().to_vec();
        b8.extend((0..32).map(|i| ((i as i32 - 16) * 3) as i8 as u8));
        let mut b4 = [0u8; 18];
        q8_0_to_q4_0(&b8, &mut b4);
        let (mut want, mut got) = ([0f32; 32], [0f32; 32]);
        dequant_row(8, &b8, &mut want);
        dequant_row(2, &b4, &mut got);
        let step = f16(u16::from_le_bytes([b4[0], b4[1]])).abs();
        assert!(want.iter().zip(&got).all(|(w, g)| (w - g).abs() <= step * 0.51 + 1e-4), "{want:?} vs {got:?}");
    }

    #[test]
    fn f16_roundtrip() {
        assert_eq!(f16(0x3C00), 1.0);
        assert_eq!(f16(0xC000), -2.0);
        assert_eq!(f16(0x0001), 2f32.powi(-24));
        assert_eq!(f16(0x7BFF), 65504.0);
    }

    #[test]
    fn branchless_f16_matches_scalar_for_every_half() {
        for h in 0..=u16::MAX {
            let (a, b) = (f16(h), f16_fast(h));
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{h:#06x}: {a} vs {b}");
        }
        let bytes: Vec<u8> = [0x3C00u16, 0xC000, 0x0001].iter().flat_map(|h| h.to_le_bytes()).collect();
        let mut out = vec![];
        f16_slice_to_f32(&bytes, &mut out);
        assert_eq!(out, vec![1.0, -2.0, 2f32.powi(-24)]);
        assert_eq!(f16(to_f16_sat(1e9)), 65504.0);
        assert_eq!(f16(to_f16_sat(-1e9)), -65504.0);
    }

    #[test]
    fn q4_0_matches_dequant() {
        // one row of 64 weights = 2 blocks, scale 0.5 and 0.25
        let mut row = vec![];
        let mut w = vec![];
        for (blk, d) in [(0u8, 0x3800u16), (1, 0x3400)] {
            row.extend(d.to_le_bytes());
            let dv = f16(d);
            let q: Vec<u8> = (0..32).map(|j| ((j * 7 + blk as usize * 3) % 16) as u8).collect();
            for j in 0..16 {
                row.push(q[j] | (q[j + 16] << 4));
            }
            w.extend((0..32).map(|j| (q[j] as f32 - 8.0) * dv));
        }
        let x: Vec<f32> = (0..64).map(|i| ((i * 13 % 17) as f32 - 8.0) / 5.0).collect();
        let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let a = Acts::new(x, 64, 1);
        let mut out = [0f32; 1];
        matmul(2, &row, 1, &a, 1, &mut out, 1, 0);
        assert!((out[0] - want).abs() < 0.02 * want.abs().max(1.0), "{} vs {want}", out[0]);
    }

    #[test]
    fn q6k_dot_equals_dequant_dot() {
        let blk: Vec<u8> = (0..210).map(|i| (i * 37 % 251) as u8).collect();
        let mut blk = blk;
        blk[208..210].copy_from_slice(&0x2C00u16.to_le_bytes()); // d = 0.0625
        let mut y = vec![0f32; 256];
        dequant_q6k(&blk, &mut y);
        let x: Vec<f32> = (0..256).map(|i| (i % 7) as f32 - 3.0).collect();
        let want: f32 = y.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot_q6k(&blk, &x) - want).abs() < 1e-3 * want.abs().max(1.0));
        assert!(y.iter().all(|v| v.abs() < 0.0625 * 128.0 * 32.0 * 1.01));
    }

    /// Golden values come from gguf-py's reference dequantizers on the same bytes.
    fn golden(ty: u32, raw: &[u8], want: &[f32; 6], sum: f32) {
        let n = raw.len() / crate::gguf::block(ty).1 * crate::gguf::block(ty).0;
        let mut y = vec![0f32; n];
        dequant_row(ty, raw, &mut y);
        for (i, w) in [0, 1, 15, 16, 17, n - 1].iter().zip(want) {
            assert!((y[*i] - w).abs() < 1e-4 * w.abs().max(1.0), "type {ty} idx {i}: {} vs {w}", y[*i]);
        }
        assert!((y.iter().sum::<f32>() - sum).abs() < 1e-3 * sum.abs().max(1.0), "type {ty} sum");
        // the matmul kernels must agree with dequantize-then-dot
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 13) as f32 - 6.0) / 4.0).collect();
        let want: f32 = y.iter().zip(&x).map(|(a, b)| a * b).sum();
        let mut out = [0f32; 1];
        matmul(ty, raw, 1, &Acts::new(x, n, 1), 1, &mut out, 1, 0);
        assert!((out[0] - want).abs() < 0.03 * want.abs().max(2.0), "type {ty} dot {} vs {want}", out[0]);
    }

    #[test]
    fn new_formats_match_gguf_py() {
        let mut q2: Vec<u8> = (0..84).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        q2[80..82].copy_from_slice(&0x2C00u16.to_le_bytes());
        q2[82..84].copy_from_slice(&0x2800u16.to_le_bytes());
        golden(10, &q2, &[0.6875, 1.375, 1.375, -0.09375, -0.09375, -0.125], 111.5);
        let nib: Vec<u8> = (0..16).map(|i| ((i * 29 + 5) % 256) as u8).collect();
        let mx = [vec![123u8], nib.clone()].concat();
        golden(39, &mx, &[0.1875, 0.0625, 0.0, 0.0, 0.0625, -0.09375], 0.84375);
        let iq = [0x3000u16.to_le_bytes().to_vec(), nib].concat();
        golden(20, &iq, &[-4.375, -10.375, 0.125, -15.875, -10.375, 4.75], -55.625);
        let q8 = [0x2C00u16.to_le_bytes().to_vec(), (0..32).map(|i| ((i * 13) % 256) as u8).collect()].concat();
        golden(8, &q8, &[0.0, 0.8125, -3.8125, -3.0, -2.1875, -6.8125], 19.0);
        let q4 = [0x2C00u16.to_le_bytes().to_vec(), (0..16).map(|i| ((i * 13 + 3) % 256) as u8).collect()].concat();
        golden(2, &q4, &[-0.3125, -0.5, -0.125, -0.5, -0.4375, 0.25], -2.6875);
        for (ty, size, want, sum) in [
            (12, 144, [7.9375, 17.625, 17.625, 27.3125, 6.0, -1.125], 3395.75),
            (13, 176, [56.375, 4.0625, 4.0625, 44.75, 23.4375, -1.125], 7468.8125),
        ] {
            let mut k: Vec<u8> = (0..size).map(|i| ((i * 37 + 11) % 251) as u8).collect();
            k[..2].copy_from_slice(&0x2C00u16.to_le_bytes());
            k[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
            golden(ty, &k, &want, sum);
        }
        let bf: Vec<u8> = [0x3f80u16, 0xc020, 0x4049].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut y = [0f32; 3];
        dequant_row(30, &bf, &mut y);
        assert_eq!(y, [1.0, -2.5, 3.140625]);
    }

    #[test]
    fn threaded_equals_serial() {
        let rows = 40;
        let data: Vec<u8> = (0..rows * 64 * 4).map(|i| (i * 31 % 200) as u8).collect();
        let a = Acts::new((0..128).map(|i| (i % 9) as f32).collect(), 64, 2);
        let (mut o1, mut o2) = (vec![0f32; 2 * rows], vec![0f32; 2 * rows]);
        matmul(0, &data, rows, &a, 1, &mut o1, rows, 0);
        matmul(0, &data, rows, &a, 4, &mut o2, rows, 0);
        assert_eq!(o1, o2);
    }
}
