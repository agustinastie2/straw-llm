//! Next-token sampling: greedy, or temperature + top-k + top-p over the logits.

/// xorshift64 step; returns a uniform float in `[0, 1)`.
fn next(rng: &mut u64) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (*rng >> 11) as f32 / (1u64 << 53) as f32
}

/// Pick a token. `temp <= 0` is greedy. Otherwise keep the `topk` best logits, then the smallest prefix of
/// them whose probability mass reaches `top_p` (1.0 = all of them), and draw from that.
pub fn sample(lg: &[f32], temp: f32, topk: usize, top_p: f32, rng: &mut u64) -> u32 {
    if temp <= 0.0 {
        return lg.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
    }
    let mut idx: Vec<usize> = (0..lg.len()).collect();
    let k = topk.clamp(1, lg.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| lg[b].total_cmp(&lg[a]));
    idx.truncate(k);
    if top_p < 1.0 {
        idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]));
    }
    let m = idx.iter().fold(f32::MIN, |m, &i| m.max(lg[i]));
    let mut w: Vec<f32> = idx.iter().map(|&i| ((lg[i] - m) / temp).exp()).collect();
    if top_p < 1.0 {
        let total: f32 = w.iter().sum();
        let (mut acc, mut keep) = (0.0, w.len());
        for (j, x) in w.iter().enumerate() {
            acc += x / total;
            if acc >= top_p {
                keep = j + 1;
                break;
            }
        }
        w.truncate(keep.max(1));
    }
    let mut r = next(rng) * w.iter().sum::<f32>();
    for (i, w) in idx.iter().zip(&w) {
        r -= w;
        if r <= 0.0 {
            return *i as u32;
        }
    }
    idx[w.len() - 1] as u32
}

/// A request-supplied seed becomes a non-zero xorshift state.
pub fn seed_state(seed: u64) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03 | 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_the_largest_and_ignores_the_rng() {
        let mut rng = 1;
        assert_eq!(sample(&[0.1, 3.0, -1.0, 2.9], 0.0, 64, 1.0, &mut rng), 1);
        assert_eq!(rng, 1);
    }

    #[test]
    fn top_k_and_top_p_restrict_the_draw() {
        let lg = [5.0, 4.9, 4.8, -9.0, -9.0, -9.0];
        for s in 0..200u64 {
            let mut r = seed_state(s);
            assert!(sample(&lg, 1.0, 3, 1.0, &mut r) < 3, "top-k 3 never leaves the first three");
            let mut r = seed_state(s);
            assert!(sample(&lg, 1.0, 64, 0.05, &mut r) == 0, "a tiny top-p keeps only the best token");
        }
        // with top-p = 1 the three good tokens all show up
        let seen: std::collections::HashSet<u32> = (0..200u64).map(|s| sample(&lg, 1.0, 64, 1.0, &mut seed_state(s))).collect();
        assert!(seen.contains(&0) && seen.contains(&1) && seen.contains(&2));
    }

    #[test]
    fn same_seed_same_tokens() {
        let lg: Vec<f32> = (0..100).map(|i| (i % 7) as f32 * 0.3).collect();
        let run = |s| {
            let mut r = seed_state(s);
            (0..20).map(|_| sample(&lg, 0.8, 40, 0.9, &mut r)).collect::<Vec<_>>()
        };
        assert_eq!(run(42), run(42));
        assert_ne!(run(42), run(43));
    }
}
