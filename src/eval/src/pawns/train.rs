//! Fit symmetric gradient-boosted trees on search scores in engine units.
//! Select splits on a rotating sample, then fit leaf values on every row.
use super::*;
use crate::{Sample, TrainingLoss, total_error};

#[derive(Default, Clone, Copy)]
struct Bin {
    count: i32,
    sum: i32,
}
impl Bin {
    fn gain(self) -> f64 {
        f64::from(self.sum).powi(2) / f64::from(self.count + 5)
    }
}

// At each level choose one feature and threshold for all nodes. The gain
// sums the reduction in squared residuals across the resulting leaves.
fn split(
    rows: &[(Features, i32)],
    scores: &[i32],
    indices: &[usize],
    nodes: usize,
    round: usize,
) -> (u8, i8) {
    const HISTOGRAM: usize = 33;
    let mut hist = vec![[Bin::default(); HISTOGRAM]; nodes * N];
    let mut totals = vec![Bin::default(); nodes];
    let step = (rows.len() / 16000).max(1);
    for i in (round % step..rows.len()).step_by(step) {
        let (x, y) = &rows[i];
        let node = indices[i];
        let r = y - scores[i];
        totals[node].count += 1;
        totals[node].sum += r;
        for (bins, &v) in hist[node * N..][..N].iter_mut().zip(x) {
            let bin = &mut bins[(v.clamp(-16, 16) + 16) as usize];
            bin.count += 1;
            bin.sum += r;
        }
    }
    let mut gain = [[0.; HISTOGRAM]; N];
    for (node, total) in totals.into_iter().enumerate() {
        for (f, bins) in hist[node * N..][..N].iter().enumerate() {
            let mut left = Bin::default();
            for (j, bin) in bins.iter().enumerate() {
                left.count += bin.count;
                left.sum += bin.sum;
                let right = Bin {
                    count: total.count - left.count,
                    sum: total.sum - left.sum,
                };
                gain[f][j] += left.gain() + right.gain();
            }
        }
    }
    let mut best = 0.;
    let mut result = (0, 0);
    for (f, g) in gain.iter().enumerate() {
        for (j, &v) in g[..HISTOGRAM - 1].iter().enumerate() {
            if v > best {
                best = v;
                result = (f as u8, j as i8 - 16);
            }
        }
    }
    result
}

impl Pawns {
    pub(super) fn fit(&mut self, samples: &[Sample], limit: i32) -> TrainingLoss {
        let before = total_error(self, samples, limit);
        let rows: Vec<_> = samples
            .iter()
            .map(|s| {
                (
                    features(&s.board, s.white_to_move),
                    (f64::from(s.search_cp.clamp(-limit, limit)) * s.units_per_pawn / 100.).round()
                        as i32,
                )
            })
            .collect();
        let mut candidate = self.clone();
        let mut scores = vec![0; rows.len()];
        let mut indices = vec![0; rows.len()];
        for (round, tree) in candidate.trees.iter_mut().enumerate() {
            indices.fill(0);
            for (depth, test) in tree.splits.iter_mut().enumerate() {
                *test = split(&rows, &scores, &indices, 1 << depth, round);
                let (f, cut) = *test;
                for ((x, _), i) in rows.iter().zip(&mut indices) {
                    *i = *i * 2 + usize::from(x[f as usize] > cut);
                }
            }
            let mut count = [0; LEAVES];
            let mut sums = [0i64; LEAVES];
            for (((_, y), &score), &i) in rows.iter().zip(&scores).zip(&indices) {
                count[i] += 1;
                sums[i] += i64::from(y - score);
            }
            for i in 0..LEAVES {
                tree.values[i] = (0.28 * sums[i] as f64 / (count[i] + 8) as f64).round() as i16;
            }
            for (score, &i) in scores.iter_mut().zip(&indices) {
                *score += i32::from(tree.values[i]);
            }
        }
        // Map each magnitude to the median target for clipped absolute error.
        // Sparse bins inherit the last estimate to keep the curve monotone.
        let mut bins = vec![Vec::new(); BINS];
        for ((_, y), score) in rows.into_iter().zip(scores) {
            bins[score_bin(score)].push(y * score.signum());
        }
        let mut last = 0;
        for (v, bin) in candidate.curve.iter_mut().zip(bins.iter_mut()) {
            let mid = bin.len() / 2;
            if mid >= 10 {
                last = last.max(*bin.select_nth_unstable(mid).1 as i16);
            }
            *v = last;
        }
        let after = total_error(&candidate, samples, limit);
        if after < before {
            *self = candidate;
        }
        TrainingLoss {
            before,
            after: before.min(after),
        }
    }
}
