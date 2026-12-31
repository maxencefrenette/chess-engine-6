//! Fit symmetric gradient-boosted trees on search scores in engine units.
//! Select splits on a rotating sample, then fit leaf values on every row.
use super::*;
use crate::training::TreeConfig;

#[derive(Default, Clone, Copy)]
struct Bin {
    count: i32,
    sum: i32,
}
impl Bin {
    fn gain(self, regularization: u32) -> f64 {
        f64::from(self.sum).powi(2) / (f64::from(self.count) + f64::from(regularization))
    }
}

// At each level choose one feature and threshold for all nodes. The gain
// sums the reduction in squared residuals across the resulting leaves.
fn split<const N: usize>(
    rows: &[([i8; N], i32)],
    scores: &[i32],
    indices: &[usize],
    nodes: usize,
    round: usize,
    config: &TreeConfig,
) -> (u8, i8) {
    const HISTOGRAM: usize = 33;
    let mut hist = vec![[Bin::default(); HISTOGRAM]; nodes * N];
    let mut totals = vec![Bin::default(); nodes];
    let step = (rows.len() / config.split_sample).max(1);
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
                gain[f][j] += left.gain(config.split_regularization)
                    + right.gain(config.split_regularization);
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

impl<const N: usize, const TREES: usize> Ensemble<N, TREES> {
    pub(super) fn fit(
        &self,
        rows: Vec<([i8; N], i32)>,
        config: &TreeConfig,
        calibrate: impl Fn(&[i32]) -> i16,
    ) -> Self {
        // A warm start keeps the splits learned on the larger sample.
        // Fit a correction to each leaf against the full ensemble residual.
        let warm = self.trees.iter().any(|t| t.values != [0; LEAVES]);
        let mut candidate = self.clone();
        let mut scores = if warm {
            rows.iter().map(|(x, _)| self.raw(x)).collect()
        } else {
            vec![0; rows.len()]
        };
        let mut indices = vec![0; rows.len()];
        for (round, tree) in candidate.trees.iter_mut().enumerate() {
            if warm {
                for ((x, _), index) in rows.iter().zip(&mut indices) {
                    *index = tree.leaf(x);
                }
            } else {
                indices.fill(0);
                for (depth, test) in tree.splits.iter_mut().enumerate() {
                    *test = split(&rows, &scores, &indices, 1 << depth, round, config);
                    let (f, cut) = *test;
                    for ((x, _), i) in rows.iter().zip(&mut indices) {
                        *i = *i * 2 + usize::from(x[f as usize] > cut);
                    }
                }
            }
            let mut count = [0; LEAVES];
            let mut sums = [0i64; LEAVES];
            for (((_, y), &score), &i) in rows.iter().zip(&scores).zip(&indices) {
                count[i] += 1;
                sums[i] += i64::from(y - score);
            }
            for i in 0..LEAVES {
                let change = (config.learning_rate * sums[i] as f64
                    / (f64::from(count[i]) + f64::from(config.leaf_regularization)))
                .round() as i16;
                tree.values[i] = tree.values[i].saturating_add(change);
            }
            for (score, &i) in scores.iter_mut().zip(&indices) {
                *score += i32::from(tree.values[i]) - i32::from(self.trees[round].values[i]);
            }
        }
        // Sparse bins inherit the last estimate to keep the curve monotone.
        let mut bins = vec![Vec::new(); BINS];
        for ((_, y), score) in rows.into_iter().zip(scores) {
            bins[score_bin(score)].push(y * score.signum());
        }
        let mut last = 0;
        for (v, bin) in candidate.curve.iter_mut().zip(&bins) {
            if bin.len() >= config.min_bin_samples {
                last = last.max(calibrate(bin));
            }
            *v = last;
        }
        candidate.pack_splits();
        candidate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_fit_keeps_splits_and_only_updates_visited_leaves() {
        let mut model = Ensemble::<2, 1>::default();
        model.trees[0].splits = [(1, 0); DEPTH];
        model.trees[0].values[0] = -125;
        model.trees[0].values[LEAVES - 1] = 120;
        let config = crate::TrainingConfig::test();
        let fit = |target| model.fit(vec![([0, 1], target); 100], &config.trees, |_| 100);
        // A perfect prediction has zero residual, even if the target is nonzero.
        assert_eq!(fit(120).trees[0].values, model.trees[0].values);
        let updated = fit(200);
        assert_eq!(updated.trees[0].splits, model.trees[0].splits);
        assert_eq!(updated.trees[0].values[0], -125);
        assert!((121..200).contains(&updated.trees[0].values[LEAVES - 1]));
    }

    #[test]
    fn fits_and_reloads_a_non_chess_model() {
        type Model = Ensemble<2, 8>;
        let rows = (0..128)
            .map(|i| {
                let x = (i % 2) as i8;
                ([0, x], if x == 0 { -200 } else { 200 })
            })
            .collect();
        let model = Model::default().fit(rows, &crate::TrainingConfig::test().trees, |bin| {
            crate::sample::fit_endgame_score(bin, 300., 4.)
        });
        let restored = Model::decode(b"TEST", &model.encode(b"TEST")).unwrap();
        assert_eq!(restored.score(&[0, 0]), -200);
        assert_eq!(restored.score(&[0, 1]), 200);
    }
}
