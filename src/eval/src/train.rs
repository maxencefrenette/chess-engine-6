use crate::{
    Sample, TrainingLoss,
    calibration::Calibration,
    features::{EXPERTS, Features, extract},
    hce::{Expert, Hce},
    tables::Tables,
    total_error,
    weights::{N, Weights},
};
use anyhow::{Context, Result};
use nalgebra::{DMatrix, DVector};

#[derive(Default)]
struct Group {
    samples: Vec<Sample>,
    features: Vec<Features>,
    indices: Vec<usize>,
}

impl Hce {
    pub(super) fn fit(&mut self, samples: &[Sample], limit: i32) -> Result<TrainingLoss> {
        // Extract the expensive features once per sample. Fit one linear expert
        // per tactical situation, then learn positional residuals across the
        // whole material bucket. Validate the rounded result as a unit.
        let mut before = 0;
        let mut candidate = self.clone();
        let mut groups: [Group; EXPERTS] = Default::default();
        for (index, sample) in samples.iter().enumerate() {
            let (x, positional) =
                extract(&sample.board, sample.white_to_move, &self.tables.squares);
            before += sample
                .residual_from_score(self.score(&x) + positional, limit)
                .unsigned_abs();
            let group = &mut groups[x.expert];
            group.indices.push(index);
            group.samples.push(Sample { ..*sample });
            group.features.push(x);
        }
        let mut base = vec![0; samples.len()];
        for (expert, group) in candidate.experts.iter_mut().zip(groups) {
            if group.samples.is_empty() {
                continue;
            }
            expert.fit(&group.samples, limit, &group.features)?;
            for (i, x) in group.indices.into_iter().zip(group.features) {
                base[i] = expert.score(&x);
            }
        }
        candidate.tables = Tables::fit(samples, &base, limit);
        let after = total_error(&candidate, samples, limit);
        if after < before {
            *self = candidate;
        }
        Ok(TrainingLoss {
            before,
            after: after.min(before),
        })
    }
}

impl Expert {
    fn fit(&mut self, samples: &[Sample], limit: i32, xs: &[Features]) -> Result<()> {
        let loss = |weights: &[i32; N], table: &Calibration| -> u64 {
            samples
                .iter()
                .zip(xs)
                .map(|(s, x)| {
                    let score = table.apply(x, x.score(weights));
                    s.residual_from_score(score, limit).unsigned_abs()
                })
                .sum()
        };
        let prior = self.weights.vector();
        let before = loss(&prior, &self.calibration);
        let mut best = before;
        let mut weights = prior;
        let identity = Calibration::default();
        let mut linear = loss(&weights, &identity);
        let mut fitted = weights;
        // Iteratively reweighted least squares approaches MAE. Start with a smooth
        // loss and narrow its quadratic region as the material fit stabilizes.
        for floor in [105., 65., 40., 24., 24.] {
            let next = regression(xs, samples, limit, &prior, &weights, floor)?;
            if next == weights {
                break;
            }
            weights = next;
            let error = loss(&weights, &identity);
            if error < linear {
                linear = error;
                fitted = weights;
            }
        }
        // Only accept changes that improve the same clipped and rounded loss
        // reported by chess-benchmark, including the effect of the calibration table.
        for table in [identity, Calibration::fit(xs, samples, &fitted, limit)] {
            let error = loss(&fitted, &table);
            if error < best {
                best = error;
                self.weights = Weights::from_vector(&fitted);
                self.calibration = table;
            }
        }
        Ok(())
    }
}

fn regression(
    xs: &[Features],
    samples: &[Sample],
    limit: i32,
    prior: &[i32; N],
    weights: &[i32; N],
    floor: f32,
) -> Result<[i32; N]> {
    const RIDGE: f32 = 64.;
    const BATCH: usize = 2048;
    let mut gram = DMatrix::identity(N, N) * RIDGE;
    let mut rhs = DVector::from_iterator(N, prior.iter().map(|&v| v as f32 * RIDGE));
    let mut batch = DMatrix::zeros(N, BATCH);
    for (chunk, rows) in samples.chunks(BATCH).zip(xs.chunks(BATCH)) {
        for (i, (s, x)) in chunk.iter().zip(rows).enumerate() {
            let score = x.score(weights) as f32;
            let scale = (s.units_per_pawn / 100.) as f32;
            let target = s.search_cp.clamp(-limit, limit);
            let units = target as f32 * scale;
            // Account for the position-dependent conversion to centipawns.
            // A correctly saturated prediction has no residual to fit.
            let mut w = 300. / ((score - units).abs().max(floor) * scale);
            if target.abs() == limit && score * target.signum() as f32 > limit as f32 * scale {
                w = 0.;
            } else if floor < 140. && score.abs() > (limit as f32 + 50.) * scale {
                w *= 0.05;
            }
            let column = &mut batch.as_mut_slice()[i * N..][..N];
            let factor = w.sqrt();
            let y = w * units;
            for ((v, &value), r) in column.iter_mut().zip(&x.values).zip(rhs.as_mut_slice()) {
                *v = value as f32 * factor;
                *r += value as f32 * y;
            }
        }
        let matrix = batch.columns(0, chunk.len());
        gram.gemm(1., &matrix, &matrix.transpose(), 1.);
    }
    let fit = gram
        .cholesky()
        .context("could not solve HCE regression")?
        .solve(&rhs);
    Ok(std::array::from_fn(|i| fit[i].round() as i32))
}

#[cfg(test)]
mod tests {

    use crate::{Evaluator, Sample, params, total_error};

    const FEN: &str = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";

    #[test]
    fn weights_round_trip_through_the_training_vector() {
        let weights = crate::weights::Weights::from_vector(&[37; crate::weights::N]);
        assert_eq!(weights.vector(), [37; crate::weights::N]);
    }

    #[test]
    fn fits_tempo_without_changing_unobserved_weights() {
        let mut hce = params::init().endgames[0].clone();
        hce.experts[0].weights.tempo = 0;
        let before = hce.experts[0].weights;
        let samples: Vec<_> = (0..200).map(|_| Sample::test(FEN, 50)).collect();
        let initial = total_error(&hce, &samples, 300);
        let loss = hce.train(&samples, 300).unwrap();
        assert_eq!(loss.before, initial);
        assert_eq!(loss.after, total_error(&hce, &samples, 300));
        assert!(loss.after < initial);
        assert_eq!(hce.experts[0].weights.material, before.material);
        assert_eq!(hce.experts[0].weights.bishop_pair, before.bishop_pair);
    }

    #[test]
    fn rejects_a_regression_toward_outliers_when_the_median_is_exact() {
        let mut hce = params::init().endgames[0].clone();
        hce.experts[0].weights.tempo = 0;
        let samples: Vec<_> = (0..200)
            .map(|i| Sample::test(FEN, if i < 50 { 300 } else { 0 }))
            .collect();
        hce.train(&samples, 300).unwrap();
        assert_eq!(hce.experts[0].weights.tempo, 0);
    }
}
