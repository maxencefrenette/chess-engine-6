use crate::{Sample, hce::Hce, params::Weights};
use anyhow::{Context, Result};
use nalgebra::{SMatrix, SVector};

// Tempo, bishop pair, then middlegame/endgame balances for pawn through queen.
type Features = SVector<f64, 12>;

impl Tunable for Weights {
    fn coordinates(&mut self) -> impl Iterator<Item = &mut i32> {
        use std::slice::from_mut;
        [
            from_mut(&mut self.tempo),
            from_mut(&mut self.bishop_pair),
            self.material.as_flattened_mut(),
            self.center.as_flattened_mut(),
            self.pawn_rank.as_flattened_mut(),
            &mut self.pawn_center_file,
            &mut self.rook_seventh,
            &mut self.king_rank,
            &mut self.king_center_file,
            self.mobility.as_flattened_mut(),
            &mut self.pawn_threat,
            self.passed_pawn.as_flattened_mut(),
            &mut self.capture,
            &mut self.phase,
            from_mut(&mut self.max_phase),
            from_mut(&mut self.opposite_bishops_percent),
        ]
        .into_iter()
        .flatten()
        .chain(self.development.iter_mut().flatten())
    }
}

impl Hce {
    fn features(&self, sample: &Sample) -> Features {
        let b = &sample.board;
        let (us, them) = if sample.white_to_move {
            (b.white, b.black)
        } else {
            (b.black, b.white)
        };
        let mg = f64::from(self.game_phase(b)) / f64::from(self.weights.max_phase);
        let scale = if Self::opposite_bishops(b) {
            f64::from(self.weights.opposite_bishops_percent) / 100.0
        } else {
            1.0
        };
        let mut x = Features::zeros();
        x[0] = 1.0;
        x[1] = f64::from((b.bishops & us).count_ones() >= 2)
            - f64::from((b.bishops & them).count_ones() >= 2);
        for (i, pieces) in [b.pawns, b.knights, b.bishops, b.rooks, b.queens]
            .into_iter()
            .enumerate()
        {
            let balance =
                f64::from((pieces & us).count_ones()) - f64::from((pieces & them).count_ones());
            x[2 + 2 * i] = balance * mg * scale;
            x[3 + 2 * i] = balance * (1.0 - mg) * scale;
        }
        x * (100.0 / sample.units_per_pawn)
    }

    // Ridge regression on the residual keeps unsupported weights close to their starting values.
    fn correction(&self, samples: &[Sample], limit: i32, offset: Features) -> Result<Features> {
        const RIDGE: f64 = 10.0;
        let mut gram = SMatrix::<f64, 12, 12>::identity() * RIDGE;
        let mut rhs = -RIDGE * offset;
        for sample in samples {
            let x = self.features(sample);
            let residual = sample.residual(self, limit);
            gram += x * x.transpose();
            rhs += x * residual as f64;
        }
        Ok(gram
            .cholesky()
            .context("failed to solve HCE regression")?
            .solve(&rhs))
    }

    pub(super) fn fit(&mut self, samples: &[Sample], limit: i32) -> Result<()> {
        let mut best = crate::total_error(self, samples, limit);
        let mut offset = Features::zeros();
        for _ in 0..8 {
            let delta = self.correction(samples, limit, offset)?;
            let mut improved = false;
            // Rounding and clipping make the linear model approximate. Check the actual evaluator.
            for step in [1.0, 0.5, 0.25, 0.125] {
                let mut w = self.weights;
                let update = (delta * step).map(|v| v.round() as i32);
                w.tempo += update[0];
                w.bishop_pair += update[1];
                for (v, d) in w.material.iter_mut().flatten().zip(update.iter().skip(2)) {
                    *v += d;
                }
                let candidate = Self::new(w);
                let loss = crate::total_error(&candidate, samples, limit);
                if loss < best {
                    offset += update.map(f64::from);
                    *self = candidate;
                    best = loss;
                    improved = true;
                    break;
                }
            }
            if !improved {
                break;
            }
        }
        // Refine every weight against the actual loss, including nonlinear terms.
        refine(&mut self.weights, &[16, 4, 1], best, |w| {
            if w.valid() {
                crate::total_error(&Self::new(*w), samples, limit)
            } else {
                u64::MAX
            }
        });
        *self = Self::new(self.weights);
        Ok(())
    }
}

pub(super) fn save(path: &std::path::Path, weights: &impl serde::Serialize) -> Result<()> {
    let temp = path.with_extension("toml.tmp");
    std::fs::write(&temp, toml::to_string(weights)?)?;
    std::fs::rename(temp, path)?;
    Ok(())
}

pub(super) trait Tunable: Copy {
    fn coordinates(&mut self) -> impl Iterator<Item = &mut i32>;
}

pub(super) const STEPS: &[i32] = &[128, 64, 32, 16, 8, 4, 2, 1];

pub(super) fn tune<W: Tunable + crate::Evaluator>(weights: &mut W, samples: &[Sample], limit: i32) {
    let loss = |w: &W| crate::total_error(w, samples, limit);
    refine(weights, STEPS, loss(weights), loss);
}

fn refine<W: Tunable>(weights: &mut W, steps: &[i32], best: u64, loss: impl Fn(&W) -> u64) {
    let count = weights.coordinates().count();
    descend(
        weights,
        count,
        steps,
        best,
        |w, i, delta| {
            let mut candidate = *w;
            *candidate.coordinates().nth(i).unwrap() += delta;
            loss(&candidate)
        },
        |w, i, delta| *w.coordinates().nth(i).unwrap() += delta,
    );
}

// Evaluate both directions from the same state. On a tie keep the first improvement.
pub(super) fn descend<S>(
    state: &mut S,
    count: usize,
    steps: &[i32],
    mut best: u64,
    loss: impl Fn(&S, usize, i32) -> u64,
    mut apply: impl FnMut(&mut S, usize, i32),
) {
    for &step in steps {
        for i in 0..count {
            let mut change = 0;
            for delta in [-step, step] {
                let error = loss(state, i, delta);
                if error < best {
                    best = error;
                    change = delta;
                }
            }
            if change != 0 {
                apply(state, i, change);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Tunable;
    use crate::{Evaluator, Sample, params, total_error};

    const FEN: &str = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";

    #[test]
    fn descent_keeps_the_first_improvement_and_skips_equal_loss() {
        let mut value = 0;
        super::descend(
            &mut value,
            1,
            &[2, 1],
            1,
            |&v, _, delta| if v + delta == 0 { 1 } else { 0 },
            |v, _, delta| *v += delta,
        );
        assert_eq!(value, -2);
    }

    #[test]
    fn every_serialized_weight_is_trainable() {
        fn check(value: &toml::Value) {
            match value {
                toml::Value::Array(items) => items.iter().for_each(check),
                toml::Value::Table(fields) => fields.values().for_each(check),
                _ => assert_eq!(value.as_integer(), Some(37)),
            }
        }
        let mut weights = params::init().buckets[8].weights;
        assert!(weights.development.is_some());
        for weight in weights.coordinates() {
            *weight = 37;
        }
        let serialized = toml::to_string(&weights).unwrap();
        check(&toml::from_str(&serialized).unwrap());
        let hce = crate::hce::Hce::parse(&serialized).unwrap();
        assert_eq!(hce.squares[0][8], [0, 0]); // 37 material - 2 * 37 center + 37 rank
    }

    #[test]
    fn phase_and_scaling_limits_are_enforced() {
        let mut w = params::init().buckets[0].weights;
        w.max_phase = 0;
        assert!(crate::hce::Hce::parse(&toml::to_string(&w).unwrap()).is_err());
        w.max_phase = 24;
        w.phase[0] = -1;
        assert!(!w.valid());
        w.phase[0] = 0;
        w.opposite_bishops_percent = 101;
        assert!(!w.valid());
    }

    #[test]
    fn fits_tempo_without_changing_unobserved_weights() {
        let mut hce = params::init().buckets[0];
        hce.weights.tempo = 0;
        let before = hce.weights;
        let samples: Vec<_> = (0..200).map(|_| Sample::test(FEN, 50)).collect();
        let initial = total_error(&hce, &samples, 300);
        hce.train(&samples, 300).unwrap();
        assert!(total_error(&hce, &samples, 300) < initial);
        assert_eq!(hce.weights.material, before.material);
        assert_eq!(hce.weights.bishop_pair, before.bishop_pair);
    }

    #[test]
    fn rejects_a_regression_toward_outliers_when_the_median_is_exact() {
        let mut hce = params::init().buckets[0];
        hce.weights.tempo = 0;
        let samples: Vec<_> = (0..200)
            .map(|i| Sample::test(FEN, if i < 50 { 300 } else { 0 }))
            .collect();
        hce.train(&samples, 300).unwrap();
        assert_eq!(hce.weights.tempo, 0);
    }
}
