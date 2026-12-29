use crate::{Sample, hce::Hce};
use anyhow::{Context, Result};
use nalgebra::{SMatrix, SVector};

// Tempo, bishop pair, then middlegame/endgame balances for pawn through queen.
type Features = SVector<f64, 12>;

impl Hce {
    fn features(&self, sample: &Sample) -> Features {
        let b = &sample.board;
        let (us, them) = if sample.white_to_move {
            (b.white, b.black)
        } else {
            (b.black, b.white)
        };
        let mg = f64::from(self.game_phase(b)) / f64::from(self.max_phase);
        let scale = if Self::opposite_bishops(b) {
            f64::from(self.opposite_bishops_percent) / 100.0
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{Evaluator, Sample, params, total_error};

    const FEN: &str = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";

    #[test]
    fn fits_tempo_without_changing_unobserved_weights() {
        let mut hce = params::init().buckets[0];
        hce.weights.tempo = 0;
        let before = hce.weights;
        let samples: Vec<_> = (0..200).map(|_| Sample::new(FEN, 50).unwrap()).collect();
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
            .map(|i| Sample::new(FEN, if i < 50 { 300 } else { 0 }).unwrap())
            .collect();
        hce.train(&samples, 300).unwrap();
        assert_eq!(hce.weights.tempo, 0);
    }
}
