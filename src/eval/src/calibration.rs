//! Correct the linear score for drawing tendencies at different material balances.
//! Entries are offsets in engine units. Rows count pawns (0, 1, 2, 3, 4+).
use crate::features::Features;

const WIDTH: i32 = 80;
const BINS: usize = 16;
type Curves = [[i32; BINS]; 5];

#[derive(Clone, Default)]
#[repr(C)]
#[derive(Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Calibration {
    behind: Curves,
    equal: Curves,
    one_ahead: Curves,
    two_or_more: Curves,
}

impl Calibration {
    // Material from the perspective of the side favored by the raw evaluation,
    // including the side to move's best immediate exchange.
    fn group(x: &Features, score: i32) -> usize {
        ((x.net * score.signum()).clamp(-1, 2) + 1) as usize
    }

    #[inline(always)]
    pub fn apply(&self, x: &Features, score: i32) -> i32 {
        let magnitude = score.abs();
        if magnitude == 0 || magnitude >= WIDTH * BINS as i32 {
            return score;
        }
        let groups = [
            &self.behind,
            &self.equal,
            &self.one_ahead,
            &self.two_or_more,
        ];
        let curve = &groups[Self::group(x, score)][x.pawns];
        // Interpolate between bin centers. Leave zero and decisive scores unchanged.
        let bin = (magnitude / WIDTH) as usize;
        let delta = magnitude % WIDTH - WIDTH / 2;
        let offset = curve[bin];
        let other = if delta < 0 {
            bin.checked_sub(1)
        } else {
            Some(bin + 1)
        };
        let neighbor = other.and_then(|i| curve.get(i)).copied().unwrap_or(-offset);
        let correction = offset + (neighbor - offset) * delta.abs() / WIDTH;
        score.signum() * (magnitude + correction).max(0)
    }

    #[cfg(feature = "training")]
    pub fn fit(
        xs: &[Features],
        samples: &[crate::Sample],
        weights: &[i32; crate::weights::N],
        limit: i32,
    ) -> Self {
        let mut bins = vec![Vec::new(); 4 * 5 * BINS];
        for (x, s) in xs.iter().zip(samples) {
            let score = x.score(weights);
            let bin = (score.abs() / WIDTH) as usize;
            if score == 0 || bin >= BINS {
                continue;
            }
            let index = (Self::group(x, score) * 5 + x.pawns) * BINS + bin;
            let residual = s.residual_from_score(score, limit) as f64 * s.units_per_pawn / 100.;
            bins[index].push(score.signum() * residual.round() as i32);
        }
        let mut result = Self::default();
        let groups = [
            &mut result.behind,
            &mut result.equal,
            &mut result.one_ahead,
            &mut result.two_or_more,
        ];
        for (cell, mut values) in groups.into_iter().flatten().flatten().zip(bins) {
            let n = values.len();
            if n != 0 {
                // The median minimizes absolute error. Shrink sparse bins towards the raw score.
                let median = *values.select_nth_unstable(n / 2).1;
                *cell = (median as f64 * n as f64 / (n as f64 + 28.)).round() as i32;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::N;

    #[test]
    fn calibration_uses_material_from_the_favored_sides_perspective() {
        let mut table = Calibration::default();
        table.one_ahead[2][0] = -20;
        table.behind[2][0] = 10;
        let mut x = Features {
            values: [0; N],
            expert: 0,
            net: 1,
            pawns: 2,
        };
        assert_eq!(table.apply(&x, 40), 20);
        assert_eq!(table.apply(&x, -40), -50);
        assert_eq!(table.apply(&x, 80), 70);
        assert_eq!(table.apply(&x, 0), 0);
        assert_eq!(table.apply(&x, 1500), 1500);
        x.pawns = 3;
        assert_eq!(table.apply(&x, 40), 40);
    }

    #[cfg(feature = "training")]
    #[test]
    fn a_draw_majority_reduces_the_score_only_in_observed_bins() {
        let board = "4k2r/6p1/8/8/8/8/5P2/R5K1 w";
        let samples: Vec<_> = (0..100)
            .map(|i| crate::Sample::test(board, if i < 90 { 0 } else { 300 }))
            .collect();
        let xs: Vec<_> = samples
            .iter()
            .map(|s| crate::features::features(&s.board, true))
            .collect();
        let weights = crate::weights::Weights {
            tempo: 120,
            ..Default::default()
        }
        .vector();
        let table = Calibration::fit(&xs, &samples, &weights, 300);
        assert!((0..120).contains(&table.apply(&xs[0], 120)));
        assert_eq!(table.apply(&xs[0], 280), 280);
    }
}
