//! Correct the linear score for drawing tendencies at different material balances.
//! Entries are offsets in engine units. Rows count pawns (0, 1, 2, 3, 4+).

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
    fn group(net: i32, score: i32) -> usize {
        ((net * score.signum()).clamp(-1, 2) + 1) as usize
    }

    #[inline(always)]
    pub fn apply(&self, net: i32, pawns: usize, score: i32) -> i32 {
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
        let curve = &groups[Self::group(net, score)][pawns];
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
    pub fn fit<'a>(
        rows: impl Iterator<Item = crate::train::Row<'a>>,
        weights: &[i32; crate::weights::N],
        limit: i32,
    ) -> Self {
        let mut bins = vec![Vec::new(); 4 * 5 * BINS];
        for row in rows {
            let score = row.score(weights);
            let bin = (score.abs() / WIDTH) as usize;
            if score == 0 || bin >= BINS {
                continue;
            }
            let index = (Self::group(row.net, score) * 5 + row.pawns) * BINS + bin;
            let residual = row.residual(score, limit) as f64 * row.units_per_pawn / 100.;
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

    #[test]
    fn calibration_uses_material_from_the_favored_sides_perspective() {
        let mut table = Calibration::default();
        table.one_ahead[2][0] = -20;
        table.behind[2][0] = 10;
        assert_eq!(table.apply(1, 2, 40), 20);
        assert_eq!(table.apply(1, 2, -40), -50);
        assert_eq!(table.apply(1, 2, 80), 70);
        assert_eq!(table.apply(1, 2, 0), 0);
        assert_eq!(table.apply(1, 2, 1500), 1500);
        assert_eq!(table.apply(1, 3, 40), 40);
    }

    #[cfg(feature = "training")]
    #[test]
    fn a_draw_majority_reduces_the_score_only_in_observed_bins() {
        let board = "4k2r/6p1/8/8/8/8/5P2/R5K1 w";
        let values = crate::features::features(&crate::bitboard::board(board), true).values;
        let rows = (0..100).map(|index| crate::train::Row {
            index,
            values: &values,
            net: 0,
            pawns: 2,
            target: if index < 90 { 0 } else { 300 },
            units_per_pawn: 300.,
        });
        let weights = crate::weights::Weights {
            tempo: 120,
            ..Default::default()
        }
        .vector();
        let table = Calibration::fit(rows, &weights, 300);
        assert!((0..120).contains(&table.apply(0, 2, 120)));
        assert_eq!(table.apply(0, 2, 280), 280);
    }
}
