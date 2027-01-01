//! KRvKB and KRvKN. Learn the typical rook advantage for each geometry.
//! Reflect the defending king into a triangle of ten squares (a1..d4).
use crate::{EvalBoard, Evaluator};
use shakmaty::{Bitboard, Square, attacks};

const QUIET: usize = 10 * 2 * 4 * 2;
const SIZE: usize = QUIET + 2;

#[derive(Clone)]
pub(super) struct RookMinor([i16; SIZE]);

fn edges(s: Square) -> (usize, usize) {
    let x = s.file().to_u32() as usize;
    let y = s.rank().to_u32() as usize;
    let x = x.min(7 - x);
    let y = y.min(7 - y);
    (x.min(y), x.max(y))
}

// Return the cell and the sign of the rook's advantage for the side to move.
fn cell(b: &EvalBoard, white: bool) -> (usize, i32) {
    let rook_white = b.rooks & b.white != 0;
    let us = if rook_white { b.white } else { b.black };
    let square = |piece: u64| Square::new(piece.trailing_zeros());
    let king = square(b.kings & us);
    let defender = square(b.kings & !us);
    let minor = square(b.knights | b.bishops);
    let rook = square(b.rooks);
    let occupied = Bitboard(b.white | b.black);
    let defended = minor.distance(defender) == 1;
    let attacking = rook_white == white;
    if attacking {
        if !defended
            && (king.distance(minor) == 1 || attacks::rook_attacks(rook, occupied).contains(minor))
        {
            return (QUIET, 1);
        }
    } else if king.distance(rook) > 1 {
        let attacks = if b.bishops != 0 {
            attacks::bishop_attacks(minor, occupied)
        } else {
            attacks::knight_attacks(minor)
        };
        if defender.distance(rook) == 1 || attacks.contains(rook) {
            return (QUIET + 1, -1);
        }
    }
    let (x, y) = edges(defender);
    let triangle = y * (y + 1) / 2 + x;
    // A bishop can defend differently near a corner of its own color.
    let corner = (defender.file().to_u32() >> 2) ^ (defender.rank().to_u32() >> 2);
    let color = (minor.file().to_u32() ^ minor.rank().to_u32()) & 1;
    let same = b.bishops != 0 && corner == color;
    let index =
        ((triangle * 2 + usize::from(same)) * 4 + edges(minor).0) * 2 + usize::from(defended);
    (index, if attacking { 1 } else { -1 })
}

impl Default for RookMinor {
    fn default() -> Self {
        Self([0; SIZE])
    }
}

impl RookMinor {
    #[cfg(any(test, feature = "training"))]
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut bytes = b"RVM1".to_vec();
        bytes.extend(self.0.iter().flat_map(|x| x.to_le_bytes()));
        bytes
    }

    pub(super) fn decode(bytes: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            bytes.len() == 4 + SIZE * 2 && bytes.starts_with(b"RVM1"),
            "invalid rook vs minor weights"
        );
        let words = bytes[4..].as_chunks::<2>().0;
        Ok(Self(std::array::from_fn(|i| i16::from_le_bytes(words[i]))))
    }
}

impl Evaluator for RookMinor {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let (index, sign) = cell(b, white);
        sign * i32::from(self.0[index])
    }

    #[cfg(feature = "training")]
    fn prepare_training<'a>(
        &'a mut self,
        id: crate::EvaluatorId,
        batch: &mut crate::TrainingBatch<'a>,
    ) {
        batch.cpu.push((id, self));
    }

    crate::persistence::weight_io!();
}
#[cfg(feature = "training")]
impl crate::CpuTrainer for RookMinor {
    fn training_parameters(&self, config: &crate::TrainingConfig) -> anyhow::Result<toml::Table> {
        Ok(
            toml::toml! { method = "rook_minor" min_cell_samples = (config.rook_minor.min_cell_samples) },
        )
    }

    fn train_cpu(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        config: &crate::TrainingConfig,
    ) -> anyhow::Result<()> {
        let mut cells = vec![Vec::new(); SIZE];
        let Some(sample) = crate::sample::samples(samples)?.next() else {
            return Ok(());
        };
        for s in crate::sample::samples(samples)? {
            let (i, sign) = cell(&s.board, s.white_to_move);
            let target = sign * s.search_cp.clamp(-limit, limit);
            cells[i].push((f64::from(target) * s.units_per_pawn / 100.).round() as i32);
        }
        let before = crate::total_error(self, samples, limit)?;
        let mut candidate = self.clone();
        for (value, targets) in candidate.0.iter_mut().zip(&mut cells) {
            if targets.len() >= config.rook_minor.min_cell_samples {
                *value = crate::sample::fit_endgame_score(
                    targets,
                    sample.units_per_pawn,
                    sample.wdl_scale(),
                );
            }
        }
        let after = crate::total_error(&candidate, samples, limit)?;
        if after < before {
            *self = candidate;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EvaluatorId::*, bitboard::board};

    #[test]
    fn color_reversal_preserves_geometry() {
        for (fen, mirror, id) in [
            ("7k/4n3/8/8/8/8/R7/1K6", "1k6/r7/8/8/8/8/4N3/7K", KRvKN),
            ("7k/4b3/8/8/8/8/R7/1K6", "1k6/r7/8/8/8/8/4B3/7K", KRvKB),
        ] {
            let a = board(fen);
            let b = board(mirror);
            assert_eq!(a.evaluator_id(), id);
            assert_eq!(b.evaluator_id(), id);
            assert_eq!(cell(&a, true), cell(&b, false));
            let model = RookMinor(std::array::from_fn(|i| i as i16 + 1));
            assert_eq!(model.eval(&a, true), model.eval(&b, false));
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn fits_wdl_from_the_rooks_perspective() {
        let mut table = RookMinor([0; SIZE]);
        let mut targets = [-5; 11];
        targets[0] = -300;
        let samples = crate::sample::test_frame("7k/4n3/8/8/8/8/R7/1K6 b", &targets);
        let board = crate::boards(&samples).unwrap().next().unwrap().0;
        use crate::CpuTrainer;
        let before = crate::total_error(&table, &samples, 300).unwrap();
        table
            .train_cpu(&samples, 300, &crate::TrainingConfig::test())
            .unwrap();
        assert!(crate::total_error(&table, &samples, 300).unwrap() < before);
        assert!(table.eval(&board, true) > 15);
        assert_eq!(table.eval(&board, false), -table.eval(&board, true));
    }
}
