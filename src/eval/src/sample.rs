use crate::{EvalBoard, Evaluator};

#[derive(Clone, Copy)]
pub struct Sample {
    pub board: EvalBoard,
    pub white_to_move: bool,
    pub search_cp: i32,
    pub units_per_pawn: f64,
}

impl Sample {
    #[cfg(test)]
    pub(super) fn test(fen: &str, search_cp: i32) -> Self {
        let (board, white_to_move) = crate::bitboard::position(fen);
        Self {
            board,
            white_to_move,
            search_cp,
            units_per_pawn: 300.0,
        }
    }

    pub fn from_units(
        board: EvalBoard,
        white_to_move: bool,
        score: i32,
        units_per_pawn: f64,
    ) -> Self {
        Self {
            board,
            white_to_move,
            search_cp: to_cp(score, units_per_pawn),
            units_per_pawn,
        }
    }

    pub fn residual(&self, evaluator: &(impl Evaluator + ?Sized), limit: i32) -> i64 {
        self.residual_from_score(evaluator.eval(&self.board, self.white_to_move), limit)
    }

    pub fn residual_from_score(&self, score: i32, limit: i32) -> i64 {
        let cp = to_cp(score, self.units_per_pawn);
        i64::from(self.search_cp.clamp(-limit, limit)) - i64::from(cp.clamp(-limit, limit))
    }
}

pub(super) fn to_cp(score: i32, units_per_pawn: f64) -> i32 {
    (100.0 * f64::from(score) / units_per_pawn).round() as i32
}

/// Replay a partition for fitting and scoring without copying it into a Vec.
#[cfg(feature = "training")]
pub trait Samples {
    fn rows(&self) -> Box<dyn ExactSizeIterator<Item = Sample> + '_>;
}

#[cfg(feature = "training")]
impl<T: AsRef<[Sample]>> Samples for T {
    fn rows(&self) -> Box<dyn ExactSizeIterator<Item = Sample> + '_> {
        Box::new(self.as_ref().iter().copied())
    }
}

#[cfg(feature = "training")]
pub fn total_error(
    evaluator: &(impl Evaluator + ?Sized),
    samples: &dyn Samples,
    limit: i32,
) -> u64 {
    samples
        .rows()
        .map(|s| s.residual(evaluator, limit).unsigned_abs())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(i32);
    impl Evaluator for Fixed {
        fn eval(&self, _: &EvalBoard, _: bool) -> i32 {
            self.0
        }
    }

    #[test]
    fn clips_both_scores_before_subtracting() {
        let sample = Sample::test("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 600);
        assert_eq!(sample.residual(&Fixed(2000), 300), 0);
        assert_eq!(sample.residual(&Fixed(-2000), 200), 400);
    }
}
