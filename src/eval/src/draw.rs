//! Material with which neither side can mate, even with cooperation.
use crate::{EvalBoard, Evaluator};

pub(super) struct Draw;

pub(super) fn insufficient_material(b: &EvalBoard) -> bool {
    if b.pawns | b.rooks | b.queens != 0 {
        return false;
    }
    if b.knights != 0 {
        return b.bishops == 0 && b.knights.count_ones() == 1;
    }
    // Includes bare kings and any number of bishops on one color complex.
    const DARK: u64 = 0xaa55_aa55_aa55_aa55;
    b.bishops & DARK == 0 || b.bishops & !DARK == 0
}

impl Evaluator for Draw {
    fn eval(&self, _: &EvalBoard, _: bool) -> i32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use crate::{bitboard::board, chess_evaluate, test_state};

    #[test]
    fn exact_draws_skip_training_and_score_zero_for_either_side() {
        for fen in [
            "7k/8/8/8/3K4/8/8/8",
            "7k/8/8/8/3K4/8/8/2B5",
            "7k/8/8/8/3K4/8/8/2N5",
            "1n5k/8/8/8/3K4/8/8/8",
            "2b4k/8/8/8/3K4/8/8/5B2",
            "5b1k/8/8/8/3K4/8/8/2B1B3",
        ] {
            let b = board(fen);
            assert_eq!(b.evaluator_id(), crate::EvaluatorId::Draw, "{fen}");
            for white in [true, false] {
                assert_eq!(chess_evaluate(test_state(), &b, white), 0, "{fen}");
            }
        }
    }

    #[test]
    fn possible_mates_still_use_trainable_evaluators() {
        for fen in [
            "7k/8/8/8/3K4/8/8/1NN5",
            "1n5k/8/8/8/3K4/8/8/1N6",
            "2b4k/8/8/8/3K4/8/8/2B5",
            "7k/8/8/8/3K4/8/8/1NB5",
            "7k/8/8/8/3K4/8/P7/2B5",
            "7k/8/8/8/3K4/8/8/R7",
            "7k/8/8/8/3K4/8/8/Q7",
        ] {
            assert_ne!(board(fen).evaluator_id(), crate::EvaluatorId::Draw, "{fen}");
        }
    }
}
