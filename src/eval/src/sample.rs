use crate::{EvalBoard, Evaluator};
use anyhow::Result;
use shakmaty::fen::Fen;

pub struct Sample {
    pub board: EvalBoard,
    pub white_to_move: bool,
    pub search_cp: i32,
    pub units_per_pawn: f64,
}

impl Sample {
    pub fn new(fen: &str, search_cp: i32) -> Result<Self> {
        let setup = fen.parse::<Fen>()?.into_setup();
        let b = setup.board;
        let board = EvalBoard {
            white: b.white().0,
            black: b.black().0,
            pawns: b.pawns().0,
            knights: b.knights().0,
            bishops: b.bishops().0,
            rooks: b.rooks().0,
            queens: b.queens().0,
            kings: b.kings().0,
        };
        Ok(Self {
            board,
            white_to_move: setup.turn.is_white(),
            search_cp,
            units_per_pawn: units_per_pawn(&board),
        })
    }

    // Use the same Stockfish 19 scale for the binpack score and our evaluation.
    pub fn from_units(board: EvalBoard, white_to_move: bool, score: i32) -> Self {
        let units_per_pawn = units_per_pawn(&board);
        Self {
            board,
            white_to_move,
            search_cp: to_cp(score, units_per_pawn),
            units_per_pawn,
        }
    }

    pub fn residual(&self, evaluator: &dyn Evaluator, limit: i32) -> i64 {
        self.residual_from_score(evaluator.eval(&self.board, self.white_to_move), limit)
    }

    pub(super) fn residual_from_score(&self, score: i32, limit: i32) -> i64 {
        let cp = to_cp(score, self.units_per_pawn);
        i64::from(self.search_cp.clamp(-limit, limit)) - i64::from(cp.clamp(-limit, limit))
    }
}

// Stockfish 19 UCIEngine::to_cp and win_rate_params in vendor/Stockfish/src/uci.cpp.
fn units_per_pawn(b: &EvalBoard) -> f64 {
    let material = b.pawns.count_ones()
        + 3 * (b.knights | b.bishops).count_ones()
        + 5 * b.rooks.count_ones()
        + 9 * b.queens.count_ones();
    let m = f64::from(material.clamp(17, 78)) / 58.0;
    ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212
}

fn to_cp(score: i32, units_per_pawn: f64) -> i32 {
    (100.0 * f64::from(score) / units_per_pawn).round() as i32
}

pub fn total_error(evaluator: &dyn Evaluator, samples: &[Sample], limit: i32) -> u64 {
    samples
        .iter()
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
        let sample = Sample::new("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 600).unwrap();
        assert_eq!(sample.residual(&Fixed(2000), 300), 0);
        assert_eq!(sample.residual(&Fixed(-2000), 200), 400);
    }
}
