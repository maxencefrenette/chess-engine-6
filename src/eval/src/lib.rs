//! Static evaluation in Stockfish internal units, from the side to move.

mod hce;
mod kpk;
mod params;
mod pawns;
mod rooks;
mod sample;
mod see;
#[cfg(feature = "training")]
mod train;
pub use sample::{Sample, total_error};

use hce::Hce;
use std::sync::LazyLock;

/// Stockfish bitboards, with bit 0 at a1. Field order matches the C++ adapter.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EvalBoard {
    pub white: u64,
    pub black: u64,
    pub pawns: u64,
    pub knights: u64,
    pub bishops: u64,
    pub rooks: u64,
    pub queens: u64,
    pub kings: u64,
}

/// Opaque to C++. Rust owns the evaluator instances for the process lifetime.
#[derive(Clone)]
pub struct EvalState {
    buckets: [Hce; 4],
    pawns: pawns::Pawns,
    rooks: rooks::Rooks,
}

/// cbindgen:ignore
pub const BUCKETS: [&str; 6] = [
    "hce/01-08",
    "hce/09-16",
    "hce/17-24",
    "hce/25-32",
    "pawns",
    "rooks",
];
const PAWNS: usize = 4;
const ROOKS: usize = 5;

impl EvalBoard {
    pub fn training_bucket(&self) -> Option<usize> {
        let count = (self.white | self.black).count_ones();
        if self.queens | self.knights | self.bishops == 0
            && self.pawns != 0
            && self.pawns & 0xff00_0000_0000_00ff == 0
            && (self.white & self.kings).count_ones() == 1
            && (self.black & self.kings).count_ones() == 1
        {
            if (self.white & self.rooks).count_ones() == 1
                && (self.black & self.rooks).count_ones() == 1
            {
                return Some(ROOKS);
            }
            if self.rooks == 0 {
                // A lone pawn goes to the exact, non-trainable KPvK bitbase.
                return (count > 3).then_some(PAWNS);
            }
        }
        Some(match count {
            25.. => 3,
            17..=24 => 2,
            9..=16 => 1,
            0..=8 => 0,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> &'static EvalState {
    static STATE: LazyLock<EvalState> = LazyLock::new(params::init);
    &STATE
}

pub trait Evaluator: Sync {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32;

    #[cfg(feature = "training")]
    fn train(&mut self, _samples: &[Sample], _limit: i32) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "training")]
    fn load(&mut self, _path: &std::path::Path) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, _path: &std::path::Path) -> anyhow::Result<()> {
        Ok(())
    }
}

impl EvalState {
    pub fn route(&self, board: &EvalBoard) -> &dyn Evaluator {
        match board.training_bucket() {
            Some(PAWNS) => &self.pawns,
            Some(ROOKS) => &self.rooks,
            Some(i) => &self.buckets[i],
            None => &*kpk::KPK,
        }
    }

    #[cfg(feature = "training")]
    pub fn instances(&mut self) -> impl Iterator<Item = (&'static str, &mut dyn Evaluator)> {
        BUCKETS.into_iter().zip(
            self.buckets
                .iter_mut()
                .map(|h| h as &mut dyn Evaluator)
                .chain([&mut self.pawns as &mut dyn Evaluator, &mut self.rooks]),
        )
    }
}

impl Evaluator for EvalState {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32 {
        self.route(board).eval(board, white_to_move)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32 {
    state.eval(board, white_to_move)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;

    fn board(fen: &str) -> EvalBoard {
        let b = fen.parse::<Fen>().unwrap().into_setup().board;
        EvalBoard {
            white: b.white().0,
            black: b.black().0,
            pawns: b.pawns().0,
            knights: b.knights().0,
            bishops: b.bishops().0,
            rooks: b.rooks().0,
            queens: b.queens().0,
            kings: b.kings().0,
        }
    }

    #[test]
    fn piece_count_selects_the_expected_evaluator() {
        let state = chess_init();
        for (fen, expected) in [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
                &state.buckets[3],
            ), // 32
            ("rnbqkbnr/pppp4/8/8/8/8/PPPPP3/RNBQKBNR", &state.buckets[3]), // 25
            ("rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR", &state.buckets[2]),  // 24
            ("rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR", &state.buckets[2]),         // 17
            ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", &state.buckets[1]),          // 16
            ("r3k2r/pp6/8/8/8/8/P7/R3K2R", &state.buckets[1]),             // 9
            ("r3k2r/p7/8/8/8/8/P7/R3K2R", &state.buckets[0]),              // 8
            ("8/8/8/8/8/8/8/4K3", &state.buckets[0]),                      // 1
        ] {
            let b = board(fen);
            assert_eq!(
                chess_evaluate(state, &b, true),
                expected.eval(&b, true),
                "{fen}"
            );
        }
    }

    #[test]
    fn bishop_pair_override_only_affects_its_bucket() {
        let mut state = params::init();
        let early = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R");
        let late = board("4k3/8/8/8/8/8/8/2B1KB2");
        let before = chess_evaluate(&state, &late, true);
        let unchanged = chess_evaluate(&state, &early, true);
        let other_side = chess_evaluate(&state, &late, false);
        state.buckets[0].weights.bishop_pair += 50;
        assert_eq!(chess_evaluate(&state, &late, false), other_side - 50);
        assert_eq!(chess_evaluate(&state, &late, true), before + 50);
        assert_eq!(chess_evaluate(&state, &early, true), unchanged);
    }

    #[test]
    fn bishop_pairs_cancel() {
        let mut state = params::init();
        let both = board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR");
        let before = chess_evaluate(&state, &both, true);
        state.buckets[3].weights.bishop_pair += 50;
        assert_eq!(chess_evaluate(&state, &both, true), before);
    }

    #[test]
    fn mirrored_positions_score_equally() {
        let state = chess_init();
        let a = board("4k3/3p4/8/1P6/3N4/8/8/4K3 w - - 0 1");
        let b = board("4k3/8/8/3n4/1p6/8/3P4/4K3 b - - 0 1");
        assert_eq!(
            chess_evaluate(state, &a, true),
            chess_evaluate(state, &b, false)
        );
        assert!(chess_evaluate(state, &a, true) > 0);
        assert!(chess_evaluate(state, &a, false) < 0);
    }

    #[test]
    fn king_prefers_safety_early_and_activity_late() {
        let state = chess_init();
        let early = &state.buckets[3].squares[5];
        let late = &state.buckets[0].squares[5];
        let (home, center) = (6, 27); // g1 and d4
        assert!(early[home][0] > early[center][0]);
        assert!(late[home][1] < late[center][1]);
    }

    #[test]
    fn promoted_queens_use_supplied_tables() {
        let mut state = params::init();
        let b = board("4k3/8/8/8/8/8/QQ6/4K3 w - - 0 1");
        let before = chess_evaluate(&state, &b, true);
        for values in &mut state.buckets[0].squares[4] {
            values[0] += 100;
            values[1] += 100;
        }
        assert_eq!(chess_evaluate(&state, &b, true), before + 200);
    }
}
