//! Static evaluation in Stockfish internal units, from the side to move.

mod bishop_pair;
mod hce;
mod params;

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
pub struct EvalState {
    pieces_25_32: Hce,
    pieces_17_24: Hce,
    pieces_9_16: Hce,
    pieces_1_8: Hce,
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> &'static EvalState {
    static STATE: LazyLock<EvalState> = LazyLock::new(params::init);
    &STATE
}

trait Evaluator: Sync {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32;
}

impl EvalState {
    fn route(&self, board: &EvalBoard) -> &dyn Evaluator {
        match (board.white | board.black).count_ones() {
            25.. => &self.pieces_25_32,
            17..=24 => &self.pieces_17_24,
            9..=16 => &self.pieces_9_16,
            0..=8 => &self.pieces_1_8,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32 {
    state.route(board).eval(board, white_to_move)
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
                &state.pieces_25_32,
            ), // 32
            (
                "rnbqkbnr/pppp4/8/8/8/8/PPPPP3/RNBQKBNR",
                &state.pieces_25_32,
            ), // 25
            ("rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR", &state.pieces_17_24), // 24
            ("rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR", &state.pieces_17_24),        // 17
            ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", &state.pieces_9_16),          // 16
            ("r3k2r/pp6/8/8/8/8/P7/R3K2R", &state.pieces_9_16),             // 9
            ("r3k2r/p7/8/8/8/8/P7/R3K2R", &state.pieces_1_8),               // 8
            ("8/8/8/8/8/8/8/4K3", &state.pieces_1_8),                       // 1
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
        state.pieces_1_8.bishop_pair.few_pawns += 50;
        state.pieces_1_8.bishop_pair.equal_pawns[3] += 50;
        assert_eq!(chess_evaluate(&state, &late, true), before + 50);
        assert_eq!(chess_evaluate(&state, &early, true), unchanged);
    }

    #[test]
    fn bishop_pair_depends_on_material_and_perspective() {
        let b = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R w - - 0 1");
        let pair = |b: &EvalBoard| bishop_pair::DEFAULTS.evaluate(b, b.white, b.black);
        assert_eq!(pair(&b), 120);
        assert_eq!(bishop_pair::DEFAULTS.evaluate(&b, b.black, b.white), -120);

        // Removing a pawn from each side leaves the old phase unchanged.
        let b = board("rnbqk1nr/1ppppppp/8/8/8/8/1PPPPPPP/RNBQKB1R w - - 0 1");
        assert_eq!(pair(&b), 150);

        let both = board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1");
        assert_eq!(pair(&both), 0);
    }

    #[test]
    fn extra_queens_do_not_overflow_the_material_table() {
        let b = board("4k3/8/8/8/8/8/QQ6/R1B1KB2 w - - 0 1");
        assert_eq!(bishop_pair::DEFAULTS.evaluate(&b, b.white, b.black), 20);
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
        let home = state.pieces_25_32.squares[5][6];
        let center = state.pieces_1_8.squares[5][27];
        assert!(home[0] > center[0]);
        assert!(home[1] < center[1]);
    }

    #[test]
    fn promoted_queens_use_supplied_tables() {
        let mut state = params::init();
        let b = board("4k3/8/8/8/8/8/QQ6/4K3 w - - 0 1");
        let before = chess_evaluate(&state, &b, true);
        for values in &mut state.pieces_1_8.squares[4] {
            values[0] += 100;
            values[1] += 100;
        }
        assert_eq!(chess_evaluate(&state, &b, true), before + 200);
    }
}
