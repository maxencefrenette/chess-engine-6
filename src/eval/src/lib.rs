//! Static evaluation in Stockfish internal units, from the side to move.

mod bishop_pair;
mod hce;

use hce::Hce;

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

/// Material plus square bonuses by piece, white-relative square, and phase
/// (middlegame, endgame). Shared read-only by Stockfish's network replicas.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EvalState {
    pub squares: [[[i32; 2]; 64]; 6],
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> EvalState {
    let mut squares = [[[0; 2]; 64]; 6];
    // Piece order follows Role::ALL: pawn, knight, bishop, rook, queen, king.
    for sq in 0..64 {
        let rank = sq / 8;
        let file = sq % 8;
        let x = file.min(7 - file) as i32;
        let y = rank.min(7 - rank) as i32;
        let center = x + y - 3;
        let values = [
            [
                208 + [0, 0, 5, 15, 28, 65, 130, 0][rank] + 9 * x,
                240 + [0, 0, 5, 15, 45, 115, 230, 0][rank],
            ],
            [781 + 35 * center, 740 + 28 * center],
            [825 + 16 * center, 800 + 12 * center],
            [1276 + if rank == 6 { 55 } else { 0 }, 1310 + 6 * center],
            [2538, 2538 + 18 * center],
            [-24 * rank as i32 - 21 * x, 42 * center],
        ];
        for (table, value) in squares.iter_mut().zip(values) {
            table[sq] = value;
        }
    }
    EvalState { squares }
}

trait Evaluator: Sync {
    fn eval(&self, state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32;
}

// Count both kings. All instances share the read-only tables in EvalState.
fn route(board: &EvalBoard) -> &'static dyn Evaluator {
    match (board.white | board.black).count_ones() {
        25.. => &Hce { tempo: 40 },
        17..=24 => &Hce { tempo: 25 },
        9..=16 => &Hce { tempo: 15 },
        0..=8 => &Hce { tempo: 0 },
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32 {
    route(board).eval(state, board, white_to_move)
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
        for (fen, tempo) in [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", 40), // 32
            ("rnbqkbnr/pppp4/8/8/8/8/PPPPP3/RNBQKBNR", 40),      // 25
            ("rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR", 25),       // 24
            ("rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR", 25),              // 17
            ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", 15),               // 16
            ("r3k2r/pp6/8/8/8/8/P7/R3K2R", 15),                  // 9
            ("r3k2r/p7/8/8/8/8/P7/R3K2R", 0),                    // 8
            ("8/8/8/8/8/8/8/4K3", 0),                            // 1
        ] {
            let b = board(fen);
            assert_eq!(
                chess_evaluate(&state, &b, true),
                Hce { tempo }.eval(&state, &b, true),
                "{fen}"
            );
        }
    }

    #[test]
    fn bishop_pair_depends_on_material_and_perspective() {
        let b = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R w - - 0 1");
        let pair = |b: &EvalBoard| bishop_pair::evaluate(b, b.white, b.black);
        assert_eq!(pair(&b), 120);
        assert_eq!(bishop_pair::evaluate(&b, b.black, b.white), -120);

        // Removing a pawn from each side leaves the old phase unchanged.
        let b = board("rnbqk1nr/1ppppppp/8/8/8/8/1PPPPPPP/RNBQKB1R w - - 0 1");
        assert_eq!(pair(&b), 150);

        let both = board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1");
        assert_eq!(pair(&both), 0);
    }

    #[test]
    fn extra_queens_do_not_overflow_the_material_table() {
        let b = board("4k3/8/8/8/8/8/QQ6/R1B1KB2 w - - 0 1");
        assert_eq!(bishop_pair::evaluate(&b, b.white, b.black), 20);
    }

    #[test]
    fn mirrored_positions_score_equally() {
        let state = chess_init();
        let a = board("4k3/3p4/8/1P6/3N4/8/8/4K3 w - - 0 1");
        let b = board("4k3/8/8/3n4/1p6/8/3P4/4K3 b - - 0 1");
        assert_eq!(
            chess_evaluate(&state, &a, true),
            chess_evaluate(&state, &b, false)
        );
        assert!(chess_evaluate(&state, &a, true) > 0);
        assert!(chess_evaluate(&state, &a, false) < 0);
    }

    #[test]
    fn king_prefers_safety_early_and_activity_late() {
        let state = chess_init();
        let home = state.squares[5][6];
        let center = state.squares[5][27];
        assert!(home[0] > center[0]);
        assert!(home[1] < center[1]);
    }

    #[test]
    fn promoted_queens_use_supplied_tables() {
        let mut state = chess_init();
        let b = board("4k3/8/8/8/8/8/QQ6/4K3 w - - 0 1");
        let before = chess_evaluate(&state, &b, true);
        for values in &mut state.squares[4] {
            values[0] += 100;
            values[1] += 100;
        }
        assert_eq!(chess_evaluate(&state, &b, true), before + 200);
    }
}
