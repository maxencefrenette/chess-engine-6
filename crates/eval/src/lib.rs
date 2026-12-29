//! Material evaluation in Stockfish's internal units, from the side to move.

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

/// Shared read-only through Stockfish's network replicas. Keep pointer-free.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EvalState {
    pub pawn: i32,
    pub knight: i32,
    pub bishop: i32,
    pub rook: i32,
    pub queen: i32,
}

/// Stockfish 19 PieceValue weights.
#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> EvalState {
    EvalState {
        pawn: 208,
        knight: 781,
        bishop: 825,
        rook: 1276,
        queen: 2538,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32 {
    let balance = |pieces: u64| {
        (board.white & pieces).count_ones() as i32 - (board.black & pieces).count_ones() as i32
    };
    let score = balance(board.pawns) * state.pawn
        + balance(board.knights) * state.knight
        + balance(board.bishops) * state.bishop
        + balance(board.rooks) * state.rook
        + balance(board.queens) * state.queen;
    if white_to_move { score } else { -score }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_material() {
        let board = EvalBoard {
            white: 0xffff,
            black: 0xffff000000000000,
            pawns: 0x00ff00000000ff00,
            knights: 0x4200000000000042,
            bishops: 0x2400000000000024,
            rooks: 0x8100000000000081,
            queens: 0x0800000000000008,
            kings: 0x1000000000000010,
        };
        assert_eq!(chess_evaluate(&chess_init(), &board, true), 0);
    }

    #[test]
    fn exchange_and_two_pawns() {
        let board = EvalBoard {
            white: 0x311,
            black: 0x1400000000000000,
            pawns: 0x300,
            knights: 0,
            bishops: 0x0400000000000000,
            rooks: 1,
            queens: 0,
            kings: 0x1000000000000010,
        };
        let state = chess_init();
        assert_eq!(chess_evaluate(&state, &board, true), 867);
        assert_eq!(chess_evaluate(&state, &board, false), -867);
    }

    #[test]
    fn promoted_queens_against_a_knight_use_supplied_weights() {
        let board = EvalBoard {
            white: 0x310,
            black: 0x1200000000000000,
            pawns: 0,
            knights: 0x0200000000000000,
            bishops: 0,
            rooks: 0,
            queens: 0x300,
            kings: 0x1000000000000010,
        };
        let mut state = chess_init();
        assert_eq!(chess_evaluate(&state, &board, true), 4295);
        state.queen = 2500;
        assert_eq!(chess_evaluate(&state, &board, true), 4219);
    }
}
