//! Small endgames scored directly, without extracting general evaluation features.
use crate::{EvalBoard, Evaluator, bitboard::pawn_attacks};
use shakmaty::{Bitboard, Square, attacks};

pub(super) struct LoneMajor<const QUEEN: bool>;
pub(super) struct RookDuel;
pub(super) struct MinorDuel;
pub(super) struct OppositeBishopsPawn;

fn square(piece: u64) -> Square {
    Square::new(piece.trailing_zeros())
}

impl<const QUEEN: bool> Evaluator for LoneMajor<QUEEN> {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let piece = if QUEEN { b.queens } else { b.rooks };
        let us = if piece & b.white != 0 {
            b.white
        } else {
            b.black
        };
        let attacking = (piece & b.white != 0) == white;
        let king = square(b.kings & us);
        let defender = square(b.kings & !us);
        if !attacking {
            // The bare king can take a loose piece, or be stalemated.
            let moves = attacks::king_attacks(defender).0 & !attacks::king_attacks(king).0;
            let covered = if QUEEN {
                attacks::queen_attacks(square(piece), Bitboard(us)).0
            } else {
                attacks::rook_attacks(square(piece), Bitboard(us)).0
            };
            if moves & piece != 0
                || (moves & !covered == 0 && !Bitboard(covered).contains(defender))
            {
                return 0;
            }
        }
        // Drive the king to the edge and bring our king closer.
        let edge = defender
            .file()
            .to_u32()
            .min(7 - defender.file().to_u32())
            .min(defender.rank().to_u32().min(7 - defender.rank().to_u32()));
        let score =
            if QUEEN { 2400 } else { 2000 } - 64 * edge as i32 - 8 * king.distance(defender) as i32;
        if attacking { score } else { -score }
    }
}

impl Evaluator for RookDuel {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let us = if white { b.white } else { b.black };
        let target = square(b.rooks & !us);
        let adjacent = attacks::king_attacks(target).0 & b.kings;
        // Capturing a protected rook just trades down to bare kings.
        if adjacent & !us == 0
            && (adjacent & us != 0
                || attacks::rook_attacks(target, Bitboard(b.white | b.black)).0 & us & b.rooks != 0)
        {
            1800
        } else {
            0
        }
    }
}

impl Evaluator for MinorDuel {
    fn eval(&self, _: &EvalBoard, _: bool) -> i32 {
        // Mate requires cooperation or a trapped king. Any trade draws.
        0
    }
}

impl Evaluator for OppositeBishopsPawn {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        // The defender can usually sacrifice the bishop for the lone pawn.
        let us = if white { b.white } else { b.black };
        if b.pawns & us == 0 {
            return 0;
        }
        let push = if white { b.pawns << 8 } else { b.pawns >> 8 };
        let captures = pawn_attacks(b.pawns, white) & b.bishops & !us;
        let promotion = (push & !(b.white | b.black) | captures) & 0xff00_0000_0000_00ff;
        if promotion == 0 {
            return 0;
        }
        let occupied = Bitboard((b.white | b.black) & !b.pawns);
        let bishop = square(b.bishops & !us);
        let king = square(b.kings & !us);
        let guarded = attacks::bishop_attacks(bishop, occupied).0
            | (attacks::king_attacks(king).0
                & !(attacks::king_attacks(square(b.kings & us)).0
                    | attacks::bishop_attacks(square(b.bishops & us), occupied).0));
        if promotion & !guarded != 0 { 1800 } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Evaluator, EvaluatorId::*, bitboard::board, chess_init};

    #[test]
    fn bare_king_can_capture_or_be_stalemated() {
        let loose = board("7k/6R1/8/8/8/8/8/K7");
        let guarded = board("5k2/6R1/7K/8/8/8/8/8");
        let stalemate = board("7k/5Q2/6K1/8/8/8/8/8");
        let state = chess_init();
        assert_eq!(loose.evaluator_id(), LoneRook);
        assert_eq!(stalemate.evaluator_id(), LoneQueen);
        assert_eq!(state.eval(&loose, false), 0);
        assert!(state.eval(&loose, true) > 0);
        assert!(state.eval(&guarded, false) < 0);
        assert_eq!(state.eval(&stalemate, false), 0);
    }

    #[test]
    fn rook_trade_or_free_rook() {
        let state = chess_init();
        assert!(state.eval(&board("r6k/8/8/8/8/8/8/R6K"), true) > 0);
        assert_eq!(state.eval(&board("rk6/8/8/8/8/8/8/R6K"), true), 0);
        assert_eq!(state.eval(&board("r6k/8/8/8/K7/8/8/R7"), true), 0);
        assert!(matches!(
            board("q6k/8/8/8/8/8/8/Q6K").evaluator_id(),
            General(_)
        ));
    }

    #[test]
    fn lone_pawn_needs_a_safe_promotion() {
        let safe = board("2b4k/P7/8/8/8/8/8/2B4K");
        let guarded = board("7k/Pb6/8/8/8/8/8/2B4K");
        let black = board("2b4k/8/8/8/8/8/p7/2B4K");
        let state = chess_init();
        assert_eq!(safe.evaluator_id(), OppositeBishopsPawn);
        assert!(state.eval(&safe, true) > 0);
        assert_eq!(state.eval(&safe, true), state.eval(&black, false));
        assert_eq!(state.eval(&guarded, true), 0);
        assert_eq!(state.eval(&safe, false), 0);
    }

    #[test]
    fn minor_duels_are_heuristic_draws() {
        for fen in ["n6k/8/8/8/8/8/8/N6K", "b6k/8/8/8/8/8/8/N6K"] {
            let b = board(fen);
            assert_eq!(b.evaluator_id(), MinorDuel);
            assert_eq!(chess_init().eval(&b, true), 0);
        }
    }
}
