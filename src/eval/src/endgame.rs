//! Small endgames scored directly, without extracting general evaluation features.
use crate::{
    EvalBoard, Evaluator,
    bitboard::{edge_distance, orient, passed_pawns, pawn_attacks, square},
};
use shakmaty::{Bitboard, File, Rank, Square, attacks};

pub(super) struct LoneMajor<const QUEEN: bool>;
pub(super) struct MajorDuel<const QUEEN: bool>;
pub(super) struct MajorPlusMinor<const QUEEN: bool, const BISHOP: bool>;
pub(super) struct LikelyDraw;
pub(super) struct Conversion<const QUEEN: bool>;
pub(super) struct OppositeBishopsPawn;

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
        if !attacking && bare_king_draw::<QUEEN>(defender, king, piece, 0, 0) {
            return 0;
        }
        let edge = edge_distance(defender);
        let score =
            if QUEEN { 2400 } else { 2000 } - 64 * edge as i32 - 8 * king.distance(defender) as i32;
        if attacking { score } else { -score }
    }
}

// Once the last defending piece is gone the king may still capture the
// major piece, or have no legal moves. Remove it from the sliding rays.
fn bare_king_draw<const QUEEN: bool>(
    defender: Square,
    king: Square,
    major: u64,
    bishop: u64,
    knight: u64,
) -> bool {
    let occupied = Bitboard(Bitboard::from_square(king).0 | major | bishop | knight);
    let mut covered = attacks::king_attacks(king).0;
    if bishop != 0 {
        covered |= attacks::bishop_attacks(square(bishop), occupied).0;
    }
    if knight != 0 {
        covered |= attacks::knight_attacks(square(knight)).0;
    }
    let moves = attacks::king_attacks(defender).0 & !covered;
    if moves & major != 0 {
        return true;
    }
    covered |= major_attacks::<QUEEN>(square(major), occupied);
    moves & !covered == 0 && !Bitboard(covered).contains(defender)
}

fn major_attacks<const QUEEN: bool>(from: Square, occupied: Bitboard) -> u64 {
    if QUEEN {
        attacks::queen_attacks(from, occupied).0
    } else {
        attacks::rook_attacks(from, occupied).0
    }
}

fn wins_major<const QUEEN: bool>(b: &EvalBoard, us: u64) -> bool {
    let defender = square(b.kings & !us);
    let target = (b.queens | b.rooks) & !us;
    if attacks::king_attacks(defender).0 & target != 0 {
        return false;
    }
    let king = square(b.kings & us);
    let major = (b.queens | b.rooks) & us;
    let to = square(target);
    let occupied = Bitboard(b.white | b.black);
    let wins = |king, major, bishop, knight| {
        !bare_king_draw::<QUEEN>(defender, king, major, bishop, knight)
    };
    (major_attacks::<QUEEN>(to, occupied) & major != 0 && wins(king, target, b.bishops, b.knights))
        || (attacks::king_attacks(king).0 & target != 0 && wins(to, major, b.bishops, b.knights))
        || (b.bishops != 0
            && attacks::bishop_attacks(to, occupied).0 & b.bishops != 0
            && wins(king, major, target, 0))
        || (b.knights != 0
            && attacks::knight_attacks(to).0 & b.knights != 0
            && wins(king, major, 0, target))
}

impl<const QUEEN: bool> Evaluator for MajorDuel<QUEEN> {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let us = if white { b.white } else { b.black };
        if wins_major::<QUEEN>(b, us) { 1800 } else { 0 }
    }
}

impl<const QUEEN: bool, const BISHOP: bool> Evaluator for MajorPlusMinor<QUEEN, BISHOP> {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let extra = b.bishops | b.knights;
        let us = if b.white & extra != 0 {
            b.white
        } else {
            b.black
        };
        let attacking = (b.white == us) == white;
        if attacking && wins_major::<QUEEN>(b, us) {
            return 1800;
        }
        // A rook and bishop can press when the weaker king is boxed in.
        // A defending queen usually has enough counterplay with checks.
        let pressure = if BISHOP && !QUEEN {
            let defender = square(b.kings & !us);
            let edge = edge_distance(defender);
            let close = defender.distance(square(b.kings & us)) <= 2;
            if edge == 0 && close {
                80
            } else {
                [44, 30, 24, 20][edge as usize]
            }
        } else {
            16
        };
        if attacking { pressure } else { -pressure }
    }
}

// The material edge is already decisive in these quiet endings. Keep a
// gradient for progress, without assigning a tablebase or mate score.
impl<const QUEEN: bool> Evaluator for Conversion<QUEEN> {
    fn eval(&self, board: &EvalBoard, white: bool) -> i32 {
        let balance = board.material_balance();
        let ahead = balance > 0;
        let us = if ahead { board.white } else { board.black };
        let edge = edge_distance(square(board.kings & !us));
        // A crowded board leaves more counterplay, especially in queen endings.
        let pieces = (board.white | board.black).count_ones() as i32;
        let score = if QUEEN {
            655 + 8 * balance.abs() - 6 * pieces
        } else {
            520 + 30 * balance.abs() - 2 * pieces
        } - 5 * edge as i32;
        if ahead == white { score } else { -score }
    }
}

impl EvalBoard {
    // Keep the full model for checks, threats to the material advantage,
    // immediate promotions and positions where the weaker side has a queen.
    pub(super) fn conversion(&self, balance: i32) -> Option<crate::EvaluatorId> {
        let white = balance > 0;
        let (us, them) = if white {
            (self.white, self.black)
        } else {
            (self.black, self.white)
        };
        if (self.pawns == 0 && balance.abs() < 7)
            || them & self.queens != 0
            || us & (self.queens | self.rooks) == 0
            || !self.standard_kings_and_pawns()
        {
            return None;
        }
        let pawns = them & self.pawns;
        if orient(!white)(pawns) >> 48 != 0 {
            return None;
        }
        // An eight-pawn lead still leaves a rook's worth of material
        // after losing a minor. Always check for attacks on the major pieces.
        let pieces = us
            & if balance.abs() >= 8 {
                self.kings | self.queens | self.rooks
            } else {
                !self.pawns
            };
        let zone = attacks::king_attacks(square(them & self.kings)).0;
        if pieces & (zone | pawn_attacks(pawns, !white)) != 0 {
            return None;
        }
        let occupied = Bitboard(us | them);
        for knight in Bitboard(them & self.knights) {
            if attacks::knight_attacks(knight).0 & pieces != 0 {
                return None;
            }
        }
        for bishop in Bitboard(them & self.bishops) {
            if attacks::bishop_attacks(bishop, occupied).0 & pieces != 0 {
                return None;
            }
        }
        for rook in Bitboard(them & self.rooks) {
            if attacks::rook_attacks(rook, occupied).0 & pieces != 0 {
                return None;
            }
        }
        Some(if self.queens != 0 {
            crate::EvaluatorId::QueenConversion
        } else {
            crate::EvaluatorId::RookConversion
        })
    }
}

impl Evaluator for LikelyDraw {
    fn eval(&self, _: &EvalBoard, _: bool) -> i32 {
        // This is a heuristic. Keep it separate from insufficient material.
        0
    }
}

impl EvalBoard {
    // KR+P vs KR. The defending king blockades the pawn, holds the
    // corner against a rook pawn, or has a sixth-rank barrier (Philidor).
    pub(super) fn rook_fortress(&self) -> bool {
        let white = self.pawns & self.white != 0;
        let relative = orient(white);
        let us = relative(if white { self.white } else { self.black });
        let them = relative(self.white | self.black) ^ us;
        let pawns = relative(self.pawns);
        let pawn = square(pawns);
        let king = square(relative(self.kings) & us);
        let defender = square(relative(self.kings) & them);
        let rook = relative(self.rooks) & us;
        let other = relative(self.rooks) & them;
        let goal = Square::from_coords(pawn.file(), Rank::Eighth);
        let near = defender.distance(goal) <= 1;
        let corner = near
            && matches!(pawn.file(), File::A | File::H)
            && (pawn.rank() != Rank::Seventh || defender == goal);
        let barrier = near
            && square(other).rank() == Rank::Sixth
            && king.rank() < Rank::Sixth
            && pawn.rank() < Rank::Sixth;
        let blockade = defender.file() == pawn.file()
            && defender.rank() > pawn.rank()
            && defender != goal
            && (defender == square(pawns << 8) || king.distance(defender) > 2);
        if !(corner || barrier || blockade) {
            return false;
        }
        // A loose rook or a check can overturn the positional draw.
        let occupied = Bitboard(us | them);
        let attacks = attacks::rook_attacks(square(rook), occupied).0
            | attacks::king_attacks(king).0
            | pawn_attacks(pawns, true);
        let replies =
            attacks::rook_attacks(square(other), occupied).0 | attacks::king_attacks(defender).0;
        attacks & them == 0 && replies & (us ^ pawns) == 0
    }

    // Opposite bishops can hold most balanced positions without a passer.
    // Stay with the learned evaluator if a capture could break the blockade.
    pub(super) fn quiet_opposite_bishops(&self, counts: (u32, u32)) -> bool {
        if !matches!(counts, (1, 1) | (2, 2) | (3, 3)) {
            return false;
        }
        let white = self.pawns & self.white;
        let black = self.pawns & self.black;
        let single = counts.0 == 1;
        // Even separated pawns rarely win one on one, unless far advanced.
        if !(single && white >> 40 == 0 && black << 40 == 0)
            && (passed_pawns(white, black) != 0
                || passed_pawns(black.swap_bytes(), white.swap_bytes()) != 0)
        {
            return false;
        }
        let quiet = |us, them, white| {
            let attacks = attacks::king_attacks(square(us & self.kings)).0
                | pawn_attacks(us & self.pawns, white);
            if single {
                attacks & them & self.bishops == 0
            } else {
                let bishop = square(us & self.bishops);
                let rays = attacks::bishop_attacks(bishop, Bitboard(us | them)).0;
                (attacks | rays) & them == 0
            }
        };
        quiet(self.white, self.black, true) && quiet(self.black, self.white, false)
    }
}

impl Evaluator for OppositeBishopsPawn {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        // The defender can usually sacrifice the bishop for the lone pawn.
        let us = if white { b.white } else { b.black };
        if b.pawns & us == 0 {
            return 0;
        }
        let king = b.kings & us;
        let zone = attacks::king_attacks(square(king)).0;
        let defender = attacks::king_attacks(square(b.kings & !us)).0;
        let bishop = b.bishops & !us;
        let captures = pawn_attacks(b.pawns, white) & bishop;
        let push = if white { b.pawns << 8 } else { b.pawns >> 8 };
        let promotion = (push & !(b.white | b.black) | captures) & 0xff00_0000_0000_00ff;
        if promotion != 0 {
            let occupied = Bitboard((b.white | b.black) & !b.pawns);
            let attacks = attacks::bishop_attacks(square(bishop), occupied).0;
            let support = zone | attacks::bishop_attacks(square(b.bishops & us), occupied).0;
            // A push cannot leave our king in check. Capturing the checking
            // bishop on the promotion square also resolves the check.
            let legal = if attacks & king == 0 {
                promotion
            } else {
                promotion & bishop
            };
            if legal & !attacks & (!defender | support) != 0 {
                return 1800;
            }
        }
        // Winning the bishop gives chances, but the pawn may still fall.
        if zone & bishop & !defender != 0 {
            300
        } else if captures != 0 {
            64
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Evaluator, EvaluatorId::*, bitboard::board, test_state};

    #[test]
    fn bare_king_can_capture_or_be_stalemated() {
        let loose = board("7k/6R1/8/8/8/8/8/K7");
        let guarded = board("5k2/6R1/7K/8/8/8/8/8");
        let stalemate = board("7k/5Q2/6K1/8/8/8/8/8");
        let state = test_state();
        assert_eq!(loose.evaluator_id(), KRvK);
        assert_eq!(stalemate.evaluator_id(), KQvK);
        assert_eq!(state.eval(&loose, false), 0);
        assert!(state.eval(&loose, true) > 0);
        assert!(state.eval(&guarded, false) < 0);
        assert_eq!(state.eval(&stalemate, false), 0);
    }

    #[test]
    fn rook_trade_or_free_rook() {
        let state = test_state();
        assert!(state.eval(&board("r6k/8/8/8/8/8/8/R6K"), true) > 0);
        assert_eq!(state.eval(&board("rk6/8/8/8/8/8/8/R6K"), true), 0);
        assert_eq!(state.eval(&board("r6k/8/8/8/K7/8/8/R7"), true), 0);
        let loose = board("8/8/3r4/2K5/R7/k7/8/8");
        assert_eq!(state.eval(&loose, false), 0);
        assert_eq!(state.eval(&loose, true), 0);
    }

    #[test]
    fn check_for_stalemate_after_capturing_the_last_piece() {
        let state = test_state();
        for (fen, id) in [
            ("8/8/8/8/8/8/2KQ1q2/7k", KQvKQ),
            ("5r1k/1R3K2/8/8/8/8/8/8", KRvKR),
        ] {
            let b = board(fen);
            assert_eq!(b.evaluator_id(), id);
            assert_eq!(state.eval(&b, true), 0);
        }
        let free = board("q6k/8/8/8/8/8/8/Q6K");
        assert!(state.eval(&free, true) > 0);
    }

    #[test]
    fn major_and_minor_can_win_the_major_or_apply_pressure() {
        let state = test_state();
        for (fen, id) in [
            ("7k/8/8/3r4/8/1B6/8/R3K3", KRBvKR),
            ("7k/8/8/3r4/8/2N5/8/R3K3", KRNvKR),
            ("7k/8/8/3q4/8/1B6/8/1Q2K3", KQBvKQ),
            ("7k/8/8/3q4/8/2N5/8/1Q2K3", KQNvKQ),
        ] {
            let b = board(fen);
            assert_eq!(b.evaluator_id(), id);
            assert!(state.eval(&b, true) > 1000);
            assert!((-100..0).contains(&state.eval(&b, false)));
        }
        let stalemate = board("3k4/6R1/3N4/4r3/4K3/8/8/8");
        assert!(state.eval(&stalemate, true) < 100);
    }

    #[test]
    fn quiet_conversions_favor_the_side_with_the_material_edge() {
        for (fen, id, white) in [
            ("6k1/8/8/8/8/p7/8/R2QK3", QueenConversion, true),
            ("6k1/8/8/8/8/8/8/R2QK3", QueenConversion, true),
            ("6k1/8/8/8/8/8/P7/3QK3", QueenConversion, true),
            ("3qk3/p7/8/8/8/8/8/6K1", QueenConversion, false),
            ("6k1/8/8/8/8/8/P7/3RK3", RookConversion, true),
            ("3rk3/p7/8/8/8/8/8/6K1", RookConversion, false),
            ("6k1/p7/8/8/8/8/P7/3RK3", RookConversion, true),
            ("6k1/pppppppp/8/8/8/8/PPPPPPPP/3RK3", RookConversion, true),
            ("6k1/8/8/8/2p5/3B4/P7/3RK3", RookConversion, true),
        ] {
            let b = board(fen);
            assert_eq!(b.evaluator_id(), id);
            let score = test_state().eval(&b, white);
            assert!(score > 0);
            assert_eq!(test_state().eval(&b, !white), -score);
        }
    }

    #[test]
    fn counterplay_keeps_the_full_evaluator() {
        for fen in [
            "6k1/8/8/8/8/8/p7/3QK3",      // promotion
            "6k1/8/8/8/2p5/3Q4/8/4K3",    // pawn attacks the queen
            "6k1/8/8/8/8/2n5/P7/3QK3",    // knight fork
            "6k1/8/8/8/6b1/8/P7/3QK3",    // bishop attacks the queen
            "4r1k1/8/8/8/8/8/PPP5/3QK3",  // check
            "q5k1/8/8/8/8/8/PP6/R2QK3",   // queen counterplay
            "6k1/pp6/8/8/8/8/P7/3RK3",    // less than a rook ahead
            "6k1/7p/8/8/2p5/3B4/P7/3RK3", // losing the bishop cuts the lead below five
        ] {
            assert!(
                !matches!(board(fen).evaluator_id(), QueenConversion | RookConversion),
                "{fen}"
            );
        }
    }

    #[test]
    fn lone_pawn_needs_a_safe_promotion() {
        let safe = board("2b4k/P7/8/8/8/8/8/2B4K");
        let guarded = board("7k/Pb6/8/8/8/8/8/2B4K");
        let black = board("2b4k/8/8/8/8/8/p7/2B4K");
        let state = test_state();
        assert_eq!(safe.evaluator_id(), KBPvKB);
        assert!(state.eval(&safe, true) > 0);
        assert_eq!(state.eval(&safe, true), state.eval(&black, false));
        assert_eq!(state.eval(&guarded, true), 0);
        assert_eq!(state.eval(&safe, false), 0);
        let checked = board("8/PK6/8/8/8/2k1Bb2/8/8");
        assert_eq!(state.eval(&checked, true), 0);
        let capture = board("1b5k/P7/8/8/8/8/8/1B5K");
        assert!(state.eval(&capture, true) > 1000);
        let loose = board("8/5bK1/2k5/2B5/1P6/8/8/8");
        assert!(state.eval(&loose, true) > 0);
    }

    #[test]
    fn quiet_opposite_bishops_exclude_passers_and_tactical_breaks() {
        for fen in ["2b4k/8/4p3/4P3/8/8/8/2B4K", "2b4k/8/8/p2p4/P2P4/8/8/2B4K"] {
            let b = board(fen);
            assert_eq!(b.evaluator_id(), QuietOppositeBishops, "{fen}");
            assert_eq!(test_state().eval(&b, true), 0);
        }
        for fen in [
            "2b4k/1P6/8/8/4p3/8/8/2B4K",
            "2b4k/8/8/1p3p2/6PP/8/8/2B4K",
            "2b4k/P7/8/8/4p3/8/8/2B4K",
            "2b4k/8/8/4p3/3P4/8/P7/2B4K",
        ] {
            assert!(matches!(board(fen).evaluator_id(), Queenless(_)), "{fen}");
        }
    }

    #[test]
    fn rook_fortresses_require_a_blockade_without_immediate_tactics() {
        for fen in [
            "4k3/8/7r/4K3/4P3/8/R7/8",
            "8/r7/8/4p3/4k3/7R/8/4K3",
            "1k6/7r/3K4/P7/8/8/R7/8",
            "8/8/7r/4k3/4P3/2K5/R7/8",
        ] {
            assert_eq!(board(fen).evaluator_id(), RookFortress, "{fen}");
        }
        for fen in [
            "4k3/8/7r/4K3/4P3/8/7R/8",
            "4k3/7r/8/4K3/4P3/8/R7/8",
            "1k6/P6r/3K4/8/8/8/R7/8",
            "3R4/Pk6/8/8/6r1/8/8/4K3",
        ] {
            assert_eq!(
                board(fen).evaluator_id().name(),
                "endgame/rooks/KRPvKR",
                "{fen}"
            );
        }
    }

    #[test]
    fn minor_duels_are_heuristic_draws() {
        for (fen, id) in [
            ("n6k/8/8/8/8/8/8/N6K", MinorDuel),
            ("b6k/8/8/8/8/8/8/N6K", MinorDuel),
            ("7k/8/8/8/8/8/8/NN5K", KNNvK),
            ("b6k/8/8/8/8/8/8/BB5K", KBBvKB),
            ("b6k/8/8/8/8/8/8/BN5K", KBNvKB),
            ("n6k/8/8/8/8/8/8/BN5K", KBNvKN),
        ] {
            let b = board(fen);
            assert_eq!(b.evaluator_id(), id);
            assert_eq!(test_state().eval(&b, true), 0);
            assert_eq!(test_state().eval(&b, false), 0);
        }
    }
}
