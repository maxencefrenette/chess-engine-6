mod attacks;
mod endgame;
mod geometry;
mod king_safety;
mod material;
mod pawns;
mod routing;
mod threats;

pub(super) use routing::EXPERTS;

use crate::{
    EvalBoard,
    bitboard::orient,
    tables::PieceSquares,
    weights::{N, Weights},
};
use shakmaty::Square;

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;
const CENTER: u64 = 0x0000_0018_1800_0000;
fn count(x: u64) -> i32 {
    x.count_ones() as i32
}
fn adjacent(bits: u64) -> u64 {
    ((bits & !FILE_A) >> 1) | ((bits & !FILE_H) << 1)
}
fn fill(mut bits: u64) -> u64 {
    bits |= bits >> 8;
    bits |= bits >> 16;
    bits |= bits >> 32;
    bits
}
fn files(bits: u64) -> u64 {
    (fill(bits) & 255) * FILE_A
}
fn square(bits: u64) -> Square {
    Square::new(bits.trailing_zeros())
}
fn king(b: &EvalBoard, side: u64) -> Square {
    square(b.kings & side)
}

fn rel_shift(b: u64, w: bool) -> u64 {
    if w { b << 8 } else { b >> 8 }
}
pub(super) struct Features {
    pub values: [i32; N],
    pub expert: usize,
    pub net: i32,
    pub pawns: usize,
}

impl Features {
    pub fn score(&self, weights: &[i32; N]) -> i32 {
        dot(&self.values, weights)
    }
}

pub(super) fn dot(values: &[i32; N], weights: &[i32; N]) -> i32 {
    values.iter().zip(weights).map(|(x, w)| x * w).sum()
}

// Attack maps use absolute squares. Only the pawn and advancement terms
// below flip the board so that the side being scored moves north.
struct Side {
    own: u64,
    pawns: u64,
    king: Square,
    moves: [u64; 6],
    all: u64,
    twice: u64,
    zone: u64,
    pawn_files: u64,
    king_rank: i32,
    king_center_file: i32,
    positional: i32,
}

impl Side {
    fn terms<const QUEENLESS: bool>(
        &mut self,
        b: &EvalBoard,
        them: &Self,
        white: bool,
        x: &mut Weights,
        pst: &PieceSquares,
    ) -> (u64, u64) {
        let open_rooks = self.own & b.rooks & !self.pawn_files;
        x.rook_open = count(open_rooks & !them.pawn_files);
        x.rook_semi_open = count(open_rooks & them.pawn_files);
        self.positional += self.pawns(b, them, white, x, pst);

        self.threats::<QUEENLESS>(b, them, white, x);
        let rel = orient(white);
        x.center_control = count(self.all & CENTER);
        x.space = count(self.all & rel(0xffff_ffff_0000_0000) & !them.moves[0]);
        self.king_safety::<QUEENLESS>(b, them, white, x)
    }
}

#[cfg(test)]
pub(super) fn features(b: &EvalBoard, white: bool) -> Features {
    extract::<false>(b, white, &[[[0; 32]; 4]; 6]).0
}
#[inline(always)]
pub(super) fn extract<const QUEENLESS: bool>(
    b: &EvalBoard,
    white: bool,
    pst: &[PieceSquares; 6],
) -> (Features, i32) {
    // Keep the two feature buffers aligned for the vectorized dot product.
    #[repr(align(32))]
    struct Aligned(Weights);
    let mut a_storage = Aligned(Weights::default());
    let mut d_storage = Aligned(Weights::default());
    let a = &mut a_storage.0;
    let d = &mut d_storage.0;
    let mut us = Side::new::<QUEENLESS>(b, white, a, pst);
    let mut them = Side::new::<QUEENLESS>(b, !white, d, pst);
    us.terms::<QUEENLESS>(b, &them, white, a, &pst[0]);
    let (pinned, checkers) = them.terms::<QUEENLESS>(b, &us, !white, d, &pst[0]);

    let (won, lost) = us.exchanges::<QUEENLESS>(b, &them, white, pinned, checkers);
    a.tempo = 1;
    a.stm_contact_mate = a.contact_mate;
    a.stm_queen_check = a.queen_check;
    a.stm_passer_queens = a.passer_queens;
    a.stm_passed_push = a.passer_advance;
    a.in_check = i32::from(checkers != 0);
    a.capture = won;
    a.capture_two = i32::from(won >= 2);
    a.capture_three = i32::from(won >= 3);
    a.capture_five = i32::from(won >= 5);
    a.capture_queen = i32::from(won >= 8);
    a.reply = lost;
    a.reply_piece = i32::from(lost >= 2);
    a.trade = won.min(lost);
    a.multiple = (a.hanging - 1).max(0);
    a.check_capture = won * a.in_check;
    a.stm_check = i32::from(a.safe_checks > 0);
    a.stm_king = a.king_pressure;
    a.stm_passer = a.passed_free;
    a.stm_promotion = a.promotion_safe;
    a.stm_threat = a.threats;
    a.stm_weak = a.overloaded;
    a.stm_checks = a.safe_checks;
    a.stm_multiple = a.double_threat;
    a.stm_check_type = a.check_types;
    a.stm_passer_safe = a.passer_safe;
    a.stm_passer_threat = d.passer_weak;
    a.stm_hanging = d.hanging;
    let net = material::balance(a, d, won, lost);
    if QUEENLESS {
        a.phase = endgame::conversion(&us, &them, white, won);
    }
    let x = a.as_array();
    let y = d.as_array();
    (
        Features {
            values: std::array::from_fn(|i| x[i] - y[i]),
            expert: routing::expert_index(checkers != 0, won, lost, a.safe_checks, net),
            net,
            pawns: b.pawns.count_ones().min(4) as usize,
        },
        us.positional - them.positional,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::position;

    fn capture(fen: &str) -> i32 {
        let (board, white) = position(fen);
        let weights = Weights {
            capture: 1,
            ..Weights::default()
        };
        features(&board, white).score(weights.as_array())
    }

    #[test]
    fn queenless_terms_replace_development_for_either_side() {
        let pst = &[[[0; 32]; 4]; 6];
        for (fen, expected) in [
            ("7k/8/8/8/p7/8/6P1/3N3K w", [0, 1]),
            ("3n3k/6p1/8/P7/8/8/8/7K b", [0, 1]),
            ("7k/8/8/3p4/8/8/P7/3R3K w", [1, 0]),
        ] {
            let (board, white) = position(fen);
            let (general, _) = extract::<false>(&board, white, pst);
            let (endgame, _) = extract::<true>(&board, white, pst);
            assert_eq!(endgame.values[..2], expected, "{fen}");
            assert_eq!(endgame.values[2..], general.values[2..], "{fen}");
            assert_eq!(endgame.expert, general.expert);
        }
    }

    #[test]
    fn captures_must_address_check() {
        // The rook on a1 can take the queen only when the king is safe.
        assert_eq!(capture("4r2k/8/8/8/q7/8/8/R3K3 w"), 0);
        assert_eq!(capture("4r2k/8/8/8/q7/8/8/R4K2 w"), 9);
        // Capturing the checking bishop is possible until a second piece checks.
        assert_eq!(capture("7k/8/8/8/1b6/8/8/1R2K3 w"), 3);
        assert_eq!(capture("4r2k/8/8/8/1b6/8/8/1R2K3 w"), 0);
    }

    #[test]
    fn black_can_capture_a_checking_pawn() {
        assert_eq!(capture("3rk3/3P4/8/8/8/8/8/7K b"), 1);
        // The rook on a8 cannot take the queen on a5 while the pawn checks.
        assert_eq!(capture("r3k3/3P4/8/Q7/8/8/8/3R3K b"), 0);
    }

    #[test]
    fn pins_restrict_captures_to_the_pin_line() {
        assert_eq!(capture("4r2k/8/8/8/3q4/8/4N3/4K3 w"), 0);
        assert_eq!(capture("4r2k/8/8/8/3q4/8/4N3/5K2 w"), 9);
        assert_eq!(capture("4r2k/8/8/8/8/8/4R3/4K3 w"), 5);
    }

    #[test]
    fn capture_gain_accounts_for_recaptures_and_promotions() {
        assert_eq!(capture("7k/8/4p3/3r4/2P5/8/8/K7 w"), 4);
        assert_eq!(capture("7k/8/4p3/3r4/2P1P3/8/8/K7 w"), 5);
        assert_eq!(capture("4k2r/6P1/8/8/8/8/8/K7 w"), 13);
    }
}
