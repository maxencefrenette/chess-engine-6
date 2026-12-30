//! Sparse, side-relative features shared by evaluation and training.
//! Each index selects a row of learned weights. Keep the row layout stable
//! within a weight version, including features which can occur more than once.
use crate::{
    EvalBoard,
    bitboard::{orient, passed_pawns, pawn_attacks},
    see::See,
};
use shakmaty::{Bitboard, Square, attacks};

use super::layout::*;
mod endgame;
mod threats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Attack,
    Queenless,
    Rooks,
}

impl Profile {
    pub fn rows(self) -> usize {
        match self {
            Self::Attack => PAWN_CONTACT.end,
            Self::Queenless => MATERIAL_BY_PAWNS.end,
            Self::Rooks => ROOK_PAWN_DISTANCE.end,
        }
    }
}

// One list per player. Up to 16 pieces, 8 pawns and 8 rays from the king.
pub(in crate::activity) struct Indices {
    rows: [u16; 128],
    len: usize,
}

impl Indices {
    fn empty() -> Self {
        Self {
            rows: [0; 128],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, index: usize) {
        self.rows[self.len] = index as u16;
        self.len += 1;
    }

    pub fn as_slice(&self) -> &[u16] {
        &self.rows[..self.len]
    }
}

pub(in crate::activity) struct Features {
    /// Side to move first, then the opponent.
    pub sides: [Indices; 2],
    pub material: i32,
    pub capture: i32,
}

impl Features {
    #[inline]
    pub fn extract(board: &EvalBoard, white: bool, profile: Profile) -> Self {
        let mut sides = [Indices::empty(), Indices::empty()];
        let us = Side::new(board, white, profile, &mut sides[0]);
        let them = Side::new(board, !white, profile, &mut sides[1]);
        let capture = us.threats(board, &them, profile, &mut sides[0]);
        them.threats(board, &us, profile, &mut sides[1]);
        Self {
            sides,
            material: us.material - them.material,
            capture,
        }
    }
}

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;

fn count(bits: u64) -> usize {
    bits.count_ones() as usize
}

fn forward(bits: u64, white: bool) -> u64 {
    if white { bits << 8 } else { bits >> 8 }
}

fn square(bits: u64) -> Square {
    Square::new(bits.trailing_zeros())
}

struct Side {
    white: bool,
    own: u64,
    pawns: u64,
    king: Square,
    moves: [u64; 6],
    all: u64,
    twice: u64,
    material: i32,
    diagonal: u64,
    straight: u64,
}

impl Side {
    #[inline(never)]
    fn new(board: &EvalBoard, white: bool, profile: Profile, rows: &mut Indices) -> Self {
        let own = if white { board.white } else { board.black };
        let occupied = Bitboard(board.white | board.black);
        let other = occupied.0 ^ own;
        let king = square(own & board.kings);
        let enemy = square(other & board.kings);
        let pawns = own & board.pawns;
        let attacks = pawn_attacks(pawns, white);
        let zone = attacks::king_attacks(king).0;
        let enemy_zone = attacks::king_attacks(enemy).0;
        let west = (pawns & !FILE_A) >> 1;
        let east = (pawns & !FILE_H) << 1;
        let mut twice = (zone & attacks) | forward(west & east, white);
        let mut all = zone | attacks;
        let mut moves = [attacks, 0, 0, 0, 0, zone];
        let mut material = pawns.count_ones() as i32;

        // Mirror ranks for Black and files for a king on e–h. The second
        // half of each square table is for kings on opposite flanks.
        let flip = if white { 0 } else { 56 } ^ if king as usize & 4 != 0 { 7 } else { 0 };
        let pst = flip ^ (((king as usize ^ enemy as usize) & 4) << 4);
        let relative = orient(white);
        let ours = relative(pawns);
        let passed = passed_pawns(ours, relative(other & board.pawns));
        let adjacent = relative(west | east);
        let supported = relative(attacks);
        let blocked = relative(occupied.0) >> 8;
        for sq in Bitboard(ours) {
            let bit = 1u64 << sq as u32;
            let flags = usize::from(bit & passed != 0)
                | (usize::from(bit & supported != 0) << 1)
                | (usize::from(bit & adjacent != 0) << 2)
                | (usize::from(bit & blocked != 0) << 3);
            rows.push(PIECE_SQUARE.row(sq as usize ^ (pst & !56)));
            rows.push(PAWN_FLAGS.row(sq.rank() as usize * 16 + flags));
        }

        let usable = !(own | pawn_attacks(other & board.pawns, !white));
        let mut add =
            |i: usize, pieces: u64, value: i32, attacks: fn(Square, Bitboard) -> Bitboard| {
                let pieces = own & pieces;
                material += pieces.count_ones() as i32 * value;
                for sq in Bitboard(pieces) {
                    let reachable = attacks(sq, occupied).0;
                    moves[i] |= reachable;
                    twice |= all & reachable;
                    all |= reachable;
                    rows.push(PIECE_SQUARE.row(i * 128 + (sq as usize ^ pst)));
                    let mobility = count(reachable & usable);
                    let pressure = usize::from(reachable & enemy_zone != 0);
                    rows.push(MOBILITY.row((i - 1) * 64 + mobility + 32 * pressure));
                }
            };
        if profile != Profile::Rooks {
            add(1, board.knights, 3, |sq, _| attacks::knight_attacks(sq));
            add(2, board.bishops, 3, attacks::bishop_attacks);
        }
        add(3, board.rooks, 5, attacks::rook_attacks);
        if profile == Profile::Attack {
            add(4, board.queens, 9, attacks::queen_attacks);
        }
        rows.push(PIECE_SQUARE.row(5 * 128 + (king as usize ^ pst)));
        Self {
            white,
            own,
            pawns,
            king,
            moves,
            all,
            twice,
            material,
            diagonal: attacks::bishop_attacks(king, occupied).0,
            straight: attacks::rook_attacks(king, occupied).0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    #[test]
    fn promoted_queens_keep_their_full_material_value() {
        let b = board("4k3/8/8/8/8/8/QQ6/4K3");
        assert_eq!(Features::extract(&b, true, Profile::Attack).material, 18);
        assert_eq!(Features::extract(&b, false, Profile::Attack).material, -18);
    }

    #[test]
    fn blocked_rook_cannot_support_a_passer() {
        let clear = board("4k2r/6p1/8/1P6/8/8/8/1R2K3");
        let blocked = board("4k2r/6p1/8/1P6/8/1K6/8/1R6");
        let supported = |b| {
            let f = Features::extract(b, true, Profile::Rooks);
            let race = f.sides[0]
                .as_slice()
                .iter()
                .find(|&&i| (RACE.start..RACE.end).contains(&usize::from(i)))
                .unwrap();
            race & 8 != 0
        };
        assert!(supported(&clear));
        assert!(!supported(&blocked));
    }

    #[test]
    fn a_capture_with_promotion_stays_in_the_capture_table() {
        let b = board("4k2q/6P1/8/8/8/8/8/4K3");
        let x = Features::extract(&b, true, Profile::Attack);
        assert_eq!(x.capture, 17);
        assert!(
            x.sides[0]
                .as_slice()
                .contains(&(CAPTURE_GAIN.row(15) as u16))
        );
    }

    #[test]
    fn double_check_excludes_a_distant_capture() {
        let b = board("4r2k/8/8/q7/1b6/8/8/R3K3");
        assert_eq!(Features::extract(&b, true, Profile::Attack).capture, 0);
    }

    #[test]
    fn dense_positions_and_pawn_races_fit_their_tables() {
        for (profile, fen) in [
            (
                Profile::Attack,
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
            ),
            (Profile::Attack, "qqqqkqqq/qq6/8/8/8/8/QQ6/QQQQKQQQ"),
            (Profile::Queenless, "4k3/PPPPPPPP/8/8/8/8/8/RBN1KNBR"),
            (Profile::Rooks, "r3k3/PPPPPPPP/8/8/8/8/pppppppp/R3K3"),
        ] {
            let x = Features::extract(&board(fen), true, profile);
            for side in x.sides {
                assert!(
                    side.as_slice()
                        .iter()
                        .all(|&i| usize::from(i) < profile.rows())
                );
            }
        }
    }
}
