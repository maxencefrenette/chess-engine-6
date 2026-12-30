use super::*;
use crate::{bitboard::pawn_attacks, see::See};
use shakmaty::{Bitboard, attacks};

impl Side {
    // Only remove targets attacked exclusively by a pinned piece. A slider
    // or pawn may still capture along the line between the king and pinner.
    #[inline(never)]
    fn pinned_targets(&self, b: &EvalBoard, them: &Self, pinned: u64, white: bool) -> u64 {
        let mut forbidden = 0;
        for sq in Bitboard(pinned) {
            let occupied = Bitboard(self.own | them.own);
            let piece = 1u64 << sq as u32;
            let moves = if piece & b.pawns != 0 {
                pawn_attacks(piece, white)
            } else if piece & b.knights != 0 {
                attacks::knight_attacks(sq).0
            } else if piece & b.bishops != 0 {
                attacks::bishop_attacks(sq, occupied).0
            } else if piece & b.rooks != 0 {
                attacks::rook_attacks(sq, occupied).0
            } else {
                attacks::queen_attacks(sq, occupied).0
            };
            forbidden |= moves & !attacks::ray(self.king, sq).0;
        }
        forbidden & !self.twice
    }

    // For a single attacker, estimate one recapture from the existing maps.
    // This overlooks hidden sliders. Search the full exchange on multiply
    // attacked, defended squares and on promotion captures.
    #[inline(always)]
    fn capture_gain<const QUEENLESS: bool>(
        &self,
        b: &EvalBoard,
        them: &Self,
        white: bool,
        targets: u64,
    ) -> i32 {
        if targets == 0 {
            return 0;
        }
        let [pawn, knight, bishop, rook, _, _] = self.moves;
        if targets & ((self.twice & them.all) | (pawn & 0xff00_0000_0000_00ff)) != 0 {
            return See([1, 3, 3, 5, 9]).capture_bonus(b, white, targets, them.all);
        }
        // Check gains in descending order, in nominal pawn units.
        let loose = !them.all;
        let knights_bishops = knight | bishop;
        let queens = if QUEENLESS { 0 } else { targets & b.queens };
        if queens != 0 {
            if queens & loose != 0 {
                return 9;
            }
            if queens & pawn != 0 {
                return 8;
            }
            if queens & knights_bishops != 0 {
                return 6;
            }
        }
        let rooks = targets & b.rooks;
        if rooks & loose != 0 {
            return 5;
        }
        if (rooks & pawn) | (queens & rook) != 0 {
            return 4;
        }
        let minors = targets & (b.bishops | b.knights);
        if minors & loose != 0 {
            return 3;
        }
        if (minors & pawn) | (rooks & knights_bishops) != 0 {
            return 2;
        }
        i32::from(targets & loose != 0)
    }

    pub(super) fn exchanges<const QUEENLESS: bool>(
        &self,
        b: &EvalBoard,
        them: &Self,
        white: bool,
        pinned: u64,
        checkers: u64,
    ) -> (i32, i32) {
        // The side to move must answer check. A double check permits only king moves.
        // The opponent's potential reply is just a pressure estimate.
        let mut targets = self.all & them.own & !b.kings;
        if targets != 0 && pinned != 0 {
            targets &= !self.pinned_targets(b, them, pinned, white);
        }
        if checkers != 0 {
            let king_takes = self.zone & !them.all;
            targets &= if checkers.is_power_of_two() {
                checkers | king_takes
            } else {
                king_takes
            };
        }
        let won = self.capture_gain::<QUEENLESS>(b, them, white, targets);
        let lost = them.capture_gain::<QUEENLESS>(b, self, !white, them.all & self.own & !b.kings);

        (won, lost)
    }

    #[inline(always)]
    pub(super) fn threats<const QUEENLESS: bool>(
        &self,
        b: &EvalBoard,
        them: &Self,
        white: bool,
        x: &mut Weights,
    ) {
        let queens = if QUEENLESS { 0 } else { b.queens };
        let [p, n, bish, r, _, _] = self.moves;
        let targets = them.own & !b.kings;
        let pieces = targets & !b.pawns;
        let weak = !them.all | (self.twice & !them.twice & !them.moves[0]);
        let loose = targets & !them.all;
        x.pawn_threat = count(p & pieces);
        x.minor_threat = count((n | bish) & (b.rooks | queens) & pieces);
        x.rook_threat = count(r & pieces & queens);
        x.loose_pieces = count(pieces & !them.all);
        x.hanging = count(self.all & loose & pieces);
        x.weak_pawns = count(weak & them.pawns);
        x.threatened_pawns = count(them.pawns & self.all);
        x.overloaded = count(self.all & weak & them.all & pieces);
        let free = rel_shift(self.pawns, white)
            & !(self.own | them.own | them.moves[0])
            & (self.all | !them.all);
        x.pawn_push = count(pawn_attacks(free, white) & pieces);
        for (i, pieces) in [b.pawns, b.knights, b.bishops, b.rooks, queens]
            .into_iter()
            .enumerate()
        {
            x.undefended[i] = count(pieces & loose);
            x.weak[i] = count(pieces & targets & weak & self.all);
        }
        x.safe_mobility[0] = count(free);
        x.safe_mobility[5] = count(self.zone & !self.own & !them.all);
    }
}
