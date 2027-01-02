//! Route by board geometry and material alone, independently of the trained weights.
use crate::{
    ActivityId::{self, *},
    EvalBoard, EvaluatorId, SinglePawnId, draw,
};

impl EvalBoard {
    pub fn evaluator_id(&self) -> EvaluatorId {
        if draw::insufficient_material(self) {
            return EvaluatorId::Draw;
        }
        let count = (self.white | self.black).count_ones();
        if count >= 26 {
            return EvaluatorId::Activity(self.opening());
        }
        if let Some(id) = self.specialized_endgame(count) {
            return id;
        }
        let balance = self.material_balance();
        let gap = balance.unsigned_abs();
        if gap >= 5
            && let Some(id) = self.conversion(balance)
        {
            return id;
        }
        match count {
            0..=8 if self.queens == 0 => EvaluatorId::Activity(SmallQueenless),
            0..=8 => EvaluatorId::Activity(SmallQueens),
            9..=16 if self.queens == 0 => EvaluatorId::Activity(EndQueenless),
            9..=16 => EvaluatorId::Activity(EndQueens),
            _ => EvaluatorId::Activity(self.middlegame(gap)),
        }
    }

    fn pawnless(&self, count: u32) -> Option<EvaluatorId> {
        if count > 5 || !self.standard_kings_and_pawns() {
            return None;
        }
        if count == 3 {
            return Some(if self.rooks != 0 {
                EvaluatorId::KRvK
            } else {
                EvaluatorId::KQvK
            });
        }
        if self.queens | self.rooks == 0 {
            if count == 4 && self.knights.count_ones() == 2 && !self.one_each(self.knights) {
                return Some(EvaluatorId::KNNvK);
            }
            if count == 5 {
                let minors = self.knights | self.bishops;
                let pair = match (self.white & minors).count_ones() {
                    1 => self.black,
                    2 => self.white,
                    _ => return None,
                };
                return match (
                    (self.bishops & pair).count_ones(),
                    self.bishops & !pair != 0,
                ) {
                    (2, true) => Some(EvaluatorId::KBBvKB),
                    (1, true) => Some(EvaluatorId::KBNvKB),
                    (1, false) => Some(EvaluatorId::KBNvKN),
                    _ => None,
                };
            }
        }
        if count == 5 {
            let bishop = self.bishops != 0;
            if !bishop && self.knights == 0 {
                return None;
            }
            return if self.one_each(self.rooks) {
                Some(if bishop {
                    EvaluatorId::KRBvKR
                } else {
                    EvaluatorId::KRNvKR
                })
            } else if self.one_each(self.queens) {
                Some(if bishop {
                    EvaluatorId::KQBvKQ
                } else {
                    EvaluatorId::KQNvKQ
                })
            } else {
                None
            };
        }
        if self.one_each(self.queens) {
            return Some(EvaluatorId::KQvKQ);
        }
        if self.queens != 0 || self.white.count_ones() != 2 || self.black.count_ones() != 2 {
            return None;
        }
        match self.rooks.count_ones() {
            2 => Some(EvaluatorId::KRvKR),
            1 if self.bishops != 0 => Some(EvaluatorId::KRvKB),
            1 => Some(EvaluatorId::KRvKN),
            0 => Some(EvaluatorId::MinorDuel),
            _ => None,
        }
    }

    fn specialized_endgame(&self, count: u32) -> Option<EvaluatorId> {
        use EvaluatorId::Activity;
        if count > 20 || (count > 16 && self.queens != 0) {
            return None;
        }
        if self.pawns == 0 {
            return self.pawnless(count);
        }
        if !self.standard_kings_and_pawns() {
            return None;
        }
        let minors = self.bishops | self.knights;
        if self.queens != 0 {
            return self.queen_ending(count, minors).map(Activity);
        }
        if count <= 6
            && self.pawns.is_power_of_two()
            && let Some(id) = self.single_pawn(minors)
        {
            return Some(EvaluatorId::SinglePawn(id));
        }

        let pieces = self.rooks | minors;
        if pieces == 0 {
            return Some(if count == 3 {
                EvaluatorId::KPvK
            } else {
                Activity(Pawns)
            });
        }
        if count <= 8 && pieces.is_power_of_two() {
            return Some(Activity(if self.rooks != 0 {
                let defender = if self.white & self.rooks == 0 {
                    self.white
                } else {
                    self.black
                };
                if (defender & self.pawns).count_ones() < 2 {
                    return None;
                }
                RookVsKing
            } else if self.bishops != 0 {
                BishopVsKing
            } else {
                KnightVsKing
            }));
        }

        if self.one_each(self.rooks) && minors == 0 {
            return Some(match count {
                5 if self.rook_fortress() => EvaluatorId::RookFortress,
                5 => Activity(KRPvKR),
                6 if self.one_each(self.pawns) => Activity(KRPvKRP),
                6 => Activity(KRPPvKR),
                7..=8 => {
                    let white = (self.white & self.pawns).count_ones();
                    let black = count - 4 - white;
                    Activity(match (count, white.min(black)) {
                        (7, 0) => KRPPPvKR,
                        (7, _) => KRPPvKRP,
                        (_, 0) => KRPPPPvKR,
                        (_, 1) => KRPPPvKRP,
                        _ => KRPPvKRPP,
                    })
                }
                _ => Activity(Rooks),
            });
        }
        if self.rooks == 0 && self.one_each(minors) {
            return Some(self.minor_ending(count));
        }
        if count > 16 {
            return None;
        }
        if minors.is_power_of_two() {
            return self.rook_vs_minor(minors, count);
        }
        // Equal non-pawn material on the two sides. Bishops and knights
        // can be exchanged within a family without changing its model.
        let pairs =
            |mask: u64| (mask & self.white).count_ones() == (mask & self.black).count_ones();
        if !pairs(self.rooks) || !pairs(minors) {
            return None;
        }
        Some(Activity(
            match (self.rooks.count_ones(), minors.count_ones()) {
                (4, 0) => TwoRooks,
                (2, 2) => RookAndMinor,
                (4, 2) => TwoRooksAndMinor,
                (0, 4) => TwoMinors,
                (2, 4) => RookAndTwoMinors,
                _ => return None,
            },
        ))
    }

    fn minor_ending(&self, count: u32) -> EvaluatorId {
        let (few, many) = match self.bishops.count_ones() {
            0 => (KnightsFew, Knights),
            1 => (BishopKnightFew, BishopKnight),
            _ if self.opposite_bishops() => {
                if count == 5 {
                    return EvaluatorId::KBPvKB;
                }
                let us = (self.white & self.pawns).count_ones();
                let them = (self.black & self.pawns).count_ones();
                if self.quiet_opposite_bishops((us.max(them), us.min(them))) {
                    return EvaluatorId::QuietOppositeBishops;
                }
                (BishopsOppositeFew, BishopsOpposite)
            }
            _ => (BishopsSameFew, BishopsSame),
        };
        EvaluatorId::Activity(if count <= 8 { few } else { many })
    }

    #[inline(never)]
    fn queen_ending(&self, count: u32, minors: u64) -> Option<ActivityId> {
        if self.one_each(self.queens) {
            if self.rooks | minors == 0 {
                return Some(if count <= 8 { QueensFew } else { Queens });
            }
            if (self.rooks == 0 || minors == 0) && self.one_each(self.rooks | minors) {
                return Some(QueenAndPiece);
            }
        }
        (minors == 0
            && self.queens.is_power_of_two()
            && self.rooks.is_power_of_two()
            && self.one_each(self.queens | self.rooks))
        .then_some(QueenVsRook)
    }

    fn single_pawn(&self, minors: u64) -> Option<SinglePawnId> {
        use SinglePawnId::*;
        let us = if self.pawns & self.white != 0 {
            self.white
        } else {
            self.black
        };
        if self.rooks == 0 {
            return (minors.is_power_of_two() && minors & us == 0)
                .then_some(if self.bishops != 0 { KBvKP } else { KNvKP });
        }
        if !(self.rooks & !us).is_power_of_two() {
            return None;
        }
        match (self.rooks & us, minors & us, minors & !us) {
            (0, 0, 0) => Some(KRvKP),
            (0, ours, 0) if ours.is_power_of_two() => {
                Some(if self.bishops != 0 { KBPvKR } else { KNPvKR })
            }
            (rook, 0, theirs) if rook.is_power_of_two() && theirs.is_power_of_two() => {
                Some(if self.bishops != 0 { KRBvKRP } else { KRNvKRP })
            }
            _ => None,
        }
    }

    fn rook_vs_minor(&self, minor: u64, count: u32) -> Option<EvaluatorId> {
        let us = if self.white & minor != 0 {
            self.white
        } else {
            self.black
        };
        if !(self.rooks & !us).is_power_of_two() || (self.rooks & us).count_ones() > 1 {
            return None;
        }
        let (few, many) = match (self.rooks & us != 0, self.bishops != 0) {
            (false, true) => (RookVsBishopFew, RookVsBishop),
            (false, false) => (RookVsKnightFew, RookVsKnight),
            (true, true) => (RookBishopVsRookFew, RookBishopVsRook),
            (true, false) => (RookKnightVsRookFew, RookKnightVsRook),
        };
        Some(EvaluatorId::Activity(if count <= 8 { few } else { many }))
    }

    fn opposite_bishops(&self) -> bool {
        (self.bishops & 0x55aa_55aa_55aa_55aa).is_power_of_two()
    }

    fn one_each(&self, pieces: u64) -> bool {
        (pieces & self.white).is_power_of_two() && (pieces & self.black).is_power_of_two()
    }

    pub(super) fn standard_kings_and_pawns(&self) -> bool {
        self.pawns & 0xff00_0000_0000_00ff == 0
            && self.one_each(self.kings)
            && (self.white & self.pawns).count_ones() <= 8
            && (self.black & self.pawns).count_ones() <= 8
    }

    fn opening(&self) -> ActivityId {
        let gap = self.material_balance();
        let pawns = (self.pawns & self.white).count_ones() as i32
            - (self.pawns & self.black).count_ones() as i32;
        if gap != pawns {
            OpeningPieceGap
        } else if pawns != 0 {
            OpeningPawnGap
        } else {
            OpeningEqual
        }
    }

    fn middlegame(&self, gap: u32) -> ActivityId {
        match (self.queens == 0, gap >= 2) {
            (true, false) => MiddleQueenlessClose,
            (true, true) => MiddleQueenlessWide,
            (false, false) => MiddleQueensClose,
            (false, true) => MiddleQueensWide,
        }
    }

    pub(super) fn material_balance(&self) -> i32 {
        let balance = |pieces: u64| {
            (pieces & self.white).count_ones() as i32 - (pieces & self.black).count_ones() as i32
        };
        balance(self.pawns)
            + 3 * balance(self.knights | self.bishops)
            + 5 * balance(self.rooks)
            + 9 * balance(self.queens)
    }
}
