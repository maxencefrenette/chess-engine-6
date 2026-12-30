//! Route by board geometry and material alone, independently of the trained weights.
use crate::{
    EvalBoard, EvaluatorId,
    GeneralId::{self, *},
    PawnId,
    QueenlessId::*,
    draw,
};

impl EvalBoard {
    pub fn evaluator_id(&self) -> EvaluatorId {
        if draw::insufficient_material(self) {
            return EvaluatorId::Draw;
        }
        let count = (self.white | self.black).count_ones();
        if count >= 25 {
            return EvaluatorId::General(self.opening());
        }
        if let Some(id) = self.specialized_endgame(count) {
            return id;
        }
        let gap = self.material_gap();
        match count {
            0..=8 => EvaluatorId::General(self.small_endgame(gap)),
            9..=16 => self.endgame(count, gap),
            _ => EvaluatorId::General(self.middlegame(count, gap)),
        }
    }

    fn pawnless(&self, count: u32) -> Option<EvaluatorId> {
        if count > 4 || !self.standard_kings_and_pawns() {
            return None;
        }
        if count == 3 {
            return Some(if self.rooks != 0 {
                EvaluatorId::LoneRook
            } else {
                EvaluatorId::LoneQueen
            });
        }
        if self.queens != 0 || self.white.count_ones() != 2 || self.black.count_ones() != 2 {
            return None;
        }
        match self.rooks.count_ones() {
            2 => Some(EvaluatorId::RookDuel),
            1 if self.bishops != 0 => Some(EvaluatorId::RookBishop),
            1 => Some(EvaluatorId::RookKnight),
            0 if self.knights != 0 => Some(EvaluatorId::MinorDuel),
            _ => None,
        }
    }

    fn specialized_endgame(&self, count: u32) -> Option<EvaluatorId> {
        if self.pawns == 0 {
            return self.pawnless(count);
        }
        if self.queens != 0 || !self.standard_kings_and_pawns() {
            return None;
        }
        let minors = self.bishops | self.knights;
        let id = if self.rooks == 0 && minors == 0 {
            if count == 3 {
                return Some(EvaluatorId::Kpk);
            }
            return Some(EvaluatorId::Pawns(match count - 2 {
                2 => PawnId::Two,
                3 => PawnId::Three,
                4 => PawnId::Four,
                5 => PawnId::Five,
                6 => PawnId::Six,
                7 | 8 => PawnId::SevenEight,
                _ => PawnId::NinePlus,
            }));
        } else if minors == 0 && self.one_each(self.rooks) {
            match self.pawns.count_ones() {
                1 => Rooks1P,
                2 => Rooks2P,
                3 => Rooks3P,
                4 => Rooks4P,
                5 => Rooks5P,
                6 => Rooks6P,
                7 => Rooks7P,
                _ => Rooks8PlusP,
            }
        } else if self.rooks == 0 && self.one_each(minors) {
            match self.bishops.count_ones() {
                0 => Knights,
                1 => BishopKnight,
                _ if (self.bishops & 0x55aa_55aa_55aa_55aa).count_ones() == 1 => {
                    if count == 5 {
                        return Some(EvaluatorId::OppositeBishopsPawn);
                    }
                    BishopsOpposite
                }
                _ => BishopsSame,
            }
        } else {
            return None;
        };
        Some(EvaluatorId::Queenless(id))
    }

    fn one_each(&self, pieces: u64) -> bool {
        (pieces & self.white).is_power_of_two() && (pieces & self.black).is_power_of_two()
    }

    fn standard_kings_and_pawns(&self) -> bool {
        self.pawns & 0xff00_0000_0000_00ff == 0 && self.one_each(self.kings)
    }

    fn opening(&self) -> GeneralId {
        let minors = self.bishops | self.knights;
        if self.standard_kings_and_pawns()
            && [self.white, self.black].into_iter().all(|side| {
                (side & self.queens).is_power_of_two() && (side & minors).count_ones() >= 3
            })
        {
            let equal =
                (self.white & self.pawns).count_ones() == (self.black & self.pawns).count_ones();
            match (equal, minors.count_ones() == 8) {
                (true, true) => OpeningEqualPawnsFullMinors,
                (false, true) => OpeningUnequalPawnsFullMinors,
                (true, false) => OpeningEqualPawns,
                (false, false) => OpeningUnequalPawns,
            }
        } else {
            match (self.material_gap() == 0, self.queens == 0) {
                (true, true) => OpeningEqualMaterialQueenless,
                (false, true) => OpeningUnequalMaterialQueenless,
                (true, false) => OpeningEqualMaterial,
                (false, false) => OpeningUnequalMaterial,
            }
        }
    }

    fn middlegame(&self, count: u32, gap: u32) -> GeneralId {
        let two_queens = self.queens.count_ones() == 2;
        let rooks = self.rooks.count_ones();
        if gap >= 2 {
            return match (count, two_queens, rooks) {
                (17..=20, true, 2) => Mid17To20Wide2Q2R,
                (17..=20, true, _) => Mid17To20WideTwoQueens,
                (17..=20, false, _) => Mid17To20WideOther,
                (_, true, 2) => Mid21To24Wide2Q2R,
                (_, true, 4) => Mid21To24Wide2Q4R,
                (_, true, _) => Mid21To24WideTwoQueens,
                (_, false, _) => Mid21To24WideOther,
            };
        }
        if self.kings_on_home_flanks() {
            return if two_queens {
                MidFlanksCloseTwoQueens
            } else {
                MidFlanksCloseOther
            };
        }
        match (count, two_queens, rooks) {
            (17 | 18, true, 2) => Mid17To18Close2Q2R,
            (17 | 18, true, _) => Mid17To18CloseTwoQueens,
            (17 | 18, false, 2) => Mid17To18CloseOther2R,
            (17 | 18, false, _) => Mid17To18CloseOther,
            (19 | 20, true, 2) => Mid19To20Close2Q2R,
            (19 | 20, true, _) => Mid19To20CloseTwoQueens,
            (19 | 20, false, 2) => Mid19To20CloseOther2R,
            (19 | 20, false, _) => Mid19To20CloseOther,
            (21 | 22, true, 2) => Mid21To22Close2Q2R,
            (21 | 22, true, _) => Mid21To22CloseTwoQueens,
            (21 | 22, false, _) => Mid21To22CloseOther,
            (_, true, 2) => Mid23To24Close2Q2R,
            (_, true, 4) => Mid23To24Close2Q4R,
            (_, true, _) => Mid23To24CloseTwoQueens,
            (_, false, _) => Mid23To24CloseOther,
        }
    }

    fn endgame(&self, count: u32, gap: u32) -> EvaluatorId {
        if gap < 2 {
            let bucket = ((count - 9) / 2) as usize;
            if self.queens != 0 {
                return EvaluatorId::General(
                    [
                        End9To10CloseQueens,
                        End11To12CloseQueens,
                        End13To14CloseQueens,
                        End15To16CloseQueens,
                    ][bucket],
                );
            }
            let models = if self.rooks == 0 {
                [
                    End9To10CloseNoMajors,
                    End11To12CloseNoMajors,
                    End13To14CloseNoMajors,
                    End15To16CloseNoMajors,
                ]
            } else if self.one_each(self.rooks) {
                [
                    End9To10CloseOneRookEach,
                    End11To12CloseOneRookEach,
                    End13To14CloseOneRookEach,
                    End15To16CloseOneRookEach,
                ]
            } else {
                [
                    End9To10CloseQueenless,
                    End11To12CloseQueenless,
                    End13To14CloseQueenless,
                    End15To16CloseQueenless,
                ]
            };
            return EvaluatorId::Queenless(models[bucket]);
        }
        if self.queens == 0 {
            return EvaluatorId::Queenless(match count {
                9 | 11 if self.one_each(self.rooks) => End9To12WideOddOneRookEach,
                10 | 12 if self.one_each(self.rooks) => End9To12WideEvenOneRookEach,
                9 | 11 => End9To12WideOddQueenless,
                10 | 12 => End9To12WideEvenQueenless,
                13 | 15 => End13To16WideOddQueenless,
                _ => End13To16WideEvenQueenless,
            });
        }
        let duel = self.rooks | self.bishops | self.knights == 0 && self.one_each(self.queens);
        EvaluatorId::General(match count {
            9 | 11 if duel => End9To12WideOddQueenDuel,
            10 | 12 if duel => End9To12WideEvenQueenDuel,
            9 | 11 => End9To12WideOddQueens,
            10 | 12 => End9To12WideEvenQueens,
            13 | 15 => End13To16WideOddQueens,
            _ => End13To16WideEvenQueens,
        })
    }

    // Equal refers to piece count per side. P counts pawns, PQ includes queens.
    fn small_endgame(&self, gap: u32) -> GeneralId {
        let pawns = self.pawns.count_ones();
        let pq = pawns + self.queens.count_ones();
        if self.white.count_ones() != self.black.count_ones() {
            if gap < 2 {
                return match pq {
                    0 | 1 => UnequalClose0To1PQ,
                    2 => UnequalClose2PQ,
                    _ => UnequalClose3PlusPQ,
                };
            }
            return match (self.rooks == 0, pawns) {
                (true, 0) => UnequalWideRookless0P,
                (true, 1) => UnequalWideRookless1P,
                (true, 2) => UnequalWideRookless2P,
                (true, _) => UnequalWideRookless3PlusP,
                (false, 0) => UnequalWideWithRook0P,
                (false, 1) => UnequalWideWithRook1P,
                (false, 2) => UnequalWideWithRook2P,
                (false, _) => UnequalWideWithRook3PlusP,
            };
        }
        if gap < 4 {
            return match pawns {
                0 => Equal0P,
                1 => Equal1P,
                2 => Equal2P,
                _ => Equal3PlusP,
            };
        }
        match (self.bishops | self.knights != 0, pq) {
            (false, 0 | 1) => EqualWideNoMinor0To1PQ,
            (false, _) => EqualWideNoMinor2PlusPQ,
            (true, 0 | 1) => EqualWideMinor0To1PQ,
            (true, _) => EqualWideMinor2PlusPQ,
        }
    }

    // Keep routing independent of the weights being trained.
    fn material_gap(&self) -> u32 {
        let balance = |pieces: u64| {
            (pieces & self.white).count_ones() as i32 - (pieces & self.black).count_ones() as i32
        };
        (balance(self.pawns)
            + 3 * balance(self.knights | self.bishops)
            + 5 * balance(self.rooks)
            + 9 * balance(self.queens))
        .unsigned_abs()
    }

    fn kings_on_home_flanks(&self) -> bool {
        // Files a-c or g-h on each king's own back rank.
        self.kings & self.white & 0xc7 != 0 && self.kings & self.black & (0xc7 << 56) != 0
    }
}
