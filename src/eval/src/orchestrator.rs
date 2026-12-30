//! Route by board geometry and material alone, independently of the trained weights.
use crate::{
    EvalBoard, EvaluatorId,
    GeneralId::{self, *},
    PawnId,
    QueenlessId::{self, *},
    SinglePawnId, draw,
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
        if count == 5 {
            if !self.one_each(self.rooks) {
                return None;
            }
            return match (self.bishops != 0, self.knights != 0) {
                (true, _) => Some(EvaluatorId::KRBvKR),
                (_, true) => Some(EvaluatorId::KRNvKR),
                _ => None,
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
        if self.pawns == 0 {
            return self.pawnless(count);
        }
        let minors = self.bishops | self.knights;
        if self.queens != 0 {
            if self.rooks | minors != 0
                || !self.one_each(self.queens)
                || !self.standard_kings_and_pawns()
            {
                return None;
            }
            return Some(EvaluatorId::General(match self.pawn_counts() {
                (1, 0) => KQPvKQ,
                (2, 0) => KQPPvKQ,
                (1, 1) => KQPvKQP,
                (2, 1) => KQPPvKQP,
                (3, 1) => KQPPPvKQP,
                (2, 2) => KQPPvKQPP,
                (3, 2) => KQPPPvKQPP,
                (4, 2) => KQPPPPvKQPP,
                (3, 3) => KQPPPvKQPPP,
                (4, 3) => KQPPPPvKQPPP,
                (5, 5) => KQPPPPPvKQPPPPP,
                _ => return None,
            }));
        }
        if !self.standard_kings_and_pawns() {
            return None;
        }
        if count <= 6
            && self.pawns.is_power_of_two()
            && let Some(id) = self.single_pawn(minors)
        {
            return Some(EvaluatorId::SinglePawn(id));
        }
        if count <= 8 && minors.is_power_of_two() && self.rooks != 0 {
            return self.rook_vs_minor(minors).map(EvaluatorId::General);
        }
        let id = if self.rooks == 0 && minors == 0 {
            if count == 3 {
                return Some(EvaluatorId::KPvK);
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
        } else if self.one_each(self.rooks) {
            if minors == 0 {
                if count == 5 && self.rook_fortress() {
                    return Some(EvaluatorId::RookFortress);
                }
                self.rook_ending()
            } else if self.one_each(minors) {
                self.rook_and_minor()?
            } else {
                return None;
            }
        } else if self.rooks == 0 && self.one_each(minors) {
            match self.bishops.count_ones() {
                0 => Knights.by_pawns(self.pawn_counts()),
                1 => BishopKnight.by_pawns(self.bishop_knight_pawns()),
                _ if self.opposite_bishops() => {
                    if count == 5 {
                        return Some(EvaluatorId::KBPvKB);
                    }
                    let pawns = self.pawn_counts();
                    if self.quiet_opposite_bishops(pawns) {
                        return Some(EvaluatorId::QuietOppositeBishops);
                    }
                    BishopsOpposite.by_pawns(pawns)
                }
                _ => BishopsSame.by_pawns(self.pawn_counts()),
            }
        } else {
            return None;
        };
        Some(EvaluatorId::Queenless(id))
    }

    // Counts are larger first for symmetric material.
    fn pawn_counts(&self) -> (u32, u32) {
        let white = (self.pawns & self.white).count_ones();
        let black = (self.pawns & self.black).count_ones();
        (white.max(black), white.min(black))
    }

    fn rook_ending(&self) -> QueenlessId {
        let pawns = self.pawn_counts();
        match pawns {
            (1, 0) => KRPvKR,
            (2, 0) => KRPPvKR,
            (3, 0) => KRPPPvKR,
            (4, 0) => KRPPPPvKR,
            (1, 1) => KRPvKRP,
            (2, 1) => KRPPvKRP,
            (2, 2) => KRPPvKRPP,
            (3, 1) => KRPPPvKRP,
            (3, 3) => KRPPPvKRPPP,
            (4, 2) => KRPPPPvKRPP,
            (4, 3) => KRPPPPvKRPPP,
            (4, 4) => KRPPPPvKRPPPP,
            _ => match pawns.0 + pawns.1 {
                5 => Rooks5P.by_pawns(pawns),
                6 => Rooks6P,
                7 => Rooks7P,
                _ => Rooks8PlusP.by_pawns(pawns),
            },
        }
    }

    fn rook_and_minor(&self) -> Option<QueenlessId> {
        if self.bishops == 0 {
            QueenlessId::rnvrn(self.pawn_counts())
        } else if self.knights != 0 {
            QueenlessId::rbvrn(self.bishop_knight_pawns())
        } else if self.opposite_bishops() {
            QueenlessId::rbvrb_opposite(self.pawn_counts())
        } else {
            QueenlessId::rbvrb_same(self.pawn_counts())
        }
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

    // The first pawn count belongs to the side with the minor.
    fn rook_vs_minor(&self, minor: u64) -> Option<GeneralId> {
        let us = if self.white & minor != 0 {
            self.white
        } else {
            self.black
        };
        if !(self.rooks & !us).is_power_of_two() || (self.rooks & us).count_ones() > 1 {
            return None;
        }
        let ours = (self.pawns & us).count_ones();
        let theirs = (self.pawns & !us).count_ones();
        Some(
            match (self.rooks & us != 0, self.bishops != 0, ours, theirs) {
                (false, true, 0, 1) => KRPvKB,
                (false, true, 1, 1) => KRPvKBP,
                (false, true, 1, 2) => KRPPvKBP,
                (false, true, 2, 1) => KBPPvKRP,
                (false, true, 2, 2) => KRPPvKBPP,
                (false, false, 1, 1) => KRPvKNP,
                (false, false, 2, 0) => KNPPvKR,
                (false, false, 2, 1) => KNPPvKRP,
                (false, false, 2, 2) => KRPPvKNPP,
                (true, true, 1, 0) => KRBPvKR,
                (true, true, 1, 1) => KRBPvKRP,
                (true, true, 2, 0) => KRBPPvKR,
                (true, true, 1, 2) => KRBPvKRPP,
                (true, true, 2, 1) => KRBPPvKRP,
                (true, false, 1, 0) => KRNPvKR,
                (true, false, 1, 1) => KRNPvKRP,
                (true, false, 2, 0) => KRNPPvKR,
                (true, false, 1, 2) => KRNPvKRPP,
                (true, false, 2, 1) => KRNPPvKRP,
                _ => return None,
            },
        )
    }

    fn bishop_knight_pawns(&self) -> (u32, u32) {
        // The bishop side comes first, even when it has fewer pawns.
        let bishop_side = if self.white & self.bishops != 0 {
            self.white
        } else {
            self.black
        };
        let bishop = (self.pawns & bishop_side).count_ones();
        let knight = (self.pawns & !bishop_side).count_ones();
        (bishop, knight)
    }

    fn opposite_bishops(&self) -> bool {
        (self.bishops & 0x55aa_55aa_55aa_55aa).is_power_of_two()
    }

    fn one_each(&self, pieces: u64) -> bool {
        (pieces & self.white).is_power_of_two() && (pieces & self.black).is_power_of_two()
    }

    fn standard_kings_and_pawns(&self) -> bool {
        self.pawns & 0xff00_0000_0000_00ff == 0 && self.one_each(self.kings)
    }

    // Exactly one king on files a–d means the kings are on opposite flanks.
    fn kings_split(&self) -> bool {
        (self.kings & 0x0f0f_0f0f_0f0f_0f0f).is_power_of_two()
    }

    fn by_flank(&self, same: GeneralId, opposite: GeneralId) -> GeneralId {
        if self.kings_split() { opposite } else { same }
    }

    // The d- and e-files are symmetric. An open file takes precedence
    // over a locked pawn pair on the other file.
    fn by_center(
        &self,
        semi_open: GeneralId,
        open: GeneralId,
        locked: GeneralId,
        full: GeneralId,
    ) -> GeneralId {
        const D: u64 = 0x0808_0808_0808_0808;
        const E: u64 = D << 1;
        let white = self.pawns & self.white;
        let black = self.pawns & self.black;
        if self.pawns & D == 0 || self.pawns & E == 0 {
            open
        } else if (white << 8) & black & (D | E) != 0 {
            locked
        } else if white & D != 0 && black & D != 0 && white & E != 0 && black & E != 0 {
            full
        } else {
            semi_open
        }
    }

    fn opening(&self) -> GeneralId {
        match self.opening_material() {
            OpeningEqualPawns if self.kings_on_home_flanks() => self.by_center(
                EqualPawnsFlankKingsSemiOpen,
                EqualPawnsFlankKingsOpen,
                EqualPawnsFlankKingsLocked,
                EqualPawnsFlankKingsFull,
            ),
            OpeningEqualPawns => self.by_center(
                EqualPawnsSemiOpen,
                EqualPawnsOpen,
                EqualPawnsLocked,
                OpeningEqualPawns,
            ),
            OpeningEqualPawnsOppositeFlanks => self.by_center(
                EqualPawnsOppositeSemiOpen,
                EqualPawnsOppositeOpen,
                EqualPawnsOppositeLocked,
                OpeningEqualPawnsOppositeFlanks,
            ),
            OpeningEqualPawnsFullMinors => self.by_center(
                EqualPawns8MinorsSemiOpen,
                EqualPawns8MinorsOpen,
                EqualPawns8MinorsLocked,
                OpeningEqualPawnsFullMinors,
            ),
            OpeningUnequalPawns => self.by_center(
                UnequalPawnsSemiOpen,
                UnequalPawnsOpen,
                UnequalPawnsLocked,
                OpeningUnequalPawns,
            ),
            OpeningUnequalPawnsOppositeFlanks => self.by_center(
                UnequalPawnsOppositeSemiOpen,
                UnequalPawnsOppositeOpen,
                UnequalPawnsOppositeLocked,
                OpeningUnequalPawnsOppositeFlanks,
            ),
            OpeningUnequalPawnsFullMinors => self.by_center(
                UnequalPawns8MinorsSemiOpen,
                UnequalPawns8MinorsOpen,
                UnequalPawns8MinorsLocked,
                OpeningUnequalPawnsFullMinors,
            ),
            OpeningEqualMaterial if self.kings_on_home_flanks() => self.by_center(
                EqualMaterialFlankKingsSemiOpen,
                EqualMaterialFlankKingsOpen,
                EqualMaterialFlankKingsLocked,
                EqualMaterialFlankKingsFull,
            ),
            OpeningEqualMaterial => self.by_center(
                EqualMaterialSemiOpen,
                EqualMaterialOpen,
                EqualMaterialLocked,
                OpeningEqualMaterial,
            ),
            OpeningEqualMaterialOppositeFlanks => self.by_center(
                EqualMaterialOppositeSemiOpen,
                EqualMaterialOppositeOpen,
                EqualMaterialOppositeLocked,
                OpeningEqualMaterialOppositeFlanks,
            ),
            OpeningUnequalMaterial if self.kings_on_home_flanks() => self.by_center(
                UnequalMaterialFlankKingsSemiOpen,
                UnequalMaterialFlankKingsOpen,
                UnequalMaterialFlankKingsLocked,
                UnequalMaterialFlankKingsFull,
            ),
            OpeningUnequalMaterial => self.by_center(
                UnequalMaterialSemiOpen,
                UnequalMaterialOpen,
                UnequalMaterialLocked,
                OpeningUnequalMaterial,
            ),
            id => id,
        }
    }

    fn opening_material(&self) -> GeneralId {
        let minors = self.bishops | self.knights;
        if self.standard_kings_and_pawns()
            && [self.white, self.black].into_iter().all(|side| {
                (side & self.queens).is_power_of_two() && (side & minors).count_ones() >= 3
            })
        {
            let equal =
                (self.white & self.pawns).count_ones() == (self.black & self.pawns).count_ones();
            match (equal, minors.count_ones() == 8) {
                (true, true) => self.by_flank(
                    OpeningEqualPawnsFullMinors,
                    OpeningEqualPawnsFullMinorsOppositeFlanks,
                ),
                (false, true) => self.by_flank(
                    OpeningUnequalPawnsFullMinors,
                    OpeningUnequalPawnsFullMinorsOppositeFlanks,
                ),
                (true, false) => self.by_flank(OpeningEqualPawns, OpeningEqualPawnsOppositeFlanks),
                (false, false) => {
                    self.by_flank(OpeningUnequalPawns, OpeningUnequalPawnsOppositeFlanks)
                }
            }
        } else {
            match (self.material_gap() == 0, self.queens == 0) {
                (true, true) => OpeningEqualMaterialQueenless,
                (false, true) => OpeningUnequalMaterialQueenless,
                (true, false) => {
                    self.by_flank(OpeningEqualMaterial, OpeningEqualMaterialOppositeFlanks)
                }
                (false, false) => {
                    self.by_flank(OpeningUnequalMaterial, OpeningUnequalMaterialOppositeFlanks)
                }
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
            if self.kings_split() {
                return if two_queens {
                    MidOppositeFlanksCloseTwoQueens
                } else {
                    MidOppositeFlanksCloseOther
                };
            }
            return match (count, two_queens, rooks) {
                (17..=20, true, 2) => Mid17To20FlanksClose2Q2R,
                (21..=24, true, 2) => Mid21To24FlanksClose2Q2R,
                (17..=20, true, 4) => Mid17To20FlanksClose2Q4R,
                (21..=24, true, 4) => Mid21To24FlanksClose2Q4R,
                (17..=20, true, 0) => Mid17To20FlanksClose2Q0R,
                (17..=20, false, 2) => Mid17To20FlanksCloseOther2R,
                (17..=20, false, 4) => Mid17To20FlanksCloseOther4R,
                (21..=24, false, 4) => Mid21To24FlanksCloseOther4R,
                (_, true, _) => MidFlanksCloseTwoQueens,
                _ => MidFlanksCloseOther,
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
