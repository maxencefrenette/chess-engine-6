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
        let balance = self.material_balance();
        let gap = balance.unsigned_abs();
        if count <= 16
            && gap >= 6
            && let Some(id) = self.conversion(balance)
        {
            return id;
        }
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
        if self.pawns == 0 {
            return self.pawnless(count);
        }
        let minors = self.bishops | self.knights;
        if self.queens != 0 {
            return self.queen_ending(count, minors).map(EvaluatorId::General);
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
        let piece = minors | self.rooks;
        if count <= 8 && piece.is_power_of_two() {
            let counts = self.pawns_by_piece(piece);
            return if self.rooks != 0 {
                GeneralId::rvk(counts)
            } else if self.bishops != 0 {
                GeneralId::bvk(counts)
            } else {
                GeneralId::nvk(counts)
            }
            .map(EvaluatorId::General);
        }
        if minors.is_power_of_two() && self.rooks != 0 && count <= 16 {
            return self.rook_vs_minor(minors, count);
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
        } else if count <= 16
            && minors.count_ones() == 4
            && (self.rooks == 0 || self.one_each(self.rooks))
        {
            self.two_minors(minors)?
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
        } else if self.rooks.count_ones() == 4 && (self.white & self.rooks).count_ones() == 2 {
            if minors == 0 {
                QueenlessId::rrvrr(self.pawn_counts())?
            } else if self.one_each(minors) {
                match self.bishops.count_ones() {
                    0 => QueenlessId::rrnvrrn(self.pawn_counts()),
                    1 => QueenlessId::rrbvrrn(self.pawns_by_piece(self.bishops)),
                    _ => QueenlessId::rrbvrrb(self.pawn_counts()),
                }?
            } else {
                return None;
            }
        } else if self.rooks == 0 && self.one_each(minors) {
            match self.bishops.count_ones() {
                0 => QueenlessId::knights(self.pawn_counts()).unwrap_or(Knights),
                1 => QueenlessId::bishop_knight(self.pawns_by_piece(self.bishops))
                    .unwrap_or(BishopKnight),
                _ if self.opposite_bishops() => {
                    if count == 5 {
                        return Some(EvaluatorId::KBPvKB);
                    }
                    let pawns = self.pawn_counts();
                    if self.quiet_opposite_bishops(pawns) {
                        return Some(EvaluatorId::QuietOppositeBishops);
                    }
                    QueenlessId::opposite_bishops(pawns).unwrap_or(BishopsOpposite)
                }
                _ => QueenlessId::same_bishops(self.pawn_counts()).unwrap_or(BishopsSame),
            }
        } else {
            return None;
        };
        Some(EvaluatorId::Queenless(id))
    }

    #[inline(never)]
    fn queen_ending(&self, count: u32, minors: u64) -> Option<GeneralId> {
        if count > 16 || !self.standard_kings_and_pawns() {
            return None;
        }
        if self.one_each(self.queens) {
            if self.rooks | minors == 0 {
                GeneralId::queens(self.pawn_counts())
            } else if minors == 0 && self.one_each(self.rooks) {
                GeneralId::qrvqr(self.pawn_counts())
            } else if self.rooks == 0 && self.one_each(minors) {
                match self.bishops.count_ones() {
                    0 => GeneralId::qnvqn(self.pawn_counts()),
                    1 => GeneralId::qbvqn(self.pawns_by_piece(self.bishops)),
                    _ => GeneralId::qbvqb(self.pawn_counts()),
                }
            } else {
                None
            }
        } else if minors == 0
            && self.queens.is_power_of_two()
            && self.rooks.is_power_of_two()
            && self.one_each(self.queens | self.rooks)
        {
            GeneralId::qvr(self.pawns_by_piece(self.queens))
        } else {
            None
        }
    }

    fn two_minors(&self, minors: u64) -> Option<QueenlessId> {
        if (minors & self.white).count_ones() != 2 {
            return None;
        }
        match (self.rooks != 0, self.bishops.count_ones()) {
            (false, 2) if self.one_each(self.bishops) => QueenlessId::bnvbn(self.pawn_counts()),
            (true, 2) if self.one_each(self.bishops) => QueenlessId::rbnvrbn(self.pawn_counts()),
            (true, 1) => QueenlessId::rbnvrnn(self.pawns_by_piece(self.bishops)),
            (rook, 3) => {
                let (bn, bb) = self.pawns_by_piece(self.knights);
                if rook {
                    QueenlessId::rbbvrbn((bb, bn))
                } else {
                    QueenlessId::bbvbn((bb, bn))
                }
            }
            _ => None,
        }
    }

    // Counts are larger first for symmetric material.
    fn pawn_counts(&self) -> (u32, u32) {
        let white = (self.pawns & self.white).count_ones();
        let black = (self.pawns & self.black).count_ones();
        (white.max(black), white.min(black))
    }

    fn rook_ending(&self) -> QueenlessId {
        let pawns = self.pawn_counts();
        QueenlessId::rooks(pawns).unwrap_or_else(|| match pawns.0 + pawns.1 {
            5 => Rooks5P,
            6 => Rooks6P,
            7 => Rooks7P,
            _ => Rooks8PlusP,
        })
    }

    fn rook_and_minor(&self) -> Option<QueenlessId> {
        if self.bishops == 0 {
            QueenlessId::rnvrn(self.pawn_counts())
        } else if self.knights != 0 {
            QueenlessId::rbvrn(self.pawns_by_piece(self.bishops))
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

    // The rook side comes first in R v minor, the minor side in R+minor v R.
    fn rook_vs_minor(&self, minor: u64, count: u32) -> Option<EvaluatorId> {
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
        let rook = self.rooks & us != 0;
        let bishop = self.bishops != 0;
        if count > 8 {
            return match (rook, bishop) {
                (false, true) => QueenlessId::rvb((theirs, ours)),
                (false, false) => QueenlessId::rvn((theirs, ours)),
                (true, true) => QueenlessId::rbvr((ours, theirs)),
                (true, false) => QueenlessId::rnvr((ours, theirs)),
            }
            .map(EvaluatorId::Queenless);
        }
        match (rook, bishop) {
            (false, true) => GeneralId::rvb((theirs, ours)),
            (false, false) => GeneralId::rvn((theirs, ours)),
            (true, true) => GeneralId::rbvr((ours, theirs)),
            (true, false) => GeneralId::rnvr((ours, theirs)),
        }
        .map(EvaluatorId::General)
    }

    fn pawns_by_piece(&self, piece: u64) -> (u32, u32) {
        // The side with the unique piece comes first, even when it has fewer pawns.
        let side = if self.white & piece != 0 {
            self.white
        } else {
            self.black
        };
        (
            (self.pawns & side).count_ones(),
            (self.pawns & !side).count_ones(),
        )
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
            match (self.material_balance() == 0, self.queens == 0) {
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
        let queens = self.queens.count_ones();
        let rooks = self.rooks.count_ones();
        if gap >= 2 {
            return match (count, queens, rooks) {
                (17..=20, 2, 2) => Mid17To20Wide2Q2R,
                (17..=20, 2, _) => Mid17To20WideTwoQueens,
                (17..=20, 0, _) => Mid17To20WideNoQueen,
                (17..=20, _, _) => Mid17To20WideOther,
                (_, 2, 2) => Mid21To24Wide2Q2R,
                (_, 2, 4) => Mid21To24Wide2Q4R,
                (_, 2, _) => Mid21To24WideTwoQueens,
                (_, 0, _) => Mid21To24WideNoQueen,
                (_, _, _) => Mid21To24WideOther,
            };
        }
        if self.kings_on_home_flanks() {
            if self.kings_split() {
                return match queens {
                    0 => MidOppositeFlanksCloseNoQueen,
                    2 => MidOppositeFlanksCloseTwoQueens,
                    _ => MidOppositeFlanksCloseOther,
                };
            }
            return match (count, queens, rooks) {
                (17..=20, 2, 2) => Mid17To20FlanksClose2Q2R,
                (21..=24, 2, 2) => Mid21To24FlanksClose2Q2R,
                (17..=20, 2, 4) => Mid17To20FlanksClose2Q4R,
                (21..=24, 2, 4) => Mid21To24FlanksClose2Q4R,
                (17..=20, 2, 0) => Mid17To20FlanksClose2Q0R,
                (17..=20, 0, 2) => Mid17To20FlanksCloseNoQueen2R,
                (17..=20, _, 2) => Mid17To20FlanksCloseOther2R,
                (17..=20, 0, 4) => Mid17To20FlanksCloseNoQueen4R,
                (17..=20, _, 4) => Mid17To20FlanksCloseOther4R,
                (21..=24, 0, 4) => Mid21To24FlanksCloseNoQueen4R,
                (21..=24, _, 4) => Mid21To24FlanksCloseOther4R,
                (_, 2, _) => MidFlanksCloseTwoQueens,
                (_, 0, _) => MidFlanksCloseNoQueen,
                _ => MidFlanksCloseOther,
            };
        }
        match (count, queens, rooks) {
            (17 | 18, 2, 2) => Mid17To18Close2Q2R,
            (17 | 18, 2, _) => Mid17To18CloseTwoQueens,
            (17 | 18, 0, 2) => Mid17To18CloseNoQueen2R,
            (17 | 18, _, 2) => Mid17To18CloseOther2R,
            (17 | 18, 0, _) => Mid17To18CloseNoQueen,
            (17 | 18, _, _) => Mid17To18CloseOther,
            (19 | 20, 2, 2) => Mid19To20Close2Q2R,
            (19 | 20, 2, _) => Mid19To20CloseTwoQueens,
            (19 | 20, 0, 2) => Mid19To20CloseNoQueen2R,
            (19 | 20, _, 2) => Mid19To20CloseOther2R,
            (19 | 20, 0, _) => Mid19To20CloseNoQueen,
            (19 | 20, _, _) => Mid19To20CloseOther,
            (21 | 22, 2, 2) => Mid21To22Close2Q2R,
            (21 | 22, 2, _) => Mid21To22CloseTwoQueens,
            (21 | 22, 0, _) => Mid21To22CloseNoQueen,
            (21 | 22, _, _) => Mid21To22CloseOther,
            (_, 2, 2) => Mid23To24Close2Q2R,
            (_, 2, 4) => Mid23To24Close2Q4R,
            (_, 2, _) => Mid23To24CloseTwoQueens,
            (_, 0, _) => Mid23To24CloseNoQueen,
            (_, _, _) => Mid23To24CloseOther,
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
    pub(super) fn material_balance(&self) -> i32 {
        let balance = |pieces: u64| {
            (pieces & self.white).count_ones() as i32 - (pieces & self.black).count_ones() as i32
        };
        balance(self.pawns)
            + 3 * balance(self.knights | self.bishops)
            + 5 * balance(self.rooks)
            + 9 * balance(self.queens)
    }

    fn kings_on_home_flanks(&self) -> bool {
        // Files a-c or g-h on each king's own back rank.
        self.kings & self.white & 0xc7 != 0 && self.kings & self.black & (0xc7 << 56) != 0
    }
}
