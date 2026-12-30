//! Stable CLI names and weight paths. Evaluator indices are internal to this build.
use crate::EvalState;
use crate::activity::{Activity, Profile};
use MaterialFamily::*;

/// Material classes that can contain positions for an evaluator.
/// cbindgen:ignore
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialFamily {
    Pawns,
    Knights,
    Bishops,
    BishopKnight,
    Rooks,
    Queens,
    Other,
}

const GENERAL: &[MaterialFamily] = &[Other];
const GENERAL_WITH_QUEENS: &[MaterialFamily] = &[Other, Queens];
// Pawnless positions in the specialist families still reach the general endgame evaluators.
const SMALL: &[MaterialFamily] = &[Other, Queens, Bishops, Knights, BishopKnight, Rooks];

struct Metadata {
    name: &'static str,
    range: (u32, u32),
    families: &'static [MaterialFamily],
}

struct Entry<T> {
    id: T,
    metadata: Metadata,
    #[cfg(not(any(test, feature = "runtime-weights")))]
    weights: &'static [u8],
}

macro_rules! registry {
    ($kind:ident, $entries:ident, $($id:ident => ($name:literal, $min:literal, $max:literal, $families:expr)),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum $kind { $($id),+ }

        static $entries: &[Entry<$kind>] = &[$(Entry {
            id: $kind::$id,
            metadata: Metadata { name: $name, range: ($min, $max), families: $families },
            #[cfg(not(any(test, feature="runtime-weights")))]
            weights: include_bytes!(concat!("../../../weights/", $name, ".bin")),
        }),+];
    };
}

registry! { GeneralId, GENERAL_REGISTRY,
    OpeningEqualPawns => ("openings/25-32-queens-and-minors-equal-pawns", 25, 32, GENERAL),
    OpeningEqualPawnsOppositeFlanks => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks", 25, 32, GENERAL),
    OpeningEqualPawnsFullMinors => ("openings/25-32-8m-equal-pawns", 25, 32, GENERAL),
    OpeningEqualPawnsFullMinorsOppositeFlanks => ("openings/25-32-8m-equal-pawns-opposite-flanks", 25, 32, GENERAL),
    OpeningUnequalPawns => ("openings/25-32-queens-and-minors-unequal-pawns", 25, 32, GENERAL),
    OpeningUnequalPawnsOppositeFlanks => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks", 25, 32, GENERAL),
    OpeningUnequalPawnsFullMinors => ("openings/25-32-8m-unequal-pawns", 25, 32, GENERAL),
    OpeningUnequalPawnsFullMinorsOppositeFlanks => ("openings/25-32-8m-unequal-pawns-opposite-flanks", 25, 32, GENERAL),
    OpeningEqualMaterial => ("openings/25-32-equal-material", 25, 32, GENERAL),
    OpeningEqualMaterialOppositeFlanks => ("openings/25-32-equal-material-opposite-flanks", 25, 32, GENERAL),
    OpeningEqualMaterialQueenless => ("openings/25-32-queenless-equal-material", 25, 32, GENERAL),
    OpeningUnequalMaterial => ("openings/25-32-unequal-material", 25, 32, GENERAL),
    OpeningUnequalMaterialOppositeFlanks => ("openings/25-32-unequal-material-opposite-flanks", 25, 32, GENERAL),
    OpeningUnequalMaterialQueenless => ("openings/25-32-queenless-unequal-material", 25, 32, GENERAL),

    Mid17To18CloseTwoQueens => ("middlegame/17-18-gap0-1-2q", 17, 18, GENERAL_WITH_QUEENS),
    Mid17To18Close2Q2R => ("middlegame/17-18-gap0-1-2q2r", 17, 18, GENERAL),
    Mid17To18CloseOther => ("middlegame/17-18-gap0-1-other", 17, 18, GENERAL),
    Mid17To18CloseOther2R => ("middlegame/17-18-gap0-1-other2r", 17, 18, GENERAL),
    Mid19To20CloseTwoQueens => ("middlegame/19-20-gap0-1-2q", 19, 20, GENERAL_WITH_QUEENS),
    Mid19To20Close2Q2R => ("middlegame/19-20-gap0-1-2q2r", 19, 20, GENERAL),
    Mid19To20CloseOther => ("middlegame/19-20-gap0-1-other", 19, 20, GENERAL),
    Mid19To20CloseOther2R => ("middlegame/19-20-gap0-1-other2r", 19, 20, GENERAL),
    Mid21To22CloseTwoQueens => ("middlegame/21-22-gap0-1-2q", 21, 22, GENERAL),
    Mid21To22Close2Q2R => ("middlegame/21-22-gap0-1-2q2r", 21, 22, GENERAL),
    Mid21To22CloseOther => ("middlegame/21-22-gap0-1-other", 21, 22, GENERAL),
    Mid23To24CloseTwoQueens => ("middlegame/23-24-gap0-1-2q", 23, 24, GENERAL),
    Mid23To24Close2Q2R => ("middlegame/23-24-gap0-1-2q2r", 23, 24, GENERAL),
    Mid23To24Close2Q4R => ("middlegame/23-24-gap0-1-2q4r", 23, 24, GENERAL),
    Mid23To24CloseOther => ("middlegame/23-24-gap0-1-other", 23, 24, GENERAL),
    Mid17To20WideTwoQueens => ("middlegame/17-20-gap2plus-2q", 17, 20, GENERAL_WITH_QUEENS),
    Mid17To20Wide2Q2R => ("middlegame/17-20-gap2plus-2q2r", 17, 20, GENERAL),
    Mid17To20WideOther => ("middlegame/17-20-gap2plus-other", 17, 20, GENERAL),
    Mid21To24WideTwoQueens => ("middlegame/21-24-gap2plus-2q", 21, 24, GENERAL),
    Mid21To24Wide2Q2R => ("middlegame/21-24-gap2plus-2q2r", 21, 24, GENERAL),
    Mid21To24Wide2Q4R => ("middlegame/21-24-gap2plus-2q4r", 21, 24, GENERAL),
    Mid21To24WideOther => ("middlegame/21-24-gap2plus-other", 21, 24, GENERAL),
    MidFlanksCloseTwoQueens => ("middlegame/17-24-gap0-1-flanks-2q", 17, 24, GENERAL_WITH_QUEENS),
    MidOppositeFlanksCloseTwoQueens => ("middlegame/17-24-gap0-1-opposite-flanks-2q", 17, 24, GENERAL_WITH_QUEENS),
    MidFlanksCloseOther => ("middlegame/17-24-gap0-1-flanks-other", 17, 24, GENERAL),
    MidOppositeFlanksCloseOther => ("middlegame/17-24-gap0-1-opposite-flanks-other", 17, 24, GENERAL),

    End9To10CloseQueens => ("endgame/09-10-gap0-1-queens", 9, 10, GENERAL_WITH_QUEENS),
    End11To12CloseQueens => ("endgame/11-12-gap0-1-queens", 11, 12, GENERAL_WITH_QUEENS),
    End13To14CloseQueens => ("endgame/13-14-gap0-1-queens", 13, 14, GENERAL_WITH_QUEENS),
    End15To16CloseQueens => ("endgame/15-16-gap0-1-queens", 15, 16, GENERAL_WITH_QUEENS),
    End9To12WideEvenQueens => ("endgame/09-12-gap2plus-even-queens", 9, 12, GENERAL),
    End9To12WideEvenQueenDuel => ("endgame/09-12-gap2plus-even-qvq", 9, 12, &[Queens]),
    End9To12WideOddQueens => ("endgame/09-12-gap2plus-odd-queens", 9, 12, GENERAL),
    End9To12WideOddQueenDuel => ("endgame/09-12-gap2plus-odd-qvq", 9, 12, &[Queens]),
    End13To16WideEvenQueens => ("endgame/13-16-gap2plus-even-queens", 13, 16, GENERAL_WITH_QUEENS),
    End13To16WideOddQueens => ("endgame/13-16-gap2plus-odd-queens", 13, 16, GENERAL_WITH_QUEENS),

    KQPvKQ => ("endgame/queens/KQPvKQ", 5, 5, &[Queens]),
    KQPPvKQP => ("endgame/queens/KQPPvKQP", 7, 7, &[Queens]),
    KQPPPvKQPP => ("endgame/queens/KQPPPvKQPP", 9, 9, &[Queens]),
    KQPPPvKQPPP => ("endgame/queens/KQPPPvKQPPP", 10, 10, &[Queens]),
    KQPPPPvKQPPP => ("endgame/queens/KQPPPPvKQPPP", 11, 11, &[Queens]),
    KQPPPPPvKQPPPPP => ("endgame/queens/KQPPPPPvKQPPPPP", 14, 14, &[Queens]),

    UnequalWideRookless0P => ("endgame/unequal-gap2plus-rookless-0p", 3, 8, SMALL),
    UnequalWideRookless1P => ("endgame/unequal-gap2plus-rookless-1p", 3, 8, SMALL),
    UnequalWideRookless2P => ("endgame/unequal-gap2plus-rookless-2p", 3, 8, SMALL),
    UnequalWideRookless3PlusP => ("endgame/unequal-gap2plus-rookless-3pplus", 3, 8, SMALL),
    UnequalWideWithRook0P => ("endgame/unequal-gap2plus-rook-0p", 3, 8, SMALL),
    UnequalWideWithRook1P => ("endgame/unequal-gap2plus-rook-1p", 3, 8, SMALL),
    UnequalWideWithRook2P => ("endgame/unequal-gap2plus-rook-2p", 3, 8, SMALL),
    UnequalWideWithRook3PlusP => ("endgame/unequal-gap2plus-rook-3pplus", 3, 8, SMALL),
    UnequalClose0To1PQ => ("endgame/unequal-gap0-1-0-1pq", 3, 8, SMALL),
    UnequalClose2PQ => ("endgame/unequal-gap0-1-2pq", 3, 8, SMALL),
    UnequalClose3PlusPQ => ("endgame/unequal-gap0-1-3pluspq", 3, 8, SMALL),
    Equal0P => ("endgame/equal-gap0-3-0p", 3, 8, SMALL),
    Equal1P => ("endgame/equal-gap0-3-1p", 3, 8, SMALL),
    Equal2P => ("endgame/equal-gap0-3-2p", 3, 8, SMALL),
    Equal3PlusP => ("endgame/equal-gap0-3-3pplus", 3, 8, SMALL),
    EqualWideNoMinor0To1PQ => ("endgame/equal-gap4plus-no-minor-0-1pq", 3, 8, SMALL),
    EqualWideNoMinor2PlusPQ => ("endgame/equal-gap4plus-no-minor-2pluspq", 3, 8, SMALL),
    EqualWideMinor0To1PQ => ("endgame/equal-gap4plus-minor-0-1pq", 3, 8, SMALL),
    EqualWideMinor2PlusPQ => ("endgame/equal-gap4plus-minor-2pluspq", 3, 8, SMALL),
}

registry! { QueenlessId, QUEENLESS_REGISTRY,
    End9To10CloseQueenless => ("endgame/09-10-gap0-1-queenless", 9, 10, GENERAL),
    End9To10CloseOneRookEach => ("endgame/09-10-gap0-1-1r-each-noq", 9, 10, GENERAL),
    End9To10CloseNoMajors => ("endgame/09-10-gap0-1-no-majors", 9, 10, GENERAL),
    End11To12CloseQueenless => ("endgame/11-12-gap0-1-queenless", 11, 12, GENERAL),
    End11To12CloseOneRookEach => ("endgame/11-12-gap0-1-1r-each-noq", 11, 12, GENERAL),
    End11To12CloseNoMajors => ("endgame/11-12-gap0-1-no-majors", 11, 12, GENERAL),
    End13To14CloseQueenless => ("endgame/13-14-gap0-1-queenless", 13, 14, GENERAL),
    End13To14CloseOneRookEach => ("endgame/13-14-gap0-1-1r-each-noq", 13, 14, GENERAL),
    End13To14CloseNoMajors => ("endgame/13-14-gap0-1-no-majors", 13, 14, GENERAL),
    End15To16CloseQueenless => ("endgame/15-16-gap0-1-queenless", 15, 16, GENERAL),
    End15To16CloseOneRookEach => ("endgame/15-16-gap0-1-1r-each-noq", 15, 16, GENERAL),
    End15To16CloseNoMajors => ("endgame/15-16-gap0-1-no-majors", 15, 16, GENERAL),
    End9To12WideEvenQueenless => ("endgame/09-12-gap2plus-even-queenless", 9, 12, GENERAL),
    End9To12WideEvenOneRookEach => ("endgame/09-12-gap2plus-even-1r-each-noq", 9, 12, GENERAL),
    End9To12WideOddQueenless => ("endgame/09-12-gap2plus-odd-queenless", 9, 12, GENERAL),
    End9To12WideOddOneRookEach => ("endgame/09-12-gap2plus-odd-1r-each-noq", 9, 12, GENERAL),
    End13To16WideEvenQueenless => ("endgame/13-16-gap2plus-even-queenless", 13, 16, GENERAL),
    End13To16WideOddQueenless => ("endgame/13-16-gap2plus-odd-queenless", 13, 16, GENERAL),
    KRPvKR => ("endgame/rooks/KRPvKR", 5, 5, &[Rooks]),
    KRPPvKR => ("endgame/rooks/KRPPvKR", 6, 6, &[Rooks]),
    KRPPPvKR => ("endgame/rooks/KRPPPvKR", 7, 7, &[Rooks]),
    KRPPPPvKR => ("endgame/rooks/KRPPPPvKR", 8, 8, &[Rooks]),
    Rooks5P => ("endgame/rooks-5p", 9, 9, &[Rooks]),
    Rooks6P => ("endgame/rooks-6p", 10, 10, &[Rooks]),
    Rooks7P => ("endgame/rooks-7p", 11, 11, &[Rooks]),
    Rooks8PlusP => ("endgame/rooks-8pplus", 12, 20, &[Rooks]),
    KRPvKRP => ("endgame/rooks/KRPvKRP", 6, 6, &[Rooks]),
    KRPPvKRP => ("endgame/rooks/KRPPvKRP", 7, 7, &[Rooks]),
    KRPPvKRPP => ("endgame/rooks/KRPPvKRPP", 8, 8, &[Rooks]),
    KRPPPvKRP => ("endgame/rooks/KRPPPvKRP", 8, 8, &[Rooks]),
    KRPPPvKRPPP => ("endgame/rooks/KRPPPvKRPPP", 10, 10, &[Rooks]),
    KRPPPPvKRPP => ("endgame/rooks/KRPPPPvKRPP", 10, 10, &[Rooks]),
    KRPPPPvKRPPP => ("endgame/rooks/KRPPPPvKRPPP", 11, 11, &[Rooks]),
    KRPPPPvKRPPPP => ("endgame/rooks/KRPPPPvKRPPPP", 12, 12, &[Rooks]),

    KRBPPvKRBP => ("endgame/rbvrb-opposite/KRBPPvKRBP", 9, 9, &[Other]),
    KRBPPPvKRBPP => ("endgame/rbvrb-opposite/KRBPPPvKRBPP", 11, 11, &[Other]),
    KRBPPPPvKRBPPP => ("endgame/rbvrb-opposite/KRBPPPPvKRBPPP", 13, 13, &[Other]),
    KRBPPPPPvKRBPPPP => ("endgame/rbvrb-opposite/KRBPPPPPvKRBPPPP", 15, 15, &[Other]),
    KRBPPvKRBPP => ("endgame/rbvrb-opposite/KRBPPvKRBPP", 10, 10, &[Other]),
    KRBPPPvKRBPPP => ("endgame/rbvrb-opposite/KRBPPPvKRBPPP", 12, 12, &[Other]),
    KRBPPPPvKRBPPPP => ("endgame/rbvrb-opposite/KRBPPPPvKRBPPPP", 14, 14, &[Other]),
    KRBPPPPPvKRBPPPPP => ("endgame/rbvrb-opposite/KRBPPPPPvKRBPPPPP", 16, 16, &[Other]),

    KRNPPvKRBP => ("endgame/rbvrn/KRNPPvKRBP", 9, 9, &[Other]),
    KRBPPvKRNP => ("endgame/rbvrn/KRBPPvKRNP", 9, 9, &[Other]),
    KRNPPPvKRBPP => ("endgame/rbvrn/KRNPPPvKRBPP", 11, 11, &[Other]),
    KRBPPPvKRNPP => ("endgame/rbvrn/KRBPPPvKRNPP", 11, 11, &[Other]),
    KRNPPPPvKRBPPP => ("endgame/rbvrn/KRNPPPPvKRBPPP", 13, 13, &[Other]),
    KRBPPPPvKRNPPP => ("endgame/rbvrn/KRBPPPPvKRNPPP", 13, 13, &[Other]),
    KRNPPPPPvKRBPPPP => ("endgame/rbvrn/KRNPPPPPvKRBPPPP", 15, 15, &[Other]),
    KRBPPPPPvKRNPPPP => ("endgame/rbvrn/KRBPPPPPvKRNPPPP", 15, 15, &[Other]),

    KRNPPvKRNP => ("endgame/rnvrn/KRNPPvKRNP", 9, 9, &[Other]),
    KRNPPvKRNPP => ("endgame/rnvrn/KRNPPvKRNPP", 10, 10, &[Other]),
    KRNPPPvKRNPP => ("endgame/rnvrn/KRNPPPvKRNPP", 11, 11, &[Other]),
    KRNPPPvKRNPPP => ("endgame/rnvrn/KRNPPPvKRNPPP", 12, 12, &[Other]),
    KRNPPPPvKRNPPP => ("endgame/rnvrn/KRNPPPPvKRNPPP", 13, 13, &[Other]),
    KRNPPPPvKRNPPPP => ("endgame/rnvrn/KRNPPPPvKRNPPPP", 14, 14, &[Other]),
    KRNPPPPPvKRNPPPP => ("endgame/rnvrn/KRNPPPPPvKRNPPPP", 15, 15, &[Other]),

    BishopsSame => ("endgame/bvb-same", 5, 20, &[Bishops]),
    BishopsOpposite => ("endgame/bvb-opposite", 6, 20, &[Bishops]),
    BishopKnight => ("endgame/bvn", 5, 20, &[BishopKnight]),
    Knights => ("endgame/nvn", 5, 20, &[Knights]),
}

registry! { PawnId, PAWN_REGISTRY,
    Two => ("endgame/pawns-2", 4, 4, &[Pawns]),
    Three => ("endgame/pawns-3", 5, 5, &[Pawns]),
    Four => ("endgame/pawns-4", 6, 6, &[Pawns]),
    Five => ("endgame/pawns-5", 7, 7, &[Pawns]),
    Six => ("endgame/pawns-6", 8, 8, &[Pawns]),
    SevenEight => ("endgame/pawns-7-8", 9, 10, &[Pawns]),
    NinePlus => ("endgame/pawns-9plus", 11, 18, &[Pawns]),
}

/// cbindgen:ignore
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EvaluatorId {
    Pawns(PawnId),
    KRvKB,
    KRvKN,
    Draw,
    KRvK,
    KQvK,
    KRvKR,
    MinorDuel,
    KBPvKB,
    KPvK,
    General(GeneralId),
    Queenless(QueenlessId),
}

impl EvaluatorId {
    /// cbindgen:ignore
    pub const FIXED: &[Self] = &[
        Self::Draw,
        Self::KPvK,
        Self::KRvK,
        Self::KQvK,
        Self::KRvKR,
        Self::MinorDuel,
        Self::KBPvKB,
    ];

    pub fn trainable() -> impl Iterator<Item = Self> {
        GENERAL_REGISTRY
            .iter()
            .map(|entry| Self::General(entry.id))
            .chain(QUEENLESS_REGISTRY.iter().map(|e| Self::Queenless(e.id)))
            .chain([Self::KRvKB, Self::KRvKN])
            .chain(PAWN_REGISTRY.iter().map(|e| Self::Pawns(e.id)))
    }

    fn metadata(self) -> &'static Metadata {
        match self {
            Self::Pawns(id) => &PAWN_REGISTRY[id as usize].metadata,
            Self::KRvKB => &Metadata {
                name: "endgame/KRvKB",
                range: (4, 4),
                families: &[Other],
            },
            Self::KRvKN => &Metadata {
                name: "endgame/KRvKN",
                range: (4, 4),
                families: &[Other],
            },
            Self::KRvK => &Metadata {
                name: "endgame/KRvK",
                range: (3, 3),
                families: &[Other],
            },
            Self::KQvK => &Metadata {
                name: "endgame/KQvK",
                range: (3, 3),
                families: &[Other],
            },
            Self::KRvKR => &Metadata {
                name: "endgame/KRvKR",
                range: (4, 4),
                families: &[Rooks],
            },
            Self::MinorDuel => &Metadata {
                name: "endgame/minor-duel",
                range: (4, 4),
                families: &[Knights, BishopKnight],
            },
            Self::KBPvKB => &Metadata {
                name: "endgame/bvb-opposite/KBPvKB",
                range: (5, 5),
                families: &[Bishops],
            },
            Self::Draw => &Metadata {
                name: "draw",
                range: (2, 20),
                families: &[Other, Pawns, Bishops],
            },
            Self::KPvK => &Metadata {
                name: "endgame/KPvK",
                range: (3, 3),
                families: &[Pawns],
            },
            Self::Queenless(id) => &QUEENLESS_REGISTRY[id as usize].metadata,
            Self::General(id) => &GENERAL_REGISTRY[id as usize].metadata,
        }
    }

    pub fn name(self) -> &'static str {
        self.metadata().name
    }
    pub fn piece_range(self) -> (u32, u32) {
        self.metadata().range
    }
    pub fn families(self) -> &'static [MaterialFamily] {
        self.metadata().families
    }
}

impl QueenlessId {
    fn profile(self) -> Profile {
        use QueenlessId::*;
        match self {
            KRPvKRP | KRPPvKRP | KRPPvKRPP | KRPPPvKRP | KRPPPvKRPPP | KRPPPPvKRPP
            | KRPPPPvKRPPP | KRPPPPvKRPPPP | KRPvKR | KRPPvKR | KRPPPvKR | KRPPPPvKR | Rooks5P
            | Rooks6P | Rooks7P | Rooks8PlusP => Profile::Rooks,
            _ => Profile::Queenless,
        }
    }
}

fn models<T: Copy>(entries: &[Entry<T>], profile: impl Fn(T) -> Profile) -> Box<[Activity]> {
    entries
        .iter()
        .map(|entry| {
            let profile = profile(entry.id);
            #[cfg(any(test, feature = "runtime-weights"))]
            {
                Activity::new(profile)
            }
            #[cfg(not(any(test, feature = "runtime-weights")))]
            {
                Activity::decode(profile, entry.weights)
                    .unwrap_or_else(|e| panic!("invalid weights for {}: {e}", entry.metadata.name))
            }
        })
        .collect()
}

#[cfg(any(test, feature = "runtime-weights"))]
impl EvalState {
    pub fn instances(&mut self) -> impl Iterator<Item = (EvaluatorId, &mut dyn crate::Evaluator)> {
        use crate::Evaluator;
        use EvaluatorId::*;
        fn family<'a, M: Evaluator, I: Copy + 'static>(
            models: &'a mut [M],
            registry: &'static [Entry<I>],
            id: fn(I) -> EvaluatorId,
        ) -> impl Iterator<Item = (EvaluatorId, &'a mut dyn Evaluator)> {
            assert_eq!(models.len(), registry.len());
            models
                .iter_mut()
                .enumerate()
                .map(move |(i, model)| (id(registry[i].id), model as &mut dyn Evaluator))
        }
        family(&mut self.general, GENERAL_REGISTRY, General)
            .chain(family(&mut self.queenless, QUEENLESS_REGISTRY, Queenless))
            .chain([
                (KRvKB, &mut self.rvb as &mut dyn Evaluator),
                (KRvKN, &mut self.rvn),
            ])
            .chain(family(&mut self.pawns, PAWN_REGISTRY, Pawns))
    }

    /// Untrained models for selective loading or initialization.
    pub fn empty() -> Self {
        Self {
            general: models(GENERAL_REGISTRY, |_| Profile::Attack),
            queenless: models(QUEENLESS_REGISTRY, QueenlessId::profile),
            pawns: PAWN_REGISTRY.iter().map(|_| Default::default()).collect(),
            rvb: Default::default(),
            rvn: Default::default(),
        }
    }
}

#[cfg(any(test, feature = "runtime-weights"))]
pub(super) fn init() -> EvalState {
    let mut state = EvalState::empty();
    let weights = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../weights");
    for (id, evaluator) in state.instances() {
        evaluator.load(&id.weight_path(&weights)).unwrap();
    }
    state
}

#[cfg(not(any(test, feature = "runtime-weights")))]
pub(super) fn init() -> EvalState {
    EvalState {
        general: models(GENERAL_REGISTRY, |_| Profile::Attack),
        queenless: models(QUEENLESS_REGISTRY, QueenlessId::profile),
        pawns: PAWN_REGISTRY
            .iter()
            .map(|entry| {
                crate::pawns::Pawns::decode(entry.weights)
                    .unwrap_or_else(|e| panic!("invalid weights for {}: {e}", entry.metadata.name))
            })
            .collect(),
        rvb: crate::rook_minor::RookMinor::decode(include_bytes!(
            "../../../weights/endgame/KRvKB.bin"
        ))
        .unwrap(),
        rvn: crate::rook_minor::RookMinor::decode(include_bytes!(
            "../../../weights/endgame/KRvKN.bin"
        ))
        .unwrap(),
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires local weights"]
fn every_id_loads_its_registered_weights() {
    let state = init();
    let mut names = std::collections::HashSet::new();
    let check = |id: EvaluatorId, bytes: Vec<u8>| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../weights")
            .join(format!("{}.bin", id.name()));
        assert_eq!(bytes, std::fs::read(path).unwrap(), "{}", id.name());
    };
    check(EvaluatorId::KRvKB, state.rvb.encode());
    check(EvaluatorId::KRvKN, state.rvn.encode());
    for entry in QUEENLESS_REGISTRY {
        let id = EvaluatorId::Queenless(entry.id);
        assert!(names.insert(id.name()));
        check(id, state.queenless[entry.id as usize].encode());
    }
    for entry in PAWN_REGISTRY {
        let id = EvaluatorId::Pawns(entry.id);
        assert!(names.insert(id.name()));
        check(id, state.pawns[entry.id as usize].encode());
    }
    for entry in GENERAL_REGISTRY {
        let id = EvaluatorId::General(entry.id);
        assert!(names.insert(id.name()));
        assert_eq!(id.name(), entry.metadata.name);
        check(id, state.general[entry.id as usize].encode());
    }
}
