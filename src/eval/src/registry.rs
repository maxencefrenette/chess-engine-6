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
    // QRBN counts per side, larger key first, in a mixed material partition.
    Exact(u32),
}

const ANY_MATERIAL: &[MaterialFamily] = &[Other];
// Pawnless positions in the specialist families still reach the general endgame evaluators.
const SMALL: &[MaterialFamily] = &[Other, Queens, Bishops, Knights, BishopKnight, Rooks];

#[derive(Clone, Copy)]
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

#[cfg(not(any(test, feature = "runtime-weights")))]
macro_rules! checkpoint {
    ($name:expr) => {
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../weights/",
            $name,
            ".bin"
        ))
    };
}

macro_rules! registry {
    ($kind:ident, $entries:ident, $($id:ident => ($name:expr, $min:expr, $max:expr, $families:expr)),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum $kind { $($id),+ }

        static $entries: &[Entry<$kind>] = &[$(Entry {
            id: $kind::$id,
            metadata: Metadata { name: $name, range: ($min, $max), families: $families },
            #[cfg(not(any(test, feature="runtime-weights")))]
            weights: checkpoint!($name),
        }),+];
    };
}

registry! { GeneralId, GENERAL_REGISTRY,
    OpeningEqualPawns => ("openings/25-32-queens-and-minors-equal-pawns", 25, 32, ANY_MATERIAL),
    OpeningEqualPawnsOppositeFlanks => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL),
    OpeningEqualPawnsFullMinors => ("openings/25-32-8m-equal-pawns", 25, 32, ANY_MATERIAL),
    OpeningEqualPawnsFullMinorsOppositeFlanks => ("openings/25-32-8m-equal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL),
    OpeningUnequalPawns => ("openings/25-32-queens-and-minors-unequal-pawns", 25, 32, ANY_MATERIAL),
    OpeningUnequalPawnsOppositeFlanks => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL),
    OpeningUnequalPawnsFullMinors => ("openings/25-32-8m-unequal-pawns", 25, 32, ANY_MATERIAL),
    OpeningUnequalPawnsFullMinorsOppositeFlanks => ("openings/25-32-8m-unequal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL),
    OpeningEqualMaterial => ("openings/25-32-equal-material", 25, 32, ANY_MATERIAL),
    OpeningEqualMaterialOppositeFlanks => ("openings/25-32-equal-material-opposite-flanks", 25, 32, ANY_MATERIAL),
    OpeningEqualMaterialQueenless => ("openings/25-32-queenless-equal-material", 25, 32, ANY_MATERIAL),
    OpeningUnequalMaterial => ("openings/25-32-unequal-material", 25, 32, ANY_MATERIAL),
    OpeningUnequalMaterialOppositeFlanks => ("openings/25-32-unequal-material-opposite-flanks", 25, 32, ANY_MATERIAL),
    OpeningUnequalMaterialQueenless => ("openings/25-32-queenless-unequal-material", 25, 32, ANY_MATERIAL),

    EqualPawnsFlankKingsSemiOpen => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-semi-open-center", 25, 32, ANY_MATERIAL),
    EqualPawnsFlankKingsOpen => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-open-center", 25, 32, ANY_MATERIAL),
    EqualPawnsFlankKingsLocked => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-locked-center", 25, 32, ANY_MATERIAL),
    EqualPawnsFlankKingsFull => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-full-center", 25, 32, ANY_MATERIAL),
    EqualPawnsSemiOpen => ("openings/25-32-queens-and-minors-equal-pawns-semi-open-center", 25, 32, ANY_MATERIAL),
    EqualPawnsOpen => ("openings/25-32-queens-and-minors-equal-pawns-open-center", 25, 32, ANY_MATERIAL),
    EqualPawnsLocked => ("openings/25-32-queens-and-minors-equal-pawns-locked-center", 25, 32, ANY_MATERIAL),

    EqualPawnsOppositeSemiOpen => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks-semi-open-center", 25, 32, ANY_MATERIAL),
    EqualPawnsOppositeOpen => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks-open-center", 25, 32, ANY_MATERIAL),
    EqualPawnsOppositeLocked => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks-locked-center", 25, 32, ANY_MATERIAL),

    EqualPawns8MinorsSemiOpen => ("openings/25-32-8m-equal-pawns-semi-open-center", 25, 32, ANY_MATERIAL),
    EqualPawns8MinorsOpen => ("openings/25-32-8m-equal-pawns-open-center", 25, 32, ANY_MATERIAL),
    EqualPawns8MinorsLocked => ("openings/25-32-8m-equal-pawns-locked-center", 25, 32, ANY_MATERIAL),

    UnequalPawnsSemiOpen => ("openings/25-32-queens-and-minors-unequal-pawns-semi-open-center", 25, 32, ANY_MATERIAL),
    UnequalPawnsOpen => ("openings/25-32-queens-and-minors-unequal-pawns-open-center", 25, 32, ANY_MATERIAL),
    UnequalPawnsLocked => ("openings/25-32-queens-and-minors-unequal-pawns-locked-center", 25, 32, ANY_MATERIAL),

    UnequalPawnsOppositeSemiOpen => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks-semi-open-center", 25, 32, ANY_MATERIAL),
    UnequalPawnsOppositeOpen => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks-open-center", 25, 32, ANY_MATERIAL),
    UnequalPawnsOppositeLocked => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks-locked-center", 25, 32, ANY_MATERIAL),

    UnequalPawns8MinorsSemiOpen => ("openings/25-32-8m-unequal-pawns-semi-open-center", 25, 32, ANY_MATERIAL),
    UnequalPawns8MinorsOpen => ("openings/25-32-8m-unequal-pawns-open-center", 25, 32, ANY_MATERIAL),
    UnequalPawns8MinorsLocked => ("openings/25-32-8m-unequal-pawns-locked-center", 25, 32, ANY_MATERIAL),

    EqualMaterialFlankKingsSemiOpen => ("openings/25-32-equal-material-flank-kings-semi-open-center", 25, 32, ANY_MATERIAL),
    EqualMaterialFlankKingsOpen => ("openings/25-32-equal-material-flank-kings-open-center", 25, 32, ANY_MATERIAL),
    EqualMaterialFlankKingsLocked => ("openings/25-32-equal-material-flank-kings-locked-center", 25, 32, ANY_MATERIAL),
    EqualMaterialFlankKingsFull => ("openings/25-32-equal-material-flank-kings-full-center", 25, 32, ANY_MATERIAL),
    EqualMaterialSemiOpen => ("openings/25-32-equal-material-semi-open-center", 25, 32, ANY_MATERIAL),
    EqualMaterialOpen => ("openings/25-32-equal-material-open-center", 25, 32, ANY_MATERIAL),
    EqualMaterialLocked => ("openings/25-32-equal-material-locked-center", 25, 32, ANY_MATERIAL),

    EqualMaterialOppositeSemiOpen => ("openings/25-32-equal-material-opposite-flanks-semi-open-center", 25, 32, ANY_MATERIAL),
    EqualMaterialOppositeOpen => ("openings/25-32-equal-material-opposite-flanks-open-center", 25, 32, ANY_MATERIAL),
    EqualMaterialOppositeLocked => ("openings/25-32-equal-material-opposite-flanks-locked-center", 25, 32, ANY_MATERIAL),

    UnequalMaterialFlankKingsSemiOpen => ("openings/25-32-unequal-material-flank-kings-semi-open-center", 25, 32, ANY_MATERIAL),
    UnequalMaterialFlankKingsOpen => ("openings/25-32-unequal-material-flank-kings-open-center", 25, 32, ANY_MATERIAL),
    UnequalMaterialFlankKingsLocked => ("openings/25-32-unequal-material-flank-kings-locked-center", 25, 32, ANY_MATERIAL),
    UnequalMaterialFlankKingsFull => ("openings/25-32-unequal-material-flank-kings-full-center", 25, 32, ANY_MATERIAL),
    UnequalMaterialSemiOpen => ("openings/25-32-unequal-material-semi-open-center", 25, 32, ANY_MATERIAL),
    UnequalMaterialOpen => ("openings/25-32-unequal-material-open-center", 25, 32, ANY_MATERIAL),
    UnequalMaterialLocked => ("openings/25-32-unequal-material-locked-center", 25, 32, ANY_MATERIAL),

    Mid17To18CloseTwoQueens => ("middlegame/17-18-gap0-1-2q", 17, 18, ANY_MATERIAL),
    Mid17To18Close2Q2R => ("middlegame/17-18-gap0-1-2q2r", 17, 18, ANY_MATERIAL),
    Mid17To18CloseOther => ("middlegame/17-18-gap0-1-other", 17, 18, ANY_MATERIAL),
    Mid17To18CloseOther2R => ("middlegame/17-18-gap0-1-other2r", 17, 18, ANY_MATERIAL),
    Mid19To20CloseTwoQueens => ("middlegame/19-20-gap0-1-2q", 19, 20, ANY_MATERIAL),
    Mid19To20Close2Q2R => ("middlegame/19-20-gap0-1-2q2r", 19, 20, ANY_MATERIAL),
    Mid19To20CloseOther => ("middlegame/19-20-gap0-1-other", 19, 20, ANY_MATERIAL),
    Mid19To20CloseOther2R => ("middlegame/19-20-gap0-1-other2r", 19, 20, ANY_MATERIAL),
    Mid21To22CloseTwoQueens => ("middlegame/21-22-gap0-1-2q", 21, 22, ANY_MATERIAL),
    Mid21To22Close2Q2R => ("middlegame/21-22-gap0-1-2q2r", 21, 22, ANY_MATERIAL),
    Mid21To22CloseOther => ("middlegame/21-22-gap0-1-other", 21, 22, ANY_MATERIAL),
    Mid23To24CloseTwoQueens => ("middlegame/23-24-gap0-1-2q", 23, 24, ANY_MATERIAL),
    Mid23To24Close2Q2R => ("middlegame/23-24-gap0-1-2q2r", 23, 24, ANY_MATERIAL),
    Mid23To24Close2Q4R => ("middlegame/23-24-gap0-1-2q4r", 23, 24, ANY_MATERIAL),
    Mid23To24CloseOther => ("middlegame/23-24-gap0-1-other", 23, 24, ANY_MATERIAL),
    Mid17To20WideTwoQueens => ("middlegame/17-20-gap2plus-2q", 17, 20, ANY_MATERIAL),
    Mid17To20Wide2Q2R => ("middlegame/17-20-gap2plus-2q2r", 17, 20, ANY_MATERIAL),
    Mid17To20WideOther => ("middlegame/17-20-gap2plus-other", 17, 20, ANY_MATERIAL),
    Mid21To24WideTwoQueens => ("middlegame/21-24-gap2plus-2q", 21, 24, ANY_MATERIAL),
    Mid21To24Wide2Q2R => ("middlegame/21-24-gap2plus-2q2r", 21, 24, ANY_MATERIAL),
    Mid21To24Wide2Q4R => ("middlegame/21-24-gap2plus-2q4r", 21, 24, ANY_MATERIAL),
    Mid21To24WideOther => ("middlegame/21-24-gap2plus-other", 21, 24, ANY_MATERIAL),
    Mid17To20FlanksClose2Q2R => ("middlegame/17-20-gap0-1-flanks-2q2r", 17, 20, ANY_MATERIAL),
    Mid21To24FlanksClose2Q2R => ("middlegame/21-24-gap0-1-flanks-2q2r", 21, 24, ANY_MATERIAL),
    Mid17To20FlanksClose2Q4R => ("middlegame/17-20-gap0-1-flanks-2q4r", 17, 20, ANY_MATERIAL),
    Mid21To24FlanksClose2Q4R => ("middlegame/21-24-gap0-1-flanks-2q4r", 21, 24, ANY_MATERIAL),
    Mid17To20FlanksClose2Q0R => ("middlegame/17-20-gap0-1-flanks-2q0r", 17, 20, ANY_MATERIAL),
    Mid17To20FlanksCloseOther2R => ("middlegame/17-20-gap0-1-flanks-other2r", 17, 20, ANY_MATERIAL),
    Mid17To20FlanksCloseOther4R => ("middlegame/17-20-gap0-1-flanks-other4r", 17, 20, ANY_MATERIAL),
    Mid21To24FlanksCloseOther4R => ("middlegame/21-24-gap0-1-flanks-other4r", 21, 24, ANY_MATERIAL),
    MidFlanksCloseTwoQueens => ("middlegame/17-24-gap0-1-flanks-2q", 17, 24, ANY_MATERIAL),
    MidOppositeFlanksCloseTwoQueens => ("middlegame/17-24-gap0-1-opposite-flanks-2q", 17, 24, ANY_MATERIAL),
    MidFlanksCloseOther => ("middlegame/17-24-gap0-1-flanks-other", 17, 24, ANY_MATERIAL),
    MidOppositeFlanksCloseOther => ("middlegame/17-24-gap0-1-opposite-flanks-other", 17, 24, ANY_MATERIAL),

    End9To10CloseQueens => ("endgame/09-10-gap0-1-queens", 9, 10, ANY_MATERIAL),
    End11To12CloseQueens => ("endgame/11-12-gap0-1-queens", 11, 12, ANY_MATERIAL),
    End13To14CloseQueens => ("endgame/13-14-gap0-1-queens", 13, 14, ANY_MATERIAL),
    End15To16CloseQueens => ("endgame/15-16-gap0-1-queens", 15, 16, ANY_MATERIAL),
    End9To12WideEvenQueens => ("endgame/09-12-gap2plus-even-queens", 9, 12, ANY_MATERIAL),
    End9To12WideEvenQueenDuel => ("endgame/09-12-gap2plus-even-qvq", 9, 12, &[Queens]),
    End9To12WideOddQueens => ("endgame/09-12-gap2plus-odd-queens", 9, 12, ANY_MATERIAL),
    End9To12WideOddQueenDuel => ("endgame/09-12-gap2plus-odd-qvq", 9, 12, &[Queens]),
    End13To16WideEvenQueens => ("endgame/13-16-gap2plus-even-queens", 13, 16, ANY_MATERIAL),
    End13To16WideOddQueens => ("endgame/13-16-gap2plus-odd-queens", 13, 16, ANY_MATERIAL),

    KRPvKB => ("endgame/rvb/KRPvKB", 5, 5, &[Exact(0x0100_0010)]),
    KRPvKBP => ("endgame/rvb/KRPvKBP", 6, 6, &[Exact(0x0100_0010)]),
    KRPPvKBP => ("endgame/rvb/KRPPvKBP", 7, 7, &[Exact(0x0100_0010)]),
    KBPPvKRP => ("endgame/rvb/KBPPvKRP", 7, 7, &[Exact(0x0100_0010)]),
    KRPPvKBPP => ("endgame/rvb/KRPPvKBPP", 8, 8, &[Exact(0x0100_0010)]),
    KRPvKNP => ("endgame/rvn/KRPvKNP", 6, 6, &[Exact(0x0100_0001)]),
    KNPPvKR => ("endgame/rvn/KNPPvKR", 6, 6, &[Exact(0x0100_0001)]),
    KNPPvKRP => ("endgame/rvn/KNPPvKRP", 7, 7, &[Exact(0x0100_0001)]),
    KRPPvKNPP => ("endgame/rvn/KRPPvKNPP", 8, 8, &[Exact(0x0100_0001)]),
    KRBPvKR => ("endgame/rbvr/KRBPvKR", 6, 6, &[Exact(0x0110_0100)]),
    KRBPvKRP => ("endgame/rbvr/KRBPvKRP", 7, 7, &[Exact(0x0110_0100)]),
    KRBPPvKR => ("endgame/rbvr/KRBPPvKR", 7, 7, &[Exact(0x0110_0100)]),
    KRBPvKRPP => ("endgame/rbvr/KRBPvKRPP", 8, 8, &[Exact(0x0110_0100)]),
    KRBPPvKRP => ("endgame/rbvr/KRBPPvKRP", 8, 8, &[Exact(0x0110_0100)]),
    KRNPvKR => ("endgame/rnvr/KRNPvKR", 6, 6, &[Exact(0x0101_0100)]),
    KRNPvKRP => ("endgame/rnvr/KRNPvKRP", 7, 7, &[Exact(0x0101_0100)]),
    KRNPPvKR => ("endgame/rnvr/KRNPPvKR", 7, 7, &[Exact(0x0101_0100)]),
    KRNPvKRPP => ("endgame/rnvr/KRNPvKRPP", 8, 8, &[Exact(0x0101_0100)]),
    KRNPPvKRP => ("endgame/rnvr/KRNPPvKRP", 8, 8, &[Exact(0x0101_0100)]),

    KQPvKQ => ("endgame/queens/KQPvKQ", 5, 5, &[Queens]),
    KQPPvKQ => ("endgame/queens/KQPPvKQ", 6, 6, &[Queens]),
    KQPvKQP => ("endgame/queens/KQPvKQP", 6, 6, &[Queens]),
    KQPPvKQP => ("endgame/queens/KQPPvKQP", 7, 7, &[Queens]),
    KQPPPvKQP => ("endgame/queens/KQPPPvKQP", 8, 8, &[Queens]),
    KQPPvKQPP => ("endgame/queens/KQPPvKQPP", 8, 8, &[Queens]),
    KQPPPvKQPP => ("endgame/queens/KQPPPvKQPP", 9, 9, &[Queens]),
    KQPPPPvKQPP => ("endgame/queens/KQPPPPvKQPP", 10, 10, &[Queens]),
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

// Keep exact pawn counts, partition bounds and weight paths in one place.
// Unlisted balances continue to use their family evaluator.
macro_rules! queenless_registry {
    ($($id:ident => $metadata:tt,)* ;
     $(exact $method:ident ($path:literal, $key:literal) {
         $(($x:literal, $y:literal) => $class:ident: $label:literal,)+
     })+
     $(split $parent:ident ($folder:literal, $family:ident) {
         $(($a:literal, $b:literal) => $child:ident: $name:literal,)+
     })+) => {
        registry! { QueenlessId, QUEENLESS_REGISTRY,
            $($id => $metadata,)*
            $($($class => (concat!("endgame/", $path, "/", $label),
                           6 + $x + $y, 6 + $x + $y, &[Exact($key)]),)+)+
            $($($child => (concat!("endgame/", $folder, "/", $name),
                           4 + $a + $b, 4 + $a + $b, &[$family]),)+)+
        }

        impl QueenlessId {
            $(pub(super) fn $method(pawns: (u32, u32)) -> Option<Self> {
                match pawns {
                    $(($x, $y) => Some(Self::$class),)+
                    _ => None,
                }
            })+

            pub(super) fn by_pawns(self, pawns: (u32, u32)) -> Self {
                match (self, pawns) {
                    $($( (Self::$parent, ($a, $b)) => Self::$child, )+)+
                    _ => self,
                }
            }
        }
    };
}

queenless_registry! {
    End9To10CloseQueenless => ("endgame/09-10-gap0-1-queenless", 9, 10, ANY_MATERIAL),
    End9To10CloseOneRookEach => ("endgame/09-10-gap0-1-1r-each-noq", 9, 10, ANY_MATERIAL),
    End9To10CloseNoMajors => ("endgame/09-10-gap0-1-no-majors", 9, 10, ANY_MATERIAL),
    End11To12CloseQueenless => ("endgame/11-12-gap0-1-queenless", 11, 12, ANY_MATERIAL),
    End11To12CloseOneRookEach => ("endgame/11-12-gap0-1-1r-each-noq", 11, 12, ANY_MATERIAL),
    End11To12CloseNoMajors => ("endgame/11-12-gap0-1-no-majors", 11, 12, ANY_MATERIAL),
    End13To14CloseQueenless => ("endgame/13-14-gap0-1-queenless", 13, 14, ANY_MATERIAL),
    End13To14CloseOneRookEach => ("endgame/13-14-gap0-1-1r-each-noq", 13, 14, ANY_MATERIAL),
    End13To14CloseNoMajors => ("endgame/13-14-gap0-1-no-majors", 13, 14, ANY_MATERIAL),
    End15To16CloseQueenless => ("endgame/15-16-gap0-1-queenless", 15, 16, ANY_MATERIAL),
    End15To16CloseOneRookEach => ("endgame/15-16-gap0-1-1r-each-noq", 15, 16, ANY_MATERIAL),
    End15To16CloseNoMajors => ("endgame/15-16-gap0-1-no-majors", 15, 16, ANY_MATERIAL),
    End9To12WideEvenQueenless => ("endgame/09-12-gap2plus-even-queenless", 9, 12, ANY_MATERIAL),
    End9To12WideEvenOneRookEach => ("endgame/09-12-gap2plus-even-1r-each-noq", 9, 12, ANY_MATERIAL),
    End9To12WideOddQueenless => ("endgame/09-12-gap2plus-odd-queenless", 9, 12, ANY_MATERIAL),
    End9To12WideOddOneRookEach => ("endgame/09-12-gap2plus-odd-1r-each-noq", 9, 12, ANY_MATERIAL),
    End13To16WideEvenQueenless => ("endgame/13-16-gap2plus-even-queenless", 13, 16, ANY_MATERIAL),
    End13To16WideOddQueenless => ("endgame/13-16-gap2plus-odd-queenless", 13, 16, ANY_MATERIAL),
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

    BishopsSame => ("endgame/bvb-same", 5, 20, &[Bishops]),
    BishopsOpposite => ("endgame/bvb-opposite", 6, 20, &[Bishops]),
    BishopKnight => ("endgame/bvn", 5, 20, &[BishopKnight]),
    Knights => ("endgame/nvn", 5, 20, &[Knights]),
    ;

    exact rbvrb_opposite ("rbvrb-opposite", 0x0110_0110) {
        (1, 1) => KRBPvKRBP: "KRBPvKRBP",
        (2, 1) => KRBPPvKRBP: "KRBPPvKRBP",
        (3, 1) => KRBPPPvKRBP: "KRBPPPvKRBP",
        (2, 2) => KRBPPvKRBPP: "KRBPPvKRBPP",
        (3, 2) => KRBPPPvKRBPP: "KRBPPPvKRBPP",
        (4, 2) => KRBPPPPvKRBPP: "KRBPPPPvKRBPP",
        (3, 3) => KRBPPPvKRBPPP: "KRBPPPvKRBPPP",
        (4, 3) => KRBPPPPvKRBPPP: "KRBPPPPvKRBPPP",
        (4, 4) => KRBPPPPvKRBPPPP: "KRBPPPPvKRBPPPP",
        (5, 4) => KRBPPPPPvKRBPPPP: "KRBPPPPPvKRBPPPP",
        (5, 5) => KRBPPPPPvKRBPPPPP: "KRBPPPPPvKRBPPPPP",
    }
    exact rbvrb_same ("rbvrb-same", 0x0110_0110) {
        (1, 0) => SameKRBPvKRB: "KRBPvKRB",
        (2, 0) => SameKRBPPvKRB: "KRBPPvKRB",
        (1, 1) => SameKRBPvKRBP: "KRBPvKRBP",
        (3, 2) => SameKRBPPPvKRBPP: "KRBPPPvKRBPP",
        (6, 4) => SameKRBPPPPPPvKRBPPPP: "KRBPPPPPPvKRBPPPP",
    }
    exact rbvrn ("rbvrn", 0x0110_0101) {
        (1, 1) => KRBPvKRNP: "KRBPvKRNP",
        (2, 1) => KRBPPvKRNP: "KRBPPvKRNP",
        (1, 2) => KRNPPvKRBP: "KRNPPvKRBP",
        (2, 2) => KRBPPvKRNPP: "KRBPPvKRNPP",
        (3, 2) => KRBPPPvKRNPP: "KRBPPPvKRNPP",
        (2, 3) => KRNPPPvKRBPP: "KRNPPPvKRBPP",
        (3, 3) => KRBPPPvKRNPPP: "KRBPPPvKRNPPP",
        (2, 4) => KRNPPPPvKRBPP: "KRNPPPPvKRBPP",
        (4, 3) => KRBPPPPvKRNPPP: "KRBPPPPvKRNPPP",
        (3, 4) => KRNPPPPvKRBPPP: "KRNPPPPvKRBPPP",
        (3, 5) => KRNPPPPPvKRBPPP: "KRNPPPPPvKRBPPP",
        (5, 4) => KRBPPPPPvKRNPPPP: "KRBPPPPPvKRNPPPP",
        (4, 5) => KRNPPPPPvKRBPPPP: "KRNPPPPPvKRBPPPP",
        (5, 5) => KRBPPPPPvKRNPPPPP: "KRBPPPPPvKRNPPPPP",
    }
    exact rnvrn ("rnvrn", 0x0101_0101) {
        (1, 0) => KRNPvKRN: "KRNPvKRN",
        (1, 1) => KRNPvKRNP: "KRNPvKRNP",
        (2, 1) => KRNPPvKRNP: "KRNPPvKRNP",
        (3, 1) => KRNPPPvKRNP: "KRNPPPvKRNP",
        (2, 2) => KRNPPvKRNPP: "KRNPPvKRNPP",
        (3, 2) => KRNPPPvKRNPP: "KRNPPPvKRNPP",
        (4, 2) => KRNPPPPvKRNPP: "KRNPPPPvKRNPP",
        (3, 3) => KRNPPPvKRNPPP: "KRNPPPvKRNPPP",
        (4, 3) => KRNPPPPvKRNPPP: "KRNPPPPvKRNPPP",
        (4, 4) => KRNPPPPvKRNPPPP: "KRNPPPPvKRNPPPP",
        (5, 4) => KRNPPPPPvKRNPPPP: "KRNPPPPPvKRNPPPP",
    }

    split BishopsOpposite ("bvb-opposite", Bishops) {
        (1, 1) => OppositeKBPvKBP: "KBPvKBP",
        (2, 0) => OppositeKBPPvKB: "KBPPvKB",
        (2, 1) => OppositeKBPPvKBP: "KBPPvKBP",
        (2, 2) => OppositeKBPPvKBPP: "KBPPvKBPP",
        (3, 0) => OppositeKBPPPvKB: "KBPPPvKB",
        (3, 1) => OppositeKBPPPvKBP: "KBPPPvKBP",
        (3, 2) => OppositeKBPPPvKBPP: "KBPPPvKBPP",
        (3, 3) => OppositeKBPPPvKBPPP: "KBPPPvKBPPP",
        (4, 1) => OppositeKBPPPPvKBP: "KBPPPPvKBP",
        (4, 2) => OppositeKBPPPPvKBPP: "KBPPPPvKBPP",
        (4, 3) => OppositeKBPPPPvKBPPP: "KBPPPPvKBPPP",
        (4, 4) => OppositeKBPPPPvKBPPPP: "KBPPPPvKBPPPP",
        (5, 3) => OppositeKBPPPPPvKBPPP: "KBPPPPPvKBPPP",
        (5, 4) => OppositeKBPPPPPvKBPPPP: "KBPPPPPvKBPPPP",
        (5, 5) => OppositeKBPPPPPvKBPPPPP: "KBPPPPPvKBPPPPP",
        (6, 5) => OppositeKBPPPPPPvKBPPPPP: "KBPPPPPPvKBPPPPP",
        (6, 6) => OppositeKBPPPPPPvKBPPPPPP: "KBPPPPPPvKBPPPPPP",
    }

    split BishopsSame ("bvb-same", Bishops) {
        (1, 1) => SameKBPvKBP: "KBPvKBP",
        (2, 1) => SameKBPPvKBP: "KBPPvKBP",
        (2, 2) => SameKBPPvKBPP: "KBPPvKBPP",
        (3, 1) => SameKBPPPvKBP: "KBPPPvKBP",
        (3, 2) => SameKBPPPvKBPP: "KBPPPvKBPP",
        (3, 3) => SameKBPPPvKBPPP: "KBPPPvKBPPP",
        (4, 3) => SameKBPPPPvKBPPP: "KBPPPPvKBPPP",
        (4, 4) => SameKBPPPPvKBPPPP: "KBPPPPvKBPPPP",
        (5, 3) => SameKBPPPPPvKBPPP: "KBPPPPPvKBPPP",
        (5, 4) => SameKBPPPPPvKBPPPP: "KBPPPPPvKBPPPP",
        (5, 5) => SameKBPPPPPvKBPPPPP: "KBPPPPPvKBPPPPP",
        (6, 4) => SameKBPPPPPPvKBPPPP: "KBPPPPPPvKBPPPP",
        (6, 5) => SameKBPPPPPPvKBPPPPP: "KBPPPPPPvKBPPPPP",
        (6, 6) => SameKBPPPPPPvKBPPPPPP: "KBPPPPPPvKBPPPPPP",
        (7, 6) => SameKBPPPPPPPvKBPPPPPP: "KBPPPPPPPvKBPPPPPP",
        (7, 7) => SameKBPPPPPPPvKBPPPPPPP: "KBPPPPPPPvKBPPPPPPP",
    }

    split BishopKnight ("bvn", BishopKnight) {
        (0, 1) => KNPvKB: "KNPvKB",
        (0, 2) => KNPPvKB: "KNPPvKB",
        (1, 0) => KBPvKN: "KBPvKN",
        (1, 1) => KBPvKNP: "KBPvKNP",
        (1, 2) => KNPPvKBP: "KNPPvKBP",
        (1, 3) => KNPPPvKBP: "KNPPPvKBP",
        (2, 0) => KBPPvKN: "KBPPvKN",
        (2, 1) => KBPPvKNP: "KBPPvKNP",
        (2, 2) => KBPPvKNPP: "KBPPvKNPP",
        (2, 3) => KNPPPvKBPP: "KNPPPvKBPP",
        (2, 4) => KNPPPPvKBPP: "KNPPPPvKBPP",
        (3, 1) => KBPPPvKNP: "KBPPPvKNP",
        (3, 2) => KBPPPvKNPP: "KBPPPvKNPP",
        (3, 3) => KBPPPvKNPPP: "KBPPPvKNPPP",
        (3, 4) => KNPPPPvKBPPP: "KNPPPPvKBPPP",
        (3, 5) => KNPPPPPvKBPPP: "KNPPPPPvKBPPP",
        (4, 2) => KBPPPPvKNPP: "KBPPPPvKNPP",
        (4, 3) => KBPPPPvKNPPP: "KBPPPPvKNPPP",
        (4, 4) => KBPPPPvKNPPPP: "KBPPPPvKNPPPP",
        (4, 5) => KNPPPPPvKBPPPP: "KNPPPPPvKBPPPP",
        (5, 3) => KBPPPPPvKNPPP: "KBPPPPPvKNPPP",
        (5, 4) => KBPPPPPvKNPPPP: "KBPPPPPvKNPPPP",
        (5, 5) => KBPPPPPvKNPPPPP: "KBPPPPPvKNPPPPP",
        (5, 6) => KNPPPPPPvKBPPPPP: "KNPPPPPPvKBPPPPP",
        (6, 6) => KBPPPPPPvKNPPPPPP: "KBPPPPPPvKNPPPPPP",
        (7, 6) => KBPPPPPPPvKNPPPPPP: "KBPPPPPPPvKNPPPPPP",
    }

    split Knights ("nvn", Knights) {
        (1, 0) => KNPvKN: "KNPvKN",
        (1, 1) => KNPvKNP: "KNPvKNP",
        (2, 0) => KNPPvKN: "KNPPvKN",
        (2, 1) => KNPPvKNP: "KNPPvKNP",
        (2, 2) => KNPPvKNPP: "KNPPvKNPP",
        (3, 1) => KNPPPvKNP: "KNPPPvKNP",
        (3, 2) => KNPPPvKNPP: "KNPPPvKNPP",
        (3, 3) => KNPPPvKNPPP: "KNPPPvKNPPP",
        (4, 2) => KNPPPPvKNPP: "KNPPPPvKNPP",
        (4, 3) => KNPPPPvKNPPP: "KNPPPPvKNPPP",
        (4, 4) => KNPPPPvKNPPPP: "KNPPPPvKNPPPP",
        (5, 3) => KNPPPPPvKNPPP: "KNPPPPPvKNPPP",
        (5, 5) => KNPPPPPvKNPPPPP: "KNPPPPPvKNPPPPP",
        (6, 4) => KNPPPPPPvKNPPPP: "KNPPPPPPvKNPPPP",
        (6, 6) => KNPPPPPPvKNPPPPPP: "KNPPPPPPvKNPPPPPP",
    }

    split Rooks5P ("rooks", Rooks) {
        (3, 2) => KRPPPvKRPP: "KRPPPvKRPP",
        (4, 1) => KRPPPPvKRP: "KRPPPPvKRP",
    }

    split Rooks8PlusP ("rooks", Rooks) {
        (5, 3) => KRPPPPPvKRPPP: "KRPPPPPvKRPPP",
        (5, 4) => KRPPPPPvKRPPPP: "KRPPPPPvKRPPPP",
        (5, 5) => KRPPPPPvKRPPPPP: "KRPPPPPvKRPPPPP",
        (6, 5) => KRPPPPPPvKRPPPPP: "KRPPPPPPvKRPPPPP",
        (7, 7) => KRPPPPPPPvKRPPPPPPP: "KRPPPPPPPvKRPPPPPPP",
    }
}

registry! { SinglePawnId, SINGLE_PAWN_REGISTRY,
    KBvKP => ("endgame/KBvKP", 4, 4, &[Exact(0x0010_0000)]),
    KNvKP => ("endgame/KNvKP", 4, 4, &[Exact(0x0001_0000)]),
    KRvKP => ("endgame/KRvKP", 4, 4, &[Exact(0x0100_0000)]),
    KBPvKR => ("endgame/rvb/KBPvKR", 5, 5, &[Exact(0x0100_0010)]),
    KNPvKR => ("endgame/rvn/KNPvKR", 5, 5, &[Exact(0x0100_0001)]),
    KRBvKRP => ("endgame/rbvr/KRBvKRP", 6, 6, &[Exact(0x0110_0100)]),
    KRNvKRP => ("endgame/rnvr/KRNvKRP", 6, 6, &[Exact(0x0101_0100)]),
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
    SinglePawn(SinglePawnId),
    KRvKB,
    KRvKN,
    Draw,
    KRvK,
    KQvK,
    KRvKR,
    KQvKQ,
    KRBvKR,
    KRNvKR,
    MinorDuel,
    QuietOppositeBishops,
    RookFortress,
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
        Self::KQvKQ,
        Self::KRBvKR,
        Self::KRNvKR,
        Self::MinorDuel,
        Self::QuietOppositeBishops,
        Self::RookFortress,
        Self::KBPvKB,
    ];

    pub fn trainable() -> impl Iterator<Item = Self> {
        GENERAL_REGISTRY
            .iter()
            .map(|entry| Self::General(entry.id))
            .chain(QUEENLESS_REGISTRY.iter().map(|e| Self::Queenless(e.id)))
            .chain([Self::KRvKB, Self::KRvKN])
            .chain(SINGLE_PAWN_REGISTRY.iter().map(|e| Self::SinglePawn(e.id)))
            .chain(PAWN_REGISTRY.iter().map(|e| Self::Pawns(e.id)))
    }

    pub fn all() -> impl Iterator<Item = Self> {
        Self::trainable().chain(Self::FIXED.iter().copied())
    }

    /// Dense, build-local column values. Never persist these in Parquet.
    pub fn index(self) -> usize {
        let q = GENERAL_REGISTRY.len();
        let r = q + QUEENLESS_REGISTRY.len();
        match self {
            Self::General(id) => id as usize,
            Self::Queenless(id) => q + id as usize,
            Self::KRvKB => r,
            Self::KRvKN => r + 1,
            Self::SinglePawn(id) => r + 2 + id as usize,
            Self::Pawns(id) => r + 2 + SINGLE_PAWN_REGISTRY.len() + id as usize,
            fixed => {
                r + 2
                    + SINGLE_PAWN_REGISTRY.len()
                    + PAWN_REGISTRY.len()
                    + Self::FIXED.iter().position(|&x| x == fixed).unwrap()
            }
        }
    }

    fn metadata(self) -> Metadata {
        let (name, range, families): (_, _, &'static [MaterialFamily]) = match self {
            Self::SinglePawn(id) => return SINGLE_PAWN_REGISTRY[id as usize].metadata,
            Self::Pawns(id) => return PAWN_REGISTRY[id as usize].metadata,
            Self::General(id) => return GENERAL_REGISTRY[id as usize].metadata,
            Self::Queenless(id) => return QUEENLESS_REGISTRY[id as usize].metadata,
            Self::KRvKB => ("endgame/KRvKB", (4, 4), &[Exact(0x0100_0010)]),
            Self::KRvKN => ("endgame/KRvKN", (4, 4), &[Exact(0x0100_0001)]),
            Self::KRvK => ("endgame/KRvK", (3, 3), &[Exact(0x0100_0000)]),
            Self::KQvK => ("endgame/KQvK", (3, 3), &[Exact(0x1000_0000)]),
            Self::KRvKR => ("endgame/KRvKR", (4, 4), &[Rooks]),
            Self::KQvKQ => ("endgame/KQvKQ", (4, 4), &[Queens]),
            Self::KRBvKR => ("endgame/KRBvKR", (5, 5), &[Exact(0x0110_0100)]),
            Self::KRNvKR => ("endgame/KRNvKR", (5, 5), &[Exact(0x0101_0100)]),
            Self::MinorDuel => (
                "endgame/minor-duel",
                (4, 4),
                &[Knights, BishopKnight, Bishops],
            ),
            Self::RookFortress => ("endgame/rooks/fortress", (5, 5), &[Rooks]),
            Self::QuietOppositeBishops => ("endgame/bvb-opposite/quiet", (6, 10), &[Bishops]),
            Self::KBPvKB => ("endgame/bvb-opposite/KBPvKB", (5, 5), &[Bishops]),
            Self::Draw => ("draw", (2, 20), &[Other, Pawns, Bishops]),
            Self::KPvK => ("endgame/KPvK", (3, 3), &[Pawns]),
        };
        Metadata {
            name,
            range,
            families,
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

impl GeneralId {
    fn profile(self) -> Profile {
        match GENERAL_REGISTRY[self as usize].metadata.families {
            [Queens] => Profile::Queens,
            [Exact(0x0100_0010 | 0x0110_0100)] => Profile::RookBishop,
            [Exact(0x0100_0001 | 0x0101_0100)] => Profile::RookKnight,
            _ => Profile::Attack,
        }
    }
}

impl QueenlessId {
    fn profile(self) -> Profile {
        if QUEENLESS_REGISTRY[self as usize].metadata.families == [Rooks] {
            Profile::Rooks
        } else {
            Profile::Queenless
        }
    }
}

fn models<T: Copy>(entries: &[Entry<T>], profile: impl Fn(T) -> Profile) -> Box<[Activity]> {
    entries
        .iter()
        .map(|entry| Activity::new(profile(entry.id)))
        .collect()
}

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
            .chain(family(
                &mut self.single_pawn,
                SINGLE_PAWN_REGISTRY,
                SinglePawn,
            ))
            .chain(family(&mut self.pawns, PAWN_REGISTRY, Pawns))
    }

    /// Untrained models for selective loading or initialization.
    #[cfg(any(test, feature = "runtime-weights"))]
    pub fn empty() -> Self {
        Self::unloaded()
    }

    fn unloaded() -> Self {
        Self {
            general: models(GENERAL_REGISTRY, GeneralId::profile),
            queenless: models(QUEENLESS_REGISTRY, QueenlessId::profile),
            single_pawn: SINGLE_PAWN_REGISTRY
                .iter()
                .map(|_| Default::default())
                .collect(),
            pawns: PAWN_REGISTRY.iter().map(|_| Default::default()).collect(),
            rvb: Default::default(),
            rvn: Default::default(),
        }
    }
}

pub(super) fn init() -> EvalState {
    let mut state = EvalState::unloaded();
    #[cfg(any(test, feature = "runtime-weights"))]
    let weights = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../weights");
    for (id, evaluator) in state.instances() {
        #[cfg(any(test, feature = "runtime-weights"))]
        evaluator.load(&id.weight_path(&weights)).unwrap();

        #[cfg(not(any(test, feature = "runtime-weights")))]
        {
            use EvaluatorId::*;
            let bytes: &[u8] = match id {
                General(i) => GENERAL_REGISTRY[i as usize].weights,
                Queenless(i) => QUEENLESS_REGISTRY[i as usize].weights,
                SinglePawn(i) => SINGLE_PAWN_REGISTRY[i as usize].weights,
                Pawns(i) => PAWN_REGISTRY[i as usize].weights,
                KRvKB => checkpoint!("endgame/KRvKB"),
                KRvKN => checkpoint!("endgame/KRvKN"),
                _ => unreachable!("fixed evaluator has no checkpoint"),
            };
            evaluator
                .load_bytes(bytes)
                .unwrap_or_else(|e| panic!("invalid weights for {}: {e}", id.name()));
        }
    }
    state
}

#[test]
fn evaluator_indices_are_dense() {
    for (i, id) in EvaluatorId::all().enumerate() {
        assert_eq!(id.index(), i);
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
        let stored = std::fs::read(path).unwrap();
        assert_eq!(
            bytes,
            crate::packed::unpack(&stored).unwrap().as_slice(),
            "{}",
            id.name()
        );
    };
    check(EvaluatorId::KRvKB, state.rvb.encode());
    check(EvaluatorId::KRvKN, state.rvn.encode());
    for entry in QUEENLESS_REGISTRY {
        let id = EvaluatorId::Queenless(entry.id);
        assert!(names.insert(id.name()));
        check(id, state.queenless[entry.id as usize].encode());
    }
    for entry in SINGLE_PAWN_REGISTRY {
        let id = EvaluatorId::SinglePawn(entry.id);
        assert!(names.insert(id.name()));
        check(id, state.single_pawn[entry.id as usize].encode());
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
