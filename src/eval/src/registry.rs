//! Stable CLI names and weight paths. Evaluator indices are internal to this build.
use crate::EvalState;
use crate::activity::{Model, Profile};

// Same QRBN counts as the Parquet material key, larger side first.
// An empty filter accepts every material configuration.
const ANY_MATERIAL: &[u32] = &[];
const PAWNS: u32 = 0;
const KNIGHTS: u32 = 0x0001_0001;
const BISHOPS: u32 = 0x0010_0010;
const BISHOP_KNIGHT: u32 = 0x0010_0001;
const ROOKS: u32 = 0x0100_0100;
const QUEENS: u32 = 0x1000_1000;

// A bit per enemy king bucket after reflecting our king onto files a–d.
// Buckets distinguish the home rank, the next rank and all other ranks.
#[cfg(any(test, feature = "training"))]
pub(crate) mod king_buckets {
    pub(crate) const ALL: u32 = 0xff_ffff;
    pub(crate) const SAME: u32 = 0x0f_0f0f;
    pub(crate) const OPPOSITE: u32 = 0xf0_f0f0;
    // kings_on_home_flanks allows a–c and g–h before reflection.
    pub(crate) const HOME: u32 = 0b0000_0111;
    pub(crate) const HOME_OPPOSITE: u32 = 0b1110_0000;
}

#[derive(Clone, Copy)]
struct Metadata {
    #[cfg(any(test, feature = "training"))]
    king_buckets: u32,
    name: &'static str,
    range: (u32, u32),
    material_keys: &'static [u32],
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
    (@buckets) => { king_buckets::ALL };
    (@buckets $mask:ident) => { king_buckets::$mask };
    ($kind:ident, $entries:ident, $($id:ident => ($name:expr, $min:expr, $max:expr, $material_keys:expr $(, $buckets:ident)?)),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum $kind { $($id),+ }

        static $entries: &[Entry<$kind>] = &[$(Entry {
            id: $kind::$id,
            metadata: Metadata { name: $name, range: ($min, $max), material_keys: $material_keys,
                #[cfg(any(test, feature = "training"))]
                king_buckets: registry!(@buckets $($buckets)?),
            },
            #[cfg(not(any(test, feature="runtime-weights")))]
            weights: checkpoint!($name),
        }),+];
    };
}

// Unlisted balances continue to use their family evaluator.
macro_rules! activity_registry {
    (@name $class:ident) => { stringify!($class) };
    (@name $class:ident $label:literal) => { $label };
    ($kind:ident, $entries:ident, $($id:ident => $metadata:tt,)* ;
     $(exact $method:ident ($path:literal, $key:expr, $pieces:literal) {
         $(($x:literal, $y:literal) => $class:ident $(: $label:literal)?,)+
     })+) => {
        registry! { $kind, $entries,
            $($id => $metadata,)*
            $($($class => (concat!("endgame/", $path, "/", activity_registry!(@name $class $($label)?)),
                           $pieces + $x + $y, $pieces + $x + $y, &[$key]),)+)+
        }

        impl $kind {
            $(pub(super) fn $method(pawns: (u32, u32)) -> Option<Self> {
                const ROUTES: [[Option<$kind>; 9]; 9] = {
                    let mut routes = [[None; 9]; 9];
                    $(
                        assert!(routes[$x][$y].is_none());
                        routes[$x][$y] = Some($kind::$class);
                    )+
                    routes
                };
                ROUTES[pawns.0 as usize][pawns.1 as usize]
            })+
        }
    };
}

activity_registry! { GeneralId, GENERAL_REGISTRY,
    OpeningEqualPawns => ("openings/25-32-queens-and-minors-equal-pawns", 25, 32, ANY_MATERIAL, SAME),
    OpeningEqualPawnsOppositeFlanks => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL, OPPOSITE),
    OpeningEqualPawnsFullMinors => ("openings/25-32-8m-equal-pawns", 25, 32, ANY_MATERIAL, SAME),
    OpeningEqualPawnsFullMinorsOppositeFlanks => ("openings/25-32-8m-equal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL, OPPOSITE),
    OpeningUnequalPawns => ("openings/25-32-queens-and-minors-unequal-pawns", 25, 32, ANY_MATERIAL, SAME),
    OpeningUnequalPawnsOppositeFlanks => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL, OPPOSITE),
    OpeningUnequalPawnsFullMinors => ("openings/25-32-8m-unequal-pawns", 25, 32, ANY_MATERIAL, SAME),
    OpeningUnequalPawnsFullMinorsOppositeFlanks => ("openings/25-32-8m-unequal-pawns-opposite-flanks", 25, 32, ANY_MATERIAL, OPPOSITE),
    OpeningEqualMaterial => ("openings/25-32-equal-material", 25, 32, ANY_MATERIAL, SAME),
    OpeningEqualMaterialOppositeFlanks => ("openings/25-32-equal-material-opposite-flanks", 25, 32, ANY_MATERIAL, OPPOSITE),
    OpeningEqualMaterialQueenless => ("openings/25-32-queenless-equal-material", 25, 32, ANY_MATERIAL),
    OpeningUnequalMaterial => ("openings/25-32-unequal-material", 25, 32, ANY_MATERIAL, SAME),
    OpeningUnequalMaterialOppositeFlanks => ("openings/25-32-unequal-material-opposite-flanks", 25, 32, ANY_MATERIAL, OPPOSITE),
    OpeningUnequalMaterialQueenless => ("openings/25-32-queenless-unequal-material", 25, 32, ANY_MATERIAL),

    EqualPawnsFlankKingsSemiOpen => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-semi-open-center", 25, 32, ANY_MATERIAL, HOME),
    EqualPawnsFlankKingsOpen => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-open-center", 25, 32, ANY_MATERIAL, HOME),
    EqualPawnsFlankKingsLocked => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-locked-center", 25, 32, ANY_MATERIAL, HOME),
    EqualPawnsFlankKingsFull => ("openings/25-32-queens-and-minors-equal-pawns-flank-kings-full-center", 25, 32, ANY_MATERIAL, HOME),
    EqualPawnsSemiOpen => ("openings/25-32-queens-and-minors-equal-pawns-semi-open-center", 25, 32, ANY_MATERIAL, SAME),
    EqualPawnsOpen => ("openings/25-32-queens-and-minors-equal-pawns-open-center", 25, 32, ANY_MATERIAL, SAME),
    EqualPawnsLocked => ("openings/25-32-queens-and-minors-equal-pawns-locked-center", 25, 32, ANY_MATERIAL, SAME),

    EqualPawnsOppositeSemiOpen => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks-semi-open-center", 25, 32, ANY_MATERIAL, OPPOSITE),
    EqualPawnsOppositeOpen => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks-open-center", 25, 32, ANY_MATERIAL, OPPOSITE),
    EqualPawnsOppositeLocked => ("openings/25-32-queens-and-minors-equal-pawns-opposite-flanks-locked-center", 25, 32, ANY_MATERIAL, OPPOSITE),

    EqualPawns8MinorsSemiOpen => ("openings/25-32-8m-equal-pawns-semi-open-center", 25, 32, ANY_MATERIAL, SAME),
    EqualPawns8MinorsOpen => ("openings/25-32-8m-equal-pawns-open-center", 25, 32, ANY_MATERIAL, SAME),
    EqualPawns8MinorsLocked => ("openings/25-32-8m-equal-pawns-locked-center", 25, 32, ANY_MATERIAL, SAME),

    UnequalPawnsSemiOpen => ("openings/25-32-queens-and-minors-unequal-pawns-semi-open-center", 25, 32, ANY_MATERIAL, SAME),
    UnequalPawnsOpen => ("openings/25-32-queens-and-minors-unequal-pawns-open-center", 25, 32, ANY_MATERIAL, SAME),
    UnequalPawnsLocked => ("openings/25-32-queens-and-minors-unequal-pawns-locked-center", 25, 32, ANY_MATERIAL, SAME),

    UnequalPawnsOppositeSemiOpen => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks-semi-open-center", 25, 32, ANY_MATERIAL, OPPOSITE),
    UnequalPawnsOppositeOpen => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks-open-center", 25, 32, ANY_MATERIAL, OPPOSITE),
    UnequalPawnsOppositeLocked => ("openings/25-32-queens-and-minors-unequal-pawns-opposite-flanks-locked-center", 25, 32, ANY_MATERIAL, OPPOSITE),

    UnequalPawns8MinorsSemiOpen => ("openings/25-32-8m-unequal-pawns-semi-open-center", 25, 32, ANY_MATERIAL, SAME),
    UnequalPawns8MinorsOpen => ("openings/25-32-8m-unequal-pawns-open-center", 25, 32, ANY_MATERIAL, SAME),
    UnequalPawns8MinorsLocked => ("openings/25-32-8m-unequal-pawns-locked-center", 25, 32, ANY_MATERIAL, SAME),

    EqualMaterialFlankKingsSemiOpen => ("openings/25-32-equal-material-flank-kings-semi-open-center", 25, 32, ANY_MATERIAL, HOME),
    EqualMaterialFlankKingsOpen => ("openings/25-32-equal-material-flank-kings-open-center", 25, 32, ANY_MATERIAL, HOME),
    EqualMaterialFlankKingsLocked => ("openings/25-32-equal-material-flank-kings-locked-center", 25, 32, ANY_MATERIAL, HOME),
    EqualMaterialFlankKingsFull => ("openings/25-32-equal-material-flank-kings-full-center", 25, 32, ANY_MATERIAL, HOME),
    EqualMaterialSemiOpen => ("openings/25-32-equal-material-semi-open-center", 25, 32, ANY_MATERIAL, SAME),
    EqualMaterialOpen => ("openings/25-32-equal-material-open-center", 25, 32, ANY_MATERIAL, SAME),
    EqualMaterialLocked => ("openings/25-32-equal-material-locked-center", 25, 32, ANY_MATERIAL, SAME),

    EqualMaterialOppositeSemiOpen => ("openings/25-32-equal-material-opposite-flanks-semi-open-center", 25, 32, ANY_MATERIAL, OPPOSITE),
    EqualMaterialOppositeOpen => ("openings/25-32-equal-material-opposite-flanks-open-center", 25, 32, ANY_MATERIAL, OPPOSITE),
    EqualMaterialOppositeLocked => ("openings/25-32-equal-material-opposite-flanks-locked-center", 25, 32, ANY_MATERIAL, OPPOSITE),

    UnequalMaterialFlankKingsSemiOpen => ("openings/25-32-unequal-material-flank-kings-semi-open-center", 25, 32, ANY_MATERIAL, HOME),
    UnequalMaterialFlankKingsOpen => ("openings/25-32-unequal-material-flank-kings-open-center", 25, 32, ANY_MATERIAL, HOME),
    UnequalMaterialFlankKingsLocked => ("openings/25-32-unequal-material-flank-kings-locked-center", 25, 32, ANY_MATERIAL, HOME),
    UnequalMaterialFlankKingsFull => ("openings/25-32-unequal-material-flank-kings-full-center", 25, 32, ANY_MATERIAL, HOME),
    UnequalMaterialSemiOpen => ("openings/25-32-unequal-material-semi-open-center", 25, 32, ANY_MATERIAL, SAME),
    UnequalMaterialOpen => ("openings/25-32-unequal-material-open-center", 25, 32, ANY_MATERIAL, SAME),
    UnequalMaterialLocked => ("openings/25-32-unequal-material-locked-center", 25, 32, ANY_MATERIAL, SAME),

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
    Mid17To20FlanksClose2Q2R => ("middlegame/17-20-gap0-1-flanks-2q2r", 17, 20, ANY_MATERIAL, HOME),
    Mid21To24FlanksClose2Q2R => ("middlegame/21-24-gap0-1-flanks-2q2r", 21, 24, ANY_MATERIAL, HOME),
    Mid17To20FlanksClose2Q4R => ("middlegame/17-20-gap0-1-flanks-2q4r", 17, 20, ANY_MATERIAL, HOME),
    Mid21To24FlanksClose2Q4R => ("middlegame/21-24-gap0-1-flanks-2q4r", 21, 24, ANY_MATERIAL, HOME),
    Mid17To20FlanksClose2Q0R => ("middlegame/17-20-gap0-1-flanks-2q0r", 17, 20, ANY_MATERIAL, HOME),
    Mid17To20FlanksCloseOther2R => ("middlegame/17-20-gap0-1-flanks-other2r", 17, 20, ANY_MATERIAL, HOME),
    Mid17To20FlanksCloseOther4R => ("middlegame/17-20-gap0-1-flanks-other4r", 17, 20, ANY_MATERIAL, HOME),
    Mid21To24FlanksCloseOther4R => ("middlegame/21-24-gap0-1-flanks-other4r", 21, 24, ANY_MATERIAL, HOME),
    MidFlanksCloseTwoQueens => ("middlegame/17-24-gap0-1-flanks-2q", 17, 24, ANY_MATERIAL, HOME),
    MidOppositeFlanksCloseTwoQueens => ("middlegame/17-24-gap0-1-opposite-flanks-2q", 17, 24, ANY_MATERIAL, HOME_OPPOSITE),
    MidFlanksCloseOther => ("middlegame/17-24-gap0-1-flanks-other", 17, 24, ANY_MATERIAL, HOME),
    MidOppositeFlanksCloseOther => ("middlegame/17-24-gap0-1-opposite-flanks-other", 17, 24, ANY_MATERIAL, HOME_OPPOSITE),

    Mid17To18CloseNoQueen => ("middlegame/17-18-gap0-1-noq", 17, 18, ANY_MATERIAL),
    Mid17To18CloseNoQueen2R => ("middlegame/17-18-gap0-1-noq2r", 17, 18, ANY_MATERIAL),
    Mid19To20CloseNoQueen => ("middlegame/19-20-gap0-1-noq", 19, 20, ANY_MATERIAL),
    Mid19To20CloseNoQueen2R => ("middlegame/19-20-gap0-1-noq2r", 19, 20, ANY_MATERIAL),
    Mid21To22CloseNoQueen => ("middlegame/21-22-gap0-1-noq", 21, 22, ANY_MATERIAL),
    Mid23To24CloseNoQueen => ("middlegame/23-24-gap0-1-noq", 23, 24, ANY_MATERIAL),
    Mid17To20WideNoQueen => ("middlegame/17-20-gap2plus-noq", 17, 20, ANY_MATERIAL),
    Mid21To24WideNoQueen => ("middlegame/21-24-gap2plus-noq", 21, 24, ANY_MATERIAL),
    Mid17To20FlanksCloseNoQueen2R => ("middlegame/17-20-gap0-1-flanks-noq2r", 17, 20, ANY_MATERIAL, HOME),
    Mid17To20FlanksCloseNoQueen4R => ("middlegame/17-20-gap0-1-flanks-noq4r", 17, 20, ANY_MATERIAL, HOME),
    Mid21To24FlanksCloseNoQueen4R => ("middlegame/21-24-gap0-1-flanks-noq4r", 21, 24, ANY_MATERIAL, HOME),
    MidFlanksCloseNoQueen => ("middlegame/17-24-gap0-1-flanks-noq", 17, 24, ANY_MATERIAL, HOME),
    MidOppositeFlanksCloseNoQueen => ("middlegame/17-24-gap0-1-opposite-flanks-noq", 17, 24, ANY_MATERIAL, HOME_OPPOSITE),

    End9To10CloseQueens => ("endgame/09-10-gap0-1-queens", 9, 10, ANY_MATERIAL),
    End11To12CloseQueens => ("endgame/11-12-gap0-1-queens", 11, 12, ANY_MATERIAL),
    End13To14CloseQueens => ("endgame/13-14-gap0-1-queens", 13, 14, ANY_MATERIAL),
    End15To16CloseQueens => ("endgame/15-16-gap0-1-queens", 15, 16, ANY_MATERIAL),
    End9To12WideEvenQueens => ("endgame/09-12-gap2plus-even-queens", 9, 12, ANY_MATERIAL),
    End9To12WideEvenQueenDuel => ("endgame/09-12-gap2plus-even-qvq", 9, 12, &[QUEENS]),
    End9To12WideOddQueens => ("endgame/09-12-gap2plus-odd-queens", 9, 12, ANY_MATERIAL),
    End9To12WideOddQueenDuel => ("endgame/09-12-gap2plus-odd-qvq", 9, 12, &[QUEENS]),
    End13To16WideEvenQueens => ("endgame/13-16-gap2plus-even-queens", 13, 16, ANY_MATERIAL),
    End13To16WideOddQueens => ("endgame/13-16-gap2plus-odd-queens", 13, 16, ANY_MATERIAL),

    UnequalWideRookless0P => ("endgame/unequal-gap2plus-rookless-0p", 3, 8, ANY_MATERIAL),
    UnequalWideRookless1P => ("endgame/unequal-gap2plus-rookless-1p", 3, 8, ANY_MATERIAL),
    UnequalWideRookless2P => ("endgame/unequal-gap2plus-rookless-2p", 3, 8, ANY_MATERIAL),
    UnequalWideRookless3PlusP => ("endgame/unequal-gap2plus-rookless-3pplus", 3, 8, ANY_MATERIAL),
    UnequalWideWithRook0P => ("endgame/unequal-gap2plus-rook-0p", 3, 8, ANY_MATERIAL),
    UnequalWideWithRook1P => ("endgame/unequal-gap2plus-rook-1p", 3, 8, ANY_MATERIAL),
    UnequalWideWithRook2P => ("endgame/unequal-gap2plus-rook-2p", 3, 8, ANY_MATERIAL),
    UnequalWideWithRook3PlusP => ("endgame/unequal-gap2plus-rook-3pplus", 3, 8, ANY_MATERIAL),
    UnequalClose0To1PQ => ("endgame/unequal-gap0-1-0-1pq", 3, 8, ANY_MATERIAL),
    UnequalClose2PQ => ("endgame/unequal-gap0-1-2pq", 3, 8, ANY_MATERIAL),
    UnequalClose3PlusPQ => ("endgame/unequal-gap0-1-3pluspq", 3, 8, ANY_MATERIAL),
    Equal0P => ("endgame/equal-gap0-3-0p", 3, 8, ANY_MATERIAL),
    Equal1P => ("endgame/equal-gap0-3-1p", 3, 8, ANY_MATERIAL),
    Equal2P => ("endgame/equal-gap0-3-2p", 3, 8, ANY_MATERIAL),
    Equal3PlusP => ("endgame/equal-gap0-3-3pplus", 3, 8, ANY_MATERIAL),
    EqualWideNoMinor0To1PQ => ("endgame/equal-gap4plus-no-minor-0-1pq", 3, 8, ANY_MATERIAL),
    EqualWideNoMinor2PlusPQ => ("endgame/equal-gap4plus-no-minor-2pluspq", 3, 8, ANY_MATERIAL),
    EqualWideMinor0To1PQ => ("endgame/equal-gap4plus-minor-0-1pq", 3, 8, ANY_MATERIAL),
    EqualWideMinor2PlusPQ => ("endgame/equal-gap4plus-minor-2pluspq", 3, 8, ANY_MATERIAL),
    ;
    exact queens ("queens", QUEENS, 4) {
        (1, 0) => KQPvKQ,
        (2, 0) => KQPPvKQ,
        (1, 1) => KQPvKQP,
        (3, 0) => KQPPPvKQ,
        (2, 1) => KQPPvKQP,
        (3, 1) => KQPPPvKQP,
        (2, 2) => KQPPvKQPP,
        (3, 2) => KQPPPvKQPP,
        (4, 2) => KQPPPPvKQPP,
        (3, 3) => KQPPPvKQPPP,
        (4, 3) => KQPPPPvKQPPP,
        (5, 3) => KQPPPPPvKQPPP,
        (4, 4) => KQPPPPvKQPPPP,
        (5, 4) => KQPPPPPvKQPPPP,
        (5, 5) => KQPPPPPvKQPPPPP,
        (6, 5) => KQPPPPPPvKQPPPPP,
    }
    exact bvk ("bvk", 0x0010_0000, 3) {
        (1, 0) => KBPvK,
        (1, 1) => KBPvKP,
        (0, 2) => KPPvKB,
        (2, 1) => KBPPvKP,
        (1, 2) => KPPvKBP,
        (2, 2) => KBPPvKPP,
        (1, 3) => KPPPvKBP,
        (3, 2) => KBPPPvKPP,
        (2, 3) => KPPPvKBPP,
    }
    exact nvk ("nvk", 0x0001_0000, 3) {
        (1, 1) => KNPvKP,
        (0, 2) => KPPvKN,
        (2, 1) => KNPPvKP,
        (1, 2) => KPPvKNP,
        (2, 2) => KNPPvKPP,
        (1, 3) => KPPPvKNP,
        (2, 3) => KPPPvKNPP,
    }
    exact rvk ("rvk", 0x0100_0000, 3) {
        (0, 2) => KPPvKR,
        (1, 2) => KRPvKPP,
        (0, 3) => KPPPvKR,
        (2, 2) => KRPPvKPP,
        (1, 3) => KPPPvKRP,
        (2, 3) => KRPPvKPPP,
    }
    exact qnvqn ("qnvqn", 0x1001_1001, 6) {
        (4, 3) => KQNPPPPvKQNPPP,
        (4, 4) => KQNPPPPvKQNPPPP,
        (5, 4) => KQNPPPPPvKQNPPPP,
    }
    exact qbvqb ("qbvqb", 0x1010_1010, 6) {
        (3, 2) => KQBPPPvKQBPP,
        (3, 3) => KQBPPPvKQBPPP,
        (4, 3) => KQBPPPPvKQBPPP,
        (4, 4) => KQBPPPPvKQBPPPP,
        (5, 4) => KQBPPPPPvKQBPPPP,
        (5, 5) => KQBPPPPPvKQBPPPPP,
    }
    exact qrvqr ("qrvqr", 0x1100_1100, 6) {
        (3, 2) => KQRPPPvKQRPP,
        (4, 2) => KQRPPPPvKQRPP,
        (3, 3) => KQRPPPvKQRPPP,
        (4, 3) => KQRPPPPvKQRPPP,
        (5, 3) => KQRPPPPPvKQRPPP,
        (4, 4) => KQRPPPPvKQRPPPP,
        (5, 4) => KQRPPPPPvKQRPPPP,
        (5, 5) => KQRPPPPPvKQRPPPPP,
    }
    exact qvr ("qvr", 0x1000_0100, 4) {
        (0, 1) => KRPvKQ,
        (1, 1) => KRPvKQP,
        (0, 2) => KRPPvKQ,
        (2, 1) => KQPPvKRP,
        (1, 2) => KRPPvKQP,
        (2, 2) => KRPPvKQPP,
        (3, 2) => KQPPPvKRPP,
    }
    exact qbvqn ("qbvqn", 0x1010_1001, 6) {
        (2, 3) => KQNPPPvKQBPP,
        (3, 3) => KQNPPPvKQBPPP,
        (4, 3) => KQBPPPPvKQNPPP,
        (3, 4) => KQNPPPPvKQBPPP,
        (4, 4) => KQNPPPPvKQBPPPP,
        (5, 4) => KQBPPPPPvKQNPPPP,
        (4, 5) => KQNPPPPPvKQBPPPP,
        (5, 5) => KQNPPPPPvKQBPPPPP,
    }
    exact rvb ("rvb", 0x0100_0010, 4) {
        (1, 0) => KRPvKB,
        (2, 0) => KRPPvKB,
        (1, 1) => KRPvKBP,
        (0, 2) => KBPPvKR,
        (2, 1) => KRPPvKBP,
        (1, 2) => KBPPvKRP,
        (3, 1) => KRPPPvKBP,
        (2, 2) => KRPPvKBPP,
        (1, 3) => KBPPPvKRP,
    }
    exact rvn ("rvn", 0x0100_0001, 4) {
        (1, 0) => KRPvKN,
        (1, 1) => KRPvKNP,
        (0, 2) => KNPPvKR,
        (2, 1) => KRPPvKNP,
        (1, 2) => KNPPvKRP,
        (2, 2) => KRPPvKNPP,
        (1, 3) => KNPPPvKRP,
    }
    exact rbvr ("rbvr", 0x0110_0100, 5) {
        (1, 0) => KRBPvKR,
        (2, 0) => KRBPPvKR,
        (1, 1) => KRBPvKRP,
        (0, 2) => KRPPvKRB,
        (2, 1) => KRBPPvKRP,
        (1, 2) => KRBPvKRPP,
        (0, 3) => KRPPPvKRB,
    }
    exact rnvr ("rnvr", 0x0101_0100, 5) {
        (1, 0) => KRNPvKR,
        (2, 0) => KRNPPvKR,
        (1, 1) => KRNPvKRP,
        (0, 2) => KRPPvKRN,
        (2, 1) => KRNPPvKRP,
        (1, 2) => KRNPvKRPP,
    }
}

activity_registry! { QueenlessId, QUEENLESS_REGISTRY,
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
    Rooks5P => ("endgame/rooks-5p", 9, 9, &[ROOKS]),
    Rooks6P => ("endgame/rooks-6p", 10, 10, &[ROOKS]),
    Rooks7P => ("endgame/rooks-7p", 11, 11, &[ROOKS]),
    Rooks8PlusP => ("endgame/rooks-8pplus", 12, 20, &[ROOKS]),

    BishopsSame => ("endgame/bvb-same", 5, 20, &[BISHOPS]),
    BishopsOpposite => ("endgame/bvb-opposite", 6, 20, &[BISHOPS]),
    BishopKnight => ("endgame/bvn", 5, 20, &[BISHOP_KNIGHT]),
    Knights => ("endgame/nvn", 5, 20, &[KNIGHTS]),
    ;

    exact rbvrb_opposite ("rbvrb-opposite", 0x0110_0110, 6) {
        (1, 1) => KRBPvKRBP,
        (2, 1) => KRBPPvKRBP,
        (3, 1) => KRBPPPvKRBP,
        (2, 2) => KRBPPvKRBPP,
        (3, 2) => KRBPPPvKRBPP,
        (4, 2) => KRBPPPPvKRBPP,
        (3, 3) => KRBPPPvKRBPPP,
        (4, 3) => KRBPPPPvKRBPPP,
        (5, 3) => OppositeKRBPPPPPvKRBPPP: "KRBPPPPPvKRBPPP",
        (4, 4) => KRBPPPPvKRBPPPP,
        (5, 4) => KRBPPPPPvKRBPPPP,
        (5, 5) => KRBPPPPPvKRBPPPPP,
    }
    exact rbvrb_same ("rbvrb-same", 0x0110_0110, 6) {
        (1, 0) => SameKRBPvKRB: "KRBPvKRB",
        (2, 0) => SameKRBPPvKRB: "KRBPPvKRB",
        (1, 1) => SameKRBPvKRBP: "KRBPvKRBP",
        (2, 1) => SameKRBPPvKRBP: "KRBPPvKRBP",
        (3, 1) => SameKRBPPPvKRBP: "KRBPPPvKRBP",
        (2, 2) => SameKRBPPvKRBPP: "KRBPPvKRBPP",
        (3, 2) => SameKRBPPPvKRBPP: "KRBPPPvKRBPP",
        (4, 2) => SameKRBPPPPvKRBPP: "KRBPPPPvKRBPP",
        (3, 3) => SameKRBPPPvKRBPPP: "KRBPPPvKRBPPP",
        (4, 3) => SameKRBPPPPvKRBPPP: "KRBPPPPvKRBPPP",
        (5, 3) => SameKRBPPPPPvKRBPPP: "KRBPPPPPvKRBPPP",
        (4, 4) => SameKRBPPPPvKRBPPPP: "KRBPPPPvKRBPPPP",
        (5, 4) => SameKRBPPPPPvKRBPPPP: "KRBPPPPPvKRBPPPP",
        (6, 4) => SameKRBPPPPPPvKRBPPPP: "KRBPPPPPPvKRBPPPP",
        (5, 5) => SameKRBPPPPPvKRBPPPPP: "KRBPPPPPvKRBPPPPP",
    }
    exact rbvrn ("rbvrn", 0x0110_0101, 6) {
        (1, 1) => KRBPvKRNP,
        (2, 1) => KRBPPvKRNP,
        (1, 2) => KRNPPvKRBP,
        (3, 1) => KRBPPPvKRNP,
        (2, 2) => KRBPPvKRNPP,
        (1, 3) => KRNPPPvKRBP,
        (3, 2) => KRBPPPvKRNPP,
        (2, 3) => KRNPPPvKRBPP,
        (4, 2) => KRBPPPPvKRNPP,
        (3, 3) => KRBPPPvKRNPPP,
        (2, 4) => KRNPPPPvKRBPP,
        (4, 3) => KRBPPPPvKRNPPP,
        (3, 4) => KRNPPPPvKRBPPP,
        (5, 3) => KRBPPPPPvKRNPPP,
        (4, 4) => KRNPPPPvKRBPPPP,
        (3, 5) => KRNPPPPPvKRBPPP,
        (5, 4) => KRBPPPPPvKRNPPPP,
        (4, 5) => KRNPPPPPvKRBPPPP,
        (6, 4) => KRBPPPPPPvKRNPPPP,
        (5, 5) => KRBPPPPPvKRNPPPPP,
    }
    exact rnvrn ("rnvrn", 0x0101_0101, 6) {
        (1, 0) => KRNPvKRN,
        (1, 1) => KRNPvKRNP,
        (2, 1) => KRNPPvKRNP,
        (3, 1) => KRNPPPvKRNP,
        (2, 2) => KRNPPvKRNPP,
        (3, 2) => KRNPPPvKRNPP,
        (4, 2) => KRNPPPPvKRNPP,
        (3, 3) => KRNPPPvKRNPPP,
        (4, 3) => KRNPPPPvKRNPPP,
        (5, 3) => KRNPPPPPvKRNPPP,
        (4, 4) => KRNPPPPvKRNPPPP,
        (5, 4) => KRNPPPPPvKRNPPPP,
        (6, 4) => KRNPPPPPPvKRNPPPP,
        (5, 5) => KRNPPPPPvKRNPPPPP,
    }

    exact rrbvrrn ("rrbvrrn", 0x0210_0201, 8) {
        (2, 3) => KRRNPPPvKRRBPP,
        (3, 3) => KRRNPPPvKRRBPPP,
        (4, 3) => KRRBPPPPvKRRNPPP,
        (3, 4) => KRRNPPPPvKRRBPPP,
        (5, 3) => KRRBPPPPPvKRRNPPP,
        (4, 4) => KRRNPPPPvKRRBPPPP,
        (3, 5) => KRRNPPPPPvKRRBPPP,
    }
    exact rrbvrrb ("rrbvrrb", 0x0210_0210, 8) {
        (3, 2) => KRRBPPPvKRRBPP,
        (3, 3) => KRRBPPPvKRRBPPP,
        (4, 3) => KRRBPPPPvKRRBPPP,
        (5, 3) => KRRBPPPPPvKRRBPPP,
        (4, 4) => KRRBPPPPvKRRBPPPP,
    }
    exact rrnvrrn ("rrnvrrn", 0x0201_0201, 8) {
        (3, 2) => KRRNPPPvKRRNPP,
        (3, 3) => KRRNPPPvKRRNPPP,
        (4, 3) => KRRNPPPPvKRRNPPP,
        (4, 4) => KRRNPPPPvKRRNPPPP,
    }
    exact bnvbn ("bnvbn", 0x0011_0011, 6) {
        (2, 1) => KBNPPvKBNP,
        (3, 2) => KBNPPPvKBNPP,
        (3, 3) => KBNPPPvKBNPPP,
        (4, 3) => KBNPPPPvKBNPPP,
        (4, 4) => KBNPPPPvKBNPPPP,
        (5, 4) => KBNPPPPPvKBNPPPP,
        (5, 5) => KBNPPPPPvKBNPPPPP,
    }
    exact bbvbn ("bbvbn", 0x0020_0011, 6) {
        (2, 2) => KBNPPvKBBPP,
        (3, 2) => KBBPPPvKBNPP,
        (2, 3) => KBNPPPvKBBPP,
        (3, 3) => KBNPPPvKBBPPP,
        (4, 3) => KBBPPPPvKBNPPP,
        (3, 4) => KBNPPPPvKBBPPP,
        (4, 4) => KBNPPPPvKBBPPPP,
        (5, 5) => KBNPPPPPvKBBPPPPP,
    }
    exact rbnvrbn ("rbnvrbn", 0x0111_0111, 8) {
        (3, 2) => KRBNPPPvKRBNPP,
        (3, 3) => KRBNPPPvKRBNPPP,
        (4, 3) => KRBNPPPPvKRBNPPP,
        (5, 3) => KRBNPPPPPvKRBNPPP,
        (4, 4) => KRBNPPPPvKRBNPPPP,
    }
    exact rbbvrbn ("rbbvrbn", 0x0120_0111, 8) {
        (3, 3) => KRBNPPPvKRBBPPP,
        (4, 3) => KRBBPPPPvKRBNPPP,
        (3, 4) => KRBNPPPPvKRBBPPP,
        (4, 4) => KRBNPPPPvKRBBPPPP,
    }
    exact rbnvrnn ("rbnvrnn", 0x0111_0102, 8) {
        (4, 4) => KRNNPPPPvKRBNPPPP,
    }
    exact rrvrr ("rrvrr", 0x0200_0200, 6) {
        (2, 1) => KRRPPvKRRP,
        (3, 1) => KRRPPPvKRRP,
        (2, 2) => KRRPPvKRRPP,
        (3, 2) => KRRPPPvKRRPP,
        (4, 2) => KRRPPPPvKRRPP,
        (3, 3) => KRRPPPvKRRPPP,
        (4, 3) => KRRPPPPvKRRPPP,
        (5, 3) => KRRPPPPPvKRRPPP,
        (4, 4) => KRRPPPPvKRRPPPP,
        (5, 4) => KRRPPPPPvKRRPPPP,
        (6, 4) => KRRPPPPPPvKRRPPPP,
        (5, 5) => KRRPPPPPvKRRPPPPP,
    }
    exact rbvr ("rbvr", 0x0110_0100, 5) {
        (3, 1) => KRBPPPvKRP,
        (2, 2) => KRBPPvKRPP,
        (1, 3) => KRPPPvKRBP,
        (3, 2) => KRBPPPvKRPP,
        (2, 3) => KRPPPvKRBPP,
        (4, 2) => KRBPPPPvKRPP,
        (3, 3) => KRBPPPvKRPPP,
        (2, 4) => KRPPPPvKRBPP,
        (4, 3) => KRBPPPPvKRPPP,
        (3, 4) => KRPPPPvKRBPPP,
        (4, 4) => KRBPPPPvKRPPPP,
        (3, 5) => KRPPPPPvKRBPPP,
    }
    exact rnvr ("rnvr", 0x0101_0100, 5) {
        (3, 1) => KRNPPPvKRP,
        (2, 2) => KRNPPvKRPP,
        (1, 3) => KRPPPvKRNP,
        (3, 2) => KRNPPPvKRPP,
        (2, 3) => KRPPPvKRNPP,
        (3, 3) => KRNPPPvKRPPP,
        (2, 4) => KRPPPPvKRNPP,
        (4, 3) => KRNPPPPvKRPPP,
        (3, 4) => KRPPPPvKRNPPP,
        (4, 4) => KRNPPPPvKRPPPP,
        (3, 5) => KRPPPPPvKRNPPP,
    }
    exact rvb ("rvb", 0x0100_0010, 4) {
        (3, 2) => KRPPPvKBPP,
        (2, 3) => KBPPPvKRPP,
        (3, 3) => KRPPPvKBPPP,
        (2, 4) => KBPPPPvKRPP,
        (3, 4) => KBPPPPvKRPPP,
        (4, 4) => KRPPPPvKBPPPP,
    }
    exact rvn ("rvn", 0x0100_0001, 4) {
        (3, 2) => KRPPPvKNPP,
        (2, 3) => KNPPPvKRPP,
        (3, 3) => KRPPPvKNPPP,
        (2, 4) => KNPPPPvKRPP,
        (3, 4) => KNPPPPvKRPPP,
    }

    exact opposite_bishops ("bvb-opposite", BISHOPS, 4) {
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

    exact same_bishops ("bvb-same", BISHOPS, 4) {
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

    exact bishop_knight ("bvn", BISHOP_KNIGHT, 4) {
        (0, 1) => KNPvKB,
        (0, 2) => KNPPvKB,
        (1, 0) => KBPvKN,
        (1, 1) => KBPvKNP,
        (1, 2) => KNPPvKBP,
        (1, 3) => KNPPPvKBP,
        (2, 0) => KBPPvKN,
        (2, 1) => KBPPvKNP,
        (2, 2) => KBPPvKNPP,
        (2, 3) => KNPPPvKBPP,
        (2, 4) => KNPPPPvKBPP,
        (3, 1) => KBPPPvKNP,
        (3, 2) => KBPPPvKNPP,
        (3, 3) => KBPPPvKNPPP,
        (3, 4) => KNPPPPvKBPPP,
        (3, 5) => KNPPPPPvKBPPP,
        (4, 2) => KBPPPPvKNPP,
        (4, 3) => KBPPPPvKNPPP,
        (4, 4) => KBPPPPvKNPPPP,
        (4, 5) => KNPPPPPvKBPPPP,
        (5, 3) => KBPPPPPvKNPPP,
        (5, 4) => KBPPPPPvKNPPPP,
        (5, 5) => KBPPPPPvKNPPPPP,
        (5, 6) => KNPPPPPPvKBPPPPP,
        (6, 6) => KBPPPPPPvKNPPPPPP,
        (7, 6) => KBPPPPPPPvKNPPPPPP,
    }

    exact knights ("nvn", KNIGHTS, 4) {
        (1, 0) => KNPvKN,
        (1, 1) => KNPvKNP,
        (2, 0) => KNPPvKN,
        (2, 1) => KNPPvKNP,
        (2, 2) => KNPPvKNPP,
        (3, 1) => KNPPPvKNP,
        (3, 2) => KNPPPvKNPP,
        (3, 3) => KNPPPvKNPPP,
        (4, 2) => KNPPPPvKNPP,
        (4, 3) => KNPPPPvKNPPP,
        (4, 4) => KNPPPPvKNPPPP,
        (5, 3) => KNPPPPPvKNPPP,
        (5, 5) => KNPPPPPvKNPPPPP,
        (6, 4) => KNPPPPPPvKNPPPP,
        (6, 6) => KNPPPPPPvKNPPPPPP,
    }

    exact rooks ("rooks", ROOKS, 4) {
        (2, 0) => KRPPvKR,
        (3, 0) => KRPPPvKR,
        (2, 1) => KRPPvKRP,
        (4, 0) => KRPPPPvKR,
        (3, 1) => KRPPPvKRP,
        (2, 2) => KRPPvKRPP,
        (4, 1) => KRPPPPvKRP,
        (3, 2) => KRPPPvKRPP,
        (4, 2) => KRPPPPvKRPP,
        (3, 3) => KRPPPvKRPPP,
        (4, 3) => KRPPPPvKRPPP,
        (5, 3) => KRPPPPPvKRPPP,
        (4, 4) => KRPPPPvKRPPPP,
        (5, 4) => KRPPPPPvKRPPPP,
        (5, 5) => KRPPPPPvKRPPPPP,
        (6, 5) => KRPPPPPPvKRPPPPP,
        (7, 7) => KRPPPPPPPvKRPPPPPPP,
    }
}

registry! { SinglePawnId, SINGLE_PAWN_REGISTRY,
    KBvKP => ("endgame/KBvKP", 4, 4, &[0x0010_0000]),
    KNvKP => ("endgame/KNvKP", 4, 4, &[0x0001_0000]),
    KRvKP => ("endgame/KRvKP", 4, 4, &[0x0100_0000]),
    KBPvKR => ("endgame/rvb/KBPvKR", 5, 5, &[0x0100_0010]),
    KNPvKR => ("endgame/rvn/KNPvKR", 5, 5, &[0x0100_0001]),
    KRBvKRP => ("endgame/rbvr/KRBvKRP", 6, 6, &[0x0110_0100]),
    KRNvKRP => ("endgame/rnvr/KRNvKRP", 6, 6, &[0x0101_0100]),
}

activity_registry! { NarrowId, NARROW_REGISTRY,
    Pawns => ("endgame/pawns", 5, 18, &[PAWNS]),
    ;
    exact pawns ("pawns", PAWNS, 2) {
        (1, 1) => KPvKP,
        (2, 0) => KPPvK,
        (2, 1) => KPPvKP,
        (2, 2) => KPPvKPP,
        (3, 1) => KPPPvKP,
        (3, 2) => KPPPvKPP,
        (3, 3) => KPPPvKPPP,
        (4, 1) => KPPPPvKP,
        (4, 2) => KPPPPvKPP,
        (4, 3) => KPPPPvKPPP,
        (4, 4) => KPPPPvKPPPP,
        (5, 2) => KPPPPPvKPP,
        (5, 3) => KPPPPPvKPPP,
        (5, 4) => KPPPPPvKPPPP,
        (5, 5) => KPPPPPvKPPPPP,
        (6, 4) => KPPPPPPvKPPPP,
        (6, 5) => KPPPPPPvKPPPPP,
        (6, 6) => KPPPPPPvKPPPPPP,
    }
    exact rooks ("rooks", ROOKS, 4) {
        (1, 0) => KRPvKR,
        (1, 1) => KRPvKRP,
    }
}

/// cbindgen:ignore
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EvaluatorId {
    Narrow(NarrowId),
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
    KQBvKQ,
    KQNvKQ,
    KNNvK,
    KBBvKB,
    KBNvKN,
    KBNvKB,
    QueenConversion,
    RookConversion,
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
        Self::KQBvKQ,
        Self::KQNvKQ,
        Self::KNNvK,
        Self::KBBvKB,
        Self::KBNvKN,
        Self::KBNvKB,
        Self::QueenConversion,
        Self::RookConversion,
        Self::MinorDuel,
        Self::QuietOppositeBishops,
        Self::RookFortress,
        Self::KBPvKB,
    ];

    pub fn is_activity(self) -> bool {
        matches!(
            self,
            Self::General(_) | Self::Queenless(_) | Self::Narrow(_)
        )
    }

    pub fn trainable() -> impl Iterator<Item = Self> {
        GENERAL_REGISTRY
            .iter()
            .map(|entry| Self::General(entry.id))
            .chain(QUEENLESS_REGISTRY.iter().map(|e| Self::Queenless(e.id)))
            .chain([Self::KRvKB, Self::KRvKN])
            .chain(SINGLE_PAWN_REGISTRY.iter().map(|e| Self::SinglePawn(e.id)))
            .chain(NARROW_REGISTRY.iter().map(|e| Self::Narrow(e.id)))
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
            Self::Narrow(id) => r + 2 + SINGLE_PAWN_REGISTRY.len() + id as usize,
            fixed => {
                r + 2
                    + SINGLE_PAWN_REGISTRY.len()
                    + NARROW_REGISTRY.len()
                    + Self::FIXED.iter().position(|&x| x == fixed).unwrap()
            }
        }
    }

    fn metadata(self) -> Metadata {
        let (name, range, material_keys): (_, _, &'static [u32]) = match self {
            Self::SinglePawn(id) => return SINGLE_PAWN_REGISTRY[id as usize].metadata,
            Self::Narrow(id) => return NARROW_REGISTRY[id as usize].metadata,
            Self::General(id) => return GENERAL_REGISTRY[id as usize].metadata,
            Self::Queenless(id) => return QUEENLESS_REGISTRY[id as usize].metadata,
            Self::KRvKB => ("endgame/KRvKB", (4, 4), &[0x0100_0010]),
            Self::KRvKN => ("endgame/KRvKN", (4, 4), &[0x0100_0001]),
            Self::KRvK => ("endgame/KRvK", (3, 3), &[0x0100_0000]),
            Self::KQvK => ("endgame/KQvK", (3, 3), &[0x1000_0000]),
            Self::KRvKR => ("endgame/KRvKR", (4, 4), &[ROOKS]),
            Self::KQvKQ => ("endgame/KQvKQ", (4, 4), &[QUEENS]),
            Self::KRBvKR => ("endgame/KRBvKR", (5, 5), &[0x0110_0100]),
            Self::KRNvKR => ("endgame/KRNvKR", (5, 5), &[0x0101_0100]),
            Self::KQBvKQ => ("endgame/KQBvKQ", (5, 5), &[0x1010_1000]),
            Self::KQNvKQ => ("endgame/KQNvKQ", (5, 5), &[0x1001_1000]),
            Self::KNNvK => ("endgame/KNNvK", (4, 4), &[0x0002_0000]),
            Self::KBBvKB => ("endgame/KBBvKB", (5, 5), &[0x0020_0010]),
            Self::KBNvKN => ("endgame/KBNvKN", (5, 5), &[0x0011_0001]),
            Self::KBNvKB => ("endgame/KBNvKB", (5, 5), &[0x0011_0010]),
            Self::QueenConversion => ("endgame/queen-conversion", (4, 24), ANY_MATERIAL),
            Self::RookConversion => ("endgame/rook-conversion", (4, 24), ANY_MATERIAL),
            Self::MinorDuel => (
                "endgame/minor-duel",
                (4, 4),
                &[KNIGHTS, BISHOP_KNIGHT, BISHOPS],
            ),
            Self::RookFortress => ("endgame/rooks/fortress", (5, 5), &[ROOKS]),
            Self::QuietOppositeBishops => ("endgame/bvb-opposite/quiet", (6, 10), &[BISHOPS]),
            Self::KBPvKB => ("endgame/bvb-opposite/KBPvKB", (5, 5), &[BISHOPS]),
            Self::Draw => ("draw", (2, 20), ANY_MATERIAL),
            Self::KPvK => ("endgame/KPvK", (3, 3), &[PAWNS]),
        };
        Metadata {
            #[cfg(any(test, feature = "training"))]
            king_buckets: king_buckets::ALL,
            name,
            range,
            material_keys,
        }
    }

    #[cfg(any(test, feature = "training"))]
    pub(super) fn king_buckets(self) -> u32 {
        self.metadata().king_buckets
    }
    pub fn name(self) -> &'static str {
        self.metadata().name
    }
    pub fn piece_range(self) -> (u32, u32) {
        self.metadata().range
    }
    pub fn material_keys(self) -> &'static [u32] {
        self.metadata().material_keys
    }
}

impl GeneralId {
    fn profile(self) -> Profile {
        use GeneralId::*;
        if GENERAL_REGISTRY[self as usize].metadata.range.0 >= 25 {
            return Profile::Opening;
        }
        match self {
            Mid17To18CloseNoQueen
            | Mid17To18CloseNoQueen2R
            | Mid19To20CloseNoQueen
            | Mid19To20CloseNoQueen2R
            | Mid21To22CloseNoQueen
            | Mid23To24CloseNoQueen
            | Mid17To20WideNoQueen
            | Mid21To24WideNoQueen
            | Mid17To20FlanksCloseNoQueen2R
            | Mid17To20FlanksCloseNoQueen4R
            | Mid21To24FlanksCloseNoQueen4R
            | MidFlanksCloseNoQueen
            | MidOppositeFlanksCloseNoQueen => return Profile::NoQueen,
            Mid17To20FlanksClose2Q0R
            | UnequalWideRookless0P
            | UnequalWideRookless1P
            | UnequalWideRookless2P
            | UnequalWideRookless3PlusP => return Profile::QueenMinor,
            EqualWideNoMinor0To1PQ | EqualWideNoMinor2PlusPQ => return Profile::QueenRook,
            _ => (),
        }
        match GENERAL_REGISTRY[self as usize].metadata.material_keys {
            [QUEENS] => Profile::Queens,
            [0x1100_1100 | 0x1000_0100 | 0x0100_0000] => Profile::QueenRook,
            [0x1010_1001 | 0x1010_1010 | 0x1001_1001] => Profile::QueenMinor,
            [0x0100_0010 | 0x0110_0100 | 0x0010_0000] => Profile::RookBishop,
            [0x0100_0001 | 0x0101_0100 | 0x0001_0000] => Profile::RookKnight,
            _ => Profile::Attack,
        }
    }
}

impl QueenlessId {
    fn profile(self) -> Profile {
        // Fold material features only when both sides have the same
        // number of rooks and minors. Bishops and knights count equally.
        let &[key] = QUEENLESS_REGISTRY[self as usize].metadata.material_keys else {
            return Profile::Queenless;
        };
        let counts = |side: u32| ((side >> 8) & 15, ((side >> 4) & 15) + (side & 15));
        let (rooks, minors) = counts(key);
        if counts(key >> 16) != (rooks, minors) {
            return Profile::Queenless;
        }
        match rooks + minors {
            1 if rooks == 1 => Profile::Rooks,
            1 => Profile::Minors,
            2 => Profile::TwoEach,
            3 => Profile::ThreeEach,
            _ => Profile::Queenless,
        }
    }
}

fn models<T: Copy, const W: usize>(
    entries: &[Entry<T>],
    profile: impl Fn(T) -> Profile,
) -> Box<[Model<W>]> {
    entries
        .iter()
        .map(|entry| Model::new(profile(entry.id)))
        .collect()
}

impl EvalState {
    #[cfg(feature = "training")]
    pub fn cpu_instances(
        &mut self,
    ) -> impl Iterator<Item = (EvaluatorId, &mut dyn crate::CpuTrainer)> {
        use EvaluatorId::*;
        [
            (KRvKB, &mut self.rvb as &mut dyn crate::CpuTrainer),
            (KRvKN, &mut self.rvn),
        ]
        .into_iter()
        .chain(
            self.single_pawn
                .iter_mut()
                .zip(SINGLE_PAWN_REGISTRY)
                .map(|(model, entry)| (SinglePawn(entry.id), model as &mut dyn crate::CpuTrainer)),
        )
    }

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
            .chain(family(&mut self.narrow, NARROW_REGISTRY, Narrow))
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
            narrow: models(NARROW_REGISTRY, |id| match id {
                NarrowId::KRPvKR | NarrowId::KRPvKRP => Profile::RookPawns,
                _ => Profile::Pawns,
            }),
            rvb: Default::default(),
            rvn: Default::default(),
        }
    }
}

pub(super) fn init() -> EvalState {
    let mut state = EvalState::unloaded();
    #[cfg(any(test, feature = "runtime-weights"))]
    let weights = std::env::var_os("CHESS_EVAL_WEIGHTS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../weights"));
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
                Narrow(i) => NARROW_REGISTRY[i as usize].weights,
                KRvKB => checkpoint!("endgame/KRvKB"),
                KRvKN => checkpoint!("endgame/KRvKN"),
                _ => unreachable!("fixed evaluator has no checkpoint"),
            };
            evaluator
                .load_bytes(bytes)
                .unwrap_or_else(|e| panic!("invalid weights for {}: {e}", id.name()));
            #[cfg(target_os = "linux")]
            release_checkpoint(bytes);
        }
    }
    state
}

// Only the decoded tables are used after startup. Let Linux drop the compressed
// pages as each model loads, keeping peak memory close to steady state.
#[cfg(all(target_os = "linux", not(any(test, feature = "runtime-weights"))))]
fn release_checkpoint(bytes: &'static [u8]) {
    use rustix::mm::{Advice, madvise};
    let page = rustix::param::page_size();
    let start = bytes.as_ptr().align_offset(page);
    let len = bytes.len().saturating_sub(start) / page * page;
    if len > 0 {
        // SAFETY: These are whole pages of immutable include_bytes! data in
        // the executable. A later read would fault in the same bytes.
        let ptr = bytes[start..].as_ptr().cast_mut().cast();
        let _ = unsafe { madvise(ptr, len, Advice::LinuxDontNeed) };
    }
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
        let stored = std::fs::read(&path).unwrap();
        #[cfg(feature = "metadata")]
        crate::Artifact::read(&path, &stored).unwrap();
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
    for entry in NARROW_REGISTRY {
        let id = EvaluatorId::Narrow(entry.id);
        assert!(names.insert(id.name()));
        check(id, state.narrow[entry.id as usize].encode());
    }
    for entry in GENERAL_REGISTRY {
        let id = EvaluatorId::General(entry.id);
        assert!(names.insert(id.name()));
        assert_eq!(id.name(), entry.metadata.name);
        check(id, state.general[entry.id as usize].encode());
    }
}
