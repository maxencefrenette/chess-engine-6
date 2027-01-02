//! Stable CLI names and weight paths. Evaluator indices are internal to this build.
use crate::EvalState;
use crate::activity::{Instance, Model, Profile};

// Same QRBN counts as the Parquet material key, larger side first.
// An empty filter accepts every material configuration.
const ANY_MATERIAL: &[u32] = &[];
const PAWNS: u32 = 0;
const KNIGHTS: u32 = 0x0001_0001;
const BISHOPS: u32 = 0x0010_0010;
const BISHOP_KNIGHT: u32 = 0x0010_0001;
const ROOKS: u32 = 0x0100_0100;
const QUEENS: u32 = 0x1000_1000;

#[derive(Clone, Copy)]
struct Metadata {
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
    ($kind:ident, $entries:ident, $($id:ident => ($name:expr, $min:expr, $max:expr, $material_keys:expr)),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum $kind { $($id),+ }

        static $entries: &[Entry<$kind>] = &[$(Entry {
            id: $kind::$id,
            metadata: Metadata { name: $name, range: ($min, $max), material_keys: $material_keys,
            },
            #[cfg(not(any(test, feature="runtime-weights")))]
            weights: checkpoint!($name),
        }),+];
    };
}

registry! { ActivityId, ACTIVITY_REGISTRY,
    OpeningEqual => ("openings/26-32-equal", 26, 32, ANY_MATERIAL),
    OpeningPawnGap => ("openings/26-32-pawn-gap", 26, 32, ANY_MATERIAL),
    OpeningPieceGap => ("openings/26-32-piece-gap", 26, 32, ANY_MATERIAL),
    MiddleQueenlessClose => ("middlegame/17-25-queenless-close", 17, 25, ANY_MATERIAL),
    MiddleQueenlessWide => ("middlegame/17-25-queenless-wide", 17, 25, ANY_MATERIAL),
    MiddleQueensClose => ("middlegame/17-25-queens-close", 17, 25, ANY_MATERIAL),
    MiddleQueensWide => ("middlegame/17-25-queens-wide", 17, 25, ANY_MATERIAL),

    EndQueens => ("endgame/09-16-queens", 9, 16, ANY_MATERIAL),
    SmallQueens => ("endgame/03-08-queens", 3, 8, ANY_MATERIAL),
    SmallQueenless => ("endgame/03-08-queenless", 3, 8, ANY_MATERIAL),

    BishopVsKing => ("endgame/bvk", 4, 8, &[0x0010_0000]),
    KnightVsKing => ("endgame/nvk", 4, 8, &[0x0001_0000]),
    RookVsKing => ("endgame/rvk", 5, 8, &[0x0100_0000]),
    RookVsBishopFew => ("endgame/rvb/1-4p", 5, 8, &[0x0100_0010]),
    RookVsKnightFew => ("endgame/rvn/1-4p", 5, 8, &[0x0100_0001]),
    RookBishopVsRookFew => ("endgame/rbvr/1-3p", 6, 8, &[0x0110_0100]),
    RookKnightVsRookFew => ("endgame/rnvr/1-3p", 6, 8, &[0x0101_0100]),
    QueensFew => ("endgame/queens/1-4p", 5, 8, &[QUEENS]),
    Queens => ("endgame/queens/5-12p", 9, 16, &[QUEENS]),
    QueenVsRook => ("endgame/qvr", 5, 16, &[0x1000_0100]),
    QueenAndPiece => ("endgame/queen-and-piece", 7, 16,
        &[0x1001_1001, 0x1010_1001, 0x1010_1010, 0x1100_1100]),

    EndQueenless => ("endgame/09-16-queenless", 9, 16, ANY_MATERIAL),

    BishopsSameFew => ("endgame/bvb-same/1-4p", 5, 8, &[BISHOPS]),
    BishopsOppositeFew => ("endgame/bvb-opposite/2-4p", 6, 8, &[BISHOPS]),
    BishopKnightFew => ("endgame/bvn/1-4p", 5, 8, &[BISHOP_KNIGHT]),
    KnightsFew => ("endgame/nvn/1-4p", 5, 8, &[KNIGHTS]),
    KRPPvKR => ("endgame/rooks/KRPPvKR", 6, 6, &[ROOKS]),
    KRPPvKRP => ("endgame/rooks/KRPPvKRP", 7, 7, &[ROOKS]),
    KRPPPvKR => ("endgame/rooks/KRPPPvKR", 7, 7, &[ROOKS]),
    KRPPvKRPP => ("endgame/rooks/KRPPvKRPP", 8, 8, &[ROOKS]),
    KRPPPvKRP => ("endgame/rooks/KRPPPvKRP", 8, 8, &[ROOKS]),
    KRPPPPvKR => ("endgame/rooks/KRPPPPvKR", 8, 8, &[ROOKS]),
    BishopsSame => ("endgame/bvb-same/5-16p", 9, 20, &[BISHOPS]),
    BishopsOpposite => ("endgame/bvb-opposite/5-16p", 9, 20, &[BISHOPS]),
    BishopKnight => ("endgame/bvn/5-16p", 9, 20, &[BISHOP_KNIGHT]),
    Knights => ("endgame/nvn/5-16p", 9, 20, &[KNIGHTS]),
    Rooks => ("endgame/rooks/5-16p", 9, 20, &[ROOKS]),
    RookVsBishop => ("endgame/rvb/5-12p", 9, 16, &[0x0100_0010]),
    RookVsKnight => ("endgame/rvn/5-12p", 9, 16, &[0x0100_0001]),
    RookBishopVsRook => ("endgame/rbvr/4-11p", 9, 16, &[0x0110_0100]),
    RookKnightVsRook => ("endgame/rnvr/4-11p", 9, 16, &[0x0101_0100]),

    TwoRooks => ("endgame/rrvrr", 7, 16, &[0x0200_0200]),
    RookAndMinor => ("endgame/rook-and-minor", 7, 16,
        &[0x0110_0110, 0x0110_0101, 0x0101_0101]),
    TwoRooksAndMinor => ("endgame/two-rooks-and-minor", 9, 16,
        &[0x0210_0210, 0x0210_0201, 0x0201_0201]),
    TwoMinors => ("endgame/two-minors", 7, 16,
        &[0x0002_0002, 0x0011_0002, 0x0011_0011, 0x0020_0002, 0x0020_0011, 0x0020_0020]),
    RookAndTwoMinors => ("endgame/rook-and-two-minors", 9, 16,
        &[0x0102_0102, 0x0111_0102, 0x0111_0111, 0x0120_0102, 0x0120_0111, 0x0120_0120]),

    Pawns => ("endgame/pawns", 4, 18, &[PAWNS]),
    KRPvKR => ("endgame/rooks/KRPvKR", 5, 5, &[ROOKS]),
    KRPvKRP => ("endgame/rooks/KRPvKRP", 6, 6, &[ROOKS]),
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

/// cbindgen:ignore
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EvaluatorId {
    Activity(ActivityId),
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
}

impl EvaluatorId {
    /// cbindgen:ignore
    const FIXED: &[Self] = &[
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
        matches!(self, Self::Activity(_))
    }

    pub fn trainable() -> impl Iterator<Item = Self> {
        ACTIVITY_REGISTRY
            .iter()
            .map(|entry| Self::Activity(entry.id))
            .chain([Self::KRvKB, Self::KRvKN])
            .chain(SINGLE_PAWN_REGISTRY.iter().map(|e| Self::SinglePawn(e.id)))
    }

    pub fn all() -> impl Iterator<Item = Self> {
        Self::trainable().chain(Self::FIXED.iter().copied())
    }

    /// Dense, build-local column values. Never persist these in Parquet.
    pub fn index(self) -> usize {
        let n = ACTIVITY_REGISTRY.len();
        match self {
            Self::Activity(id) => id as usize,
            Self::KRvKB => n,
            Self::KRvKN => n + 1,
            Self::SinglePawn(id) => n + 2 + id as usize,
            fixed => {
                n + 2
                    + SINGLE_PAWN_REGISTRY.len()
                    + Self::FIXED.iter().position(|&x| x == fixed).unwrap()
            }
        }
    }

    fn metadata(self) -> Metadata {
        let (name, range, material_keys): (_, _, &'static [u32]) = match self {
            Self::SinglePawn(id) => return SINGLE_PAWN_REGISTRY[id as usize].metadata,
            Self::Activity(id) => return ACTIVITY_REGISTRY[id as usize].metadata,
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
            Self::QueenConversion => ("endgame/queen-conversion", (4, 25), ANY_MATERIAL),
            Self::RookConversion => ("endgame/rook-conversion", (4, 25), ANY_MATERIAL),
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
            name,
            range,
            material_keys,
        }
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

impl ActivityId {
    fn model(self) -> Instance {
        use ActivityId::*;
        let profile = match self {
            OpeningEqual | OpeningPawnGap | OpeningPieceGap => Profile::Opening,
            MiddleQueensWide | MiddleQueenlessWide => Profile::Imbalanced,
            MiddleQueenlessClose | SmallQueenless | EndQueenless => Profile::NoQueen,
            MiddleQueensClose | EndQueens | SmallQueens | BishopVsKing | KnightVsKing
            | QueenAndPiece => Profile::Attack,
            Queens => Profile::Queens,
            QueenVsRook | RookVsKing => Profile::QueenRook,
            RookBishopVsRookFew => Profile::RookBishop,
            RookKnightVsRookFew => Profile::RookKnight,
            RookVsBishop | RookVsKnight | RookBishopVsRook | RookKnightVsRook => Profile::Queenless,
            KRPPvKR | KRPPvKRP | KRPPPvKR | KRPPvKRPP | KRPPPvKRP | KRPPPPvKR | BishopKnightFew
            | BishopsOppositeFew | BishopsSameFew | KnightsFew | QueensFew | RookVsBishopFew
            | RookVsKnightFew | KRPvKR | KRPvKRP => Profile::PiecePawns,
            Rooks => Profile::Rooks,
            Knights | BishopsOpposite | BishopsSame | BishopKnight => Profile::Minors,
            TwoRooks | RookAndMinor | TwoMinors => Profile::TwoEach,
            RookAndTwoMinors | TwoRooksAndMinor => Profile::ThreeEach,
            Pawns => Profile::Pawns,
        };
        match self {
            KRPvKR | KRPvKRP => Instance::W32H8(Model::new(profile)),
            _ if profile == Profile::Opening => Instance::W64H4(Model::new(profile)),
            _ => Instance::W64H8(Model::new(profile)),
        }
    }
}

impl EvalState {
    #[cfg(feature = "training")]
    pub fn prepare_training(&mut self, ids: &[EvaluatorId]) -> crate::TrainingBatch<'_> {
        let mut batch = crate::TrainingBatch::default();
        for (id, model) in self.instances() {
            if ids.contains(&id) {
                model.prepare_training(id, &mut batch);
            }
        }
        batch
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
        family(&mut self.activity, ACTIVITY_REGISTRY, Activity)
            .chain([
                (KRvKB, &mut self.rvb as &mut dyn Evaluator),
                (KRvKN, &mut self.rvn),
            ])
            .chain(family(
                &mut self.single_pawn,
                SINGLE_PAWN_REGISTRY,
                SinglePawn,
            ))
    }

    /// Untrained models for selective loading or initialization.
    #[cfg(any(test, feature = "runtime-weights"))]
    pub fn empty() -> Self {
        Self::unloaded()
    }

    fn unloaded() -> Self {
        Self {
            activity: ACTIVITY_REGISTRY.iter().map(|e| e.id.model()).collect(),
            single_pawn: SINGLE_PAWN_REGISTRY
                .iter()
                .map(|_| Default::default())
                .collect(),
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
                Activity(i) => ACTIVITY_REGISTRY[i as usize].weights,
                SinglePawn(i) => SINGLE_PAWN_REGISTRY[i as usize].weights,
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

#[test]
fn evaluator_names_are_unique() {
    let mut names = std::collections::HashSet::new();
    for id in EvaluatorId::all() {
        assert!(names.insert(id.name()), "duplicate evaluator {}", id.name());
    }
}
