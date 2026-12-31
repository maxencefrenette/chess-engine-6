//! Sparse, side-relative features shared by evaluation and training.
//! Each index selects a row of learned weights. Keep the row layout stable
//! within a weight version, including features which can occur more than once.
use crate::{
    EvalBoard,
    bitboard::{distance, orient, passed_pawns, pawn_attacks, square},
    see::See,
};
use shakmaty::{Bitboard, Square, attacks};

use super::layout::*;
mod endgame;
mod threats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Opening,
    Attack,
    NoQueen,
    Queens,
    QueenRook,
    QueenMinor,
    RookBishop,
    RookKnight,
    Queenless,
    Minors,
    TwoEach,
    ThreeEach,
    Rooks,
}

impl Profile {
    pub const fn roles(self) -> u8 {
        match self {
            Self::NoQueen => ALL & !(1 << 4),
            Self::Queens => QUEENS,
            Self::QueenRook => QUEENS | (1 << 3),
            Self::QueenMinor => ALL & !(1 << 3),
            Self::RookBishop => ROOK_BISHOP,
            Self::RookKnight => ROOK_KNIGHT,
            _ => ALL,
        }
    }

    // These profiles have equal non-pawn values and counts on both sides.
    pub(super) const fn cached_pieces(self) -> Option<usize> {
        if cfg!(feature = "training") {
            return None;
        }
        match self {
            Self::Minors | Self::Rooks => Some(1),
            Self::TwoEach => Some(2),
            Self::ThreeEach => Some(3),
            _ => None,
        }
    }

    pub const fn rows(self) -> usize {
        self.full_rows() - omitted(self.roles())
    }

    pub(super) const fn has_links(self) -> bool {
        self.full_rows() == KING_PIECE_SQUARE.end
    }

    pub const fn full_rows(self) -> usize {
        match self {
            Self::Opening => OPENING_SQUARE.end,
            Self::Queenless | Self::TwoEach | Self::ThreeEach => TARGETS.end,
            Self::Minors => MATERIAL_BY_PAWNS.end,
            Self::Rooks => ROOK_PAWN_DISTANCE.end,
            _ => KING_PIECE_SQUARE.end,
        }
    }
}

// Dispatch once per position. Each specialization gets its feature offsets
// and branches from the same profile used to load and train the model.
trait Layout {
    const PROFILE: Profile;
    const MASK: u8 = Self::PROFILE.roles();
    const OPENING: bool = matches!(Self::PROFILE, Profile::Opening);
    const LINKS: bool = Self::PROFILE.has_links();
    const ATTACK: bool = Self::OPENING || Self::LINKS;
    const TARGETS: bool = matches!(
        Self::PROFILE,
        Profile::Queenless | Profile::TwoEach | Profile::ThreeEach
    );
    const MINORS: bool = matches!(Self::PROFILE, Profile::Minors);
    const FOLD: bool = Self::PROFILE.cached_pieces().is_some();
    const ROOKS: bool = matches!(Self::PROFILE, Profile::Rooks);
}

// A queen or knight can reach eight occupied squares in addition to its
// square and mobility rows. Include attacked pieces, pins and global rows.
const MAX_INDICES: usize = 16 * (2 + 8) + 64;

// Each side can also include up to nine cached material rows.
const _: () = assert!((MAX_INDICES + 9) * 128 <= i16::MAX as usize);

#[derive(Default)]
pub(in crate::activity) struct Indices<'a> {
    ids: arrayvec::ArrayVec<u16, MAX_INDICES>,
    table: &'a [super::FeatureRow],
    pub(super) material: usize,
}

impl Indices<'_> {
    #[inline(always)]
    fn push(&mut self, index: usize) {
        self.ids.push(index as u16);
        debug_assert!(self.table.is_empty() || index < self.table.len());
        // Prefetch the row while extracting features. Accumulation
        // still indexes the table normally, with a checked load.
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let ptr = self.table.as_ptr().wrapping_add(index).cast::<i8>();
            // SAFETY: SSE is available on x86-64. Prefetch never
            // dereferences the pointer, including on an untrained model.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(ptr);
            }
        }
    }

    pub fn as_slice(&self) -> &[u16] {
        &self.ids
    }
}

#[derive(Default)]
pub(in crate::activity) struct Features<'a> {
    /// Side to move first, then the opponent.
    pub sides: [Indices<'a>; 2],
    pub material: i32,
    pub capture: i32,
}

impl<'a> Features<'a> {
    #[inline]
    pub fn new(table: &'a [super::FeatureRow]) -> Self {
        Self {
            sides: std::array::from_fn(|_| Indices {
                table,
                ..Indices::default()
            }),
            material: 0,
            capture: 0,
        }
    }

    #[cfg(test)]
    fn extract(board: &EvalBoard, white: bool, profile: Profile) -> Self {
        let mut features = Self::default();
        features.fill(board, white, profile);
        features
    }

    // Fill the caller's buffer in place. Moving a Features copies both full
    // index buffers, even when only a handful of entries are active.
    #[inline]
    pub fn fill(&mut self, board: &EvalBoard, white: bool, profile: Profile) {
        for indices in &mut self.sides {
            indices.ids.clear();
            indices.material = 0;
        }
        macro_rules! dispatch {
            ($($name:ident),+) => {
                match profile {
                    $(Profile::$name => {
                        struct $name;
                        impl Layout for $name { const PROFILE: Profile = Profile::$name; }
                        self.extract_profile::<$name>(board, white)
                    })+
                }
            }
        }
        dispatch!(
            Opening, Attack, NoQueen, Queens, QueenRook, QueenMinor, RookBishop, RookKnight,
            Queenless, Minors, TwoEach, ThreeEach, Rooks
        );
    }

    #[inline(always)]
    fn extract_profile<L: Layout>(&mut self, board: &EvalBoard, white: bool) {
        // Number only the target roles this material can contain. Both views
        // use the same numbering, with pawns always first.
        let mut roles = [0u8; 64];
        if L::LINKS || L::TARGETS {
            let pieces = [
                board.knights,
                board.bishops,
                board.rooks,
                board.queens,
                board.kings,
            ];
            for (i, bits) in pieces.into_iter().enumerate() {
                if L::MASK & (2 << i) == 0 {
                    debug_assert_eq!(bits, 0, "unexpected piece for material profile");
                    continue;
                }
                let target = if L::TARGETS {
                    // No queens in these endings, so the king follows the rook.
                    (i + 1).min(4) as u8
                } else {
                    (L::MASK & ((2 << i) - 1)).count_ones() as u8
                };
                for sq in Bitboard(bits) {
                    roles[sq as usize] = target;
                }
            }
        }
        let [us_rows, them_rows] = &mut self.sides;
        let ours = Pieces::new(board, white);
        let theirs = Pieces::new(board, !white);
        let us = Side::new::<L>(board, white, &ours, &theirs, &roles, us_rows);
        let them = Side::new::<L>(board, !white, &theirs, &ours, &roles, them_rows);
        self.capture = us.threats::<L>(board, &them, us_rows);
        them.threats::<L>(board, &us, them_rows);
        self.material = us.material - them.material;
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

// All piece features use the same rank and file reflections. The king
// and endgame tables distinguish same-flank from opposite-flank kings.
struct Squares {
    flip: usize,
    flank: usize,
    bucket: usize,
}

impl Squares {
    #[inline]
    fn new(white: bool, king: Square, enemy: Square) -> Self {
        let flip = if white { 0 } else { 56 } ^ if king as usize & 4 != 0 { 7 } else { 0 };
        let flank = ((king as usize ^ enemy as usize) & 4) << 4;
        // The enemy king's file and distance from its back rank, capped at two.
        let their_king = enemy as usize ^ flip ^ 56;
        let bucket = (their_king / 8).min(2) * 8 + their_king % 8;
        Self {
            flip,
            flank,
            bucket,
        }
    }

    #[inline]
    fn piece<L: Layout>(&self, role: usize, relative: usize) -> usize {
        if L::ATTACK {
            let role = (L::MASK & ((1 << role) - 1)).count_ones() as usize;
            let index = (self.bucket * roles_per_bucket(L::MASK) + role) * 64 + relative;
            if L::OPENING {
                OPENING_SQUARE.row(index)
            } else {
                KING_PIECE_SQUARE.row(index) - omitted_contacts(L::MASK)
            }
        } else {
            PIECE_SQUARE.row(role * 128 + self.flank + relative)
        }
    }

    // Include both captures and defended pieces. In queenless endings the
    // roles and target square suffice. Elsewhere keep the attacker's origin.
    #[inline(always)]
    fn contacts<L: Layout>(
        &self,
        role: usize,
        from: Square,
        targets: u64,
        other: u64,
        roles: &[u8; 64],
        rows: &mut Indices,
    ) {
        if !L::LINKS && !L::TARGETS {
            return;
        }
        for to in Bitboard(targets) {
            let enemy = usize::from((1u64 << to as u32) & other != 0);
            let target = usize::from(roles[to as usize]);
            let square = to as usize ^ self.flip;
            if L::TARGETS {
                let index = ((target + 5 * enemy) * 5 + role.min(4)) * 64 + square;
                rows.push(TARGETS.row(index));
            } else {
                let skipped = links(!L::MASK & ((1 << role) - 1));
                let target = target + L::MASK.count_ones() as usize * enemy;
                let link = LINK_INDEX[role][from as usize ^ self.flip][square];
                debug_assert_ne!(link, u16::MAX);
                rows.push(CONTACTS.row(target * links(L::MASK) + usize::from(link) - skipped));
            }
        }
    }

    #[inline(always)]
    fn pawns<L: Layout>(&self, white: bool, us: &Pieces, them: &Pieces, rows: &mut Indices) -> u64 {
        let king = us.king;
        let enemy = them.king;
        let relative = orient(white);
        let ours = relative(us.pawns);
        let theirs = relative(them.pawns);
        let passed = passed_pawns(ours, theirs);
        let adjacent = ((ours & !FILE_A) >> 1) | ((ours & !FILE_H) << 1);
        let supported = adjacent << 8;
        let blocked = relative(us.own | them.own) >> 8;
        let unsafe_push = relative(them.pawn_attacks) >> 8;
        let pawn_blocked = theirs >> 8;
        for sq in Bitboard(ours) {
            let bit = 1u64 << sq as u32;
            let flags = usize::from(bit & passed != 0)
                | (usize::from(bit & supported != 0) << 1)
                | (usize::from(bit & adjacent != 0) << 2)
                | (usize::from(bit & blocked != 0) << 3)
                | (usize::from(bit & unsafe_push != 0) << 4)
                | (usize::from(bit & pawn_blocked != 0) << 5);
            let square = sq as usize ^ (self.flip & 7);
            rows.push(self.piece::<L>(0, square));
            rows.push(PAWN_STATE.row(square * 64 + flags));
            if !L::ATTACK {
                // Measure both kings from the pawn's next square during this pass.
                let next = Square::new((sq as u32 + 8).min(63) ^ (self.flip as u32 & 56));
                let offset = (flags & 1) * 64 + distance(king, next) * 8 + distance(enemy, next);
                let file = square & 7;
                rows.push(PAWN_RANK_DISTANCE.row((square >> 3) * 128 + offset));
                rows.push(PAWN_FILE_DISTANCE.row(file.min(7 - file) * 128 + offset));
            }
        }
        if L::ATTACK {
            // The 3x3 home pawn pattern, centered on the king's file when
            // possible. Mirror files so the king always lies on a–d.
            let file = (king as usize ^ self.flip) & 7;
            let home = if self.flip & 7 == 0 {
                ours
            } else {
                ours.reverse_bits().swap_bytes()
            };
            let window = home >> file.saturating_sub(1);
            let shelter = (window >> 8 & 7) | (window >> 13 & 56) | (window >> 18 & 448);
            rows.push(SHELTER.row(file * 512 + shelter as usize));
        }
        passed
    }
}

// Pawn attacks and the king zone are needed from both perspectives.
struct Pieces {
    own: u64,
    king: Square,
    zone: u64,
    pawns: u64,
    pawn_attacks: u64,
}

impl Pieces {
    #[inline(always)]
    fn new(board: &EvalBoard, white: bool) -> Self {
        let own = if white { board.white } else { board.black };
        let king = square(own & board.kings);
        let pawns = own & board.pawns;
        Self {
            own,
            king,
            zone: attacks::king_attacks(king).0,
            pawns,
            pawn_attacks: pawn_attacks(pawns, white),
        }
    }
}

struct Side {
    white: bool,
    own: u64,
    pawns: u64,
    passers: u64,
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
    fn new<L: Layout>(
        board: &EvalBoard,
        white: bool,
        ours: &Pieces,
        theirs: &Pieces,
        roles: &[u8; 64],
        rows: &mut Indices,
    ) -> Self {
        let Pieces {
            own,
            king,
            zone,
            pawns,
            pawn_attacks: attacks,
        } = *ours;
        let other = theirs.own;
        let occupied = Bitboard(own | other);
        let enemy = theirs.king;
        let enemy_zone = theirs.zone;
        let west = (pawns & !FILE_A) >> 1;
        let east = (pawns & !FILE_H) << 1;
        let mut twice = (zone & attacks) | forward(west & east, white);
        let mut all = zone | attacks;
        let mut moves = [attacks, 0, 0, 0, 0, zone];
        let mut material = pawns.count_ones() as i32;

        let squares = Squares::new(white, king, enemy);
        let passers = squares.pawns::<L>(white, ours, theirs, rows);
        let contacts = |rows: &mut Indices, role: usize, from: Square, moves: u64| {
            squares.contacts::<L>(role, from, moves & occupied.0, other, roles, rows);
        };
        if L::LINKS || L::TARGETS {
            // Keep the two diagonals separate. A pawn defended by two
            // pawns must contribute one contact for each origin.
            let step = if white { 8 } else { -8 };
            for (mask, delta) in [(west, step - 1), (east, step + 1)] {
                for to in Bitboard(forward(mask, white) & occupied.0) {
                    let from = Square::new((to as i32 - delta) as u32);
                    contacts(rows, 0, from, 1u64 << to as u32);
                }
            }
        }

        let usable = !(own | theirs.pawn_attacks);
        let mut add =
            |i: usize, pieces: u64, value: i32, attacks: fn(Square, Bitboard) -> Bitboard| {
                if L::MASK & (1 << i) == 0 {
                    return;
                }
                let pieces = own & pieces;
                material += pieces.count_ones() as i32 * value;
                for sq in Bitboard(pieces) {
                    let reachable = attacks(sq, occupied).0;
                    moves[i] |= reachable;
                    twice |= all & reachable;
                    all |= reachable;
                    rows.push(squares.piece::<L>(i, sq as usize ^ squares.flip));
                    contacts(rows, i, sq, reachable);
                    let mobility = count(reachable & usable);
                    let pressure = usize::from(reachable & enemy_zone != 0);
                    rows.push(MOBILITY.row((i - 1) * 64 + mobility + 32 * pressure));
                }
            };
        if !L::ROOKS {
            add(1, board.knights, 3, |sq, _| attacks::knight_attacks(sq));
            add(2, board.bishops, 3, attacks::bishop_attacks);
        }
        if !L::MINORS {
            add(3, board.rooks, 5, attacks::rook_attacks);
        }
        if L::ATTACK {
            add(4, board.queens, 9, attacks::queen_attacks);
        }
        contacts(rows, 5, king, zone);
        rows.push(PIECE_SQUARE.row(5 * 128 + (king as usize ^ squares.flip ^ squares.flank)));
        Self {
            white,
            own,
            pawns,
            passers,
            king,
            moves,
            all,
            twice,
            material,
            diagonal: if !L::LINKS {
                0
            } else {
                attacks::bishop_attacks(king, occupied).0
            },
            straight: if !L::LINKS {
                0
            } else {
                attacks::rook_attacks(king, occupied).0
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    #[cfg(not(feature = "training"))]
    #[test]
    fn cached_material_matches_individual_training_rows() {
        use crate::activity::{Activity, FeatureRow, Rows, WIDTH};

        fn check<L: Layout>(fen: &str) {
            let profile = L::PROFILE;
            let mut model = Activity::new(profile);
            model.table = Rows::zeroed(profile.rows()).unwrap();
            for (i, row) in model.table.iter_mut().enumerate() {
                *row = FeatureRow(std::array::from_fn(|j| {
                    (((i * 71 + j) % 137) as i16 - 68) as i8
                }));
            }
            let bytes = model.encode();
            let loaded = Activity::decode(profile, &bytes).unwrap();
            assert_eq!(loaded.material.len(), 81);
            assert_eq!(loaded.encode(), bytes);

            let b = board(fen);
            let mut separate = Features::new(&model.table);
            separate.extract_profile::<L>(&b, true);
            let mut cached = Features::new(&loaded.table);
            cached.fill(&b, true, profile);
            for (a, b) in separate.sides.iter().zip(&cached.sides) {
                assert!(a.ids.len() > b.ids.len());
                for i in 0..WIDTH {
                    let sum = |side: &Indices| {
                        side.ids
                            .iter()
                            .map(|&id| i32::from(side.table[id as usize].0[i]))
                            .sum::<i32>()
                    };
                    assert_eq!(
                        sum(a),
                        sum(b) + i32::from(loaded.material[b.material].0[i]),
                        "{profile:?}, lane {i}"
                    );
                }
            }
        }
        macro_rules! unfolded {
            ($name:ident, $fen:literal) => {{
                struct Unfolded;
                impl Layout for Unfolded {
                    const PROFILE: Profile = Profile::$name;
                    const FOLD: bool = false;
                }
                check::<Unfolded>($fen);
            }};
        }
        unfolded!(Rooks, "r3k3/pp6/8/8/8/8/PPPP4/R3K3");
        unfolded!(Minors, "1n2k3/p7/8/8/8/8/PP6/2B1K3");
        unfolded!(TwoEach, "rn2k3/ppp5/8/8/8/8/PP6/R1B1K3");
        unfolded!(ThreeEach, "rnb1k3/ppp5/8/8/8/8/P7/R1B1KB2");
    }

    #[test]
    fn reduced_contacts_preserve_the_full_feature_sequence() {
        for (profile, fen) in [
            (
                Profile::NoQueen,
                "rnb1k2r/pppp1ppp/8/8/8/8/PPPP1PPP/RNB1K2R",
            ),
            (Profile::QueenMinor, "4k3/2nqp3/8/8/8/8/3PQB2/4K3"),
            (Profile::QueenRook, "4k3/2rqp3/8/8/8/8/3PQR2/4K3"),
            (Profile::Queens, "4k3/3qp3/8/8/8/8/3PQ3/4K3"),
            (Profile::RookBishop, "4k3/3rp3/8/8/8/8/3PBR2/4K3"),
            (Profile::RookKnight, "4k3/3rp3/8/8/8/8/3PNR2/4K3"),
        ] {
            let ids = profile.row_ids().collect::<Vec<_>>();
            assert_eq!(ids.len(), profile.rows());
            let b = board(fen);
            let full = Features::extract(&b, true, Profile::Attack);
            let compact = Features::extract(&b, true, profile);
            for (a, b) in compact.sides.iter().zip(&full.sides) {
                assert!(
                    a.as_slice()
                        .iter()
                        .map(|&i| ids[i as usize] as u16)
                        .eq(b.as_slice().iter().copied())
                );
            }
        }
    }

    #[test]
    fn reusing_the_feature_buffer_drops_previous_indices() {
        let opening = board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR");
        let ending = board("4k3/8/8/8/8/8/P7/4K3");
        let mut reused = Features::extract(&opening, true, Profile::Attack);
        reused.fill(&ending, false, Profile::Queenless);
        let fresh = Features::extract(&ending, false, Profile::Queenless);
        for (a, b) in reused.sides.iter().zip(&fresh.sides) {
            assert_eq!(a.as_slice(), b.as_slice());
        }
        assert_eq!(reused.material, fresh.material);
        assert_eq!(reused.capture, fresh.capture);
    }

    #[test]
    fn contacts_distinguish_origins_and_target_color_from_either_side() {
        // Both knights and the bishop cover the same pawn.
        for (fen, white, enemy) in [
            ("7k/8/8/8/8/2P5/8/KN1NB3", true, false),
            ("7k/8/8/8/8/2p5/8/KN1NB3", true, true),
            ("k7/8/8/8/8/5P2/8/3BN1NK", true, false),
            ("kn1nb3/8/2p5/8/8/8/8/7K", false, false),
        ] {
            let f = Features::extract(&board(fen), white, Profile::Attack);
            for (attacker, from) in [(1, Square::B1), (1, Square::D1), (2, Square::E1)] {
                let contacts = |pawn: usize| {
                    let link = LINK_INDEX[attacker][from as usize][Square::C3 as usize];
                    let index = pawn * LINKS + usize::from(link);
                    let row = CONTACTS.row(index) as u16;
                    f.sides[0]
                        .as_slice()
                        .iter()
                        .filter(|&&id| id == row)
                        .count()
                };
                assert_eq!(contacts(0), usize::from(!enemy));
                assert_eq!(contacts(6), usize::from(enemy));
            }
        }
    }

    #[test]
    fn both_pawn_defenders_survive_mirroring() {
        let positions = [
            ("7k/8/8/8/8/2N5/1P1P4/K7", true),
            ("k7/8/8/8/8/5N2/4P1P1/7K", true),
            ("k7/1p1p4/2n5/8/8/8/8/7K", false),
        ];
        let mut reference = None;
        for (fen, white) in positions {
            let features = Features::extract(&board(fen), white, Profile::Attack);
            let mut rows = features.sides[0].as_slice().to_vec();
            for from in [Square::B2, Square::D2] {
                let link = LINK_INDEX[0][from as usize][Square::C3 as usize];
                let id = CONTACTS.row(LINKS + usize::from(link));
                assert!(rows.contains(&(id as u16)));
            }
            rows.sort_unstable();
            assert_eq!(reference.get_or_insert_with(|| rows.clone()), &rows);
        }
    }

    #[test]
    fn rook_distance_tracks_both_rooks_from_the_pawn() {
        for (fen, white) in [
            ("7k/8/8/8/1P6/7r/1R6/K7", true),
            ("k7/6r1/R7/6p1/8/8/8/7K", false),
        ] {
            let f = Features::extract(&board(fen), white, Profile::Rooks);
            let id = ROOK_PAWN_DISTANCE.row(3 * 64 + 2 * 8 + 6);
            assert!(f.sides[0].as_slice().contains(&(id as u16)));
        }
    }

    #[test]
    fn opening_square_is_relative_to_both_kings() {
        for (fen, white) in [
            ("7k/8/8/8/8/2p5/3P4/KN6", true),
            ("k7/8/8/8/8/5p2/4P3/6NK", true),
            ("kn6/3p4/2P5/8/8/8/8/7K", false),
        ] {
            let f = Features::extract(&board(fen), white, Profile::Opening);
            let rows = f.sides[0].as_slice();
            let knight = Square::B1 as usize;
            assert!(rows.contains(&(OPENING_SQUARE.row((7 * 5 + 1) * 64 + knight) as u16)));
        }
    }

    #[test]
    fn exchanges_distinguish_defended_and_loose_pieces() {
        // The black pawn on b4 attacks the white bishop on c3.
        for (fen, defender) in [
            ("6k1/8/8/8/1p6/2B5/1P6/K7", 0),
            ("6k1/8/8/8/1p6/2B5/8/K7", 5),
        ] {
            let f = Features::extract(&board(fen), true, Profile::Attack);
            let bishop_vs_pawn = 5 * 6 + defender;
            assert!(
                f.sides[0]
                    .as_slice()
                    .contains(&(EXCHANGES.row(bishop_vs_pawn * 8) as u16))
            );
        }
    }

    #[test]
    fn queenless_contacts_keep_target_color_and_multiplicity() {
        // Both white pawns protect the bishop, which attacks a black pawn.
        let b = board("6k1/8/8/8/1p6/2B5/1P1P4/K7");
        let f = Features::extract(&b, true, Profile::Queenless);
        let rows = f.sides[0].as_slice();
        let defended = TARGETS.row(2 * 5 * 64 + Square::C3 as usize) as u16;
        let attacked = TARGETS.row((5 * 5 + 2) * 64 + Square::B4 as usize) as u16;
        assert_eq!(rows.iter().filter(|&&id| id == defended).count(), 2);
        assert!(rows.contains(&attacked));
    }

    #[test]
    fn pawn_distances_use_the_next_square_for_either_color() {
        for (fen, white, passed) in [
            ("6k1/8/8/8/8/1P6/8/3K4", true, true),
            ("3k4/8/1p6/8/8/8/8/6K1", false, true),
            ("1k6/8/8/5p2/8/6P1/8/4K3", true, false),
        ] {
            let f = Features::extract(&board(fen), white, Profile::Queenless);
            let rows = f.sides[0].as_slice();
            // The pawn's king is three moves from b4, the other king five.
            let offset = usize::from(passed) * 64 + 3 * 8 + 5;
            assert!(rows.contains(&(PAWN_RANK_DISTANCE.row(2 * 128 + offset) as u16)));
            assert!(rows.contains(&(PAWN_FILE_DISTANCE.row(128 + offset) as u16)));
        }
    }

    #[test]
    fn attack_pawns_track_the_enemy_king_and_obstacles() {
        // The black pawn on d4 guards c3. The pawn on c3 blocks the push.
        for (fen, bucket, flags) in [
            ("7k/8/8/8/3p4/2p5/2P5/K7", 7, 8 | 16 | 32),
            ("8/7k/8/8/8/8/2P5/K7", 15, 1),
        ] {
            let f = Features::extract(&board(fen), true, Profile::Attack);
            let rows = f.sides[0].as_slice();
            let pawn = Square::C2 as usize;
            assert!(rows.contains(&(KING_PIECE_SQUARE.row(bucket * 5 * 64 + pawn) as u16)));
            assert!(rows.contains(&(PAWN_STATE.row(pawn * 64 + flags) as u16)));
            assert!(rows.contains(&(SHELTER.row(4) as u16)));
        }
    }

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
            (usize::from(*race) - RACE.start) & 8 != 0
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
        for profile in [Profile::Opening, Profile::Attack] {
            assert_eq!(Features::extract(&b, true, profile).capture, 0);
        }
    }

    #[test]
    fn dense_positions_and_pawn_races_fit_their_tables() {
        for (profile, fen) in [
            (
                Profile::Opening,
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
