//! Sparse, side-relative features shared by evaluation and training.
//! Each index selects a row of learned weights. Keep the row layout stable
//! within a weight version, including features which can occur more than once.
use crate::{
    EvalBoard,
    bitboard::{distance, orient, passed_pawns, pawn_attacks, south_fill, square},
};
use shakmaty::{Bitboard, Square, attacks};
use std::mem::MaybeUninit;

use super::layout::*;
mod endgame;
pub(super) mod pawns;
pub(super) mod piece_pawns;
mod threats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Pawns,
    PiecePawns,
    Opening,
    Attack,
    Imbalanced,
    NoQueen,
    Queens,
    QueenRook,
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

    pub(super) const fn has_exchanges(self) -> bool {
        self.full_rows() == KING_PIECE_SQUARE.end
    }

    pub const fn full_rows(self) -> usize {
        match self {
            Self::Pawns => pawns::ROWS,
            Self::PiecePawns => piece_pawns::ROWS,
            Self::Opening => OPENING_SQUARE.end,
            Self::Queenless | Self::TwoEach | Self::ThreeEach => TARGETS.end,
            Self::Minors | Self::Rooks => MATERIAL_BY_PAWNS.end,
            _ => KING_PIECE_SQUARE.end,
        }
    }
}

trait Layout {
    const PROFILE: Profile;
    const MASK: u8 = Self::PROFILE.roles();
    const OPENING: bool = matches!(Self::PROFILE, Profile::Opening);
    const EXCHANGES: bool = Self::PROFILE.has_exchanges();
    const LINKS: bool = Self::EXCHANGES && !matches!(Self::PROFILE, Profile::Imbalanced);
    const ATTACK: bool = Self::OPENING || Self::EXCHANGES;
    const TARGETS: bool = matches!(
        Self::PROFILE,
        Profile::Queenless | Profile::TwoEach | Profile::ThreeEach
    );
    const CONTACTS: bool = Self::EXCHANGES || Self::TARGETS;
    const MINORS: bool = matches!(Self::PROFILE, Profile::Minors);
    const FOLD: bool = Self::PROFILE.cached_pieces().is_some();
    const ROOKS: bool = matches!(Self::PROFILE, Profile::Rooks);
    const DUEL: bool = Self::MINORS || Self::ROOKS;
}

// A queen or knight can reach eight occupied squares in addition to its
// square and mobility rows. Include attacked pieces, pins and global rows.
const MAX_INDICES: usize = 16 * (2 + 8) + 64;

// Each side can also include up to nine cached material rows.
const _: () = assert!((MAX_INDICES + 9) * 128 <= i16::MAX as usize);

// A slot for every possible u8 cursor lets the compiler elide the bounds
// check on each insertion. Only the initialized prefix is ever read.
const SLOTS: usize = u8::MAX as usize + 1;
const _: () = assert!(MAX_INDICES < SLOTS);

pub(in crate::activity) struct Indices<'a> {
    ids: [MaybeUninit<u16>; SLOTS],
    len: u8,
    table: &'a [i8],
    row_shift: u32,
    pub(super) material: usize,
}

impl Default for Indices<'_> {
    fn default() -> Self {
        Self {
            ids: [MaybeUninit::uninit(); SLOTS],
            len: 0,
            table: &[],
            row_shift: 0,
            material: 0,
        }
    }
}

impl Indices<'_> {
    #[inline(always)]
    fn push(&mut self, index: usize) {
        debug_assert!(usize::from(self.len) < MAX_INDICES);
        self.ids[usize::from(self.len)].write(index as u16);
        self.len += 1;
        debug_assert!(self.table.is_empty() || (index << self.row_shift) < self.table.len());
        #[cfg(all(target_arch = "x86_64", not(feature = "training")))]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let ptr = self.table.as_ptr().wrapping_add(index << self.row_shift);
            // SAFETY: SSE is available on x86-64. Prefetch never
            // dereferences the pointer, including on an untrained model.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(ptr);
            }
        }
    }

    pub fn as_slice(&self) -> &[u16] {
        // SAFETY: each push initializes its slot before incrementing len.
        unsafe { self.ids[..usize::from(self.len)].assume_init_ref() }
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
    pub fn new<const W: usize>(table: &'a [super::FeatureRow<W>]) -> Self {
        const { assert!(W.is_power_of_two()) };
        Self {
            sides: std::array::from_fn(|_| Indices {
                table: bytemuck::cast_slice(table),
                row_shift: W.ilog2(),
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
            indices.len = 0;
            indices.material = 0;
        }
        macro_rules! dispatch {
            ($($name:ident),+) => {
                match profile {
                    Profile::Pawns => self.pawns(board,white),
                    Profile::PiecePawns => self.piece_pawns(board,white),
                    $(Profile::$name => {
                        struct $name;
                        impl Layout for $name { const PROFILE: Profile = Profile::$name; }
                        self.extract_profile::<$name>(board, white)
                    })+
                }
            }
        }
        dispatch!(
            Opening, Attack, Imbalanced, NoQueen, Queens, QueenRook, RookBishop, RookKnight,
            Queenless, Minors, TwoEach, ThreeEach, Rooks
        );
    }

    // Extract in a fixed color order so pawn shifts and rank reflections
    // are constants. The network still reads the moving side first.
    #[inline(always)]
    fn color_rows(&mut self, white_to_move: bool) -> (&mut Indices<'a>, &mut Indices<'a>) {
        let [first, second] = &mut self.sides;
        if white_to_move {
            (first, second)
        } else {
            (second, first)
        }
    }

    fn extract_profile<L: Layout>(&mut self, board: &EvalBoard, white_to_move: bool) {
        let mut roles = [0u8; 64];
        let (w_rows, b_rows) = self.color_rows(white_to_move);
        let w = Pieces::new(board, true);
        let b = Pieces::new(board, false);
        let white = Side::new::<L>(board, true, &w, &b, &mut roles, w_rows);
        let black = Side::new::<L>(board, false, &b, &w, &mut roles, b_rows);
        if L::LINKS {
            let links = |side: &Side, other: &Side, rows: &mut Indices| {
                let squares = Squares::new(side.white, side.king, other.king);
                for role in 0..6 {
                    squares.contacts::<L>(
                        role,
                        side.moves[role] & (side.own | other.own),
                        other.own,
                        &roles,
                        rows,
                    )
                }
            };
            links(&white, &black, w_rows);
            links(&black, &white, b_rows);
        }
        let w_gain = white.threats::<L>(board, &black, w_rows);
        let b_gain = black.threats::<L>(board, &white, b_rows);
        self.capture = if white_to_move { w_gain } else { b_gain };
        let gap = white.material - black.material;
        self.material = if white_to_move { gap } else { -gap };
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

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline]
fn scalar_mask_bits<const N: usize>(square: Square, masks: [u64; N]) -> usize {
    masks.iter().enumerate().fold(0, |bits, (i, m)| {
        bits | (usize::from(m & (1 << square as u32) != 0) << i)
    })
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use scalar_mask_bits as mask_bits;

// Shift the same square into the sign bit of each bitboard. Movemask
// reads those bits directly in the order used by the pawn-state table.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn mask_bits<const N: usize>(square: Square, masks: [u64; N]) -> usize {
    const { assert!(matches!(N, 6 | 8)) };
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time and casts use whole arrays.
    unsafe {
        let shift = _mm_cvtsi32_si128(63 - square as i32);
        let four = |bits: [u64; 4]| {
            let x = _mm256_sll_epi64(bytemuck::cast(bits), shift);
            _mm256_movemask_pd(_mm256_castsi256_pd(x))
        };
        let first = four([masks[0], masks[1], masks[2], masks[3]]);
        let second = if N == 6 {
            let hi = bytemuck::cast([masks[4], masks[5]]);
            _mm_movemask_pd(_mm_castsi128_pd(_mm_sll_epi64(hi, shift)))
        } else {
            four([masks[4], masks[5], masks[6], masks[7]])
        };
        (first | second << 4) as usize
    }
}

// The folded file is invariant under the king-side reflection. Include
// the rank and file in the first king's lookup, taking just the distance
// from the second. Both kings face north relative to the pawn's owner.
static PAWN_DISTANCE: [[u16; 64]; 64] = {
    let mut table = [[0; 64]; 64];
    let mut king = 0;
    while king < 64 {
        let mut pawn = 8;
        while pawn < 56 {
            let file = pawn % 8;
            let edge = if file < 4 { file } else { 7 - file };
            let bucket = (pawn / 8 - 1) * 4 + edge;
            let distance = Square::ALL[king].distance(Square::ALL[pawn + 8]);
            table[king][pawn] = (bucket * 128) as u16 + distance as u16 * 8;
            pawn += 1;
        }
        king += 1;
    }
    table
};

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

    // Record which roles attack or defend each occupied square. The
    // separate double-attack map retains threats from two of the same role.
    #[inline(always)]
    fn contacts<L: Layout>(
        &self,
        role: usize,
        targets: u64,
        other: u64,
        roles: &[u8; 64],
        rows: &mut Indices,
    ) {
        let roles_per_side = L::MASK.count_ones() as usize;
        let attacker = (L::MASK & ((1 << role) - 1)).count_ones() as usize;
        for to in Bitboard(targets) {
            let enemy = ((other >> to as usize) & 1) as usize;
            let target = usize::from(roles[to as usize]) + roles_per_side * enemy;
            let square = to as usize ^ self.flip;
            rows.push(CONTACTS.row((target * roles_per_side + attacker) * 64 + square));
        }
    }

    #[inline(always)]
    fn queenless_contacts(
        &self,
        board: &EvalBoard,
        moves: [u64; 6],
        targets: u64,
        other: u64,
        rows: &mut Indices,
    ) {
        // Each role uses two of the low four bits. Their union distinguishes
        // every single attacker from a combination. The high bits encode
        // the target's role and color. Adjacent files share weights.
        let [p, n, b, r, _, k] = moves;
        let planes = [
            p | n | b,
            p | r,
            n | r | k,
            b | k,
            board.knights | board.rooks,
            board.bishops | board.rooks,
            board.kings,
            other,
        ];
        for sq in Bitboard(targets) {
            let code = mask_bits(sq, planes);
            let pair = (sq as usize ^ self.flip) >> 1;
            rows.push(TARGETS.row(code * 32 + pair));
        }
    }

    #[inline(always)]
    fn pawns<L: Layout>(&self, white: bool, us: &Pieces, them: &Pieces, rows: &mut Indices) -> u64 {
        let king = us.king;
        let enemy = them.king;
        let relative = orient(white);
        let ours = relative(us.pawns);
        let theirs = relative(them.pawns);
        for wing in (us.wings | them.wings << 4).to_le_bytes() {
            rows.push(PAWN_WING.row(usize::from(wing)));
        }
        let passed = passed_pawns(ours, theirs);
        let adjacent = ((ours & !FILE_A) >> 1) | ((ours & !FILE_H) << 1);
        let supported = adjacent << 8;
        let blocked = relative(us.own | them.own) >> 8;
        let unsafe_push = relative(them.pawn_attacks) >> 8;
        let pawn_blocked = theirs >> 8;
        for sq in Bitboard(ours) {
            let flags = mask_bits(
                sq,
                [
                    passed,
                    supported,
                    adjacent,
                    blocked,
                    unsafe_push,
                    pawn_blocked,
                ],
            );
            let square = sq as usize ^ (self.flip & 7);
            if L::ATTACK {
                rows.push(self.piece::<L>(0, square));
            }
            rows.push(pawn_state(square, flags));
            if !L::ATTACK {
                let start = L::PROFILE.rows();
                if rows.table.len() > (start << rows.row_shift) && (8..56).contains(&square) {
                    let flip = self.flip & 56;
                    let own = PAWN_DISTANCE[king as usize ^ flip][sq as usize];
                    let other = PAWN_DISTANCE[enemy as usize ^ flip][sq as usize];
                    rows.push(
                        start + usize::from(own) + usize::from((other >> 3) & 7) + (flags & 1) * 64,
                    );
                } else {
                    let next = Square::new((sq as u32 + 8).min(63) ^ (self.flip as u32 & 56));
                    let offset =
                        (flags & 1) * 64 + distance(king, next) * 8 + distance(enemy, next);
                    let file = square & 7;
                    rows.push(PAWN_RANK_DISTANCE.row((square >> 3) * 128 + offset));
                    rows.push(PAWN_FILE_DISTANCE.row(file.min(7 - file) * 128 + offset));
                }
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

struct Pieces {
    own: u64,
    king: Square,
    wings: u16,
    zone: u64,
    pawns: u64,
    pawn_attacks: u64,
}

// One byte per wing. In each, bit zero is the rook file and bit three
// is the central file. The high nibble is reserved for the opponent.
fn pawn_wings(files: u8) -> u16 {
    u16::from_le_bytes([files & 15, files.reverse_bits() & 15])
}

impl Pieces {
    #[inline(always)]
    fn new(board: &EvalBoard, white: bool) -> Self {
        let own = if white { board.white } else { board.black };
        let king = square(own & board.kings);
        let pawns = own & board.pawns;
        let files = south_fill(pawns) as u8;
        Self {
            own,
            king,
            wings: pawn_wings(files),
            zone: attacks::king_attacks(king).0,
            pawns,
            pawn_attacks: pawn_attacks(pawns, white),
        }
    }

    // A front slider or a pawn capturing forward can clear the line
    // for another attacker during an exchange.
    #[inline(always)]
    fn xray(
        &self,
        board: &EvalBoard,
        white: bool,
        role: usize,
        sq: Square,
        occupied: Bitboard,
    ) -> u64 {
        let mut attacks = 0;
        if role != 3 {
            let ahead = if white {
                u64::MAX << sq as usize
            } else {
                (1u64 << sq as usize) - 1
            };
            let through = self.own & (board.bishops | board.queens | (ahead & self.pawns));
            attacks |= attacks::bishop_attacks(sq, occupied & !Bitboard(through)).0;
        }
        if role != 2 {
            let through = self.own & (board.rooks | board.queens);
            attacks |= attacks::rook_attacks(sq, occupied & !Bitboard(through)).0;
        }
        attacks
    }

    #[inline(always)]
    fn mobility<L: Layout>(&self, enemy: &Self, role: usize, sq: Square, moves: u64) -> usize {
        let mobile = count(moves & !(self.own | enemy.pawn_attacks));
        let pressure = usize::from(moves & enemy.zone != 0);
        // Only queens can reach 16 squares. Reuse that bit to distinguish
        // bad bishops and rooks with room to operate on their file.
        let structure = match role {
            2 if L::ATTACK => {
                let color = if sq.is_light() {
                    Bitboard::LIGHT_SQUARES
                } else {
                    Bitboard::DARK_SQUARES
                };
                2 * count(color.0 & self.pawns) > count(self.pawns)
            }
            3 if L::ATTACK => {
                let blockers = if L::OPENING {
                    self.pawns & moves
                } else {
                    self.pawns | enemy.pawns
                };
                blockers & (FILE_A << sq.file() as u32) == 0
            }
            _ => false,
        };
        MOBILITY.row((role - 1) * 64 + mobile + 16 * usize::from(structure) + 32 * pressure)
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
    xray: u64,
    material: i32,
    diagonal: u64,
    straight: u64,
}

impl Side {
    #[inline(always)]
    fn new<L: Layout>(
        board: &EvalBoard,
        white: bool,
        ours: &Pieces,
        theirs: &Pieces,
        roles: &mut [u8; 64],
        rows: &mut Indices,
    ) -> Self {
        let Pieces {
            own,
            king,
            zone,
            pawns,
            pawn_attacks: attacks,
            ..
        } = *ours;
        let other = theirs.own;
        let occupied = Bitboard(own | other);
        let enemy = theirs.king;
        let west = (pawns & !FILE_A) >> 1;
        let east = (pawns & !FILE_H) << 1;
        let mut twice = (zone & attacks) | forward(west & east, white);
        let mut all = zone | attacks;
        let mut xray = 0;
        let mut moves = [attacks, 0, 0, 0, 0, zone];
        let mut material = pawns.count_ones() as i32;

        let squares = Squares::new(white, king, enemy);
        let passers = squares.pawns::<L>(white, ours, theirs, rows);
        let mut record = |i: usize, sq: Square, reachable: u64| {
            if L::LINKS {
                roles[sq as usize] = (L::MASK & ((1 << i) - 1)).count_ones() as u8;
            }
            if L::EXCHANGES && i >= 2 {
                xray |= ours.xray(board, white, i, sq, occupied) & !reachable;
            }
            moves[i] |= reachable;
            twice |= all & reachable;
            all |= reachable;
            rows.push(squares.piece::<L>(i, sq as usize ^ squares.flip));
            rows.push(ours.mobility::<L>(theirs, i, sq, reachable));
        };
        if L::DUEL {
            let piece = own & !(board.pawns | board.kings);
            debug_assert!(piece.is_power_of_two());
            let sq = square(piece);
            if L::ROOKS {
                record(3, sq, attacks::rook_attacks(sq, occupied).0);
            } else if piece & board.bishops != 0 {
                record(2, sq, attacks::bishop_attacks(sq, occupied).0);
            } else {
                record(1, sq, attacks::knight_attacks(sq).0);
            }
            material += if L::ROOKS { 5 } else { 3 };
        } else {
            let mut add =
                |i: usize, pieces: u64, value: i32, attacks: fn(Square, Bitboard) -> Bitboard| {
                    if L::MASK & (1 << i) == 0 {
                        return;
                    }
                    let pieces = own & pieces;
                    material += pieces.count_ones() as i32 * value;
                    for sq in Bitboard(pieces) {
                        record(i, sq, attacks(sq, occupied).0);
                    }
                };
            add(1, board.knights, 3, |sq, _| attacks::knight_attacks(sq));
            add(2, board.bishops, 3, attacks::bishop_attacks);
            add(3, board.rooks, 5, attacks::rook_attacks);
            if L::ATTACK {
                add(4, board.queens, 9, attacks::queen_attacks);
            }
        }
        if L::TARGETS {
            squares.queenless_contacts(board, moves, all & occupied.0, other, rows);
        } else if L::LINKS {
            roles[king as usize] = (L::MASK.count_ones() - 1) as u8;
        }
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
            xray,
            material,
            diagonal: if L::CONTACTS {
                attacks::bishop_attacks(king, occupied).0
            } else {
                0
            },
            straight: if L::CONTACTS {
                attacks::rook_attacks(king, occupied).0
            } else {
                0
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    #[test]
    fn safe_rook_checks_exclude_squares_guarded_by_pawns() {
        for profile in [Profile::Attack, Profile::Queenless] {
            for (fen, checks) in [
                ("7k/8/8/8/8/8/8/K3R3", 2), // Rh1+ or Re8+
                ("7k/8/8/8/8/8/6p1/K3R3", 1),
            ] {
                let f = Features::extract(&board(fen), true, profile);
                let row = SAFE_CHECKS.row(checks) as u16;
                assert!(f.sides[0].as_slice().contains(&row));
            }
        }
    }

    #[test]
    fn passed_pawn_races_count_both_kings_from_either_side() {
        for (fen, white) in [
            ("6k1/8/8/2P5/2K5/8/8/8", true),
            ("8/8/8/2k5/2p5/8/8/6K1", false),
        ] {
            let features = Features::extract(&board(fen), white, Profile::Attack);
            let pushes = features.sides[0].as_slice();
            // From c4 the king is two moves from c6 and four from c8.
            // The defending king on g8 needs four moves to either square.
            assert!(pushes.contains(&(PUSH_DISTANCE.row(4 * 64 + 2 * 8 + 4) as u16)));
            assert!(pushes.contains(&(FINISH_DISTANCE.row(4 * 64 + 4 * 8 + 4) as u16)));
        }
    }

    #[test]
    fn non_pawn_material_keeps_the_values_of_both_sides() {
        let b = board("4k3/2rp4/8/8/8/8/3P1P2/1NB1K3");
        let f = Features::extract(&b, true, Profile::NoQueen);
        for (side, (us, them)) in f.sides.iter().zip([(6, 5), (5, 6)]) {
            let row = NON_PAWN_MATERIAL.row(us * 32 + them);
            assert!(side.as_slice().contains(&(row as u16)));
        }
    }

    #[test]
    fn bishop_colors_are_relative_to_the_position() {
        let index = |fen, white| {
            let f = Features::extract(&board(fen), white, Profile::Attack);
            f.sides[0]
                .as_slice()
                .iter()
                .copied()
                .map(usize::from)
                .find(|i| (BISHOP_COLORS.start..BISHOP_COLORS.end).contains(i))
                .unwrap()
                - BISHOP_COLORS.start
        };
        let same = index("4kb2/8/8/8/8/8/8/2B1K3", true);
        let opposite = index("2b1k3/8/8/8/8/8/8/2B1K3", true);
        assert_eq!(same / 4, same % 4);
        assert_ne!(opposite / 4, opposite % 4);
        assert_eq!(same / 4, opposite / 4);
        assert_eq!(same, index("2bk4/8/8/8/8/8/8/3K1B2", true));
        assert_eq!(same, index("2b1k3/8/8/8/8/8/8/4KB2", false));
    }

    #[test]
    fn bishop_and_rook_mobility_distinguish_pawn_structure() {
        fn flags(fen: &str, profile: Profile) -> Vec<bool> {
            let f = Features::extract(&board(fen), true, profile);
            f.sides[0]
                .as_slice()
                .iter()
                .map(|&row| usize::from(row))
                .filter(|row| (MOBILITY.start..MOBILITY.end).contains(row))
                .map(|row| (row - MOBILITY.start) & 16 != 0)
                .collect()
        }
        let half_open = "7k/p7/8/8/8/8/1P6/R1B4K";
        assert_eq!(flags(half_open, Profile::Opening), [true, true]);
        assert_eq!(flags(half_open, Profile::Attack), [true, false]);
        let open = "7k/8/8/8/8/8/2P5/R1B4K";
        assert_eq!(flags(open, Profile::Attack), [false, true]);
        assert_eq!(flags(open, Profile::Queenless), [false, false]);
    }

    #[test]
    fn wings_pair_occupied_files_from_the_edge_inward() {
        let b = board("7k/1p1p1pp1/8/8/8/2P5/P1P4P/K7");
        let features = Features::extract(&b, true, Profile::Queenless);
        for (side, expected) in features.sides.iter().zip([[0xa5, 0x61], [0x5a, 0x16]]) {
            let rows = side.as_slice().iter().map(|&id| usize::from(id));
            let wings: Vec<_> = rows
                .filter(|id| (PAWN_WING.start..PAWN_WING.end).contains(id))
                .collect();
            assert_eq!(wings, expected.map(|index| PAWN_WING.row(index)));
        }
    }

    #[test]
    fn pawn_state_bits_match_scalar_on_every_square() {
        for sq in Square::ALL {
            for flags in 0..256 {
                let masks: [u64; 8] = std::array::from_fn(|i| {
                    let bit = 1u64 << sq as u32;
                    if flags & (1 << i) != 0 { bit } else { !bit }
                });
                assert_eq!(mask_bits(sq, masks), flags);
                assert_eq!(scalar_mask_bits(sq, masks), flags);
                let six: [u64; 6] = masks[..6].try_into().unwrap();
                assert_eq!(mask_bits(sq, six), flags & 63);
            }
        }
    }

    #[test]
    fn reusing_an_index_buffer_exposes_only_the_new_prefix() {
        let mut rows = Indices::default();
        for i in 0..MAX_INDICES {
            rows.push(i);
        }
        assert!(rows.as_slice().iter().copied().eq(0..MAX_INDICES as u16));
        rows.len = 0;
        assert!(rows.as_slice().is_empty());
        rows.push(5314);
        assert_eq!(rows.as_slice(), [5314]);
    }

    #[cfg(not(feature = "training"))]
    #[test]
    fn cached_endgame_features_match_individual_training_rows() {
        use crate::activity::{Activity, FeatureRow, Rows, WIDTH};

        fn check<L: Layout>(fen: &str) {
            let profile = L::PROFILE;
            let mut model = Activity::new(profile);
            model.table = Rows::zeroed(profile.rows()).unwrap();
            for (i, row) in model.table.iter_mut().enumerate() {
                *row = FeatureRow(std::array::from_fn(|j| {
                    (((i * 71 + j) % 127) as i16 - 63) as i8
                }));
            }
            let bytes = model.encode();
            let loaded = Activity::decode(profile, &bytes).unwrap();
            assert_eq!(loaded.material.len(), 81);
            assert_eq!(loaded.table.len(), profile.rows() + PAWN_DISTANCE_ROWS);
            assert_eq!(loaded.encode(), bytes);

            let b = board(fen);
            let mut separate = Features::new(&model.table);
            separate.extract_profile::<L>(&b, true);
            let mut cached = Features::new(&loaded.table);
            cached.fill(&b, true, profile);
            for (a, b) in separate.sides.iter().zip(&cached.sides) {
                assert!(a.len > b.len);
                for i in 0..WIDTH {
                    let sum = |side: &Indices| {
                        side.as_slice()
                            .iter()
                            .map(|&id| i32::from(side.table[id as usize * WIDTH + i]))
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
        unfolded!(TwoEach, "rn2k3/ppp5/8/6P1/8/8/PP6/R1B1K3");
        unfolded!(ThreeEach, "rnb1k3/ppp5/8/8/8/8/P7/R1B1KB2");
    }

    #[test]
    fn imbalanced_middlegames_only_skip_contact_rows() {
        let b = board("r3k2r/5pp1/1np1b2p/4p3/2B1P2Q/1P3N2/P4PPP/3R2K1");
        let full = Features::extract(&b, true, Profile::Attack);
        let lean = Features::extract(&b, true, Profile::Imbalanced);
        for (a, b) in full.sides.iter().zip(&lean.sides) {
            let filtered: Vec<_> = a
                .as_slice()
                .iter()
                .copied()
                .filter(|&i| !(CONTACTS.start..CONTACTS.end).contains(&usize::from(i)))
                .collect();
            assert!(a.as_slice().len() > filtered.len());
            assert_eq!(b.as_slice(), filtered);
        }
        assert_eq!((full.material, full.capture), (lean.material, lean.capture));
    }

    #[test]
    fn reduced_contacts_preserve_the_full_feature_sequence() {
        for (profile, fen) in [
            (
                Profile::NoQueen,
                "rnb1k2r/pppp1ppp/8/8/8/8/PPPP1PPP/RNB1K2R",
            ),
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
    fn changing_turn_swaps_the_rows_and_takes_the_movers_capture() {
        for profile in [
            Profile::Opening,
            Profile::Attack,
            Profile::Queenless,
            Profile::PiecePawns,
        ] {
            let b = board("6k1/8/2p5/3r4/8/1B6/P7/4K3");
            let white = Features::extract(&b, true, profile);
            let black = Features::extract(&b, false, profile);
            assert_eq!((white.material, black.material), (-2, 2));
            assert_eq!((white.capture, black.capture), (2, 0));
            for i in 0..2 {
                assert_eq!(white.sides[i].as_slice(), black.sides[1 - i].as_slice());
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
    fn contacts_count_each_role_once_for_each_target_color() {
        // Both knights and the bishop cover the same pawn.
        for (fen, white, enemy) in [
            ("7k/8/8/8/8/2P5/8/KN1NB3", true, false),
            ("7k/8/8/8/8/2p5/8/KN1NB3", true, true),
            ("k7/8/8/8/8/5P2/8/3BN1NK", true, false),
            ("kn1nb3/8/2p5/8/8/8/8/7K", false, false),
        ] {
            let f = Features::extract(&board(fen), white, Profile::Attack);
            for attacker in [1, 2] {
                let contacts = |pawn: usize| {
                    let index = (pawn * 6 + attacker) * 64 + Square::C3 as usize;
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
    fn two_pawn_defenders_have_one_contact_under_mirroring() {
        let positions = [
            ("7k/8/8/8/8/2N5/1P1P4/K7", true),
            ("k7/8/8/8/8/5N2/4P1P1/7K", true),
            ("k7/1p1p4/2n5/8/8/8/8/7K", false),
        ];
        let mut reference = None;
        for (fen, white) in positions {
            let features = Features::extract(&board(fen), white, Profile::Attack);
            let mut rows = features.sides[0].as_slice().to_vec();
            let id = CONTACTS.row(6 * 64 + Square::C3 as usize) as u16;
            assert_eq!(rows.iter().filter(|&&row| row == id).count(), 1);
            rows.sort_unstable();
            assert_eq!(reference.get_or_insert_with(|| rows.clone()), &rows);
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
    fn doubled_rooks_support_each_other_through_an_exchange() {
        // The rook on a3 can take the undefended bishop on a6.
        for (fen, flags) in [
            ("6k1/8/b7/8/8/R7/8/R5K1", 16),
            ("6k1/8/b7/8/8/R7/N7/R5K1", 0),
        ] {
            let f = Features::extract(&board(fen), true, Profile::Attack);
            let exchange = (5 + 2) * 6 + 5;
            assert!(
                f.sides[1]
                    .as_slice()
                    .contains(&(EXCHANGES.row(exchange * 32 + flags) as u16))
            );
        }
    }

    #[test]
    fn a_pawn_only_uncovers_a_bishop_when_capturing_forward() {
        // A pawn on c3 can clear the a1–d4 line. On the reverse
        // diagonal it cannot recapture on b2, even with a rook on b1.
        for (fen, white, xray) in [
            ("4k3/8/8/8/3r4/2P5/8/B6K", true, true),
            ("b6k/8/2p5/3R4/8/8/8/4K3", false, true),
            ("4k3/8/8/4B3/8/2P5/1r6/1R5K", true, false),
        ] {
            let f = Features::extract(&board(fen), white, Profile::Attack);
            let attack = f.sides[1]
                .as_slice()
                .iter()
                .map(|&i| usize::from(i))
                .find(|i| (EXCHANGES.start..EXCHANGES.end).contains(i))
                .unwrap();
            assert_eq!((attack - EXCHANGES.start) & 16 != 0, xray, "{fen}");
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
                    .contains(&(EXCHANGES.row(bishop_vs_pawn * 32) as u16))
            );
        }
    }

    #[test]
    fn queenless_contacts_preserve_target_color_and_group_defenders() {
        // Both white pawns protect the bishop, which attacks a black pawn.
        let b = board("6k1/8/8/8/1p6/2B5/1P1P4/K7");
        let f = Features::extract(&b, true, Profile::Queenless);
        let rows = f.sides[0].as_slice();
        let defended = TARGETS.row((2 * 16 + 3) * 32 + (Square::C3 as usize >> 1)) as u16;
        let attacked = TARGETS.row((8 * 16 + 9) * 32 + (Square::B4 as usize >> 1)) as u16;
        assert_eq!(rows.iter().filter(|&&id| id == defended).count(), 1);
        assert!(rows.contains(&attacked));
    }

    #[test]
    fn queenless_contacts_combine_distinct_attackers_on_both_sides() {
        for (fen, white) in [
            ("7k/8/8/8/8/2P5/1P6/K2N4", true),
            ("k2n4/1p6/2p5/8/8/8/8/7K", false),
        ] {
            let f = Features::extract(&board(fen), white, Profile::Queenless);
            let square = Square::C3 as usize / 2;
            let has = |code: usize| {
                f.sides[0]
                    .as_slice()
                    .contains(&(TARGETS.row(code * 32 + square) as u16))
            };
            // A pawn (0011) and knight (0101) both defend the c-pawn.
            assert!(has(0b0111));
            assert!(!has(0b0011) && !has(0b0101));
        }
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
            assert!(rows.contains(&(pawn_state(pawn, flags) as u16)));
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
    fn two_attackers_can_overload_a_lone_defender() {
        for (fen, gain) in [
            ("7k/8/5n2/3r4/2P5/8/8/K7", 4),
            ("7k/8/5n2/3r4/2P1P3/8/8/K7", 5),
            ("7k/8/2p2n2/3r4/2P1P3/8/8/K7", 4),
            ("7k/8/2p5/3r4/2B1B3/8/8/K7", 2),
        ] {
            assert_eq!(
                Features::extract(&board(fen), true, Profile::Attack).capture,
                gain,
                "{fen}"
            );
        }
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
