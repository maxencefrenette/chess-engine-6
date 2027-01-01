//! Feature rows in checkpoint order. Attack profiles also compact their
//! piece and contact tables to the roles that can occur in that material.
#[derive(Clone, Copy)]
pub(super) struct Table {
    pub start: usize,
    pub end: usize,
}

impl Table {
    pub(super) const fn next(self, size: usize) -> Self {
        Self {
            start: self.end,
            end: self.end + size,
        }
    }

    #[inline(always)]
    pub fn row(self, index: usize) -> usize {
        debug_assert!(index < self.end - self.start);
        self.start + index
    }
}

pub(super) const PIECE_SQUARE: Table = Table { start: 0, end: 768 };
pub(super) const PAWN_STATE: Table = PIECE_SQUARE.next(64 * 64);

// Training and checkpoints use square-major order. At runtime all 64
// squares with the same flags fit on one page, so impossible combinations
// cost no resident memory.
#[inline(always)]
pub(super) fn pawn_state(square: usize, flags: usize) -> usize {
    if cfg!(feature = "training") {
        PAWN_STATE.row(square * 64 + flags)
    } else {
        PAWN_STATE.row(flags * 64 + square)
    }
}

pub(super) const MOBILITY: Table = PAWN_STATE.next(256);
pub(super) const ATTACKED: Table = MOBILITY.next(480);
pub(super) const PINNED: Table = ATTACKED.next(16);
pub(super) const BISHOPS: Table = PINNED.next(16);
pub(super) const CAPTURE_GAIN: Table = BISHOPS.next(16);
pub(super) const MATERIAL_GAP: Table = CAPTURE_GAIN.next(22);
pub(super) const GAP_AFTER_CAPTURE: Table = MATERIAL_GAP.next(22);
pub(super) const SAFE_MINOR_MOVES: Table = GAP_AFTER_CAPTURE.next(32);
pub(super) const SAFE_ROOK_MOVES: Table = SAFE_MINOR_MOVES.next(32);

pub(super) const ZONE_ATTACKS: Table = SAFE_ROOK_MOVES.next(16);
pub(super) const ESCAPES: Table = ZONE_ATTACKS.next(16);
pub(super) const ZONE_DOUBLE_ATTACKS: Table = ESCAPES.next(16);
pub(super) const SHIELD: Table = ZONE_DOUBLE_ATTACKS.next(16);
pub(super) const KING_RAYS: Table = SHIELD.next(32);
pub(super) const SAFE_CHECKS: Table = KING_RAYS.next(16);
pub(super) const QUEEN_CONTACT: Table = SAFE_CHECKS.next(8);
pub(super) const SAFE_QUEEN_MOVES: Table = QUEEN_CONTACT.next(32);
pub(super) const SHELTER: Table = SAFE_QUEEN_MOVES.next(4 * 512);

pub(super) const OPENING_SQUARE: Table = SHELTER.next(24 * 5 * 64);

pub(super) const EXCHANGES: Table = SHELTER.next(5 * 5 * 6 * 8);
pub(super) const KING_PRESSURE: Table = EXCHANGES.next(64);
pub(super) const PAWN_COUNTS: Table = KING_PRESSURE.next(9 * 9);
pub(super) const PIECE_COUNTS: Table = PAWN_COUNTS.next(16 * 16);
pub(super) const PAWN_BALANCE: Table = PIECE_COUNTS.next(16 * 16);
pub(super) const PASSER_PATH: Table = PAWN_BALANCE.next(8 * 8);
pub(super) const ADVANCED_PASSERS: Table = PASSER_PATH.next(24);

// One block per target role and color. Only empty-board attacks need a row.
// Bit order is pawn, knight, bishop, rook, queen, king.
pub(super) const ALL: u8 = 0b111111;
pub(super) const QUEENS: u8 = 0b110001;
pub(super) const ROOK_BISHOP: u8 = 0b101101;
pub(super) const ROOK_KNIGHT: u8 = 0b101011;

pub(super) const LINK_COUNTS: [usize; 6] = [98, 336, 560, 896, 1456, 420];
pub(super) const fn links(mask: u8) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < 6 {
        if mask & (1 << i) != 0 {
            n += LINK_COUNTS[i];
        }
        i += 1;
    }
    n
}

// Each king bucket contains a piece-square table per non-king role.
pub(super) const fn roles_per_bucket(mask: u8) -> usize {
    mask.count_ones() as usize - 1
}

pub(super) const fn omitted(mask: u8) -> usize {
    omitted_contacts(mask) + 24 * 64 * (5 - roles_per_bucket(mask))
}

pub(super) const fn omitted_contacts(mask: u8) -> usize {
    12 * LINKS - 2 * mask.count_ones() as usize * links(mask)
}

pub(super) const LINKS: usize = links(ALL);
pub(super) const CONTACTS: Table = ADVANCED_PASSERS.next(12 * LINKS);
pub(super) const KING_PIECE_SQUARE: Table = CONTACTS.next(24 * 5 * 64);

const _: () = assert!(KING_PIECE_SQUARE.end <= 1 << u16::BITS);

// Group slider and knight attacks by destination, king attacks by origin.
// Order the two flanks separately to cluster unused contacts on empty
// pages. Training keeps its seeded checkpoint order.
pub(super) static LINK_INDEX: [[[u16; 64]; 64]; 6] = {
    use shakmaty::{Bitboard, Color, Role, Square, attacks};

    let mut table = [[[u16::MAX; 64]; 64]; 6];
    let mut next = 0;
    let mut role = 0;
    while role < Role::ALL.len() {
        let start = next;
        let piece = Role::ALL[role].of(Color::White);
        let transpose =
            !cfg!(feature = "training") && !matches!(piece.role, Role::Pawn | Role::King);
        let mut i = 0;
        while i < 64 {
            let from = if !cfg!(feature = "training") && !matches!(piece.role, Role::Pawn) {
                let file = i % 4 + 4 * (i / 32);
                let rank = i / 4 % 8;
                Square::new(file + 8 * rank)
            } else {
                Square::new(i)
            };
            i += 1;
            let mut targets = attacks::attacks(from, piece, Bitboard::EMPTY);
            while let Some(to) = targets.pop_front() {
                let (from, to) = if transpose { (to, from) } else { (from, to) };
                table[role][from as usize][to as usize] = next;
                next += 1;
            }
        }
        assert!((next - start) as usize == LINK_COUNTS[role]);
        role += 1;
    }
    assert!(next as usize == LINKS);
    table
};

// Checkpoints always store links in attacking role, origin, destination order.
// This permutation is only needed when reading or writing a checkpoint.
pub(super) static CHECKPOINT_LINKS: [u16; LINKS] = {
    let mut order = [0; LINKS];
    let mut n = 0;
    let mut i = 0;
    let entries = LINK_INDEX.as_flattened().as_flattened();
    while i < entries.len() {
        if entries[i] != u16::MAX {
            order[n] = entries[i];
            n += 1;
        }
        i += 1;
    }
    assert!(n == LINKS);
    order
};

pub(super) const CHECKERS: Table = SAFE_ROOK_MOVES.next(8);
pub(super) const PAWN_COUNT: Table = CHECKERS.next(16);
pub(super) const PIECE_COUNT: Table = PAWN_COUNT.next(36);
pub(super) const PAWN_RANK_DISTANCE: Table = PIECE_COUNT.next(1024);
pub(super) const PAWN_FILE_DISTANCE: Table = PAWN_RANK_DISTANCE.next(512);
// At inference, append one joint distance row for each pawn rank, folded
// file, passed flag and pair of king distances to the next square.
pub(super) const PAWN_DISTANCE_ROWS: usize = 6 * 4 * 2 * 8 * 8;

pub(super) const RACE: Table = PAWN_FILE_DISTANCE.next(256);
pub(super) const PROMOTION_DISTANCE: Table = RACE.next(512);
pub(super) const PASSER_PRESSURE: Table = PROMOTION_DISTANCE.next(256);
pub(super) const BLOCKADE: Table = PASSER_PRESSURE.next(128);
pub(super) const PASSERS: Table = BLOCKADE.next(16);
pub(super) const ENEMY_PAWNS: Table = PASSERS.next(16);
pub(super) const KING_DISTANCE: Table = ENEMY_PAWNS.next(8);
pub(super) const OWN_PIECES: Table = KING_DISTANCE.next(16);
pub(super) const ENEMY_PIECES: Table = OWN_PIECES.next(16);
pub(super) const MATERIAL_BY_PAWNS: Table = ENEMY_PIECES.next(184);

pub(super) const ROOK_PAWN_DISTANCE: Table = MATERIAL_BY_PAWNS.next(512);
pub(super) const TARGETS: Table = MATERIAL_BY_PAWNS.next(2 * 5 * 5 * 64);

// Shared by live feature extraction and the per-model pawn-count cache.
#[inline]
pub(super) fn material_rows(
    us: usize,
    them: usize,
    own: usize,
    enemy: usize,
    gap: i32,
) -> [usize; 7] {
    [
        ENEMY_PAWNS.row(them),
        OWN_PIECES.row(own),
        ENEMY_PIECES.row(enemy),
        MATERIAL_BY_PAWNS.row((gap.clamp(-5, 5) + 5) as usize * 16 + (us + them).min(15)),
        MATERIAL_GAP.row((10 + gap.clamp(-10, 10)) as usize),
        PAWN_COUNT.row(us),
        PIECE_COUNT.row(2 + own + enemy + us + them),
    ]
}

#[test]
fn tables_keep_their_expected_offsets() {
    assert_eq!(PIECE_SQUARE.start, 0);
    assert_eq!(PAWN_STATE.start, 768);
    assert_eq!(MOBILITY.start, 4864);
    assert_eq!(ATTACKED.start, 5120);
    assert_eq!(PINNED.start, 5600);
    assert_eq!(BISHOPS.start, 5616);
    assert_eq!(CAPTURE_GAIN.start, 5632);
    assert_eq!(MATERIAL_GAP.start, 5648);
    assert_eq!(GAP_AFTER_CAPTURE.start, 5670);
    assert_eq!(SAFE_MINOR_MOVES.start, 5692);
    assert_eq!(SAFE_ROOK_MOVES.start, 5724);
    assert_eq!(ZONE_ATTACKS.start, 5756);
    assert_eq!(ESCAPES.start, 5772);
    assert_eq!(ZONE_DOUBLE_ATTACKS.start, 5788);
    assert_eq!(SHIELD.start, 5804);
    assert_eq!(KING_RAYS.start, 5820);
    assert_eq!(SAFE_CHECKS.start, 5852);
    assert_eq!(QUEEN_CONTACT.start, 5868);
    assert_eq!(SAFE_QUEEN_MOVES.start, 5876);
    assert_eq!(SHELTER.start, 5908);
    assert_eq!(EXCHANGES.start, 7956);
    assert_eq!(KING_PRESSURE.start, 9156);
    assert_eq!(PAWN_COUNTS.start, 9220);
    assert_eq!(PIECE_COUNTS.start, 9301);
    assert_eq!(PAWN_BALANCE.start, 9557);
    assert_eq!(PASSER_PATH.start, 9813);
    assert_eq!(ADVANCED_PASSERS.start, 9877);
    assert_eq!(CONTACTS.start, 9901);
    assert_eq!(KING_PIECE_SQUARE.start, 55093);
    assert_eq!(KING_PIECE_SQUARE.end, 62773);
    assert_eq!(OPENING_SQUARE.start, 7956);
    assert_eq!(OPENING_SQUARE.end, 15636);
    assert_eq!(ROOK_PAWN_DISTANCE.start, 8760);
    assert_eq!(ROOK_PAWN_DISTANCE.end, 9272);
    assert_eq!(CHECKERS.start, 5756);
    assert_eq!(PAWN_COUNT.start, 5764);
    assert_eq!(PIECE_COUNT.start, 5780);
    assert_eq!(PAWN_RANK_DISTANCE.start, 5816);
    assert_eq!(PAWN_FILE_DISTANCE.start, 6840);
    assert_eq!(RACE.start, 7352);
    assert_eq!(PROMOTION_DISTANCE.start, 7608);
    assert_eq!(PASSER_PRESSURE.start, 8120);
    assert_eq!(BLOCKADE.start, 8376);
    assert_eq!(PASSERS.start, 8504);
    assert_eq!(ENEMY_PAWNS.start, 8520);
    assert_eq!(KING_DISTANCE.start, 8536);
    assert_eq!(OWN_PIECES.start, 8544);
    assert_eq!(ENEMY_PIECES.start, 8560);
    assert_eq!(MATERIAL_BY_PAWNS.start, 8576);
    assert_eq!(TARGETS.start, 8760);
    assert_eq!(TARGETS.end, 11960);
    assert_eq!(MATERIAL_BY_PAWNS.end, 8760);
}
