//! Row layouts for the activity models. The attack and endgame profiles
//! have separate tables after PAWN_CONTACT.
#[derive(Clone, Copy)]
pub(super) struct Table {
    pub start: usize,
    pub end: usize,
}

impl Table {
    const fn next(self, size: usize) -> Self {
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

pub(super) const PIECE_SQUARE: Table = Table {
    start: 0,
    end: 6 * 128,
};
pub(super) const PAWN_FLAGS: Table = PIECE_SQUARE.next(128);
pub(super) const MOBILITY: Table = PAWN_FLAGS.next(256);
pub(super) const ATTACKED: Table = MOBILITY.next(480);
pub(super) const PINNED: Table = ATTACKED.next(16);
pub(super) const CHECKERS: Table = PINNED.next(8);
pub(super) const ZONE_ATTACKS: Table = CHECKERS.next(16);
pub(super) const ESCAPES: Table = ZONE_ATTACKS.next(16);
pub(super) const ZONE_PRESSURE: Table = ESCAPES.next(16);
pub(super) const ZONE_DOUBLE_ATTACKS: Table = ZONE_PRESSURE.next(16);
pub(super) const SHIELD: Table = ZONE_DOUBLE_ATTACKS.next(16);
pub(super) const KING_RAYS: Table = SHIELD.next(32);
pub(super) const SPACE: Table = KING_RAYS.next(40);
pub(super) const OVERLOADED: Table = SPACE.next(32);
pub(super) const BISHOPS: Table = OVERLOADED.next(16);
pub(super) const CAPTURE_GAIN: Table = BISHOPS.next(16);
pub(super) const MATERIAL_GAP: Table = CAPTURE_GAIN.next(22);
pub(super) const GAP_AFTER_CAPTURE: Table = MATERIAL_GAP.next(22);
pub(super) const CHECK_TYPES: Table = GAP_AFTER_CAPTURE.next(16);
pub(super) const UNDEFENDED: Table = CHECK_TYPES.next(16);
pub(super) const SAFE_CHECKS: Table = UNDEFENDED.next(16);
pub(super) const LOOSE_PAWNS: Table = SAFE_CHECKS.next(16);
pub(super) const PAWN_COUNT: Table = LOOSE_PAWNS.next(16);
pub(super) const PIECE_COUNT: Table = PAWN_COUNT.next(36);
pub(super) const CHECKING_CAPTURES: Table = PIECE_COUNT.next(8);
pub(super) const QUEEN_CONTACT: Table = CHECKING_CAPTURES.next(8);
pub(super) const SAFE_MINOR_MOVES: Table = QUEEN_CONTACT.next(32);
pub(super) const SAFE_ROOK_MOVES: Table = SAFE_MINOR_MOVES.next(32);
pub(super) const SAFE_QUEEN_MOVES: Table = SAFE_ROOK_MOVES.next(32);
pub(super) const PAWN_FORKS: Table = SAFE_QUEEN_MOVES.next(8);
pub(super) const PAWN_CONTACT: Table = PAWN_FORKS.next(24);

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
pub(super) const CONTACTS: Table = PAWN_CONTACT.next(12 * LINKS);
pub(super) const KING_PIECE_SQUARE: Table = CONTACTS.next(24 * 5 * 64);
pub(super) const PAWN_STATE: Table = KING_PIECE_SQUARE.next(64 * 64);
pub(super) const SHELTER: Table = PAWN_STATE.next(4 * 512);
const _: () = assert!(SHELTER.end <= 1 << u16::BITS);

// Group reversible attacks by destination so unused contacts cluster on
// empty pages. Our king is always on files a-d after reflection. Group
// those origins together too. Training keeps its seeded checkpoint order.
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
            let from = if !cfg!(feature = "training") && matches!(piece.role, Role::King) {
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

pub(super) const PAWN_RANK_DISTANCE: Table = PAWN_CONTACT.next(1024);
pub(super) const PAWN_FILE_DISTANCE: Table = PAWN_RANK_DISTANCE.next(512);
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

pub(super) const ROOK_KING_DISTANCE: Table = MATERIAL_BY_PAWNS.next(64);
pub(super) const ROOK_CUTS: Table = ROOK_KING_DISTANCE.next(128);
pub(super) const ROOK_ALIGNMENT: Table = ROOK_CUTS.next(64);
pub(super) const ROOK_PAWN_FILE: Table = ROOK_ALIGNMENT.next(512);
pub(super) const ROOK_PAWN_DISTANCE: Table = ROOK_PAWN_FILE.next(512);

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
    let tables = [
        (PIECE_SQUARE, 0),
        (PAWN_FLAGS, 768),
        (MOBILITY, 896),
        (ATTACKED, 1152),
        (PINNED, 1632),
        (CHECKERS, 1648),
        (ZONE_ATTACKS, 1656),
        (ESCAPES, 1672),
        (ZONE_PRESSURE, 1688),
        (ZONE_DOUBLE_ATTACKS, 1704),
        (SHIELD, 1720),
        (KING_RAYS, 1736),
        (SPACE, 1768),
        (OVERLOADED, 1808),
        (BISHOPS, 1840),
        (CAPTURE_GAIN, 1856),
        (MATERIAL_GAP, 1872),
        (GAP_AFTER_CAPTURE, 1894),
        (CHECK_TYPES, 1916),
        (UNDEFENDED, 1932),
        (SAFE_CHECKS, 1948),
        (LOOSE_PAWNS, 1964),
        (PAWN_COUNT, 1980),
        (PIECE_COUNT, 1996),
        (CHECKING_CAPTURES, 2032),
        (QUEEN_CONTACT, 2040),
        (SAFE_MINOR_MOVES, 2048),
        (SAFE_ROOK_MOVES, 2080),
        (SAFE_QUEEN_MOVES, 2112),
        (PAWN_FORKS, 2144),
        (PAWN_CONTACT, 2152),
        (PAWN_RANK_DISTANCE, 2176),
        (PAWN_FILE_DISTANCE, 3200),
        (RACE, 3712),
        (PROMOTION_DISTANCE, 3968),
        (PASSER_PRESSURE, 4480),
        (BLOCKADE, 4736),
        (PASSERS, 4864),
        (ENEMY_PAWNS, 4880),
        (KING_DISTANCE, 4896),
        (OWN_PIECES, 4904),
        (ENEMY_PIECES, 4920),
        (MATERIAL_BY_PAWNS, 4936),
        (ROOK_KING_DISTANCE, 5120),
        (ROOK_CUTS, 5184),
        (ROOK_ALIGNMENT, 5312),
        (ROOK_PAWN_FILE, 5376),
        (ROOK_PAWN_DISTANCE, 5888),
    ];
    let mut end = 0;
    for (table, expected) in tables {
        assert_eq!(table.start, expected);
        assert_eq!(table.start, end);
        assert!(table.end > table.start);
        end = table.end;
    }
    assert_eq!(end, 6400);
    assert_eq!(CONTACTS.start, 2176);
    assert_eq!(KING_PIECE_SQUARE.start, 47368);
    assert_eq!(PAWN_STATE.start, 55048);
    assert_eq!(SHELTER.start, 59144);
    assert_eq!(SHELTER.end, 61192);
}
