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

pub(super) const PAWN_WING: Table = PAWN_STATE.next(256);
pub(super) const MOBILITY: Table = PAWN_WING.next(256);
pub(super) const ATTACKED: Table = MOBILITY.next(480);
pub(super) const PINNED: Table = ATTACKED.next(16);
pub(super) const BISHOPS: Table = PINNED.next(16);
pub(super) const CAPTURE_GAIN: Table = BISHOPS.next(16);
pub(super) const MATERIAL_GAP: Table = CAPTURE_GAIN.next(22);
pub(super) const GAP_AFTER_CAPTURE: Table = MATERIAL_GAP.next(22);
pub(super) const SAFE_MINOR_MOVES: Table = GAP_AFTER_CAPTURE.next(32);
pub(super) const SAFE_ROOK_MOVES: Table = SAFE_MINOR_MOVES.next(32);

pub(super) const SAFE_CHECKS: Table = SAFE_ROOK_MOVES.next(16);
pub(super) const ZONE_ATTACKS: Table = SAFE_CHECKS.next(16);
pub(super) const ESCAPES: Table = ZONE_ATTACKS.next(16);
pub(super) const ZONE_DOUBLE_ATTACKS: Table = ESCAPES.next(16);
pub(super) const SHIELD: Table = ZONE_DOUBLE_ATTACKS.next(16);
pub(super) const KING_RAYS: Table = SHIELD.next(32);
pub(super) const QUEEN_CONTACT: Table = KING_RAYS.next(8);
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
pub(super) const PAWN_THREATS: Table = ADVANCED_PASSERS.next(4 * 4 * 4);
pub(super) const KNIGHT_POSTS: Table = PAWN_THREATS.next(4 * 8);
pub(super) const BISHOP_POSTS: Table = KNIGHT_POSTS.next(4 * 8);
pub(super) const ROOK_FILES: Table = BISHOP_POSTS.next(4 * 4 * 4);
pub(super) const ROOK_LINES: Table = ROOK_FILES.next(16 * 4);

// Each contact is indexed by target color, target role, attacker role and square.
// Bit order is pawn, knight, bishop, rook, queen, king.
pub(super) const ALL: u8 = 0b111111;
pub(super) const QUEENS: u8 = 0b110001;
pub(super) const ROOK_BISHOP: u8 = 0b101101;
pub(super) const ROOK_KNIGHT: u8 = 0b101011;

// Each king bucket contains a piece-square table per non-king role.
pub(super) const fn roles_per_bucket(mask: u8) -> usize {
    mask.count_ones() as usize - 1
}

pub(super) const fn omitted(mask: u8) -> usize {
    omitted_contacts(mask) + 24 * 64 * (5 - roles_per_bucket(mask))
}

pub(super) const fn omitted_contacts(mask: u8) -> usize {
    let roles = mask.count_ones() as usize;
    2 * (6 * 6 - roles * roles) * 64
}

pub(super) const CONTACTS: Table = ROOK_LINES.next(2 * 6 * 6 * 64);
pub(super) const KING_PIECE_SQUARE: Table = CONTACTS.next(24 * 5 * 64);

const _: () = assert!(KING_PIECE_SQUARE.end <= 1 << u16::BITS);

pub(super) const CHECKERS: Table = SAFE_CHECKS.next(8);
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
    assert_eq!(PAWN_WING.start, 4864);
    assert_eq!(MOBILITY.start, 5120);
    assert_eq!(ATTACKED.start, 5376);
    assert_eq!(PINNED.start, 5856);
    assert_eq!(BISHOPS.start, 5872);
    assert_eq!(CAPTURE_GAIN.start, 5888);
    assert_eq!(MATERIAL_GAP.start, 5904);
    assert_eq!(GAP_AFTER_CAPTURE.start, 5926);
    assert_eq!(SAFE_MINOR_MOVES.start, 5948);
    assert_eq!(SAFE_ROOK_MOVES.start, 5980);
    assert_eq!(SAFE_CHECKS.start, 6012);
    assert_eq!(ZONE_ATTACKS.start, 6028);
    assert_eq!(ESCAPES.start, 6044);
    assert_eq!(ZONE_DOUBLE_ATTACKS.start, 6060);
    assert_eq!(SHIELD.start, 6076);
    assert_eq!(KING_RAYS.start, 6092);
    assert_eq!(QUEEN_CONTACT.start, 6124);
    assert_eq!(SAFE_QUEEN_MOVES.start, 6132);
    assert_eq!(SHELTER.start, 6164);
    assert_eq!(EXCHANGES.start, 8212);
    assert_eq!(KING_PRESSURE.start, 9412);
    assert_eq!(PAWN_COUNTS.start, 9476);
    assert_eq!(PIECE_COUNTS.start, 9557);
    assert_eq!(PAWN_BALANCE.start, 9813);
    assert_eq!(PASSER_PATH.start, 10069);
    assert_eq!(ADVANCED_PASSERS.start, 10133);
    assert_eq!(PAWN_THREATS.start, 10157);
    assert_eq!(KNIGHT_POSTS.start, 10221);
    assert_eq!(BISHOP_POSTS.start, 10253);
    assert_eq!(ROOK_FILES.start, 10285);
    assert_eq!(ROOK_LINES.start, 10349);
    assert_eq!(CONTACTS.start, 10413);
    assert_eq!(KING_PIECE_SQUARE.start, 15021);
    assert_eq!(KING_PIECE_SQUARE.end, 22701);
    assert_eq!(OPENING_SQUARE.start, 8212);
    assert_eq!(OPENING_SQUARE.end, 15892);
    assert_eq!(ROOK_PAWN_DISTANCE.start, 9032);
    assert_eq!(ROOK_PAWN_DISTANCE.end, 9544);
    assert_eq!(CHECKERS.start, 6028);
    assert_eq!(PAWN_COUNT.start, 6036);
    assert_eq!(PIECE_COUNT.start, 6052);
    assert_eq!(PAWN_RANK_DISTANCE.start, 6088);
    assert_eq!(PAWN_FILE_DISTANCE.start, 7112);
    assert_eq!(RACE.start, 7624);
    assert_eq!(PROMOTION_DISTANCE.start, 7880);
    assert_eq!(PASSER_PRESSURE.start, 8392);
    assert_eq!(BLOCKADE.start, 8648);
    assert_eq!(PASSERS.start, 8776);
    assert_eq!(ENEMY_PAWNS.start, 8792);
    assert_eq!(KING_DISTANCE.start, 8808);
    assert_eq!(OWN_PIECES.start, 8816);
    assert_eq!(ENEMY_PIECES.start, 8832);
    assert_eq!(MATERIAL_BY_PAWNS.start, 8848);
    assert_eq!(TARGETS.start, 9032);
    assert_eq!(TARGETS.end, 12232);
    assert_eq!(MATERIAL_BY_PAWNS.end, 9032);
}
