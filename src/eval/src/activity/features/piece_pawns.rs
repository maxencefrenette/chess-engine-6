//! One piece per side and up to four pawns. Mirror around each pawn's file
//! to learn promotion races on both wings from the same examples.
use super::*;
use shakmaty::{Color, Piece, Role};

const KING: Table = Table { start: 0, end: 64 };
const PIECE: Table = KING.next(64);
const CONTROL: Table = PIECE.next(128);
const ACTIVITY: Table = CONTROL.next(32 * 8);
pub(in crate::activity) const STATE: Table = ACTIVITY.next(24 * 64);
pub(in crate::activity) const PATH: Table = STATE.next(6 * 32);
pub(in crate::activity) const DISTANCES: Table = PATH.next(6 * 64);
pub(in crate::activity) const PROMOTION: Table = DISTANCES.next(6 * 64);
pub(in crate::activity) const PIECE_DISTANCE: Table = PROMOTION.next(6 * 64);
pub(in crate::activity) const OWN_KING: Table = PIECE_DISTANCE.next(24 * 64);
pub(in crate::activity) const DEFENDER: Table = OWN_KING.next(24 * 64);
pub(in crate::activity) const SUPPORT: Table = DEFENDER.next(24 * 64);
pub(in crate::activity) const BLOCKADE: Table = SUPPORT.next(24 * 64);
pub(in crate::activity) const PRESSURE: Table = BLOCKADE.next(6 * 64);
pub(in crate::activity) const ROUTE: Table = PRESSURE.next(6 * 64);
pub(in crate::activity) const STRUCTURE: Table = ROUTE.next(24 * 32);
const BALANCE: Table = STRUCTURE.next(9 * 9);
const PAWN_COLORS: Table = BALANCE.next(256);
const ROLES: Table = PAWN_COLORS.next(16 * 32);
const CHECKS: Table = ROLES.next(16 * 16);
const KING_ZONE: Table = CHECKS.next(9 * 9);
pub(super) const ROWS: usize = KING_ZONE.end;

struct Pieces {
    king: Square,
    square: Square,
    pawns: u64,
    value: i32,
    piece: Piece,
    guard: u64,
    attacks: u64,
    moves: u64,
}

impl Pieces {
    #[inline(always)]
    fn new(b: &EvalBoard, white: bool) -> Self {
        let own = if white { b.white } else { b.black };
        let king = square(b.kings & own);
        let non_pawn = own & !(b.kings | b.pawns);
        debug_assert!(non_pawn.is_power_of_two());
        let square = square(non_pawn);
        let pawn = b.pawns & own;
        let guard = attacks::king_attacks(king).0;
        let attacks = pawn_attacks(pawn, white);
        let occ = Bitboard(b.white | b.black);
        let (role, value) = if own & b.knights != 0 {
            (Role::Knight, 3)
        } else if own & b.bishops != 0 {
            (Role::Bishop, 3)
        } else if own & b.rooks != 0 {
            (Role::Rook, 5)
        } else {
            (Role::Queen, 9)
        };
        let piece = Piece {
            color: Color::from_white(white),
            role,
        };
        let moves = attacks::attacks(square, piece, occ).0;
        Self {
            king,
            square,
            pawns: pawn,
            guard,
            attacks,
            moves,
            piece,
            value,
        }
    }

    fn role_index(&self) -> usize {
        self.piece.role as usize - Role::Knight as usize
    }

    #[inline(always)]
    fn gain(&self, them: &Self) -> i32 {
        let victim = 1u64 << them.square as u32;
        if (self.guard | self.moves | self.attacks) & victim & !(them.attacks | them.guard) != 0 {
            them.value
        } else if self.attacks & victim != 0 {
            them.value - 1
        } else if self.moves & victim != 0 {
            (them.value - self.value).max(0)
        } else {
            0
        }
    }

    #[inline(always)]
    fn fill(&self, them: &Self, white: bool, b: &EvalBoard, rows: &mut Indices) {
        let mut push = |index| rows.push(index);
        let down = if white { 0 } else { 56 };
        let flip = down ^ if self.king as usize & 4 == 0 { 0 } else { 7 };
        let defended = self.guard | self.moves | self.attacks;
        let attacked = them.guard | them.moves | them.attacks;
        let control = mask_bits(
            self.square,
            [
                them.guard,
                them.attacks,
                them.moves,
                self.guard,
                self.attacks,
                0,
            ],
        );
        let check = usize::from((1u64 << self.king as u32) & attacked != 0);
        let bishop = self.piece.role == Role::Bishop;
        let color = if self.square.is_light() {
            Bitboard::LIGHT_SQUARES.0
        } else {
            Bitboard::DARK_SQUARES.0
        };
        push(PAWN_COLORS.row(
            usize::from(bishop) * 128 + count(color & self.pawns) * 9 + count(color & them.pawns),
        ));
        let own = if white { b.white } else { b.black };
        let safe = self.moves
            & !own
            & !(them.attacks | them.guard | them.moves & !(self.guard | self.attacks));
        let occ = Bitboard(b.white | b.black);
        let targets = attacks::attacks(them.king, self.piece, occ).0;
        push(
            CHECKS.row(
                count(safe & targets).min(15) * 16 + count(targets & self.moves & !own).min(15),
            ),
        );
        push(
            KING_ZONE.row(count(them.guard & defended) * 9 + count(self.guard & !own & !attacked)),
        );
        let flags = usize::from(them.moves & (1 << self.square as u32) != 0)
            | (usize::from(self.moves & (1 << them.square as u32) != 0) << 1)
            | (usize::from(self.attacks & (1 << them.square as u32) != 0) << 2)
            | (usize::from(self.guard & (1 << them.square as u32) != 0) << 3)
            | (check << 4);
        push(ROLES.row((self.role_index() * 4 + them.role_index()) * 32 + flags));
        push(KING.row(self.king as usize ^ flip));
        push(PIECE.row(self.square as usize ^ flip));
        push(CONTROL.row(control + 32 * usize::from(self.pawns != 0) + check * 64));
        push(ACTIVITY.row(
            count(self.moves & !(them.guard | them.attacks)) * 8 + distance(self.king, them.king),
        ));
        self.pawn_features(them, white, b, rows);
    }

    #[inline(always)]
    fn pawn_features(&self, them: &Self, white: bool, b: &EvalBoard, rows: &mut Indices) {
        let mut push = |index| rows.push(index);
        let down = if white { 0 } else { 56 };
        let defended = self.guard | self.moves | self.attacks;
        let attacked = them.guard | them.moves | them.attacks;
        if self.pawns == 0 {
            return;
        }
        let rel = orient(white);
        let pawns = rel(self.pawns);
        let passed = passed_pawns(pawns, rel(them.pawns));
        let adjacent = ((pawns & !FILE_A) >> 1) | ((pawns & !FILE_H) << 1);
        push(BALANCE.row(count(pawns) * 9 + count(them.pawns)));
        for pawn in Bitboard(self.pawns) {
            let pawn_bit = 1u64 << pawn as u32;
            let file = pawn.file() as usize;
            let mirror = if file & 4 == 0 { 0 } else { 7 };
            let flip = down ^ mirror;
            let rank = ((pawn as usize ^ down) >> 3) - 1;
            let pos = rank * 4 + (file ^ mirror);
            let next = square(forward(pawn_bit, white));
            let promotion = Square::new((56 ^ down ^ file) as u32);
            let column = FILE_A << file;
            let bit = rel(pawn_bit);
            let path = rel(column & !(bit | (bit - 1)));
            let occupied = b.white | b.black;
            let masks = [
                them.guard,
                them.attacks,
                them.moves,
                self.guard,
                self.attacks,
                self.moves,
            ];
            let pressure = mask_bits(pawn, masks);
            let route = mask_bits(next, masks);
            let state = mask_bits(
                next,
                [
                    occupied, attacked, defended, them.pawns, them.guard, self.guard,
                ],
            );
            let race = usize::from(path & occupied == 0)
                | (usize::from(path & attacked == 0) << 1)
                | (usize::from(path & attacked & !defended == 0) << 2)
                | (usize::from(self.moves & (1 << promotion as u32) != 0) << 3)
                | (usize::from(them.moves & (1 << promotion as u32) != 0) << 4);
            let flags = usize::from(passed & bit != 0)
                | (usize::from(adjacent & bit != 0) << 1)
                | (usize::from(column & adjacent == 0) << 2)
                | (usize::from(path & them.pawns != 0) << 3)
                | (usize::from(path & self.pawns != 0) << 4);
            push(STRUCTURE.row(pos * 32 + flags));
            push(STATE.row(pos * 64 + state));
            push(PATH.row(rank * 32 + race));
            push(PRESSURE.row(rank * 64 + pressure));
            push(ROUTE.row(rank * 64 + route));
            push(
                DISTANCES
                    .row(rank * 64 + distance(self.king, next) * 8 + distance(them.king, next)),
            );
            push(PROMOTION.row(
                rank * 64 + distance(self.king, promotion) * 8 + distance(them.king, promotion),
            ));
            push(
                PIECE_DISTANCE
                    .row(rank * 64 + distance(self.square, pawn) * 8 + distance(them.square, pawn)),
            );
            push(OWN_KING.row(pos * 64 + (self.king as usize ^ flip)));
            push(DEFENDER.row(pos * 64 + (them.king as usize ^ flip)));
            push(SUPPORT.row(pos * 64 + (self.square as usize ^ flip)));
            push(BLOCKADE.row(pos * 64 + (them.square as usize ^ flip)));
        }
    }
}

impl Features<'_> {
    pub(super) fn piece_pawns(&mut self, board: &EvalBoard, white_to_move: bool) {
        let white = Pieces::new(board, true);
        let black = Pieces::new(board, false);
        let (w_rows, b_rows) = self.color_rows(white_to_move);
        white.fill(&black, true, board, w_rows);
        black.fill(&white, false, board, b_rows);
        let (us, them) = if white_to_move {
            (&white, &black)
        } else {
            (&black, &white)
        };
        self.material =
            us.pawns.count_ones() as i32 - them.pawns.count_ones() as i32 + us.value - them.value;
        self.capture = us.gain(them);
    }
}

#[cfg(test)]
#[test]
fn rook_race_views_agree_after_reflection() {
    let extract = |fen, white| {
        let f = Features::extract(&crate::bitboard::board(fen), white, Profile::PiecePawns);
        f.sides.map(|s| {
            assert!(s.as_slice().iter().all(|&i| usize::from(i) < ROWS));
            s.as_slice().to_vec()
        })
    };
    let a = extract("1r5k/3p4/8/8/4P3/8/5K2/R7", true);
    assert_eq!(a, extract("k5r1/4p3/8/8/3P4/8/2K5/7R", true));
    assert_eq!(a, extract("r7/5k2/8/4p3/8/8/3P4/1R5K", false));
    let solo = extract("7k/2P5/8/3K4/2r5/8/8/R7", true);
    assert!(solo[0].len() > solo[1].len());
}

#[test]
fn piece_duels_normalize_pawn_races_and_value_the_attacker() {
    let extract =
        |fen, white| Features::extract(&crate::bitboard::board(fen), white, Profile::PiecePawns);
    let a = extract("2b3k1/1p3p2/8/8/3P4/P7/8/1N2K3", true);
    let b = extract("1n2k3/8/p7/3p4/8/8/1P3P2/2B3K1", false);
    for (us, reversed) in a.sides.iter().zip(&b.sides) {
        let mut ids = us.as_slice().to_vec();
        let mut mirror = reversed.as_slice().to_vec();
        ids.sort_unstable();
        mirror.sort_unstable();
        assert_eq!(ids, mirror);
    }
    assert_eq!((a.material, a.capture), (b.material, b.capture));
    let loose = extract("6k1/8/8/3r4/8/1B6/P7/4K3", true);
    assert_eq!((loose.material, loose.capture), (-1, 5));
    let guarded = extract("6k1/8/2p5/3r4/8/1B6/P7/4K3", true);
    assert_eq!((guarded.material, guarded.capture), (-2, 2));
    let free = extract("7k/8/8/3q4/8/3R4/6P1/4K3", true);
    assert_eq!((free.material, free.capture), (-3, 9));
}
