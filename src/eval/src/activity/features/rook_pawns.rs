//! One rook each and at most one pawn per side. Reflect each pawn onto
//! files a through d to learn both wings from the same examples.
use super::*;
use crate::activity::NARROW_WIDTH;

const KING: Table = Table { start: 0, end: 64 };
const ROOK: Table = KING.next(64);
const CONTROL: Table = ROOK.next(128);
const ACTIVITY: Table = CONTROL.next(16 * 8);
pub(in crate::activity) const STATE: Table = ACTIVITY.next(24 * 64);
pub(in crate::activity) const PATH: Table = STATE.next(6 * 32);
pub(in crate::activity) const DISTANCES: Table = PATH.next(6 * 64);
pub(in crate::activity) const PROMOTION: Table = DISTANCES.next(6 * 64);
pub(in crate::activity) const ROOKS: Table = PROMOTION.next(6 * 64);
pub(in crate::activity) const OWN_KING: Table = ROOKS.next(24 * 64);
pub(in crate::activity) const DEFENDER: Table = OWN_KING.next(24 * 64);
pub(in crate::activity) const SUPPORT: Table = DEFENDER.next(24 * 64);
pub(in crate::activity) const BLOCKADE: Table = SUPPORT.next(24 * 64);
pub(in crate::activity) const PRESSURE: Table = BLOCKADE.next(6 * 64);
pub(in crate::activity) const ROUTE: Table = PRESSURE.next(6 * 64);
pub(super) const ROWS: usize = ROUTE.end;

struct Pieces {
    king: Square,
    rook: Square,
    pawn: u64,
    guard: u64,
    attacks: u64,
    moves: u64,
}

impl Pieces {
    #[inline(always)]
    fn new(b: &EvalBoard, white: bool) -> Self {
        let own = if white { b.white } else { b.black };
        let king = square(b.kings & own);
        let rook = square(b.rooks & own);
        let pawn = b.pawns & own;
        let guard = attacks::king_attacks(king).0;
        let attacks = pawn_attacks(pawn, white);
        let moves = attacks::rook_attacks(rook, Bitboard(b.white | b.black)).0;
        Self {
            king,
            rook,
            pawn,
            guard,
            attacks,
            moves,
        }
    }

    #[inline(always)]
    fn fill(&self, them: &Self, white: bool, b: &EvalBoard, rows: &mut Indices) {
        let mut push = |index| rows.push_row::<NARROW_WIDTH>(index);
        let down = if white { 0 } else { 56 };
        let flip = down ^ if self.king as usize & 4 == 0 { 0 } else { 7 };
        let defended = self.guard | self.moves | self.attacks;
        let attacked = them.guard | them.moves | them.attacks;
        let control = mask_bits(
            self.rook,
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
        push(KING.row(self.king as usize ^ flip));
        push(ROOK.row(self.rook as usize ^ flip));
        push(CONTROL.row(control + 32 * usize::from(self.pawn != 0) + check * 64));
        push(ACTIVITY.row(
            count(self.moves & !(them.guard | them.attacks)) * 8 + distance(self.king, them.king),
        ));
        if self.pawn == 0 {
            return;
        }
        let pawn = square(self.pawn);
        let rel = orient(white);
        let file = pawn.file() as usize;
        let mirror = if file & 4 == 0 { 0 } else { 7 };
        let flip = down ^ mirror;
        let rank = ((pawn as usize ^ down) >> 3) - 1;
        let pos = rank * 4 + (file ^ mirror);
        let next = square(forward(self.pawn, white));
        let promotion = Square::new((56 ^ down ^ file) as u32);
        let column = FILE_A << file;
        let bit = rel(self.pawn);
        let path = rel(column & !(bit | (bit - 1)));
        let behind = rel(column & (bit - 1));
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
                occupied, attacked, defended, them.pawn, them.guard, self.guard,
            ],
        );
        let race = usize::from(path & occupied == 0)
            | (usize::from(path & attacked == 0) << 1)
            | (usize::from(path & attacked & !defended == 0) << 2)
            | (usize::from(behind & (1 << self.rook as u32) != 0) << 3)
            | (usize::from(behind & (1 << them.rook as u32) != 0) << 4);
        push(STATE.row(pos * 64 + state));
        push(PATH.row(rank * 32 + race));
        push(PRESSURE.row(rank * 64 + pressure));
        push(ROUTE.row(rank * 64 + route));
        push(DISTANCES.row(rank * 64 + distance(self.king, next) * 8 + distance(them.king, next)));
        push(
            PROMOTION.row(
                rank * 64 + distance(self.king, promotion) * 8 + distance(them.king, promotion),
            ),
        );
        push(ROOKS.row(rank * 64 + distance(self.rook, pawn) * 8 + distance(them.rook, pawn)));
        push(OWN_KING.row(pos * 64 + (self.king as usize ^ flip)));
        push(DEFENDER.row(pos * 64 + (them.king as usize ^ flip)));
        push(SUPPORT.row(pos * 64 + (self.rook as usize ^ flip)));
        push(BLOCKADE.row(pos * 64 + (them.rook as usize ^ flip)));
    }
}

impl Features<'_> {
    pub(super) fn rook_pawns(&mut self, b: &EvalBoard, white: bool) {
        let us = Pieces::new(b, white);
        let them = Pieces::new(b, !white);
        us.fill(&them, white, b, &mut self.sides[0]);
        them.fill(&us, !white, b, &mut self.sides[1]);
        self.material = i32::from(us.pawn != 0) - i32::from(them.pawn != 0);
        self.capture = 0;
    }
}

#[cfg(test)]
#[test]
fn rook_race_views_agree_after_reflection() {
    let extract = |fen, white| {
        let f = Features::extract(&crate::bitboard::board(fen), white, Profile::RookPawns);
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
