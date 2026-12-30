use super::*;

// Use the exchange estimate to project which side will have more pawns.
// A safe push to the last three ranks gives the opponent counterplay.
#[inline(always)]
pub(super) fn conversion(us: &Side, them: &Side, white: bool, won: i32) -> [i32; 2] {
    let pawn_gap = count(us.pawns) - count(them.pawns) + i32::from(won == 1);
    let pushes = rel_shift(them.pawns, !white) & !(us.own | them.own | us.all);
    [
        pawn_gap.signum(),
        count(pushes & orient(white)(0x00ff_ffff)),
    ]
}
