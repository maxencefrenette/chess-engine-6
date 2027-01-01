//! Pure pawn endings. Use king distances, defended pushes and the outcome
//! of each passer in isolation to distinguish similar-looking pawn races.
use super::*;
use crate::{activity::NARROW_WIDTH, kpk::KPK};

const KING: Table = Table { start: 0, end: 64 };
const DEFENDER: Table = KING.next(64);
const COUNTS: Table = DEFENDER.next(9 * 9);
const MOBILITY: Table = COUNTS.next(8 * 9);
const PASSERS: Table = MOBILITY.next(9);
const LOOSE: Table = PASSERS.next(9);
const PUSHES: Table = LOOSE.next(9);
pub(in crate::activity) const STATE: Table = PUSHES.next(48 * 64);
pub(in crate::activity) const DISTANCES: Table = STATE.next(6 * 8 * 8 * 8);
pub(in crate::activity) const RACE: Table = DISTANCES.next(6 * 32);
const PROMOTION: Table = RACE.next(9 * 8);
pub(super) const ROWS: usize = PROMOTION.end;

impl Features<'_> {
    pub(super) fn pawns(&mut self, b: &EvalBoard, white: bool) {
        let mut counts = [0; 2];
        for (i, rows) in self.sides.iter_mut().enumerate() {
            let mut push = |row| rows.push_row::<NARROW_WIDTH>(row);
            let us = white == (i == 0);
            let rel = orient(us);
            let own = rel(if us { b.white } else { b.black });
            let other = rel(if us { b.black } else { b.white });
            let occupied = own | other;
            let ours = own & rel(b.pawns);
            let theirs = other & rel(b.pawns);
            let king = square(own & !ours);
            let defender = square(other & !theirs);
            let zone = attacks::king_attacks(king).0;
            let guard = attacks::king_attacks(defender).0;
            let attacks = pawn_attacks(ours, true);
            let danger = pawn_attacks(theirs, false);
            let passers = passed_pawns(ours, theirs);
            let safe = !(danger | (guard & !(zone | attacks)));
            let adjacent = ((ours & !FILE_A) >> 1) | ((ours & !FILE_H) << 1);
            // Reflect the learned square IDs only. File masks below must stay
            // in the same coordinates as the bitboards.
            let mirror = if king as usize & 4 != 0 { 7 } else { 0 };
            let n = count(ours);
            counts[i] = n as i32;
            push(KING.row(king as usize ^ mirror));
            push(DEFENDER.row(defender as usize ^ mirror));
            push(COUNTS.row(n * 9 + count(theirs)));
            let moves = count(zone & !(own | danger | guard));
            push(MOBILITY.row(distance(king, defender) * 9 + moves));
            push(PASSERS.row(count(passers)));
            push(LOOSE.row(count(theirs & (zone | attacks) & !(danger | guard))));
            push(PUSHES.row(count((ours << 8) & !occupied & safe)));
            let mut best = 7;
            let mut wins = 0;
            for sq in Bitboard(ours) {
                let pos = sq as usize ^ mirror;
                let bit = 1u64 << (sq as u32);
                let next = Square::new(sq as u32 + 8);
                let rank = pos >> 3;
                let a = distance(king, next);
                let d = distance(defender, next);
                let flags = mask_bits(
                    sq,
                    [
                        passers,
                        attacks,
                        adjacent,
                        occupied >> 8,
                        !safe >> 8,
                        danger,
                        zone,
                        guard,
                    ],
                );
                // The low six bits describe the pawns. Both kings' attacks
                // and passed status distinguish otherwise equal distances.
                push(STATE.row((pos - 8) * 64 + (flags & 63)));
                let contact = (flags >> 6) + (flags & 1) * 4;
                push(DISTANCES.row(((rank - 1) * 8 + contact) * 64 + a * 8 + d));
                if passers & bit != 0 {
                    let path = (FILE_A << sq.file() as usize) & !(bit | (bit - 1));
                    let win =
                        usize::from(KPK.wins(sq as u32, king as u32, defender as u32, i == 0));
                    wins += win;
                    let race = win
                        + 2 * usize::from(path & occupied == 0)
                        + 4 * usize::from(path & !safe == 0)
                        + 8 * usize::from(bit & zone != 0)
                        + 16 * usize::from(bit & guard != 0);
                    push(RACE.row((rank - 1) * 32 + race));

                    if path & occupied == 0 && path & !safe == 0 {
                        best = best.min((7 - rank).min(5));
                    }
                }
            }
            push(PROMOTION.row(wins * 8 + best));
        }
        self.material = counts[0] - counts[1];
        self.capture = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    fn features(fen: &str, white: bool) -> [Vec<u16>; 2] {
        let f = Features::extract(&board(fen), white, Profile::Pawns);
        f.sides.map(|s| {
            let mut ids = s.as_slice().to_vec();
            ids.sort_unstable();
            assert!(ids.iter().all(|&i| usize::from(i) < ROWS));
            ids
        })
    }

    #[test]
    fn pawn_features_survive_color_and_file_reflections() {
        let white = features("7k/8/8/2P5/8/5p2/8/K7", true);
        assert_eq!(white, features("k7/8/5P2/8/2p5/8/8/7K", false));
        // A king blocks the passer on a7, or on h7 after reflection.
        let blocked = features("7k/K7/P7/8/8/8/7p/8", true);
        assert_eq!(blocked, features("k7/7K/7P/8/8/8/p7/8", true));
        let race = blocked[0]
            .iter()
            .copied()
            .map(usize::from)
            .find(|i| (RACE.start..RACE.end).contains(i))
            .unwrap();
        assert_eq!((race - RACE.start) & 2, 0);
    }

    #[test]
    fn a_tempo_changes_an_isolated_passers_outcome() {
        let fen = "3k4/7p/P7/8/8/8/8/K7";
        let wins = |id: u16| (id as usize - PROMOTION.start) / 8;
        assert_eq!(wins(*features(fen, true)[0].last().unwrap()), 1);
        assert_eq!(wins(*features(fen, false)[1].last().unwrap()), 0);
    }
}
