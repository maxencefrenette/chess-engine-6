use super::{Square, Weights, count};
use crate::bitboard::CENTRALITY;
use crate::tables::{PieceSquares, orientation, position};
use shakmaty::Bitboard;

// Each entry describes one king and one pawn facing north. Up to eight
// entries add without carries in the low 48 bits. Distances need 6 bits
// (8 × 7), counts 4, rank × distance 9, file centrality 5 and biased
// centrality 6. OR the top two bytes separately to find minimum distances.
static PAWN_TERMS: [[u64; 64]; 64] = {
    let mut table = [[0; 64]; 64];
    let mut k = 0usize;
    while k < 64 {
        let mut p = 8usize;
        while p < 56 {
            let file = p % 8;
            let rank = p / 8;
            let dx = (k % 8).abs_diff(file);
            let dist = DISTANCE[k][p] as u64;
            let next = DISTANCE[k][p + 8] as u64;
            let center = if file < 4 { file } else { 7 - file };
            table[k][p] = dist
                | (next << 6)
                | (((next <= 1) as u64) << 12)
                | ((dx as u64) << 16)
                | (((dx > 3) as u64) << 22)
                | ((rank as u64 * next) << 26)
                | ((center as u64) << 35)
                | (((CENTRALITY[p] + 3) as u64) << 40)
                | (1 << (48 + dist))
                | (1 << (56 + next));
            p += 1;
        }
        k += 1;
    }
    table
};

static DISTANCE: [[u8; 64]; 64] = {
    let mut table = [[0; 64]; 64];
    let mut a = 0usize;
    while a < 64 {
        let mut b = 0usize;
        while b < 64 {
            table[a][b] = Square::new(a as u32).distance(Square::new(b as u32)) as u8;
            b += 1;
        }
        a += 1;
    }
    table
};

pub(super) fn distance(a: Square, b: Square) -> u8 {
    DISTANCE[a as usize][b as usize]
}

#[inline(always)]
pub(super) fn pawn_terms(
    x: &mut Weights,
    p: u64,
    us: Square,
    enemy: Square,
    pst: &PieceSquares,
) -> i32 {
    let flip = orientation(us, enemy, true);
    let mut value = 0;
    for (i, n) in x.pawn_rank.iter_mut().enumerate() {
        *n = count(p & (255 << (8 * (i + 1))));
    }
    let own_row = &PAWN_TERMS[us as usize];
    let enemy_row = &PAWN_TERMS[enemy as usize];
    let mut own_sum = 0u64;
    let mut enemy_sum = 0u64;
    let mut own_seen = 0u64;
    let mut enemy_seen = 0u64;
    for sq in Bitboard(p) {
        value += position(pst, sq, flip);
        let own = own_row[sq as usize];
        let other = enemy_row[sq as usize];
        own_sum = own_sum.wrapping_add(own);
        enemy_sum = enemy_sum.wrapping_add(other);
        own_seen |= own;
        enemy_seen |= other;
    }
    x.king_near_pawns = (own_sum & 63) as i32;
    x.king_near_enemy = (enemy_sum & 63) as i32;
    x.king_race = ((enemy_sum >> 6) & 63) as i32 - ((own_sum >> 6) & 63) as i32;
    x.king_near_push = ((enemy_sum >> 12) & 15) as i32;
    x.king_escorting = ((own_sum >> 12) & 15) as i32;
    x.king_files_near = ((enemy_sum >> 16) & 63) as i32;
    x.weak_flank = ((enemy_sum >> 22) & 15) as i32;
    x.relative_rank = ((enemy_sum >> 26) & 511) as i32;
    x.pawn_center_file = ((own_sum >> 35) & 31) as i32;
    x.center[0] = ((own_sum >> 40) & 63) as i32 - 3 * count(p);
    x.king_nearest = (own_seen >> 48).trailing_zeros().min(7) as i32;
    x.own_nearest = (own_seen >> 56).trailing_zeros().min(7) as i32;
    x.enemy_nearest = (enemy_seen >> 56).trailing_zeros().min(7) as i32;
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_terms_match_individual_pawn_distances() {
        // Every square in isolation, then full ranks to catch carries between sums.
        let sets = (8..56)
            .map(|i| 1u64 << i)
            .chain((1..7).map(|r| 255u64 << (8 * r)));
        for pawns in sets {
            for king in Square::ALL {
                let enemy = king.flip_vertical();
                let mut x = Weights::default();
                pawn_terms(&mut x, pawns, king, enemy, &[[0; 32]; 4]);
                let mut expected = Weights {
                    king_nearest: 7,
                    own_nearest: 7,
                    enemy_nearest: 7,
                    ..Weights::default()
                };
                for sq in Bitboard(pawns) {
                    let file = sq.file() as i32;
                    let rank = sq.rank() as usize;
                    let push = Square::new(sq as u32 + 8);
                    let us = king.distance(push) as i32;
                    let them = enemy.distance(push) as i32;
                    let dx = (enemy.file() as i32 - file).abs();
                    expected.pawn_rank[rank - 1] += 1;
                    expected.king_near_pawns += king.distance(sq) as i32;
                    expected.king_near_enemy += enemy.distance(sq) as i32;
                    expected.king_race += them - us;
                    expected.king_near_push += i32::from(them <= 1);
                    expected.king_escorting += i32::from(us <= 1);
                    expected.king_files_near += dx;
                    expected.weak_flank += i32::from(dx > 3);
                    expected.relative_rank += rank as i32 * them;
                    expected.pawn_center_file += file.min(7 - file);
                    expected.center[0] += CENTRALITY[sq as usize];
                    expected.king_nearest = expected.king_nearest.min(king.distance(sq) as i32);
                    expected.own_nearest = expected.own_nearest.min(us);
                    expected.enemy_nearest = expected.enemy_nearest.min(them);
                }
                assert_eq!(x.as_array(), expected.as_array());
            }
        }
    }
}
