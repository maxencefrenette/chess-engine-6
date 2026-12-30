use super::geometry::distance;
use super::*;
use crate::{
    bitboard::{CENTRALITY, pawn_attacks},
    tables::{orientation, position},
};
use shakmaty::{Bitboard, attacks};

impl Side {
    pub(super) fn new<const QUEENLESS: bool>(
        b: &EvalBoard,
        white: bool,
        x: &mut Weights,
        pst: &[PieceSquares; 6],
    ) -> Self {
        let (own, enemy) = if white {
            (b.white, b.black)
        } else {
            (b.black, b.white)
        };
        let pawns = own & b.pawns;
        let their_pawns = enemy & b.pawns;
        let k = king(b, own);
        let foe = king(b, enemy);
        let zone = attacks::king_attacks(k).0;
        let relative = orient(white);
        let mut moves = [0; 6];
        let p = pawn_attacks(pawns, white);
        let ep = pawn_attacks(their_pawns, !white);
        moves[0] = p;
        moves[5] = zone;
        let all = p | zone;
        let north = relative(pawns);
        let twice = (p & zone) | relative(((north & !FILE_A) << 7) & ((north & !FILE_H) << 9));
        let outpost = p & relative(0x0000_ffff_ff00_0000 & !fill(relative(ep)));
        if !QUEENLESS {
            let home = relative(255);
            let undeveloped = count(own & home & (b.bishops | b.knights));
            x.phase = [
                undeveloped,
                i32::from(b.queens & own & !home != 0) * undeveloped,
            ];
        }
        x.bishop_pair = i32::from(count(own & b.bishops) >= 2);
        x.knight_pair = i32::from(count(own & b.knights) >= 2);
        x.rook_pair = i32::from(count(own & b.rooks) >= 2);
        x.rook_seventh = count(own & b.rooks & relative(255 << 48));
        x.knight_outpost = count(own & b.knights & outpost);
        x.bishop_outpost = count(own & b.bishops & outpost);
        x.center[5] = CENTRALITY[k as usize];
        x.king_rank = if white {
            k.rank() as i32
        } else {
            7 - k.rank() as i32
        };
        x.king_center_file = (k.file() as i32).min(7 - k.file() as i32);
        x.mobility[0] = count(p & !own);
        x.mobility[5] = count(zone & !own);
        x.material[0] = count(pawns);
        let safe = !(own | ep);
        let flip = orientation(k, foe, white);
        let mut side = Self {
            own,
            pawns,
            king: k,
            moves,
            all,
            twice,
            zone,
            pawn_files: files(pawns),
            positional: position(&pst[5], k, flip),
            king_rank: x.king_rank,
            king_center_file: x.king_center_file,
        };
        side.add_pieces::<0>(b, foe, safe, x, &pst[1], flip);
        side.add_pieces::<1>(b, foe, safe, x, &pst[2], flip);
        side.add_pieces::<2>(b, foe, safe, x, &pst[3], flip);
        if !QUEENLESS {
            side.add_pieces::<3>(b, foe, safe, x, &pst[4], flip);
        }
        x.connected_rooks = i32::from(side.moves[3] & own & b.rooks != 0);
        side
    }

    // Specialize the inner attack loop for each piece type.
    #[inline(always)]
    fn add_pieces<const I: usize>(
        &mut self,
        b: &EvalBoard,
        foe: Square,
        safe: u64,
        x: &mut Weights,
        pst: &PieceSquares,
        flip: usize,
    ) {
        let pieces = [b.knights, b.bishops, b.rooks, b.queens][I];
        let occupied = Bitboard(b.white | b.black);
        let ring = attacks::king_attacks(foe).0;
        let ours = self.own & pieces;
        x.material[I + 1] = count(ours);
        for sq in Bitboard(ours) {
            let a = match I {
                0 => attacks::knight_attacks(sq).0,
                1 => attacks::bishop_attacks(sq, occupied).0,
                2 => attacks::rook_attacks(sq, occupied).0,
                _ => attacks::queen_attacks(sq, occupied).0,
            };
            if I == 3 {
                x.queen_distance += distance(foe, sq) as i32;
            } else {
                let dist = distance(foe, sq) as i32;
                x.tropism += dist;
                x.near_king += i32::from(dist <= 3);
            }
            if I == 1 {
                x.bishop_blocked += count(
                    self.pawns
                        & if (sq.file() as u32 + sq.rank() as u32).is_multiple_of(2) {
                            0xaa55_aa55_aa55_aa55
                        } else {
                            0x55aa_55aa_55aa_55aa
                        },
                );
            }
            self.positional += position(pst, sq, flip);
            self.moves[I + 1] |= a;
            self.twice |= self.all & a;
            self.all |= a;
            x.center[I + 1] += CENTRALITY[sq as usize];
            let mobility = count(a & safe);
            x.mobility[I + 1] += mobility;
            x.trapped[I] += i32::from(mobility <= 1);
            let attacker = i32::from(a & ring != 0);
            x.king_attackers += attacker;
            x.attacks[I] += count(a & ring);
            x.attack_power += attacker * [2, 2, 3, 5][I];
        }
    }
}
