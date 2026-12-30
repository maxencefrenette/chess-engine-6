//! Exact KPvK win/draw bitbase. Normalize the pawn to White on files a–d.
use crate::{EvalBoard, Evaluator};
use shakmaty::Bitboard;
use std::sync::LazyLock;

pub(super) static KPK: LazyLock<Kpk> = LazyLock::new(Kpk::solve);

// Each bit is a defending king square. Index by pawn, turn, attacking king.
pub(super) struct Kpk([[[u64; 64]; 2]; 24]);
const ATTACK: usize = 0;
const DEFEND: usize = 1;

fn adjacent_files(squares: u64) -> u64 {
    ((squares & !0x0101_0101_0101_0101) >> 1) | ((squares & !0x8080_8080_8080_8080) << 1)
}

fn neighbors(squares: u64) -> u64 {
    let sides = adjacent_files(squares);
    let row = squares | sides;
    sides | (row << 8) | (row >> 8)
}

impl Kpk {
    // All squares are relative to the pawn's color (pushing north).
    pub(super) fn wins(&self, pawn: u32, king: u32, defender: u32, attacking: bool) -> bool {
        let flip = if pawn & 4 == 0 { 0 } else { 7 };
        let pawn = (pawn ^ flip) as usize;
        let index = (pawn / 8 - 1) * 4 + pawn % 8;
        let turn = if attacking { ATTACK } else { DEFEND };
        self.0[index][turn][(king ^ flip) as usize] & (1 << (defender ^ flip)) != 0
    }

    fn solve() -> Self {
        let mut wins = [[[0; 64]; 2]; 24];
        // Solve from the seventh rank back so every pawn push has a known result.
        for p in (0..24).rev() {
            let pawn = 1u64 << (8 + p / 4 * 8 + p % 4);
            let check = adjacent_files(pawn) << 8;
            loop {
                let mut changed = false;
                for king in 0..64 {
                    let us = 1u64 << king;
                    if us == pawn {
                        continue;
                    }
                    let moves = neighbors(us);
                    let legal = !(us | moves | pawn);
                    let push = pawn << 8;
                    // The attacker needs one winning move. An uncapturable promotion
                    // wins. A rook can avoid a stalemate caused by queening.
                    let mut attack = 0;
                    if push != us {
                        if p >= 20 {
                            attack = !push;
                            if moves & push == 0 {
                                attack &= !neighbors(push);
                            }
                        } else {
                            attack = wins[p + 4][DEFEND][king];
                            if p < 4 {
                                attack |= wins[p + 8][DEFEND][king] & !push;
                            }
                        }
                    }
                    for to in Bitboard(moves & !pawn) {
                        attack |= wins[p][DEFEND][to as usize];
                    }
                    attack &= legal & !check;

                    // The defender must have no escape. Capturing the pawn and
                    // stalemate both draw, and so do cycles left at convergence.
                    let destinations = !(us | moves | check);
                    let escapes = neighbors(destinations & !attack);
                    let defend = legal & !escapes & (check | neighbors(destinations));
                    changed |= wins[p][ATTACK][king] != attack || wins[p][DEFEND][king] != defend;
                    wins[p][ATTACK][king] = attack;
                    wins[p][DEFEND][king] = defend;
                }
                if !changed {
                    break;
                }
            }
        }
        Self(wins)
    }
}

impl Evaluator for Kpk {
    fn eval(&self, b: &EvalBoard, white_to_move: bool) -> i32 {
        let white_pawn = b.pawns & b.white != 0;
        let (us, them) = if white_pawn {
            (b.white, b.black)
        } else {
            (b.black, b.white)
        };
        let flip = if white_pawn { 0 } else { 56 };
        let pawn = b.pawns.trailing_zeros() ^ flip;
        let king = (us & b.kings).trailing_zeros() ^ flip;
        let defender = them.trailing_zeros() ^ flip;
        let attacking = white_pawn == white_to_move;
        if !self.wins(pawn, king, defender, attacking) {
            return 0;
        }
        // A decisive static score below promotion value, with a push incentive.
        let score = 1500 + 64 * (pawn / 8) as i32;
        if attacking { score } else { -score }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bitboard::position, chess_evaluate, test_state};

    fn score(fen: &str) -> i32 {
        let (board, white) = position(fen);
        assert_eq!(board.evaluator_id(), crate::EvaluatorId::KPvK);
        chess_evaluate(test_state(), &board, white)
    }

    #[test]
    fn opposition_depends_on_turn() {
        assert_eq!(score("8/4k3/8/4K3/4P3/8/8/8 w - - 0 1"), 0);
        let loss = score("8/4k3/8/4K3/4P3/8/8/8 b - - 0 1");
        assert!(loss < 0);
        assert_eq!(score("8/8/8/4p3/4k3/8/4K3/8 w - - 0 1"), loss);
    }

    #[test]
    fn promotion_and_draws() {
        // Only the initial double push escapes the defending king.
        assert!(score("8/8/8/8/8/8/2k1P3/K7 w - - 0 1") > 0);
        assert!(score("8/4P3/4K3/8/8/8/8/k7 w - - 0 1") > 0);
        assert_eq!(score("k7/P7/1K6/8/8/8/8/8 w - - 0 1"), 0);
        assert_eq!(score("4k3/4P3/4K3/8/8/8/8/8 b - - 0 1"), 0);
        assert_eq!(score("8/4P1k1/8/8/8/8/8/K7 b - - 0 1"), 0);
    }

    #[test]
    fn winning_position_count_matches_syzygy() {
        let wins: u32 = KPK
            .0
            .iter()
            .flatten()
            .flatten()
            .map(|bits| bits.count_ones())
            .sum();
        assert_eq!(wins, 111_282);
    }
}
