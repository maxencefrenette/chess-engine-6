//! One rook per side and at least one pawn.
use crate::{EvalBoard, Evaluator, hce::passed_pawns, pawns::pawn_attacks};
use serde::{Deserialize, Serialize};
use shakmaty::{Bitboard, Square, attacks};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Rooks {
    tempo: i32,
    pawn: i32,
    lone_pawn: [i32; 6],
    mobility: i32,
    seventh: i32,
    king_activity: i32,
    passed: [i32; 6],
    support: i32,
    rear_attack: i32,
    blocked: i32,
    capture_pawn: i32,
    capture_rook: i32,
}

#[cfg(feature = "training")]
impl crate::train::Tunable for Rooks {
    fn coordinates(&mut self) -> impl Iterator<Item = &mut i32> {
        [
            &mut self.tempo,
            &mut self.pawn,
            &mut self.mobility,
            &mut self.seventh,
            &mut self.king_activity,
            &mut self.support,
            &mut self.rear_attack,
            &mut self.blocked,
            &mut self.capture_pawn,
            &mut self.capture_rook,
        ]
        .into_iter()
        .chain(&mut self.passed)
        .chain(&mut self.lone_pawn)
    }
}

struct Side {
    king: Square,
    rook: Square,
    pawns: u64,
    rook_moves: u64,
    attacks: u64,
}

impl Side {
    fn new(b: &EvalBoard, white: bool) -> Self {
        let own = if white { b.white } else { b.black };
        let king = Square::new((own & b.kings).trailing_zeros());
        let rook = Square::new((own & b.rooks).trailing_zeros());
        let pawns = own & b.pawns;
        let rook_moves = attacks::rook_attacks(rook, Bitboard(b.white | b.black)).0;
        let pawn_moves = if white {
            pawn_attacks(pawns)
        } else {
            pawn_attacks(pawns.swap_bytes()).swap_bytes()
        };
        Self {
            king,
            rook,
            pawns,
            rook_moves,
            attacks: rook_moves | attacks::king_attacks(king).0 | pawn_moves,
        }
    }
}

impl Rooks {
    fn side(&self, us: &Side, them: &Side, white: bool) -> i32 {
        let relative = |bits: u64| if white { bits } else { bits.swap_bytes() };
        let pawns = relative(us.pawns);
        let passed = passed_pawns(pawns, relative(them.pawns));
        let lone = pawns.count_ones() == 1 && them.pawns == 0;
        let mut score = self.mobility
            * (us.rook_moves & !us.pawns & !(1 << us.king as u32)).count_ones() as i32;
        if us.rook.rank() as u32 == if white { 6 } else { 1 } {
            score += self.seventh;
        }
        for sq in Bitboard(pawns) {
            let rank = sq.rank() as usize - 1;
            score += if lone {
                self.lone_pawn[rank]
            } else {
                self.pawn
            };
            let target = Square::new(sq as u32 + 8);
            let target = if white {
                target
            } else {
                target.flip_vertical()
            };
            score += self.king_activity
                * (them.king.distance(target) as i32 - us.king.distance(target) as i32);
            if !Bitboard(passed).contains(sq) {
                continue;
            }
            if !lone {
                score += self.passed[rank];
            }
            let file = 0x0101_0101_0101_0101u64 << sq.file() as u32;
            let behind = file & ((1u64 << sq as u32) - 1);
            if relative(1 << them.king as u32) & file & !behind != 0 {
                score -= self.blocked;
            }
            // A rook behind the passer must have an unobstructed line to it.
            for (side, bonus) in [(us, self.support), (them, -self.rear_attack)] {
                if relative(1 << side.rook as u32) & behind != 0
                    && Bitboard(relative(side.rook_moves)).contains(sq)
                {
                    score += bonus;
                }
            }
        }
        score
    }
}

impl Evaluator for Rooks {
    fn eval(&self, b: &EvalBoard, white_to_move: bool) -> i32 {
        let us = Side::new(b, white_to_move);
        let them = Side::new(b, !white_to_move);
        let loose = us.attacks & !them.attacks;
        let score = self.tempo + self.side(&us, &them, white_to_move)
            - self.side(&them, &us, !white_to_move);
        if Bitboard(loose).contains(them.rook) {
            return score + self.capture_rook;
        }
        // With only one pawn, a draw is a useful floor for its owner unless
        // the opponent can win the rook immediately.
        if b.pawns.count_ones() == 1 {
            if us.pawns != 0 {
                return score.max(0);
            }
            if loose & them.pawns != 0 {
                return 0;
            }
            return score.min(0);
        }
        score
            + if loose & them.pawns != 0 {
                self.capture_pawn
            } else {
                0
            }
    }

    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[crate::Sample], limit: i32) -> anyhow::Result<()> {
        crate::train::tune(self, samples, limit);
        Ok(())
    }

    #[cfg(feature = "training")]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        *self = toml::from_str(&std::fs::read_to_string(path)?)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        crate::train::save(path, self)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Evaluator, ROOKS, Sample, chess_init};

    fn board(fen: &str) -> crate::EvalBoard {
        Sample::new(fen, 0).unwrap().board
    }

    #[test]
    fn requires_one_rook_each_and_at_least_one_pawn() {
        for (fen, expected) in [
            ("4k2r/8/8/8/8/8/P7/R3K3", Some(ROOKS)),
            ("4k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K3", Some(ROOKS)),
            ("4k2r/8/8/8/8/8/8/R3K3", Some(1)),
            ("4k3/8/8/8/8/8/P7/R3K2R", Some(0)),
            ("4k2r/8/8/8/8/8/P7/RN2K3", Some(0)),
        ] {
            assert_eq!(board(fen).training_bucket(), expected);
        }
    }

    #[test]
    fn reversing_colors_preserves_the_score() {
        let white = board("4k2r/6p1/8/1P6/8/8/5P2/1R2K3");
        let black = board("1r2k3/5p2/8/8/1p6/8/6P1/4K2R");
        assert_eq!(
            chess_init().eval(&white, true),
            chess_init().eval(&black, false)
        );
    }

    #[test]
    fn blocked_rook_cannot_support_a_passer() {
        let mut rooks = chess_init().rooks;
        let clear = board("4k2r/6p1/8/1P6/8/8/8/1R2K3");
        let blocked = board("4k2r/6p1/8/1P6/8/1K6/8/1R6");
        let before = rooks.eval(&clear, true);
        let other = rooks.eval(&blocked, true);
        rooks.support += 100;
        assert_eq!(rooks.eval(&clear, true), before + 100);
        assert_eq!(rooks.eval(&blocked, true), other);
    }
}
