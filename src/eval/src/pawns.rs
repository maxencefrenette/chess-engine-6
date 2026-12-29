//! King and pawn endings with at least two pawns. Each side is evaluated facing north.
use crate::{EvalBoard, Evaluator, hce::passed_pawns};
use serde::{Deserialize, Serialize};
use shakmaty::{Bitboard, Square, attacks};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pawns {
    tempo: i32,
    pawn: i32,
    advance: i32,
    passed: [i32; 6],
    protected: i32,
    king_support: i32,
    king_activity: i32,
    capture: i32,
    race: i32,
    both_racing: i32,
    wins_alone: i32,
}

fn pawn_attacks(pawns: u64) -> u64 {
    ((pawns & !0x0101_0101_0101_0101) << 7) | ((pawns & !0x8080_8080_8080_8080) << 9)
}

struct Side {
    score: i32,
    promotion: u32,
}

impl Pawns {
    #[cfg(feature = "training")]
    fn coordinates(&mut self) -> impl Iterator<Item = &mut i32> {
        [
            &mut self.tempo,
            &mut self.pawn,
            &mut self.advance,
            &mut self.protected,
            &mut self.king_support,
            &mut self.king_activity,
            &mut self.capture,
            &mut self.race,
            &mut self.both_racing,
            &mut self.wins_alone,
        ]
        .into_iter()
        .chain(&mut self.passed)
    }
    fn side(&self, b: &EvalBoard, white: bool, to_move: bool) -> Side {
        let relative = |mask: u64| if white { mask } else { mask.swap_bytes() };
        let own = if white { b.white } else { b.black };
        let pawns = relative(b.pawns & own);
        let enemy = relative(b.pawns & !own);
        let king = Square::new(relative(b.kings & own).trailing_zeros());
        let defender = Square::new(relative(b.kings & !own).trailing_zeros());
        let passed = passed_pawns(pawns, enemy);
        let supported = pawn_attacks(pawns);
        let mut score = self.pawn * pawns.count_ones() as i32;
        let mut promotion = u32::MAX;
        let occupied = relative(b.white | b.black);
        for sq in Bitboard(pawns) {
            let rank = sq.rank() as usize;
            score += self.advance * (rank as i32 - 1);
            let target = Square::new(sq as u32 + 8);
            let proximity = defender.distance(target) as i32 - king.distance(target) as i32;
            score += self.king_activity * proximity;
            if !Bitboard(passed).contains(sq) {
                continue;
            }
            score += self.passed[rank - 1] + self.king_support * proximity;
            // Estimate each passer in isolation, ignoring all other pawns.
            if crate::kpk::KPK.wins(sq as u32, king as u32, defender as u32, to_move) {
                score += self.wins_alone;
            }
            if Bitboard(supported).contains(sq) {
                score += self.protected;
            }
            // Rule of the square. Count the initial double push and whose move it is.
            let path = (0x0101_0101_0101_0101u64 << (sq as u32)) << 8;
            let moves = (7 - rank as u32).min(5);
            let goal = Square::new(56 + sq.file() as u32);
            if path & occupied == 0 && defender.distance(goal) > moves - u32::from(to_move) {
                promotion = promotion.min(2 * moves - u32::from(to_move));
            }
        }
        if to_move {
            let defended =
                attacks::king_attacks(defender).0 | pawn_attacks(enemy.swap_bytes()).swap_bytes();
            if (attacks::king_attacks(king).0 | supported) & enemy & !defended != 0 {
                score += self.capture;
            }
        }
        Side { score, promotion }
    }
}

impl Evaluator for Pawns {
    fn eval(&self, b: &EvalBoard, white_to_move: bool) -> i32 {
        let us = self.side(b, white_to_move, true);
        let them = self.side(b, !white_to_move, false);
        let bonus = if us.promotion.max(them.promotion) < u32::MAX {
            self.both_racing
        } else {
            self.race
        };
        let lead = match us.promotion.cmp(&them.promotion) {
            std::cmp::Ordering::Less => bonus,
            std::cmp::Ordering::Greater => -bonus,
            std::cmp::Ordering::Equal => 0,
        };
        us.score - them.score + self.tempo + lead
    }

    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[crate::Sample], limit: i32) -> anyhow::Result<()> {
        let mut best = crate::total_error(self, samples, limit);
        for step in [128, 64, 32, 16, 8, 4, 2, 1] {
            for i in 0..self.coordinates().count() {
                let start = *self;
                for delta in [-step, step] {
                    let mut candidate = start;
                    *candidate.coordinates().nth(i).unwrap() += delta;
                    let loss = crate::total_error(&candidate, samples, limit);
                    if loss < best {
                        best = loss;
                        *self = candidate;
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "training")]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        *self = toml::from_str(&std::fs::read_to_string(path)?)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let temp = path.with_extension("toml.tmp");
        std::fs::write(&temp, toml::to_string(self)?)?;
        std::fs::rename(temp, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{Evaluator, PAWNS, Sample, chess_init};

    #[test]
    fn routes_only_multi_pawn_endings() {
        for (fen, expected) in [
            ("7k/8/8/8/8/8/PP6/K7", Some(PAWNS)),
            ("7k/pppppppp/8/8/8/8/PPPPPPPP/K7", Some(PAWNS)),
            ("7k/8/8/8/8/8/P7/K7", None),
            ("7k/8/8/8/8/8/PP6/KN6", Some(0)),
        ] {
            assert_eq!(
                Sample::new(fen, 0).unwrap().board.training_bucket(),
                expected
            );
        }
    }

    #[test]
    fn race_counts_the_double_push_and_tempo() {
        let board = Sample::new("7k/8/8/8/8/8/P6p/4K3", 0).unwrap().board;
        let pawns = &chess_init().pawns;
        assert_eq!(pawns.side(&board, true, true).promotion, 9);
        assert_eq!(pawns.side(&board, true, false).promotion, 10);
        assert_eq!(pawns.side(&board, false, false).promotion, 2);
    }

    #[test]
    fn reversing_colors_preserves_the_score() {
        let white = Sample::new("7k/8/8/2P5/8/5p2/8/K7", 0).unwrap();
        let black = Sample::new("k7/8/5P2/8/2p5/8/8/7K", 0).unwrap();
        assert_eq!(
            chess_init().eval(&white.board, true),
            chess_init().eval(&black.board, false)
        );
    }
}
