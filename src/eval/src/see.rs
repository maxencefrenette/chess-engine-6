//! Static exchange evaluation for the best immediate capture.
use crate::{EvalBoard, hce::Hce};
use shakmaty::{Bitboard, Color, Role, Square, attacks};

impl EvalBoard {
    // Work backwards from the contested square. Removing each attacker from
    // occupancy exposes any sliders behind it. Like the HCE, ignore pins.
    fn least_attacker(&self, target: Square, occupied: u64, white: bool) -> Option<(Role, u64)> {
        let own = occupied & if white { self.white } else { self.black };
        let reverse = if white { Color::Black } else { Color::White };
        let pawns = attacks::pawn_attacks(reverse, target).0 & own & self.pawns;
        if pawns != 0 {
            return Some((Role::Pawn, pawns));
        }
        let knights = attacks::knight_attacks(target).0 & own & self.knights;
        if knights != 0 {
            return Some((Role::Knight, knights));
        }
        let diagonal = attacks::bishop_attacks(target, Bitboard(occupied)).0 & own;
        if diagonal & self.bishops != 0 {
            return Some((Role::Bishop, diagonal & self.bishops));
        }
        let straight = attacks::rook_attacks(target, Bitboard(occupied)).0 & own;
        if straight & self.rooks != 0 {
            return Some((Role::Rook, straight & self.rooks));
        }
        let queens = (straight | diagonal) & self.queens;
        if queens != 0 {
            return Some((Role::Queen, queens));
        }
        let king = attacks::king_attacks(target).0 & own & self.kings;
        (king != 0).then_some((Role::King, king))
    }
}

impl Hce {
    fn exchange(
        &self,
        b: &EvalBoard,
        target: Square,
        occupied: u64,
        white: bool,
        victim: i32,
    ) -> i32 {
        let Some((piece, attackers)) = b.least_attacker(target, occupied, white) else {
            return 0;
        };
        let remaining = occupied ^ (attackers & attackers.wrapping_neg());
        if piece == Role::King {
            return if b.least_attacker(target, remaining, !white).is_none() {
                victim
            } else {
                0
            };
        }
        let value = |role: Role| self.weights.capture[role as usize - 1];
        let promotes = piece == Role::Pawn && matches!(target.rank() as u32, 0 | 7);
        let next = if promotes {
            value(Role::Queen)
        } else {
            value(piece)
        };
        let gain = victim + (next - value(piece));
        // Either side can decline an unfavorable continuation.
        (gain - self.exchange(b, target, remaining, !white, next)).max(0)
    }

    pub(super) fn capture_bonus(
        &self,
        b: &EvalBoard,
        white: bool,
        targets: u64,
        defended: u64,
    ) -> i32 {
        if targets == 0 {
            return 0;
        }
        let mut best = 0;
        for (pieces, value) in [b.pawns, b.knights, b.bishops, b.rooks, b.queens]
            .into_iter()
            .zip(self.weights.capture)
        {
            for target in Bitboard(pieces & targets) {
                // On the back ranks even a loose target can yield a promotion.
                let promotion_rank = matches!(target.rank() as u32, 0 | 7);
                if !promotion_rank {
                    if value <= best {
                        continue;
                    }
                    if !Bitboard(defended).contains(target) {
                        best = value;
                        continue;
                    }
                }
                best = best.max(self.exchange(b, target, b.white | b.black, white, value));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Sample, chess_init};

    fn bonus(fen: &str, targets: u64, defended: u64) -> i32 {
        let sample = Sample::new(fen, 0).unwrap();
        let mut hce = chess_init().buckets[0];
        hce.weights.capture = [100, 300, 300, 500, 900];
        hce.capture_bonus(&sample.board, sample.white_to_move, targets, defended)
    }

    #[test]
    fn profitable_and_losing_exchanges() {
        let d5 = 1 << Square::D5 as u32;
        assert_eq!(bonus("7k/8/4p3/3r4/2P5/8/8/K7 w", d5, d5), 400);
        assert_eq!(bonus("7k/8/4p3/3b4/2Q5/8/8/K7 w", d5, d5), 0);
        assert_eq!(bonus("7k/8/2p5/3R4/4P3/8/8/K7 b", d5, d5), 400);
    }

    #[test]
    fn moving_bishop_reveals_a_second_attacker() {
        let d5 = 1 << Square::D5 as u32;
        assert_eq!(bonus("7k/8/5n2/3r4/2B5/8/8/K7 w", d5, d5), 200);
        assert_eq!(bonus("7k/8/5n2/3r4/2B5/1B6/8/K7 w", d5, d5), 500);
    }

    #[test]
    fn king_cannot_recapture_onto_a_defended_square() {
        let d5 = 1 << Square::D5 as u32;
        assert_eq!(bonus("8/8/4k3/3r4/2P5/8/8/K7 w", d5, d5), 400);
        assert_eq!(bonus("8/8/4k3/3r4/2P1P3/8/8/K7 w", d5, d5), 500);
    }

    #[test]
    fn promotion_beats_a_loose_rook() {
        let targets = (1 << Square::A4 as u32) | (1 << Square::H8 as u32);
        assert_eq!(bonus("4k2r/6P1/8/8/r7/8/8/R3K3 w", targets, 0), 1300);
    }
}
