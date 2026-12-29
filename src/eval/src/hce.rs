use crate::{EvalBoard, Evaluator};
use shakmaty::{Bitboard, Color, Role, attacks};

#[derive(Clone, Copy)]
pub(super) struct Hce {
    pub weights: crate::params::Weights,
    pub squares: [[[i32; 2]; 64]; 6],
}

pub(super) fn passed_pawns(pawns: u64, enemy: u64) -> u64 {
    // Both masks face north. Fill behind enemy pawns and on adjacent files.
    let west = (enemy & !0x0101_0101_0101_0101) >> 1;
    let east = (enemy & !0x8080_8080_8080_8080) << 1;
    let mut blocked = (enemy | west | east) >> 8;
    blocked |= blocked >> 8;
    blocked |= blocked >> 16;
    blocked |= blocked >> 32;
    pawns & !blocked
}

#[derive(Default)]
struct Side {
    mg: i32,
    eg: i32,
    attacks: u64,
    king_ring: u64,
}

impl Hce {
    pub(super) fn game_phase(&self, b: &EvalBoard) -> i32 {
        [b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings]
            .into_iter()
            .zip(self.weights.phase)
            .map(|(pieces, weight)| pieces.count_ones() as i32 * weight)
            .sum::<i32>()
            .min(self.weights.max_phase)
    }

    pub(super) fn opposite_bishops(b: &EvalBoard) -> bool {
        b.knights | b.rooks | b.queens == 0
            && (b.bishops & b.white).count_ones() == 1
            && (b.bishops & b.black).count_ones() == 1
            && (b.bishops & 0x55aa_55aa_55aa_55aa).count_ones() == 1
    }

    fn evaluate_side(&self, b: &EvalBoard, color: Color) -> Side {
        let mut score = Side::default();
        let own = if color.is_white() { b.white } else { b.black };
        let occupied = Bitboard(b.white | b.black);
        let pieces = [b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings];
        for (i, role) in Role::ALL.into_iter().enumerate() {
            let mask = pieces[i] & own;
            let table = &self.squares[i];
            let [base, mg, eg] = self.weights.mobility[i];
            let mut role_attacks = 0;
            for sq in Bitboard(mask) {
                let moves = attacks::attacks(sq, role.of(color), occupied).0;
                role_attacks |= moves;
                let mobility = (moves & !own).count_ones() as i32 - base;
                let relative = if color.is_white() {
                    sq
                } else {
                    sq.flip_vertical()
                };
                let [middle, end] = table[relative as usize];
                score.mg += middle + mobility * mg;
                score.eg += end + mobility * eg;
            }
            score.attacks |= role_attacks;
            if role == Role::King {
                score.king_ring = role_attacks;
            } else if role == Role::Pawn {
                let targets = (b.knights | b.bishops | b.rooks | b.queens) & !own;
                let threats = (targets & role_attacks).count_ones() as i32;
                score.mg += self.weights.pawn_threat[0] * threats;
                score.eg += self.weights.pawn_threat[1] * threats;
            }
        }
        let relative = |bits: u64| {
            if color.is_white() {
                bits
            } else {
                bits.swap_bytes()
            }
        };
        let passed = passed_pawns(relative(b.pawns & own), relative(b.pawns & !own));
        for sq in Bitboard(passed) {
            let [mg, eg] = self.weights.passed_pawn[sq.rank() as usize];
            score.mg += mg;
            score.eg += eg;
        }
        score
    }
}

impl Evaluator for Hce {
    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[crate::Sample], limit: i32) -> anyhow::Result<()> {
        self.fit(samples, limit)
    }

    #[cfg(feature = "training")]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        *self = Self::parse(&std::fs::read_to_string(path)?)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        crate::train::save(path, &self.weights)
    }

    fn eval(&self, b: &EvalBoard, white_to_move: bool) -> i32 {
        let white = self.evaluate_side(b, Color::White);
        let black = self.evaluate_side(b, Color::Black);
        let (us, them, own, enemy) = if white_to_move {
            (white, black, b.white, b.black)
        } else {
            (black, white, b.black, b.white)
        };
        let phase = self.game_phase(b);
        let score = ((us.mg - them.mg) * phase
            + (us.eg - them.eg) * (self.weights.max_phase - phase))
            / self.weights.max_phase;
        let score = if Self::opposite_bishops(b) {
            score * self.weights.opposite_bishops_percent / 100
        } else {
            score
        };
        let opening = if let Some([minor, cover, pressure]) = self.weights.opening {
            let safety = |side: u64, white: bool, ring: u64, attacks: u64| {
                let home = if white { 0xff } else { 0xff << 56 };
                let undeveloped = side & (b.knights | b.bishops) & home;
                minor * undeveloped.count_ones() as i32
                    + cover * (ring & side & b.pawns).count_ones() as i32
                    + pressure * (ring & attacks).count_ones() as i32
            };
            safety(own, white_to_move, us.king_ring, them.attacks)
                - safety(enemy, !white_to_move, them.king_ring, us.attacks)
        } else {
            0
        };
        let has_pair = |side: u64| i32::from((b.bishops & side).count_ones() >= 2);
        score
            + opening
            + self.weights.bishop_pair * (has_pair(own) - has_pair(enemy))
            + self.weights.tempo
            + crate::see::See(self.weights.capture).capture_bonus(
                b,
                white_to_move,
                enemy & us.attacks,
                them.attacks,
            )
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_terms_follow_the_side_to_move() {
        // White has one home-rank minor and one shelter pawn. The black
        // bishop attacks e2 and f1 next to the white king.
        let b = crate::Sample::new("4k3/8/8/1b6/8/8/5P2/1N2K3 w", 0)
            .unwrap()
            .board;
        let mut hce = crate::chess_init().buckets[8];
        hce.weights.opening = None;
        let white = hce.eval(&b, true);
        let black = hce.eval(&b, false);
        hce.weights.opening = Some([-10, 20, -30]);
        assert_eq!(hce.eval(&b, true) - white, -10 + 20 - 2 * 30);
        assert_eq!(hce.eval(&b, false) - black, 10 - 20 + 2 * 30);
    }

    #[test]
    fn only_enemy_pawns_ahead_on_nearby_files_stop_passers() {
        let a4 = 1 << 24;
        assert_eq!(passed_pawns(a4, 1 << 33), 0); // b5
        assert_eq!(passed_pawns(a4, 1 << 56), 0); // a8
        assert_eq!(passed_pawns(a4, (1 << 17) | (1 << 39)), a4); // b3 and h5
    }
}
