use crate::{EvalBoard, Evaluator};
use shakmaty::{Bitboard, Color, Role, attacks};

#[derive(Clone, Copy)]
pub(super) struct Hce {
    pub weights: crate::params::Weights,
    pub squares: [[[i32; 2]; 64]; 6],
    pub mobility: [[i32; 3]; 6],
    pub pawn_threat: [i32; 2],
    pub passed_pawn: [[i32; 2]; 8],
    pub capture: [i32; 5],
    pub phase: [i32; 6],
    pub max_phase: i32,
    pub opposite_bishops_percent: i32,
}

fn passed_pawns(pawns: u64, enemy: u64) -> u64 {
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
}

impl Hce {
    pub(super) fn game_phase(&self, b: &EvalBoard) -> i32 {
        [b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings]
            .into_iter()
            .zip(self.phase)
            .map(|(pieces, weight)| pieces.count_ones() as i32 * weight)
            .sum::<i32>()
            .min(self.max_phase)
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
            let [base, mg, eg] = self.mobility[i];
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
            if role == Role::Pawn {
                let targets = (b.knights | b.bishops | b.rooks | b.queens) & !own;
                let threats = (targets & role_attacks).count_ones() as i32;
                score.mg += self.pawn_threat[0] * threats;
                score.eg += self.pawn_threat[1] * threats;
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
            let [mg, eg] = self.passed_pawn[sq.rank() as usize];
            score.mg += mg;
            score.eg += eg;
        }
        score
    }

    // Credit only the most valuable undefended target. Attacks ignore pins.
    fn capture_bonus(&self, b: &EvalBoard, loose: u64) -> i32 {
        let mut best = 0;
        for (pieces, value) in [b.pawns, b.knights, b.bishops, b.rooks, b.queens]
            .into_iter()
            .zip(self.capture)
        {
            if loose & pieces != 0 {
                best = best.max(value);
            }
        }
        best
    }
}

impl Evaluator for Hce {
    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[crate::Sample], limit: i32) -> anyhow::Result<()> {
        self.fit(samples, limit)
    }

    #[cfg(feature = "training")]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        *self = Self::new(toml::from_str(&std::fs::read_to_string(path)?)?);
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let temp = path.with_extension("toml.tmp");
        std::fs::write(&temp, toml::to_string(&self.weights)?)?;
        std::fs::rename(temp, path)?;
        Ok(())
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
        let score = ((us.mg - them.mg) * phase + (us.eg - them.eg) * (self.max_phase - phase))
            / self.max_phase;
        let score = if Self::opposite_bishops(b) {
            score * self.opposite_bishops_percent / 100
        } else {
            score
        };
        let has_pair = |side: u64| i32::from((b.bishops & side).count_ones() >= 2);
        score
            + self.weights.bishop_pair * (has_pair(own) - has_pair(enemy))
            + self.weights.tempo
            + self.capture_bonus(b, enemy & us.attacks & !them.attacks)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_enemy_pawns_ahead_on_nearby_files_stop_passers() {
        let a4 = 1 << 24;
        assert_eq!(passed_pawns(a4, 1 << 33), 0); // b5
        assert_eq!(passed_pawns(a4, 1 << 56), 0); // a8
        assert_eq!(passed_pawns(a4, (1 << 17) | (1 << 39)), a4); // b3 and h5
    }
}
