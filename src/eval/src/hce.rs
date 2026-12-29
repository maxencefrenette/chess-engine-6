use crate::bitboard::{orient, passed_pawns};
use crate::{EvalBoard, Evaluator};
use shakmaty::{Bitboard, Color, Role, attacks};

#[derive(Clone, Copy)]
pub(super) struct Hce {
    pub weights: crate::params::Weights,
    pub squares: [[[i32; 2]; 64]; 6],
}

#[derive(Default)]
pub(super) struct Side<T> {
    pub value: T,
    pub attacks: u64,
    pub threats: i32,
    pub passed: u64,
    king_ring: u64,
}

pub(super) fn evaluate_side<T: Default>(
    b: &EvalBoard,
    color: Color,
    mut piece: impl FnMut(&mut T, usize, usize, i32),
) -> Side<T> {
    let mut score = Side::default();
    let own = if color.is_white() { b.white } else { b.black };
    let occupied = Bitboard(b.white | b.black);
    let pieces = [b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings];
    for (i, role) in Role::ALL.into_iter().enumerate() {
        let mask = pieces[i] & own;
        let mut role_attacks = 0;
        for sq in Bitboard(mask) {
            let moves = attacks::attacks(sq, role.of(color), occupied).0;
            role_attacks |= moves;
            let mobility = (moves & !own).count_ones() as i32;
            let relative = if color.is_white() {
                sq
            } else {
                sq.flip_vertical()
            };
            piece(&mut score.value, i, relative as usize, mobility);
        }
        score.attacks |= role_attacks;
        if role == Role::King {
            score.king_ring = role_attacks;
        } else if role == Role::Pawn {
            let targets = (b.knights | b.bishops | b.rooks | b.queens) & !own;
            score.threats = (targets & role_attacks).count_ones() as i32;
        }
    }
    let relative = orient(color.is_white());
    score.passed = passed_pawns(relative(b.pawns & own), relative(b.pawns & !own));
    score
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

    fn side(&self, b: &EvalBoard, color: Color) -> Side<[i32; 2]> {
        let mut side = evaluate_side(b, color, |value: &mut [i32; 2], i, sq, mobility| {
            let [base, mg, eg] = self.weights.mobility[i];
            let [middle, end] = self.squares[i][sq];
            value[0] += middle + (mobility - base) * mg;
            value[1] += end + (mobility - base) * eg;
        });
        for i in 0..2 {
            side.value[i] += self.weights.pawn_threat[i] * side.threats;
        }
        for sq in Bitboard(side.passed) {
            let [mg, eg] = self.weights.passed_pawn[sq.rank() as usize];
            side.value[0] += mg;
            side.value[1] += eg;
        }
        side
    }
}

impl Evaluator for Hce {
    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[crate::Sample], limit: i32) -> anyhow::Result<()> {
        *self = crate::train::fit::<12, _, _>(
            self.weights,
            samples,
            limit,
            |w| w.valid().then(|| Self::new(w)),
            |h, b| Some(f64::from(h.game_phase(b)) / f64::from(h.weights.max_phase)),
            self.weights.opposite_bishops_percent,
        )?;
        Ok(())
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
        let white = self.side(b, Color::White);
        let black = self.side(b, Color::Black);
        let (us, them, own, enemy) = if white_to_move {
            (white, black, b.white, b.black)
        } else {
            (black, white, b.black, b.white)
        };
        let phase = self.game_phase(b);
        let score = ((us.value[0] - them.value[0]) * phase
            + (us.value[1] - them.value[1]) * (self.weights.max_phase - phase))
            / self.weights.max_phase;
        let score = if Self::opposite_bishops(b) {
            score * self.weights.opposite_bishops_percent / 100
        } else {
            score
        };
        let development = if let Some([minor, cover, pressure]) = self.weights.development {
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
            + development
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
    fn development_terms_follow_the_side_to_move() {
        // White has one home-rank minor and one shelter pawn. The black
        // bishop attacks e2 and f1 next to the white king.
        let b = crate::bitboard::board("4k3/8/8/1b6/8/8/5P2/1N2K3 w");
        let mut hce = crate::chess_init().buckets[4];
        hce.weights.development = None;
        let white = hce.eval(&b, true);
        let black = hce.eval(&b, false);
        hce.weights.development = Some([-10, 20, -30]);
        assert_eq!(hce.eval(&b, true) - white, -10 + 20 - 2 * 30);
        assert_eq!(hce.eval(&b, false) - black, 10 - 20 + 2 * 30);
    }
}
