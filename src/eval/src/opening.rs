//! Linear opening evaluation. The route guarantees a queen on each side.
use crate::{EvalBoard, Evaluator, pawns::pawn_attacks, see::See};
use serde::{Deserialize, Serialize};
use shakmaty::{Bitboard, Square, attacks};

pub(super) fn matches(b: &EvalBoard) -> bool {
    let minors = b.bishops | b.knights;
    b.pawns & 0xff00_0000_0000_00ff == 0
        && [b.white, b.black].into_iter().all(|side| {
            (side & b.queens).count_ones() == 1
                && (side & minors).count_ones() >= 3
                && (side & b.kings).count_ones() == 1
        })
}

const N: usize = 48;
const CENTER: u64 = 0x0000_0018_1800_0000;

// Keep inference and training in the same column order.
macro_rules! opening_terms {
    ($($field:ident),+ $(,)?) => {
        #[derive(Default, Clone, Copy, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(super) struct Opening {
            $($field: i32,)+
            pawn_rank: [i32; 6],
        }

        impl Opening {
            fn vector(self) -> [i32; N] {
                let [r2, r3, r4, r5, r6, r7] = self.pawn_rank;
                [$(self.$field,)+ r2, r3, r4, r5, r6, r7]
            }

            #[cfg(feature = "training")]
            fn terms(&mut self) -> [&mut i32; N] {
                let [r2, r3, r4, r5, r6, r7] = &mut self.pawn_rank;
                [$(&mut self.$field,)+ r2, r3, r4, r5, r6, r7]
            }
        }
    }
}

opening_terms! {
    tempo, pawn, knight, bishop, rook, bishop_pair,
    undeveloped, connected_rooks, early_queen,
    knight_mobility, rook_mobility, queen_mobility,
    center_pawns, center_control, pawn_threat, loose,
    shelter, king_exposed, pressure, attackers, capture,
    advanced, supported, doubled, outposts, bishop_mobility,
    minor_threat, central_knight, open_king, pawn_center_control, pawn_space, hanging,
    pawn_center, knight_center, bishop_center, rook_center, queen_center,
    king_center, king_rank, king_center_file, rook_seventh, passed_advance,
}

impl Opening {
    fn side(b: &EvalBoard, white: bool) -> (Self, u64) {
        let (own, enemy) = if white {
            (b.white, b.black)
        } else {
            (b.black, b.white)
        };
        let relative = |m: u64| if white { m } else { m.swap_bytes() };
        let occupied = Bitboard(own | enemy);
        let pawns = b.pawns & own;
        let minors = (b.knights | b.bishops) & own;
        let rooks = b.rooks & own;
        let ring =
            |side: u64| attacks::king_attacks(Square::new((side & b.kings).trailing_zeros())).0;
        let king = ring(own);
        let zone = ring(enemy);
        let pawn_control = relative(pawn_attacks(relative(pawns)));
        let enemy_pawns = relative(enemy & b.pawns);
        let defended = relative(pawn_attacks(enemy_pawns.swap_bytes()).swap_bytes());
        let safe = !(own | defended);
        let mut all = king | pawn_control;

        let mut t = Self::default();
        let center = |sq: Square| crate::params::CENTER[sq as usize];
        for sq in Bitboard(relative(pawns)) {
            t.pawn_center += center(sq);
            t.pawn_rank[sq.rank() as usize - 1] += 1;
        }
        let king_sq = Square::new(relative(b.kings & own).trailing_zeros());
        t.king_center = center(king_sq);
        t.king_rank = king_sq.rank() as i32;
        let file = king_sq.file() as i32;
        t.king_center_file = file.min(7 - file);
        t.rook_seventh = (relative(rooks) & 0x00ff000000000000).count_ones() as i32;
        for sq in Bitboard(crate::hce::passed_pawns(relative(pawns), enemy_pawns)) {
            t.passed_advance += sq.rank() as i32;
        }

        t.pawn = pawns.count_ones() as i32;
        t.knight = (own & b.knights).count_ones() as i32;
        t.bishop = (own & b.bishops).count_ones() as i32;
        t.rook = rooks.count_ones() as i32;
        t.bishop_pair = i32::from(t.bishop >= 2);
        t.undeveloped = (relative(minors) & 255).count_ones() as i32;
        t.early_queen = i32::from(relative(b.queens & own) & 255 == 0) * t.undeveloped;
        t.center_pawns = (pawns & CENTER).count_ones() as i32;
        t.advanced = (relative(pawns) >> 32).count_ones() as i32;
        t.supported = (pawn_control & pawns).count_ones() as i32;
        let mut files = pawns;
        files |= files >> 8;
        files |= files >> 16;
        files |= files >> 32;
        t.doubled = t.pawn - (files & 255).count_ones() as i32;
        t.outposts = (relative(pawn_control & minors & !defended) >> 24).count_ones() as i32;
        let king_file = 0x0101010101010101u64 << ((b.kings & own).trailing_zeros() % 8);
        t.open_king = i32::from(king_file & pawns == 0);
        t.pawn_center_control = (pawn_control & CENTER).count_ones() as i32;
        t.pawn_space = (relative(pawn_control) >> 32).count_ones() as i32;
        t.pawn_threat = (pawn_control & enemy & !(b.pawns | b.kings)).count_ones() as i32;
        t.shelter = (king & pawns).count_ones() as i32;
        t.king_exposed = i32::from(relative(b.kings & own) & 0xc7 == 0);
        let mut mobility = |moves: u64| {
            all |= moves;
            t.center_control += (moves & CENTER).count_ones() as i32;
            t.attackers += i32::from(moves & zone != 0);
            t.pressure += (moves & zone).count_ones() as i32;
            (moves & safe).count_ones() as i32
        };
        let majors = enemy & (b.rooks | b.queens);
        for sq in Bitboard(b.knights & own) {
            t.knight_center += center(sq);
            let moves = attacks::knight_attacks(sq).0;
            t.knight_mobility += mobility(moves);
            t.minor_threat += (moves & majors).count_ones() as i32;
        }
        t.central_knight = (own & b.knights & 0x00003c3c3c3c0000).count_ones() as i32;
        for sq in Bitboard(b.bishops & own) {
            t.bishop_center += center(sq);
            let moves = attacks::bishop_attacks(sq, occupied).0;
            t.bishop_mobility += mobility(moves);
            t.minor_threat += (moves & majors).count_ones() as i32;
        }
        for sq in Bitboard(rooks) {
            t.rook_center += center(sq);
            let moves = attacks::rook_attacks(sq, occupied).0;
            t.rook_mobility += mobility(moves);
            t.connected_rooks |= i32::from(moves & rooks != 0);
        }
        let queen = Square::new((own & b.queens).trailing_zeros());
        t.queen_center = center(queen);
        t.queen_mobility = mobility(attacks::queen_attacks(queen, occupied).0);
        t.attackers *= t.attackers;
        t.loose = (own & !(b.pawns | b.kings | all)).count_ones() as i32;
        (t, all)
    }

    fn features(b: &EvalBoard, white: bool) -> [i32; N] {
        let (mut us, attacks) = Self::side(b, white);
        let (mut them, defenses) = Self::side(b, !white);

        let own = if white { b.white } else { b.black };
        let enemy = (b.white | b.black) & !own;
        us.hanging = (attacks & enemy & !defenses & !b.kings).count_ones() as i32;
        them.hanging = (defenses & own & !attacks & !b.kings).count_ones() as i32;
        us.tempo = 1;
        us.capture = See([1, 3, 3, 5, 9]).capture_bonus(b, white, attacks & enemy, defenses);
        let us = us.vector();
        let them = them.vector();
        std::array::from_fn(|i| us[i] - them[i])
    }

    fn score(&self, x: [i32; N]) -> i32 {
        self.vector().into_iter().zip(x).map(|(w, v)| w * v).sum()
    }
}

impl Evaluator for Opening {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        self.score(Self::features(b, white))
    }

    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[crate::Sample], limit: i32) -> anyhow::Result<()> {
        // Cache features once. Each trial changes only one column of the score.
        let xs: Vec<_> = samples
            .iter()
            .map(|s| Self::features(&s.board, s.white_to_move))
            .collect();
        let mut scores: Vec<_> = xs.iter().map(|&x| self.score(x)).collect();
        let mut best: u64 = samples
            .iter()
            .zip(&scores)
            .map(|(s, &v)| s.residual_from_score(v, limit).unsigned_abs())
            .sum();
        for step in [128, 64, 32, 16, 8, 4, 2, 1] {
            for (i, w) in self.terms().into_iter().enumerate() {
                let mut change = 0;
                for delta in [-step, step] {
                    let loss: u64 = samples
                        .iter()
                        .zip(&scores)
                        .zip(&xs)
                        .map(|((s, &v), x)| {
                            s.residual_from_score(v + delta * x[i], limit)
                                .unsigned_abs()
                        })
                        .sum();
                    if loss < best {
                        best = loss;
                        change = delta;
                    }
                }
                if change != 0 {
                    *w += change;
                    for (v, x) in scores.iter_mut().zip(&xs) {
                        *v += change * x[i];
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
        crate::train::save(path, self)
    }
}
