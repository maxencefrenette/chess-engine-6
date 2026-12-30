//! King and pawn endings. PKT1 stores indices into Features in declaration order.
use crate::{
    EvalBoard, Evaluator,
    bitboard::{orient, passed_pawns, pawn_attacks},
    kpk::KPK,
    trees::Ensemble,
};
use shakmaty::{Bitboard, Square, attacks};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Side {
    count: i8,
    passed: i8,
    kpk_wins: i8,
    race: i8,
    passer_rank: i8,
    best_passer_lead: i8,
    nearest_enemy_king: i8,
    enemy_king_advantage: i8,
    king_proximity: i8,
    loose_to_king: i8,
    loose_to_pawn: i8,
    attacks: i8,
    defended: i8,
    connected_passers: i8,
    phalanx: i8,
    king_defended: i8,
    safe_pushes: i8,
    safe_passer_pushes: i8,
    safe_promotions: i8,
    king_moves: i8,
    king_rank: i8,
    rook_pawns: i8,
    blocked_by_pawn: i8,
    nearest_unsupported: i8,
    rank_sum: i8,
    passer_lead: i8,
    exposed_passers: i8,
    clear_path: i8,
    furthest_passer: i8,
    best_push_lead: i8,
    loose_targets: i8,
    protected_passers: i8,
    escorted_passers: i8,
    push_threats: i8,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Features {
    us: Side,
    them: Side,
    difference: Side,
    total: i8,
    balance_after_capture: i8,
}

const N: usize = size_of::<Features>();
const TAG: &[u8; 4] = b"PKT1";

// Moves to promote by the rule of the square and by current attacks.
// Eight means the pawn fails that test, even with an initial double push.
fn promotion(
    p: Square,
    defender: Square,
    turn: bool,
    occupied: u64,
    unsafe_squares: u64,
) -> (i8, i8) {
    let path = (0x0101_0101_0101_0101u64 << p.file().to_u32()) & !((1u64 << (p.to_u32() + 8)) - 1);
    if path & occupied != 0 {
        return (8, 8);
    }
    let moves = (7 - p.rank().to_u32() as i8).min(5);
    let goal = Square::new(56 + p.file().to_u32());
    let escapes = defender.distance(goal) as i8 > moves + i8::from(!turn);
    (
        if escapes { moves } else { 8 },
        if path & unsafe_squares == 0 { moves } else { 8 },
    )
}

fn side(b: &EvalBoard, white: bool, turn: bool) -> Side {
    let rel = orient(white);
    let us = rel(if white { b.white } else { b.black });
    let them = rel(if white { b.black } else { b.white });
    let pawns = us & rel(b.pawns);
    let enemy = them & rel(b.pawns);
    let king = Square::new((us & !pawns).trailing_zeros());
    let defender = Square::new((them & !enemy).trailing_zeros());
    let zone = attacks::king_attacks(king).0;
    let guard = attacks::king_attacks(defender).0;
    let support = pawn_attacks(pawns, true);
    let danger = pawn_attacks(enemy, false);
    let passed = passed_pawns(pawns, enemy);
    let loose = enemy & !(guard | danger);
    let unsafe_squares = danger | (guard & !(zone | support));
    let safe_push = (pawns << 8) & !(us | them | unsafe_squares);
    let mut race = 8;
    let mut advance = 0;
    let mut best = -7;
    let mut wins = 0;
    let mut nearest = 7;
    let mut attack = -7;
    let mut proximity = 0;
    let mut weak = 7;
    let mut space = 0;
    let mut escort = 0;
    let mut caught = 0;
    let mut fastest = 8;
    let mut furthest = 0;
    let mut best_push = -7;
    for p in Bitboard(pawns) {
        let d = defender.distance(p) as i8;
        let k = king.distance(p) as i8;
        nearest = nearest.min(d);
        attack = attack.max(k - d);
        proximity += d - k;
        let bit = 1u64 << p.to_u32();
        let rank = p.rank().to_u32() as i8;
        space += rank;
        if bit & support == 0 {
            weak = weak.min(d);
        }
        let next = Square::new(p.to_u32() + 8);
        let lead = defender.distance(next) as i8 - king.distance(next) as i8;
        if safe_push & (bit << 8) != 0 {
            best_push = best_push.max(lead);
        }
        if passed & bit == 0 {
            continue;
        }
        escort += lead;
        furthest = furthest.max(d);
        if bit & (guard | danger) & !(support | zone) != 0 {
            caught += 1;
        }
        advance = advance.max(rank);
        best = best.max(lead);
        // Probe each passer in isolation. Other pawns can change the result.
        wins += i8::from(KPK.wins(p.to_u32(), king.to_u32(), defender.to_u32(), turn));
        let (run, clear) = promotion(p, defender, turn, us | them, unsafe_squares);
        race = race.min(run);
        fastest = fastest.min(clear);
    }
    let n = |bits: u64| bits.count_ones() as i8;
    let adjacent =
        ((pawns & !0x8080_8080_8080_8080) << 1) | ((pawns & !0x0101_0101_0101_0101) >> 1);
    Side {
        count: n(pawns),
        passed: n(passed),
        kpk_wins: wins,
        race,
        passer_rank: advance,
        best_passer_lead: best,
        nearest_enemy_king: nearest,
        enemy_king_advantage: attack,
        king_proximity: proximity,
        loose_to_king: n(zone & loose),
        loose_to_pawn: n(support & loose),
        attacks: n(enemy & support),
        defended: n(pawns & support),
        connected_passers: n(passed & (support | adjacent)),
        phalanx: n(pawns & adjacent),
        king_defended: n(zone & pawns),
        safe_pushes: n(safe_push),
        safe_passer_pushes: n(safe_push & (passed << 8)),
        safe_promotions: n(safe_push >> 56),
        king_moves: n(zone & !(us | danger | guard)),
        king_rank: king.rank().to_u32() as i8,
        rook_pawns: n(pawns & 0x8181_8181_8181_8181),
        blocked_by_pawn: n(pawns & (enemy >> 8)),
        nearest_unsupported: weak,
        rank_sum: space,
        passer_lead: escort,
        exposed_passers: caught,
        clear_path: fastest,
        furthest_passer: furthest,
        best_push_lead: best_push,
        loose_targets: n((support | zone) & loose),
        protected_passers: n(passed & support),
        escorted_passers: n(passed & zone),
        push_threats: n(pawn_attacks(safe_push, true) & loose),
    }
}

fn features(b: &EvalBoard, white: bool) -> [i8; N] {
    let us = side(b, white, true);
    let them = side(b, !white, false);
    let a: [i8; size_of::<Side>()] = bytemuck::must_cast(us);
    let d: [i8; size_of::<Side>()] = bytemuck::must_cast(them);
    let delta: [i8; size_of::<Side>()] = std::array::from_fn(|i| a[i] - d[i]);
    let difference: Side = bytemuck::must_cast(delta);
    let capture = (us.loose_to_king + us.loose_to_pawn).min(1);
    bytemuck::must_cast(Features {
        us,
        them,
        difference,
        total: us.count + them.count,
        balance_after_capture: difference.count + capture,
    })
}

#[derive(Clone, Default)]
pub(super) struct Pawns(Ensemble<N, 64>);

impl Pawns {
    pub(super) fn decode(bytes: &[u8]) -> anyhow::Result<Self> {
        Ensemble::decode(TAG, bytes).map(Self)
    }
    #[cfg(any(test, feature = "training"))]
    pub(super) fn encode(&self) -> Vec<u8> {
        self.0.encode(TAG)
    }
}

impl Evaluator for Pawns {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        self.0.score(&features(b, white))
    }

    #[cfg(feature = "training")]
    fn train(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        config: &crate::TrainingConfig,
    ) -> anyhow::Result<crate::TrainingLoss> {
        let before = crate::total_error(self, samples, limit)?;
        let Some(sample) = crate::sample::samples(samples)?.next() else {
            return Ok(crate::TrainingLoss {
                before,
                after: before,
            });
        };
        let rows: Vec<_> = crate::sample::samples(samples)?
            .map(|s| {
                (
                    features(&s.board, s.white_to_move),
                    (f64::from(s.search_cp.clamp(-limit, limit)) * s.units_per_pawn / 100.).round()
                        as i32,
                )
            })
            .collect();
        let candidate = Self(Ensemble::fit(rows, &config.pawns, |bin| {
            crate::sample::fit_endgame_score(bin, sample.units_per_pawn, sample.wdl_scale())
        }));
        let after = crate::total_error(&candidate, samples, limit)?;
        if after < before {
            *self = candidate;
        }
        Ok(crate::TrainingLoss {
            before,
            after: before.min(after),
        })
    }
    #[cfg(any(test, feature = "runtime-weights"))]
    crate::persistence::weight_io!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    #[test]
    fn a_tempo_changes_whether_the_king_can_catch_a_passer() {
        let b = board("3k4/7p/P7/8/8/8/8/K7");
        let Side { kpk_wins, race, .. } = side(&b, true, true);
        assert_eq!((kpk_wins, race), (1, 2));
        let Side { kpk_wins, race, .. } = side(&b, true, false);
        assert_eq!((kpk_wins, race), (0, 8));
    }

    #[test]
    fn color_reversal_preserves_pawn_features() {
        let white = board("7k/8/8/2P5/8/5p2/8/K7");
        let black = board("k7/8/5P2/8/2p5/8/8/7K");
        assert_eq!(features(&white, true), features(&black, false));
    }

    #[test]
    fn blocked_passers_cannot_race() {
        let b = board("7k/K7/P7/8/8/8/7p/8");
        let Side { passed, race, .. } = side(&b, true, true);
        assert_eq!((passed, race), (1, 8));
    }
}
