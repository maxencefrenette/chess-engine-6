//! King and pawn endings. Each shallow tree uses one threshold per level,
//! so evaluation packs the comparisons directly into a leaf index.
use crate::{
    EvalBoard, Evaluator,
    bitboard::{orient, passed_pawns, pawn_attacks},
    kpk::KPK,
};
use shakmaty::{Bitboard, Square, attacks};

#[cfg(feature = "training")]
mod train;

// PKT1 stores feature indices. Changing the order requires retraining.
const SIDE: usize = 34;
const N: usize = SIDE * 3 + 2;
type Features = [i8; N];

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

fn side(b: &EvalBoard, white: bool, turn: bool) -> [i8; SIDE] {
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
    [
        n(pawns),
        n(passed),
        wins,
        race,
        advance,
        best,
        nearest,
        attack,
        proximity,
        n(zone & loose),
        n(support & loose),
        n(enemy & support),
        n(pawns & support),
        n(passed & (support | adjacent)),
        n(pawns & adjacent),
        n(zone & pawns),
        n(safe_push),
        n(safe_push & (passed << 8)),
        n(safe_push >> 56),
        n(zone & !(us | danger | guard)),
        king.rank().to_u32() as i8,
        n(pawns & 0x8181_8181_8181_8181),
        n(pawns & (enemy >> 8)),
        weak,
        space,
        escort,
        caught,
        fastest,
        furthest,
        best_push,
        n((support | zone) & loose),
        n(passed & support),
        n(passed & zone),
        n(pawn_attacks(safe_push, true) & loose),
    ]
}

fn features(b: &EvalBoard, white: bool) -> Features {
    let a = side(b, white, true);
    let d = side(b, !white, false);
    let mut x = [0; N];
    x[..SIDE].copy_from_slice(&a);
    x[SIDE..2 * SIDE].copy_from_slice(&d);
    for i in 0..SIDE {
        x[2 * SIDE + i] = a[i] - d[i];
    }
    const COUNT: usize = 0;
    const LOOSE_TO_KING: usize = 9;
    const LOOSE_TO_PAWN: usize = 10;
    x[N - 2] = a[COUNT] + d[COUNT];
    let capture = (a[LOOSE_TO_KING] + a[LOOSE_TO_PAWN]).min(1);
    x[N - 1] = a[COUNT] - d[COUNT] + capture;
    x
}

const DEPTH: usize = 8;
const LEAVES: usize = 1 << DEPTH;
const TREES: usize = 64;
const BINS: usize = 32;

fn score_bin(score: i32) -> usize {
    ((score.unsigned_abs() / 32) as usize).min(BINS - 1)
}

#[derive(Clone, Copy)]
struct Tree {
    splits: [(u8, i8); DEPTH],
    values: [i16; LEAVES],
}
impl Tree {
    fn leaf(&self, x: &Features) -> usize {
        let mut index = 0;
        for (feature, cut) in self.splits {
            index = index * 2 + usize::from(x[feature as usize] > cut);
        }
        index
    }
}

#[derive(Clone)]
pub(super) struct Pawns {
    trees: Box<[Tree]>,
    curve: [i16; BINS],
}

impl Pawns {
    pub(super) fn decode(bytes: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            bytes.starts_with(b"PKT1")
                && bytes.len() == 4 + BINS * 2 + TREES * (DEPTH + LEAVES) * 2,
            "invalid pawn weights"
        );
        let mut words = bytes[4..].as_chunks::<2>().0.iter().copied();
        let curve = std::array::from_fn(|_| i16::from_le_bytes(words.next().unwrap()));
        let mut trees = Vec::with_capacity(TREES);
        for _ in 0..TREES {
            let splits = std::array::from_fn(|_| {
                let [i, t] = words.next().unwrap();
                (i, t as i8)
            });
            anyhow::ensure!(
                splits.iter().all(|&(i, _)| (i as usize) < N),
                "invalid pawn feature"
            );
            let values = std::array::from_fn(|_| i16::from_le_bytes(words.next().unwrap()));
            trees.push(Tree { splits, values });
        }
        Ok(Self {
            trees: trees.into_boxed_slice(),
            curve,
        })
    }

    #[cfg(any(test, feature = "training"))]
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut bytes = b"PKT1".to_vec();
        bytes.extend(self.curve.iter().flat_map(|v| v.to_le_bytes()));
        for tree in &self.trees {
            bytes.extend(tree.splits.iter().flat_map(|&(f, t)| [f, t as u8]));
            bytes.extend(tree.values.iter().flat_map(|v| v.to_le_bytes()));
        }
        bytes
    }
}

impl Evaluator for Pawns {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let x = features(b, white);
        let score: i32 = self
            .trees
            .iter()
            .map(|tree| i32::from(tree.values[tree.leaf(&x)]))
            .sum();
        score.signum() * i32::from(self.curve[score_bin(score)])
    }
    #[cfg(feature = "training")]
    fn train(
        &mut self,
        samples: &[crate::Sample],
        limit: i32,
    ) -> anyhow::Result<crate::TrainingLoss> {
        Ok(self.fit(samples, limit))
    }
    #[cfg(feature = "training")]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        *self = Self::decode(&std::fs::read(path)?)?;
        Ok(())
    }
    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let temp = path.with_extension("bin.tmp");
        std::fs::write(&temp, self.encode())?;
        std::fs::rename(temp, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    #[test]
    fn a_tempo_changes_whether_the_king_can_catch_a_passer() {
        let b = board("3k4/7p/P7/8/8/8/8/K7");
        let [_, _, wins, race, ..] = side(&b, true, true);
        assert_eq!((wins, race), (1, 2));
        let [_, _, wins, race, ..] = side(&b, true, false);
        assert_eq!((wins, race), (0, 8));
    }

    #[test]
    fn blocked_passers_cannot_race() {
        let b = board("7k/K7/P7/8/8/8/7p/8");
        let [_, passed, _, race, ..] = side(&b, true, true);
        assert_eq!((passed, race), (1, 8));
    }

    #[test]
    fn rejects_invalid_tree_indices_and_truncated_weights() {
        let mut bytes = crate::chess_init().pawns[0].encode();
        assert!(Pawns::decode(&bytes[4..]).is_err());
        bytes[4 + 2 * BINS] = N as u8;
        assert!(Pawns::decode(&bytes).is_err());
    }
}
