use anyhow::{Result, ensure};
use chess_eval::EvaluatorId;
use polars::prelude::{Expr, col, lit};

pub enum Task {
    Train,
    Benchmark,
}

#[derive(Default)]
pub struct Targets(Vec<EvaluatorId>);

impl Targets {
    pub(super) fn from_batch(ids: &[EvaluatorId]) -> Self {
        Self(ids.to_vec())
    }

    pub fn exact(ids: Vec<EvaluatorId>) -> Self {
        assert!(!ids.is_empty());
        Self(ids)
    }

    pub fn select(task: Task, names: Vec<String>, list: bool) -> Result<Option<Self>> {
        let available: Vec<_> = match task {
            Task::Train => EvaluatorId::trainable().collect(),
            Task::Benchmark => EvaluatorId::all().collect(),
        };
        if list {
            for id in available {
                println!("{}", id.name());
            }
            return Ok(None);
        }
        let mut selected = Vec::new();
        for name in names {
            for id in Self::resolve(&name, &available)? {
                if !selected.contains(&id) {
                    selected.push(id);
                }
            }
        }
        if !selected.is_empty() {
            println!(
                "Evaluators: {}",
                selected
                    .iter()
                    .map(|id| id.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        Ok(Some(Self(selected)))
    }

    pub fn source(name: &str) -> Result<EvaluatorId> {
        let ids = Self::resolve(name, &EvaluatorId::trainable().collect::<Vec<_>>())?;
        ensure!(
            ids.len() == 1,
            "expected a single source evaluator, got '{name}'"
        );
        Ok(ids[0])
    }

    fn resolve(name: &str, available: &[EvaluatorId]) -> Result<Vec<EvaluatorId>> {
        if let Some(&id) = available.iter().find(|id| id.name() == name) {
            return Ok(vec![id]);
        }
        let family = name.strip_suffix('*').filter(|s| s.ends_with(['/', '-']));
        let matches: Vec<_> = available
            .iter()
            .copied()
            .filter(|id| {
                use EvaluatorId::{KRvKB, KRvKN, SinglePawn};
                if let Some(prefix) = family {
                    return id.name().starts_with(prefix);
                }
                match name {
                    "activity" => id.is_activity(),
                    "trees" => matches!(id, SinglePawn(_)),
                    "rook-minor" => matches!(id, KRvKB | KRvKN),
                    _ if name.starts_with('K') => id.name().rsplit('/').next() == Some(name),
                    // Bare phase and directory names remain convenient selectors.
                    _ => id
                        .name()
                        .strip_prefix(name)
                        .is_some_and(|suffix| suffix.starts_with(['/', '-'])),
                }
            })
            .collect();
        ensure!(
            !matches.is_empty(),
            "Unknown evaluator or phase '{name}'. Use --list to see available evaluators"
        );
        Ok(matches)
    }

    pub fn matches(&self, id: EvaluatorId) -> bool {
        self.0.is_empty() || self.0.contains(&id)
    }

    /// None skips the file entirely. An unrestricted route only disables
    /// material filtering for the piece counts it can actually handle.
    pub(super) fn partition_filter(&self, pieces: u32) -> Option<Expr> {
        let routes = self
            .0
            .iter()
            .copied()
            .filter(|id| {
                let (lo, hi) = id.piece_range();
                (lo..=hi).contains(&pieces)
            })
            .collect::<Vec<_>>();
        (self.0.is_empty() || !routes.is_empty()).then(|| Self(routes).material_predicate())
    }

    fn material_predicate(&self) -> Expr {
        selected_material(&self.0)
            .iter()
            .map(|&key| col("material").eq(lit(i64::from(key))))
            .reduce(Expr::or)
            .unwrap_or_else(|| lit(true))
    }
}

// Both readers can reject unrelated material before building samples.
// An empty selection or any unrestricted route needs every material class.
fn selected_material(ids: &[EvaluatorId]) -> Vec<u32> {
    let mut keys = Vec::new();
    for id in ids {
        let class = id.material_keys();
        if class.is_empty() {
            return Vec::new();
        }
        keys.extend_from_slice(class);
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_eval::{ActivityId::*, EvaluatorId::Activity};
    use polars::prelude::*;

    #[test]
    fn training_recipes_cover_each_model_once() {
        let available: Vec<_> = EvaluatorId::all().collect();
        let recipes = ["activity", "trees", "rook-minor"]
            .map(|name| Targets::resolve(name, &available).unwrap());
        for id in available {
            let count = recipes.iter().filter(|ids| ids.contains(&id)).count();
            assert_eq!(
                count,
                usize::from(EvaluatorId::trainable().any(|trainable| trainable == id)),
                "{}",
                id.name()
            );
        }
    }

    #[test]
    fn exact_names_select_one_evaluator_and_wildcards_select_children() {
        let available: Vec<_> = EvaluatorId::trainable().collect();
        let family = Targets::resolve("endgame/bvn/*", &available).unwrap();
        assert!(family.contains(&Activity(BishopKnightFew)));
        assert!(family.contains(&Activity(BishopKnight)));
        for id in family {
            assert_eq!(Targets::resolve(id.name(), &available).unwrap(), [id]);
            assert_eq!(Targets::source(id.name()).unwrap(), id);
        }
        let openings = Targets::resolve("openings/26-32-*", &available).unwrap();
        assert!(openings.len() > 1);
        assert!(openings.iter().all(|id| id.name().starts_with("openings/")));
        assert!(Targets::source("endgame/bvn").is_err());
    }

    #[test]
    fn phases_select_only_their_own_weight_files() {
        let available: Vec<_> = EvaluatorId::trainable().collect();
        let endgames = Targets::resolve("endgame", &available).unwrap();
        assert!(endgames.contains(&Activity(KRPvKR)));
        assert!(endgames.contains(&Activity(EndQueenless)));
        assert!(!endgames.contains(&Activity(MiddleQueensClose)));
        assert_eq!(
            Targets::resolve("endgame/rooks/KRPvKR", &available).unwrap(),
            [Activity(KRPvKR)]
        );
        assert_eq!(
            Targets::resolve("KRPvKR", &available).unwrap(),
            [Activity(KRPvKR)]
        );
        let rooks = Targets::resolve("endgame/rooks/*", &available).unwrap();
        assert!(rooks.contains(&Activity(Rooks)));
        assert!(rooks.contains(&Activity(KRPPvKRP)));
        assert!(rooks.iter().all(|id| id.material_keys() == [0x0100_0100]));
        assert!(Targets::resolve("endgame/roo", &available).is_err());
        assert!(Targets::resolve("end", &available).is_err());
    }

    #[test]
    fn endgames_select_material_and_piece_count() {
        let rows =
            df!("material"=>[0x0100_0100i64,0x0100_0100,0x1000_1000,0x0110_0110,0x0110_0101],
                   "piece_count"=>[7i64,8,5,10,10])
            .unwrap();
        for (id, expected) in [
            (Activity(KRPPvKRP), 1),
            (Activity(KRPPvKRPP), 1),
            (Activity(Rooks), 0),
            (Activity(QueensFew), 1),
            (Activity(RookAndMinor), 2),
        ] {
            let (lo, hi) = id.piece_range();
            let selected = rows
                .clone()
                .lazy()
                .filter(
                    Targets(vec![id])
                        .material_predicate()
                        .and(col("piece_count").gt_eq(lit(lo as i64)))
                        .and(col("piece_count").lt_eq(lit(hi as i64))),
                )
                .collect()
                .unwrap();
            assert_eq!(selected.height(), expected);
        }
    }

    #[test]
    fn unrestricted_routes_and_minor_duels_filter_material_keys() {
        let rows =
            df!("material" => [0i64, 0x0001_0001, 0x0010_0001, 0x0010_0010, 0x0100_0100]).unwrap();
        for (id, expected) in [
            (EvaluatorId::Draw, 5),
            (Activity(SmallQueens), 5),
            (EvaluatorId::MinorDuel, 3),
        ] {
            let filter = Targets(vec![id]).material_predicate();
            assert_eq!(
                rows.clone()
                    .lazy()
                    .filter(filter)
                    .collect()
                    .unwrap()
                    .height(),
                expected
            );
        }
    }

    #[test]
    fn material_filter_uses_the_union_until_a_route_is_unrestricted() {
        let mut ids = vec![Activity(KRPPvKRP), Activity(QueensFew), Activity(KRPvKR)];
        assert_eq!(selected_material(&ids), [0x0100_0100, 0x1000_1000]);
        ids.push(Activity(OpeningEqual));
        assert!(selected_material(&ids).is_empty());
    }

    #[test]
    fn partition_filters_never_exclude_a_routed_position() {
        // Combine subsets of the starting pieces with every pair of pawn counts.
        // A too-narrow predicate would silently drop training and validation rows.
        for back in 0..=u16::MAX {
            if back & 0x1010 != 0x1010 {
                continue; // both kings
            }
            let pieces = u64::from(back & 255) | (u64::from(back >> 8) << 56);
            let role = |mask: u64| pieces & (mask | mask << 56);
            for a in 0..=8 {
                for b in 0..=8 {
                    let pawns = ((1u64 << a) - 1) << 8 | ((1u64 << b) - 1) << 48;
                    let board = chess_eval::EvalBoard {
                        white: (pieces | pawns) & 0xffff,
                        black: (pieces | pawns) & (0xffff << 48),
                        pawns,
                        knights: role(0x42),
                        bishops: role(0x24),
                        rooks: role(0x81),
                        queens: role(0x08),
                        kings: role(0x10),
                    };
                    let id = board.evaluator_id();
                    let (lo, hi) = id.piece_range();
                    let count = (pieces | pawns).count_ones();
                    assert!((lo..=hi).contains(&count), "{id:?}, {count}");
                    let keys = id.material_keys();
                    if !keys.is_empty() {
                        let material = crate::Position {
                            board,
                            white_to_move: true,
                            score: 0,
                        }
                        .material();
                        assert!(keys.contains(&material), "{id:?}, {material:#x}");
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_selection_keeps_disjoint_piece_ranges() {
        let targets = Targets(vec![Activity(KRPPvKRP), Activity(OpeningEqual)]);
        assert!(targets.partition_filter(7).is_some());
        assert!(targets.partition_filter(15).is_none());
        assert!(targets.partition_filter(32).is_some());
    }
}
