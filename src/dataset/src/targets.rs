use anyhow::{Result, ensure};
use chess_eval::EvaluatorId;
use polars::prelude::{Expr, col, lit};

pub enum Task {
    Pretrain,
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
        let mut available: Vec<_> = EvaluatorId::trainable().collect();
        match task {
            Task::Pretrain => available = Self::resolve("activity", &available)?,
            Task::Train => {}
            Task::Benchmark => available.extend(EvaluatorId::FIXED),
        }
        if list {
            for id in available {
                println!("{}", id.name());
            }
            return Ok(None);
        }
        // A GPU run must be able to resume from its own output directory,
        // which contains no CPU-only checkpoints.
        if matches!(task, Task::Pretrain) && names.is_empty() {
            return Ok(Some(Self(available)));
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
        // A family can also have a trainable fallback with the same name.
        if let Some(id) = EvaluatorId::trainable().find(|id| id.name() == name) {
            return Ok(id);
        }
        let ids = Self::resolve(name, &EvaluatorId::trainable().collect::<Vec<_>>())?;
        ensure!(
            ids.len() == 1,
            "expected a single source evaluator, got '{name}'"
        );
        Ok(ids[0])
    }

    fn resolve(name: &str, available: &[EvaluatorId]) -> Result<Vec<EvaluatorId>> {
        let matches: Vec<_> = available
            .iter()
            .copied()
            .filter(|id| {
                use EvaluatorId::{General, KRvKB, KRvKN, Narrow, Queenless, SinglePawn};
                match name {
                    "activity" => matches!(id, General(_) | Queenless(_) | Narrow(_)),
                    "trees" => matches!(id, SinglePawn(_)),
                    "rook-minor" => matches!(id, KRvKB | KRvKN),
                    _ if name.starts_with('K') => id.name().rsplit('/').next() == Some(name),
                    // Phase and family names include all their subdivisions.
                    _ => id
                        .name()
                        .strip_prefix(name)
                        .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(['/', '-'])),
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
        super::selected_material(&self.0)
            .iter()
            .map(|&key| col("material").eq(lit(i64::from(key))))
            .reduce(Expr::or)
            .unwrap_or_else(|| lit(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_eval::{
        EvaluatorId::{General, Narrow, Queenless},
        GeneralId::*,
        NarrowId,
        QueenlessId::*,
    };
    use polars::prelude::*;

    #[test]
    fn pretraining_loads_only_activity_seeds_even_for_an_entire_phase() {
        let ids = EvaluatorId::trainable().collect::<Vec<_>>();
        let activity = Targets::resolve("activity", &ids).unwrap();
        let all = Targets::select(Task::Pretrain, vec![], false)
            .unwrap()
            .unwrap();
        let endings = Targets::select(Task::Pretrain, vec!["endgame".into()], false)
            .unwrap()
            .unwrap();
        for id in ids {
            assert_eq!(all.matches(id), activity.contains(&id));
            assert_eq!(
                endings.matches(id),
                activity.contains(&id) && id.name().starts_with("endgame/")
            );
        }
        assert!(Targets::select(Task::Pretrain, vec!["trees".into()], false).is_err());
    }

    #[test]
    fn training_recipes_cover_each_model_once() {
        let available: Vec<_> = EvaluatorId::all().collect();
        let recipes = ["activity", "trees", "rook-minor"]
            .map(|name| Targets::resolve(name, &available).unwrap());
        for id in available {
            let count = recipes.iter().filter(|ids| ids.contains(&id)).count();
            assert_eq!(
                count,
                usize::from(!EvaluatorId::FIXED.contains(&id)),
                "{}",
                id.name()
            );
        }
    }

    #[test]
    fn family_source_selects_the_fallback_while_targets_include_children() {
        let available: Vec<_> = EvaluatorId::trainable().collect();
        let family = Targets::resolve("endgame/bvn", &available).unwrap();
        assert!(family.contains(&Queenless(KNPvKB)));
        assert!(family.contains(&Queenless(BishopKnight)));
        assert_eq!(
            Targets::source("endgame/bvn").unwrap(),
            Queenless(BishopKnight)
        );
        assert!(Targets::source("KBPvKBP").is_err());
    }

    #[test]
    fn phases_select_only_their_own_weight_files() {
        let available: Vec<_> = EvaluatorId::trainable().collect();
        let endgames = Targets::resolve("endgame", &available).unwrap();
        assert!(endgames.contains(&Narrow(NarrowId::KRPvKR)));
        assert!(endgames.contains(&Queenless(End9To10CloseQueenless)));
        assert!(!endgames.contains(&General(Mid17To18CloseTwoQueens)));
        assert_eq!(
            Targets::resolve("endgame/rooks/KRPvKR", &available).unwrap(),
            [Narrow(NarrowId::KRPvKR)]
        );
        assert_eq!(
            Targets::resolve("KRPvKR", &available).unwrap(),
            [Narrow(NarrowId::KRPvKR)]
        );
        let rooks = Targets::resolve("endgame/rooks", &available).unwrap();
        assert!(rooks.contains(&Queenless(Rooks8PlusP)));
        assert!(rooks.contains(&Queenless(KRPPvKRP)));
        assert!(rooks.iter().all(|id| id.material_keys() == [0x0100_0100]));
        assert!(Targets::resolve("endgame/rook", &available).is_err());
        assert!(Targets::resolve("end", &available).is_err());
    }

    #[test]
    fn exact_endgames_select_material_and_piece_count() {
        let rows =
            df!("material"=>[0x0100_0100i64,0x0100_0100,0x1000_1000,0x0110_0110,0x0110_0101],
                   "piece_count"=>[7i64,8,5,10,10])
            .unwrap();
        for id in [Queenless(KRPPvKRP), General(KQPvKQ), Queenless(KRBPPvKRBPP)] {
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
            assert_eq!(selected.height(), 1);
        }
    }

    #[test]
    fn unrestricted_routes_and_minor_duels_filter_material_keys() {
        let rows =
            df!("material" => [0i64, 0x0001_0001, 0x0010_0001, 0x0010_0010, 0x0100_0100]).unwrap();
        for (id, expected) in [
            (EvaluatorId::Draw, 5),
            (General(Equal0P), 5),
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
        use crate::selected_material;
        let mut ids = vec![
            Queenless(KRPPvKRP),
            General(KQPvKQ),
            Narrow(NarrowId::KRPvKR),
        ];
        assert_eq!(selected_material(&ids), [0x0100_0100, 0x1000_1000]);
        ids.push(General(OpeningEqualPawns));
        assert!(selected_material(&ids).is_empty());
    }

    #[test]
    fn mixed_selection_keeps_disjoint_piece_ranges() {
        let targets = Targets(vec![Queenless(KRPPvKRP), General(OpeningEqualPawns)]);
        assert!(targets.partition_filter(7).is_some());
        assert!(targets.partition_filter(15).is_none());
        assert!(targets.partition_filter(32).is_some());
    }
}
