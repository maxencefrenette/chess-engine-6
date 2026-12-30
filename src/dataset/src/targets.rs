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
    pub fn select(task: Task, names: Vec<String>, list: bool) -> Result<Option<Self>> {
        let mut available: Vec<_> = EvaluatorId::trainable().collect();
        if matches!(task, Task::Benchmark) {
            available.extend(EvaluatorId::FIXED);
        }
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
                if name.starts_with('K') {
                    return id.name().rsplit('/').next() == Some(name);
                }
                // Phase and family names still select all their subdivisions.
                id.name()
                    .strip_prefix(name)
                    .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(['/', '-']))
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

    pub(super) fn predicate(&self) -> Expr {
        self.0
            .iter()
            .copied()
            .map(candidate)
            .reduce(Expr::or)
            .unwrap_or_else(|| lit(true))
    }
}

// Only prune impossible partitions. The orchestrator decides which rows belong
// to each evaluator, including pawnless endings in the dedicated families.
fn candidate(id: EvaluatorId) -> Expr {
    use chess_eval::MaterialFamily::*;
    let (lo, hi) = id.piece_range();
    let family = |label: &'static str| col("family").eq(lit(label));
    // The zero-padded otherNN-NN labels sort in piece-count order.
    let other = || {
        col("family")
            .gt_eq(lit(super::other_family(lo)))
            .and(col("family").lt_eq(lit(super::other_family(hi))))
    };
    let files = id
        .families()
        .iter()
        .map(|kind| match kind {
            Pawns => family("pawns"),
            Rooks => family("rvr"),
            Bishops => family("bvb"),
            BishopKnight => family("bvn"),
            Knights => family("nvn"),
            Queens => family("qvq"),
            Other => other(),
        })
        .reduce(Expr::or)
        .expect("every evaluator has a material family");
    // Dedicated Hive families already imply the material key. Mixed files
    // are sorted by material, so equality can skip entire row groups.
    let files = if id.families() == [Other]
        && let Some(key) = material_key(id)
    {
        files.and(col("material").eq(lit(i64::from(key))))
    } else {
        files
    };
    files
        .and(col("piece_count").gt_eq(lit(lo as i32)))
        .and(col("piece_count").lt_eq(lit(hi as i32)))
}

// The Syzygy label gives QRBN counts, independently of color and pawns.
fn material_key(id: EvaluatorId) -> Option<u32> {
    fn side(label: &str) -> Option<u32> {
        let mut key = 0;
        for piece in label.strip_prefix('K')?.bytes() {
            key += match piece {
                b'Q' => 0x1000,
                b'R' => 0x100,
                b'B' => 0x10,
                b'N' => 1,
                b'P' => 0,
                _ => return None,
            };
        }
        Some(key)
    }
    let (left, right) = id.name().rsplit('/').next()?.split_once('v')?;
    let (a, b) = (side(left)?, side(right)?);
    Some(super::material_key(a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_eval::{
        EvaluatorId::{General, Queenless},
        GeneralId::*,
        QueenlessId::*,
    };
    use polars::prelude::*;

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
        assert!(endgames.contains(&Queenless(KRPvKR)));
        assert!(endgames.contains(&Queenless(End9To10CloseQueenless)));
        assert!(!endgames.contains(&General(Mid17To18CloseTwoQueens)));
        assert_eq!(
            Targets::resolve("endgame/rooks/KRPvKR", &available).unwrap(),
            [Queenless(KRPvKR)]
        );
        assert_eq!(
            Targets::resolve("KRPvKR", &available).unwrap(),
            [Queenless(KRPvKR)]
        );
        let rooks = Targets::resolve("endgame/rooks", &available).unwrap();
        assert!(rooks.contains(&Queenless(Rooks8PlusP)));
        assert!(rooks.contains(&Queenless(KRPPvKRP)));
        assert!(
            rooks
                .iter()
                .all(|id| id.families() == [chess_eval::MaterialFamily::Rooks])
        );
        assert!(Targets::resolve("endgame/rook", &available).is_err());
        assert!(Targets::resolve("end", &available).is_err());
    }

    #[test]
    fn material_keys_ignore_pawns_and_side_order() {
        assert_eq!(material_key(Queenless(KRNPPvKRBP)), Some(0x0110_0101));
        assert_eq!(material_key(Queenless(KRBPPvKRNP)), Some(0x0110_0101));
        assert_eq!(material_key(EvaluatorId::KRvKN), Some(0x0100_0001));
        assert_eq!(material_key(General(OpeningEqualPawns)), None);
    }

    #[test]
    fn exact_endgames_select_their_material_partition_and_piece_count() {
        let rows = df!("family"=>["rvr","rvr","qvq","qvq","other09-10","bvb","other09-10"],
                       "material"=>[0i64,0,0,0,0x0110_0110,0,0x0110_0101],
                       "piece_count"=>[7,8,5,7,10,10,10])
        .unwrap();
        for id in [Queenless(KRPPvKRP), General(KQPvKQ), Queenless(KRBPPvKRBPP)] {
            let selected = rows.clone().lazy().filter(candidate(id)).collect().unwrap();
            assert_eq!(selected.height(), 1);
        }
    }

    #[test]
    fn shared_partition_still_selects_exact_evaluator() {
        let targets = Targets(vec![Queenless(BishopsSame)]);
        assert!(targets.matches(Queenless(BishopsSame)));
        assert!(!targets.matches(Queenless(BishopsOpposite)));
        let rows = df!("family"=>["bvb","bvb","bvn"],"piece_count"=>[4,5,5]).unwrap();
        let selected = rows.lazy().filter(targets.predicate()).collect().unwrap();
        assert_eq!(selected.height(), 1);
        assert_eq!(
            selected
                .column("piece_count")
                .unwrap()
                .i32()
                .unwrap()
                .get(0),
            Some(5)
        );
    }

    #[test]
    fn exact_evaluators_keep_their_candidate_partitions() {
        let rows =
            df!("family"=>["pawns","pawns","other02-08","bvb","rvr"],"piece_count"=>[2,3,3,4,4])
                .unwrap();
        for (id, count) in [(EvaluatorId::Draw, 4), (EvaluatorId::KPvK, 1)] {
            let selected = rows.clone().lazy().filter(candidate(id)).collect().unwrap();
            assert_eq!(selected.height(), count);
        }
    }

    #[test]
    fn queen_only_partitions_require_compatible_material_and_piece_count() {
        let rows = df!("family"=>["qvq","other09-10","qvq"],"piece_count"=>[10,10,12]).unwrap();
        for (id, count) in [
            (Queenless(End9To10CloseQueenless), 1),
            (General(End9To10CloseQueens), 2),
        ] {
            let selected = rows.clone().lazy().filter(candidate(id)).collect().unwrap();
            assert_eq!(selected.height(), count);
        }
    }

    #[test]
    fn mixed_selection_retains_pawnless_endgames_and_openings() {
        let targets = Targets(vec![General(Equal0P), General(OpeningEqualPawns)]);
        let rows =
            df!("family"=>["rvr","other31-32","other13-14","pawns"],"piece_count"=>[4,32,14,3])
                .unwrap();
        let selected = rows.lazy().filter(targets.predicate()).collect().unwrap();
        assert_eq!(
            selected
                .column("piece_count")
                .unwrap()
                .i32()
                .unwrap()
                .cont_slice()
                .unwrap(),
            &[4, 32]
        );
    }
}
