use anyhow::{Result, ensure};
use chess_eval::EvaluatorId;
use polars::prelude::{Expr, col, lit};

/// Extract a directory option before resolving positional evaluator names.
pub fn directory_arg(args: &mut Vec<String>, flag: &str) -> Result<Option<std::path::PathBuf>> {
    let Some(i) = args.iter().position(|arg| arg == flag) else {
        return Ok(None);
    };
    args.remove(i);
    ensure!(
        args.get(i)
            .is_some_and(|arg| !arg.is_empty() && !arg.starts_with('-')),
        "{flag} requires a directory"
    );
    let dir = args.remove(i);
    ensure!(!args.iter().any(|arg| arg == flag), "duplicate {flag}");
    Ok(Some(dir.into()))
}

pub enum Task {
    Train,
    Benchmark,
}

#[derive(Default)]
pub struct Targets(Vec<EvaluatorId>);

impl Targets {
    pub fn from_args(task: Task, args: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let mut available: Vec<_> = EvaluatorId::trainable().collect();
        if matches!(task, Task::Benchmark) {
            available.extend(EvaluatorId::FIXED);
        }
        let mut selected = Vec::new();
        for name in args {
            if matches!(name.as_str(), "--list" | "--help" | "-h") {
                for id in available {
                    println!("{}", id.name());
                }
                return Ok(None);
            }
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

    fn resolve(name: &str, available: &[EvaluatorId]) -> Result<Vec<EvaluatorId>> {
        let matches: Vec<_> = available
            .iter()
            .copied()
            .filter(|id| {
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
    files
        .and(col("piece_count").gt_eq(lit(lo as i32)))
        .and(col("piece_count").lt_eq(lit(hi as i32)))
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
    fn directory_flags_leave_evaluator_names_and_reject_ambiguous_paths() {
        let mut args = ["endgame", "--weights", "results/run-1"]
            .map(String::from)
            .to_vec();
        assert_eq!(
            directory_arg(&mut args, "--weights").unwrap(),
            Some("results/run-1".into())
        );
        assert_eq!(args, ["endgame"]);
        for options in [
            "--weights",
            "--weights --from old",
            "--weights one --weights two",
        ] {
            let mut args = options.split_whitespace().map(String::from).collect();
            assert!(directory_arg(&mut args, "--weights").is_err());
        }
    }

    #[test]
    fn phases_select_only_their_own_weight_files() {
        let available: Vec<_> = EvaluatorId::trainable().collect();
        let endgames = Targets::resolve("endgame", &available).unwrap();
        assert!(endgames.contains(&Queenless(Rooks1P)));
        assert!(endgames.contains(&Queenless(End9To10CloseQueenless)));
        assert!(!endgames.contains(&General(Mid17To18CloseTwoQueens)));
        assert_eq!(
            Targets::resolve("endgame/rooks-1p", &available).unwrap(),
            [Queenless(Rooks1P)]
        );
        assert_eq!(
            Targets::resolve("endgame/rooks", &available).unwrap(),
            [
                Rooks1P,
                Rooks2P,
                Rooks3P,
                Rooks4P,
                Rooks5P,
                Rooks6P,
                Rooks7P,
                Rooks8PlusP
            ]
            .map(Queenless)
        );
        assert!(Targets::resolve("endgame/rook", &available).is_err());
        assert!(Targets::resolve("end", &available).is_err());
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
        for (id, count) in [(EvaluatorId::Draw, 4), (EvaluatorId::Kpk, 1)] {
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
