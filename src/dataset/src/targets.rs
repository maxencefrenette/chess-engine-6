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
    pub fn from_args(task: Task) -> Result<Option<Self>> {
        let mut available: Vec<_> = EvaluatorId::trainable().collect();
        if matches!(task, Task::Benchmark) {
            available.extend([EvaluatorId::Draw, EvaluatorId::Kpk]);
        }
        let mut selected = Vec::new();
        for name in std::env::args().skip(1) {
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

    pub(super) fn matches(&self, id: EvaluatorId) -> bool {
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
    use EvaluatorId::*;
    let (lo, hi) = id.piece_range();
    let family = |label: &'static str| col("family").eq(lit(label));
    // The zero-padded otherNN-NN labels sort in piece-count order.
    let other = || {
        col("family")
            .gt_eq(lit(super::other_family(lo)))
            .and(col("family").lt_eq(lit(super::other_family(hi))))
    };
    let files = match id {
        Pawns | Kpk => family("pawns"),
        Rooks(_) => family("rvr"),
        BvbSame | BvbOpposite => family("bvb"),
        Bvn => family("bvn"),
        Nvn => family("nvn"),
        Opening(_) => other(),
        Middlegame(_) | Endgame(_) if (9..=20).contains(&lo) => other().or(family("qvq")),
        Middlegame(_) => other(),
        Endgame(_) => other()
            .or(family("qvq"))
            .or(family("bvb"))
            .or(family("nvn"))
            .or(family("bvn"))
            .or(family("rvr")),
        Draw => other().or(family("pawns")).or(family("bvb")),
    };
    files
        .and(col("piece_count").gt_eq(lit(lo as i32)))
        .and(col("piece_count").lt_eq(lit(hi as i32)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::*;

    #[test]
    fn phases_select_only_their_own_weight_files() {
        let available: Vec<_> = EvaluatorId::trainable().collect();
        let endgames = Targets::resolve("endgame", &available).unwrap();
        assert!(endgames.contains(&EvaluatorId::Rooks(0)));
        assert!(endgames.contains(&EvaluatorId::Endgame(0)));
        assert!(!endgames.contains(&EvaluatorId::Middlegame(0)));
        assert_eq!(
            Targets::resolve("endgame/rooks-1p", &available).unwrap(),
            [EvaluatorId::Rooks(0)]
        );
        assert_eq!(
            Targets::resolve("endgame/rooks", &available).unwrap(),
            (0..8).map(EvaluatorId::Rooks).collect::<Vec<_>>()
        );
        assert!(Targets::resolve("endgame/rook", &available).is_err());
        assert!(Targets::resolve("end", &available).is_err());
    }

    #[test]
    fn shared_partition_still_selects_exact_evaluator() {
        let targets = Targets(vec![EvaluatorId::BvbSame]);
        assert!(targets.matches(EvaluatorId::BvbSame));
        assert!(!targets.matches(EvaluatorId::BvbOpposite));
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
    fn mixed_selection_retains_pawnless_endgames_and_openings() {
        let targets = Targets(vec![EvaluatorId::Endgame(27), EvaluatorId::Opening(0)]);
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
