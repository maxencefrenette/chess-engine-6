use anyhow::{Context, Result, ensure};
use chess_calibration::Calibration;
use chess_dataset::{
    Config, Mae, Targets, Task,
    parquet::{self, EVALUATORS},
};
use chess_eval::{EvalBoard, EvalState, chess_evaluate};
use clap::Parser;
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, hint::black_box, path::PathBuf, time::Instant};

const BASELINE: &str = "results/benchmark/baseline.toml";

#[derive(Serialize, Deserialize)]
struct Baseline {
    parquet: PathBuf,
    sequences: usize,
    #[serde(default)]
    offset: usize,
    trace_blake3: Option<String>,
    limit_cp: i32,
    validation_positions: usize,
    mae_cp: f64,
    eval_ns: f64,
    provenance: Option<Provenance>, // Older baselines only stored metrics.
}

#[derive(Serialize, Deserialize)]
struct Provenance {
    commit: Option<String>,
    created_utc: String,
    weights: PathBuf,
    weights_blake3: String,
}

impl Provenance {
    fn capture(weights: PathBuf, files: BTreeMap<&str, blake3::Hash>) -> Self {
        // Stable across paths and registry reorderings.
        let mut hash = blake3::Hasher::new();
        for (name, digest) in files {
            hash.update(name.as_bytes());
            hash.update(&[0]);
            hash.update(digest.as_bytes());
        }
        let commit = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned());
        Self {
            commit,
            created_utc: chrono::DateTime::<chrono::Utc>::from(std::time::SystemTime::now())
                .to_rfc3339(),
            weights,
            weights_blake3: hash.finalize().to_hex().to_string(),
        }
    }
}

impl Baseline {
    fn changes(&self, old: &Self) -> Result<(f64, f64)> {
        ensure!(
            self.parquet == old.parquet
                && self.offset == old.offset
                && self.trace_blake3 == old.trace_blake3
                && self.sequences == old.sequences
                && self.limit_cp == old.limit_cp
                && self.validation_positions == old.validation_positions,
            "baseline uses a different validation sample, latency trace or MAE limit"
        );
        Ok((self.mae_cp - old.mae_cp, self.eval_ns - old.eval_ns))
    }
}

// Time the production entry point, including routing, outside the Parquet scan.
// Repeat small selections so clock reads don't dominate the measurement.
fn latency(state: &EvalState, positions: &[(EvalBoard, bool)], fast: bool) -> f64 {
    let repeats = 10_000usize.div_ceil(positions.len());
    let mut times = vec![0.; if fast { 1 } else { 5 }];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..repeats {
            for (board, white) in positions {
                black_box(chess_evaluate(state, black_box(board), *white));
            }
        }
        *time = start.elapsed().as_nanos() as f64 / (repeats * positions.len()) as f64;
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

// Reduce each batch before reading the next. Only the breakdown needs
// individual validation errors. Timed boards stay in scan order.
#[derive(Default)]
struct Scores {
    training: Mae,
    validation: Mae,
    errors: DataFrame,
    boards: Vec<(EvalBoard, bool)>,
}

impl Scores {
    fn collect(
        config: &Config,
        targets: &Targets,
        state: &EvalState,
        trace: bool,
        breakdown: bool,
    ) -> Result<Self> {
        let mut scores = Self::default();
        config.for_each_batch(targets, |frame| {
            let ids = frame.column("evaluator")?.u32()?;
            let mask = frame.column("validation")?.bool()?;
            let positions = parquet::positions(&frame)?;
            let errors = UInt64Chunked::from_iter_values(
                "error".into(),
                ids.no_null_iter()
                    .zip(mask.no_null_iter())
                    .zip(positions)
                    .map(|((id, valid), p)| {
                        if valid && (!trace || breakdown) {
                            scores.boards.push((p.board, p.white_to_move));
                        }
                        let model = state.evaluator(EVALUATORS[id as usize]);
                        p.sample()
                            .residual(model, config.mae.limit_cp)
                            .unsigned_abs()
                    }),
            );
            let valid = errors.filter(mask)?;
            let sum = valid.sum().unwrap_or_default();
            scores.validation.add(valid.len(), sum, None);
            scores.training.add(
                errors.len() - valid.len(),
                errors.sum().unwrap_or_default() - sum,
                None,
            );
            if breakdown {
                let names = StringChunked::from_iter_values(
                    "evaluator".into(),
                    ids.filter(mask)?
                        .no_null_iter()
                        .map(|i| EVALUATORS[i as usize].name()),
                );
                scores
                    .errors
                    .vstack_mut_owned(df!("evaluator" => names, "error" => valid)?)?;
            }
            Ok(())
        })?;
        Ok(scores)
    }
}

fn breakdown_table(errors: DataFrame) -> Result<DataFrame> {
    let total = lit(errors.height() as f64);
    Ok(errors
        .lazy()
        .with_row_index("index", None)
        .group_by([col("evaluator")])
        .agg([
            len().alias("count"),
            col("error").sum().alias("sum"),
            col("error").mean().alias("mae"),
            col("index"),
        ])
        .with_columns([
            (col("count").cast(DataType::Float64) * lit(100.0) / total.clone()).alias("share"),
            (col("sum").cast(DataType::Float64) / total).alias("contribution"),
        ])
        .sort(
            ["sum", "evaluator"],
            SortMultipleOptions::default().with_order_descending_multi([true, false]),
        )
        .collect()?)
}

fn report_breakdown(
    state: &EvalState,
    rows: DataFrame,
    boards: &[(EvalBoard, bool)],
    fast: bool,
) -> Result<()> {
    let names = rows.column("evaluator")?.str()?;
    let width = names.no_null_iter().map(str::len).max().unwrap_or(0).max(9);
    println!(
        "\nValidation by evaluator (contribution to selected MAE, latency measured separately)"
    );
    println!(
        "{:<width$} {:>9} {:>8} {:>10} {:>9} {:>15}",
        "Evaluator", "Positions", "Share", "MAE (cp)", "ns/eval", "Contribution cp"
    );
    for (i, name) in names.no_null_iter().enumerate() {
        let indices = rows.column("index")?.list()?.get_as_series(i).unwrap();
        let group: Vec<_> = indices
            .idx()?
            .no_null_iter()
            .map(|j| boards[j as usize])
            .collect();
        let count = group.len();
        let share = rows.column("share")?.f64()?.get(i).unwrap();
        let mae = rows.column("mae")?.f64()?.get(i).unwrap();
        let contribution = rows.column("contribution")?.f64()?.get(i).unwrap();
        let ns = latency(state, &group, fast);
        println!(
            "{name:<width$} {count:>9} {share:>7.3}% {mae:>10.3} {ns:>9.1} {contribution:>15.5}"
        );
    }
    Ok(())
}

#[derive(Parser)]
#[command(about = "Measure evaluation MAE and latency")]
struct Args {
    /// Number of complete sequences to read.
    #[arg(long)]
    sequences: Option<usize>,
    /// Skip this many complete sequences.
    #[arg(long)]
    offset: Option<usize>,
    /// Score validation only and time one pass.
    #[arg(long, conflicts_with = "save_baseline")]
    fast: bool,
    /// Measure latency in captured Stockfish search order.
    #[arg(long)]
    trace: bool,
    /// Replay the trace without opening Parquet.
    #[arg(long, conflicts_with_all = ["save_baseline", "breakdown", "sequences", "offset"])]
    trace_only: bool,
    /// Override selected models here, falling back to weights/ for missing files.
    #[arg(long, default_value = "weights", value_name = "DIR")]
    weights: PathBuf,
    /// Show error contributions and latency per evaluator.
    #[arg(long)]
    breakdown: bool,
    /// Replace the local baseline using all evaluators.
    #[arg(long, conflicts_with_all = ["evaluators", "list"])]
    save_baseline: bool,
    /// Print available evaluator names and exit.
    #[arg(long, conflicts_with = "evaluators")]
    list: bool,
    /// Evaluator, family or phase names. Omit to select all.
    evaluators: Vec<String>,
}

fn load_models(
    targets: &Targets,
    weights: PathBuf,
    save: bool,
) -> Result<(EvalState, Option<Provenance>)> {
    let defaults = std::path::Path::new("weights");
    ensure!(
        weights == defaults || weights.is_dir(),
        "missing weights directory {}",
        weights.display()
    );
    let mut overrides = 0;
    let mut state = EvalState::empty();
    let mut files = BTreeMap::new();
    for (id, model) in state.instances().filter(|(id, _)| targets.matches(*id)) {
        let mut path = id.weight_path(&weights);
        if weights != defaults {
            if path.try_exists()? || path.is_symlink() {
                overrides += 1;
            } else {
                path = id.weight_path(defaults);
            }
        }
        let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        model
            .load_bytes(&bytes)
            .with_context(|| format!("decoding {}", path.display()))?;
        if save {
            files.insert(id.name(), blake3::hash(&bytes));
        }
    }
    if weights != defaults {
        println!(
            "Models overridden from {1}: {0}. Remaining models use weights/",
            overrides,
            weights.display()
        );
    }
    Ok((state, save.then(|| Provenance::capture(weights, files))))
}

fn measure(state: &EvalState, positions: &[(EvalBoard, bool)], trace: bool, fast: bool) -> f64 {
    let ns = latency(state, positions, fast);
    let source = if trace { "search order" } else { "validation" };
    let passes = if fast { "1 pass" } else { "median of 5 passes" };
    println!(
        "Evaluation latency: {ns:.1} ns/eval ({source}, {} positions, {passes})",
        positions.len()
    );
    ns
}

fn main() -> Result<()> {
    let Args {
        weights,
        breakdown,
        save_baseline: save,
        list,
        evaluators,
        sequences,
        offset,
        fast,
        trace,
        trace_only,
    } = Args::parse();
    let full = evaluators.is_empty();
    let Some(targets) = Targets::select(Task::Benchmark, evaluators, list)? else {
        return Ok(());
    };
    let (state, provenance) = load_models(&targets, weights, save)?;
    let mut positions = Vec::new();
    let trace_blake3 = if trace || trace_only {
        let data = chess_benchmark::load()?;
        positions.extend(
            chess_benchmark::records(&data)?
                .filter(|(board, _)| full || targets.matches(board.evaluator_id())),
        );
        ensure!(
            !positions.is_empty(),
            "no matching evaluations in the search trace"
        );
        Some(blake3::hash(&data).to_hex().to_string())
    } else {
        None
    };
    if trace_only {
        measure(&state, &positions, true, fast);
        return Ok(());
    }
    let mut config = Config::window(offset, sequences)?;
    config.dataset.validation_only = fast;
    let limit = config.mae.limit_cp;
    let scores = Scores::collect(&config, &targets, &state, trace, breakdown)?;
    println!("MAE (±{limit} cp)");
    if !fast {
        scores.training.report("Training");
    }
    scores.validation.report("Validation");
    let validation_positions = scores.validation.count();
    let Some(mae_cp) = scores.validation.mean_cp() else {
        ensure!(!save && !full, "no validation positions to compare");
        println!("Evaluation latency: n/a");
        return Ok(());
    };
    let timed = if trace { &positions } else { &scores.boards };
    let current = Baseline {
        parquet: config.dataset.parquet,
        sequences: config.dataset.sequences,
        limit_cp: limit,
        offset: config.dataset.offset,
        trace_blake3,
        validation_positions,
        mae_cp,
        provenance,
        eval_ns: measure(&state, timed, trace, fast),
    };
    if breakdown {
        report_breakdown(
            &state,
            breakdown_table(scores.errors)?,
            &scores.boards,
            fast,
        )?;
    }
    if full && !fast {
        report_baseline(current, save)?;
    }
    Ok(())
}

fn report_baseline(current: Baseline, save: bool) -> Result<()> {
    if save {
        fs::create_dir_all("results/benchmark")?;
        fs::write(BASELINE, toml::to_string(&current)?)?;
        println!("Saved {BASELINE}");
    } else if fs::exists(BASELINE)? {
        let old = toml::from_str(&fs::read_to_string(BASELINE)?)?;
        let (cp, ns) = match current.changes(&old) {
            Ok(delta) => delta,
            Err(reason) => {
                println!("Skipping Elo estimate: {reason}");
                return Ok(());
            }
        };
        if let Some(p) = old.provenance {
            println!(
                "Baseline: {} at {}, {} ({})",
                p.commit.as_deref().unwrap_or("unknown commit"),
                p.created_utc,
                p.weights.display(),
                p.weights_blake3
            );
        }
        println!("Change vs baseline: {cp:+.3} cp, {ns:+.1} ns/eval");
        Calibration::load()?.report(cp, ns)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_tracks_file_contents_and_ignores_directory() {
        let capture = |dir: &str, contents: &[u8]| {
            Provenance::capture(
                dir.into(),
                BTreeMap::from([("endgame/KRvKB", blake3::hash(contents))]),
            )
            .weights_blake3
        };
        let original = capture("weights", b"first");
        assert_eq!(original, capture("results/copy", b"first"));
        assert_ne!(original, capture("weights", b"second"));
    }

    #[test]
    fn baseline_requires_all_evaluators() {
        assert!(Args::try_parse_from(["benchmark", "endgame", "--save-baseline"]).is_err());
        assert!(Args::try_parse_from(["benchmark", "--save-baseline", "--breakdown"]).is_ok());
    }

    #[test]
    fn contributions_sum_to_selected_mae() {
        let errors = UInt64Chunked::from_vec("error".into(), vec![40, 10, 20, 30]);
        let rows = breakdown_table(df!("evaluator" => ["a","b","b","b"],"error"=>errors).unwrap())
            .unwrap();
        assert_eq!(
            rows.column("evaluator").unwrap().str().unwrap().get(0),
            Some("b")
        );
        let indices = rows
            .column("index")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        assert_eq!(indices.idx().unwrap().cont_slice().unwrap(), &[1, 2, 3]);
        let values = |name| {
            rows.column(name)
                .unwrap()
                .f64()
                .unwrap()
                .no_null_iter()
                .collect::<Vec<_>>()
        };
        assert_eq!(values("share"), [75., 25.]);
        assert_eq!(values("mae"), [20., 40.]);
        assert_eq!(values("contribution"), [15., 10.]);
    }

    #[test]
    fn compare_matching_samples_new_minus_old() {
        let old = Baseline {
            parquet: "data/positions".into(),
            sequences: 100,
            offset: 0,
            trace_blake3: None,
            limit_cp: 300,
            validation_positions: 42,
            mae_cp: 54.,
            eval_ns: 800.,
            provenance: None,
        };
        let mut new: Baseline = toml::from_str(&toml::to_string(&old).unwrap()).unwrap();
        new.mae_cp -= 1.;
        new.eval_ns += 100.;
        assert_eq!(new.changes(&old).unwrap(), (-1., 100.));
        new.offset = 1;
        assert!(new.changes(&old).is_err());
        new.offset = 0;
        new.trace_blake3 = Some("trace".into());
        assert!(new.changes(&old).is_err());
        new.trace_blake3 = None;
        new.sequences += 1;
        assert!(new.changes(&old).is_err());
        new.sequences = old.sequences;
        new.limit_cp -= 1;
        assert!(new.changes(&old).is_err());
    }
}
