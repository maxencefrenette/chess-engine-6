mod cost;
mod selection;
mod timing;
use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task};
use chess_eval::{EvalBoard, EvalState, EvaluatorId, samples};
use clap::Parser;
use cost::Costs;
use cost::Training;
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
use timing::latency;

const REPLAY: &str = "results/benchmark/replay";
const BASELINE: &str = "results/benchmark/baseline.toml";

#[derive(Serialize, Deserialize)]
struct Baseline {
    #[serde(flatten)]
    score: Score,
    provenance: Provenance,
    models: selection::Models,
}

#[derive(Serialize, Deserialize)]
struct Score {
    parquet: PathBuf,
    train_positions: usize,
    test_positions: usize,
    trace_blake3: Option<String>,
    limit_cp: i32,
    validation_positions: usize,
    wdl_nats: f64,
    costs: Costs,
}

#[derive(Serialize, Deserialize)]
struct Provenance {
    commit: Option<String>,
    created_utc: String,
    weights: PathBuf,
    weights_blake3: String,
    executable_blake3: String,
}

fn fingerprint(files: BTreeMap<&str, blake3::Hash>) -> blake3::Hash {
    // Stable across paths and registry reorderings.
    let mut hash = blake3::Hasher::new();
    for (name, digest) in files {
        hash.update(name.as_bytes());
        hash.update(&[0]);
        hash.update(digest.as_bytes());
    }
    hash.finalize()
}

impl Provenance {
    fn capture(
        weights: PathBuf,
        files: BTreeMap<&str, blake3::Hash>,
        executable_blake3: String,
    ) -> Self {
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
            weights_blake3: fingerprint(files).to_hex().to_string(),
            executable_blake3,
        }
    }
}

impl Score {
    fn change(&self, old: &Self) -> Result<f64> {
        ensure!(
            self.parquet == old.parquet
                && self.test_positions == old.test_positions
                && self.trace_blake3 == old.trace_blake3
                && self.train_positions == old.train_positions
                && self.limit_cp == old.limit_cp
                && self.validation_positions == old.validation_positions,
            "baseline uses a different validation sample, latency trace or WDL limit"
        );
        Ok(self.wdl_nats - old.wdl_nats)
    }
}

// The same reduction combines positions, scan batches and evaluator totals.
// Sum losses before dividing so uneven batches have the correct weight.
fn aggregate(data: DataFrame, keys: &[&str]) -> PolarsResult<DataFrame> {
    data.lazy()
        .group_by(keys.iter().map(|key| col(*key)).collect::<Vec<_>>())
        .agg([col("count").sum(), col("error").sum()])
        .with_column((col("error") / col("count")).alias("wdl"))
        .collect()
}

// Preserve scan order for overall latency and use offsets for per-model timing.
struct TimingPositions {
    boards: Vec<(EvalBoard, bool)>,
    indices: Vec<Vec<usize>>,
    hashes: Vec<blake3::Hasher>,
}

fn score(
    config: &Config,
    targets: &Targets,
    state: &EvalState,
    trace: bool,
    breakdown: bool,
) -> Result<(DataFrame, TimingPositions)> {
    let models: Vec<_> = EvaluatorId::all().map(|id| state.evaluator(id)).collect();
    let mut hashes = vec![blake3::Hasher::new(); models.len()];
    let mut boards = Vec::new();
    let mut indices = vec![Vec::new(); models.len()];
    let mut totals = DataFrame::empty();
    config.for_each_batch(targets, |batch| {
        let validation = batch.column("validation")?.bool()?;
        let ids = batch.column("evaluator")?.u32()?;
        let errors = Float64Chunked::from_iter_values(
            "error".into(),
            ids.no_null_iter()
                .zip(validation.no_null_iter())
                .zip(samples(&batch)?)
                .map(|((id, valid), sample)| {
                    let i = id as usize;
                    if valid {
                        hashes[i]
                            .update(bytemuck::bytes_of(&sample.board))
                            .update(&[sample.white_to_move as u8])
                            .update(&sample.search_cp.to_le_bytes());
                    }
                    if valid && (!trace || breakdown) {
                        if breakdown {
                            indices[i].push(boards.len());
                        }
                        boards.push((sample.board, sample.white_to_move));
                    }
                    sample.cross_entropy(models[i], config.wdl.limit_cp)
                }),
        );
        let mut data = batch.select(["validation", "evaluator"])?;
        data.with_column(errors.into_column())?;
        data.with_column(Column::new("count".into(), [1u64]))?;
        totals.vstack_mut_owned(aggregate(data, &["validation", "evaluator"])?)?;
        Ok(())
    })?;
    Ok((
        totals,
        TimingPositions {
            boards,
            indices,
            hashes,
        },
    ))
}

fn report(summary: &DataFrame, validation: bool) -> Result<Option<(usize, f64)>> {
    let label = if validation { "Validation" } else { "Training" };
    if summary.height() > 0
        && let Some(i) = summary
            .column("validation")?
            .bool()?
            .no_null_iter()
            .position(|v| v == validation)
    {
        let n = summary.column("count")?.u64()?.get(i).unwrap() as usize;
        let wdl = summary.column("wdl")?.f64()?.get(i).unwrap();
        println!("{label} ({n} positions): {wdl:.7} nats");
        Ok(Some((n, wdl)))
    } else {
        println!("{label} (0 positions): n/a");
        Ok(None)
    }
}

fn breakdown_table(totals: DataFrame, n: usize) -> Result<DataFrame> {
    let valid = totals.filter(totals.column("validation")?.bool()?)?;
    let mut groups = aggregate(valid, &["evaluator"])?;
    let names: Vec<_> = EvaluatorId::all().map(|id| id.name()).collect();
    let labels = StringChunked::from_iter_values(
        "name".into(),
        groups
            .column("evaluator")?
            .u32()?
            .no_null_iter()
            .map(|id| names[id as usize]),
    );
    groups.with_column(labels.into_column())?;
    Ok(groups
        .lazy()
        .with_columns([
            (col("count").cast(DataType::Float64) * lit(100.0) / lit(n as f64)).alias("share"),
            (col("error") / lit(n as f64)).alias("contribution"),
        ])
        .sort(
            ["error", "name"],
            SortMultipleOptions::default().with_order_descending_multi([true, false]),
        )
        .collect()?)
}

fn report_breakdown(
    state: &EvalState,
    rows: DataFrame,
    timing: &TimingPositions,
    fast: bool,
) -> Result<()> {
    let names = rows.column("name")?.str()?;
    let width = names.no_null_iter().map(str::len).max().unwrap_or(0).max(9);
    println!(
        "\nValidation by evaluator (contribution to selected WDL, latency measured separately)"
    );
    println!(
        "{:<width$} {:>9} {:>8} {:>10} {:>9} {:>15}",
        "Evaluator", "Positions", "Share", "WDL (nats)", "ns/eval", "Contribution"
    );
    for (i, name) in names.no_null_iter().enumerate() {
        let id = rows.column("evaluator")?.u32()?.get(i).unwrap() as usize;
        let group: Vec<_> = timing.indices[id]
            .iter()
            .map(|&j| timing.boards[j])
            .collect();
        let count = group.len();
        let share = rows.column("share")?.f64()?.get(i).unwrap();
        let wdl = rows.column("wdl")?.f64()?.get(i).unwrap();
        let contribution = rows.column("contribution")?.f64()?.get(i).unwrap();
        let ns = latency(state, &group, fast).median;
        println!(
            "{name:<width$} {count:>9} {share:>7.3}% {wdl:>10.7} {ns:>9.1} {contribution:>15.9}"
        );
    }
    Ok(())
}

#[derive(Parser)]
#[command(about = "Measure WDL cross-entropy and evaluation latency")]
struct Args {
    /// Training positions to sample before evaluator selection.
    #[arg(long)]
    train_positions: Option<usize>,
    /// Test positions to sample before evaluator selection.
    #[arg(long)]
    test_positions: Option<usize>,
    /// Score validation only and time one pass.
    #[arg(long, conflicts_with = "save_baseline")]
    fast: bool,
    /// Measure latency in captured Stockfish search order.
    #[arg(long)]
    trace: bool,
    /// Replay the trace without opening Parquet.
    #[arg(long, conflicts_with_all = ["save_baseline", "breakdown", "train_positions", "test_positions"])]
    trace_only: bool,
    /// Override selected models here, falling back to weights/ for missing files.
    #[arg(long, default_value = "weights", value_name = "DIR")]
    weights: PathBuf,
    /// Show error contributions and latency per evaluator.
    #[arg(long)]
    breakdown: bool,
    /// Select checkpoints that differ from the saved baseline. For code edits, name evaluators.
    #[arg(long,conflicts_with_all=["evaluators","list","save_baseline"])]
    changed: bool,
    /// Replace the local baseline using all evaluators.
    #[arg(long, conflicts_with_all = ["evaluators", "list"])]
    save_baseline: bool,
    /// Print available evaluator names and exit.
    #[arg(long, conflicts_with = "evaluators")]
    list: bool,
    /// Evaluator, family or phase names. Omit to select all.
    evaluators: Vec<String>,
}

struct Models {
    state: EvalState,
    sizes: Vec<usize>,
    training: Option<Training>,
    provenance: Option<Provenance>,
    files: BTreeMap<&'static str, blake3::Hash>,
}

fn weight_path(id: EvaluatorId, weights: &Path) -> Result<PathBuf> {
    let path = id.weight_path(weights);
    if weights != Path::new("weights") && !path.try_exists()? && !path.is_symlink() {
        return Ok(id.weight_path(Path::new("weights")));
    }
    Ok(path)
}

fn load_models(targets: &Targets, weights: &Path, snapshot: Option<&Path>) -> Result<Models> {
    let defaults = std::path::Path::new("weights");
    ensure!(
        weights == defaults || weights.is_dir(),
        "missing weights directory {}",
        weights.display()
    );
    let mut overrides = 0;
    let mut state = EvalState::empty();
    let mut sizes = vec![0; EvaluatorId::all().count()];
    let mut files = BTreeMap::new();
    let mut training = Training::default();
    for (id, model) in state.instances().filter(|(id, _)| targets.matches(*id)) {
        let path = weight_path(id, weights)?;
        if weights != defaults && path == id.weight_path(weights) {
            overrides += 1;
        }
        let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        model
            .load_bytes(&bytes)
            .with_context(|| format!("decoding {}", path.display()))?;
        sizes[id.index()] = bytes.len();
        training.add(chess_eval::TrainingMetadata::read(&bytes)?);
        if let Some(dir) = snapshot {
            let output = id.weight_path(&dir.join("weights"));
            fs::create_dir_all(output.parent().unwrap())?;
            fs::write(output, &bytes)?;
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
    let provenance = if let Some(dir) = snapshot {
        let exe = dir.join("benchmark");
        fs::copy(std::env::current_exe()?, &exe)?;
        let digest = blake3::hash(&fs::read(&exe)?).to_hex().to_string();
        Some(Provenance::capture(
            weights.to_owned(),
            files.clone(),
            digest,
        ))
    } else {
        None
    };
    Ok(Models {
        state,
        sizes,
        training: training.complete(),
        provenance,
        files,
    })
}

fn measure(state: &EvalState, positions: &[(EvalBoard, bool)], trace: bool, fast: bool) {
    let t = latency(state, positions, fast);
    let source = if trace { "search order" } else { "validation" };
    let info = if fast {
        "1 pass".to_string()
    } else {
        format!("median of 5 passes, MAD {:.2} ns", t.mad)
    };
    println!(
        "Evaluation latency: {:.2} ns/eval ({source}, {} positions, {info})",
        t.median,
        positions.len()
    );
}

fn main() -> Result<()> {
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--timing-worker-v1")
    {
        return timing::worker();
    }
    let mut args = Args::parse();
    let full = args.evaluators.is_empty() && !args.changed;
    let selection = if args.changed {
        selection::changed(&args.weights)?
    } else {
        Targets::select(
            Task::Benchmark,
            std::mem::take(&mut args.evaluators),
            args.list,
        )?
    };
    if let Some(targets) = selection {
        run(args, targets, full)?;
    }
    Ok(())
}

fn run(args: Args, targets: Targets, full: bool) -> Result<()> {
    let Args {
        weights,
        save_baseline: save,
        trace,
        trace_only,
        fast,
        breakdown,
        train_positions,
        test_positions,
        ..
    } = args;
    let snapshot = if save {
        fs::create_dir_all("results/benchmark")?;
        Some(tempfile::tempdir_in("results/benchmark")?)
    } else {
        None
    };
    let Models {
        state,
        sizes,
        training,
        provenance,
        files,
    } = load_models(&targets, &weights, snapshot.as_ref().map(|d| d.path()))?;
    let (positions, trace_blake3, trace_count) = if trace || trace_only {
        load_trace(&targets)?
    } else {
        (vec![], None, 0)
    };
    if trace_only {
        measure(&state, &positions, true, fast);
        return Ok(());
    }
    let mut config = Config::sample(train_positions, test_positions)?;
    config.dataset.validation_only = fast;
    let limit = config.wdl.limit_cp;
    let (totals, mut timing) = score(&config, &targets, &state, trace, breakdown)?;
    let summary = if totals.height() == 0 {
        DataFrame::empty()
    } else {
        aggregate(totals.clone(), &["validation"])?
    };
    println!("WDL cross-entropy (±{limit} cp)");
    if !fast {
        report(&summary, false)?;
    }
    let Some((validation_positions, wdl_nats)) = report(&summary, true)? else {
        ensure!(!save && !full, "no validation positions to compare");
        println!("Evaluation latency: n/a");
        return Ok(());
    };
    let timed = if trace { &positions } else { &timing.boards };
    let costs = Costs {
        weighted_mib: cost::weighted_mib(&totals, &sizes, validation_positions)?,
        evaluators: EvaluatorId::all().filter(|&id| targets.matches(id)).count(),
        training,
    };
    costs.report();
    let current = Score {
        costs,
        parquet: config.dataset.parquet,
        train_positions: config.dataset.train_positions,
        limit_cp: limit,
        test_positions: config.dataset.test_positions,
        trace_blake3,
        validation_positions,
        wdl_nats,
    };
    let selected = if save || (!full && !fast) {
        selection::summary(&targets, &totals, std::mem::take(&mut timing.hashes))?
    } else {
        BTreeMap::new()
    };
    if fast || save || !compare(&current, &weights, timed, &selected, trace_count)? {
        measure(&state, timed, trace, fast);
    }
    if let (Some(dir), Some(provenance)) = (snapshot, provenance) {
        save_baseline(current, provenance, selected, files, dir)?;
    }
    if breakdown {
        report_breakdown(
            &state,
            breakdown_table(totals, validation_positions)?,
            &timing,
            fast,
        )?;
    }
    Ok(())
}

fn save_baseline(
    score: Score,
    provenance: Provenance,
    mut models: selection::Models,
    files: BTreeMap<&str, blake3::Hash>,
    dir: tempfile::TempDir,
) -> Result<()> {
    for (name, digest) in files {
        models.get_mut(name).unwrap().weights = Some(digest.to_hex().to_string());
    }
    let baseline = Baseline {
        score,
        provenance,
        models,
    };
    let text = toml::to_string(&baseline)?;
    let previous = tempfile::tempdir_in("results/benchmark")?;
    if fs::exists(REPLAY)? {
        fs::rename(REPLAY, previous.path().join("replay"))?;
    }
    fs::rename(dir.path(), REPLAY)?;
    fs::write(BASELINE, text)?;
    println!("Saved {BASELINE} and replay files");
    Ok(())
}

type Trace = (Vec<(EvalBoard, bool)>, Option<String>, usize);
fn load_trace(targets: &Targets) -> Result<Trace> {
    let data = chess_benchmark::load()?;
    let records = chess_benchmark::records(&data)?;
    let count = records.len();
    let positions: Vec<_> = records
        .filter(|(board, _)| targets.matches(board.evaluator_id()))
        .collect();
    ensure!(
        !positions.is_empty(),
        "no matching evaluations in the search trace"
    );
    Ok((
        positions,
        Some(blake3::hash(&data).to_hex().to_string()),
        count,
    ))
}

fn compare(
    current: &Score,
    weights: &Path,
    timed: &[(EvalBoard, bool)],
    selected: &selection::Models,
    trace_count: usize,
) -> Result<bool> {
    if !fs::exists(BASELINE)? {
        return Ok(false);
    }
    let Ok(mut old) = toml::from_str::<Baseline>(&fs::read_to_string(BASELINE)?) else {
        println!("Skipping Elo estimate: incompatible baseline, use --save-baseline to refresh");
        return Ok(false);
    };
    let mut share = 1.;
    if !selected.is_empty() {
        share = current.validation_positions as f64 / old.score.validation_positions as f64;
        if let Err(reason) = old.restrict(selected) {
            println!("Skipping Elo estimate: {reason}");
            return Ok(false);
        }
    }
    let nats = match current.change(&old.score) {
        Ok(value) => value,
        Err(reason) => {
            println!("Skipping Elo estimate: {reason}");
            return Ok(false);
        }
    };
    let p = &old.provenance;
    println!(
        "Baseline: {} at {}, {} ({})",
        p.commit.as_deref().unwrap_or("unknown commit"),
        p.created_utc,
        p.weights.display(),
        p.weights_blake3
    );
    let time_share = if trace_count > 0 {
        timed.len() as f64 / trace_count as f64
    } else {
        share
    };
    if !selected.is_empty() {
        println!(
            "Projected overall impact assuming unchanged behavior elsewhere ({:.4}% validation, {:.4}% timing)",
            share * 100.,
            time_share * 100.
        );
    }
    let delta = timing::paired(weights, timed, p, selected)?;
    current.costs.compare(
        &old.score.costs,
        nats * share,
        delta.scaled(time_share),
        share,
    )?;
    Ok(true)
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
                String::new(),
            )
            .weights_blake3
        };
        let original = capture("weights", b"first");
        assert_eq!(original, capture("results/copy", b"first"));
        assert_ne!(original, capture("weights", b"second"));
    }

    #[test]
    fn baseline_requires_all_evaluators() {
        for flag in ["--save-baseline", "KRvKN", "--list"] {
            assert!(Args::try_parse_from(["benchmark", "--changed", flag]).is_err());
        }
        assert!(Args::try_parse_from(["benchmark", "endgame", "--save-baseline"]).is_err());
        assert!(Args::try_parse_from(["benchmark", "--save-baseline", "--breakdown"]).is_ok());
    }

    #[test]
    fn contributions_sum_to_selected_wdl() {
        let totals = df!(
            "validation" => [true, true, true, false], "evaluator" => [0u32, 1, 1, 0],
            "count" => [1u64,1,2,100], "error"=>[40.,10.,50.,200.]
        )
        .unwrap();
        let summary = aggregate(totals.clone(), &["validation"]).unwrap();
        assert_eq!(report(&summary, true).unwrap(), Some((4, 25.)));
        assert_eq!(report(&summary, false).unwrap(), Some((100, 2.)));
        let rows = breakdown_table(totals, 4).unwrap();
        let values = |name| {
            rows.column(name)
                .unwrap()
                .f64()
                .unwrap()
                .no_null_iter()
                .collect::<Vec<_>>()
        };
        assert_eq!(values("share"), [75., 25.]);
        assert_eq!(values("wdl"), [20., 40.]);
        assert_eq!(values("contribution"), [15., 10.]);
    }

    #[test]
    fn compare_matching_samples_new_minus_old() {
        let old = Score {
            parquet: "data/positions".into(),
            train_positions: 100,
            test_positions: 0,
            trace_blake3: None,
            limit_cp: 300,
            validation_positions: 42,
            wdl_nats: 0.75,
            costs: Costs {
                weighted_mib: 1.,
                evaluators: 5,
                training: None,
            },
        };
        let stored = toml::to_string(&old).unwrap();
        assert!(toml::from_str::<Baseline>(&stored).is_err());
        let mut new: Score = toml::from_str(&stored).unwrap();
        new.wdl_nats -= 0.125;
        assert_eq!(new.change(&old).unwrap(), -0.125);
        new.test_positions = 1;
        assert!(new.change(&old).is_err());
        new.test_positions = 0;
        new.trace_blake3 = Some("trace".into());
        assert!(new.change(&old).is_err());
        new.trace_blake3 = None;
        new.train_positions += 1;
        assert!(new.change(&old).is_err());
        new.train_positions = old.train_positions;
        new.limit_cp -= 1;
        assert!(new.change(&old).is_err());
    }
}
