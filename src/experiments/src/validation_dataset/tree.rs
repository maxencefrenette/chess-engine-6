//! Sample calls in Rust's search, then relabel with an independent SF19
//! search. Retain the full FEN until after relabeling (castling, ep, rule 50).
use anyhow::{Context, Result, ensure};
use chess_benchmark::search;
use chess_datagen::weights_hash;
use chess_dataset::parquet::{frame, key, save};
use chess_eval::{EvalBoard, Sample, win_rate_params};
use chess_match::digest;
use polars::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shakmaty::{CastlingMode, Chess, Position, fen::Fen};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Tree {
    pub roots: usize,
    pub positions: usize,
    pub capture_ms: u32,
    pub label_ms: u32,
}

const SAMPLER: &str = "build/stockfish-samples";

impl Tree {
    pub fn generate(&self, mixed: &Path, weights: &Path) -> Result<PathBuf> {
        ensure!(
            self.roots >= 3 && self.positions >= 3 && self.label_ms > 0 && self.capture_ms > 0,
            "invalid tree sample or time budget"
        );
        let replay = mixed.join("roots.parquet");
        let settings = toml::to_string(self)?;
        let mut hash = blake3::Hasher::new();
        for text in [
            &settings,
            &digest(&replay)?,
            &digest(Path::new(SAMPLER))?,
            &weights_hash(weights)?,
            &digest(&chess_match::stockfish_path()?)?,
        ] {
            hash.update(text.as_bytes());
        }
        let id = hash.finalize();
        let dir = mixed.join(format!("tree-{}", &id.to_hex()[..16]));
        if dir.is_dir() {
            return Ok(dir);
        }
        let tmp = tempfile::tempdir_in(mixed)?;
        fs::write(tmp.path().join("profile.toml"), &settings)?;
        let games = chess_dataset::parquet::read(&replay)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(chess_match::cores()?.len())
            .build()?;
        for (train, share) in [(false, 2), (true, 1)] {
            let split = if train { "train" } else { "test" };
            let roots = roots(&games, self.roots * share / 3, train)?;
            println!(
                "Collecting {split} tree positions from {} roots",
                roots.len()
            );
            let count = self.positions * share / 3;
            let mut data = pool.install(|| self.generate_split(&roots, count, weights))?;
            println!("Saved {} {split} tree positions", data.height());
            save(&tmp.path().join(format!("{split}.parquet")), &mut data)?;
        }
        fs::rename(tmp.path(), &dir)?;
        Ok(dir)
    }

    fn generate_split(&self, roots: &[String], count: usize, weights: &Path) -> Result<DataFrame> {
        let weights = weights.canonicalize()?;
        let sampler = Path::new(SAMPLER).canonicalize()?;
        let threads = rayon::current_num_threads();
        let lines = roots
            .par_chunks(roots.len().div_ceil(threads))
            .map(|part| {
                let dir = tempfile::tempdir()?;
                let mut engine = Command::new(&sampler);
                engine.env("CHESS_EVAL_WEIGHTS", &weights);
                search::analyze(
                    engine,
                    dir.path(),
                    part.iter().map(String::as_str),
                    self.capture_ms,
                    false,
                )?;
                Ok(fs::read_to_string(dir.path().join("samples.fen"))?)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut candidates: Vec<_> = lines.iter().flat_map(|s| s.lines()).collect();
        fastrand::Rng::with_seed(916).shuffle(&mut candidates);
        let mut seen = HashSet::new();
        let mut fens = Vec::new();
        for fen in candidates {
            let pos = fen
                .parse::<Fen>()?
                .into_position::<Chess>(CastlingMode::Standard)?;
            if pos.is_check() || pos.is_game_over() {
                continue;
            }
            let board = EvalBoard::from(pos.board());
            let sample = Sample {
                board,
                white_to_move: pos.turn().is_white(),
                search_cp: 0,
                units_per_pawn: win_rate_params(&board).0,
            };
            if seen.insert(key(&sample)) {
                fens.push((format!("fen {fen}"), sample));
                if fens.len() == count {
                    break;
                }
            }
        }
        ensure!(
            fens.len() == count,
            "sampled only {} unique tree positions, increase capture_ms",
            fens.len()
        );
        let teacher = chess_match::stockfish_path()?;
        let rows = fens
            .par_chunks(count.div_ceil(threads))
            .map(|chunk| {
                let scores = search::analyze(
                    Command::new(&teacher),
                    Path::new("."),
                    chunk.iter().map(|p| p.0.as_str()),
                    self.label_ms,
                    true,
                )?;
                let mut rows = Vec::new();
                for ((_, sample), score) in chunk.iter().zip(scores) {
                    let info = score.info;
                    if info.contains("bound") {
                        continue;
                    }
                    let Some(cp) = field(&info, " score cp ") else {
                        continue;
                    };
                    let nodes = field(&info, " nodes ")
                        .context("no nodes")?
                        .parse::<u64>()?;
                    let white = score.white_cp.context("missing static evaluation")?;
                    let static_cp = if sample.white_to_move { white } else { -white };
                    rows.push((
                        Sample {
                            search_cp: cp.parse()?,
                            ..*sample
                        },
                        static_cp,
                        nodes,
                    ));
                }
                Ok(rows)
            })
            .collect::<Result<Vec<_>>>()?;
        let rows: Vec<_> = rows.into_iter().flatten().collect();
        ensure!(!rows.is_empty(), "no finite tree labels");
        let mut data = frame(rows.iter().map(|r| r.0))?;
        data.with_column(Column::new(
            "static_cp".into(),
            rows.iter().map(|r| r.1).collect::<Vec<_>>(),
        ))?;
        data.with_column(Column::new(
            "nodes".into(),
            rows.iter().map(|r| r.2).collect::<Vec<_>>(),
        ))?;
        Ok(data)
    }
}

fn field<'a>(line: &'a str, marker: &str) -> Option<&'a str> {
    line.split_once(marker)?.1.split_whitespace().next()
}

// A systematic sample proportional to search work, disjoint by opening.
fn roots(data: &DataFrame, count: usize, train: bool) -> Result<Vec<String>> {
    let rounds = data.column("round")?.u64()?;
    let nodes = data.column("nodes")?.u64()?;
    let fens = data.column("fen")?.str()?;
    let mut entries = Vec::new();
    let mut total = 0;
    for ((round, n), fen) in rounds
        .no_null_iter()
        .zip(nodes.no_null_iter())
        .zip(fens.no_null_iter())
    {
        if round.is_multiple_of(3) == train {
            total += n;
            entries.push((total, fen));
        }
    }
    ensure!(count > 0 && total > 0, "no sampling roots");
    Ok((0..count)
        .map(|i| {
            let n = (2 * i + 1) as u64 * total / (2 * count) as u64;
            let index = entries.partition_point(|p| p.0 <= n);
            format!("fen {}", entries[index].1)
        })
        .collect())
}

#[test]
fn replay_roots_follow_search_work_and_keep_rounds_together() -> Result<()> {
    let games = df!(
        "round" => [1u64, 1, 3],
        "nodes" => [100u64, 300, 200],
        "fen" => ["first", "second", "third"]
    )?;
    assert_eq!(
        roots(&games, 4, false)?,
        ["fen first", "fen second", "fen second", "fen second"]
    );
    assert_eq!(roots(&games, 1, true)?, ["fen third"]);
    assert!(roots(&games.head(Some(2)), 1, true).is_err());
    Ok(())
}
