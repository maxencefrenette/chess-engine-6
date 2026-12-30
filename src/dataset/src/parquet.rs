//! Lazy scans over the Hive partitions produced by chess-convert.
use super::{Position, Split, Targets};
use anyhow::{Context, Result, ensure};
use chess_eval::{EvalBoard, Sample};
use polars::prelude::*;
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
pub struct Config {
    pub mae: MaeConfig,
    pub dataset: Dataset,
}

#[derive(Deserialize)]
pub struct MaeConfig {
    pub limit_cp: i32,
}

#[derive(Deserialize)]
pub struct Dataset {
    pub parquet: PathBuf,
    pub sequences: usize,
    #[serde(default)]
    pub offset: usize,
    #[serde(skip)]
    pub validation_only: bool,
}

impl Config {
    pub fn load() -> Result<Self> {
        Self::window(None, None)
    }

    pub fn window(offset: Option<usize>, sequences: Option<usize>) -> Result<Self> {
        let text = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
        let mut config: Self = toml::from_str(&text).context("invalid config/eval.toml")?;
        config.dataset.offset = offset.unwrap_or(config.dataset.offset);
        config.dataset.sequences = sequences.unwrap_or(config.dataset.sequences);
        ensure!(config.mae.limit_cp > 0, "mae.limit_cp must be positive");
        ensure!(
            config.dataset.sequences > 0,
            "dataset.sequences must be positive"
        );
        Ok(config)
    }

    pub fn for_each_sample(
        &self,
        targets: &Targets,
        mut visit: impl FnMut(chess_eval::EvaluatorId, Split, Sample),
    ) -> Result<()> {
        let mut predicate = targets.predicate();
        if self.dataset.validation_only {
            predicate =
                predicate.and((col("sequence_id") % lit(Split::EVERY as i64)).eq(lit(0i64)));
        }
        read_range(
            &self.dataset.parquet,
            self.dataset.offset,
            self.dataset.sequences,
            predicate,
            |sequence, position| {
                let id = position.board.evaluator_id();
                if targets.matches(id) {
                    visit(id, Split::for_sequence(sequence), position.sample());
                }
            },
        )
    }
}

/// Scan the first complete sequences and push the candidate predicate into Polars.
pub fn read(
    root: &Path,
    sequences: usize,
    predicate: Expr,
    visit: impl FnMut(usize, Position),
) -> Result<()> {
    read_range(root, 0, sequences, predicate, visit)
}

fn read_range(
    root: &Path,
    skip: usize,
    sequences: usize,
    predicate: Expr,
    mut visit: impl FnMut(usize, Position),
) -> Result<()> {
    let last = skip
        .checked_add(sequences)
        .filter(|&n| n <= i64::MAX as usize)
        .context("sequence range overflow")?;
    // The index maps sequence boundaries to blocks. A capture can put
    // positions from one sequence into several material partitions.
    let index = fs::read_to_string(root.join("_index"))
        .with_context(|| format!("missing index in {}, run mise run convert", root.display()))?;
    let mut paths = Vec::new();
    let mut offset = 0;
    for (block, line) in index.lines().enumerate() {
        if offset >= last {
            break;
        }
        let mut fields = line.split_whitespace();
        let end = fields
            .next()
            .context("missing sequence boundary")?
            .parse::<usize>()?;
        ensure!(end > offset, "invalid block boundary");
        offset = end;
        if end <= skip {
            continue;
        }
        for label in fields {
            ensure!(
                label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-'),
                "invalid family"
            );
            let path = root.join(format!("block={block:05}/family={label}/positions.parquet"));
            paths.push(PlRefPath::try_from_pathbuf(path)?);
        }
    }
    ensure!(
        offset >= last && sequences > 0,
        "expected {last} sequences, found {offset}"
    );
    let mut args = ScanArgsParquet {
        glob: false,
        // Avoid opening an unrelated first file for schema inference.
        schema: Some(schema().into()),
        ..Default::default()
    };
    args.hive_options.try_parse_dates = false;
    let query = LazyFrame::scan_parquet_files(paths.into_iter().collect(), args)?
        .filter(predicate)
        .filter(col("sequence_id").gt(lit(skip as i64)))
        .filter(col("sequence_id").lt_eq(lit(last as i64)))
        .select(
            [
                "sequence_id",
                "score",
                "white_to_move",
                "white",
                "pawns",
                "knights",
                "bishops",
                "rooks",
                "queens",
                "kings",
            ]
            .map(col),
        );
    for batch in query.collect_batches(Engine::Streaming, true, None, false)? {
        visit_batch(batch?, &mut visit)?;
    }
    Ok(())
}

fn schema() -> Schema {
    use DataType::*;
    Schema::from_iter([
        ("material".into(), Int64),
        ("piece_count".into(), Int32),
        ("sequence_id".into(), Int64),
        ("score".into(), Int16),
        ("white_to_move".into(), Boolean),
        ("white".into(), UInt64),
        ("pawns".into(), UInt64),
        ("knights".into(), UInt64),
        ("bishops".into(), UInt64),
        ("rooks".into(), UInt64),
        ("queens".into(), UInt64),
        ("kings".into(), UInt64),
    ])
}

fn visit_batch(mut data: DataFrame, visit: &mut impl FnMut(usize, Position)) -> Result<()> {
    data.rechunk_mut();
    let ids = data.column("sequence_id")?.i64()?.cont_slice()?;
    let scores = data.column("score")?.i16()?.cont_slice()?;
    let turns = data.column("white_to_move")?.bool()?;
    let bits = |name| data.column(name)?.u64()?.cont_slice();
    let white = bits("white")?;
    let pawns = bits("pawns")?;
    let knights = bits("knights")?;
    let bishops = bits("bishops")?;
    let rooks = bits("rooks")?;
    let queens = bits("queens")?;
    let kings = bits("kings")?;
    for (i, white_to_move) in turns.iter().enumerate() {
        let white_to_move = white_to_move.context("null side to move")?;
        let occupied = pawns[i] | knights[i] | bishops[i] | rooks[i] | queens[i] | kings[i];
        let board = EvalBoard {
            white: white[i],
            black: occupied & !white[i],
            pawns: pawns[i],
            knights: knights[i],
            bishops: bishops[i],
            rooks: rooks[i],
            queens: queens[i],
            kings: kings[i],
        };
        visit(
            ids[i] as usize,
            Position {
                board,
                score: scores[i],
                white_to_move,
            },
        );
    }
    Ok(())
}
