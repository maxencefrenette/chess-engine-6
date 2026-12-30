//! Lazy scans over the Hive partitions produced by chess-convert.
use super::{Position, Split, Targets};
use anyhow::{Context, Result, ensure};
use chess_eval::{EvalBoard, EvaluatorId, Sample};
use polars::prelude::*;
use serde::Deserialize;
use std::{collections::HashMap, sync::LazyLock};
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

    /// Stream positions with an evaluator index and a sequence-level validation flag.
    pub fn for_each_batch(
        &self,
        targets: &Targets,
        mut visit: impl FnMut(DataFrame) -> Result<()>,
    ) -> Result<()> {
        let mut predicate = targets.predicate();
        let validation = (col("sequence_id") % lit(Split::EVERY as i64)).eq(lit(0i64));
        if self.dataset.validation_only {
            predicate = predicate.and(validation.clone());
        }
        let routes: HashMap<_, _> = EVALUATORS
            .iter()
            .enumerate()
            .filter(|(_, id)| targets.matches(**id))
            .map(|(i, &id)| (id, i as u32))
            .collect();
        let query = scan(
            &self.dataset.parquet,
            self.dataset.offset,
            self.dataset.sequences,
            predicate,
        )?
        .with_column(validation.alias("validation"));
        batches(query, |mut data| {
            let ids: UInt32Chunked = positions(&data)?
                .map(|p| routes.get(&p.board.evaluator_id()).copied())
                .collect();
            data.drop_in_place("sequence_id")?;
            data.with_column(ids.with_name("evaluator".into()).into_column())?;
            if data.column("evaluator")?.null_count() != 0 {
                data = data.filter(&data.column("evaluator")?.is_not_null())?;
            }
            if data.height() > 0 {
                visit(data)?;
            }
            Ok(())
        })
    }

    pub fn for_each_sample(
        &self,
        targets: &Targets,
        mut visit: impl FnMut(EvaluatorId, Split, Sample),
    ) -> Result<()> {
        self.for_each_batch(targets, |frame| {
            let ids = frame.column("evaluator")?.u32()?.no_null_iter();
            let validation = frame.column("validation")?.bool()?.no_null_iter();
            for ((id, valid), p) in ids.zip(validation).zip(positions(&frame)?) {
                let split = if valid {
                    Split::Validation
                } else {
                    Split::Training
                };
                visit(EVALUATORS[id as usize], split, p.sample());
            }
            Ok(())
        })
    }
}

// Only used inside a process. The registry order can change between builds.
pub static EVALUATORS: LazyLock<Vec<EvaluatorId>> = LazyLock::new(|| {
    EvaluatorId::trainable()
        .chain(EvaluatorId::FIXED.iter().copied())
        .collect()
});

/// Scan the first complete sequences and push the candidate predicate into Polars.
pub fn read(
    root: &Path,
    sequences: usize,
    predicate: Expr,
    mut visit: impl FnMut(usize, Position),
) -> Result<()> {
    batches(scan(root, 0, sequences, predicate)?, |frame| {
        let ids = frame.column("sequence_id")?.i64()?.no_null_iter();
        for (id, p) in ids.zip(positions(&frame)?) {
            visit(id as usize, p);
        }
        Ok(())
    })
}

fn scan(root: &Path, skip: usize, sequences: usize, predicate: Expr) -> Result<LazyFrame> {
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
    Ok(query)
}

fn batches(query: LazyFrame, mut visit: impl FnMut(DataFrame) -> Result<()>) -> Result<()> {
    for batch in query.collect_batches(Engine::Streaming, true, None, false)? {
        let mut frame = batch?;
        frame.rechunk_mut();
        ensure!(
            frame.columns().iter().all(|c| c.null_count() == 0),
            "null position data"
        );
        visit(frame)?;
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

/// Borrow the columns of a single contiguous position batch.
pub fn positions(data: &DataFrame) -> Result<impl ExactSizeIterator<Item = Position> + Clone + '_> {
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
    Ok((0..data.height()).map(move |i| {
        let white_to_move = turns.get(i).unwrap();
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
        Position {
            board,
            score: scores[i],
            white_to_move,
        }
    }))
}
