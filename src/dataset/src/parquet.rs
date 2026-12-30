//! Lazy scans over the Hive partitions produced by chess-convert.
use super::{Position, Split, Targets};
use anyhow::{Context, Result, ensure};
use chess_eval::EvaluatorId;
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
        let selected: Vec<_> = EvaluatorId::all().map(|id| targets.matches(id)).collect();
        let query = scan(
            &self.dataset.parquet,
            self.dataset.offset,
            self.dataset.sequences,
            predicate,
        )?
        .with_column(validation.alias("validation"));
        batches(query, |mut data| {
            let mut cp = Vec::with_capacity(data.height());
            let mut units = Vec::with_capacity(data.height());
            let ids: UInt32Chunked = positions(&data)?
                .map(|p| {
                    let id = p.board.evaluator_id().index();
                    let sample = p.sample();
                    cp.push(sample.search_cp);
                    units.push(sample.units_per_pawn);
                    selected[id].then_some(id as u32)
                })
                .collect();
            data.drop_in_place("sequence_id")?;
            data.drop_in_place("score")?;
            data.with_column(Column::new("search_cp".into(), cp))?;
            data.with_column(Column::new("units_per_pawn".into(), units))?;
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

    /// Stable groups keep the seeded optimizer's input order across scan batches.
    pub fn partitions(&self, targets: &Targets) -> Result<Vec<Partition>> {
        let mut groups: Vec<_> = EvaluatorId::all()
            .map(|evaluator| Partition {
                evaluator,
                training: DataFrame::empty(),
                validation: DataFrame::empty(),
            })
            .collect();
        self.for_each_batch(targets, |batch| {
            for mut frame in batch.partition_by_stable(["evaluator", "validation"], true)? {
                let index = frame.drop_in_place("evaluator")?.u32()?.get(0).unwrap();
                let validation = frame.drop_in_place("validation")?.bool()?.get(0).unwrap();
                let group = &mut groups[index as usize];
                let dest = if validation {
                    &mut group.validation
                } else {
                    &mut group.training
                };
                dest.vstack_mut_owned(frame)?;
            }
            Ok(())
        })?;
        for group in &mut groups {
            group.training.rechunk_mut();
            group.validation.rechunk_mut();
        }
        Ok(groups)
    }
}

pub struct Partition {
    pub evaluator: EvaluatorId,
    pub training: DataFrame,
    pub validation: DataFrame,
}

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

pub fn positions(data: &DataFrame) -> Result<impl ExactSizeIterator<Item = Position> + '_> {
    let scores = data.column("score")?.i16()?.cont_slice()?;
    Ok(chess_eval::boards(data)?
        .zip(scores)
        .map(|((board, white_to_move), &score)| Position {
            board,
            white_to_move,
            score,
        }))
}
