//! Lazy scans over the Hive partitions produced by chess-convert.
use super::{Position, Targets};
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
    pub wdl: WdlConfig,
    pub dataset: Dataset,
}

#[derive(Deserialize)]
pub struct WdlConfig {
    pub limit_cp: i32,
}

#[derive(Deserialize)]
pub struct Dataset {
    pub parquet: PathBuf,
    pub binpack: PathBuf,
    pub train_positions: usize,
    pub test_positions: usize,
    #[serde(skip)]
    pub validation_only: bool,
}

impl Config {
    pub fn load() -> Result<Self> {
        Self::sample(None, None)
    }

    pub fn sample(train: Option<usize>, test: Option<usize>) -> Result<Self> {
        let text = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
        let mut config: Self = toml::from_str(&text).context("invalid config/eval.toml")?;
        config.dataset.train_positions = train.unwrap_or(config.dataset.train_positions);
        config.dataset.test_positions = test.unwrap_or(config.dataset.test_positions);
        ensure!(config.wdl.limit_cp > 0, "wdl.limit_cp must be positive");
        ensure!(
            config.dataset.train_positions > 0 && config.dataset.test_positions > 0,
            "position counts must be positive"
        );
        Ok(config)
    }

    /// Stream positions with an evaluator index and a sequence-level validation flag.
    pub fn for_each_batch(
        &self,
        targets: &Targets,
        mut visit: impl FnMut(DataFrame) -> Result<()>,
    ) -> Result<()> {
        let selected: Vec<_> = EvaluatorId::all().map(|id| targets.matches(id)).collect();
        let Some(query) = self.dataset.scan(targets)? else {
            return Ok(());
        };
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
            data.drop_in_place("score")?;
            data.with_column(Column::new("search_cp".into(), cp))?;
            data.with_column(Column::new("units_per_pawn".into(), units))?;
            let data = routed(data, ids)?;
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

fn routed(mut data: DataFrame, ids: UInt32Chunked) -> Result<DataFrame> {
    data.with_column(ids.with_name("evaluator".into()).into_column())?;
    if data.column("evaluator")?.null_count() != 0 {
        data = data.filter(&data.column("evaluator")?.is_not_null())?;
    }
    Ok(data)
}

/// One midpoint per equal-sized interval, including material-sorted files.
pub fn evenly_spaced(rows: usize, count: usize) -> impl ExactSizeIterator<Item = usize> {
    (0..count).map(move |i| (i * rows + rows / 2) / count)
}

/// A standalone validation sample from datagen already has centipawn targets.
pub fn validation_file(path: &Path, targets: &Targets, count: Option<usize>) -> Result<DataFrame> {
    let file = fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut data = ParquetReader::new(file).finish()?;
    if let Some(count) = count {
        ensure!(
            (1..=data.height()).contains(&count),
            "expected 1 to {} test positions",
            data.height()
        );
        let indices = IdxCa::from_iter_values(
            "row".into(),
            evenly_spaced(data.height(), count).map(|i| i as IdxSize),
        );
        data = data.take(&indices)?;
    }
    data.rechunk_mut();
    let selected: Vec<_> = EvaluatorId::all().map(|id| targets.matches(id)).collect();
    let ids = chess_eval::samples(&data)?
        .map(|s| {
            let i = s.board.evaluator_id().index();
            selected[i].then_some(i as u32)
        })
        .collect();
    data.with_column(Column::new("validation".into(), vec![true; data.height()]))?;
    routed(data, ids)
}

#[test]
fn short_samples_cover_the_file_without_replacement() {
    assert_eq!(evenly_spaced(10, 3).collect::<Vec<_>>(), [1, 5, 8]);
    assert!(evenly_spaced(17, 17).eq(0..17));
    assert!(evenly_spaced(45_265, 8192).eq((0..8192).map(|i| (2 * i + 1) * 45_265 / (2 * 8192))));
}

pub struct Partition {
    pub evaluator: EvaluatorId,
    pub training: DataFrame,
    pub validation: DataFrame,
}

impl Dataset {
    fn scan(&self, targets: &Targets) -> Result<Option<LazyFrame>> {
        let file = fs::File::open(self.parquet.join("_files")).with_context(|| {
            format!(
                "incomplete dataset in {}, run mise run convert",
                self.parquet.display()
            )
        })?;
        let files = ParquetReader::new(file).finish()?;
        let mut scans = Vec::new();
        for (split, count) in [
            ("train", self.train_positions),
            ("test", self.test_positions),
        ] {
            if self.validation_only && split == "train" {
                continue;
            }
            let files = files
                .clone()
                .lazy()
                .filter(col("split").eq(lit(split)))
                .collect()?;
            let total = files.column("rows")?.i64()?.sum().unwrap_or(0) as usize;
            ensure!(
                count > 0 && count <= total,
                "requested {count} {split} positions, found {total}"
            );
            // Round cumulative quotas so they add up exactly. Compute these before
            // filtering, so selecting a model never changes its training examples.
            let mut seen = 0;
            let mut assigned = 0;
            for group in files.partition_by_stable(["piece_count"], true)? {
                seen += group.column("rows")?.i64()?.sum().unwrap() as usize;
                let end = (seen as u128 * count as u128 / total as u128) as usize;
                let take = end - assigned;
                assigned = end;
                let pieces = group.column("piece_count")?.i64()?.get(0).unwrap() as u32;
                if take == 0 || !targets.includes_count(pieces) {
                    continue;
                }
                let paths = group
                    .column("path")?
                    .str()?
                    .no_null_iter()
                    .map(|path| PlRefPath::try_from_pathbuf(self.parquet.join(path)))
                    .collect::<PolarsResult<Vec<_>>>()?;
                let mut args = ScanArgsParquet {
                    glob: false,
                    schema: Some(schema().into()),
                    ..Default::default()
                };
                args.hive_options.try_parse_dates = false;
                let scan = LazyFrame::scan_parquet_files(paths.into_iter().collect(), args)?
                    .slice(0, take.try_into()?)
                    .filter(targets.material_predicate())
                    .select(
                        ["score", "white_to_move"]
                            .into_iter()
                            .chain(BITBOARDS)
                            .map(col)
                            .collect::<Vec<_>>(),
                    )
                    .with_column(lit(split == "test").alias("validation"));
                scans.push(scan);
            }
        }
        if scans.is_empty() {
            return Ok(None);
        }
        Ok(Some(concat(scans, UnionArgs::default())?))
    }
}

const BITBOARDS: [&str; 12] = [
    "wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk",
];

// Per-color boards compress well on disk. Keep just a color mask and three
// piece-type bit planes in memory while partitioning and training.
fn pack(mut frame: DataFrame) -> Result<DataFrame> {
    let n = frame.height();
    let mut white = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut mid = Vec::with_capacity(n);
    let mut high = Vec::with_capacity(n);
    let bits = |name| frame.column(name)?.u64()?.cont_slice();
    let [wp, wn, wb, wr, wq, wk, bp, bn, bb, br, bq, bk] = BITBOARDS
        .map(bits)
        .into_iter()
        .collect::<PolarsResult<Vec<_>>>()?
        .try_into()
        .unwrap();
    for i in 0..n {
        white.push(wp[i] | wn[i] | wb[i] | wr[i] | wq[i] | wk[i]);
        let b = wb[i] | bb[i];
        let q = wq[i] | bq[i];
        let k = wk[i] | bk[i];
        low.push(wp[i] | bp[i] | b | q);
        mid.push(wn[i] | bn[i] | b | k);
        high.push(wr[i] | br[i] | q | k);
    }
    for name in BITBOARDS {
        frame.drop_in_place(name)?;
    }
    for (name, values) in [("white", white), ("low", low), ("mid", mid), ("high", high)] {
        frame.with_column(Column::new(name.into(), values))?;
    }
    Ok(frame)
}

fn batches(query: LazyFrame, mut visit: impl FnMut(DataFrame) -> Result<()>) -> Result<()> {
    for batch in query.collect_batches(
        Engine::Streaming,
        true,
        std::num::NonZeroUsize::new(262_144),
        false,
    )? {
        let mut frame = batch?;
        frame.rechunk_mut();
        ensure!(
            frame.columns().iter().all(|c| c.null_count() == 0),
            "null position data"
        );
        visit(pack(frame)?)?;
    }
    Ok(())
}

fn schema() -> Schema {
    use DataType::*;
    Schema::from_iter(
        [
            ("score".into(), Int16),
            ("white_to_move".into(), Boolean),
            ("material".into(), Int64),
        ]
        .into_iter()
        .chain(BITBOARDS.map(|n| (n.into(), UInt64))),
    )
}

fn positions(data: &DataFrame) -> Result<impl ExactSizeIterator<Item = Position> + '_> {
    let scores = data.column("score")?.i16()?.cont_slice()?;
    Ok(chess_eval::boards(data)?
        .zip(scores)
        .map(|((board, white_to_move), &score)| Position {
            board,
            white_to_move,
            score,
        }))
}
