//! Lazy scans over the Hive partitions produced by chess-convert.
use super::{Position, family, other_family};
use anyhow::{Context, Result, ensure};
use chess_eval::EvalBoard;
use polars::prelude::*;
use std::{collections::BTreeSet, fs, ops::RangeInclusive, path::Path};

pub struct Filter {
    pub material: Option<u32>,
    pub pieces: RangeInclusive<u32>,
    pub sequences: RangeInclusive<usize>,
}

impl Default for Filter {
    fn default() -> Self {
        Self {
            material: None,
            pieces: 2..=32,
            sequences: 1..=usize::MAX,
        }
    }
}

impl Filter {
    /// Stream global sequence IDs and raw positions in partition order.
    /// Complete sequences stay together in the train/validation split even
    /// when captures move them to another file.
    pub fn read(&self, root: &Path, visit: impl FnMut(usize, Position)) -> Result<()> {
        self.read_matching(root, |_, _| true, visit)?;
        Ok(())
    }

    pub(super) fn read_matching(
        &self,
        root: &Path,
        candidate: impl Fn(&str, u32) -> bool,
        mut visit: impl FnMut(usize, Position),
    ) -> Result<usize> {
        // The index maps sequence boundaries to blocks. A capture can put
        // positions from one sequence into several material partitions.
        let index = fs::read_to_string(root.join("_index")).with_context(|| {
            format!("missing index in {}, run mise run convert", root.display())
        })?;
        let mut paths = Vec::new();
        let mut labels = BTreeSet::new();
        let mut offset = 0;
        for (block, line) in index.lines().enumerate() {
            if offset >= *self.sequences.end() {
                break;
            }
            let mut fields = line.split_whitespace();
            let end = fields
                .next()
                .context("missing sequence boundary")?
                .parse::<usize>()?;
            ensure!(end > offset, "invalid block boundary");
            offset = end;
            if end < *self.sequences.start() {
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
                labels.insert(label);
            }
        }
        ensure!(offset > 0, "empty index");

        let Some(predicate) = self.predicate(labels, candidate) else {
            return Ok(offset);
        };
        let mut args = ScanArgsParquet {
            glob: false,
            // Avoid opening an unrelated first file for schema inference.
            schema: Some(schema().into()),
            ..Default::default()
        };
        args.hive_options.try_parse_dates = false;
        let mut query = LazyFrame::scan_parquet_files(paths.into_iter().collect(), args)?
            .filter(predicate)
            .filter(col("sequence_id").gt_eq(lit(*self.sequences.start() as i64)))
            .filter(col("sequence_id").lt_eq(lit(offset.min(*self.sequences.end()) as i64)));
        if let Some(material) = self.material {
            query = query.filter(col("material").eq(lit(i64::from(material))));
        }
        let query = query.select(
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
        Ok(offset)
    }

    fn predicate(
        &self,
        labels: BTreeSet<&str>,
        candidate: impl Fn(&str, u32) -> bool,
    ) -> Option<Expr> {
        let mut counts = vec![];
        let mut families = vec![];
        for label in labels {
            let before = counts.len();
            counts.extend((2..=32).filter(|&n| {
                self.pieces.contains(&n) && self.matches_family(label, n) && candidate(label, n)
            }));
            if counts.len() > before {
                families.push(col("family").eq(lit(label.to_owned())));
            }
        }
        let families = families.into_iter().reduce(Expr::or)?;
        let min = *counts.iter().min()? as i32;
        let max = *counts.iter().max()? as i32;
        Some(
            families
                .and(col("piece_count").gt_eq(lit(min)))
                .and(col("piece_count").lt_eq(lit(max))),
        )
    }

    fn matches_family(&self, label: &str, n: u32) -> bool {
        if let Some(mat) = self.material {
            family(mat, n) == label
        } else {
            !label.starts_with("other") || other_family(n) == label
        }
    }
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
