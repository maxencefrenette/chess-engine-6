//! The evaluation projection written by chess-convert.
use super::Position;
use anyhow::{Context, Result, ensure};
use chess_eval::EvalBoard;
use parquet::{
    data_type::{BoolType, DataType, Int32Type, Int64Type},
    file::{
        metadata::RowGroupMetaData,
        reader::{FileReader, RowGroupReader, SerializedFileReader},
        statistics::Statistics,
    },
    schema::{parser::parse_message_type, types::TypePtr},
};
use std::{
    fs::{self, File},
    ops::RangeInclusive,
    path::Path,
};

pub fn schema() -> Result<TypePtr> {
    Ok(parse_message_type(
        "message positions {
        REQUIRED INT64 material;
        REQUIRED INT32 piece_count;
        REQUIRED INT64 sequence_id;
        REQUIRED INT32 score (INT_16);
        REQUIRED BOOLEAN white_to_move;
        REQUIRED INT64 white (UINT_64);
        REQUIRED INT64 pawns (UINT_64);
        REQUIRED INT64 knights (UINT_64);
        REQUIRED INT64 bishops (UINT_64);
        REQUIRED INT64 rooks (UINT_64);
        REQUIRED INT64 queens (UINT_64);
        REQUIRED INT64 kings (UINT_64);
    }",
    )?
    .into())
}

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
    pub fn read(&self, root: &Path, mut visit: impl FnMut(usize, Position)) -> Result<()> {
        let index = fs::read_to_string(root.join("_index")).with_context(|| {
            format!(
                "missing index in {}, finish conversion first",
                root.display()
            )
        })?;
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
                if self.matches_family(label) {
                    let path =
                        root.join(format!("block={block:05}/family={label}/positions.parquet"));
                    self.read_part(&path, &mut visit)
                        .with_context(|| format!("reading {}", path.display()))?;
                }
            }
        }
        ensure!(offset > 0, "empty index");
        Ok(())
    }

    fn matches_family(&self, label: &str) -> bool {
        let mut counts = (2..=32).filter(|n| self.pieces.contains(n));
        if let Some(mat) = self.material {
            counts.any(|n| family(mat, n) == label)
        } else {
            !label.starts_with("other") || counts.any(|n| other_family(n) == label)
        }
    }

    fn overlaps(&self, group: &RowGroupMetaData) -> bool {
        // All three filter columns are nonnegative. Missing statistics must
        // fall back to scanning the row group.
        let overlaps = |column: usize, low: u64, high: u64| {
            let (min, max) = match group.column(column).statistics() {
                Some(Statistics::Int32(s)) => (
                    s.min_opt().map(|&n| n as u64),
                    s.max_opt().map(|&n| n as u64),
                ),
                Some(Statistics::Int64(s)) => (
                    s.min_opt().map(|&n| n as u64),
                    s.max_opt().map(|&n| n as u64),
                ),
                _ => return true,
            };
            min.is_none_or(|min| min <= high) && max.is_none_or(|max| max >= low)
        };
        self.material
            .is_none_or(|m| overlaps(0, m.into(), m.into()))
            && overlaps(
                1,
                (*self.pieces.start()).into(),
                (*self.pieces.end()).into(),
            )
            && overlaps(
                2,
                *self.sequences.start() as u64,
                *self.sequences.end() as u64,
            )
    }

    /// Read only matching row groups and return the number of groups decoded.
    pub fn read_part(&self, path: &Path, mut visit: impl FnMut(usize, Position)) -> Result<usize> {
        let file = SerializedFileReader::new(File::open(path)?)?;
        ensure!(
            file.metadata().file_metadata().schema() == schema()?.as_ref(),
            "incompatible schema in {}",
            path.display()
        );
        let mut decoded = 0;
        for (index, meta) in file.metadata().row_groups().iter().enumerate() {
            if !self.overlaps(meta) {
                continue;
            }
            let group = file.get_row_group(index)?;
            let g = group.as_ref();
            let ids = column::<Int64Type>(g, 2)?;
            let scores = column::<Int32Type>(g, 3)?;
            let turn = column::<BoolType>(g, 4)?;
            let white = column::<Int64Type>(g, 5)?;
            let pawns = column::<Int64Type>(g, 6)?;
            let knights = column::<Int64Type>(g, 7)?;
            let bishops = column::<Int64Type>(g, 8)?;
            let rooks = column::<Int64Type>(g, 9)?;
            let queens = column::<Int64Type>(g, 10)?;
            let kings = column::<Int64Type>(g, 11)?;
            decoded += 1;
            for (i, id) in ids.into_iter().enumerate() {
                if !self.sequences.contains(&(id as usize)) {
                    continue;
                }
                let occupied =
                    (pawns[i] | knights[i] | bishops[i] | rooks[i] | queens[i] | kings[i]) as u64;
                if !self.pieces.contains(&occupied.count_ones()) {
                    continue;
                }
                let board = EvalBoard {
                    white: white[i] as u64,
                    black: occupied & !(white[i] as u64),
                    pawns: pawns[i] as u64,
                    knights: knights[i] as u64,
                    bishops: bishops[i] as u64,
                    rooks: rooks[i] as u64,
                    queens: queens[i] as u64,
                    kings: kings[i] as u64,
                };
                let position = Position {
                    board,
                    score: scores[i].try_into()?,
                    white_to_move: turn[i],
                };
                if self.material.is_none_or(|key| key == position.material()) {
                    visit(id as usize, position);
                }
            }
        }
        Ok(decoded)
    }
}

fn column<T: DataType>(group: &dyn RowGroupReader, index: usize) -> Result<Vec<T::T>> {
    let mut reader =
        T::get_column_reader(group.get_column_reader(index)?).context("wrong column type")?;
    let rows = group.metadata().num_rows() as usize;
    let mut values = Vec::with_capacity(rows);
    reader.read_records(rows, None, None, &mut values)?;
    ensure!(values.len() == rows, "short column {index}");
    Ok(values)
}

/// The keys encode QRBN counts per side, larger numeric key first.
pub fn family(material: u32, pieces: u32) -> &'static str {
    match material {
        0 => "pawns",
        0x0001_0001 => "nvn",
        0x0010_0001 => "bvn",
        0x0010_0010 => "bvb",
        0x0100_0100 => "rvr",
        0x1000_1000 => "qvq",
        _ => other_family(pieces),
    }
}

fn other_family(pieces: u32) -> &'static str {
    match pieces {
        0..=8 => "other02-08",
        9..=10 => "other09-10",
        11..=12 => "other11-12",
        13..=14 => "other13-14",
        15..=16 => "other15-16",
        17..=18 => "other17-18",
        19..=20 => "other19-20",
        21..=22 => "other21-22",
        23..=24 => "other23-24",
        25..=26 => "other25-26",
        27..=28 => "other27-28",
        29..=30 => "other29-30",
        _ => "other31-32",
    }
}
