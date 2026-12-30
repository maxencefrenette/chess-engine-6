use anyhow::Result;
use chess_dataset::Position;
use chess_eval::EvalBoard;
use sfbinpack::{
    CompressedTrainingDataEntryReader, TrainingDataEntry,
    chess::{color::Color, piecetype::PieceType},
};

use parquet::{
    basic::{Compression, Encoding, ZstdLevel},
    data_type::{BoolType, Int32Type, Int64Type},
    file::{
        properties::{EnabledStatistics, WriterProperties},
        writer::SerializedFileWriter,
    },
    schema::{parser::parse_message_type, types::TypePtr},
};
use polars::prelude::{DataFrame, df};
use rayon::prelude::*;
use std::{
    fs::{self, File},
    io::{Cursor, Write},
    path::Path,
};

#[derive(Clone, Copy)]
struct Row {
    position: Position,
    sequence: usize,
}

pub struct Shard {
    rows: Vec<Row>,
    sequences: usize,
}

fn position(entry: TrainingDataEntry) -> Position {
    let pos = entry.pos;
    let board = EvalBoard {
        white: pos.pieces_bb(Color::White).bits(),
        black: pos.pieces_bb(Color::Black).bits(),
        pawns: pos.pieces_bb_type(PieceType::Pawn).bits(),
        knights: pos.pieces_bb_type(PieceType::Knight).bits(),
        bishops: pos.pieces_bb_type(PieceType::Bishop).bits(),
        rooks: pos.pieces_bb_type(PieceType::Rook).bits(),
        queens: pos.pieces_bb_type(PieceType::Queen).bits(),
        kings: pos.pieces_bb_type(PieceType::King).bits(),
    };
    Position {
        board,
        white_to_move: pos.side_to_move() == Color::White,
        score: entry.score,
    }
}

impl Shard {
    pub fn decode(bytes: Vec<u8>) -> Result<Self> {
        let mut rows = Vec::with_capacity(bytes.len() / 3);
        let mut reader = CompressedTrainingDataEntryReader::new(Cursor::new(bytes))?;
        let mut sequences = 0;
        while reader.has_next() {
            if !reader.is_next_entry_continuation() {
                sequences += 1;
            }
            rows.push(Row {
                position: position(reader.next()),
                sequence: sequences,
            });
        }
        Ok(Self { rows, sequences })
    }
}

pub fn write(
    mut shards: Vec<Shard>,
    offset: usize,
    root: &Path,
    remaining: usize,
) -> Result<(usize, usize, bool)> {
    let mut sequences = 0;
    let mut done = false;
    let mut index = DataFrame::empty();
    // Only partition indices. Keep decoded positions in the original chunks.
    for (chunk, shard) in shards.iter_mut().enumerate() {
        let left = remaining - index.height();
        if shard.rows.len() > left {
            // The first excluded row may be a continuation. Drop its whole sequence.
            let excluded = shard.rows[left].sequence;
            shard
                .rows
                .truncate(shard.rows.partition_point(|r| r.sequence < excluded));
            shard.sequences = excluded - 1;
            done = true;
        }
        let (pieces, test): (Vec<_>, Vec<_>) = shard
            .rows
            .iter()
            .map(|r| {
                let id = r.sequence + offset + sequences;
                let b = &r.position.board;
                ((b.white | b.black).count_ones(), id.is_multiple_of(10))
            })
            .unzip();
        let n = pieces.len();
        index.vstack_mut_owned(df!(
            "piece_count" => pieces,
            "test" => test,
            "chunk" => vec![chunk as u32; n],
            "row" => (0..u32::try_from(n)?).collect::<Vec<_>>(),
        )?)?;
        sequences += shard.sequences;
        if done || index.height() == remaining {
            done = true;
            break;
        }
    }
    let n = index.height();
    if n == 0 {
        return Ok((0, 0, true));
    }

    let mut groups = index.partition_by_stable(["test", "piece_count"], true)?;
    drop(index);
    groups.sort_unstable_by_key(|g| std::cmp::Reverse(g.height()));
    groups.into_par_iter().try_for_each(|group| -> Result<()> {
        let count = group.column("piece_count")?.u32()?.get(0).unwrap();
        let test = group.column("test")?.bool()?.get(0).unwrap();
        let split = if test { "test" } else { "train" };
        let dir = root.join(format!("split={split}/piece_count={count}"));
        fs::create_dir_all(&dir)?;
        let chunks = group.column("chunk")?.u32()?.no_null_iter();
        let rows = group.column("row")?.u32()?.no_null_iter();
        let positions = chunks
            .zip(rows)
            .map(|(chunk, row)| shards[chunk as usize].rows[row as usize].position);
        write_partition(File::create(dir.join("positions.parquet"))?, positions)
    })?;
    Ok((sequences, n, done))
}

fn write_partition(
    sink: impl Write + Send,
    mut rows: impl Iterator<Item = Position>,
) -> Result<()> {
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled("material".into(), true)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
        .set_column_encoding("score".into(), Encoding::DELTA_BINARY_PACKED)
        .build();
    let mut writer = SerializedFileWriter::new(sink, schema()?, props.into())?;
    const ROWS: usize = 65_536;
    let mut batch = Vec::with_capacity(ROWS);
    loop {
        batch.clear();
        batch.extend(rows.by_ref().take(ROWS));
        if batch.is_empty() {
            break;
        }
        let mut group = writer.next_row_group()?;
        macro_rules! col {
            ($ty:ty,$value:expr) => {{
                let mut c = group.next_column()?.expect("column in positions schema");
                let data: Vec<_> = batch.iter().map($value).collect();
                c.typed::<$ty>().write_batch(&data, None, None)?;
                c.close()?;
            }};
        }
        col!(Int32Type, |r| i32::from(r.score));
        col!(BoolType, |r| r.white_to_move);
        col!(Int64Type, |r| i64::from(r.material()));
        for white in [true, false] {
            for piece in [
                |b: &EvalBoard| b.pawns,
                |b: &EvalBoard| b.knights,
                |b: &EvalBoard| b.bishops,
                |b: &EvalBoard| b.rooks,
                |b: &EvalBoard| b.queens,
                |b: &EvalBoard| b.kings,
            ] {
                col!(Int64Type, |r| {
                    let b = &r.board;
                    (piece(b) & if white { b.white } else { b.black }) as i64
                });
            }
        }
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

fn schema() -> Result<TypePtr> {
    Ok(parse_message_type(
        "message positions {
        REQUIRED INT32 score (INT_16);
        REQUIRED BOOLEAN white_to_move;
        REQUIRED INT64 material;
        REQUIRED INT64 wp (UINT_64);
        REQUIRED INT64 wn (UINT_64);
        REQUIRED INT64 wb (UINT_64);
        REQUIRED INT64 wr (UINT_64);
        REQUIRED INT64 wq (UINT_64);
        REQUIRED INT64 wk (UINT_64);
        REQUIRED INT64 bp (UINT_64);
        REQUIRED INT64 bn (UINT_64);
        REQUIRED INT64 bb (UINT_64);
        REQUIRED INT64 br (UINT_64);
        REQUIRED INT64 bq (UINT_64);
        REQUIRED INT64 bk (UINT_64);
    }",
    )?
    .into())
}
