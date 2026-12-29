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
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Cursor, Write},
    path::Path,
};

// Keep source order within a material class. Adjacent positions generally
// differ by one move, so Zstd sees long runs of identical bitboards.
struct Row {
    position: Position,
    sequence: usize,
    material: u32,
    pieces: u32,
}

pub struct Shard {
    groups: BTreeMap<(u32, u32), Vec<Row>>,
    sequences: usize,
    rows: usize,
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
        let mut groups = BTreeMap::new();

        let mut rows = 0;
        let mut reader = CompressedTrainingDataEntryReader::new(Cursor::new(bytes))?;
        let mut sequences = 0;
        // Count whole stems. All continuations retain their stem's ID.
        while reader.has_next() {
            if !reader.is_next_entry_continuation() {
                sequences += 1;
            }
            let position = position(reader.next());
            let material = position.material();
            let pieces = (position.board.white | position.board.black).count_ones();
            let key = (material, pieces);
            groups.entry(key).or_insert_with(Vec::new).push(Row {
                position,
                sequence: sequences,
                material,
                pieces,
            });
            rows += 1;
        }
        Ok(Self {
            groups,
            sequences,
            rows,
        })
    }
}

type Groups = BTreeMap<(u32, u32), Vec<(usize, Vec<Row>)>>;

pub fn write(shards: Vec<Shard>, offset: usize, root: &Path) -> Result<(usize, usize)> {
    let mut families = BTreeMap::<_, Groups>::new();
    let mut sequences = 0;
    let mut rows = 0;
    for shard in shards {
        for (key, group) in shard.groups {
            families
                .entry(chess_dataset::family(key.0, key.1))
                .or_default()
                .entry(key)
                .or_default()
                .push((offset + sequences, group));
        }
        sequences += shard.sequences;
        rows += shard.rows;
    }
    families
        .into_par_iter()
        .try_for_each(|(family, groups)| -> Result<()> {
            let dir = root.join(format!("family={family}"));
            fs::create_dir(&dir)?;
            write_family(File::create(dir.join("positions.parquet"))?, groups)
        })?;
    Ok((sequences, rows))
}

fn write_family(sink: impl Write + Send, groups: Groups) -> Result<()> {
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
        .set_column_encoding("sequence_id".into(), Encoding::DELTA_BINARY_PACKED)
        .set_column_encoding("score".into(), Encoding::DELTA_BINARY_PACKED)
        .build();
    let mut writer = SerializedFileWriter::new(sink, schema()?, props.into())?;
    let mut all = groups
        .into_values()
        .flatten()
        .flat_map(|(offset, rows)| {
            rows.into_iter().map(move |mut r| {
                r.sequence += offset;
                r
            })
        })
        .peekable();
    // Keep common keys together and coalesce the long tail of rare keys.
    const MIN_ROWS: usize = 8_192;
    const MAX_ROWS: usize = 65_536;
    let mut batch = Vec::with_capacity(MAX_ROWS);
    while all.peek().is_some() {
        batch.clear();
        while let Some(row) = all.next() {
            let key = (row.material, row.pieces);
            batch.push(row);
            if batch.len() == MAX_ROWS
                || (batch.len() >= MIN_ROWS
                    && all.peek().is_some_and(|r| (r.material, r.pieces) != key))
            {
                break;
            }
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
        col!(Int64Type, |r| i64::from(r.material));
        col!(Int32Type, |r| r.pieces as i32);
        col!(Int64Type, |r| r.sequence as i64);
        col!(Int32Type, |r| i32::from(r.position.score));
        col!(BoolType, |r| r.position.white_to_move);
        col!(Int64Type, |r| r.position.board.white as i64);
        col!(Int64Type, |r| r.position.board.pawns as i64);
        col!(Int64Type, |r| r.position.board.knights as i64);
        col!(Int64Type, |r| r.position.board.bishops as i64);
        col!(Int64Type, |r| r.position.board.rooks as i64);
        col!(Int64Type, |r| r.position.board.queens as i64);
        col!(Int64Type, |r| r.position.board.kings as i64);
        group.close()?;
    }
    writer.close()?;
    Ok(())
}

fn schema() -> Result<TypePtr> {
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
