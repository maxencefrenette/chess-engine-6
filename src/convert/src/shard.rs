use anyhow::Result;
use chess_dataset::Position;

use chess_eval::EvalBoard;
use parquet::{
    basic::{Compression, Encoding, ZstdLevel},
    data_type::{BoolType, Int32Type, Int64Type},
    file::{
        properties::{EnabledStatistics, WriterProperties},
        writer::SerializedFileWriter,
    },
    schema::{parser::parse_message_type, types::TypePtr},
};
use std::{
    fs::{self, File},
    path::Path,
};

const ROWS: usize = 65_536;

pub struct Partition {
    pieces: usize,
    split: &'static str,
    writer: Option<SerializedFileWriter<File>>,
    batch: Vec<Position>,
}

impl Partition {
    pub fn new(pieces: usize, split: &'static str) -> Self {
        Self {
            pieces,
            split,
            writer: None,
            batch: Vec::new(),
        }
    }
    pub fn append(&mut self, root: &Path, mut rows: impl Iterator<Item = Position>) -> Result<()> {
        let mut rows = rows.by_ref().peekable();
        if rows.peek().is_none() {
            return Ok(());
        }
        if self.writer.is_none() {
            let dir = root.join(format!("piece_count={}", self.pieces));
            fs::create_dir_all(&dir)?;
            let sink = File::create(dir.join(format!("{}.parquet", self.split)))?;
            let props = WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_column_dictionary_enabled("material".into(), true)
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
                .set_column_encoding("score".into(), Encoding::DELTA_BINARY_PACKED)
                .build();

            self.writer = Some(SerializedFileWriter::new(sink, schema()?, props.into())?);
            self.batch.reserve(ROWS);
        }
        loop {
            self.batch
                .extend(rows.by_ref().take(ROWS - self.batch.len()));
            if self.batch.len() < ROWS {
                return Ok(());
            }
            self.flush()?;
        }
    }
    pub fn finish(mut self) -> Result<(&'static str, usize, i64)> {
        if !self.batch.is_empty() {
            self.flush()?;
        }
        let count = match self.writer {
            Some(writer) => writer.close()?.file_metadata().num_rows(),
            None => 0,
        };
        Ok((self.split, self.pieces, count))
    }
    fn flush(&mut self) -> Result<()> {
        let writer = self.writer.as_mut().unwrap();
        let batch = &mut self.batch;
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
                |b: &EvalBoard| b.pawns | b.bishops | b.queens,
                |b: &EvalBoard| b.kings | b.bishops | b.knights,
                |b: &EvalBoard| b.rooks | b.queens | b.knights,
            ] {
                col!(Int64Type, |r| {
                    let b = &r.board;
                    (piece(b) & if white { b.white } else { b.black }) as i64
                });
            }
        }

        group.close()?;
        batch.clear();
        Ok(())
    }
}
fn schema() -> Result<TypePtr> {
    Ok(parse_message_type(
        "message positions {
        REQUIRED INT32 score (INT_16);
        REQUIRED BOOLEAN white_to_move;
        REQUIRED INT64 material;
        REQUIRED INT64 w_low (UINT_64);
        REQUIRED INT64 w_mid (UINT_64);
        REQUIRED INT64 w_high (UINT_64);
        REQUIRED INT64 b_low (UINT_64);
        REQUIRED INT64 b_mid (UINT_64);
        REQUIRED INT64 b_high (UINT_64);
    }",
    )?
    .into())
}
