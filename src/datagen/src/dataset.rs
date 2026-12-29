use anyhow::Result;
use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray, UInt16Array, UInt64Array};
use parquet::{
    arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder},
    basic::Compression,
    file::properties::WriterProperties,
};
use std::{
    collections::HashSet,
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct Row {
    pub game_id: u64,
    pub ply: u16,
    pub fen: String,
    pub nnue_eval: i32,
    pub search_eval: i32,
    pub nodes: u64,
}

// Repetitions and transpositions can differ in the two FEN counters.
fn key(fen: &str) -> Result<&str> {
    fen.rsplitn(3, ' ')
        .nth(2)
        .ok_or_else(|| anyhow::anyhow!("invalid FEN: {fen}"))
}

pub struct Dataset {
    dir: PathBuf,
    seen: HashSet<String>,
    pub rows: Vec<Row>,
    pub written: usize,
}

impl Dataset {
    pub fn open(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let mut seen = HashSet::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_none_or(|ext| ext != "parquet") {
                continue;
            }
            for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
                let batch = batch?;
                let fens = batch
                    .column_by_name("fen")
                    .and_then(|a| a.as_any().downcast_ref::<StringArray>())
                    .ok_or_else(|| anyhow::anyhow!("missing fen column"))?;
                for fen in fens.iter().flatten() {
                    seen.insert(key(fen)?.to_owned());
                }
            }
        }
        println!("Loaded {} existing positions", seen.len());
        Ok(Self {
            dir: dir.to_owned(),
            seen,
            rows: Vec::new(),
            written: 0,
        })
    }

    pub fn is_new(&mut self, fen: &str) -> Result<bool> {
        Ok(self.seen.insert(key(fen)?.to_owned()))
    }

    pub fn flush(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        let rows = &self.rows;
        let batch = RecordBatch::try_from_iter([
            (
                "game_id",
                Arc::new(UInt64Array::from_iter_values(
                    rows.iter().map(|r| r.game_id),
                )) as ArrayRef,
            ),
            (
                "ply",
                Arc::new(UInt16Array::from_iter_values(rows.iter().map(|r| r.ply))),
            ),
            (
                "fen",
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| &r.fen))),
            ),
            (
                "nnue_eval",
                Arc::new(Int32Array::from_iter_values(
                    rows.iter().map(|r| r.nnue_eval),
                )),
            ),
            (
                "search_eval",
                Arc::new(Int32Array::from_iter_values(
                    rows.iter().map(|r| r.search_eval),
                )),
            ),
            (
                "nodes",
                Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.nodes))),
            ),
        ])?;
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .build();
        let temp = tempfile::NamedTempFile::new_in(&self.dir)?;
        let mut writer = ArrowWriter::try_new(temp.as_file(), batch.schema(), Some(props))?;
        writer.write(&batch)?;
        writer.close()?;
        temp.as_file().sync_all()?;
        let path = self.dir.join(format!("part-{}.parquet", rows[0].game_id));
        temp.persist_noclobber(&path)?;
        self.written += rows.len();
        self.rows.clear();
        println!("{} positions saved in this run", self.written);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_preserves_old_shards_and_skips_repeated_positions() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        for id in 1..=2 {
            let mut data = Dataset::open(tmp.path())?;
            let fen = format!(
                "7k/8/8/8/8/8/P7/K7 {} - - 0 1",
                if id == 1 { "w" } else { "b" }
            );
            assert!(data.is_new(&fen)?);
            data.rows.push(Row {
                game_id: id,
                ply: 1,
                fen,
                nnue_eval: -5,
                search_eval: 31,
                nodes: 200,
            });
            data.flush()?;
        }
        let mut data = Dataset::open(tmp.path())?;
        assert_eq!(data.seen.len(), 2);
        assert!(!data.is_new("7k/8/8/8/8/8/P7/K7 w - - 9 17")?);
        Ok(())
    }
}
