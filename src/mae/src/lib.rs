use anyhow::{Context, Result, ensure};
use arrow_array::{Array, Int32Array, StringArray, UInt64Array};
use chess_eval::Sample;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fs::{self, File};

pub fn limit_cp() -> Result<i32> {
    let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
    let config: toml::Table = toml::from_str(&config).context("invalid config/eval.toml")?;
    let limit = config
        .get("mae")
        .and_then(|mae| mae.get("limit_cp"))
        .and_then(toml::Value::as_integer)
        .and_then(|n| i32::try_from(n).ok())
        .filter(|&n| n > 0)
        .context("mae.limit_cp must be a positive 32-bit integer")?;
    Ok(limit)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Training,
    Validation,
}

impl Split {
    fn for_game(game_id: u64) -> Self {
        if game_id.is_multiple_of(10) {
            Self::Validation
        } else {
            Self::Training
        }
    }
}

pub fn for_each_sample(mut visit: impl FnMut(Split, Sample)) -> Result<()> {
    let mut count = 0;
    for entry in fs::read_dir("data/positions")? {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "parquet") {
            continue;
        }
        for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
            let batch = batch?;
            let games = batch
                .column_by_name("game_id")
                .and_then(|a| a.as_any().downcast_ref::<UInt64Array>())
                .context("expected u64 column game_id")?;
            ensure!(games.null_count() == 0, "missing game_id");
            let fens = batch
                .column_by_name("fen")
                .and_then(|a| a.as_any().downcast_ref::<StringArray>())
                .context("expected string column fen")?;
            let scores = batch
                .column_by_name("search_eval")
                .and_then(|a| a.as_any().downcast_ref::<Int32Array>())
                .context("expected i32 column search_eval")?;
            ensure!(
                fens.null_count() == 0 && scores.null_count() == 0,
                "missing FEN or search score"
            );
            for i in 0..batch.num_rows() {
                visit(
                    Split::for_game(games.value(i)),
                    Sample::new(fens.value(i), scores.value(i))?,
                );
            }
            count += batch.num_rows();
        }
    }
    ensure!(count > 0, "no positions in data/positions");
    Ok(())
}

#[derive(Default)]
pub struct Mae {
    count: usize,
    error: u64,
}

impl Mae {
    pub fn add(&mut self, count: usize, error: u64) {
        self.count += count;
        self.error += error;
    }

    pub fn report(&self, name: &str, after: Option<u64>) {
        if self.count == 0 {
            println!("{name} (0 positions): n/a");
            return;
        }
        let mean = |error: u64| error as f64 / self.count as f64;
        print!("{name} ({} positions): {:.3}", self.count, mean(self.error));
        if let Some(error) = after {
            print!(" -> {:.3}", mean(error));
        }
        println!(" cp");
    }
}

#[cfg(test)]
mod tests {
    use super::Split;

    #[test]
    fn every_tenth_game_is_held_out() {
        let base = 1_798_561_171_000_000;
        for i in 1..=100 {
            let expected = if i % 10 == 0 {
                Split::Validation
            } else {
                Split::Training
            };
            assert_eq!(Split::for_game(base + i), expected);
        }
    }
}
