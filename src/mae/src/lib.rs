use anyhow::{Context, Result, ensure};
use arrow_array::{Array, Int32Array, StringArray};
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

pub fn for_each_sample(mut visit: impl FnMut(Sample)) -> Result<usize> {
    let mut count = 0;
    for entry in fs::read_dir("data/positions")? {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "parquet") {
            continue;
        }
        for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
            let batch = batch?;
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
                visit(Sample::new(fens.value(i), scores.value(i))?);
            }
            count += batch.num_rows();
        }
    }
    ensure!(count > 0, "no positions in data/positions");
    Ok(count)
}
