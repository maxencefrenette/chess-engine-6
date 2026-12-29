use anyhow::{Context, Result, ensure};
use arrow_array::{Array, Int32Array, StringArray};
use chess_eval::{EvalBoard, EvalState, chess_evaluate, chess_init};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use shakmaty::fen::Fen;
use std::fs::{self, File};

fn evaluate_cp(state: &EvalState, fen: &str) -> Result<i32> {
    let setup = fen.parse::<Fen>()?.into_setup();
    let b = setup.board;
    let board = EvalBoard {
        white: b.white().0,
        black: b.black().0,
        pawns: b.pawns().0,
        knights: b.knights().0,
        bishops: b.bishops().0,
        rooks: b.rooks().0,
        queens: b.queens().0,
        kings: b.kings().0,
    };
    let score = chess_evaluate(state, &board, setup.turn.is_white());

    // Stockfish 19 UCIEngine::to_cp and win_rate_params in vendor/Stockfish/src/uci.cpp.
    let material = b.pawns().count()
        + 3 * (b.knights().count() + b.bishops().count())
        + 5 * b.rooks().count()
        + 9 * b.queens().count();
    let m = material.clamp(17, 78) as f64 / 58.0;
    let a = ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212;
    Ok((100.0 * f64::from(score) / a).round() as i32)
}

fn error(eval: i32, search: i32, limit: i32) -> u32 {
    eval.clamp(-limit, limit)
        .abs_diff(search.clamp(-limit, limit))
}

fn main() -> Result<()> {
    let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
    let config: toml::Table = toml::from_str(&config).context("invalid config/eval.toml")?;
    let limit = config
        .get("mae")
        .and_then(|mae| mae.get("limit_cp"))
        .and_then(toml::Value::as_integer)
        .and_then(|n| i32::try_from(n).ok())
        .filter(|&n| n > 0)
        .context("mae.limit_cp must be a positive 32-bit integer")?;
    let state = chess_init();
    let mut total = 0u64;
    let mut count = 0usize;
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
                total += u64::from(error(
                    evaluate_cp(&state, fens.value(i))?,
                    scores.value(i),
                    limit,
                ));
            }
            count += batch.num_rows();
        }
    }
    ensure!(count > 0, "no positions in data/positions");
    println!(
        "MAE (±{limit} cp): {:.2} cp over {count} positions",
        total as f64 / count as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_both_scores_before_subtracting() {
        assert_eq!(error(410, 600, 300), 0);
        assert_eq!(error(-450, 500, 200), 400);
        assert_eq!(error(-80, 25, 300), 105);
    }
}
