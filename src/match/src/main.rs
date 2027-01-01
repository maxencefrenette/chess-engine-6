use anyhow::{Context, Result};
use chess_match::{MatchConfig, Series};

#[derive(serde::Deserialize)]
struct Config {
    stockfish: MatchConfig,
}

fn estimate(changes: &[String]) -> Result<()> {
    let calibration = chess_calibration::Calibration::load()?;
    if changes.is_empty() {
        println!(
            "Validation WDL cross-entropy: {:+.2} Elo/nat",
            calibration.elo_per_wdl_nat
        );
        println!(
            "Evaluation latency: {:+.2} Elo per 100 ns/eval",
            100. * calibration.elo_per_eval_ns
        );
        return Ok(());
    }
    let [wdl, ns] = changes else {
        anyhow::bail!(
            "expected changes in validation WDL cross-entropy (nats) and latency (ns/eval)"
        );
    };
    calibration.report(
        wdl.parse().context("invalid WDL cross-entropy change")?,
        ns.parse().context("invalid latency change")?,
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [name, changes @ ..] if name == "estimate" => return estimate(changes),
        [] => (),
        _ => anyhow::bail!("usage: chess-match [estimate [delta_wdl_nats delta_ns]]"),
    }
    let config: Config = toml::from_str(&std::fs::read_to_string("config/eval.toml")?)?;
    Series::new(&config.stockfish, "build/stockfish-rust")?.play(None)?;
    Ok(())
}
