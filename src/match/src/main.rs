use anyhow::Result;
use chess_match::{MatchConfig, Series};

#[derive(serde::Deserialize)]
struct Config {
    stockfish: MatchConfig,
}

fn main() -> Result<()> {
    anyhow::ensure!(std::env::args_os().len() == 1, "usage: chess-match");
    let config: Config = toml::from_str(&std::fs::read_to_string("config/eval.toml")?)?;
    Series::new(&config.stockfish, "build/stockfish-rust")?.play(None)?;
    Ok(())
}
