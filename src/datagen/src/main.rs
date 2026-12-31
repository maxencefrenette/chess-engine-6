mod datasets;
mod experiment;
mod games;
mod generate;
mod models;
mod report;
mod sources;
mod tree;

use anyhow::{Context, Result};
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "experiment" => experiment::run(None),
        [cmd, flag, dir] if cmd == "experiment" && flag == "--resume" => experiment::run(Some(dir)),
        [cmd] if cmd == "chart" => report::redraw(),
        [cmd, names @ ..] if cmd == "generate" => {
            let _lock = chess_match::lock()?;
            let engines = games::Engines::load()?;
            let profiles = generate::profiles()?;
            let all: Vec<_> = profiles.keys().cloned().collect();
            for name in if names.is_empty() { &all } else { names } {
                profiles
                    .get(name)
                    .with_context(|| format!("unknown profile {name}"))?
                    .generate(&engines, name, Path::new("weights"))?;
            }
            Ok(())
        }
        _ => anyhow::bail!(
            "usage: chess-datagen generate [profile ...] | experiment [--resume DIR] | chart"
        ),
    }
}
