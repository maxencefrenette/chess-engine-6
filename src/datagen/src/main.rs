use anyhow::{Context, Result};
use chess_datagen::{games, generate};
use std::path::Path;

fn main() -> Result<()> {
    let names: Vec<_> = std::env::args().skip(1).collect();
    let _lock = chess_match::lock()?;
    let engines = games::Engines::load()?;
    let profiles = generate::profiles()?;
    let all: Vec<_> = profiles.keys().cloned().collect();
    for name in if names.is_empty() { &all } else { &names } {
        profiles
            .get(name)
            .with_context(|| format!("unknown profile {name}"))?
            .generate(&engines, name, Path::new("weights"))?;
    }
    Ok(())
}
