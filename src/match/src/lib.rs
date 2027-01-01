//! Timed opening pairs shared by matches and dataset generation.
use anyhow::{Context, Result, ensure};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};

pub mod experiment;
pub mod fastchess;
mod resources;
pub mod results;

pub use experiment::Experiment;
use resources::book;
pub use resources::{BOOK, cores, stockfish_path};

pub const OPPONENT: &str = "SF19";
pub const RESULTS: &str = "results/match";

pub fn lock() -> Result<File> {
    fs::create_dir_all(RESULTS)?;
    let lock = File::create(format!("{RESULTS}/match.lock"))?;
    lock.try_lock().context("a match is already running")?;
    Ok(lock)
}

// Fastchess strips trailing decimal zeros and omits a zero increment in PGNs.
pub fn canonical_clock(clock: &str) -> Result<String> {
    fn seconds(value: &str) -> Result<f64> {
        let fraction = value.split_once('.').map_or("", |(_, frac)| frac);
        ensure!(
            value.bytes().all(|b| b.is_ascii_digit() || b == b'.') && fraction.len() <= 3,
            "expected seconds with up to three decimal places"
        );
        let seconds = value.parse::<f64>()?;
        ensure!(seconds.is_finite(), "invalid duration");
        Ok(seconds)
    }
    let (base, inc) = clock.split_once('+').unwrap_or((clock, "0"));
    let base = seconds(base)?;
    let inc = seconds(inc)?;
    ensure!(base > 0., "time_control requires a positive base time");
    Ok(if inc == 0. {
        base.to_string()
    } else {
        format!("{base}+{inc}")
    })
}

#[test]
fn clocks_match_fastchess_pgn_format() {
    assert_eq!(canonical_clock("1+0.010").unwrap(), "1+0.01");
    assert_eq!(canonical_clock("1+0").unwrap(), "1");
    assert_eq!(canonical_clock("3+0.03").unwrap(), "3+0.03");
    for invalid in ["", "0+1", "1+", "1+-2", "nodes=500", "1+0.0001", "1+2+3"] {
        assert!(canonical_clock(invalid).is_err());
    }
}

pub fn openings(pairs: usize, offset: usize) -> Result<Vec<String>> {
    let mut zip = book()?;
    let lines = BufReader::new(zip.by_name(BOOK)?)
        .lines()
        .skip(offset)
        .take(pairs)
        .collect::<io::Result<Vec<_>>>()?;
    ensure!(
        lines.len() == pairs,
        "requested opening slice exceeds the book"
    );
    Ok(lines)
}
