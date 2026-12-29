//! Stockfish and opening-book resources shared by matches and self-play.
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    env,
    fs::{self, File},
    path::PathBuf,
};

pub const BOOK: &str = "UHO_Lichess_4852_v1.epd";
const BASELINE: &str = "stockfish-linux-x86-64-universal";

pub fn stockfish_path() -> Result<PathBuf> {
    Ok(
        env::split_paths(&env::var_os("PATH").context("missing PATH")?)
            .map(|p| p.join(BASELINE))
            .find(|p| p.is_file())
            .context("install Stockfish with mise install")?
            .canonicalize()?,
    )
}

pub fn book() -> Result<zip::ZipArchive<File>> {
    let file = File::open(format!("vendor/books/{BOOK}.zip"))
        .context("initialize the opening book with git submodule update --init -- vendor/books")?;
    Ok(zip::ZipArchive::new(file)?)
}

// One allowed logical CPU per physical core, respecting the container's cpuset.
pub fn cores() -> Result<Vec<String>> {
    let status = fs::read_to_string("/proc/self/status")?;
    let allowed = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
        .context("missing CPU affinity")?;
    let mut seen = HashSet::new();
    let mut cpus = Vec::new();
    for range in allowed.trim().split(',') {
        let (lo, hi) = range.split_once('-').unwrap_or((range, range));
        for cpu in lo.parse::<usize>()?..=hi.parse()? {
            let siblings = fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))?;
            if seen.insert(siblings) {
                cpus.push(cpu.to_string());
            }
        }
    }
    ensure!(!cpus.is_empty(), "no available cores");
    Ok(cpus)
}
