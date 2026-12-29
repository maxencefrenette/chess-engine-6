mod shard;

use anyhow::{Context, Result, ensure};
use parquet::file::reader::{FileReader, SerializedFileReader};
use rayon::prelude::*;
use shard::Shard;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

// A binpack chunk always starts a new sequence. Index the chunk boundaries
// once so workers can decode independent byte ranges without splitting games.
fn index(file: &mut File) -> Result<Vec<u64>> {
    let len = file.metadata()?.len();
    let mut ends = vec![0];
    let mut end = 0;
    ensure!(len > 0, "empty binpack");
    while end < len {
        let mut header = [0; 8];
        file.read_exact(&mut header)?;
        ensure!(&header[..4] == b"BINP", "invalid binpack at byte {end}");
        let size = u32::from_le_bytes(header[4..].try_into()?);
        end += 8 + u64::from(size);
        ensure!(size > 0 && end <= len, "invalid chunk ending at byte {end}");
        file.seek(SeekFrom::Start(end))?;
        ends.push(end);
    }
    Ok(ends)
}

fn convert(input: &Path, output: &Path) -> Result<()> {
    let mut file = File::open(input)?;
    let meta = file.metadata()?;
    let source = format!(
        "v1 {:?} {} {:?}",
        input.canonicalize()?,
        meta.len(),
        meta.modified()?
    );
    let ends = index(&mut file)?;
    fs::create_dir_all(output)?;
    let mut catalog = String::new();
    let mut sequences = 0;
    let mut rows = 0;
    let mut start = 0;
    let t = std::time::Instant::now();
    for block in 0.. {
        // A short first block keeps the default training sample cheap to read.
        let chunks = if block == 0 { 8 } else { 128 };
        let end = (start + chunks).min(ends.len() - 1);
        let path = output.join(format!("block={block:05}"));
        let stamp = format!("{source} {} {} {sequences}", ends[start], ends[end]);
        let existing = path.try_exists()?;
        let (n, count) = if existing {
            resume(&path, &stamp)?
        } else {
            let tmp = tempfile::tempdir_in(output)?;
            let parts = ends[start..=end]
                .par_windows(2)
                .map(|pair| {
                    let mut file = File::open(input)?;
                    file.seek(SeekFrom::Start(pair[0]))?;
                    let mut bytes = vec![0; (pair[1] - pair[0]) as usize];
                    file.read_exact(&mut bytes)?;
                    Shard::decode(bytes)
                })
                .collect::<Result<Vec<_>>>()?;
            let (n, count) = shard::write(parts, sequences, tmp.path())?;
            fs::write(
                tmp.path().join("_source"),
                format!("{stamp}\n{n}\n{count}\n"),
            )?;
            fs::rename(tmp.path(), &path)?;
            (n, count)
        };
        sequences += n;
        rows += count;
        let families = partitions(&path, existing.then_some(count))?;
        catalog.push_str(&format!("{sequences} {}\n", families.join(" ")));
        start = end;
        if !existing || end == ends.len() - 1 {
            eprintln!(
                "{end}/{} chunks, {sequences} sequences, {rows} positions in {:.1}s",
                ends.len() - 1,
                t.elapsed().as_secs_f64()
            );
        }
        if end == ends.len() - 1 {
            break;
        }
    }
    let index = output.join("_index");
    if index.try_exists()? {
        ensure!(
            fs::read_to_string(index)? == catalog,
            "existing index disagrees with output"
        );
    } else {
        let mut tmp = tempfile::NamedTempFile::new_in(output)?;
        tmp.write_all(catalog.as_bytes())?;
        tmp.persist_noclobber(index)?;
    }
    Ok(())
}

// Verify resumed blocks against row counts from the Parquet footers.
fn partitions(block: &Path, expected: Option<usize>) -> Result<Vec<String>> {
    let mut names = Vec::new();
    let mut rows = 0;
    for item in fs::read_dir(block)? {
        let item = item?;
        let name = item.file_name();
        if let Some(family) = name.to_str().and_then(|s| s.strip_prefix("family=")) {
            names.push(family.to_owned());
            if expected.is_some() {
                let reader =
                    SerializedFileReader::new(File::open(item.path().join("positions.parquet"))?)?;
                rows += reader.metadata().file_metadata().num_rows() as usize;
            }
        }
    }
    ensure!(
        expected.is_none_or(|n| n == rows),
        "incomplete block {}",
        block.display()
    );
    names.sort_unstable();
    Ok(names)
}

fn resume(path: &Path, stamp: &str) -> Result<(usize, usize)> {
    let info = fs::read_to_string(path.join("_source"))?;
    let mut lines = info.lines();
    ensure!(
        lines.next() == Some(stamp),
        "{} belongs to another conversion",
        path.display()
    );
    let n = lines.next().context("missing sequence count")?.parse()?;
    let count = lines.next().context("missing row count")?.parse()?;
    Ok((n, count))
}

#[derive(serde::Deserialize)]
struct Config {
    dataset: Paths,
}
#[derive(serde::Deserialize)]
struct Paths {
    binpack: PathBuf,
    parquet: PathBuf,
}

fn main() -> Result<()> {
    const USAGE: &str = "usage: chess-convert [input.binpack [output-directory]]";
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let (input, output) = match args.next() {
        Some(path) if path.as_os_str() == "-h" || path.as_os_str() == "--help" => {
            println!(
                "{USAGE}\nConverts the complete input. Defaults to dataset.binpack and dataset.parquet in config/eval.toml."
            );
            return Ok(());
        }
        Some(path) => (
            path,
            args.next()
                .unwrap_or_else(|| PathBuf::from("data/positions")),
        ),
        None => {
            let config: Config = toml::from_str(&fs::read_to_string("config/eval.toml")?)?;
            (config.dataset.binpack, config.dataset.parquet)
        }
    };
    ensure!(args.next().is_none(), "{USAGE}");
    convert(&input, &output)
        .with_context(|| format!("converting {} to {}", input.display(), output.display()))
}

#[cfg(test)]
mod tests;
