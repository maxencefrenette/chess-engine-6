mod shard;

use anyhow::{Context, Result, ensure};
use parquet::file::reader::{FileReader, SerializedFileReader};
use polars::prelude::{ParquetWriter, df};
use rayon::prelude::*;
use shard::Shard;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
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

fn convert(input: &Path, output: &Path, limit: usize) -> Result<()> {
    let mut file = File::open(input)?;
    let meta = file.metadata()?;
    let source = format!(
        "v2 {limit} {:?} {} {:?}",
        input.canonicalize()?,
        meta.len(),
        meta.modified()?
    );
    let ends = index(&mut file)?;
    fs::create_dir_all(output)?;
    ensure!(
        fs::read_dir(output)?.next().is_none() || output.join("block=00000").is_dir(),
        "choose an empty directory or resume a previous conversion"
    );
    let mut files = Manifest::default();
    let mut sequences = 0;
    let mut rows = 0;
    let mut start = 0;
    let t = std::time::Instant::now();
    for block in 0.. {
        let end = (start + 128).min(ends.len() - 1);
        let path = output.join(format!("block={block:05}"));
        let stamp = format!("{source} {} {} {sequences}", ends[start], ends[end]);
        let existing = path.try_exists()?;
        let (n, count, done) = if existing {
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
            let (n, count, done) = shard::write(parts, sequences, tmp.path(), limit - rows)?;
            if count == 0 {
                break;
            }
            fs::write(
                tmp.path().join("_source"),
                format!("{stamp}\n{n}\n{count}\n{done}\n"),
            )?;
            fs::rename(tmp.path(), &path)?;
            (n, count, done)
        };
        files.add_block(output, &path, count)?;
        sequences += n;
        rows += count;
        start = end;
        if !existing || done || end == ends.len() - 1 {
            eprintln!(
                "{end}/{} chunks, {sequences} sequences, {rows} positions in {:.1}s",
                ends.len() - 1,
                t.elapsed().as_secs_f64()
            );
        }
        if done || end == ends.len() - 1 {
            break;
        }
    }
    ensure!(rows > 0, "no complete sequences fit in the position limit");
    files.publish(output)
}

// Verify row counts before publishing the file list. The reader uses the
// counts to sample proportionally without opening unrelated files.
#[derive(Default)]
struct Manifest {
    splits: Vec<&'static str>,
    pieces: Vec<i64>,
    paths: Vec<String>,
    rows: Vec<i64>,
}

impl Manifest {
    fn add_block(&mut self, root: &Path, block: &Path, expected: usize) -> Result<()> {
        let mut total = 0;
        for split in ["train", "test"] {
            let dir = block.join(format!("split={split}"));
            if !dir.try_exists()? {
                continue;
            }
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let pieces = entry
                    .file_name()
                    .to_str()
                    .and_then(|s| s.strip_prefix("piece_count="))
                    .context("invalid partition")?
                    .parse()?;
                let path = entry.path().join("positions.parquet");
                let file = SerializedFileReader::new(File::open(&path)?)?;
                let n = file.metadata().file_metadata().num_rows();
                total += n;
                self.splits.push(split);
                self.pieces.push(pieces);
                self.paths.push(
                    path.strip_prefix(root)?
                        .to_str()
                        .context("invalid partition path")?
                        .to_owned(),
                );
                self.rows.push(n);
            }
        }
        ensure!(
            total == expected as i64,
            "incomplete block {}",
            block.display()
        );
        Ok(())
    }

    fn publish(self, root: &Path) -> Result<()> {
        let mut files = df!(
            "split" => self.splits,
            "piece_count" => self.pieces,
            "path" => self.paths,
            "rows" => self.rows,
        )?
        .sort(["split", "piece_count", "path"], Default::default())?;
        let mut tmp = tempfile::NamedTempFile::new_in(root)?;
        ParquetWriter::new(tmp.as_file_mut()).finish(&mut files)?;
        tmp.persist(root.join("_files"))?;
        Ok(())
    }
}

fn resume(path: &Path, stamp: &str) -> Result<(usize, usize, bool)> {
    let info = fs::read_to_string(path.join("_source"))?;
    let mut lines = info.lines();
    ensure!(
        lines.next() == Some(stamp),
        "{} belongs to another conversion",
        path.display()
    );
    let n = lines.next().context("missing sequence count")?.parse()?;
    let count = lines.next().context("missing row count")?.parse()?;
    let done = lines.next().context("missing completion flag")?.parse()?;
    Ok((n, count, done))
}

#[derive(serde::Deserialize)]
struct Config {
    dataset: Paths,
}
#[derive(serde::Deserialize)]
struct Paths {
    max_positions: Option<usize>,
    binpack: PathBuf,
    parquet: PathBuf,
}

fn main() -> Result<()> {
    const USAGE: &str = "usage: chess-convert [input.binpack [output-directory]]";
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let (input, output, limit) = match args.next() {
        Some(path) if path.as_os_str() == "-h" || path.as_os_str() == "--help" => {
            println!(
                "{USAGE}\nWith no arguments use [dataset] in config/eval.toml. Explicit paths convert the complete input."
            );
            return Ok(());
        }
        Some(path) => (
            path,
            args.next()
                .unwrap_or_else(|| PathBuf::from("data/positions")),
            usize::MAX,
        ),
        None => {
            let config: Config = toml::from_str(&fs::read_to_string("config/eval.toml")?)?;
            (
                config.dataset.binpack,
                config.dataset.parquet,
                config.dataset.max_positions.unwrap_or(usize::MAX),
            )
        }
    };
    ensure!(args.next().is_none(), "{USAGE}");
    convert(&input, &output, limit)
        .with_context(|| format!("converting {} to {}", input.display(), output.display()))
}

#[cfg(test)]
mod tests;
