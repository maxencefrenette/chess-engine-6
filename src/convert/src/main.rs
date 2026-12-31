mod shard;

use anyhow::{Context, Result, ensure};
use chess_dataset::binpack::{Shard, chunks, validation};
use polars::prelude::{ParquetWriter, df};
use rayon::prelude::*;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};

fn convert(input: &Path, output: &Path, limit: usize) -> Result<()> {
    ensure!(
        !output.exists() || fs::read_dir(output)?.next().is_none(),
        "choose an empty output directory"
    );
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let mut chunks = chunks(File::open(input)?)?;
    let mut writers = (0..=32)
        .flat_map(|pieces| ["train", "test"].map(move |split| shard::Partition::new(pieces, split)))
        .collect::<Vec<_>>();
    let mut sequences = 0;
    let mut rows = 0;
    let t = std::time::Instant::now();
    let mut done = false;
    while !done {
        let bytes = chunks.by_ref().take(24).collect::<Result<Vec<_>>>()?;
        if bytes.is_empty() {
            break;
        }
        let shards = bytes
            .par_iter()
            .map(|b| Shard::decode(b))
            .collect::<Result<Vec<_>>>()?;
        let mut numbered = Vec::new();
        for mut shard in shards {
            let left = limit - rows;
            if shard.rows.len() > left {
                // Exclude the whole sequence containing the first omitted row.
                let excluded = shard.rows[left].sequence;
                shard
                    .rows
                    .truncate(shard.rows.partition_point(|r| r.sequence < excluded));
                shard.sequences = excluded - 1;
                done = true;
            }
            rows += shard.rows.len();
            let start = sequences;
            sequences += shard.sequences;
            numbered.push((start, shard));
            if done || rows == limit {
                done = true;
                break;
            }
        }
        // Preserve input order across chunks even when workers finish out of order.
        let groups = numbered
            .into_par_iter()
            .map(|(start, shard)| {
                let mut groups = vec![Vec::new(); 66];
                for r in shard.rows {
                    let b = r.position.board;
                    let n = (b.white | b.black).count_ones() as usize;
                    groups[2 * n + validation(start + r.sequence) as usize].push(r.position);
                }
                groups
            })
            .collect::<Vec<_>>();
        writers.par_iter_mut().enumerate().try_for_each(|(i, w)| {
            w.append(tmp.path(), groups.iter().flat_map(|g| g[i].iter().copied()))
        })?;
        eprintln!(
            "{sequences} sequences, {rows} positions in {:.1}s",
            t.elapsed().as_secs_f64()
        );
    }
    ensure!(rows > 0, "no complete sequences fit in the position limit");
    let mut splits = Vec::new();
    let mut pieces = Vec::new();
    let mut counts = Vec::new();
    for w in writers {
        let (split, n, count) = w.finish()?;
        if count > 0 {
            splits.push(split);
            pieces.push(n as i64);
            counts.push(count);
        }
    }
    ensure!(
        counts.iter().sum::<i64>() == rows as i64,
        "incomplete dataset"
    );
    let mut files = df!("split"=>splits,"piece_count"=>pieces,"rows"=>counts)?;
    ParquetWriter::new(File::create(tmp.path().join("_files"))?).finish(&mut files)?;
    fs::rename(tmp.path(), output)?;
    Ok(())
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
