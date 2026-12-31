//! Versioned external samples, with validation and fine-tuning drawn from
//! separate regions of each file. No need to fetch multi-GiB shards.
use crate::{games::digest, generate::key};
use anyhow::{Context, Result, ensure};
use chess_eval::{EvalBoard, Sample, win_rate_params};
use polars::prelude::*;
use shakmaty::{CastlingMode, Chess, Position, fen::Fen};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const FISHNET: &str = "Lichess/fishnet-evals/resolve/1b6d7c91ddef44ec89efe64e47a2e313b7648ece/standard_rated_2025_03.parquet";
const ANALYSIS: &str = "Lichess/chess-position-evaluations/resolve/8c5285259fdbf3218bf2582de9775dd1378f520b/data/data_0000.parquet";
const T91: &str = "changcheng967/luminex-t91-training-data/resolve/8c95c647453d8f127ea4d2b2c4b131e0f59d0956/sf_train_t91_apr_q.tsv.xz";

fn fetch(source: &str, start: u64, bytes: u64, checksum: &str) -> Result<PathBuf> {
    let dir = Path::new("data/validation-sources");
    fs::create_dir_all(dir)?;
    let dest = dir.join(checksum);
    if !dest.is_file() {
        let temp = tempfile::NamedTempFile::new_in(dir)?;
        let status = Command::new("curl")
            .args([
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "180",
                "--max-filesize",
                &bytes.to_string(),
            ])
            .args(["--range", &format!("{start}-{}", start + bytes - 1)])
            .arg(format!("https://huggingface.co/datasets/{source}"))
            .arg("--output")
            .arg(temp.path())
            .status()?;
        ensure!(
            status.success() && digest(temp.path())? == checksum,
            "download failed or checksum mismatch for {source}"
        );
        temp.persist_noclobber(&dest)?;
    }
    ensure!(
        digest(&dest)? == checksum,
        "corrupt download {}",
        dest.display()
    );
    Ok(dest)
}

// Two complete row groups at the head of each shard. Polars can read
// their exact column offsets from the footer alone.
const GROUP: usize = 1 << 20;
fn lichess(analysis: bool) -> Result<DataFrame> {
    let (prefix, footer) = if analysis {
        (
            fetch(
                ANALYSIS,
                0,
                74_197_720,
                "3ac2771d76a0ec1a46d9f410487530c4d3f3bef907bae96206f06b96e57dc01d",
            )?,
            fetch(
                ANALYSIS,
                2_223_684_171 - GROUP as u64,
                GROUP as u64,
                "681c987514a45cbcaf585c81e194fb86eaf25974d10ffeb42a0784926324c3de",
            )?,
        )
    } else {
        (
            fetch(
                FISHNET,
                0,
                33_554_432,
                "9c3e84dcc1a3cf7050cf3dddfd3e098c80b9e203685db9e40db398083183effa",
            )?,
            fetch(
                FISHNET,
                7_071_878_080 - GROUP as u64,
                GROUP as u64,
                "70fbca1dd2244446f7ef1bbdfda83872ab2a3b323bf07729da805afad1801f69",
            )?,
        )
    };
    let metadata = ParquetReader::new(File::open(footer)?)
        .get_metadata()?
        .clone();
    let mut fields = vec!["fen".into(), "cp".into()];
    if analysis {
        fields.push("knodes".into());
    }
    let mut reader = ParquetReader::new(File::open(prefix)?)
        .with_slice(Some((0, 2 * GROUP)))
        .with_columns(Some(fields));
    reader.set_metadata(metadata);
    Ok(reader.finish()?)
}

fn t91() -> Result<DataFrame> {
    let path = fetch(
        T91,
        0,
        33_554_432,
        "d306310bbcac0e9f8172b21dc973741591f297a2fd49cc9193cf7b716bdf1527",
    )?;
    let mut child = Command::new("xz")
        .args(["-dc"])
        .arg(path)
        .stdout(Stdio::piped())
        .spawn()?;
    let mut fen = Vec::new();
    let mut cp = Vec::new();
    let rows = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .take(2 * GROUP);
    let result = (|| -> Result<()> {
        for row in rows {
            let row = row?;
            let mut fields = row.split('\t');
            fen.push(fields.next().unwrap().to_string());
            cp.push(fields.next().context("missing T91 cp")?.parse::<i32>()?);
        }
        ensure!(fen.len() == 2 * GROUP, "short T91 prefix");
        Ok(())
    })();
    // Only a prefix of the compressed file was fetched. Close the pipe
    // after the requested records rather than consuming the partial frame.
    child.wait()?;
    result?;
    Ok(df!("fen"=>fen, "cp"=>cp)?)
}

pub fn load(name: &str, count: usize, audit_ms: u32) -> Result<[Vec<Sample>; 2]> {
    let data = match name {
        "fishnet" => lichess(false)?,
        "analysis" => lichess(true)?,
        "t91" => t91()?,
        _ => anyhow::bail!("unknown external source {name}"),
    };
    extract(name, &data, count, audit_ms)
}

fn extract(name: &str, data: &DataFrame, count: usize, audit_ms: u32) -> Result<[Vec<Sample>; 2]> {
    let fens = data.column("fen")?.str()?;
    let scores = data.column("cp")?.cast(&DataType::Int32)?;
    let scores = scores.i32()?;
    let nodes = data.column("knodes").ok().map(|c| c.i32()).transpose()?;
    let mut seen = HashSet::new();
    let mut audit = Vec::new();
    let mut result = [Vec::new(), Vec::new()];
    for (split, rows) in result.iter_mut().enumerate() {
        let mut i = GROUP * split;
        // Leave a gap between spans even for game-ordered source files.
        let end = GROUP * (split + 1) - 4096;
        while i < end && rows.len() < count {
            let fen = fens.get(i).context("missing FEN")?;
            let mut best = i;
            i += 1;
            if let Some(nodes) = nodes {
                // All PVs for a single search share a node count. The best
                // line is first, even for Black. Never replace it on ties.
                while i < end && fens.get(i) == Some(fen) {
                    if nodes.get(i) > nodes.get(best) {
                        best = i;
                    }
                    i += 1;
                }
                if nodes.get(best).unwrap_or(0) < 100 {
                    continue;
                }
            }
            let Some(score) = scores.get(best) else {
                continue;
            };
            let Ok(pos) = fen
                .parse::<Fen>()?
                .into_position::<Chess>(CastlingMode::Standard)
            else {
                continue;
            };
            if pos.is_check() || pos.is_game_over() {
                continue;
            }
            let board = EvalBoard::from(pos.board());
            let white = pos.turn().is_white();
            // The pinned T91 file also uses White's POV despite the dataset card.
            let cp = if white { score } else { -score };
            let sample = Sample {
                board,
                white_to_move: white,
                search_cp: cp,
                units_per_pawn: win_rate_params(&board).0,
            };
            if seen.insert(key(&sample)) {
                if split == 0
                    && (90..=500).contains(&cp.abs())
                    && i.is_multiple_of(37)
                    && audit.len() < 256
                {
                    audit.push((format!("fen {fen}"), cp, white));
                }
                rows.push(sample);
            }
        }
        ensure!(
            rows.len() == count,
            "only {} usable {name} positions in span {split}",
            rows.len()
        );
    }
    check_signs(name, &audit, audit_ms)?;
    Ok(result)
}

fn check_signs(name: &str, roots: &[(String, i32, bool)], ms: u32) -> Result<()> {
    use chess_benchmark::search;
    let lines = search::replay_timed(
        &chess_match::stockfish_path()?,
        Path::new("."),
        roots.iter().map(|r| r.0.as_str()),
        ms,
    )?;
    for side in [true, false] {
        let mut correct = 0;
        let mut n = 0;
        for ((_, target, white), line) in roots.iter().zip(&lines) {
            if *white == side
                && let Some((_, rest)) = line.split_once(" score cp ")
            {
                let cp = rest.split_whitespace().next().unwrap().parse::<i32>()?;
                if cp.abs() < 40 {
                    continue;
                }
                n += 1;
                correct += usize::from(target.signum() == cp.signum());
            }
        }
        println!(
            "{name} sign vs SF19 ({} to move): {correct}/{n}",
            if side { "White" } else { "Black" }
        );
        ensure!(
            n >= 10 && correct * 4 >= 3 * n,
            "suspect score orientation in {name}"
        );
    }
    Ok(())
}
