use crate::OPPONENT;
use anyhow::{Result, ensure};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::Command,
};

pub struct Player<'a> {
    pub name: &'a str,
    pub path: &'a Path,
    pub weights: Option<&'a Path>,
}

impl<'a> Player<'a> {
    pub fn rust(path: &'a Path) -> Self {
        Self {
            name: "Rust",
            path,
            weights: None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Perturbation {
    pub kind: &'static str,
    pub noise: u32,
    pub delay_ns: u32,
}

#[derive(Clone, Copy)]
pub struct Draw {
    pub pairs: usize,
    pub seed: u32,
}

impl Draw {
    pub fn random(pairs: usize) -> Self {
        Self {
            pairs,
            seed: fastrand::u32(1..),
        }
    }
}

pub fn play(
    dir: &Path,
    engine: Player<'_>,
    baseline: &Path,
    clock: &str,
    cpus: &[String],
    draw: Draw,
    experiment: Option<Perturbation>,
) -> Result<String> {
    let Draw { pairs, seed } = draw;
    let mut log = File::create(dir.join("match.log"))?;
    let (reader, writer) = io::pipe()?;
    let (noise, delay) = experiment.map_or((0, 0), |p| (p.noise, p.delay_ns));
    let mut command = Command::new("fastchess");
    // A runtime-weights build reads this once, before its first search.
    command.env_remove("CHESS_EVAL_WEIGHTS");
    if let Some(path) = engine.weights {
        command.env("CHESS_EVAL_WEIGHTS", path.canonicalize()?);
    }
    command
        .env(
            "CHESS_EVAL_NOISE_KIND",
            experiment.map_or("uniform", |p| p.kind),
        )
        .env("CHESS_EVAL_NOISE", noise.to_string())
        .env("CHESS_EVAL_DELAY_NS", delay.to_string())
        .current_dir(dir)
        .arg("-engine")
        .arg(format!("cmd={}", engine.path.display()))
        .arg(format!("name={}", engine.name))
        .arg("-engine")
        .arg(format!("cmd={}", baseline.display()))
        .arg(format!("name={OPPONENT}"))
        .arg("option.UCI_LimitStrength=false");
    let mut child = command
        .args(["-each", "proto=uci", &format!("tc={clock}")])
        .args(["option.Threads=1", "option.Hash=16", "option.Ponder=false"])
        .args([
            "-openings",
            &format!("file={}", openings::path()?.display()),
            "format=epd",
            "order=random",
            "-srand",
            &seed.to_string(),
        ])
        .args(["-rounds", &pairs.to_string(), "-games", "2"])
        .args(["-concurrency", &cpus.len().to_string()])
        .args(["-use-affinity", &cpus.join(",")])
        .args(["-pgnout", "file=games.pgn", "nodes=true"])
        .args(["-ratinginterval", "20", "-report", "penta=true"])
        .stdout(writer.try_clone()?)
        .stderr(writer)
        .spawn()?;
    // Release the parent copies of both writers before reading to EOF.
    drop(command);

    let mut summary = String::new();
    for line in BufReader::new(reader).lines() {
        let line = line?;
        writeln!(log, "{line}")?;
        if line.starts_with("Finished game") {
            println!("{line}");
        }
        if line.starts_with("Results of ") {
            summary.clear();
        }
        if ["Results of ", "Elo:", "LOS:", "Games:", "Ptnml"]
            .iter()
            .any(|p| line.starts_with(p))
        {
            let text = if line.starts_with("Elo: -inf") || line.starts_with("Elo: inf") {
                "Elo: no finite estimate (one side scored zero)"
            } else {
                &line
            };
            println!("{text}");
            summary.push_str(text);
            summary.push('\n');
        }
    }
    ensure!(child.wait()?.success(), "Fastchess failed, see match.log");
    let expected = format!("Games: {},", 2 * pairs);
    ensure!(
        summary.lines().any(|s| s.starts_with(&expected)),
        "incomplete Fastchess report"
    );
    Ok(summary)
}
