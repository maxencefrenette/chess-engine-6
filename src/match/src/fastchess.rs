use crate::Stockfish;
use anyhow::{Result, ensure};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::Command,
};

pub fn play(
    dir: &Path,
    baseline: &Path,
    stockfish: &Stockfish,
    cpus: &[String],
    pairs: usize,
    experiment: Option<crate::Experiment>,
) -> Result<String> {
    let mut log = File::create(dir.join("match.log"))?;
    let (reader, writer) = io::pipe()?;
    let (noise, delay) = experiment.map_or((0, 0), crate::Experiment::values);
    let mut command = Command::new("fastchess");
    command
        .env(
            "CHESS_EVAL_NOISE_KIND",
            experiment.map_or("uniform", crate::Experiment::kind),
        )
        .env("CHESS_EVAL_NOISE", noise.to_string())
        .env("CHESS_EVAL_DELAY_NS", delay.to_string())
        .current_dir(dir)
        .args(["-engine", "cmd=./Rust", "name=Rust"])
        .arg("-engine")
        .arg(format!("cmd={}", baseline.display()))
        .arg(format!("name={}", stockfish.name()))
        .arg(format!(
            "option.UCI_LimitStrength={}",
            stockfish.uci_elo.is_some()
        ));
    if let Some(elo) = stockfish.uci_elo {
        command.arg(format!("option.UCI_Elo={elo}"));
    }
    let mut child = command
        .args([
            "-each",
            "proto=uci",
            &format!("tc={}", stockfish.time_control),
        ])
        .args(["option.Threads=1", "option.Hash=16", "option.Ponder=false"])
        .args([
            "-openings",
            "file=openings.epd",
            "format=epd",
            "order=sequential",
        ])
        .args(["-rounds", &pairs.to_string(), "-games", "2"])
        .args(["-concurrency", &cpus.len().to_string()])
        .args(["-use-affinity", &cpus.join(",")])
        .args(["-pgnout", "file=games.pgn"])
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
