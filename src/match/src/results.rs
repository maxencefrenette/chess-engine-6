use crate::{OPPONENT, RESULTS};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

// Fastchess writes games in completion order. Match by round and color.
// Return one score per opening in book order, averaged over both colors.
pub fn verify(pgn: &str, fens: &[String], clock: &str) -> Result<Vec<f64>> {
    verify_as(pgn, fens, clock, "Rust")
}

pub fn verify_as(pgn: &str, fens: &[String], clock: &str, player: &str) -> Result<Vec<f64>> {
    let mut points = vec![0.0; fens.len()];
    let mut seen = HashSet::new();
    for game in pgn.split("[Event ").skip(1) {
        let tags: HashMap<_, _> = game
            .lines()
            .skip(1)
            .take_while(|s| !s.is_empty())
            .filter_map(|s| s.strip_prefix('[')?.strip_suffix("\"]")?.split_once(" \""))
            .collect();
        let tag = |name: &str| {
            tags.get(name)
                .copied()
                .with_context(|| format!("missing {name}"))
        };
        let round = tag("Round")?.parse::<usize>()?;
        ensure!(
            (1..=fens.len()).contains(&round) && tag("FEN")? == fens[round - 1],
            "wrong opening in round {round}"
        );
        let white = tag("White")?;
        let black = tag("Black")?;
        ensure!(
            (white == player && black == OPPONENT) || (white == OPPONENT && black == player),
            "wrong engines"
        );
        ensure!(
            seen.insert((round, white)),
            "duplicate game in round {round}"
        );
        let score = match tag("Result")? {
            "1/2-1/2" => 0.5,
            "1-0" if white == player => 1.0,
            "0-1" if black == player => 1.0,
            "1-0" | "0-1" => 0.0,
            result => anyhow::bail!("invalid result {result} in round {round}"),
        };
        points[round - 1] += score / 2.0;
        ensure!(
            tag("TimeControl")? == clock && tag("Termination")? == "normal",
            "invalid game in round {round}"
        );
    }
    ensure!(seen.len() == 2 * fens.len(), "incomplete pairs");
    Ok(points)
}

pub fn history() -> Result<()> {
    if !Path::new(RESULTS).exists() {
        return Ok(());
    }
    let mut reports = Vec::new();
    for entry in fs::read_dir(RESULTS)? {
        let entry = entry?;
        let report = entry.path().join("summary.txt");
        if !entry.path().join("experiment.toml").exists()
            && entry.file_name().to_string_lossy().ends_with("-full")
            && report.is_file()
        {
            reports.push(report);
        }
    }
    reports.sort();
    for report in reports {
        println!("{}", report.display());
        for line in fs::read_to_string(report)?.lines() {
            if line.starts_with("Results of ")
                || line.starts_with("Elo:")
                || line.starts_with("Games:")
            {
                println!("{line}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLOCK: &str = "2+0.05";
    fn verify(pgn: &str, fens: &[String]) -> Result<Vec<f64>> {
        super::verify(pgn, fens, CLOCK)
    }

    fn game(white: &str, black: &str) -> String {
        format!(
            "[Event \"Fastchess Tournament\"]\n[Round \"1\"]\n[White \"{white}\"]\n[Black \"{black}\"]\n[Result \"1-0\"]\n[FEN \"opening\"]\n[Termination \"normal\"]\n[TimeControl \"{CLOCK}\"]\n\n"
        )
    }

    #[test]
    fn each_opening_requires_both_colors() {
        let fens = ["opening".to_string()];
        let first = game("Rust", OPPONENT);
        let second = game(OPPONENT, "Rust");
        assert_eq!(verify(&format!("{second}{first}"), &fens).unwrap(), [0.5]);
        let black_win = second.replace("1-0", "0-1");
        let draw = first.replace("1-0", "1/2-1/2");
        assert_eq!(
            verify(&format!("{black_win}{draw}"), &fens).unwrap(),
            [0.75]
        );
        assert!(verify(&format!("{second}{first}").replacen("1-0", "*", 1), &fens).is_err());
        assert!(verify(&first, &fens).is_err());
        assert!(verify(&first.repeat(2), &fens).is_err());
    }

    #[test]
    fn reject_mismatched_match_conditions() {
        let fens = ["opening".to_string()];
        let pair = game("Rust", OPPONENT) + &game(OPPONENT, "Rust");
        for tag in ["opening", "normal", CLOCK, OPPONENT] {
            assert!(verify(&pair.replacen(tag, "wrong", 1), &fens).is_err());
        }
    }
}
