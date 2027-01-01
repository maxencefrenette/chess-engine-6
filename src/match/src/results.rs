use crate::OPPONENT;
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};

// Fastchess writes games in completion order. Match by round and color.
// Return one score per opening in round order, averaged over both colors.
pub fn verify(pgn: &str, pairs: usize, clock: &str) -> Result<(Vec<String>, Vec<f64>)> {
    verify_as(pgn, pairs, clock, "Rust")
}

pub fn verify_as(
    pgn: &str,
    pairs: usize,
    clock: &str,
    player: &str,
) -> Result<(Vec<String>, Vec<f64>)> {
    let mut fens = vec![String::new(); pairs];
    let mut points = vec![0.0; pairs];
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
        ensure!((1..=pairs).contains(&round), "invalid round {round}");
        let fen = tag("FEN")?;
        let opening = &mut fens[round - 1];
        ensure!(
            !fen.is_empty() && (opening.is_empty() || opening == fen),
            "wrong opening in round {round}"
        );
        if opening.is_empty() {
            fen.clone_into(opening);
        }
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
    ensure!(seen.len() == 2 * pairs, "incomplete pairs");
    Ok((fens, points))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLOCK: &str = "2+0.05";
    fn verify(pgn: &str) -> Result<Vec<f64>> {
        Ok(super::verify(pgn, 1, CLOCK)?.1)
    }

    fn game(white: &str, black: &str) -> String {
        format!(
            "[Event \"Fastchess Tournament\"]\n[Round \"1\"]\n[White \"{white}\"]\n[Black \"{black}\"]\n[Result \"1-0\"]\n[FEN \"opening\"]\n[Termination \"normal\"]\n[TimeControl \"{CLOCK}\"]\n\n"
        )
    }

    #[test]
    fn each_opening_requires_both_colors() {
        let first = game("Rust", OPPONENT);
        let second = game(OPPONENT, "Rust");
        assert_eq!(verify(&format!("{second}{first}")).unwrap(), [0.5]);
        let black_win = second.replace("1-0", "0-1");
        let draw = first.replace("1-0", "1/2-1/2");
        assert_eq!(verify(&format!("{black_win}{draw}")).unwrap(), [0.75]);
        assert!(verify(&format!("{second}{first}").replacen("1-0", "*", 1)).is_err());
        assert!(verify(&first).is_err());
        assert!(verify(&first.repeat(2)).is_err());
    }

    #[test]
    fn reject_mismatched_match_conditions() {
        let pair = game("Rust", OPPONENT) + &game(OPPONENT, "Rust");
        for tag in ["opening", "normal", CLOCK, OPPONENT] {
            assert!(verify(&pair.replacen(tag, "wrong", 1)).is_err());
        }
    }
}
