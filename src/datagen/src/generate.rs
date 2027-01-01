use anyhow::{Context, Result, ensure};
use chess_benchmark::search;
use chess_dataset::parquet::{frame, key, save};
use chess_eval::{EvalBoard, Sample, win_rate_params};
use chess_match::{Challenger, Engines, PEER};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use shakmaty::{EnPassantMode, Position, fen::Fen};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub self_play: bool,
    pub time_control: String,
    pub opening_pairs: usize,
    #[serde(default)]
    min_nodes: u64,
    max_cp: Option<u32>,
    #[serde(default)]
    skip_plies: usize,
    stride: Option<std::num::NonZeroUsize>,
}

pub fn profiles() -> Result<BTreeMap<String, Profile>> {
    let profiles: BTreeMap<String, Profile> =
        toml::from_str(&fs::read_to_string("config/datagen.toml")?)?;
    for (name, p) in &profiles {
        ensure!(
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid profile name {name}"
        );
        ensure!(p.opening_pairs > 0, "opening_pairs must be positive");
        chess_match::canonical_clock(&p.time_control)?;
    }
    Ok(profiles)
}

impl Profile {
    pub fn generate(&self, engines: &Engines, name: &str, base: &Path) -> Result<PathBuf> {
        let settings = toml::to_string(self)?;
        let challenger = if self.self_play {
            Challenger::SelfPlay
        } else {
            Challenger::Runtime {
                weights: base,
                hash: crate::weights_hash(base)?,
            }
        };
        let draw = chess_match::fastchess::Draw::random(self.opening_pairs);
        let root = Path::new("data/datagen").join(name);
        let dir = root.join(draw.seed.to_string());
        fs::create_dir_all(&root)?;
        let work = tempfile::tempdir_in(root)?;
        let games = work.path().join("match");
        let text = engines
            .play(&games, &self.time_control, draw, challenger)?
            .pgn;
        let mut positions = self.extract(&text)?;
        ensure!(
            positions.height() > 0,
            "no usable Stockfish labels for {name}"
        );
        let out = work.path().join("dataset");
        fs::create_dir(&out)?;
        save(&out.join("positions.parquet"), &mut positions)?;
        if !self.self_play {
            save(&out.join("roots.parquet"), &mut replay_roots(&text)?)?;
        }
        fs::write(out.join("profile.toml"), settings)?;
        for file in ["manifest.toml", "summary.txt"] {
            fs::copy(games.join(file), out.join(file))?;
        }
        fs::rename(out, &dir)?;
        println!(
            "{name}: {} unique positions at {}",
            positions.height(),
            dir.display()
        );
        Ok(dir)
    }

    fn extract(&self, text: &str) -> Result<DataFrame> {
        let mut rows = Vec::new();
        let mut players = vec![chess_match::OPPONENT];
        if self.self_play {
            players.push(PEER);
        }
        for player in players {
            search::visit(text, player, |root| {
                let pos = root.position;
                let ply =
                    (pos.fullmoves().get() as usize - 1) * 2 + usize::from(pos.turn().is_black());
                if pos.is_check() || ply < self.skip_plies {
                    return Ok(());
                }
                let Some((cp, nodes)) = annotation(root.details)? else {
                    return Ok(());
                };
                if nodes < self.min_nodes || self.max_cp.is_some_and(|max| cp.unsigned_abs() > max)
                {
                    return Ok(());
                }
                let b = EvalBoard::from(pos.board());
                let sample = Sample {
                    board: b,
                    white_to_move: pos.turn().is_white(),
                    search_cp: cp,
                    units_per_pawn: win_rate_params(&b).0,
                };
                rows.push((root.round, ply, nodes, sample));
                Ok(())
            })?;
        }
        // Fastchess finishes out of order. Keep both colors together, prefer
        // the larger search at a repeated root, and deduplicate evaluator inputs.
        rows.sort_by_key(|&(opening, ply, nodes, s)| {
            (opening, ply, std::cmp::Reverse(nodes), key(&s), s.search_cp)
        });
        let mut seen = HashSet::new();
        rows.retain(|r| seen.insert(key(&r.3)));
        let stride = self.stride.map_or(1, |s| s.get());
        let rows: Vec<_> = rows.into_iter().step_by(stride).collect();
        let mut data = frame(rows.iter().map(|r| r.3))?;
        data.with_column(Column::new(
            "round".into(),
            rows.iter().map(|r| r.0 as u64).collect::<Vec<_>>(),
        ))?;
        data.with_column(Column::new(
            "nodes".into(),
            rows.iter().map(|r| r.2).collect::<Vec<_>>(),
        ))?;
        Ok(data)
    }
}

// Keep Rust search roots in round, color and move order for node-weighted replay.
fn replay_roots(text: &str) -> Result<DataFrame> {
    let mut rows = Vec::new();
    search::visit(text, "Rust", |root| {
        let fen = Fen::from_position(root.position, EnPassantMode::Legal);
        rows.push((
            root.round as u64,
            root.position.turn().is_white(),
            root.index,
            node_count(root.details)?,
            fen.to_string(),
        ));
        Ok(())
    })?;
    rows.sort_unstable();
    Ok(df!(
        "round" => rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        "nodes" => rows.iter().map(|r| r.3).collect::<Vec<_>>(),
        "fen" => rows.into_iter().map(|r| r.4).collect::<Vec<_>>()
    )?)
}

// Fastchess records pawn scores from the searching player's point of view.
fn annotation(details: &str) -> Result<Option<(i32, u64)>> {
    let (score, _) = details.split_once('/').context("missing score")?;
    if score.contains('M') {
        return Ok(None);
    }
    let cp = (score.parse::<f64>()? * 100.).round() as i32;
    Ok(Some((cp, node_count(details)?)))
}

fn node_count(details: &str) -> Result<u64> {
    Ok(details
        .split_once(", n=")
        .context("missing node count")?
        .1
        .split(',')
        .next()
        .unwrap()
        .parse()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAME: &str = r#"[Event "Fastchess Tournament"]
[Round "2"]
[White "SF19-A"]
[Black "SF19"]
[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]

1. e4 {+0.26/12 0.009s, n=220} e5 {-0.10/14 0.014s, n=300}
2. Nf3 {+M3/16 0.007s, n=345}"#;

    fn profile(extra: &str) -> Profile {
        toml::from_str(&format!("time_control='1+0.01'\nopening_pairs=4\n{extra}")).unwrap()
    }

    #[test]
    fn replay_preserves_rust_search_roots() -> Result<()> {
        let roots = replay_roots(&GAME.replace("SF19-A", "Rust"))?;
        assert_eq!(roots.height(), 2);
        assert_eq!(roots.column("round")?.u64()?.get(0), Some(2));
        assert_eq!(roots.column("nodes")?.u64()?.get(1), Some(345));
        let fen = roots.column("fen")?.str()?.get(0).unwrap();
        assert!(fen.contains(" w KQkq "));
        Ok(())
    }

    #[test]
    fn teacher_scores_are_side_relative_and_attached_before_the_move() {
        let data = profile("self_play=false")
            .extract(&GAME.replace("SF19-A", "Rust"))
            .unwrap();
        let rows: Vec<_> = chess_eval::samples(&data).unwrap().collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].search_cp, -10);
        assert!(!rows[0].white_to_move);
        assert_ne!(rows[0].board.pawns & (1 << 28), 0);
        assert_eq!(
            data.column("nodes").unwrap().u64().unwrap().get(0),
            Some(300)
        );
        assert_eq!(data.column("round").unwrap().u64().unwrap().get(0), Some(2));
    }

    #[test]
    fn deduplicates_reversed_games_and_filters_labels() {
        let games = GAME.to_owned()
            + &GAME
                .replace("SF19-A", "x")
                .replace("SF19", "SF19-A")
                .replace('x', "SF19")
                .replace("220", "400")
                .replace("0.26", "0.32");
        let data = profile("self_play=true").extract(&games).unwrap();
        assert_eq!(data.height(), 2);
        assert_eq!(
            chess_eval::samples(&data)
                .unwrap()
                .next()
                .unwrap()
                .search_cp,
            32
        );
        for filter in ["stride=2", "min_nodes=301", "max_cp=20", "skip_plies=1"] {
            assert_eq!(
                profile(&format!("self_play=true\n{filter}"))
                    .extract(&games)
                    .unwrap()
                    .height(),
                1
            );
        }
        assert!(annotation("0.55/13 0.03s").is_err());
        assert!(annotation("-M13/10").unwrap().is_none());
    }
}
