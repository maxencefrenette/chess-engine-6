use crate::games::{Engines, PEER, weights_hash};
use anyhow::{Context, Result, ensure};
use chess_benchmark::search;
use chess_eval::{EvalBoard, Sample, win_rate_params};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use shakmaty::Position;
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
    pub offset: usize,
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
        ensure!(
            p.opening_pairs > 0 && p.offset.checked_add(p.opening_pairs).is_some(),
            "invalid opening range"
        );
        chess_match::canonical_clock(&p.time_control)?;
    }
    Ok(profiles)
}

impl Profile {
    pub fn generate(&self, engines: &Engines, name: &str, base: &Path) -> Result<PathBuf> {
        let settings = toml::to_string(self)?;
        let weights = (!self.self_play).then_some(base);
        let mut hash = blake3::Hasher::new();
        hash.update(settings.as_bytes())
            .update(engines.sf_hash.as_bytes());
        if let Some(dir) = weights {
            hash.update(engines.rust_hash.as_bytes())
                .update(weights_hash(dir)?.as_bytes());
        }
        let dir = PathBuf::from("data/datagen")
            .join(name)
            .join(&hash.finalize().to_hex()[..16]);
        engines.play(
            &dir,
            &self.time_control,
            self.offset,
            self.opening_pairs,
            weights,
        )?;
        let mut frame = self.extract(&fs::read_to_string(dir.join("games.pgn"))?)?;
        ensure!(frame.height() > 0, "no usable Stockfish labels for {name}");
        fs::write(dir.join("profile.toml"), &settings)?;
        let path = dir.join("positions.parquet");
        save(&path, &mut frame)?;
        println!(
            "{name}: {} unique positions at {}",
            frame.height(),
            path.display()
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
                rows.push((root.round + self.offset - 1, ply, nodes, sample));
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
            "opening".into(),
            rows.iter().map(|r| r.0 as u64).collect::<Vec<_>>(),
        ))?;
        data.with_column(Column::new(
            "nodes".into(),
            rows.iter().map(|r| r.2).collect::<Vec<_>>(),
        ))?;
        Ok(data)
    }
}

pub fn save(path: &Path, data: &mut DataFrame) -> Result<()> {
    let mut out = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    ParquetWriter::new(&mut out).finish(data)?;
    out.persist(path)?;
    Ok(())
}

pub fn key(s: &Sample) -> ([u64; 4], bool) {
    let b = s.board;
    (
        [
            b.white,
            b.pawns | b.bishops | b.queens,
            b.knights | b.bishops | b.kings,
            b.rooks | b.queens | b.kings,
        ],
        s.white_to_move,
    )
}

pub fn frame(rows: impl ExactSizeIterator<Item = Sample>) -> Result<DataFrame> {
    let mut masks = std::array::from_fn::<_, 4, _>(|_| Vec::with_capacity(rows.len()));
    let mut turn = Vec::with_capacity(rows.len());
    let mut score = Vec::with_capacity(rows.len());
    let mut units = Vec::with_capacity(rows.len());
    for s in rows {
        let (bits, white) = key(&s);
        for (dest, mask) in masks.iter_mut().zip(bits) {
            dest.push(mask);
        }
        turn.push(white);
        score.push(s.search_cp);
        units.push(s.units_per_pawn);
    }
    let [white, low, mid, high] = masks;
    Ok(
        df!("white"=>white, "low"=>low, "mid"=>mid, "high"=>high, "white_to_move"=>turn, "search_cp"=>score, "units_per_pawn"=>units)?,
    )
}

// Fastchess records pawn scores from the searching player's point of view.
fn annotation(details: &str) -> Result<Option<(i32, u64)>> {
    let (score, _) = details.split_once('/').context("missing score")?;
    if score.contains('M') {
        return Ok(None);
    }
    let cp = (score.parse::<f64>()? * 100.).round() as i32;
    let nodes = details
        .split_once(", n=")
        .context("missing node count")?
        .1
        .split(',')
        .next()
        .unwrap()
        .parse()?;
    Ok(Some((cp, nodes)))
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
        toml::from_str(&format!(
            "time_control='1+0.01'\nopening_pairs=4\noffset=10\n{extra}"
        ))
        .unwrap()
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
        assert_eq!(
            data.column("opening").unwrap().u64().unwrap().get(0),
            Some(11)
        );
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
