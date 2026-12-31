use crate::{
    games::Engines,
    generate::{self, key},
    sources,
    tree::Tree,
};
use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets};
use chess_eval::Sample;
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub time_control: String,
    pub opening_pairs: usize,
    pub offset: usize,
    external_positions: usize,
    training_positions: usize,
    audit_ms: u32,
    tree: Tree,
}

impl Settings {
    pub fn probe_pairs(&self) -> usize {
        (self.opening_pairs / 4).max(2)
    }
    pub fn load() -> Result<Self> {
        #[derive(Deserialize)]
        struct Root {
            experiments: Experiments,
        }
        #[derive(Deserialize)]
        struct Experiments {
            validation_dataset: Settings,
        }
        let text = fs::read_to_string("config/eval.toml")?;
        let settings = toml::from_str::<Root>(&text)?
            .experiments
            .validation_dataset;
        chess_match::canonical_clock(&settings.time_control)?;
        ensure!(
            settings.opening_pairs >= 2
                && settings.training_positions > 0
                && settings.external_positions > 0
                && settings.audit_ms > 0,
            "invalid trial size"
        );
        Ok(settings)
    }

    // Offsets alone don't rule out the same FEN appearing twice in a book.
    pub fn check_openings(&self, profiles: &BTreeMap<String, generate::Profile>) -> Result<()> {
        let mut seen = HashSet::new();
        let mut check = |n, offset| -> Result<()> {
            for fen in chess_match::openings(n, offset)? {
                let pos = fen.parse::<shakmaty::fen::Fen>()?.into_setup();
                ensure!(
                    seen.insert((pos.board, pos.turn)),
                    "duplicate book opening {fen}"
                );
            }
            Ok(())
        };
        check(
            self.opening_pairs
                .checked_mul(2)
                .and_then(|n| n.checked_add(self.probe_pairs()))
                .context("opening count overflow")?,
            self.offset,
        )?;
        for name in ["fast", "slow", "mixed"] {
            let p = profiles
                .get(name)
                .with_context(|| format!("missing {name} profile"))?;
            ensure!(
                p.self_play == (name != "mixed"),
                "unexpected pairing in {name}"
            );
            check(p.opening_pairs, p.offset)?;
        }
        Ok(())
    }
}

pub struct Candidate {
    pub name: &'static str,
    pub test: Vec<Sample>,
    pub train: Vec<Sample>,
}

impl Candidate {
    pub fn read(name: &'static str, [test, train]: [Vec<Sample>; 2]) -> Self {
        Self { name, test, train }
    }

    fn generated(
        name: &'static str,
        dir: &Path,
        offset: usize,
        high_work: &mut Vec<Sample>,
    ) -> Result<Self> {
        let data = parquet(&dir.join("positions.parquet"))?;
        let ids = data.column("opening")?.u64()?.no_null_iter();
        let nodes = data.column("nodes")?.u64()?.no_null_iter();
        let mut train = Vec::new();
        let mut test = Vec::new();
        let mut work = Vec::new();
        for ((id, n), s) in ids.zip(nodes).zip(chess_eval::samples(&data)?) {
            if (id as usize - offset + 1).is_multiple_of(3) {
                train.push(s);
            } else {
                test.push(s);
                work.push(n);
            }
        }
        // Compare the most expensive quarter of searches within each clock.
        let mut sorted = work.clone();
        sorted.sort_unstable();
        let min = sorted.get(3 * sorted.len() / 4).context("no test games")?;
        high_work.extend(
            test.iter()
                .zip(work)
                .filter(|(_, n)| n >= min)
                .map(|(s, _)| *s),
        );
        Ok(Self { name, test, train })
    }

    pub fn current(count: usize) -> Result<Self> {
        let cfg = Config::sample(Some(count), None)?;
        let mut test = Vec::new();
        let mut train = Vec::new();
        cfg.for_each_batch(&Targets::default(), |batch| {
            let valid = batch.column("validation")?.bool()?.no_null_iter();
            for (s, val) in chess_eval::samples(&batch)?.zip(valid) {
                if val {
                    test.push(s);
                } else {
                    train.push(s);
                }
            }
            Ok(())
        })?;
        ensure!(
            test.len() == cfg.dataset.test_positions && train.len() == count,
            "incomplete binpack sample"
        );
        Ok(Self {
            name: "binpack",
            test,
            train,
        })
    }

    fn subset(&self, name: &'static str, include: impl Fn(&Sample) -> bool) -> Self {
        Self {
            name,
            test: self.test.iter().copied().filter(include).collect(),
            train: Vec::new(),
        }
    }
}

fn parquet(path: &Path) -> Result<DataFrame> {
    let mut data = ParquetReader::new(fs::File::open(path)?).finish()?;
    data.rechunk_mut();
    Ok(data)
}

fn tree_sets(path: &Path) -> Result<Vec<Candidate>> {
    let mut search = Candidate::read("tree", Default::default());
    let mut native = Candidate::read("static", Default::default());
    let mut quiet = Candidate::read("quiet-tree", Default::default());
    for split in ["train", "test"] {
        let data = parquet(&path.join(format!("{split}.parquet")))?;
        let statics = data.column("static_cp")?.i32()?.no_null_iter();
        for (s, score) in chess_eval::samples(&data)?.zip(statics) {
            let other = Sample {
                search_cp: score,
                ..s
            };
            if split == "train" {
                search.train.push(s);
                native.train.push(other);
            } else {
                search.test.push(s);
                native.test.push(other);
                if (score - s.search_cp).abs() <= 40 {
                    quiet.test.push(s);
                }
            }
        }
    }
    let close = search.subset("close-tree", |s| s.search_cp.abs() <= 160);
    Ok(vec![search, native, quiet, close])
}

pub fn collect(engines: &Engines, settings: &Settings, base: &Path) -> Result<Vec<Candidate>> {
    let profiles = generate::profiles()?;
    settings.check_openings(&profiles)?;
    let mut sets = vec![Candidate::current(settings.training_positions)?];
    for name in ["fishnet", "analysis", "t91"] {
        sets.push(Candidate::read(
            name,
            sources::load(name, settings.external_positions, settings.audit_ms)?,
        ));
    }
    let mut high_work = Candidate::read("high-work", Default::default());
    for name in ["fast", "slow", "mixed"] {
        let profile = &profiles[name];
        let dir = profile.generate(engines, name, base)?;
        sets.push(Candidate::generated(
            name,
            &dir,
            profile.offset,
            &mut high_work.test,
        )?);
        if name == "mixed" {
            sets.extend(tree_sets(&settings.tree.generate(&dir, base)?)?);
        }
    }
    sets.push(high_work);
    sets.push(sets[0].subset("no-check", |s| !in_check(s)));
    sets.push(sets[0].subset("close-binpack", |s| s.search_cp.abs() <= 160));
    sets.push(sets[0].subset("middlegame", |s| {
        (s.board.white | s.board.black).count_ones() >= 17
    }));
    let mut contested = Candidate::read("contested", Default::default());
    for set in &sets {
        if matches!(set.name, "fast" | "slow" | "mixed") {
            contested.test.extend(
                set.test
                    .iter()
                    .filter(|s| s.search_cp.abs() <= 160)
                    .copied(),
            );
        }
    }
    sets.push(contested);
    let mut mix = Candidate::read("hybrid", Default::default());
    for set in &sets {
        if matches!(set.name, "fast" | "t91" | "tree" | "analysis") {
            let mut rows = set.test.clone();
            fastrand::Rng::with_seed(137).shuffle(&mut rows);
            mix.test.extend(rows.into_iter().take(8192));
        }
    }
    sets.push(mix);
    separate(&mut sets, settings.training_positions);
    for set in &sets {
        ensure!(!set.test.is_empty(), "no test rows for {}", set.name);
        println!(
            "{}: {} test / {} fine-tune",
            set.name,
            set.test.len(),
            set.train.len()
        );
    }
    Ok(sets)
}

// Filtering across sources also catches transpositions and duplicated
// positions with different castling rights unseen by the Rust evaluator.
pub fn separate(sets: &mut [Candidate], count: usize) {
    let valid: HashSet<_> = sets.iter().flat_map(|s| s.test.iter().map(key)).collect();
    for set in sets {
        let mut seen = HashSet::new();
        set.train
            .retain(|s| !valid.contains(&key(s)) && seen.insert(key(s)));
        fastrand::Rng::with_seed(728).shuffle(&mut set.train);
        set.train.truncate(count);
    }
}

// The Stockfish adapter only calls static evaluation outside check.
fn in_check(s: &Sample) -> bool {
    use shakmaty::{Bitboard, Color, Square, attacks};
    let b = s.board;
    let (us, them, turn) = if s.white_to_move {
        (b.white, b.black, Color::White)
    } else {
        (b.black, b.white, Color::Black)
    };
    let king = Square::new((b.kings & us).trailing_zeros());
    let occupied = Bitboard(us | them);
    let attacks = attacks::rook_attacks(king, occupied).0 & (b.rooks | b.queens)
        | attacks::bishop_attacks(king, occupied).0 & (b.bishops | b.queens)
        | attacks::knight_attacks(king).0 & b.knights
        | attacks::pawn_attacks(turn, king).0 & b.pawns;
    attacks & them != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_eval::EvalBoard;

    fn position(fen: &str) -> Sample {
        let pos = fen.parse::<shakmaty::fen::Fen>().unwrap().into_setup();
        Sample {
            board: EvalBoard::from(&pos.board),
            white_to_move: pos.turn.is_white(),
            search_cp: 10,
            units_per_pawn: 300.,
        }
    }

    #[test]
    fn checks_are_relative_to_the_side_to_move() {
        for fen in [
            "k7/8/8/8/8/8/4r3/4K3 w - -",
            "4k3/3P4/8/8/8/8/8/K7 b - -",
            "k7/8/8/8/8/3n4/8/4K3 w - -",
        ] {
            let mut s = position(fen);
            assert!(in_check(&s));
            s.white_to_move = !s.white_to_move;
            assert!(!in_check(&s));
        }
    }

    #[test]
    fn rejects_transpositions_in_other_sources_even_when_targets_differ() {
        let a = position("k7/8/8/8/8/8/8/K7 w - -");
        let b = Sample {
            white_to_move: false,
            ..a
        };
        let mut sets = [
            Candidate::read("a", [vec![a], vec![]]),
            Candidate::read("b", [vec![], vec![Sample { search_cp: 23, ..a }, b, b]]),
        ];
        separate(&mut sets, 10);
        assert_eq!(sets[1].train.len(), 1);
        assert_eq!(key(&sets[1].train[0]), key(&b));
    }
}
