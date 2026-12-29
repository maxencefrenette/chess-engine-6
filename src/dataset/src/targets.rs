use anyhow::{Result, ensure};
use chess_eval::{BUCKETS, EvalBoard};

/// Empty selects every evaluator, including the exact endgames.
#[derive(Default)]
pub struct Targets(Vec<String>);

impl Targets {
    pub fn from_args(task: &str) -> Result<Option<Self>> {
        let names: Vec<_> = std::env::args().skip(1).collect();
        let exact = if task == "mae" {
            &["draw", "kpk"][..]
        } else {
            &[]
        };
        if names == ["--list"] || names == ["--help"] || names == ["-h"] {
            println!("mise run {task} [evaluators...]");
            for name in BUCKETS.iter().chain(exact) {
                println!("{name}");
            }
            return Ok(None);
        }
        for name in &names {
            ensure!(
                BUCKETS.contains(&name.as_str()) || exact.contains(&name.as_str()),
                "Unknown {task} evaluator '{name}'. Run mise run {task} -- --list"
            );
        }
        if !names.is_empty() {
            println!("Evaluators: {}", names.join(", "));
        }
        Ok(Some(Self(names)))
    }

    pub(super) fn matches(&self, board: &EvalBoard) -> bool {
        if self.0.is_empty() {
            return true;
        }
        let name = match board.training_bucket() {
            Some(i) => BUCKETS[i],
            None if board.pawns == 0 => "draw",
            None => "kpk",
        };
        self.0.iter().any(|target| target == name)
    }

    pub(super) fn candidate(&self, family: &str, n: u32) -> bool {
        self.0.is_empty() || self.0.iter().any(|target| candidate(target, family, n))
    }
}

// Conservative file and row-group pruning. The engine still routes each row.
// In particular the dedicated material files can also contain pawnless endings.
fn candidate(name: &str, family: &str, n: u32) -> bool {
    let other = family.starts_with("other");
    match name {
        "kpk" => family == "pawns" && n == 3,
        "draw" => match family {
            "pawns" => n == 2,
            "bvb" => n == 4,
            _ => other && (3..=20).contains(&n),
        },
        "pawns" => family == "pawns" && n >= 4,
        "rooks" => family == "rvr" && n >= 5,
        "bvb-same" | "bvb-opposite" => family == "bvb" && n >= 5,
        "bvn" | "nvn" => family == name && n >= 5,
        "opening" => other && n >= 25,
        name if name.starts_with("endgame/") => {
            n <= 8
                && (other
                    || match family {
                        "bvb" | "bvn" | "nvn" | "rvr" => {
                            n == 4 && name == "endgame/equal-gap0-3-0p"
                        }
                        "qvq" => match name {
                            "endgame/equal-gap0-3-0p" => n == 4,
                            "endgame/equal-gap0-3-2p" => n == 6,
                            "endgame/equal-gap0-3-3pplus" => n == 8,
                            "endgame/unequal-gap0-1-3pluspq" => n == 5 || n == 7,
                            "endgame/unequal-gap2plus-rookless-2p" => n == 6,
                            "endgame/unequal-gap2plus-rookless-3pplus" => n >= 7,
                            _ => false,
                        },
                        _ => false,
                    })
        }
        _ => {
            (other || (family == "qvq" && n <= 20))
                && match name {
                    "hce/09-10-gap0-1" => (9..=10).contains(&n),
                    "hce/11-12-gap0-1" => (11..=12).contains(&n),
                    "hce/13-14-gap0-1" => (13..=14).contains(&n),
                    "hce/15-16-gap0-1" => (15..=16).contains(&n),
                    "hce/09-16-gap2plus-even" => (9..=16).contains(&n) && n.is_multiple_of(2),
                    "hce/09-16-gap2plus-odd" => (9..=16).contains(&n) && !n.is_multiple_of(2),
                    "hce/17-18-gap0-1" => (17..=18).contains(&n),
                    "hce/19-20-gap0-1" => (19..=20).contains(&n),
                    "hce/21-22-gap0-1" => (21..=22).contains(&n),
                    "hce/23-24-gap0-1" => (23..=24).contains(&n),
                    "hce/17-20-gap2plus" => (17..=20).contains(&n),
                    "hce/21-24-gap2plus" => (21..=24).contains(&n),
                    "hce/17-24-gap0-1-flanks" => (17..=24).contains(&n),
                    "hce/25-32-unequal-material" | "hce/25-32-equal-material" => n >= 25,
                    _ => true,
                }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family;

    #[test]
    fn every_trainable_evaluator_has_candidate_files() {
        for name in BUCKETS {
            assert!(
                (2..=32).any(|n| [
                    0,
                    0x0001_0001,
                    0x0010_0001,
                    0x0010_0010,
                    0x0100_0100,
                    0x1000_1000,
                    0x1222_1222
                ]
                .into_iter()
                .any(|key| candidate(name, family(key, n), n))),
                "{name}"
            );
        }
    }

    #[test]
    fn shared_files_require_exact_routing() {
        let targets = Targets(vec!["bvb-same".into()]);
        let mut board = EvalBoard {
            white: 1 | 1 << 8 | 1 << 2,
            black: 1 << 63 | 1 << 61,
            kings: 1 | 1 << 63,
            pawns: 1 << 8,
            bishops: 1 << 2 | 1 << 61,
            knights: 0,
            rooks: 0,
            queens: 0,
        };
        assert!(targets.candidate("bvb", 5));
        assert!(!targets.candidate("bvn", 5));
        assert!(targets.matches(&board));
        board.bishops ^= 1 << 61 | 1 << 60;
        board.black ^= 1 << 61 | 1 << 60;
        assert!(!targets.matches(&board));
        assert!(!targets.candidate("bvb", 4));
        assert!(candidate("endgame/equal-gap0-3-0p", "bvb", 4));
    }
}
