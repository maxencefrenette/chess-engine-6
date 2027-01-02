//! Perturb the FFI result only in the dedicated experiment build.
use crate::EvalBoard;
#[cfg(feature = "training")]
pub use crate::activity::ablation::Ablation;
use std::{
    hint::spin_loop,
    sync::LazyLock,
    time::{Duration, Instant},
};

static SETTINGS: LazyLock<(String, i32, Duration)> = LazyLock::new(|| {
    let noise = std::env::var("CHESS_EVAL_NOISE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .expect("invalid CHESS_EVAL_NOISE");
    let nanos = std::env::var("CHESS_EVAL_DELAY_NS")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .expect("invalid CHESS_EVAL_DELAY_NS");
    let kind = std::env::var("CHESS_EVAL_NOISE_KIND").unwrap_or_else(|_| "uniform".into());
    (kind, noise, Duration::from_nanos(nanos))
});

// A position always gets the same uniform offset, including on transposition.
// Include the hash cost in the control as well.
fn position_hash(b: &EvalBoard, white: bool) -> u64 {
    let mut x = u64::from(white);
    for bits in [
        b.white, b.black, b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings,
    ] {
        x = (x.rotate_left(23) ^ bits).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x
}

/// The same deterministic perturbation runs in search and on the validation sample.
/// Thresholds and additive levels are in Stockfish internal units.
pub fn noisy_score(b: &EvalBoard, white: bool, score: i32, kind: &str, level: i32) -> i32 {
    let x = std::hint::black_box(position_hash(b, white));
    let uniform = (((x >> 32) * (2 * level + 1) as u64) >> 32) as i32 - level;
    score
        + match kind {
            "uniform" => uniform,
            "rare" => {
                if x & 15 == 0 {
                    uniform
                } else {
                    0
                }
            }
            "near" => {
                if score.abs() <= 300 {
                    uniform
                } else {
                    0
                }
            }
            "far" => {
                if score.abs() > 300 {
                    uniform
                } else {
                    0
                }
            }
            "bishop" => {
                let balance = (b.bishops & b.white).count_ones() as i32
                    - (b.bishops & b.black).count_ones() as i32;
                level * if white { balance } else { -balance }
            }
            "compress" => -score * level / 100,
            "expand" => score * level / 100,
            _ => panic!("unknown noise kind {kind}"),
        }
}

pub(super) fn perturb(b: &EvalBoard, white: bool, score: i32) -> i32 {
    let (kind, level, delay) = &*SETTINGS;
    let value = noisy_score(b, white, score, kind, *level);
    wait(*delay);
    value
}

pub fn wait(delay: Duration) {
    if !delay.is_zero() {
        let start = Instant::now();
        while start.elapsed() < delay {
            spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    #[test]
    fn offset_is_bounded_and_stable_across_calls() {
        let b = board("4k2r/6p1/8/1P6/8/8/5P2/1R2K3");
        let noise = |b: &EvalBoard, side, level| noisy_score(b, side, 0, "uniform", level);
        assert_eq!(noise(&b, true, 0), 0);
        let offset = noise(&b, true, 160);
        assert!((-160..=160).contains(&offset));
        assert_ne!(offset, noise(&b, false, 160));
        assert_eq!(offset, noise(&b, true, 160));
    }

    #[test]
    fn noise_regions_are_complementary_and_bias_is_side_relative() {
        let b = board("4k2r/6p1/8/1P6/8/1B6/5P2/1R2K3");
        for score in [-301, -300, 0, 300, 301] {
            let noisy = |kind| noisy_score(&b, true, score, kind, 120);
            if score.abs() <= 300 {
                assert_eq!(noisy("near"), noisy("uniform"));
                assert_eq!(noisy("far"), score);
            } else {
                assert_eq!(noisy("far"), noisy("uniform"));
                assert_eq!(noisy("near"), score);
            }
        }
        assert_eq!(noisy_score(&b, true, 10, "bishop", 120), 130);
        assert_eq!(noisy_score(&b, false, 10, "bishop", 120), -110);
        assert_eq!(noisy_score(&b, false, -200, "expand", 25), -250);
        assert_eq!(noisy_score(&b, true, 200, "compress", 50), 100);
    }

    #[test]
    fn rare_noise_leaves_most_positions_unchanged() {
        let mut b = board("4k2r/6p1/8/1P6/8/8/5P2/1R2K3");
        let mut changed = 0;
        for i in 0..1024 {
            b.white = i;
            let score = noisy_score(&b, true, 0, "rare", 1000);
            if score != 0 {
                changed += 1;
                assert_eq!(score, noisy_score(&b, true, 0, "uniform", 1000));
            }
        }
        assert!((30..100).contains(&changed));
    }

    #[test]
    fn delay_consumes_at_least_the_requested_interval() {
        let delay = Duration::from_micros(2);
        let start = Instant::now();
        wait(delay);
        assert!(start.elapsed() >= delay);
    }
}
