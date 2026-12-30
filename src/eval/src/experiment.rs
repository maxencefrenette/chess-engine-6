//! Perturb the FFI result only in the dedicated experiment build.
use crate::EvalBoard;
use std::{
    hint::spin_loop,
    sync::LazyLock,
    time::{Duration, Instant},
};

static SETTINGS: LazyLock<(i32, Duration)> = LazyLock::new(|| {
    let noise = std::env::var("CHESS_EVAL_NOISE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .expect("invalid CHESS_EVAL_NOISE");
    let nanos = std::env::var("CHESS_EVAL_DELAY_NS")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .expect("invalid CHESS_EVAL_DELAY_NS");
    (noise, Duration::from_nanos(nanos))
});

// A position always gets the same uniform offset, including on transposition.
// Compute the same hash for the control so noise adds no extra work.
pub fn noise(b: &EvalBoard, white: bool, amplitude: i32) -> i32 {
    let mut x = u64::from(white);
    for bits in [
        b.white, b.black, b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings,
    ] {
        x = (x.rotate_left(23) ^ bits).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((x >> 32) * (2 * amplitude + 1) as u64) >> 32) as i32 - amplitude
}

pub(super) fn perturb(b: &EvalBoard, white: bool, score: i32) -> i32 {
    let (amplitude, delay) = *SETTINGS;
    let value = score + noise(b, white, amplitude);
    wait(delay);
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
        assert_eq!(noise(&b, true, 0), 0);
        let offset = noise(&b, true, 160);
        assert!((-160..=160).contains(&offset));
        assert_ne!(offset, noise(&b, false, 160));
        assert_eq!(offset, noise(&b, true, 160));
    }

    #[test]
    fn delay_consumes_at_least_the_requested_interval() {
        let delay = Duration::from_micros(2);
        let start = Instant::now();
        wait(delay);
        assert!(start.elapsed() >= delay);
    }
}
