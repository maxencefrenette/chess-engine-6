use crate::{EvalBoard, Evaluator};
#[cfg(feature = "frames")]
use polars_core::prelude::*;

#[derive(Clone, Copy)]
pub struct Sample {
    pub board: EvalBoard,
    pub white_to_move: bool,
    pub search_cp: i32,
    pub units_per_pawn: f64,
}

impl Sample {
    #[cfg(test)]
    pub(super) fn test(fen: &str, search_cp: i32) -> Self {
        let (board, white_to_move) = crate::bitboard::position(fen);
        Self {
            board,
            white_to_move,
            search_cp,
            units_per_pawn: 300.0,
        }
    }

    pub fn from_units(
        board: EvalBoard,
        white_to_move: bool,
        score: i32,
        units_per_pawn: f64,
    ) -> Self {
        Self {
            board,
            white_to_move,
            search_cp: to_cp(score, units_per_pawn),
            units_per_pawn,
        }
    }

    pub fn clipped_scores(&self, score: i32, limit: i32) -> (i32, i32) {
        (
            self.search_cp.clamp(-limit, limit),
            to_cp(score, self.units_per_pawn).clamp(-limit, limit),
        )
    }

    pub fn wdl_scale(&self) -> f64 {
        self.units_per_pawn / win_rate_params(&self.board).1
    }

    pub fn cross_entropy(&self, evaluator: &(impl Evaluator + ?Sized), limit: i32) -> f64 {
        let (target, prediction) =
            self.clipped_scores(evaluator.eval(&self.board, self.white_to_move), limit);
        wdl_cross_entropy(target, prediction, self.wdl_scale())
    }
}

// Stockfish 19 UCIEngine::to_cp and win_rate_params in vendor/Stockfish/src/uci.cpp.
pub fn win_rate_params(b: &EvalBoard) -> (f64, f64) {
    let material = b.pawns.count_ones()
        + 3 * (b.knights | b.bishops).count_ones()
        + 5 * b.rooks.count_ones()
        + 9 * b.queens.count_ones();
    let m = f64::from(material.clamp(17, 78)) / 58.0;
    let a = ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212;
    let b = ((5.93832785 * m + 15.61267078) * m - 30.57816876) * m + 69.63866711;
    (a, b)
}

// Stockfish's unrounded WDL probabilities. Scale is the logistic slope per pawn.
fn wdl(cp: f64, scale: f64) -> [f64; 3] {
    let win = |v: f64| 1. / (1. + (scale * (1. - v / 100.)).exp());
    let (w, l) = (win(cp), win(-cp));
    [w, (1. - w - l).max(0.), l]
}

pub fn wdl_cross_entropy(target: i32, prediction: i32, scale: f64) -> f64 {
    -wdl(target.into(), scale)
        .into_iter()
        .zip(wdl(prediction.into(), scale))
        .map(|(p, q)| p * q.max(1e-15).ln())
        .sum::<f64>()
}

// Slope and curvature of cross-entropy with respect to the prediction in pawns.
// As in wdl_cross_entropy, the two input scores are in centipawns.
#[cfg(all(test, feature = "training"))]
pub(crate) fn derivatives(target: f64, prediction: f64, scale: f64) -> (f64, f64) {
    wdl_derivatives(wdl(target, scale), prediction, scale)
}

#[cfg(feature = "training")]
fn wdl_derivatives([pw, _, pl]: [f64; 3], prediction: f64, scale: f64) -> (f64, f64) {
    let [w, _, l] = wdl(prediction, scale);
    let slope = scale * ((w - pw) * (1. - pl) - (l - pl) * (1. - pw));
    let curvature = scale * scale * (w * (1. - w) * (1. - pl) + l * (1. - l) * (1. - pw));
    (slope, curvature)
}

// Pawn-only and rook-vs-minor positions share the material floor of 17.
// Fit one engine score to the bin's mean distribution. The derivative is
// monotone, so bisection finds the minimum without rescanning the samples.
#[cfg(feature = "training")]
pub(crate) fn fit_endgame_score(targets: &[i32], units_per_pawn: f64, scale: f64) -> i16 {
    let cp = |units: i32| f64::from(units) * 100. / units_per_pawn;
    let mut mean = [0.; 3];
    for &target in targets {
        for (sum, p) in mean.iter_mut().zip(wdl(cp(target), scale)) {
            *sum += p;
        }
    }
    mean.iter_mut().for_each(|x| *x /= targets.len() as f64);
    let (mut lo, mut hi) = (i32::from(i16::MIN), i32::from(i16::MAX));
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if wdl_derivatives(mean, cp(mid) + 50. / units_per_pawn, scale).0 < 0. {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo as i16
}

pub(super) fn to_cp(score: i32, units_per_pawn: f64) -> i32 {
    (100.0 * f64::from(score) / units_per_pawn).round() as i32
}

/// Borrow the columns of a single contiguous position batch.
#[cfg(feature = "frames")]
pub fn boards(
    data: &DataFrame,
) -> anyhow::Result<impl ExactSizeIterator<Item = (EvalBoard, bool)> + '_> {
    let turns = data.column("white_to_move")?.bool()?;
    anyhow::ensure!(turns.null_count() == 0, "null side to move");
    let bits = |name| data.column(name)?.u64()?.cont_slice();
    let white = bits("white")?;
    let low = bits("low")?;
    let mid = bits("mid")?;
    let high = bits("high")?;
    Ok((0..data.height()).map(move |i| {
        let white_to_move = turns.get(i).unwrap();
        let (a, b, c) = (low[i], mid[i], high[i]);
        // Codes 1..6 are pawn, knight, bishop, rook, queen and king.
        let board = EvalBoard {
            white: white[i],
            black: (a | b | c) & !white[i],
            pawns: a & !(b | c),
            knights: b & !(a | c),
            bishops: a & b,
            rooks: c & !(a | b),
            queens: a & c,
            kings: b & c,
        };
        (board, white_to_move)
    }))
}

#[cfg(feature = "frames")]
pub fn samples(data: &DataFrame) -> anyhow::Result<impl ExactSizeIterator<Item = Sample> + '_> {
    let targets = data.column("search_cp")?.i32()?.cont_slice()?;
    let units = data.column("units_per_pawn")?.f64()?.cont_slice()?;
    Ok(boards(data)?
        .enumerate()
        .map(move |(i, (board, white_to_move))| Sample {
            board,
            white_to_move,
            search_cp: targets[i],
            units_per_pawn: units[i],
        }))
}

#[cfg(feature = "training")]
pub fn total_error(
    evaluator: &(impl Evaluator + ?Sized),
    data: &DataFrame,
    limit: i32,
) -> anyhow::Result<f64> {
    if data.height() == 0 {
        return Ok(0.);
    }
    Ok(samples(data)?
        .map(|s| s.cross_entropy(evaluator, limit))
        .sum())
}

#[cfg(all(test, feature = "training"))]
pub(super) fn test_frame(fen: &str, targets: &[i32]) -> DataFrame {
    let (b, turn) = crate::bitboard::position(fen);
    let n = targets.len();
    df!("white"=>vec![b.white;n], "low"=>vec![b.pawns|b.bishops|b.queens;n],
        "mid"=>vec![b.knights|b.bishops|b.kings;n], "high"=>vec![b.rooks|b.queens|b.kings;n], "white_to_move"=>vec![turn;n],
        "search_cp"=>targets, "units_per_pawn"=>vec![300.0;n])
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(i32);
    impl Evaluator for Fixed {
        fn eval(&self, _: &EvalBoard, _: bool) -> i32 {
            self.0
        }
    }

    #[test]
    fn clips_both_scores_before_wdl_conversion() {
        let sample = Sample::test("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 600);
        assert_eq!(sample.clipped_scores(2000, 300), (300, 300));
        assert_eq!(sample.clipped_scores(-2000, 200), (200, -200));
        assert!(sample.cross_entropy(&Fixed(2000), 300) < sample.cross_entropy(&Fixed(-2000), 300));
    }

    #[cfg(feature = "training")]
    #[test]
    fn wdl_derivatives_match_finite_differences() {
        for (target, pred) in [(100, -25), (-40, 80), (300, 300)] {
            let loss = |cp| wdl_cross_entropy(target, cp, 4.);
            let numerical = (loss(pred + 1) - loss(pred - 1)) * 50.;
            let (slope, curvature) = derivatives(target.into(), pred.into(), 4.);
            assert!((slope - numerical).abs() < 0.001);
            let second = (loss(pred + 1) - 2. * loss(pred) + loss(pred - 1)) * 10000.;
            assert!((curvature - second).abs() < 0.001);
        }
    }
}
