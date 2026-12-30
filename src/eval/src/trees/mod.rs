//! Symmetric boosted trees. A single split per level lets us use the
//! comparisons as the bits of a leaf index.
mod binary;
#[cfg(feature = "training")]
mod train;

const DEPTH: usize = 8;
const LEAVES: usize = 1 << DEPTH;
const BINS: usize = 32;

fn score_bin(score: i32) -> usize {
    ((score.unsigned_abs() / 32) as usize).min(BINS - 1)
}

#[derive(Clone, Copy)]
struct Tree {
    splits: [(u8, i8); DEPTH],
    values: [i16; LEAVES],
}
impl Tree {
    fn leaf<const N: usize>(&self, x: &[i8; N]) -> usize {
        let mut index = 0;
        for (feature, cut) in self.splits {
            index = index * 2 + usize::from(x[feature as usize] > cut);
        }
        index
    }
}

#[derive(Clone)]
pub(crate) struct Ensemble<const N: usize, const TREES: usize> {
    trees: Box<[Tree]>,
    curve: [i16; BINS],
}

impl<const N: usize, const TREES: usize> Default for Ensemble<N, TREES> {
    fn default() -> Self {
        const {
            assert!(N > 0 && N <= 256 && TREES > 0);
        }
        let tree = Tree {
            splits: [(0, 0); DEPTH],
            values: [0; LEAVES],
        };
        Self {
            trees: vec![tree; TREES].into_boxed_slice(),
            curve: [0; BINS],
        }
    }
}

impl<const N: usize, const TREES: usize> Ensemble<N, TREES> {
    fn raw(&self, x: &[i8; N]) -> i32 {
        self.trees
            .iter()
            .map(|tree| i32::from(tree.values[tree.leaf(x)]))
            .sum()
    }

    pub(crate) fn score(&self, x: &[i8; N]) -> i32 {
        let score = self.raw(x);
        score.signum() * i32::from(self.curve[score_bin(score)])
    }
}

// Features may be oriented toward the side to move or toward a fixed
// piece. Apply the same sign to the search target as to the prediction.
#[cfg(feature = "training")]
pub(crate) fn train<M: crate::Evaluator, const N: usize, const T: usize>(
    model: &mut M,
    samples: &polars_core::prelude::DataFrame,
    limit: i32,
    config: &crate::TrainingConfig,
    extract: impl Fn(&crate::EvalBoard, bool) -> ([i8; N], i32),
    current: impl FnOnce(&M) -> &Ensemble<N, T>,
    wrap: impl FnOnce(Ensemble<N, T>) -> M,
) -> anyhow::Result<crate::TrainingLoss> {
    let before = crate::total_error(model, samples, limit)?;
    let Some(sample) = crate::sample::samples(samples)?.next() else {
        return Ok(crate::TrainingLoss {
            before,
            after: before,
        });
    };
    let rows: Vec<_> = crate::sample::samples(samples)?
        .map(|s| {
            let (x, sign) = extract(&s.board, s.white_to_move);
            (
                x,
                sign * (f64::from(s.search_cp.clamp(-limit, limit)) * s.units_per_pawn / 100.)
                    .round() as i32,
            )
        })
        .collect();
    let candidate = wrap(current(model).fit(rows, &config.trees, |bin| {
        crate::sample::fit_endgame_score(bin, sample.units_per_pawn, sample.wdl_scale())
    }));
    let after = crate::total_error(&candidate, samples, limit)?;
    if after < before {
        *model = candidate;
    }
    Ok(crate::TrainingLoss {
        before,
        after: before.min(after),
    })
}
