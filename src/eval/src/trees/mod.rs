//! Symmetric boosted trees. A single split per level lets us use the
//! comparisons as the bits of a leaf index.
mod binary;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod simd;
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
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    packed: Option<Box<simd::Splits>>,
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
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            packed: None,
            trees: vec![tree; TREES].into_boxed_slice(),
            curve: [0; BINS],
        }
    }
}

impl<const N: usize, const TREES: usize> Ensemble<N, TREES> {
    fn pack_splits(&mut self) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            self.packed = simd::Splits::new::<N>(&self.trees);
        }
    }

    fn raw(&self, x: &[i8; N]) -> i32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if let Some(pack) = &self.packed {
            let indices = pack.leaves(x);
            return self
                .trees
                .iter()
                .zip(indices)
                .map(|(tree, i)| i32::from(tree.values[usize::from(i)]))
                .sum();
        }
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

pub(super) trait TreeFeatures<const N: usize>: Send + Sync {
    const TAG: &'static [u8; 4];
    // Orient the target and the prediction toward the same side.
    fn extract(board: &crate::EvalBoard, white: bool) -> ([i8; N], i32);
}

#[derive(Clone, Default)]
pub(super) struct TreeEvaluator<F, const N: usize, const T: usize>(
    Ensemble<N, T>,
    std::marker::PhantomData<F>,
);

impl<F: TreeFeatures<N>, const N: usize, const T: usize> TreeEvaluator<F, N, T> {
    fn decode(bytes: &[u8]) -> anyhow::Result<Self> {
        Ok(Self(
            Ensemble::decode(F::TAG, bytes)?,
            std::marker::PhantomData,
        ))
    }

    #[cfg(any(test, feature = "training"))]
    pub(super) fn encode(&self) -> Vec<u8> {
        self.0.encode(F::TAG)
    }
}

impl<F: TreeFeatures<N>, const N: usize, const T: usize> crate::Evaluator
    for TreeEvaluator<F, N, T>
{
    fn eval(&self, board: &crate::EvalBoard, white: bool) -> i32 {
        let (x, sign) = F::extract(board, white);
        self.0.score(&x) * sign
    }

    #[cfg(feature = "training")]
    fn prepare_training<'a>(
        &'a mut self,
        id: crate::EvaluatorId,
        batch: &mut crate::TrainingBatch<'a>,
    ) {
        batch.cpu.push((id, self));
    }

    crate::persistence::weight_io!();
}
#[cfg(feature = "training")]
impl<F: TreeFeatures<N>, const N: usize, const T: usize> crate::CpuTrainer
    for TreeEvaluator<F, N, T>
{
    fn training_parameters(&self, config: &crate::TrainingConfig) -> anyhow::Result<toml::Table> {
        let mut parameters = toml::Table::try_from(&config.trees)?;
        parameters.extend(toml::toml! { method = "trees" depth = (DEPTH) trees = (T) });
        Ok(parameters)
    }

    fn train_cpu(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        config: &crate::TrainingConfig,
    ) -> anyhow::Result<()> {
        let before = crate::total_error(self, samples, limit)?;
        let Some(sample) = crate::sample::samples(samples)?.next() else {
            return Ok(());
        };
        let rows: Vec<_> = crate::sample::samples(samples)?
            .map(|s| {
                let (x, sign) = F::extract(&s.board, s.white_to_move);
                (
                    x,
                    sign * (f64::from(s.search_cp.clamp(-limit, limit)) * s.units_per_pawn / 100.)
                        .round() as i32,
                )
            })
            .collect();
        let candidate = Self(
            self.0.fit(rows, &config.trees, |bin| {
                crate::sample::fit_endgame_score(bin, sample.units_per_pawn, sample.wdl_scale())
            }),
            std::marker::PhantomData,
        );
        let after = crate::total_error(&candidate, samples, limit)?;
        if after < before {
            *self = candidate;
        }
        Ok(())
    }
}
