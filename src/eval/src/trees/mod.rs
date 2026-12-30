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
    pub(crate) fn score(&self, x: &[i8; N]) -> i32 {
        let score: i32 = self
            .trees
            .iter()
            .map(|tree| i32::from(tree.values[tree.leaf(x)]))
            .sum();
        score.signum() * i32::from(self.curve[score_bin(score)])
    }
}
