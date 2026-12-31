//! Gather all 128 split features with byte shuffles. Each group produces
//! four leaf indices by comparing against the thresholds in parallel.
use super::Tree;

const BLOCKS: usize = 7;

#[derive(Clone)]
#[repr(align(32))]
pub(super) struct Splits {
    selectors: [[[u8; 32]; 4]; BLOCKS],
    cuts: [[i8; 32]; 4],
}

impl Splits {
    pub(super) fn new<const N: usize>(trees: &[Tree]) -> Option<Box<Self>> {
        if trees.len() != 16 || N > 16 * BLOCKS {
            return None;
        }
        // High bit set makes VPSHUFB return zero for the other blocks.
        let mut result = Box::new(Self {
            selectors: [[[128; 32]; 4]; BLOCKS],
            cuts: [[0; 32]; 4],
        });
        for (i, tree) in trees.iter().enumerate() {
            for (bit, &(feature, cut)) in tree.splits.iter().rev().enumerate() {
                let lane = 8 * (i % 4) + bit;
                result.selectors[feature as usize / 16][i / 4][lane] = feature % 16;
                result.cuts[i / 4][lane] = cut;
            }
        }
        Some(result)
    }

    #[inline]
    pub(super) fn leaves<const N: usize>(&self, x: &[i8; N]) -> [u8; 16] {
        use std::arch::x86_64::*;
        let mut padded = [0i8; BLOCKS * 16];
        padded[..N].copy_from_slice(x);
        // SAFETY: AVX2 is enabled at compile time. Cast whole arrays by value.
        unsafe {
            let mut inputs = [_mm256_setzero_si256(); 4];
            for (block, selectors) in padded
                .as_chunks::<16>()
                .0
                .iter()
                .zip(&self.selectors)
                .take(N.div_ceil(16))
            {
                let source = _mm256_broadcastsi128_si256(bytemuck::cast(*block));
                for (input, &mask) in inputs.iter_mut().zip(selectors) {
                    *input =
                        _mm256_or_si256(*input, _mm256_shuffle_epi8(source, bytemuck::cast(mask)));
                }
            }
            let mut leaves = [0; 4];
            for i in 0..4 {
                let greater = _mm256_cmpgt_epi8(inputs[i], bytemuck::cast(self.cuts[i]));
                leaves[i] = _mm256_movemask_epi8(greater);
            }
            bytemuck::cast(leaves)
        }
    }
}

#[test]
fn byte_shuffles_match_scalar_splits() {
    use super::{DEPTH, Ensemble};
    fn check<const N: usize>() {
        let mut model = Ensemble::<N, 16>::default();
        for (i, tree) in model.trees.iter_mut().enumerate() {
            for j in 0..DEPTH {
                let k = i * DEPTH + j;
                tree.splits[j] = (((13 * k) % N) as u8, (17 * k) as i8);
            }
            tree.values = std::array::from_fn(|j| (i * 31 + j) as i16);
        }
        model.pack_splits();
        for i in 0..256 {
            let x: [i8; N] = std::array::from_fn(|j| (j * 73 + i) as i8);
            let leaves = model.packed.as_ref().unwrap().leaves(&x);
            for (tree, leaf) in model.trees.iter().zip(leaves) {
                assert_eq!(usize::from(leaf), tree.leaf(&x));
            }
        }
    }
    check::<69>();
    check::<104>();
    check::<112>();
}
