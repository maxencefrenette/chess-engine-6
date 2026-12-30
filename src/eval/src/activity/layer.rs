//! Dense integer layer. Inputs in [0, 512] times 128 signed 16-bit weights
//! fit exactly in an i32, even at the two extremes.
use super::{HIDDEN, WIDTH};

type Inputs = [[i16; WIDTH]; 2];
type Weights = [[[i16; 2]; HIDDEN]; WIDTH];

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub(super) use scalar as apply;

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline]
pub(super) fn scalar(inputs: &Inputs, weights: &Weights) -> [i32; HIDDEN] {
    let mut sums = [0; HIDDEN];
    for (pair, row) in inputs.as_flattened().as_chunks::<2>().0.iter().zip(weights) {
        for (sum, &[a, b]) in sums.iter_mut().zip(row) {
            *sum += i32::from(pair[0]) * i32::from(a) + i32::from(pair[1]) * i32::from(b);
        }
    }
    sums
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
pub(super) fn apply(inputs: &Inputs, weights: &Weights) -> [i32; HIDDEN] {
    use std::arch::x86_64::*;
    // These instructions are only compiled into builds targeting AVX2.
    // Cast whole arrays by value so no alignment assumptions are necessary.
    unsafe {
        let mut sums = [_mm256_setzero_si256(); HIDDEN / 8];
        for (&pair, row) in inputs.as_flattened().as_chunks::<2>().0.iter().zip(weights) {
            let x = _mm256_set1_epi32(bytemuck::cast(pair));
            for (sum, &block) in sums.iter_mut().zip(row.as_chunks::<8>().0) {
                let product = _mm256_madd_epi16(x, bytemuck::cast(block));
                *sum = _mm256_add_epi32(*sum, product);
            }
        }
        bytemuck::cast(sums)
    }
}

#[cfg(test)]
#[test]
fn integer_layer_matches_scalar_at_the_limits() {
    let inputs = [[super::INPUT_SCALE as i16; WIDTH]; 2];
    for weight in [i16::MIN, i16::MAX] {
        let weights = [[[weight; 2]; HIDDEN]; WIDTH];
        let want = 2 * WIDTH as i32 * super::INPUT_SCALE * i32::from(weight);
        assert_eq!(apply(&inputs, &weights), [want; HIDDEN]);
        assert_eq!(scalar(&inputs, &weights), [want; HIDDEN]);
    }
    let inputs = std::array::from_fn(|s| std::array::from_fn(|i| (s * WIDTH + i) as i16));
    let weights = std::array::from_fn(|i| std::array::from_fn(|j| [i as i16, -(j as i16)]));
    assert_eq!(apply(&inputs, &weights), scalar(&inputs, &weights));
}
