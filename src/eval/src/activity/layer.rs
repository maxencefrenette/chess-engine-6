//! Dense integer layer. Inputs in [0, 512] times 128 signed 16-bit weights
//! fit exactly in an i32, even at the two extremes.
use super::{HIDDEN, INPUT_SCALE, Row, WEIGHT_SCALE, WIDTH};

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

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub(super) use scalar_inputs as inputs;

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
pub(super) fn scalar_inputs(sums: &[Row; 2], bias: &Row, cross: &Row) -> Inputs {
    // Each channel sees its own activity and a learned contribution from
    // the other side. Pair opposite halves so the two features can differ.
    std::array::from_fn(|side| {
        std::array::from_fn(|i| {
            let own = i32::from(sums[side].0[i]);
            let enemy = i32::from(sums[1 - side].0[i ^ (WIDTH / 2)]);
            let common = i32::from(bias.0[i]) + own;
            let cross = enemy * i32::from(cross.0[i]);
            let scaled = (cross + WEIGHT_SCALE / 2) >> WEIGHT_SCALE.ilog2();
            (common + scaled).clamp(0, INPUT_SCALE) as i16
        })
    })
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
pub(super) fn inputs(sums: &[Row; 2], bias: &Row, cross: &Row) -> Inputs {
    use std::arch::x86_64::*;
    const SHIFT: i32 = WEIGHT_SCALE.ilog2() as i32;
    const { assert!(WIDTH.is_multiple_of(32) && WEIGHT_SCALE == 1 << SHIFT && SHIFT < 15) };
    // AVX2 is enabled at compile time. All loads cast complete arrays by
    // value. The two products and scaled bias together fit in an i32.
    unsafe {
        let mut out = [[0; WIDTH]; 2];
        for i in 0..WIDTH / 16 {
            let load = |r: &Row, j: usize| {
                bytemuck::cast::<[i16; 16], __m256i>(r.0.as_chunks::<16>().0[j])
            };
            // Pair each own and opposite channel for one multiply-add.
            let cross = load(cross, i);
            let bias = load(bias, i);
            let scale = _mm256_set1_epi16(WEIGHT_SCALE as i16);
            let lo = _mm256_unpacklo_epi16(scale, cross);
            let hi = _mm256_unpackhi_epi16(scale, cross);
            // Put bias in the high half and 0x8000 in the low half.
            // Shifting the pair gives bias * WEIGHT_SCALE + WEIGHT_SCALE / 2.
            let round = _mm256_set1_epi16(i16::MIN);
            let bias_lo = _mm256_srai_epi32::<{ 16 - SHIFT }>(_mm256_unpacklo_epi16(round, bias));
            let bias_hi = _mm256_srai_epi32::<{ 16 - SHIFT }>(_mm256_unpackhi_epi16(round, bias));
            for s in 0..2 {
                let own = load(&sums[s], i);
                let other = load(&sums[1 - s], i ^ (WIDTH / 32));
                let sum_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(own, other), lo);
                let sum_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(own, other), hi);
                let v = _mm256_packs_epi32(
                    _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(sum_lo, bias_lo)),
                    _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(sum_hi, bias_hi)),
                );
                out[s].as_chunks_mut::<16>().0[i] = bytemuck::cast(_mm256_min_epi16(
                    _mm256_max_epi16(_mm256_setzero_si256(), v),
                    _mm256_set1_epi16(INPUT_SCALE as i16),
                ));
            }
        }
        out
    }
}

#[test]
fn projection_matches_scalar_across_lanes_and_at_saturation() {
    let extremes = [i16::MIN, i16::MAX, -1, 0, 1, 256, -2048, 2048];
    let row = |offset: usize| {
        Row(std::array::from_fn(|i| {
            extremes[(i + offset) % extremes.len()]
        }))
    };
    for i in 0..8 {
        for j in 0..8 {
            let sums = [row(i), row(j)];
            let bias = row(2 * i + j);
            let cross = row(i + 3 * j);
            assert_eq!(
                inputs(&sums, &bias, &cross),
                scalar_inputs(&sums, &bias, &cross)
            );
        }
    }
    let ramp = Row(std::array::from_fn(|i| i as i16));
    let sums = [ramp, Row([0; WIDTH])];
    let cross = Row([WEIGHT_SCALE as i16; WIDTH]);
    assert_eq!(
        inputs(&sums, &ramp, &cross),
        scalar_inputs(&sums, &ramp, &cross)
    );
}
