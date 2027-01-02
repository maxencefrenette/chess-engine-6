//! Each half of a 128-channel dot product fits in i32. Widen before combining.
use super::{INPUT_SCALE, Row, WEIGHT_SCALE};

const SQUARE_SHIFT: i32 = 5;
const ACTIVATION_SCALE: i32 = (INPUT_SCALE * INPUT_SCALE) >> SQUARE_SHIFT;

type Inputs<const W: usize> = [[i16; W]; 2];
type Weights<const W: usize, const H: usize> = [[[i16; W]; 2]; H];

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub(super) use scalar as apply;

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline]
pub(super) fn scalar<const W: usize, const H: usize>(
    inputs: &Inputs<W>,
    weights: &Weights<W, H>,
) -> [f32; H] {
    std::array::from_fn(|i| {
        inputs
            .as_flattened()
            .iter()
            .zip(weights[i].as_flattened())
            .map(|(&x, &w)| i64::from(x) * i64::from(w))
            .sum::<i64>() as f32
    })
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
pub(super) fn apply<const W: usize, const H: usize>(
    inputs: &Inputs<W>,
    weights: &Weights<W, H>,
) -> [f32; H] {
    use std::arch::x86_64::*;
    const { assert!(W <= 128 && W.is_multiple_of(16) && H.is_multiple_of(4)) };
    // AVX2 is enabled at compile time. Each half reduces four outputs at once.
    unsafe {
        let mut sums = [_mm256_setzero_si256(); H];
        for (i, &chunk) in inputs.as_flattened().as_chunks::<16>().0.iter().enumerate() {
            let x = bytemuck::cast(chunk);
            for (sum, row) in sums.iter_mut().zip(weights) {
                let w = bytemuck::cast(row.as_flattened().as_chunks::<16>().0[i]);
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(x, w));
            }
        }
        let mut result = [0.; H];
        for (out, &[a, b, c, d]) in result
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(sums.as_chunks::<4>().0)
        {
            let pair = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
            let lo = _mm256_castsi256_si128(pair);
            let hi = _mm256_extracti128_si256::<1>(pair);
            if W <= 64 {
                *out = bytemuck::cast(_mm_cvtepi32_ps(_mm_add_epi32(lo, hi)));
            } else {
                let wide = _mm256_add_epi64(_mm256_cvtepi32_epi64(lo), _mm256_cvtepi32_epi64(hi));
                *out = bytemuck::cast::<_, [i64; 4]>(wide).map(|x| x as f32);
            }
        }
        result
    }
}

#[cfg(test)]
#[test]
fn integer_layer_matches_scalar_at_the_limits() {
    check_layer::<32, 4>();
    check_layer::<32, 8>();
    check_layer::<64, 8>();
    check_layer::<64, 16>();
    check_layer::<128, 16>();
}

#[cfg(test)]
fn check_layer<const WIDTH: usize, const H: usize>() {
    let inputs = [[ACTIVATION_SCALE as i16; WIDTH]; 2];
    for weight in [i16::MIN, i16::MAX] {
        let weights = [[[weight; WIDTH]; 2]; H];
        let want = (2 * WIDTH as i64 * i64::from(ACTIVATION_SCALE) * i64::from(weight)) as f32;
        assert_eq!(apply(&inputs, &weights), [want; H]);
        assert_eq!(scalar(&inputs, &weights), [want; H]);
    }
    let inputs: Inputs<WIDTH> =
        std::array::from_fn(|s| std::array::from_fn(|i| (s * WIDTH + i) as i16));
    let weights: Weights<WIDTH, H> = std::array::from_fn(|i| {
        std::array::from_fn(|s| {
            std::array::from_fn(|j| (i * WIDTH + j) as i16 - (s * WIDTH) as i16)
        })
    });
    assert_eq!(apply(&inputs, &weights), scalar(&inputs, &weights));
}

// The rounded 16-bit multiply shifts by 15. Shift the opponent's
// contribution up first and bound it so the product cannot overflow.
const CROSS_SHIFT: i32 = 15 - WEIGHT_SCALE.ilog2() as i32;
const CROSS_LIMIT: i16 = i16::MAX >> CROSS_SHIFT;
const _: () = assert!((WEIGHT_SCALE as u32).is_power_of_two() && CROSS_SHIFT >= 0);

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub(super) use scalar_inputs as inputs;

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
pub(super) fn scalar_inputs<const W: usize>(
    sums: &[Row<W>; 2],
    bias: &Row<W>,
    cross: &Row<W>,
) -> Inputs<W> {
    // Each channel sees its own activity and a learned contribution from
    // the other side. Pair opposite halves so the two features can differ.
    std::array::from_fn(|side| {
        std::array::from_fn(|i| {
            let own = sums[side].0[i];
            let enemy = sums[1 - side].0[i ^ (W / 2)].clamp(-CROSS_LIMIT, CROSS_LIMIT);
            let common = i32::from(own.saturating_add(bias.0[i]));
            let cross = i32::from(enemy) * i32::from(cross.0[i]);
            let scaled = (cross + WEIGHT_SCALE / 2) >> WEIGHT_SCALE.ilog2();
            let v = (common + scaled).clamp(-INPUT_SCALE, INPUT_SCALE);
            ((v * v) >> SQUARE_SHIFT) as i16
        })
    })
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
pub(super) fn inputs<const W: usize>(
    sums: &[Row<W>; 2],
    bias: &Row<W>,
    cross: &Row<W>,
) -> Inputs<W> {
    use std::arch::x86_64::*;
    const { assert!(W.is_multiple_of(32)) };
    // AVX2 is enabled at compile time. All loads cast complete arrays by value.
    unsafe {
        let mut out = [[0; W]; 2];
        for i in 0..W / 16 {
            let load = |r: &Row<W>, j: usize| {
                bytemuck::cast::<[i16; 16], __m256i>(r.0.as_chunks::<16>().0[j])
            };
            let cross = load(cross, i);
            let bias = load(bias, i);
            for s in 0..2 {
                let own = load(&sums[s], i);
                let other = load(&sums[1 - s], i ^ (W / 32));
                let bounded = _mm256_min_epi16(
                    _mm256_set1_epi16(CROSS_LIMIT),
                    _mm256_max_epi16(_mm256_set1_epi16(-CROSS_LIMIT), other),
                );
                let scaled = _mm256_mulhrs_epi16(_mm256_slli_epi16::<CROSS_SHIFT>(bounded), cross);
                let v = _mm256_adds_epi16(_mm256_adds_epi16(own, bias), scaled);
                let v = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_set1_epi16(-INPUT_SCALE as i16), v),
                    _mm256_set1_epi16(INPUT_SCALE as i16),
                );
                out[s].as_chunks_mut::<16>().0[i] =
                    bytemuck::cast(_mm256_srli_epi16::<SQUARE_SHIFT>(_mm256_mullo_epi16(v, v)));
            }
        }
        out
    }
}

#[test]
fn projection_squares_both_polarities_after_clipping() {
    let mut row = Row([0; 32]);
    row.0[..9].copy_from_slice(&[-192, -128, -64, -6, 0, 6, 64, 128, 192]);
    let zero = Row([0; 32]);
    let [us, them] = inputs(&[row, zero], &zero, &zero);
    assert_eq!(&us[..9], &[512, 512, 128, 1, 0, 1, 128, 512, 512]);
    assert_eq!(them, zero.0);
}

#[test]
fn projection_matches_scalar_across_lanes_and_at_saturation() {
    check_inputs::<32>();
    check_inputs::<64>();
    check_inputs::<128>();
}

#[cfg(test)]
fn check_inputs<const WIDTH: usize>() {
    let extremes = [i16::MIN, i16::MAX, -1, 0, 1, 256, -CROSS_LIMIT, CROSS_LIMIT];
    let row = |offset: usize| -> Row<WIDTH> {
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

#[inline]
pub(super) fn readout<const H: usize>(
    hidden: &[f32; H],
    bias: &[f32; H],
    output: &[f32; H],
    offset: f32,
) -> f32 {
    let scale = (ACTIVATION_SCALE * WEIGHT_SCALE) as f32;
    let lanes: [f32; H] =
        std::array::from_fn(|i| (hidden[i] / scale + bias[i]).max(0.) * output[i]);
    let sums: [f32; 4] =
        std::array::from_fn(|i| (1..H / 4).fold(lanes[i], |acc, j| acc + lanes[i + j * 4]));
    offset + ((sums[0] + sums[2]) + (sums[1] + sums[3]))
}
