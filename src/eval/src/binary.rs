//! HCE1 and QLE1 store little-endian i32s in declaration order. Bump the version
//! when reordering features, calibration bins, squares or expert indices.
use crate::{calibration::Calibration, features::EXPERTS, hce::Model, tables::Tables, weights::N};
use anyhow::{Result, ensure};
use bytemuck::Pod;

const SQUARES: usize = size_of::<Tables>() / 4;
const CURVE_VALUES: usize = size_of::<Calibration>() / 4;
const HEADER: [u32; 4] = [
    SQUARES as u32,
    EXPERTS as u32,
    N as u32,
    CURVE_VALUES as u32,
];
const SIZE: usize = 4 * (1 + HEADER.len() + SQUARES + EXPERTS * (N + CURVE_VALUES));

impl<const QUEENLESS: bool> Model<QUEENLESS> {
    const TAG: [u8; 4] = if QUEENLESS { *b"QLE1" } else { *b"HCE1" };

    pub(super) fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == SIZE,
            "expected {SIZE} bytes, got {}",
            bytes.len()
        );
        ensure!(
            bytes.starts_with(&Self::TAG),
            "incompatible HCE feature set"
        );
        let mut words = bytes[4..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_le_bytes(b));
        for expected in HEADER {
            ensure!(
                words.next() == Some(expected as i32),
                "invalid HCE version or dimensions"
            );
        }
        fn read<T: Pod>(value: &mut T, words: &mut impl Iterator<Item = i32>) {
            let dst: &mut [i32] = bytemuck::cast_slice_mut(std::slice::from_mut(value));
            for x in dst {
                *x = words.next().unwrap();
            }
        }
        let mut hce = Self::default();
        read(&mut *hce.tables, &mut words);
        for expert in hce.experts.iter_mut() {
            read(&mut expert.weights, &mut words);
            read(&mut expert.calibration, &mut words);
        }
        Ok(hce)
    }

    #[cfg(any(test, feature = "training"))]
    pub(super) fn encode(&self) -> Vec<u8> {
        fn write<T: Pod>(bytes: &mut Vec<u8>, value: &T) {
            let words: &[i32] = bytemuck::cast_slice(std::slice::from_ref(value));
            bytes.extend(words.iter().flat_map(|v| v.to_le_bytes()));
        }
        let mut bytes = Vec::with_capacity(SIZE);
        bytes.extend(Self::TAG);
        bytes.extend(HEADER.into_iter().flat_map(u32::to_le_bytes));
        write(&mut bytes, &*self.tables);
        for expert in self.experts.iter() {
            write(&mut bytes, &expert.weights);
            write(&mut bytes, &expert.calibration);
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use crate::hce::{Hce, Queenless};

    #[test]
    fn rejects_incompatible_weights() {
        let mut bytes = Hce::default().encode();
        assert!(Hce::decode(&bytes[1..]).is_err());
        assert!(Queenless::decode(&bytes).is_err());
        assert!(Hce::decode(&Queenless::default().encode()).is_err());
        for offset in [3, 4, 8, 12, 16] {
            bytes[offset] ^= 1;
            assert!(Hce::decode(&bytes).is_err());
            bytes[offset] ^= 1;
        }
    }
}
