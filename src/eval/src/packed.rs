use std::io::{Error, ErrorKind, Result};

const MAGIC: &[u8; 7] = b"CEWGT01";
pub(crate) const HEADER: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingMetadata {
    pub warm: bool,
    pub positions: u64,
    /// Wall time attributed to this file across all training steps.
    pub elapsed_ns: u64,
}

impl TrainingMetadata {
    #[cfg(feature = "training")]
    pub fn after_step(previous: Option<Self>, positions: u64, elapsed_ns: u64) -> Result<Self> {
        let prior = previous.map_or(0, |m| m.elapsed_ns);
        Ok(Self {
            warm: previous.is_some(),
            positions,
            elapsed_ns: prior.checked_add(elapsed_ns).ok_or_else(|| {
                Error::new(ErrorKind::InvalidData, "cumulative training time overflow")
            })?,
        })
    }

    #[cfg(feature = "training")]
    pub(crate) fn encode(self) -> [u8; HEADER] {
        let mut header = [0; HEADER];
        header[..7].copy_from_slice(MAGIC);
        header[7] = self.warm as u8;
        header[8..16].copy_from_slice(&self.positions.to_le_bytes());
        header[16..].copy_from_slice(&self.elapsed_ns.to_le_bytes());
        header
    }

    pub fn read(bytes: &[u8]) -> Result<Self> {
        if bytes.len() <= HEADER || !bytes.starts_with(MAGIC) || bytes[7] > 1 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "invalid checkpoint header",
            ));
        }
        Ok(Self {
            warm: bytes[7] == 1,
            positions: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            elapsed_ns: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        })
    }
}

/// Serialized weights before compression, excluding the training header.
#[cfg(any(test, feature = "runtime-weights"))]
pub fn uncompressed_weight_bytes(bytes: &[u8]) -> Result<u64> {
    bytes
        .get(HEADER..)
        .and_then(|frame| {
            zstd::zstd_safe::get_frame_content_size(frame)
                .ok()
                .flatten()
        })
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "missing uncompressed weight size"))
}

pub fn unpack(bytes: &[u8]) -> Result<(TrainingMetadata, Vec<u8>)> {
    let metadata = TrainingMetadata::read(bytes)?;
    // At most 65,536 rows of 64 bytes plus the bitmap and dense layer.
    Ok((metadata, zstd::bulk::decompress(&bytes[HEADER..], 5 << 20)?))
}

#[cfg(feature = "training")]
#[test]
fn warm_steps_inherit_elapsed_time_only() {
    let cold = TrainingMetadata::after_step(None, 100, 17).unwrap();
    assert!(!cold.warm);
    let warm = TrainingMetadata::after_step(Some(cold), 50, 12).unwrap();
    let next = TrainingMetadata::after_step(Some(warm), 20, 4).unwrap();
    assert!(next.warm);
    assert_eq!((next.elapsed_ns, next.positions), (33, 20));
    assert!(TrainingMetadata::after_step(Some(next), 1, u64::MAX).is_err());
}
