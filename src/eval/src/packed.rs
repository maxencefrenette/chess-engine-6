use std::io::{Error, ErrorKind, Result};

const MAGIC: &[u8; 7] = b"CEWGT01";
pub(crate) const HEADER: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainingMetadata {
    pub warm: bool,
    pub positions: u64,
    pub elapsed_ns: u64,
}

impl TrainingMetadata {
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

pub fn unpack(bytes: &[u8]) -> Result<(TrainingMetadata, Vec<u8>)> {
    let metadata = TrainingMetadata::read(bytes)?;
    // At most 65536 rows of 128 bytes plus the dense layer.
    Ok((metadata, zstd::bulk::decompress(&bytes[HEADER..], 9 << 20)?))
}
