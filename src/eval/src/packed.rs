//! The file is one Zstandard frame containing the original little-endian
//! weights. Uncompressed checkpoints remain valid for incremental migration.
use std::{borrow::Cow, io};

pub fn unpack(bytes: &[u8]) -> io::Result<Cow<'_, [u8]>> {
    if !bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        return Ok(Cow::Borrowed(bytes));
    }
    // Feature ids are u16. Even the largest table has at most 65536
    // 128-byte rows plus a small dense layer.
    zstd::bulk::decompress(bytes, 9 << 20).map(Cow::Owned)
}
