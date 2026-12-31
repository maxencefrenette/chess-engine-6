use std::io::Result;

#[cfg(any(test, feature = "runtime-weights"))]
pub fn uncompressed_weight_bytes(bytes: &[u8]) -> Result<u64> {
    zstd::zstd_safe::get_frame_content_size(bytes)
        .ok()
        .flatten()
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "missing uncompressed weight size",
            )
        })
}

pub fn unpack(bytes: &[u8]) -> Result<Vec<u8>> {
    // At most 65,536 rows of 64 bytes plus the bitmap and dense layer.
    zstd::bulk::decompress(bytes, 5 << 20)
}
