pub fn unpack(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    // At most 65536 rows of 128 bytes plus the dense layer.
    zstd::bulk::decompress(bytes, 9 << 20)
}
