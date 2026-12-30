//! Expand checkpoints at build time so search can use read-only, file-backed
//! rows directly. Runtime-weight tools and tests need no local checkpoints.
#[path = "src/packed.rs"]
mod packed;
use std::{env, fs, io, path::Path};

fn expand(src: &Path, dest: &Path) -> io::Result<()> {
    fs::create_dir_all(dest)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let output = dest.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            expand(&path, &output)?;
        } else if path.extension().is_some_and(|ext| ext == "bin") {
            let bytes = fs::read(&path)?;
            let raw = packed::unpack(&bytes)
                .unwrap_or_else(|e| panic!("invalid weights at {}: {e}", path.display()));
            fs::write(output, raw)?;
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=src/packed.rs");
    if env::var_os("CARGO_FEATURE_RUNTIME_WEIGHTS").is_some() {
        return Ok(());
    }
    println!("cargo:rerun-if-changed=../../weights");
    let out = Path::new(&env::var_os("OUT_DIR").unwrap()).join("weights");
    // Never embed stale files when a registered checkpoint was deleted.
    if out.exists() {
        fs::remove_dir_all(&out)?;
    }
    let weights = Path::new("../../weights");
    if weights.exists() {
        expand(weights, &out)?;
    }
    Ok(())
}
