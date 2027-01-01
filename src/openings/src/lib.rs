use anyhow::{Context, Result, ensure};
use std::{env, fs, io, path::PathBuf, process::Command};

pub const BOOK: &str = "UHO_Lichess_4852_v1.epd";
pub const REVISION: &str = "221d01bda37e5378544665be046ba9bfe78ff30a";
const SHA256: &str = "4e298f11e8acfa106babe02968f2e61582145e7874c59284690b20b9650e0e07";

pub fn path() -> Result<PathBuf> {
    let cache = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| env::home_dir().map(|p| p.join(".cache")))
        .context("missing home directory")?
        .join("openings")
        .join(REVISION);
    let path = cache.join(BOOK);
    if !path.is_file() {
        fs::create_dir_all(&cache)?;
        let url = format!(
            "https://raw.githubusercontent.com/official-stockfish/books/{REVISION}/{BOOK}.zip"
        );
        let archive = tempfile::NamedTempFile::new_in(&cache)?;
        let status = Command::new("curl")
            .args(["-fsSL", &url, "-o"])
            .arg(archive.path())
            .status()?;
        ensure!(status.success(), "failed to download {url}");
        let checksum = Command::new("sha256sum").arg(archive.path()).output()?;
        ensure!(
            checksum.status.success() && checksum.stdout.starts_with(SHA256.as_bytes()),
            "opening book checksum mismatch"
        );
        let mut zip = zip::ZipArchive::new(archive)?;
        let mut epd = tempfile::NamedTempFile::new_in(&cache)?;
        io::copy(&mut zip.by_name(BOOK)?, &mut epd)?;
        epd.persist(&path)?;
    }
    Ok(path)
}
