use anyhow::{Result, bail, ensure};

mod bench;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let task = args.next();
    ensure!(args.next().is_none(), "unexpected task arguments");
    match task.as_deref() {
        Some("header") => {
            cbindgen::Builder::new()
                .with_src("crates/eval/src/lib.rs")
                .with_language(cbindgen::Language::Cxx)
                .with_pragma_once(true)
                .generate()?
                .write_to_file("build/chess_eval.h");
            Ok(())
        }
        Some("bench") => bench::run(),
        Some("history") => bench::history(),
        _ => bail!("expected header, bench or history"),
    }
}
