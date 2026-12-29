use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    env,
    fs::{self, File},
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::Command,
};

const RESULTS: &str = "bench/results";
const BOOK: &str = "UHO_Lichess_4852_v1.epd";
const BASELINE: &str = "stockfish-linux-x86-64-universal";
const ELO: u16 = 2500;
const CLOCK: &str = "3+0.03";

fn output(cmd: &mut Command) -> Result<String> {
    let out = cmd.output().with_context(|| format!("starting {cmd:?}"))?;
    ensure!(
        out.status.success(),
        "{cmd:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8(out.stdout)?.trim_end().to_owned())
}

fn openings(pairs: usize) -> Result<Vec<String>> {
    let file = File::open(format!("vendor/books/{BOOK}.zip")).context("run mise run bench-book")?;
    let mut zip = zip::ZipArchive::new(file)?;
    let lines = BufReader::new(zip.by_name(BOOK)?)
        .lines()
        .take(pairs)
        .collect::<io::Result<Vec<_>>>()?;
    ensure!(lines.len() == pairs, "PAIRS exceeds the opening book");
    Ok(lines)
}

// One allowed logical CPU per physical core, respecting the container's cpuset.
fn cores() -> Result<Vec<String>> {
    let status = fs::read_to_string("/proc/self/status")?;
    let allowed = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
        .context("missing CPU affinity")?;
    let mut seen = HashSet::new();
    let mut cpus = Vec::new();
    for range in allowed.trim().split(',') {
        let (lo, hi) = range.split_once('-').unwrap_or((range, range));
        for cpu in lo.parse::<usize>()?..=hi.parse()? {
            let siblings = fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))?;
            if seen.insert(siblings) {
                cpus.push(cpu.to_string());
            }
        }
    }
    ensure!(!cpus.is_empty(), "no available cores");
    Ok(cpus)
}

pub fn run() -> Result<()> {
    for key in ["CONCURRENCY", "NODES", "SF_NODES", "TC", "SF_ELO"] {
        ensure!(
            env::var_os(key).is_none(),
            "only PAIRS can be set, remove {key}"
        );
    }
    let pairs: usize = env::var("PAIRS")
        .unwrap_or_else(|_| "100".into())
        .parse()
        .context("invalid PAIRS")?;
    ensure!(
        (1..=2_632_036).contains(&pairs),
        "PAIRS must be in 1..=2632036"
    );
    fs::create_dir_all(RESULTS)?;
    let lock = File::create(format!("{RESULTS}/match.lock"))?;
    lock.try_lock().context("a benchmark is already running")?;

    let cpus = cores()?;
    let baseline = env::split_paths(&env::var_os("PATH").context("missing PATH")?)
        .map(|p| p.join(BASELINE))
        .find(|p| p.is_file())
        .context("install Stockfish with mise install")?
        .canonicalize()?;
    let fens = openings(pairs)?;
    let revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let status = output(Command::new("git").args(["status", "--short"]))?;
    let dirty = if status.is_empty() { "" } else { "-dirty" };
    let date = output(Command::new("date").args(["-u", "+%Y%m%dT%H%M%SZ"]))?;
    let prefix = format!("{date}-{}{dirty}-elo{ELO}-", &revision[..7]);
    let dir = tempfile::Builder::new()
        .prefix(&prefix)
        .tempdir_in(RESULTS)?
        .keep();
    println!("Match files: {}", dir.display());
    fs::write(dir.join("openings.epd"), fens.join("\n") + "\n")?;
    fs::copy("build/stockfish-rust", dir.join("Rust"))?;
    let version = output(Command::new("fastchess").arg("-version"))?;
    let hashes = output(
        Command::new("sha256sum")
            .current_dir(&dir)
            .arg("Rust")
            .arg(&baseline)
            .arg("openings.epd"),
    )?;
    let opponent = format!("SF19-Elo{ELO}");
    let list = cpus.join(",");
    fs::write(
        dir.join("manifest.txt"),
        format!(
            "{revision}\n{status}\n{version}\nCPUs {list}, TC {CLOCK}, opponent {opponent}\nBook: {BOOK}, first {pairs} positions\n{hashes}\n"
        ),
    )?;

    let mut cmd = Command::new("fastchess");
    cmd.current_dir(&dir)
        .args(["-engine", "cmd=./Rust", "name=Rust"])
        .args([
            "-engine",
            &format!("cmd={}", baseline.display()),
            &format!("name={opponent}"),
            "option.UCI_LimitStrength=true",
            &format!("option.UCI_Elo={ELO}"),
        ])
        .args([
            "-each",
            "proto=uci",
            &format!("tc={CLOCK}"),
            "option.Threads=1",
            "option.Hash=16",
            "option.Ponder=false",
        ])
        .args([
            "-openings",
            "file=openings.epd",
            "format=epd",
            "order=sequential",
        ])
        .args([
            "-rounds",
            &pairs.to_string(),
            "-games",
            "2",
            "-concurrency",
            &cpus.len().to_string(),
            "-use-affinity",
            &list,
        ])
        .args([
            "-pgnout",
            "file=games.pgn",
            "-ratinginterval",
            "20",
            "-report",
            "penta=true",
        ]);
    let summary = play(cmd, &dir, &opponent)?;
    verify(
        &fs::read_to_string(dir.join("games.pgn"))?,
        &fens,
        &opponent,
    )?;
    ensure!(
        summary
            .lines()
            .any(|s| s.starts_with(&format!("Games: {},", 2 * pairs))),
        "incomplete Fastchess report"
    );
    let report = dir.join("summary.txt");
    fs::write(&report, summary)?;
    println!("Verified {pairs} pairs. Summary: {}", report.display());
    Ok(())
}

fn play(mut cmd: Command, dir: &Path, opponent: &str) -> Result<String> {
    let mut log = File::create(dir.join("match.log"))?;
    let (reader, writer) = io::pipe()?;
    cmd.stdout(writer.try_clone()?).stderr(writer);
    let mut child = cmd.spawn()?;
    drop(cmd);
    let mut summary = String::new();
    for line in BufReader::new(reader).lines() {
        let line = line?;
        writeln!(log, "{line}")?;
        // The strength limiter deliberately picks alternatives to the top PV.
        if (line.starts_with("Warning; Bestmove does not match beginning of last PV")
            && line.ends_with(opponent))
            || ["Info;", "Position;", "Moves;"]
                .iter()
                .any(|p| line.starts_with(p))
        {
            continue;
        }
        let text = if line.starts_with("Elo: -inf") || line.starts_with("Elo: inf") {
            "Elo: no finite estimate (one side scored zero)"
        } else {
            &line
        };
        println!("{text}");
        if text.starts_with("Results of ") {
            summary.clear();
        }
        if ["Results of ", "Elo:", "LOS:", "Games:", "Ptnml"]
            .iter()
            .any(|p| text.starts_with(p))
        {
            summary.push_str(text);
            summary.push('\n');
        }
    }
    ensure!(child.wait()?.success(), "Fastchess failed, see match.log");
    Ok(summary)
}

// Fastchess writes one tag block per game. Parallel games may finish out of order.
fn verify(pgn: &str, fens: &[String], opponent: &str) -> Result<()> {
    let mut seen = HashSet::new();
    for game in pgn.split("[Event ").skip(1) {
        let tag = |name: &str| {
            let prefix = format!("[{name} \"");
            game.lines()
                .skip(1)
                .take_while(|s| !s.is_empty())
                .find_map(|s| s.strip_prefix(&prefix)?.strip_suffix("\"]"))
                .with_context(|| format!("missing {name}"))
        };
        let round = tag("Round")?.parse::<usize>()?;
        ensure!(
            (1..=fens.len()).contains(&round) && tag("FEN")? == fens[round - 1],
            "wrong opening in round {round}"
        );
        let white = tag("White")?;
        let black = tag("Black")?;
        ensure!(
            (white == "Rust" && black == opponent) || (white == opponent && black == "Rust"),
            "wrong engines"
        );
        ensure!(
            seen.insert((round, white)),
            "duplicate game in round {round}"
        );
        ensure!(
            tag("TimeControl")? == CLOCK && tag("Termination")? == "normal",
            "invalid game in round {round}"
        );
    }
    ensure!(seen.len() == 2 * fens.len(), "incomplete pairs");
    Ok(())
}

pub fn history() -> Result<()> {
    if !Path::new(RESULTS).exists() {
        return Ok(());
    }
    let mut reports = Vec::<PathBuf>::new();
    for entry in fs::read_dir(RESULTS)? {
        let entry = entry?;
        let report = entry.path().join("summary.txt");
        if entry.file_name().to_string_lossy().contains("-elo") && report.is_file() {
            reports.push(report);
        }
    }
    reports.sort();
    for report in reports {
        println!("{}", report.display());
        for line in fs::read_to_string(report)?.lines() {
            if line.starts_with("Results of ")
                || line.starts_with("Elo:")
                || line.starts_with("Games:")
            {
                println!("{line}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(white: &str, black: &str) -> String {
        format!(
            "[Event \"Fastchess Tournament\"]\n[Round \"1\"]\n[White \"{white}\"]\n[Black \"{black}\"]\n[FEN \"opening\"]\n[Termination \"normal\"]\n[TimeControl \"{CLOCK}\"]\n\n"
        )
    }

    #[test]
    fn each_opening_requires_both_colors() {
        let fens = ["opening".to_string()];
        let first = game("Rust", "SF");
        let second = game("SF", "Rust");
        assert!(verify(&format!("{second}{first}"), &fens, "SF").is_ok());
        assert!(verify(&first, &fens, "SF").is_err());
        assert!(verify(&first.repeat(2), &fens, "SF").is_err());
    }

    #[test]
    fn reject_mismatched_match_conditions() {
        let fens = ["opening".to_string()];
        let pair = game("Rust", "SF") + &game("SF", "Rust");
        for tag in ["opening", "normal", CLOCK, "SF"] {
            assert!(verify(&pair.replacen(tag, "wrong", 1), &fens, "SF").is_err());
        }
    }
}
