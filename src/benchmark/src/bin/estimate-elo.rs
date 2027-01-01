use anyhow::{Context, Result};
use chess_benchmark::Calibration;

fn main() -> Result<()> {
    let changes: Vec<_> = std::env::args().skip(1).collect();
    let calibration = Calibration::load()?;
    if changes.is_empty() {
        println!(
            "Validation WDL cross-entropy: {:+.2} Elo/nat",
            calibration.elo_per_wdl_nat
        );
        println!(
            "Evaluation latency: {:+.2} Elo per 100 ns/eval",
            100. * calibration.elo_per_eval_ns
        );
        return Ok(());
    }
    let [wdl, ns] = changes.as_slice() else {
        anyhow::bail!(
            "expected changes in validation WDL cross-entropy (nats) and latency (ns/eval)"
        );
    };
    calibration.report(
        wdl.parse().context("invalid WDL cross-entropy change")?,
        ns.parse().context("invalid latency change")?,
    )?;
    Ok(())
}
