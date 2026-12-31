//! Small multiples with a shared Elo axis. No plotting runtime needed to refresh them.
use super::{
    Line, MODELS, ValidationMetricExperiment,
    bootstrap::{Bootstrap, Stats},
    metric,
};
use std::fmt::Write;

struct Axis {
    low: f64,
    high: f64,
}
impl Axis {
    fn range(values: impl Iterator<Item = f64>) -> Self {
        let (low, high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        });
        let pad = ((high - low) * 0.05).max(0.0001);
        Self {
            low: low - pad,
            high: high + pad,
        }
    }
    fn map(&self, value: f64) -> f64 {
        (value - self.low) / (self.high - self.low)
    }
    fn tick(&self, i: i32) -> f64 {
        self.low + (self.high - self.low) * f64::from(i) / 4.
    }
}

fn extra_error(experiment: &ValidationMetricExperiment, points: &[(f64, f64)], model: &Line) {
    let extra: Vec<_> = experiment
        .trials
        .iter()
        .zip(points)
        .filter(|(t, _)| !t.extra.is_empty())
        .map(|(trial, &(x, _))| {
            let observed = super::rating(trial.extra.iter().sum(), trial.extra.len());
            (observed - model.predict(x)).powi(2)
        })
        .collect();
    if !extra.is_empty() {
        println!(
            "Extra opening RMSE {:.1} Elo ({} conditions)",
            (extra.iter().sum::<f64>() / extra.len() as f64).sqrt(),
            extra.len()
        );
    }
}

fn panel(
    svg: &mut String,
    experiment: &ValidationMetricExperiment,
    i: usize,
    y: &Axis,
    stats: &Stats,
    draws: &Bootstrap,
) {
    let points: Vec<_> = experiment
        .trials
        .iter()
        .map(|t| (t.metric(i) * super::scale(i), t.rating()))
        .collect();
    let x = Axis::range(points.iter().map(|p| p.0));
    let line = Line {
        slope: stats.lines[i].slope / super::scale(i),
        ..stats.lines[i]
    };
    let px = |v| 66. + 424. * x.map(v);
    let py = |v| 252. - 176. * y.map(v);
    let (title, unit) = metric(i);
    let r2 = line.r2;
    let error = stats.error[i];
    let (rl, rh) = draws.interval(|s| s.lines[i].r2);
    let (el, eh) = draws.interval(|s| s.error[i]);
    let (sl, sh) = draws.interval(|s| s.lines[i].slope / super::scale(i));
    println!(
        "{title}: Elo = {:+.6} × ({unit}) {:+.2}, slope 95% interval [{sl:+.3}, {sh:+.3}]",
        line.slope, line.intercept
    );
    println!(
        "{title}: R² {r2:.3} [{rl:.3}, {rh:.3}], held-out RMSE {error:.1} [{el:.1}, {eh:.1}] Elo"
    );
    extra_error(experiment, &points, &line);
    writeln!(svg,"<text x='24' y='32' class='title'>{title} ({unit})</text>
    <text x='24' y='55' class='stats'>R² {r2:.3} [{rl:.2}, {rh:.2}]</text>
    <text x='494' y='55' text-anchor='end' class='stats'>Error {error:.1} [{el:.1}, {eh:.1}] Elo</text>").unwrap();
    let precision = if unit == "nats" { 3 } else { 1 };
    for j in 0..=4 {
        let (a, b) = (x.tick(j), y.tick(j));
        let (u, v) = (px(a), py(b));
        writeln!(
            svg,
            "<path class='grid' d='M66 {v:.1}h424 M{u:.1} 76v176'/>
        <text x='55' y='{:.1}' text-anchor='end'>{b:.0}</text>
        <text x='{u:.1}' y='275' text-anchor='middle'>{a:.precision$}</text>",
            v + 5.
        )
        .unwrap();
    }
    writeln!(
        svg,
        "<clipPath id='p{i}'><rect x='66' y='76' width='424' height='176'/></clipPath>
    <path clip-path='url(#p{i})' d='M66 {:.2}L490 {:.2}' stroke='#475569' stroke-width='2'/>",
        py(line.predict(x.low)),
        py(line.predict(x.high))
    )
    .unwrap();
    for (a, b) in points {
        writeln!(
            svg,
            "<circle cx='{:.2}' cy='{:.2}' r='5.5' fill='#08796d' stroke='white'><title>{a:.4} {unit} · {b:+.1} Elo</title></circle>",
            px(a), py(b)
        ).unwrap();
    }
}

fn summary(svg: &mut String, stats: &Stats, draws: &Bootstrap) {
    let order = stats.ranking();
    let intervals: [_; MODELS] = std::array::from_fn(|i| draws.interval(|s| s.error[i]));
    let max = intervals.iter().map(|(_, hi)| *hi).fold(1., f64::max);
    let baseline = stats.baseline;
    let (lo, hi) = draws.interval(|s| s.baseline);
    println!("Median-only held-out RMSE {baseline:.1} [{lo:.1}, {hi:.1}] Elo");
    writeln!(svg,"<g transform='translate(30 1370)'><rect width='1060' height='315' rx='14' fill='white'/>
    <text x='24' y='35' class='title'>Held-out prediction error</text>
    <text x='1035' y='35' text-anchor='end'>Median baseline {baseline:.1} [{lo:.1}, {hi:.1}] Elo</text>
    <text x='24' y='65' class='stats'>Lower is better</text>
    <text x='765' y='65' class='stats' text-anchor='end'>Error (Elo)</text>
    <text x='1035' y='65' class='stats' text-anchor='end'>Difference from WDL (Elo)</text>").unwrap();
    for (j, i) in order.into_iter().enumerate() {
        let y = 90 + 29 * j;
        let name = metric(i).0;
        let color = if j == 0 { "#08796d" } else { "#98afc3" };
        let error = stats.error[i];
        let (low, high) = intervals[i];
        let px = |v| 248. + 345. * v / max;
        let (a, b, c) = (px(low), px(high), px(error));
        let delta = error - stats.error[super::WDL];
        let (dl, dh) = draws.interval(|s| s.error[i] - s.error[super::WDL]);
        let comparison = if i == super::WDL {
            "reference".into()
        } else {
            format!("{delta:+.1} [{dl:+.1}, {dh:+.1}]")
        };
        println!("{name} minus WDL: {comparison}");
        writeln!(svg,"<text x='24' y='{y}'>{name}</text>
        <g transform='translate(0 {})'><path d='M{a:.2} 0H{b:.2}' stroke='{color}' stroke-width='4'/><circle cx='{c:.2}' cy='0' r='6' fill='#07586c'/></g>
        <text x='765' y='{y}' text-anchor='end'>{error:.1} [{low:.1}, {high:.1}]</text>
        <text x='1035' y='{y}' text-anchor='end'>{comparison}</text>", y-5).unwrap();
    }
    let (first, second) = (order[0], order[1]);
    let (lo, hi) = draws.interval(|s| s.error[first] - s.baseline);
    println!(
        "{} minus median: {:+.1} [{lo:+.1}, {hi:+.1}] Elo",
        metric(first).0,
        stats.error[first] - stats.baseline
    );
    let (a, b) = draws.interval(|s| s.error[first] - s.error[second]);
    println!(
        "{} minus {}: {:+.1} [{a:+.1}, {b:+.1}] Elo",
        metric(first).0,
        metric(second).0,
        stats.error[first] - stats.error[second]
    );
    svg.push_str("</g>");
}

pub(super) fn render(experiment: &ValidationMetricExperiment, clock: &str) -> String {
    let games = experiment.setup.pairs * 2 * experiment.trials.len();
    let mut svg=format!("<svg xmlns='http://www.w3.org/2000/svg' width='1120' height='1780' viewBox='0 0 1120 1780'>
    <title>How well do validation metrics predict Elo?</title>
    <style>
    text {{font-family:DejaVu Sans,sans-serif;font-size:14px;fill:#465970}}
    .title {{font-weight:bold;font-size:19px;fill:#12243b}}
    .stats {{fill:#036b67;font-weight:bold}}
    .grid {{stroke:#e2e8ef;stroke-width:1}}
    </style>
    <rect width='1120' height='1780' fill='#f2f5f8'/>
    <text x='30' y='45' class='title' style='font-size:30px'>How well do validation metrics predict Elo?</text>
    <text x='30' y='78' style='font-size:17px'>{} test positions   ·   {games} games   ·   {} opening pairs per condition   ·   {}</text>
    <text x='30' y='107'>Vertical axis: Elo relative to Stockfish 19 (unrestricted). Horizontal axis: error on the same test sample, clipped at ±{} cp.</text>",
    experiment.setup.sample.test_positions,experiment.setup.pairs,clock,experiment.setup.sample.limit_cp);
    let mut y = Axis::range(experiment.trials.iter().map(|t| t.rating()));
    y.low = (y.low / 100.).floor() * 100.;
    y.high = (y.high / 100.).ceil() * 100.;
    let ratings = experiment
        .trials
        .iter()
        .map(|t| t.rating())
        .collect::<Vec<_>>();
    let stats = Stats::compute(&experiment.trials, &ratings);
    let draws = Bootstrap::new(&experiment.trials);
    for i in 0..MODELS {
        writeln!(
            svg,
            "<g transform='translate({} {})'><rect width='520' height='294' rx='14' fill='white'/>",
            30 + 540 * (i % 2),
            130 + 310 * (i / 2)
        )
        .unwrap();
        panel(&mut svg, experiment, i, &y, &stats, &draws);
        svg.push_str("</g>\n");
    }
    summary(&mut svg, &stats, &draws);
    svg.push_str("<text x='30' y='1710'>Lines show Theil–Sen fits. Brackets show 95% intervals from 10,000 paired bootstraps over openings.</text>
    <text x='30' y='1735'>R² uses all conditions. Error measures Elo RMSE on unseen noise types. One draw is added per condition.</text>
    <text x='30' y='1760'>The fixed blend adds RMSE in cp to 75 times WDL cross-entropy in nats. Lower values mean smaller errors.</text>
    </svg>\n");
    svg
}
