use super::Point;
use chess_calibration::Fit;
use std::fmt::Write;

// Plot the measured delays. The band is pointwise uncertainty in mean Elo.
pub(super) fn render(points: &[Point], fit: &Fit, clock: &str) -> String {
    let games: usize = points.iter().map(|p| p.games).sum();
    let end = points.iter().map(|p| p.ns).fold(0., f64::max);
    let step = 10_f64.powf((end / 4.).log10().floor());
    let step = (end / 4. / step).floor().max(1.) * step;
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for p in points {
        let margin = 1.96 * fit.prediction_se(p.ns).unwrap_or_default();
        low = low.min(p.elo).min(fit.predict(p.ns) - margin);
        high = high.max(p.elo).max(fit.predict(p.ns) + margin);
    }
    let tick = ((high - low) / 50.).ceil().max(1.) * 10.;
    low = ((low - 0.18 * tick) / tick).floor() * tick;
    high = ((high + 0.18 * tick) / tick).ceil() * tick;
    let x = |ns: f64| 104. + 790. * ns / end;
    let y = |elo: f64| 504. - 342. * (elo - low) / (high - low);
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="960" height="592" viewBox="0 0 960 592" role="img" aria-labelledby="title desc">
<title id="title">Evaluation latency and playing strength</title>
<desc id="desc">Elo against Stockfish 19 by measured delay. Estimated change {:+.2} Elo per 100 ns.</desc>
<style>
text {{font-family:DejaVu Sans,sans-serif;font-size:15px;fill:#475569}}
.heading {{font-size:26px;font-weight:bold;fill:#12243b}}
.estimate {{font-size:21px;font-weight:bold;fill:#036b67}}
.grid {{stroke:#e2e8f0;stroke-width:1}}
</style>
<rect width="960" height="592" fill="white"/>
<text x="40" y="48" class="heading">Evaluation latency and playing strength</text>
<text x="40" y="79">{games} games · {} paired openings · Stockfish 19 · {clock}</text>
<text x="920" y="48" text-anchor="end" class="estimate">{:+.2} Elo per 100 ns</text>
<text x="104" y="130">Elo vs Stockfish 19</text>
<text x="499" y="572" text-anchor="middle">Added time per evaluation (ns)</text>
"#,
        fit.slope * 100.,
        fit.openings,
        fit.slope * 100.
    );
    if let Some(se) = fit.slope_se() {
        let delta = fit.slope * 100.;
        let half = 196. * se;
        writeln!(
            svg,
            r#"<text x="920" y="79" text-anchor="end">95% CI [{:+.2}, {:+.2}]</text>
<text x="894" y="130" text-anchor="end">Shading shows the 95% confidence band</text>"#,
            delta - half,
            delta + half
        )
        .unwrap();
    }
    for i in 0..=((high - low) / tick).round() as usize {
        let elo = low + i as f64 * tick;
        let v = y(elo);
        writeln!(svg,r#"<path class="grid" d="M90 {v:.2}H910"/><text x="78" y="{:.2}" text-anchor="end">{elo:.0}</text>"#,v+5.).unwrap();
    }
    for i in 0..=(end / step).floor() as usize {
        let ns = i as f64 * step;
        let u = x(ns);
        writeln!(svg,r#"<path class="grid" d="M{u:.2} 162V504"/><text x="{u:.2}" y="533" text-anchor="middle">{ns:.0}</text>"#).unwrap();
    }
    if fit.slope_se().is_some() {
        let mut band = String::new();
        for i in 0..=81 {
            let t = if i <= 40 { i } else { 81 - i };
            let ns = end * f64::from(t) / 40.;
            let margin = 1.96 * fit.prediction_se(ns).unwrap();
            let v = fit.predict(ns) + if i <= 40 { margin } else { -margin };
            write!(band, "{:.2},{:.2} ", x(ns), y(v)).unwrap();
        }
        writeln!(
            svg,
            "<polygon points='{band}' fill='#0d9488' opacity='0.13'/>"
        )
        .unwrap();
    }
    writeln!(
        svg,
        "<path d='M104 {:.2}L894 {:.2}' stroke='#08796d' stroke-width='3'/>",
        y(fit.intercept),
        y(fit.predict(end))
    )
    .unwrap();
    for p in points {
        writeln!(svg,"<circle cx='{:.2}' cy='{:.2}' r='7.5' fill='#193655' stroke='white' stroke-width='2'><title>{:.1} ns · {:+.1} Elo · {} games</title></circle>",x(p.ns),y(p.elo),p.ns,p.elo,p.games).unwrap();
    }
    svg.push_str("</svg>\n");
    svg
}
