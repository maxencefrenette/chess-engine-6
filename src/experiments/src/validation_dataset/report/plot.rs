//! Order by development error. The separate follow-up checks the confirmation leader.
use super::{FollowUp, Stats, Study};
use std::fmt::Write;

const TEAL: &str = "#007665";
const BLUE: &str = "#465ba7";

pub(super) fn render(
    study: &Study,
    measures: &[Stats],
    short: &[Stats],
    selected: usize,
    observed: &[f64],
    interval: [f64; 2],
    check: &FollowUp,
) -> String {
    let rows = study.sources.len();
    let footer = (rows * 32 + 249).max(793);
    let height = footer + 174;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="{height}" viewBox="0 0 1240 {height}" role="img" aria-labelledby="title desc">
<title id="title">Predicting Elo changes from validation WDL</title>
<desc id="desc">Prediction error on new model families and new openings against Stockfish 19. The diagonal marks perfect prediction.</desc>
<style>
text {{font:15px 'DejaVu Sans',sans-serif; fill:#182d40}}
.heading {{font-size:29px;font-weight:700}} .strong {{font-weight:700;font-size:18px}}
.sub {{font-size:14px;fill:#516678}} .num {{font-variant-numeric:tabular-nums;text-anchor:end}}
</style>
<rect width="100%" height="100%" fill="#fff"/>
<text class="heading" x="42" y="54">Predicting Elo changes from validation WDL</text>
<text class="sub" x="43" y="85">Stockfish 19  ·  {}  ·  {} changes for selection  ·  {} unseen changes for confirmation  ·  {} different opening pairs in each of these stages</text>
<path stroke="#ccd7de" d="M42 108H1198"/>
<text class="strong" x="42" y="147">Prediction error in Elo</text>
<text class="sub" x="42" y="173">Lower RMSE is better. Short uses {} positions per dataset.</text>
<text class="sub" x="52" y="212">Dataset</text>
<text class="sub num" x="256" y="212">Rows</text>
<text class="sub num" x="315" y="212">CV</text>
<text class="sub num" x="400" y="212">Confirm</text>
<text class="sub num" x="483" y="212">Short CV</text>
<text class="sub num" x="598" y="212">Short confirm</text>
"##,
        study.settings.time_control,
        study.development.len() - 1,
        study.confirmation.len() - 1,
        study.settings.opening_pairs,
        study.short_sample
    );
    let mut order: Vec<_> = (0..rows).collect();
    order.sort_by(|&a, &b| measures[a].cv.total_cmp(&measures[b].cv));
    for (r, i) in order.into_iter().enumerate() {
        let y = 244 + r * 32;
        let s = &study.sources[i];
        let (bg, accent) = if i == selected {
            ("#e1f3ef", TEAL)
        } else if i == 0 {
            ("#edf0fc", BLUE)
        } else if i == check.index {
            ("#fff3de", "#b06814")
        } else if r % 2 == 0 {
            ("#f6f8fa", "none")
        } else {
            ("white", "none")
        };
        writeln!(
            svg,
            r#"<rect x="42" y="{}" width="568" height="32" fill="{bg}"/>
<rect x="42" y="{}" width="4" height="32" fill="{accent}"/>
<text x="52" y="{y}">{}</text><text class="num" x="256" y="{y}">{}</text>
<text class="num" x="315" y="{y}">{:.1}</text><text class="num" x="400" y="{y}">{:.1}</text>
<text class="num" x="483" y="{y}">{:.1}</text>
<text class="num" x="598" y="{y}">{:.1}</text>"#,
            y - 21,
            y - 21,
            s.name,
            s.rows,
            measures[i].cv,
            measures[i].error,
            short[i].cv,
            short[i].error
        )
        .unwrap();
    }
    scatter(
        &mut svg,
        &study.sources[selected].name,
        &measures[selected],
        &measures[0],
        observed,
    );
    let delta = measures[selected].error - measures[0].error;
    writeln!(svg,r##"<text class="strong" x="669" y="722">Confirmation against the binpack</text>
<text x="669" y="751">RMSE difference {delta:+.1} Elo   ·   95% interval [{:+.1}, {:+.1}]</text>
<text class="sub" x="669" y="777">Negative favors the selection. Intervals resample opening pairs.</text>
<g transform="translate(42 {footer})">
<text class="sub" y="13">CV holds out one family of model changes at a time. Confirmation uses the frozen fit on separate families and openings.</text>
<rect y="33" width="1156" height="119" fill="#fff7ea" rx="6"/>
<text class="strong" x="17" y="64">Follow-up on {} new changes and {} new opening pairs</text>
<text x="17" y="97">{} led confirmation. Follow-up RMSE was {:.1} Elo vs {:.1} for binpack, a difference of {:+.1} Elo.</text>
<text class="sub" x="17" y="127">{}</text>
</g></svg>"##,interval[0],interval[1],study.probes.len()-1,study.settings.probe_pairs(),study.sources[check.index].name,
check.error,check.baseline,check.error-check.baseline,check.sensitivity).unwrap();
    svg
}

fn scatter(svg: &mut String, name: &str, choice: &Stats, base: &Stats, y: &[f64]) {
    let data = y.iter().chain(&choice.predictions).chain(&base.predictions);
    let lo = data.clone().copied().fold(0., f64::min);
    let hi = data.copied().fold(0., f64::max);
    let step = ((hi - lo) / 50.).ceil().max(1.) * 10.;
    let min = (lo / step - 0.1).floor() * step;
    let max = (hi / step + 0.1).ceil() * step;
    let distance = |v| (v - min) * 416. / (max - min);
    writeln!(svg, r##"<text class="strong" x="669" y="147">Unseen model changes</text>
<circle cx="678" cy="173" r="5" fill="{TEAL}"/><text x="691" y="178">{name}</text>
<circle cx="914" cy="173" r="5" fill="none" stroke="{BLUE}" stroke-width="2"/><text x="927" y="178">binpack</text>
<text class="sub" x="739" y="212">Measured ΔElo</text>"##).unwrap();
    for i in 0..=((max - min) / step).round() as i32 {
        let v = min + f64::from(i) * step;
        let x = 739. + distance(v);
        let y = 650. - distance(v);
        writeln!(
            svg,
            r##"<path d="M{x:.1} 234V650M739 {y:.1}H1155" stroke="#d8e0e6"/>
<text class="sub num" x="725" y="{:.1}">{v:.0}</text>
<text class="sub" text-anchor="middle" x="{x:.1}" y="674">{v:.0}</text>"##,
            y + 5.
        )
        .unwrap();
    }
    svg.push_str(r##"<path d="M739 650L1155 234" fill="none" stroke="#778b9b" stroke-width="1.5" stroke-dasharray="5 5"/>
<text class="sub" text-anchor="middle" x="947" y="698">Predicted ΔElo</text>"##);
    for (stats, stroke, fill) in [(base, BLUE, "white"), (choice, TEAL, TEAL)] {
        for (a, b) in stats.predictions.iter().zip(y).skip(1) {
            writeln!(svg,r#"<circle cx="{:.2}" cy="{:.2}" r="5" stroke="{stroke}" stroke-width="2" fill="{fill}" opacity=".83"/>"#,739.+distance(*a),650.-distance(*b)).unwrap();
        }
    }
}
