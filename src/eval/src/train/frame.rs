//! A material bucket's training set. Keep dense feature vectors contiguous
//! inside the list column so regression can borrow them without per-row allocations.
use crate::{Sample, hce::Model, weights::N};
use anyhow::Result;
use polars_core::prelude::*;

pub(super) fn prepare<const Q: bool>(
    hce: &Model<Q>,
    samples: &[Sample],
    limit: i32,
) -> Result<(DataFrame, u64)> {
    let n = samples.len();
    let mut values =
        ListPrimitiveChunkedBuilder::<Int32Type>::new("features".into(), n, n * N, DataType::Int32);
    let mut expert = Vec::with_capacity(n);
    let mut net = Vec::with_capacity(n);
    let mut pawns = Vec::with_capacity(n);
    let mut before = 0;
    for s in samples {
        let (x, positional) = hce.features(&s.board, s.white_to_move);
        before += s
            .residual_from_score(hce.score(&x) + positional, limit)
            .unsigned_abs();
        values.append_slice(&x.values);
        expert.push(x.expert as u32);
        net.push(x.net);
        pawns.push(x.pawns as u32);
    }
    let mut frame = df!(
        "row" => (0..n as u64).collect::<Vec<_>>(),
        "expert" => expert,
        "net" => net,
        "pawns" => pawns,
        "target_cp" => samples.iter().map(|s| s.search_cp.clamp(-limit,limit)).collect::<Vec<_>>(),
        "units_per_pawn" => samples.iter().map(|s|s.units_per_pawn).collect::<Vec<_>>(),
    )?;
    frame.with_column(values.finish().into_column())?;
    frame.sort_in_place(
        ["expert"],
        SortMultipleOptions::default().with_maintain_order(true),
    )?;
    frame.rechunk_mut();
    Ok((frame, before))
}

pub(crate) struct Row<'a> {
    pub index: usize,
    pub values: &'a [i32; N],
    pub net: i32,
    pub pawns: usize,
    pub target: i32,
    pub units_per_pawn: f64,
}

impl Row<'_> {
    pub fn score(&self, weights: &[i32; N]) -> i32 {
        crate::features::dot(self.values, weights)
    }

    pub fn residual(&self, score: i32, limit: i32) -> i64 {
        i64::from(self.target)
            - i64::from(crate::sample::to_cp(score, self.units_per_pawn).clamp(-limit, limit))
    }
}

// Resolve column names and types once, outside the optimization loops.
pub(super) fn fit_experts<const Q: bool>(
    hce: &mut Model<Q>,
    frame: &DataFrame,
    limit: i32,
) -> Result<Vec<i32>> {
    let mut base = vec![0; frame.height()];
    let experts = frame.column("expert")?.u32()?.cont_slice()?;
    let indices = frame.column("row")?.u64()?.cont_slice()?;
    let net = frame.column("net")?.i32()?.cont_slice()?;
    let pawns = frame.column("pawns")?.u32()?.cont_slice()?;
    let targets = frame.column("target_cp")?.i32()?.cont_slice()?;
    let units = frame.column("units_per_pawn")?.f64()?.cont_slice()?;
    let flat = frame.column("features")?.list()?.get_inner();
    let (values, rest) = flat.i32()?.cont_slice()?.as_chunks::<N>();
    anyhow::ensure!(
        rest.is_empty() && values.len() == frame.height(),
        "unexpected feature width"
    );
    let mut start = 0;
    for group in experts.chunk_by(|a, b| a == b) {
        let end = start + group.len();
        let rows = (start..end).map(|i| Row {
            index: indices[i] as usize,
            values: &values[i],
            net: net[i],
            pawns: pawns[i] as usize,
            target: targets[i],
            units_per_pawn: units[i],
        });
        let expert = &mut hce.experts[group[0] as usize];
        expert.fit(rows.clone(), limit)?;
        for row in rows {
            base[row.index] =
                expert
                    .calibration
                    .apply(row.net, row.pawns, row.score(expert.weights.as_array()));
        }
        start = end;
    }
    Ok(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouping_keeps_targets_and_features_with_their_original_rows() {
        let samples = [
            Sample::test("7k/8/8/8/8/3P4/8/K7 w", 450),
            Sample::test("7k/8/8/8/8/8/8/K7 w", -400),
            Sample::test("7k/8/8/8/3P4/8/8/K7 w", 55),
        ];
        let hce = crate::hce::Hce::default();
        let (frame, before) = prepare(&hce, &samples, 300).unwrap();
        assert_eq!(before, 655);
        assert_eq!(
            frame
                .column("row")
                .unwrap()
                .u64()
                .unwrap()
                .cont_slice()
                .unwrap(),
            &[1, 0, 2]
        );
        assert_eq!(
            frame
                .column("target_cp")
                .unwrap()
                .i32()
                .unwrap()
                .cont_slice()
                .unwrap(),
            &[-300, 300, 55]
        );
        let flat = frame
            .column("features")
            .unwrap()
            .list()
            .unwrap()
            .get_inner();
        for (values, index) in flat
            .i32()
            .unwrap()
            .cont_slice()
            .unwrap()
            .chunks_exact(N)
            .zip([1, 0, 2])
        {
            assert_eq!(
                values,
                crate::features::features(&samples[index].board, true).values
            );
        }
    }
}
