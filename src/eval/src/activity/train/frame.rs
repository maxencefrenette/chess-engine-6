//! One row per position, with a variable number of indices for each side.
//! Keep the inner lists contiguous so a shuffled batch can borrow the indices.
use super::*;
use polars_core::prelude::*;

pub(super) fn prepare(
    model: &Activity,
    samples: &polars_core::prelude::DataFrame,
    limit: i32,
) -> Result<(DataFrame, f64)> {
    let samples = crate::sample::samples(samples)?;
    let n = samples.len();
    let mut target = Vec::with_capacity(n);
    let mut scale = Vec::with_capacity(n);
    let mut ids = ListPrimitiveChunkedBuilder::<UInt16Type>::new(
        "indices".into(),
        n,
        n * 80,
        DataType::UInt16,
    );
    let mut mid = Vec::with_capacity(n);
    let mut material = Vec::with_capacity(n);
    let mut capture = Vec::with_capacity(n);
    let mut residual = Vec::with_capacity(n);
    let mut before = 0.;
    let mut wdl_scale = Vec::with_capacity(n);
    let mut x = Features::new(&model.table);
    for s in samples {
        x.fill(&s.board, s.white_to_move, model.profile);
        let out = model.residual(&x);
        let (t, p) = s.clipped_scores(model.score(&x, out), limit);
        residual.push(out);
        let slope = s.wdl_scale();
        before += crate::wdl_cross_entropy(t, p, slope);
        wdl_scale.push(slope);
        target.push(t as f32);
        scale.push(UNITS * 100.0 / s.units_per_pawn as f32);
        mid.push(x.sides[0].as_slice().len() as u32);
        material.push(x.material as f32);
        capture.push(x.capture as f32);
        ids.append_values_iter(x.sides.iter().flat_map(|side| side.as_slice()).copied());
    }
    let mut frame = df!(
        "split" => mid,
        "material" => material,
        "capture" => capture,
        "residual" => residual,
        "target" => target,
        "wdl_scale" => wdl_scale,
        "scale" => scale,
    )?;
    frame.with_column(ids.finish().into_column())?;
    Ok((frame, before))
}

pub(super) struct Row<'a> {
    pub sides: [&'a [u16]; 2],
    pub material: f32,
    pub capture: f32,
    pub scale: f32,
    pub target: f32,
    pub wdl_scale: f64,
}

pub(super) fn optimize(
    net: &mut Network,
    data: &DataFrame,
    limit: i32,
    cold: bool,
    rng: &mut Random,
    config: &crate::training::ActivityConfig,
) -> Result<()> {
    let lists = data.column("indices")?.list()?;
    let values = lists.get_inner();
    let values = values.u16()?.cont_slice()?;
    let offsets = lists.downcast_iter().next().unwrap().offsets().as_slice();
    let split = data.column("split")?.u32()?.cont_slice()?;
    let material = data.column("material")?.f32()?.cont_slice()?;
    let capture = data.column("capture")?.f32()?.cont_slice()?;
    let scale = data.column("scale")?.f32()?.cont_slice()?;
    let target = data.column("target")?.f32()?.cont_slice()?;
    let wdl_scale = data.column("wdl_scale")?.f64()?.cont_slice()?;
    let row = |i: usize| {
        let ids = &values[offsets[i] as usize..offsets[i + 1] as usize];
        let (us, them) = ids.split_at(split[i] as usize);
        Row {
            sides: [us, them],
            material: material[i],
            capture: capture[i],
            scale: scale[i],
            target: target[i],
            wdl_scale: wdl_scale[i],
        }
    };
    let (epochs, rate, batches) = if cold {
        (config.cold_epochs, config.cold_rate, config.cold_batches)
    } else {
        let residual = data.column("residual")?.f32()?.cont_slice()?;
        readout::fit(&mut net.dense, residual, row);
        (config.warm_epochs, config.warm_rate, config.warm_batches)
    };
    let mut order: Vec<_> = (0..data.height()).collect();
    let batch_size = (order.len() / batches).clamp(config.min_batch, config.max_batch);
    let warm = (!cold).then_some(config);
    let active = net.active_rows(values, warm.map_or(1, |c| c.warm_min_occurrences));
    let mut optimizer = Adam::new(active, warm);
    let mut gradient = Network::zero(net.table.len());
    for epoch in 0..epochs {
        rng.shuffle(&mut order);
        for (idx, batch) in order.chunks(batch_size).enumerate() {
            for &i in batch {
                net.accumulate(&row(i), limit as f32, &mut gradient);
            }
            let factor = if cold {
                (2. * (1. - epoch as f32 / epochs as f32)).min(1.)
            } else {
                let progress = epoch as f32 + (idx * batch_size) as f32 / order.len() as f32;
                1. - config.warm_decay * progress / epochs as f32
            };
            optimizer.step(net, &mut gradient, rate * factor, batch.len());
        }
    }
    Ok(())
}
