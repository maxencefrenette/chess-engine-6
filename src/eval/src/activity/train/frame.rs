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
    let mut base = Vec::with_capacity(n);
    let mut before = 0.;
    let mut wdl_scale = Vec::with_capacity(n);
    for s in samples {
        let x = Features::extract(&s.board, s.white_to_move, model.profile);
        let (t, p) = s.clipped_scores(model.score(&x), limit);
        let slope = s.wdl_scale();
        before += crate::wdl_cross_entropy(t, p, slope);
        wdl_scale.push(slope);
        target.push(t as f32);
        scale.push(UNITS * 100.0 / s.units_per_pawn as f32);
        mid.push(x.sides[0].as_slice().len() as u32);
        base.push(x.material as f32 + x.capture as f32 * CAPTURE);
        ids.append_values_iter(x.sides.iter().flat_map(|side| side.as_slice()).copied());
    }
    let mut frame = df!(
        "split" => mid,
        "base" => base,
        "target" => target,
        "wdl_scale"=>wdl_scale,
        "scale" => scale,
    )?;
    frame.with_column(ids.finish().into_column())?;
    Ok((frame, before))
}

pub(super) struct Row<'a> {
    pub sides: [&'a [u16]; 2],
    pub base: f32,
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
    let base = data.column("base")?.f32()?.cont_slice()?;
    let scale = data.column("scale")?.f32()?.cont_slice()?;
    let target = data.column("target")?.f32()?.cont_slice()?;
    let wdl_scale = data.column("wdl_scale")?.f64()?.cont_slice()?;
    let mut order: Vec<_> = (0..data.height()).collect();
    let batch_size =
        (order.len() / config.batches_per_epoch).clamp(config.min_batch, config.max_batch);
    let mut optimizer = Adam::new(net.table.len(), values);
    let mut gradient = Network::zero(net.table.len());
    let (epochs, rate) = if cold {
        (config.cold_epochs, config.cold_rate)
    } else {
        (config.warm_epochs, config.warm_rate)
    };
    for epoch in 0..epochs {
        rng.shuffle(&mut order);
        let lr = rate * (2.0 * (1.0 - epoch as f32 / epochs as f32)).min(1.0);
        for batch in order.chunks(batch_size) {
            for &i in batch {
                let ids = &values[offsets[i] as usize..offsets[i + 1] as usize];
                let (us, them) = ids.split_at(split[i] as usize);
                let row = Row {
                    sides: [us, them],
                    base: base[i],
                    scale: scale[i],
                    target: target[i],
                    wdl_scale: wdl_scale[i],
                };
                net.accumulate(&row, limit as f32, &mut gradient);
            }
            optimizer.step(net, &mut gradient, lr, batch.len());
        }
    }
    Ok(())
}
