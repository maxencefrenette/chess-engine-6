//! One row per position, with a variable number of indices for each side.
//! Keep the inner lists contiguous so a shuffled batch can borrow the indices.
use super::*;
use polars_core::prelude::*;

pub(super) fn prepare(
    model: &Activity,
    samples: &polars_core::prelude::DataFrame,
    limit: i32,
) -> Result<(DataFrame, u64)> {
    let samples = crate::sample::samples(samples)?;
    let n = samples.len();
    let mut target = Vec::with_capacity(n);
    let mut scale = Vec::with_capacity(n);
    let mut ids = ListPrimitiveChunkedBuilder::<UInt32Type>::new(
        "indices".into(),
        n,
        n * 80,
        DataType::UInt32,
    );
    let mut mid = Vec::with_capacity(n);
    let mut base = Vec::with_capacity(n);
    let mut before = 0;
    for s in samples {
        let x = Features::extract(&s.board, s.white_to_move, model.profile);
        before += s.residual_from_score(model.score(&x), limit).unsigned_abs();
        target.push(s.search_cp.clamp(-limit, limit) as f32);
        scale.push(UNITS * 100.0 / s.units_per_pawn as f32);
        mid.push(x.sides[0].as_slice().len() as u32);
        base.push(x.material as f32 + x.capture as f32 * CAPTURE);
        ids.append_values_iter(
            x.sides
                .iter()
                .flat_map(|side| side.as_slice())
                .map(|&v| u32::from(v)),
        );
    }
    let mut frame = df!(
        "split" => mid,
        "base" => base,
        "target" => target,
        "scale" => scale,
    )?;
    frame.with_column(ids.finish().into_column())?;
    Ok((frame, before))
}

pub(super) struct Row<'a> {
    pub sides: [&'a [u32]; 2],
    pub base: f32,
    pub scale: f32,
    pub target: f32,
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
    let values = values.u32()?.cont_slice()?;
    let offsets = lists.downcast_iter().next().unwrap().offsets().as_slice();
    let split = data.column("split")?.u32()?.cont_slice()?;
    let base = data.column("base")?.f32()?.cont_slice()?;
    let scale = data.column("scale")?.f32()?.cont_slice()?;
    let target = data.column("target")?.f32()?.cont_slice()?;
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
                };
                net.accumulate(&row, limit as f32, &mut gradient);
            }
            optimizer.step(net, &mut gradient, lr, batch.len());
        }
    }
    Ok(())
}
