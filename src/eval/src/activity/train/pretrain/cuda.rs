//! One stream and shared scratch buffers. Only Adam and EMA state persist per group.
use super::*;
use crate::training::Schedule;
use cudarc::{
    cublas::{
        CudaBlas, Gemm, GemmConfig,
        sys::cublasOperation_t as Op,
        sys::cublasOperation_t::{CUBLAS_OP_N as N, CUBLAS_OP_T as T},
    },
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::sync::Arc;

const DENSE: usize = size_of::<Dense>() / 4;
const _: () = assert!(
    WIDTH == 64 && HIDDEN == 16 && DENSE == 2211 && INPUT_SCALE == 128 && WEIGHT_SCALE == 4096
);
type Buffer = CudaSlice<f32>;

// Rare material classes need several updates even with few examples.
// Spread the remainder evenly so a tiny last batch never gets a full step.
fn batches(rows: usize, cfg: Schedule) -> impl Iterator<Item = std::ops::Range<usize>> {
    let size = rows
        .div_ceil(cfg.target_batches)
        .max(MIN_BATCH)
        .min(cfg.batch_size);
    let count = rows.div_ceil(size);
    (0..count).map(move |i| i * rows / count..(i + 1) * rows / count)
}

// SAFETY: Item is repr(C), has no padding or pointers and matches kernels.cu.
unsafe impl cudarc::driver::DeviceRepr for Item {}

pub(super) struct Trainer {
    weights: Buffer,
    first: Buffer,
    second: Buffer,
    average: Buffer,
    step: i32,
}

impl Trainer {
    pub fn bytes(profile: Profile) -> usize {
        // Weights, both Adam moments, and the moving average.
        4 * (Factors::get(profile).rows * WIDTH + DENSE) * size_of::<f32>()
    }

    pub fn new(gpu: &Gpu, net: &Network) -> Result<Self> {
        let mut weights = net.table.as_flattened().to_vec();
        weights.extend_from_slice(bytemuck::cast_slice(std::slice::from_ref(&net.dense)));
        let stream = &gpu.stream;
        Ok(Self {
            first: stream.alloc_zeros(weights.len())?,
            second: stream.alloc_zeros(weights.len())?,
            weights: stream.clone_htod(&weights)?,
            average: stream.clone_htod(&weights)?,
            step: 0,
        })
    }

    pub fn finish(self, net: &mut Network) -> Result<()> {
        let values = self.average.stream().clone_dtoh(&self.average)?;
        anyhow::ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite pretrained weights"
        );
        let (table, dense) = values.split_at(net.table.len() * WIDTH);
        net.table.as_flattened_mut().copy_from_slice(table);
        net.dense = bytemuck::pod_read_unaligned(bytemuck::cast_slice(dense));
        Ok(())
    }
}

pub(super) struct Gpu {
    pub stream: Arc<CudaStream>,
    blas: CudaBlas,
    bound: CudaFunction,
    project: CudaFunction,
    loss: CudaFunction,
    backward: CudaFunction,
    reduce: CudaFunction,
    update: CudaFunction,
    average: CudaFunction,
    rounded: Buffer,
    gradient: Buffer,
    sums: Buffer,
    inputs: Buffer,
    hidden: Buffer,
    dh: Buffer,
    readout: Buffer,
    dx: Buffer,
    projection: Buffer,
    scores: Buffer,
    pub schedule: Schedule,
    limit: f32,
}

// cuBLAS uses column-major leading dimensions before transposition.
fn product(m: i32, n: i32, k: i32, transa: Op, transb: Op) -> GemmConfig<f32> {
    GemmConfig {
        m,
        n,
        k,
        transa,
        transb,
        lda: if transa == N { m } else { k },
        ldb: if transb == N { k } else { n },
        ldc: m,
        alpha: 1.,
        beta: 0.,
    }
}

macro_rules! launch {
    ($gpu:ident, $name:ident, $count:expr, $($arg:expr),+) => {{
        let cfg = LaunchConfig {
            block_dim: (128, 1, 1),
            grid_dim: (($count as u32).div_ceil(128), 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: arguments mirror kernels.cu and use the same stream as cuBLAS.
        unsafe { $gpu.stream.launch_builder(&$gpu.$name)$(.arg($arg))+.launch(cfg) }?;
    }}
}

impl Gpu {
    pub fn trainer_budget(&self) -> Result<usize> {
        // Finish scratch allocations and release trainers from the last pass.
        self.stream.synchronize()?;
        let (free, _) = self.stream.context().mem_get_info()?;
        // Leave space for feature uploads, cuBLAS workspace and allocator overhead.
        Ok(free.saturating_sub((free / 10).max(256 << 20)))
    }

    pub fn new(schedule: Schedule, limit: i32) -> Result<Self> {
        // Probe before cudarc's lazy symbol lookup, which panics on a missing library.
        anyhow::ensure!(
            unsafe {
                cudarc::driver::sys::is_culib_present()
                    && cudarc::nvrtc::sys::is_culib_present()
                    && cudarc::cublas::sys::is_culib_present()
            },
            "CUDA driver, NVRTC and cuBLAS required. Use mise run pretrain"
        );
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        let ptx = compile_ptx_with_opts(
            include_str!("kernels.cu"),
            CompileOptions {
                options: vec![
                    "--use_fast_math".into(),
                    format!("-DBETA1={:?}f", schedule.beta1),
                    format!("-DTABLE_DECAY={:?}f", schedule.table_decay),
                    format!("-DBETA2={:?}f", schedule.beta2),
                    format!("-DDENSE_MULTIPLIER={:?}f", schedule.dense_multiplier),
                ],
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx)?;
        let batch = schedule.batch_size;
        let scratch = |width| stream.alloc_zeros(batch * width);
        let len = Factors::max_rows() * WIDTH + DENSE;
        Ok(Self {
            bound: module.load_function("bound")?,
            project: module.load_function("project")?,
            loss: module.load_function("loss")?,
            backward: module.load_function("backward")?,
            reduce: module.load_function("reduce")?,
            update: module.load_function("update")?,
            average: module.load_function("average")?,
            rounded: stream.alloc_zeros(len)?,
            gradient: stream.alloc_zeros(len)?,
            sums: scratch(2 * WIDTH)?,
            inputs: scratch(2 * WIDTH)?,
            hidden: scratch(HIDDEN)?,
            dh: scratch(HIDDEN)?,
            readout: scratch(HIDDEN + 3)?,
            dx: scratch(2 * WIDTH)?,
            projection: scratch(2 * WIDTH)?,
            scores: scratch(1)?,
            blas: CudaBlas::new(stream.clone())?,
            stream,
            schedule,
            limit: limit as f32 / 100.,
        })
    }

    fn step(&mut self, t: &mut Trainer, n: i32, lr: f32) -> Result<()> {
        let len = t.weights.len() as i32;
        let table = len - DENSE as i32;
        t.step += 1;
        let alpha = lr * (1. - self.schedule.beta2.powi(t.step)).sqrt()
            / (1. - self.schedule.beta1.powi(t.step));
        let inv = 1. / n as f32;
        launch!(
            self,
            update,
            len,
            &mut t.weights,
            &mut self.rounded,
            &mut self.gradient,
            &mut t.first,
            &mut t.second,
            &table,
            &alpha,
            &self.schedule.epsilon,
            &inv
        );
        Ok(())
    }

    pub fn train(&mut self, t: &mut Trainer, chunks: &[Data], lr: f32, decay: f32) -> Result<()> {
        for data in chunks {
            self.batches(t, data, lr)?;
        }
        // Average once per window, irrespective of the group size.
        let len = t.weights.len() as i32;
        launch!(self, average, len, &mut t.average, &t.weights, &len, &decay);
        Ok(())
    }

    fn batches(&mut self, t: &mut Trainer, data: &Data, lr: f32) -> Result<()> {
        let ids = self.stream.clone_htod(&data.ids)?;
        let items = self.stream.clone_htod(&data.items)?;
        let len = t.weights.len() as i32;
        let table = len - DENSE as i32;
        let rows = table / WIDTH as i32;
        assert!(t.weights.len() <= self.rounded.len());
        // SAFETY: signatures mirror kernels.cu. The table matches the profile
        // used to extract ids. Scratch space covers the largest group and batch.
        launch!(self, bound, len, &mut t.weights, &mut self.rounded, &table);
        let start = table as usize + 2 * WIDTH;
        let range = start..start + 2 * WIDTH * HIDDEN;
        for batch in batches(items.len(), self.schedule) {
            let n = batch.len() as i32;
            let data = items.slice(batch);
            let w = 2 * WIDTH as i32;
            let h = HIDDEN as i32;
            let channels = n * WIDTH as i32;
            launch!(
                self,
                project,
                channels,
                &ids,
                &data,
                &self.rounded,
                &mut self.sums,
                &mut self.inputs,
                &n,
                &rows
            );
            // Row-major X[n,w], A[w,h], Y[n,h]. cuBLAS sees their transposes.
            let a = self.rounded.slice(range.clone());
            let forward = product(h, n, w, N, N);
            unsafe { self.blas.gemm(forward, &a, &self.inputs, &mut self.hidden) }?;
            launch!(
                self,
                loss,
                n,
                &data,
                &self.rounded,
                &self.hidden,
                &mut self.readout,
                &mut self.dh,
                &n,
                &rows,
                &self.limit,
                &mut self.scores
            );
            let input = product(w, n, h, T, N);
            unsafe { self.blas.gemm(input, &a, &self.dh, &mut self.dx) }?;
            launch!(
                self,
                backward,
                channels,
                &ids,
                &data,
                &self.rounded,
                &self.sums,
                &self.inputs,
                &self.dx,
                &mut self.gradient,
                &mut self.projection,
                &n,
                &rows
            );
            let weights = product(h, w, n, N, T);
            unsafe {
                self.blas.gemm(
                    weights,
                    &self.dh,
                    &self.inputs,
                    &mut self.gradient.slice_mut(range.clone()),
                )
            }?;
            let reductions = w + 2 * h + 3;
            launch!(
                self,
                reduce,
                128 * reductions,
                &self.projection,
                &self.dh,
                &self.readout,
                &mut self.gradient,
                &n,
                &rows
            );
            self.step(t, n, lr)?;
        }
        Ok(())
    }
}

#[test]
fn batches_cover_even_tiny_groups_and_fit_the_scratch_buffers() {
    let mut cfg = TrainingConfig::test().pretraining.cold;
    cfg.target_batches = 8;
    for cap in [1, 7, 256, CHUNK] {
        cfg.batch_size = cap;
        for rows in [0, 1, 17, 111, 257, 1025, CHUNK] {
            let parts: Vec<_> = batches(rows, cfg).collect();
            assert!(parts.iter().all(|r| (1..=cap).contains(&r.len())));
            assert!(parts.iter().all(|r| r.len().abs_diff(parts[0].len()) <= 1));
            assert!(parts.into_iter().flatten().eq(0..rows));
        }
    }
    assert_eq!(batches(128, cfg).count(), 8);
}

#[test]
#[ignore = "requires NVIDIA GPU, NVRTC and cuBLAS"]
fn cuda_projection_agrees_with_integer_evaluation() -> Result<()> {
    let mut gpu = Gpu::new(TrainingConfig::test().pretraining.warm, 300)?;
    for compact in [false, true] {
        check_projection::<WIDTH>(
            &mut gpu,
            Profile::Opening,
            compact,
            &[
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
                "4k3/ppp5/3r4/5p2/4P3/8/PPP5/4K3",
            ],
        )?;
        check_projection::<NARROW_WIDTH>(
            &mut gpu,
            Profile::Pawns,
            compact,
            &["3k4/7p/P7/8/8/8/8/K7", "8/2p4p/3k4/1pPP4/1P3P2/P3K3/8/8"],
        )?;
        check_projection::<NARROW_WIDTH>(
            &mut gpu,
            Profile::RookPawns,
            compact,
            &["1r5k/3p4/8/8/4P3/8/5K2/R7", "7k/2P5/8/3K4/2r5/8/8/R7"],
        )?;
    }
    Ok(())
}

#[cfg(test)]
fn check_projection<const W: usize>(
    gpu: &mut Gpu,
    profile: Profile,
    compact: bool,
    positions: &[&str],
) -> Result<()> {
    let mut network = Network::zero(profile.rows());
    network.initialize::<W>(&mut Random(233));
    let model = network.quantize::<W>(profile, compact)?;
    let mut train_net = Network::from_model(&model);
    train_net
        .table
        .resize(Factors::get(profile).rows, [0.; WIDTH]);
    let mut trainer = Trainer::new(gpu, &train_net)?;
    let mut data = Data::default();
    let mut expected = Vec::new();
    for fen in positions {
        let board = crate::bitboard::board(fen);
        for white in [true, false] {
            let s = Sample::from_units(board, white, 0, 300.);
            data.push(
                &mut Features::default(),
                &s,
                profile,
                Factors::get(profile),
                300,
            );
            expected.push(model.eval(&board, white));
        }
    }
    gpu.train(&mut trainer, &[data], gpu.schedule.rate, 0.)?;
    let scores = gpu.stream.clone_dtoh(&gpu.scores)?;
    for (value, score) in scores.into_iter().zip(expected) {
        assert_eq!((value * UNITS).round() as i32, score);
    }
    Ok(())
}
