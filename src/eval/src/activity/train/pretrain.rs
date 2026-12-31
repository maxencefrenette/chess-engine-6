//! ACT4 quantization-aware pretraining. Overlap feature extraction for the
//! next binpack window with the current window's CUDA updates.
mod cuda;
use super::*;
use crate::{EvalState, EvaluatorId, Sample, TrainingConfig};
use cuda::{Gpu, Trainer};
use rayon::prelude::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct Item {
    offset: u32,
    us: u8,
    them: u8,
    material: i8,
    capture: i8,
    target: f32,
    slope: f32,
    scale: f32,
}
const _: () = assert!(size_of::<Item>() == 20);

#[derive(Default)]
struct Data {
    ids: Vec<u16>,
    items: Vec<Item>,
}

impl Data {
    fn push(&mut self, f: &mut Features, s: &Sample, profile: Profile, limit: i32) {
        f.fill(&s.board, s.white_to_move, profile);
        let [a, b] = f.sides.each_ref().map(|side| side.as_slice());
        self.items.push(Item {
            offset: u32::try_from(self.ids.len()).unwrap(),
            us: a.len().try_into().unwrap(),
            them: b.len().try_into().unwrap(),
            material: f.material.try_into().unwrap(),
            capture: f.capture.try_into().unwrap(),
            target: s.search_cp.clamp(-limit, limit) as f32,
            slope: s.wdl_scale() as f32,
            scale: UNITS / s.units_per_pawn as f32,
        });
        self.ids.extend_from_slice(a);
        self.ids.extend_from_slice(b);
    }
}

fn prepare(
    samples: Vec<Sample>,
    lookup: &[Option<usize>],
    profiles: &[Profile],
    rng: &mut Random,
    batch: usize,
    limit: i32,
) -> (Vec<Data>, Vec<u64>) {
    let mut counts = vec![0; lookup.len()];
    let mut buckets = vec![Vec::new(); profiles.len()];
    for s in samples {
        let id = s.board.evaluator_id().index();
        if let Some(group) = lookup[id] {
            counts[id] += 1;
            buckets[group].push(s);
        }
    }
    for rows in &mut buckets {
        rng.shuffle(rows);
        let tail = rows.len() % batch;
        if tail < batch / 4 {
            for s in rows.drain(rows.len() - tail..) {
                counts[s.board.evaluator_id().index()] -= 1;
            }
        }
    }
    let data = buckets
        .into_par_iter()
        .zip(profiles)
        .map(|(rows, &profile)| {
            let mut f = Features::default();
            let mut data = Data {
                items: Vec::with_capacity(rows.len()),
                ids: Vec::with_capacity(rows.len() * 100),
            };
            for s in &rows {
                data.push(&mut f, s, profile, limit);
            }
            assert!(data.ids.iter().all(|&id| usize::from(id) < profile.rows()));
            data
        })
        .collect();
    (data, counts)
}

struct Group {
    profile: Profile,
    members: Vec<EvaluatorId>,
    trainer: Trainer,
}

impl Group {
    fn finish(self, state: &mut EvalState) -> Result<()> {
        let mut net = Network::zero(self.profile.rows());
        self.trainer.finish(&mut net)?;
        let bytes = net.quantize(self.profile)?.encode();
        for id in self.members {
            let model = state.activity_mut(id).unwrap();
            *model = Activity::decode(model.profile, &bytes)?;
        }
        Ok(())
    }
}

fn full(profile: Profile) -> Profile {
    match profile {
        Profile::Opening | Profile::Minors | Profile::Rooks => profile,
        Profile::Queenless | Profile::TwoEach | Profile::ThreeEach => Profile::Queenless,
        _ => Profile::Attack,
    }
}

impl EvalState {
    /// Keep the complete ACT4 tables until fine-tuning. Loading a seed through
    /// a specialized layout would discard rows used by its sibling routes.
    pub fn for_pretraining() -> Self {
        let mut state = Self::empty();
        for model in state.general.iter_mut().chain(&mut state.queenless) {
            model.profile = full(model.profile);
        }
        state
    }

    fn activity_mut(&mut self, id: EvaluatorId) -> Option<&mut Activity> {
        match id {
            EvaluatorId::General(i) => Some(&mut self.general[i as usize]),
            EvaluatorId::Queenless(i) => Some(&mut self.queenless[i as usize]),
            _ => None,
        }
    }

    fn groups(
        &mut self,
        ids: &[EvaluatorId],
        config: &TrainingConfig,
        gpu: &Gpu,
    ) -> Result<Vec<Group>> {
        let mut groups: Vec<Group> = Vec::new();
        let mut keys = Vec::new();
        let cfg = &config.pretraining;
        for &id in ids {
            let model = self.activity_mut(id).unwrap();
            let profile = model.profile;
            let key = cfg
                .groups
                .iter()
                .position(|g| g.iter().any(|name| name == id.name()))
                .unwrap_or(cfg.groups.len() + id.index());
            // Never merge independently fine-tuned checkpoints.
            let matching = keys.iter().enumerate().find(|&(i, k)| {
                if *k != key {
                    return false;
                }
                let first = groups[i].members[0];
                let a = self.activity_mut(first).unwrap().encode();
                a == self.activity_mut(id).unwrap().encode()
            });
            if let Some((i, _)) = matching {
                groups[i].members.push(id);
                continue;
            }
            let model = self.activity_mut(id).unwrap();
            let net = Network::from_model(model);
            keys.push(key);
            groups.push(Group {
                profile,
                members: vec![id],
                trainer: Trainer::new(gpu, &net)?,
            });
        }
        Ok(groups)
    }

    /// Train in file order with one shuffle per group per stream window.
    /// Return actual training-split counts indexed by evaluator.
    pub fn pretrain(
        &mut self,
        selected: impl Fn(EvaluatorId) -> bool,
        stream: impl ExactSizeIterator<Item = Result<Vec<Sample>>> + Send,
        limit: i32,
        config: &TrainingConfig,
    ) -> Result<Vec<u64>> {
        let cfg = &config.pretraining;
        let mut rng = Random(config.activity.seed);
        let ids: Vec<_> = EvaluatorId::trainable()
            .filter(|&id| selected(id) && self.activity_mut(id).is_some())
            .collect();
        let mut counts = vec![0u64; EvaluatorId::all().count()];
        anyhow::ensure!(!ids.is_empty(), "select at least one activity evaluator");
        anyhow::ensure!(
            ids.iter()
                .all(|&id| !self.activity_mut(id).unwrap().table.is_empty()),
            "pretraining requires a seed"
        );
        let windows = stream.len();
        anyhow::ensure!(windows > 0, "empty pretraining stream");
        let mut gpu = Gpu::new(config, limit)?;
        let mut groups = self.groups(&ids, config, &gpu)?;
        let mut lookup = vec![None; counts.len()];
        for (index, group) in groups.iter().enumerate() {
            for id in &group.members {
                lookup[id.index()] = Some(index);
            }
        }
        eprintln!("Training {} groups for {} windows", groups.len(), windows);
        let profiles: Vec<_> = groups.iter().map(|g| g.profile).collect();
        let start = Instant::now();
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel(0);
            scope.spawn(move || {
                for window in stream {
                    let data = window.map(|rows| {
                        prepare(rows, &lookup, &profiles, &mut rng, cfg.batch_size, limit)
                    });
                    if tx.send(data).is_err() {
                        break;
                    }
                }
            });
            for (step, window) in rx.into_iter().enumerate() {
                let (data, positions) = window?;
                for (total, n) in counts.iter_mut().zip(positions) {
                    *total += n;
                }
                let progress = (step + 1) as f32 / windows as f32;
                let lr = cfg.resume_rate * (0.025 + 1.75 * (1. - progress)).min(1.);
                for (g, rows) in groups.iter_mut().zip(&data) {
                    gpu.train(&mut g.trainer, rows, lr)?;
                }
                gpu.stream.synchronize()?;
                eprintln!(
                    "Window {}/{windows}, {} positions, {:.1}s",
                    step + 1,
                    counts.iter().sum::<u64>(),
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        })?;
        for group in groups {
            group.finish(self)?;
        }
        Ok(counts)
    }
}

#[test]
fn pooled_routes_have_compatible_feature_layouts() {
    let mut state = EvalState::for_pretraining();
    let cfg = TrainingConfig::test();
    for group in &cfg.pretraining.groups {
        let mut layouts = group.iter().map(|name| {
            let id = EvaluatorId::trainable()
                .find(|id| id.name() == name)
                .unwrap_or_else(|| panic!("unknown pretraining route {name}"));
            state.activity_mut(id).unwrap().profile
        });
        let first = layouts.next().unwrap();
        assert!(layouts.all(|size| size == first), "{group:?}");
    }
}
