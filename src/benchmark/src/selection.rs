//! A full baseline keeps enough detail to compare any subset without rescoring it.
use super::*;
use chess_eval::TrainingMetadata;

#[derive(Default, Serialize, Deserialize)]
pub struct Model {
    pub weights: Option<String>,
    pub sample: String,
    pub count: usize,
    pub error: f64,
}

pub type Models = BTreeMap<String, Model>;

pub fn changed(weights: &Path) -> Result<Option<Targets>> {
    let old: Baseline = toml::from_str(
        &fs::read_to_string(BASELINE).context("run benchmark --save-baseline first")?,
    )
    .context("refresh with --save-baseline first")?;
    ensure!(
        weights.is_dir(),
        "missing weights directory {}",
        weights.display()
    );
    ensure!(
        EvaluatorId::all().count() == old.models.len()
            && EvaluatorId::all().all(|id| old.models.contains_key(id.name())),
        "evaluator registry changed, run a full comparison"
    );
    let mut ids = vec![];
    for id in EvaluatorId::trainable() {
        let bytes = fs::read(weight_path(id, weights)?)?;
        if old.models[id.name()].weights.as_deref() != Some(blake3::hash(&bytes).to_hex().as_str())
        {
            ids.push(id);
        }
    }
    if ids.is_empty() {
        println!("No weight files changed since the baseline.");
        return Ok(None);
    }
    println!(
        "Changed checkpoints: {}",
        ids.iter()
            .map(|id| id.name())
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(Some(Targets::exact(ids)))
}

pub fn summary(
    targets: &Targets,
    totals: &DataFrame,
    samples: Vec<blake3::Hasher>,
) -> Result<Models> {
    let mut result: Models = EvaluatorId::all()
        .filter(|id| targets.matches(*id))
        .map(|id| {
            let sample = samples[id.index()].finalize().to_hex().to_string();
            (
                id.name().to_owned(),
                Model {
                    sample,
                    ..Model::default()
                },
            )
        })
        .collect();
    let names: Vec<_> = EvaluatorId::all().map(|id| id.name()).collect();
    let valid = totals.filter(totals.column("validation")?.bool()?)?;
    let ids = valid.column("evaluator")?.u32()?;
    let counts = valid.column("count")?.u64()?;
    let errors = valid.column("error")?.f64()?;
    for ((id, n), loss) in ids
        .no_null_iter()
        .zip(counts.no_null_iter())
        .zip(errors.no_null_iter())
    {
        let entry = result.get_mut(names[id as usize]).unwrap();
        entry.count += n as usize;
        entry.error += loss;
    }
    Ok(result)
}

impl Baseline {
    // Narrow the saved score and worker fingerprint to the exact selected names.
    pub fn restrict(&mut self, selected: &Models) -> Result<()> {
        let mut count = 0;
        let mut error = 0.;
        let mut bytes = 0.;
        let mut training = Training::default();
        let mut files = BTreeMap::new();
        for (name, model) in selected {
            let entry = self
                .models
                .get(name)
                .with_context(|| format!("new evaluator {name}, run a full comparison"))?;
            ensure!(
                entry.sample == model.sample && entry.count == model.count,
                "validation positions changed for {name}, run a full comparison"
            );
            count += entry.count;
            error += entry.error;
            if let Some(hash) = &entry.weights {
                let data = fs::read(
                    Path::new(REPLAY)
                        .join("weights")
                        .join(format!("{name}.bin")),
                )?;
                files.insert(name.as_str(), blake3::Hash::from_hex(hash)?);
                bytes += entry.count as f64 * data.len() as f64;
                training.add(TrainingMetadata::read(&data)?);
            }
        }
        ensure!(count > 0, "no selected validation positions");
        self.provenance.weights_blake3 = fingerprint(files).to_hex().to_string();
        self.score.validation_positions = count;
        self.score.wdl_nats = error / count as f64;
        self.score.costs = Costs {
            weighted_mib: bytes / count as f64 / 1048576.,
            evaluators: selected.len(),
            training: training.complete(),
        };
        Ok(())
    }
}
