// Keep inference and training in the same column order.
macro_rules! linear_weights {
    ($name:ident, $ranks:ident, $size:expr; $($field:ident),+ $(,)?) => {
        #[derive(Default, Clone, Copy, serde::Serialize, serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(super) struct $name {
            $($field: i32,)+
            $ranks: [i32; 6],
        }

        impl $name {
            fn vector(self) -> [i32; $size] {
                let [r2, r3, r4, r5, r6, r7] = self.$ranks;
                [$(self.$field,)+ r2, r3, r4, r5, r6, r7]
            }

            #[cfg(feature = "training")]
            fn terms(&mut self) -> [&mut i32; $size] {
                let [r2, r3, r4, r5, r6, r7] = &mut self.$ranks;
                [$(&mut self.$field,)+ r2, r3, r4, r5, r6, r7]
            }
        }

        impl $crate::Evaluator for $name {
            fn eval(&self, b: &$crate::EvalBoard, white: bool) -> i32 {
                self.vector().into_iter().zip(Self::features(b, white))
                    .map(|(w, v)| w * v).sum()
            }

            #[cfg(feature = "training")]
            fn train(&mut self, samples: &[$crate::Sample], limit: i32) -> anyhow::Result<$crate::TrainingLoss> {
                Ok($crate::linear::fit(self.terms(), samples, limit, Self::features))
            }

            #[cfg(feature = "training")]
            fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
                *self = toml::from_str(&std::fs::read_to_string(path)?)?;
                Ok(())
            }

            #[cfg(feature = "training")]
            fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
                $crate::train::save(path, self)
            }
        }
    };
}

pub(super) use linear_weights;

#[cfg(feature = "training")]
pub(super) fn fit<const N: usize>(
    terms: [&mut i32; N],
    samples: &[crate::Sample],
    limit: i32,
    features: fn(&crate::EvalBoard, bool) -> [i32; N],
) -> crate::TrainingLoss {
    // Cache features once. Each trial changes only one column of the score.
    let xs: Vec<_> = samples
        .iter()
        .map(|s| features(&s.board, s.white_to_move))
        .collect();
    let mut scores: Vec<_> = xs
        .iter()
        .map(|&x| terms.iter().zip(x).map(|(w, v)| **w * v).sum::<i32>())
        .collect();
    let best: u64 = samples
        .iter()
        .zip(&scores)
        .map(|(s, &v)| s.residual_from_score(v, limit).unsigned_abs())
        .sum();
    let after = crate::train::descend(
        &mut scores,
        N,
        crate::train::STEPS,
        best,
        |scores, i, delta| {
            samples
                .iter()
                .zip(scores)
                .zip(&xs)
                .map(|((s, &v), x)| {
                    s.residual_from_score(v + delta * x[i], limit)
                        .unsigned_abs()
                })
                .sum()
        },
        |scores, i, delta| {
            *terms[i] += delta;
            for (v, x) in scores.iter_mut().zip(&xs) {
                *v += delta * x[i];
            }
        },
    );
    crate::TrainingLoss {
        before: best,
        after,
    }
}
