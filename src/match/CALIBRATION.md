# Estimating Elo from evaluation changes

Save a baseline before changing the evaluator, then compare on the same machine.

```sh
mise run benchmark -- --save-baseline
# Make the evaluation change.
mise run benchmark
```

The first command saves validation scores in `results/benchmark/baseline.toml`
and copies the benchmark executable and all resolved weights into the adjacent
`replay/` directory. Git ignores both. Saving again replaces the snapshot.
Only use locally generated snapshots, since comparison executes the saved binary.

Comparisons warm up both versions and time six pairs on the same positions
in the same order, alternating which version goes first. Each version runs in a
separate worker. On Linux both workers use the same logical CPU for timing.
Timing includes routing and excludes loading, Parquet reads and communication between processes. The
latency contribution uses the median of the six candidate-minus-baseline differences.
Standalone measurements use five passes. Fast mode takes one pass and skips comparison.
Use the same full baseline for targeted comparisons.

```sh
mise run benchmark -- --changed --weights results/trial
mise run benchmark -- KRvKN KRvKB
```

`--changed` hashes the resolved checkpoints, including metadata and fallback
files. Name evaluators, families or phases explicitly for code-only changes.
Both workers load only the selected weights. The benchmark checks the selected
validation positions against the saved per-evaluator fingerprints before scoring
the change. Use a full comparison for routing changes or shared code.

The projection assumes other evaluators are unchanged. WDL and weighted size
use the selected fraction of validation positions. Latency uses that fraction
or the selected fraction of trace calls with `--trace`. Training costs apply in
full. Timing a subset changes cache behavior, so confirm close decisions with
a full run.

MAD is the median absolute deviation from the median. The benchmark flags changes
within one paired MAD of zero or whose direction varies across pairs. The adjusted
range varies only the latency term over the observed pairs. It excludes other
uncertainty, such as calibration error or training variability. Repeat close
comparisons on an idle machine.

The adjusted score subtracts each change in cost times its current rate in
`config/eval.toml` under `[penalties]`. These preferences leave predicted Elo unchanged.
Weighted size averages the compressed file size over validation positions. Fixed
evaluators count toward the registry total and contribute zero bytes.

Each checkpoint stores its latest fitted row count, warm or cold start, and
share of elapsed training time in a 24-byte header. Rows exclude validation and
fixed evaluators. Each row counts once regardless of epochs. Warm starts add
the new time to the checkpoint's previous total. Timing covers initialization
through compression and temporary file writes. The trainer divides this wall
time among checkpoints in proportion to
each worker's time fitting, validating and writing that evaluator.

Benchmark sums the headers of the actual files loaded, including fallback weights.
The sum is an estimate for sets assembled from multiple runs. Baselines store
these totals. Training penalties require complete metadata on both sides and
matching start types (warm, cold or mixed). Older weights still load.

Run `mise run match-estimate` to see the current Elo slopes for WDL cross-entropy and latency.
To estimate a change in Elo, pass both differences from the same baseline, new minus old.
For a 0.01 nat improvement in clipped validation WDL cross-entropy and a 100 ns slower evaluation, run

```sh
mise run match-estimate -- -0.01 100
```

The two slopes in `config/eval.toml` are fitted separately. The validation metric experiment
uses a robust fit and gives −358.012052 Elo per nat of validation WDL
cross-entropy. Both training and benchmarking use the same clipped scores
and Stockfish 19 probabilities. The target distribution has its own entropy,
so even matching the search score exactly can give a positive loss. Delay games give Elo per additional
nanosecond per evaluation. The command reports each contribution and their
sum. Positive Elo favors the change. Treat close calls as
inconclusive. Real evaluation errors can behave differently from synthetic
noise, and the latency cost depends on CPU and time control.

## Recalibrating

```sh
mise run match-validation-metric    # control and 14 noise conditions
mise run match-latency              # 0, 800, 2000 ns
```

Each command plays the same opening pairs at every level against full-strength
Stockfish 19. Set `PAIRS` and `PAIR_OFFSET` to choose a slice of the book.
Each engine uses 16 MiB of hash. A temporary copy of the evaluator binary
keeps it fixed during the sweep. The measurements, engine hashes, opening
lists and PGNs remain in `results/match/`.

Set clocks in `config/eval.toml`.

| Mise task | Time control |
| --- | --- |
| `match` | `stockfish.time_control` |
| `match-validation-metric` | `experiments.validation_metric.time_control` |
| [`match-validation-dataset`](../datagen/VALIDATION.md) | `experiments.validation_dataset.time_control` |
| `match-latency` | `experiments.latency.time_control` |

All four default to `"3+0.03"` (seconds per game plus seconds per move).
Use `"3"` for no increment. The separate trace capture task uses
`capture.movetime_ms` per search, defaulting to 220 ms. Saved matches and
charts retain the clock recorded when the games were played.

## Latency calibration

![Measured evaluation delay and Elo against Stockfish 19](../../charts/latency.svg)

`mise run match-latency` plays a sweep and prints a fit. Pass explicit delays
in nanoseconds to replace the defaults, for example
`mise run match-latency -- 0 500 1000`. Include zero for the control.
Each delay includes the measured cost of the clock reads and spin loop.

- `mise run match-fit -- <directories...>` verifies the games, combines the
  runs and writes [paired scores](../../charts/latency.toml) and the plot.
- `mise run match-fit` redraws the plot from those scores without running engines.

Use the same binaries, book and clock throughout. Every opening needs both
colors at zero delay and at least one positive delay. Additional levels can
use subsets of those openings. The book offset identifies each opening, and
the importer checks the FEN wherever slices overlap.

The saved run covers 453 openings starting at offset 100. All openings
have a control and a 2,000 ns condition. Three disjoint 60-opening slices
also have one intermediate delay each (800, 400 and 1,400 ns, respectively).
The two endpoints give the most leverage on the slope. The intermediate
levels check the straight-line assumption. Four batches ran the control
before the largest delay and four ran it afterwards. The score file records
their exact order, offsets and measured times.

The regression estimates a straight line in Elo, with a free intercept.
For measured delay `x` in nanoseconds the expected game score is
`1 / (1 + 10^(-(intercept + slope × x) / 400))`. Fit this curve to points
scored (win = 1, draw = ½, loss = 0), weighting every game equally. The control
contributes according to its sample size. A small batch with no points
can still contribute to the fit. The plot pools games
at each requested level for display. The fit uses each batch's measured delay.

For the 95% interval and pointwise confidence band, refit after dropping each
opening in turn, including both colors and all its delays. Use 1.96 times
the resulting jackknife standard error. This measures variation across
openings and game results. It excludes uncertainty about the shape of the
curve and changes in hardware, search or time control.

Copy the slope in Elo/ns to `calibration.elo_per_eval_ns`. A negative slope
means faster evaluation is worth Elo. The slope describes the tested range.
Small speedups extrapolate just past its zero-delay endpoint.

## Validation metric experiment

The experiment compares how well each validation metric predicts changes in Elo.

The saved experiment uses 45 paired openings per condition against unrestricted
Stockfish 19 (1,350 games). Another 55 paired openings for the first six
conditions provide a separate check (660 games). The command defaults to
a larger sweep. Use `PAIRS=45 mise run match-validation-metric` to repeat the main sample.

![Seven validation metrics and a fixed blend vs match Elo](../../charts/validation-metric.svg)

```sh
mise run match-metrics              # score current weights on the test split, no games
mise run match-charts               # redraw from charts/validation-metric.toml, no weights or data needed
mise run match-validation-metric    # measure all conditions, play the matches, replace both artifacts
```

The experiment uses the same weights and Parquet test sample as the benchmark.
It evaluates each position once, then applies the same perturbations as the
experimental engine. Search scores are the targets. The training split and
game outcomes never enter the offline metrics.

Each condition plays the same 100 openings in both colors by default, for
3,000 games total. Set `PAIRS` and `PAIR_OFFSET` to change the book slice.
All matches use unrestricted Stockfish 19. In `config/eval.toml`,
`experiments.validation_metric.opening_pairs` controls the default experiment size. The opening book and
hash size follow the standard match. Timed games vary between runs.

| Condition | Low | High | Effect |
| --- | ---: | ---: | --- |
| Uniform | 120 | 240 | Add a uniform offset within ±level |
| Rare | 500 | 1000 | Apply uniform noise on roughly 1 in 16 positions |
| Near equality | 160 | 320 | Apply uniform noise when the original absolute score is ≤300 |
| Far from equal | 240 | 480 | Apply uniform noise when the original absolute score is >300 |
| Bishop bias | 120 | 240 | Add level per extra bishop for the side to move |
| Compression | 25% | 50% | Reduce score magnitude |
| Expansion | 25% | 50% | Increase score magnitude |

The control has no perturbation. Additive levels and the threshold use
Stockfish internal units. A hash of the bitboards and side to move fixes the
noise across transpositions and couples the low and high levels.

### Reading the charts

Both search and predicted scores are converted to centipawns and clipped
to ±`wdl.limit_cp` before computing any metric. Alongside clipped MAE and RMSE we use

- Huber loss divided by its 50 cp threshold, quadratic below 50 cp and linear above.
- Sigmoid MAE after applying the logistic function to cp / 100.
- Cross-entropy in nats between Stockfish 19's WDL distributions for the search
  and predicted scores, using its material-dependent model.
- Fraction of predictions with the wrong sign, treating zero as a separate sign.
- Ordering error on disjoint consecutive test positions of equal piece count.
  Equal search scores are skipped and tied predictions count half. This measures
  relative scoring across positions. The sample lacks sibling-move labels.

Each dot represents one condition. Elo is relative to the configured opponent.
We add one draw per condition before the log-odds conversion to keep extreme
results finite. Each line uses Theil–Sen regression. Its slope is the
median slope between pairs of conditions with distinct metric values.
The intercept is the median of Elo minus slope times metric value.
R² uses all 15 conditions and can be negative for this robust estimator.
We chose this fit after seeing the large bishop bias result, so the
comparison is exploratory.

**Held-out error** asks how well the model predicts an unseen kind of error.
Fit on the control and six noise types, then predict both levels of the seventh.
Repeat for each type and compute RMSE over the 14 Elo predictions. The baseline
predicts the median Elo of the remaining conditions in each fold.

**Fixed blend** adds clipped RMSE in cp to 75 times WDL cross-entropy in
nats. Lower is better. The coefficient approximates the ratio of the individual
Elo slopes from the earlier 3190 pilot (641 / 8.48).
We fixed the relative weight before completing the unrestricted matches.

`match-metrics` applies the configured WDL slope to the change from the
experiment control when the test samples match. The benchmark also measures
latency and compares against your saved local baseline.

**95% intervals** use 10,000 bootstrap draws with seed 42. We sample opening
pairs with replacement, keeping both colors together and applying the exact
same indices to every condition. Each draw recomputes Elo, the robust fits
and held-out errors. The interval excludes the bottom and top 2.5%
of the results. Compare metrics using paired differences in prediction error.
A negative difference favors the first metric. The intervals describe
variation across openings for these fixed perturbations and this test sample.
They do not measure generalization to new evaluator designs or account for
selecting a winner among multiple metrics.

To rebuild the data file from saved games, run `mise run match-charts --`
followed by all 15 match directories. If some conditions played more games,
set `PAIRS` to the common prefix length to compare the same opening pairs.
The `extra` scores beyond this prefix are excluded from model fitting and
bootstrapping. The command reports Elo RMSE on those additional
openings separately for the conditions that played them.

Import verifies the PGNs, paired openings, engine hashes from the manifests
and test sample identity. The
[chart data](../../charts/validation-metric.toml) stores raw metric values (fractions
for percentages) and paired scores in the same sorted opening order.
