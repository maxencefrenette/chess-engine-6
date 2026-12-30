# Estimating Elo from evaluation changes

Save a baseline before changing the evaluator, then compare on the same machine.

```sh
mise run benchmark -- --save-baseline
# Make the evaluation change.
mise run benchmark
```

The first command creates or replaces `results/benchmark/baseline.toml` locally.
Git ignores this directory. The comparison uses validation WDL cross-entropy and the median
time per evaluation across five single-threaded passes through the in-memory
validation positions. Timing includes routing and excludes Parquet reads.
Repeat close comparisons on an idle machine to check timing variation.

Full runs automatically compare against the saved baseline when it exists.
Pass evaluator names to narrow the selection and skip the comparison. Elo estimates require the full selection because
the slopes were fitted across all evaluators.

Run `mise run match-estimate` to see the current Elo slopes for WDL cross-entropy and latency.
To estimate a change in Elo, pass both differences from the same baseline, new minus old.
For a 0.01 nat improvement in clipped validation WDL cross-entropy and a 100 ns slower evaluation, run

```sh
mise run match-estimate -- -0.01 100
```

The two slopes in `config/eval.toml` are fitted separately. The robust fit in
`mise run match-charts` gives −358.012052 Elo per nat of validation WDL
cross-entropy. Both training and benchmarking use the same clipped scores
and Stockfish 19 probabilities. The target distribution has its own entropy,
so even matching the search score exactly can give a positive loss. Delay games give Elo per additional
nanosecond per evaluation. The command reports each contribution and their
sum. Positive Elo favors the change. Treat close calls as
inconclusive. Real evaluation errors can behave differently from synthetic
noise, and the latency cost depends on CPU and time control.

## Recalibrating

```sh
mise run match-noise       # 0, 80, 160, 225 Stockfish internal units
mise run match-latency     # 0, 800, 2000 ns
```

Each command plays the same opening pairs at every level, reports Elo against
the configured Stockfish and fits a slope against its zero level. Set `PAIRS`
(default 100) and `PAIR_OFFSET` (default 0) to choose a slice of the book.
Each engine uses one thread and 16 MiB hash. Fastchess runs one game per
available physical core.

Set clocks in `config/eval.toml`.

| Mise task | Time control |
| --- | --- |
| `match` | `stockfish.time_control` |
| `match-noise`, `match-study` | `experiments.noise.time_control` |
| `match-latency` | `experiments.latency.time_control` |

All three default to `"3+0.03"` (seconds per game plus seconds per move).
Use `"3"` for no increment. The separate trace capture task uses
`capture.movetime_ms` per search, defaulting to 220 ms. Saved matches and
charts retain the clock recorded when the games were played.

Explicit levels replace the defaults. To share one control between sweeps,
run `mise run match-noise` followed by `mise run match-latency 800 2000`.
Pass the six printed match directories to `mise run match-fit`. You can pool
more slices by including all their directories in the same command. Use the
same binaries, time control, opponent setting and opening set for every level.

Noise is a uniform offset in the requested ±range, fixed per position and
side to move. The noise command measures the actual WDL cross-entropy change on the Parquet
validation split. The latency command times the busy wait including clock
overhead. Both save measurements and PGNs under `results/match/`.

The fit converts each level's mean score to Elo and subtracts the control's
Elo. It fits each slope through zero, estimating standard errors by leaving
out one opening at a time across all levels and both colors. Use the delay slope for
`calibration.elo_per_eval_ns`. The uniform noise slope is a diagnostic.
Use the multi-condition Theil–Sen slope from `mise run match-charts` for
`calibration.elo_per_wdl_nat`.

## Which test metric predicts Elo?

The saved study uses 45 paired openings per condition against unrestricted
Stockfish 19 (1,350 games). Another 55 paired openings for the first six
conditions provide a separate check (660 games). The command defaults to
a larger sweep. Use `PAIRS=45 mise run match-study` to repeat the main sample.

![Seven test metrics and a fixed blend vs match Elo](../../charts/noise.svg)

```sh
mise run match-metrics    # score current weights on the test split, no games
mise run match-charts     # redraw from charts/noise.toml, no weights or data needed
mise run match-study      # measure all conditions, play the matches, replace both artifacts
```

The study uses the same weights and Parquet test sample as the benchmark.
It evaluates each position once, then applies the same perturbations as the
experimental engine. Search scores are the targets. The training split and
game outcomes never enter the offline metrics.

Each condition plays the same 100 openings in both colors by default, for
3,000 games total. Set `PAIRS` and `PAIR_OFFSET` to change the book slice.
The study defaults to unrestricted Stockfish 19. In `config/eval.toml`,
`experiments.noise.opening_pairs` controls the default sample size. Set `experiments.noise.uci_elo`
to limit the opponent for a separate study. Book,
hash and threads follow the standard match. Timed games vary between runs.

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
study control when the test samples match. The benchmark also measures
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
[chart data](../../charts/noise.toml) stores raw metric values (fractions
for percentages) and paired scores in the same sorted opening order.
