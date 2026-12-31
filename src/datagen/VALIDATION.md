# Choosing a validation dataset

The useful quantity for hill climbing is how accurately a **change** in WDL
cross-entropy predicts a **change** in Elo against Stockfish 19. Comparing
absolute loss across datasets would favor some label distributions.

![Validation dataset comparison](../../charts/validation-dataset.svg)

## Run

```sh
mise run match-validation-dataset
```

Start with the current `weights/`, the usual Parquet dataset from
`mise run convert`, and the project tools. The first run uses `curl` and
`xz` to read pinned public data. Rust drives generation, fine-tuning, WDL
scoring, matches and reporting. The run copies the weights and engines
into a new `results/validation-dataset/run-…` directory. It leaves the
benchmark baseline, current weights and calibration unchanged.

Set match and sampling budgets in
[`config/eval.toml`](../../config/eval.toml) under
`experiments.validation_dataset`. Generation profiles live in
[`config/datagen.toml`](../../config/datagen.toml). At the defaults, allow
for 1,840 generation games and 12,000 measurement games. Timed games and
searches vary between runs. Seeds fix subsampling, model order and the
bootstrap.

After preparation writes `plan.toml`, resume an interrupted match with
`mise run match-validation-dataset -- --resume DIR`. Each completed block
is checked against its engine and weight hashes, opening list and PGN.
The runner replays incomplete blocks. Use `mise run validation-dataset-chart`
to recompute the comparison from [saved measurements](../../charts/validation-dataset.toml)
without engines or weights.

The runner copies the development and confirmation picks to
`data/validation/` with their content hashes and prints benchmark commands.
Check each pick's results on the *next* stage before adopting it.
To inspect any candidate,
substitute the run directory for `DIR` and the dataset name for `NAME`.

```sh
mise run benchmark -- --validation DIR/sets/NAME.parquet
mise run benchmark -- --validation DIR/sets/NAME.parquet --weights my-candidate
mise run benchmark -- --validation DIR/sets/NAME.parquet --test-positions 8192
```

This mode reports validation WDL and a timing pass. The read and score
time excludes weight loading and the separate latency pass. The last command
reproduces the short comparison. Use the **same file and sample size**
for both sets of weights. Multiply the difference in nats, candidate
minus original, by the corresponding Elo/nat slope in the report.

## Candidates

- **binpack** uses the ordinary validation sample. **no-check** excludes
  check positions, **close-binpack** keeps scores within 160 cp and
  **middlegame** keeps boards with at least 17 pieces.
- **fishnet**, **analysis** and **t91** use pinned slices of
  [Lichess Fishnet](https://huggingface.co/datasets/Lichess/fishnet-evals/tree/1b6d7c91ddef44ec89efe64e47a2e313b7648ece),
  [Lichess position analysis](https://huggingface.co/datasets/Lichess/chess-position-evaluations/tree/8c5285259fdbf3218bf2582de9775dd1378f520b)
  and [Luminex T91](https://huggingface.co/datasets/changcheng967/luminex-t91-training-data/tree/8c95c647453d8f127ea4d2b2c4b131e0f59d0956).
  The importer verifies byte ranges by BLAKE3 and checks the sign of
  nontrivial scores against fresh searches separately for each side.
  The sampled T91 scores agree with White's perspective. For analysis
  it takes the first PV of the largest search, with at least 100k nodes.
- **fast** and **slow** use Stockfish self-play. **mixed** uses
  Stockfish moves in games against the current evaluator. **high-work**
  pools the top quartile by nodes within each profile. **contested**
  pools scores within 160 cp.
- **tree** samples actual evaluator calls in replayed Rust searches.
  Roots are sampled in proportion to nodes. The instrumented build emits
  every 128th call. An independent Stockfish search labels each sampled
  FEN, preserving castling, en passant and the halfmove clock.
  **static** uses Stockfish's static score on those boards. **quiet-tree**
  requires agreement within 40 cp. **close-tree** keeps search scores
  within 160 cp.
- **hybrid** combines up to 8,192 examples each from fast, T91, tree and
  analysis.

`mise run datagen` runs the generation profiles alone. Give one or more
names to select them, for example `mise run datagen -- fast`. Add a
profile with a unique name, `self_play`, `time_control`, `opening_pairs`
and a zero-based book `offset`. Optional filters are `min_nodes`,
`max_cp` (absolute), `skip_plies` and `stride`. The command writes PGNs
and a standalone `positions.parquet` under `data/datagen/PROFILE/HASH/`.
It keeps the position before the move, side-relative search cp, opening
and node count. The experiment uses only the three named profiles above.

## Comparison

1. Reserve distinct book positions for generation, development,
   confirmation and follow-up. Keep both colors together. Every third generation
   opening supplies fine-tuning data. Public sources use two disjoint
   spans with a gap. Remove any fine-tuning board and turn that occur
   anywhere in validation, including inputs from another source.
2. Build 36 variants from the same current weights. Nine sources each
   supply a light and a stronger fine-tune. Eighteen changes to feature
   weights, output scale and quantization probe errors outside those
   fine-tunes. Score every variant and the unchanged control on every
   dataset with the benchmark's clipped WDL cross-entropy.
3. Play paired openings against unrestricted Stockfish. Run the control
   twice per stage. Reverse the shuffled schedule in the second half.
   Convert each model's game score to Elo with one extra draw, then
   subtract the control's Elo on the same openings.
4. On 20 development changes, hold out one whole family at a time.
   Fit a nonpositive Theil–Sen slope to the other families and control.
   Predict the held-out Elo changes from that slope times their WDL
   changes. Freeze the dataset with the smallest root mean squared
   error (RMSE) and refit its slope on all development changes.
5. Check that choice on 12 unseen changes and new openings. Compare
   against the original sample fitted by the same procedure. The short
   comparison uses evenly spaced rows and the same count per dataset.
   The 95% interval resamples opening pairs 10,000 times, independently
   by stage and jointly across models, refitting both slopes each time.
   The report also checks how often the choice wins in 1,000 development
   resamples, prints the error for fine-tunes alone and shows how the
   comparison changes when each confirmation family is left out.
6. Freeze the sample with the lowest confirmation RMSE for a separate
   follow-up. Keep its original development slope. Compare it to the
   binpack on four new changes and one quarter as many openings (40 pairs
   by default). Each change reduces one group of weights by 75%. These
   groups describe attacked and pinned pieces, material differences,
   piece counts and king-relative piece locations. The follow-up
   never changes the primary comparison. If a variant wins or loses
   every game, resampling its openings gives a constant score. The
   report keeps the smoothed Elo in the total and also shows the
   sensitivity to dropping those variants.

The intervals condition on the chosen datasets and model families. They
don't measure uncertainty from choosing new families or regenerating
the samples. Public prefixes may have ordering bias and lack game IDs.
The overlap check covers the experiment's fine-tuning data. The original
weights may have seen related positions during pretraining.

Large regressions dominate RMSE. Check how many changes actually beat
the control and inspect the fine-tune results before using a dataset to
rank small gains. A low error on weakened models alone gives little
evidence that the proxy can distinguish two near-equal candidates.

For a change to one evaluator, check coverage with `--breakdown`.
An absent material class contributes zero to the dataset's WDL change
regardless of the size of the change in playing strength.
