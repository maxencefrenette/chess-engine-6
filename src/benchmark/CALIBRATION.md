# Estimating Elo from evaluation changes

Run `mise run bench-estimate` to see the current Elo slopes for MAE and latency.
To estimate a change in Elo, pass both differences from the same baseline, new minus old.
For a 1 cp improvement in clipped validation MAE and a 100 ns slower evaluation, run

```sh
mise run bench-estimate -- -1 100
```

The two slopes in `config/eval.toml` are fitted separately. Noise games
give Elo per cp of validation MAE. Delay games give Elo per additional
nanosecond per evaluation. The command reports each contribution and their
sum. Positive Elo favors the change. Treat close calls as
inconclusive. Real evaluation errors can behave differently from synthetic
noise, and the latency cost depends on CPU and time control.

## Recalibrating

```sh
mise run bench-noise       # 0, 80, 160, 225 Stockfish internal units
mise run bench-latency     # 0, 800, 2000 ns
```

Each command plays the same opening pairs at every level, reports Elo against
the configured Stockfish and fits a slope against its zero level. Set `PAIRS`
(default 100) and `PAIR_OFFSET` (default 0) to choose a slice of the book.
Each engine uses one thread, 16 MiB hash and 3+0.03. Fastchess runs one
game per available physical core.

Explicit levels replace the defaults. To share one control between sweeps,
run `mise run bench-noise` followed by `mise run bench-latency 800 2000`.
Pass the six printed match directories to `mise run bench-fit`. You can pool
more slices by including all their directories in the same command. Use the
same binaries, opponent setting and opening set for every level.

Noise is a uniform offset in the requested ±range, fixed per position and
side to move. The noise command measures the actual MAE change on the Parquet
validation split. The latency command times the busy wait including clock
overhead. Both save measurements and PGNs under `bench/results/`.

The fit converts each level's mean score to Elo and subtracts the control's
Elo. It fits each slope through zero, estimating standard errors by leaving
out one opening at a time across all levels and both colors. Copy the two
slopes into `config/eval.toml` after reviewing the results.
