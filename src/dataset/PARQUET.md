# Evaluation positions

Run `mise run convert` from the workspace root to convert the **entire** binpack
from `config/eval.toml` into `dataset.parquet` (default `data/positions/`).
The input stays in place. Training and benchmarking read the first `dataset.sequences`
complete sequences from Parquet by default. Both accept `--offset N` to skip
N sequences and `--sequences N` to set the count before evaluator selection.
The 90/10 split always uses original sequence IDs.

Both tasks accept evaluator paths relative to `weights/` without the `.bin`
extension, or whole folders (`openings`, `middlegame`, `endgame`). With no
arguments they use all positions. Use `--list` to see available names.
Exact material classes also accept short names such as `KRPPPvKRPPP`.

```sh
mise run train -- --weights results/run-1 --init-from endgame/rooks-6p KRPPPvKRPPP
mise run benchmark -- --weights results/run-1 --fast KRPPPvKRPPP
mise run benchmark -- --weights results/run-1
mise run train -- --from results/run-1 --weights results/run-2 --offset 100000 --sequences 50000 KRPPPvKRPPP
```

Training reads starting weights from `weights/` and initializes missing models.
An explicit `--from DIR` requires the input files to exist. With `--init-from NAME`,
training starts each selected target from that single compatible evaluator.
Training writes to `--weights DIR` (default `weights/`) and refuses to replace
existing files. Benchmarking uses `--weights DIR` as an overlay. Missing models
come from `weights/`. Invalid files fail the run. Stockfish builds always
embed the repository's `weights/` files.

`benchmark --fast` filters to validation sequences in Polars and measures one
latency pass. Use a full run for baseline comparisons and Elo estimates.

```sh
mise run capture-trace
mise run benchmark -- --trace-only
mise run benchmark -- --trace --weights results/run-1
```

Capture replaces the local `data/search.trace` with evaluation calls from ten
single-threaded Stockfish searches. Reuse that file across experiments. Timed
searches can produce different traces on each capture. Replay measures the Rust
entry point in recorded order and preserves repeated calls. Evaluator selections
filter the trace. `--trace-only` skips Parquet. `--trace` keeps the usual MAE
and uses replay for overall latency. Breakdown rows still time validation positions.
Use `--trace --save-baseline` to replace the single local baseline with a trace run.
Comparisons require the same trace and validation window.

Polars filters by family, piece count and sequence range. For exact material
classes in mixed partitions, it also filters on the non-pawn material key
to skip unrelated row groups. The Rust router then checks each candidate,
including pawn distribution and bishop colors.

Training partitions each batch by evaluator and split, preserving source
order within each group. Benchmarking aggregates errors batch by batch.
With `--breakdown`, it also groups validation errors by evaluator. Metrics
cover the combined selection. Only selected trainable evaluators can save weights.

For another dataset, give it a separate output directory.

```sh
mise run convert -- data/another.binpack data/another
```

Rerun the same command after an interruption. Each block is published by
directory rename. The converter checks completed blocks against the source
path, length, modification time, byte range, sequence offset and Parquet footer
row counts. The final `_index` lists each block's last sequence ID and its
available families. The Rust reader requires this index.

## Layout

`block=00001/family=bvn/positions.parquet` contains bishop versus knight
positions of either color, with any number of pawns. The other dedicated
families are `pawns`, `nvn`, `bvb`, `rvr` and `qvq`. Remaining positions use
`other02-08`, then two-piece ranges through `other31-32`. These are material
classes. The evaluator still decides which instance handles each position.

A block spans 128 complete binpack chunks, except the first (8 chunks to
keep small samples cheap) and the last. Files are clustered by material,
piece count and source order. Row groups end at a key change after 8,192
rows or at 65,536 rows. This lets readers skip groups using min/max
statistics and keeps neighboring positions together for compression.

| Column | Meaning |
| --- | --- |
| `material` | Each side's queen, rook, bishop and knight counts occupy four hex digits in that order. The larger key comes first. BvN is `0x0010_0001`. |
| `piece_count` | Total pieces including kings and pawns. |
| `sequence_id` | One-based ID shared by the stem and all continuations. Multiples of 10 are validation. |
| `score` | Signed 16-bit Stockfish units from the side to move, before conversion to cp or clipping. |
| `white_to_move` | Boolean. |
| `white`, `pawns`, `knights`, `bishops`, `rooks`, `queens`, `kings` | Unsigned 64-bit bitboards with bit 0 at a1. Black occupancy is the union of the six piece masks with white squares removed. |

The files use Zstd level 1 and delta packing for sequence IDs and scores.
They preserve evaluator inputs. Keep the binpack for moves, ordering within
a sequence, castling rights, en passant, game results and other game state.

## Selective reads

Enable the `polars` feature of `chess-dataset` to use the reader. The index
selects blocks by sequence ID. A Rust Polars lazy scan pushes the family
predicate into Hive partition pruning and uses Parquet statistics for row
groups. It streams batches of just the evaluator columns.

```rust
use chess_dataset::{Split, parquet};
use polars::prelude::{col, lit};
use std::path::Path;

let bvn = col("family").eq(lit("bvn")).and(col("piece_count").gt_eq(lit(5)));
let mut validation = 0;
parquet::read(Path::new("data/positions"), 1_000_000, bvn, |id, _position| {
    if Split::for_sequence(id) == Split::Validation {
        validation += 1;
    }
})?;
```

For a DuckDB scan of every BvN validation position, restrict the glob directly.

```sql
SELECT piece_count, count(*) AS positions
FROM read_parquet('data/positions/block=*/family=bvn/positions.parquet')
WHERE sequence_id % 10 = 0
GROUP BY piece_count
ORDER BY piece_count;
```
