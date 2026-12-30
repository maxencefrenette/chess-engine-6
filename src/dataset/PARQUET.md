# Evaluation positions

Run `mise run convert` from the workspace root to convert the **entire** binpack
from `config/eval.toml` into `dataset.parquet` (default `data/positions/`).
The input stays in place. Training and benchmarking read the first `dataset.sequences`
complete sequences from Parquet. The limit applies before evaluator selection.

Both tasks accept evaluator paths relative to `weights/` without the `.bin`
extension, or whole folders (`openings`, `middlegame`, `endgame`). With no
arguments they use all positions. Use `--list` to see the available names. The exact evaluators
`draw` and `kpk` are available for benchmarking only.

```sh
mise run benchmark -- --list
mise run benchmark middlegame
mise run benchmark endgame/bvb-same endgame/bvb-opposite
mise run train -- --weights results/run-1 endgame/bvn
mise run benchmark -- --weights results/run-1 endgame/bvn
mise run train -- --from results/run-1 --weights results/run-2 endgame/bvn
```

Training reads starting weights from `weights/` and initializes missing models.
An explicit `--from DIR` requires all selected input files. Training writes to
`--weights DIR` (default `weights/`) and refuses to replace any existing file.
It saves unchanged models too, so you can benchmark the same selection from
the output directory. Benchmarking defaults to `weights/` and requires all
selected files in the chosen directory. Stockfish release builds always embed
the repository's `weights/` files.

Targeted runs read candidate partitions once and use the engine's router to
select matching rows. For example, both bishop-versus-bishop evaluators use
the same partition. Metrics cover the combined selection. Only the selected
trainable evaluators can save weights.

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
