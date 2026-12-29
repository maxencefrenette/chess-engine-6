# Evaluation positions

Run `mise run convert` from the workspace root to convert the **entire** binpack
from `config/eval.toml` into `data/positions/`. The input stays in place.
The sequence limit applies to training and MAE only. Both tasks still read
the original binpack by default.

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

With the `parquet` feature on `chess-dataset`, the reader prunes blocks,
families and row groups before checking individual rows.

```rust
use chess_dataset::{Split, parquet::Filter};
use std::path::Path;

let filter = Filter {
    material: Some(0x0010_0001),
    sequences: 1..=1_000_000,
    ..Filter::default()
};
let mut validation = 0;
filter.read(Path::new("data/positions"), |id, _position| {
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
