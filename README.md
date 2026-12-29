# Stockfish Blood

A handcrafted evaluator for Stockfish 19. The first version scores material only.
Playing strength against NNUE has yet to be measured.

## Getting started

On Linux x86-64, start with mise, Git, GNU Make and g++ installed.
Mise provides Blood 0.0.26 and Clang 21.1.8 for the Blood compiler.

```sh
mise trust
mise install
mise run test
mise run uci
```

The build initializes the [Stockfish submodule](vendor/Stockfish) at the
pinned Stockfish 19 release (`sf_19`). It applies [stockfish.patch](stockfish.patch)
in a separate Git worktree at `build/stockfish-patched/`, keeping the submodule
clean. It skips the NNUE download and statically
links the Blood library into `build/stockfish-blood`. The executable targets
the build machine's CPU. Set `JOBS=4` to limit make parallelism.

Try these commands in the UCI session. The pawn scores +208 for White to move.

```text
position fen 7k/8/8/8/8/8/P7/K7 w - - 0 1
eval
go depth 4
```

Wait for `bestmove`, then enter `quit`.

## Development

- Edit [lib.blood](lib.blood) and run `mise exec -- blood test` for quick unit
  tests. Run `mise run build` to relink the engine or `mise run test` to also
  check the UCI scores and a short search.
- Stockfish passes two color bitboards, six piece-type bitboards and the
  side to move. Bit 0 is a1. Blood counts material and returns the score
  from the side to move's perspective in Stockfish internal units. C++
  reserves the tablebase and mate ranges. No NNUE weights are loaded.
- Blood's `init()` runs once when Stockfish constructs its default network.
  Workers read the resulting `State` through Stockfish's existing shared
  network replicas. Use inline, pointer-free fields with no padding for
  compatibility with Stockfish's shared memory and raw data hash. Stockfish
  still maintains its per-worker NNUE accumulator bookkeeping.
- Change weights, state and scoring in [lib.blood](lib.blood). Blood generates
  `build/chess_eval.h`. If you need more position data, update the adapter
  in `build/stockfish-patched/src/evaluate.cpp`. Save your C++ edits with
  `git -C build/stockfish-patched -c diff.suppressBlankEmpty=true diff -U1 --full-index HEAD > stockfish.patch` before rebuilding.
  The build checks that the checkout matches the patch. For a clean rebuild,
  move the generated `build/` directory aside and run `mise run build`.

## Strength benchmarks

Install the pinned Fastchess and official Stockfish 19 binaries with
`mise install`. The Linux benchmark uses curl, unzip and flock.

```sh
mise run bench                # 100 opening pairs, 200 games
PAIRS=25 mise run bench       # 50-game calibration
mise run bench-history        # Review verified timed matches
```

The only match parameter is `PAIRS`. Both engines get 3 seconds per game
plus 30 ms per move, one search thread, 16 MiB of hash and no pondering.
Only the official Stockfish 19 opponent has `UCI_LimitStrength=true` and
`UCI_Elo=2500`. Fastchess plays one game per available physical core and
pins both engines in each game to the same logical CPU. The script excludes
SMT siblings and prevents overlapping matches in the same checkout.

`mise run bench-book` caches Stockfish's
[UHO_Lichess_4852_v1.epd](https://github.com/official-stockfish/books/tree/221d01bda37e5378544665be046ba9bfe78ff30a)
in `build/`. Matches use the first `PAIRS` positions in file order. Increasing
the count extends the same sample. Choose the count before testing and compare
runs with the same settings. Repeating identical openings on the same build
does not give independent evidence.

Fastchess reports the Elo difference from Blood's perspective against this
specific opponent at this clock. The UCI setting is an approximate strength
target. Adding the difference to 2500 does not establish an absolute rating.
For comparable timings, use the same machine with other workloads idle.
The strength limiter can deliberately select a move other than the top
analysis line. Fastchess records these warnings in `match.log`.

Each run under `bench/results/` keeps the candidate binary, exact openings,
hashes, Git revision and working tree status, Fastchess config, PGN and log.
Only matches with verified opening pairs and both colors get a summary.
Results stay local and survive removal of `build/`.
