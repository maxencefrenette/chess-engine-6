# Stockfish Rust

A handcrafted evaluator for Stockfish 19. The first version scores material only.
The Cargo workspace contains [chess-eval](crates/eval), the dependency-free
evaluator, and [xtask](xtask), which generates the C++ header and runs
Fastchess benchmarks.

## Getting started

On Linux x86-64, start with mise, Git, GNU Make and g++ installed.
Mise pins Rust 1.95.0, Fastchess and the Stockfish 19 reference binary.

```sh
mise trust
mise install
mise run test
mise run build
mise run uci
```

The build initializes the [Stockfish submodule](vendor/Stockfish) at the
pinned Stockfish 19 release (`sf_19`). It applies [stockfish.patch](stockfish.patch)
in a separate Git worktree at `build/stockfish-patched/`, keeping the submodule
clean. [The build script](scripts/build.sh) skips the NNUE download and
statically links the Rust library into `build/stockfish-rust`. The executable targets
the build machine's CPU. Set `JOBS=4` to limit make parallelism.

Try these commands in the UCI session. The pawn scores +208 for White to move.

```text
position fen 7k/8/8/8/8/8/P7/K7 w - - 0 1
eval
go depth 4
```

Wait for `bestmove`, then enter `quit`.

## Development

- Edit [the evaluator](crates/eval/src/lib.rs) and run
  `mise exec -- cargo test -p chess-eval` for quick unit tests.
  `mise run test` tests both crates without building Stockfish.
  `mise run build` relinks the engine. `mise run uci` starts it interactively.
- Stockfish passes two color bitboards, six piece-type bitboards and the
  side to move. Bit 0 is a1. Rust counts material and returns the score
  from the side to move's perspective in Stockfish internal units. C++
  reserves the tablebase and mate ranges. No NNUE weights are loaded.
- `chess_init()` runs once when Stockfish constructs its default network.
  Workers read the resulting `EvalState` through Stockfish's existing shared
  network replicas. Use inline, pointer-free fields with no padding for
  compatibility with Stockfish's shared memory and raw data hash. Stockfish
  still maintains its per-worker NNUE accumulator bookkeeping.
- The build uses cbindgen to generate `build/chess_eval.h` from the Rust
  types and exported functions. For more position data, update the adapter
  in `build/stockfish-patched/src/evaluate.cpp`. Save your C++ edits with
  `git -C build/stockfish-patched -c diff.suppressBlankEmpty=true diff -U1 --full-index HEAD > stockfish.patch` before rebuilding.
  The build checks that the checkout matches the patch. For a clean rebuild,
  move the generated `build/` directory aside and run `mise run build`.

## Strength benchmarks

The benchmark uses the pinned reference binary and Fastchess on Linux.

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

The benchmark automatically runs `mise run bench-book` to initialize the
[official Stockfish books submodule](vendor/books). The runner reads the
first `PAIRS` positions directly from `UHO_Lichess_4852_v1.epd.zip`. Increasing
the count extends the same sample. Choose the count before testing and compare
runs with the same settings. Repeating identical openings on the same build
does not give independent evidence.

Fastchess reports the Elo difference from the candidate's perspective against this
specific opponent at this clock. The UCI setting is an approximate strength
target. Adding the difference to 2500 does not establish an absolute rating.
For comparable timings, use the same machine with other workloads idle.
The strength limiter can deliberately select a move other than the top
analysis line. Fastchess records these warnings in `match.log`.

Each run under `bench/results/` keeps the candidate binary, exact openings,
hashes, Git revision and working tree status, Fastchess config, PGN and log.
Only matches with verified opening pairs and both colors get a summary.
Results stay local and survive removal of `build/`.
