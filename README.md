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
