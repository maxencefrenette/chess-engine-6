# Chess Engine 6

Can a handcrafted evaluation function beat Stockfish's NNUE in Stockfish's own search?

[The evaluator](src/eval) scores material from raw bitboards. [The Stockfish
patch](stockfish.patch) passes it the position and shares its read-only state
across search threads.

[Benchmarks](src/benchmark) play both colors from each opening in Stockfish's
UHO Lichess 4852 book. The current baseline is Stockfish 19 with its strength
limit set in [config/evals.toml](config/evals.toml), at 3 seconds plus 30 ms per move, one thread per engine.
The reported Elo difference measures performance against that opponent at
that clock.
