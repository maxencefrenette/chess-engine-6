# Chess Engine 6

Can an agent-optimized evaluation function beat Stockfish's NNUE in Stockfish's own search?

The idea of this project is to use agents to make a HCE that is more complex than humans would have been able to manage and hopefully beat the stockfish NNUE eval. Some research directions include:

- Tons of material-specific rules that evaluate super fast on CPU
- Many specialized neural nets for different kinds of positions
- Large lookup tables optimized to maintain fast search
