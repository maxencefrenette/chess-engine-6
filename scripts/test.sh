#!/usr/bin/env bash
set -euo pipefail
engine=build/stockfish-blood

scores=$(timeout 15 "$engine" <<'UCI' | awk '/^Blood evaluation:/ {print $3}'
position startpos
eval
position fen 7k/8/8/8/8/8/P7/K7 w - - 0 1
eval
position fen 7k/8/8/8/8/8/P7/K7 b - - 0 1
eval
setoption name Threads value 2
position fen 4k3/8/8/8/8/8/PP6/R1b1K3 w - - 0 1
eval
position fen 1n2k3/8/8/8/8/8/QQ6/4K3 b - - 0 1
eval
quit
UCI
)
if [[ "$scores" != $'0\n208\n-208\n867\n-4295' ]]; then
    echo "Unexpected material scores: $scores" >&2
    exit 1
fi

search=$(timeout 15 "$engine" go depth 4)
grep -q '^info depth 4 ' <<< "$search"
grep -Eq '^bestmove [a-h][1-8][a-h][1-8]' <<< "$search"
echo "UCI evaluation and search passed"
