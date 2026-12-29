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
quit
UCI
)
if [[ "$scores" != $'0\n208\n-208' ]]; then
    echo "Unexpected material scores: $scores" >&2
    exit 1
fi

search=$(timeout 15 "$engine" go depth 4)
grep -q '^info depth 4 ' <<< "$search"
grep -Eq '^bestmove [a-h][1-8][a-h][1-8]' <<< "$search"
echo "UCI evaluation and search passed"
