#!/usr/bin/env bash
set -euo pipefail

# Keep the comparison profile fixed, including when invoked outside mise.
if (( $# )) || [[ -v CONCURRENCY || -v NODES || -v SF_NODES || -v TC || -v SF_ELO ]]; then
    echo "Only PAIRS can be set. This is a timed match with one core per game against Elo-limited Stockfish." >&2
    exit 1
fi
readonly elo=2500 tc=3+0.03
readonly opponent="SF19-Elo$elo"
pairs=${PAIRS:-100}
book=build/UHO_Lichess_4852_v1.epd
limit=$(wc -l < "$book")
if [[ ! $pairs =~ ^[1-9][0-9]{0,6}$ ]] || (( pairs > limit )); then
    echo "PAIRS must be between 1 and $limit" >&2
    exit 1
fi

# Select one allowed logical CPU per physical core, including restricted cpusets.
mapfile -t cpus < <(awk '/^Cpus_allowed_list:/ {
    n = split($2, ranges, ",")
    for (i = 1; i <= n; i++) {
        count = split(ranges[i], ends, "-")
        for (j = ends[1]; j <= ends[count]; j++) print j
    }
}' /proc/self/status | while read -r cpu; do
    echo "$cpu $(cat /sys/devices/system/cpu/cpu"$cpu"/topology/thread_siblings_list)"
done | awk '!seen[$2]++ {print $1}')
concurrency=${#cpus[@]}
(( concurrency > 0 )) || { echo "No available cores" >&2; exit 1; }
cpu_list=$(IFS=,; echo "${cpus[*]}")
mkdir -p bench/results
exec 9>bench/results/match.lock
flock -n 9 || { echo "A benchmark is already running." >&2; exit 1; }

baseline=$(command -v stockfish-linux-x86-64-universal)
revision=$(git rev-parse --short HEAD)
if [[ -n $(git status --porcelain) ]]; then revision+=-dirty; fi
run=$(mktemp -d "bench/results/$(date -u +%Y%m%dT%H%M%SZ)-$revision-elo$elo-XXXXXX")
echo "Match files: $run"
head -n "$pairs" "$book" > "$run/openings.epd"
# Keep the executable stable even if another build starts during the match.
cp build/stockfish-blood "$run/Blood"
{
    git rev-parse HEAD
    git status --short
    fastchess -version
    echo "CPUs $cpu_list, TC $tc, opponent $opponent"
    echo "Book: $book, first $pairs positions"
    sha256sum "$run/Blood" "$baseline" "$run/openings.epd"
} > "$run/manifest.txt"

cd "$run"
fastchess \
    -engine cmd="$PWD/Blood" name=Blood \
    -engine cmd="$baseline" name="$opponent" option.UCI_LimitStrength=true option.UCI_Elo="$elo" \
    -each proto=uci tc="$tc" option.Threads=1 option.Hash=16 option.Ponder=false \
    -openings file=openings.epd format=epd order=sequential \
    -rounds "$pairs" -games 2 -concurrency "$concurrency" -use-affinity "$cpu_list" \
    -pgnout file=games.pgn -ratinginterval 20 -report penta=true \
    2>&1 | tee match.log | awk -v opponent="$opponent" '
        /^Warning; Bestmove does not match beginning of last PV/ && $NF == opponent { next }
        /^(Info|Position|Moves);/ { next }
        { print; fflush() }
    '

# Verify each opening was played once with each color.
awk -v opponent="$opponent" -v tc="$tc" -F'"' '
    NR == FNR { fen[NR] = $0; next }
    /^\[Round / { round = $2 }
    /^\[White / { white = $2 }
    /^\[FEN / { if ($2 != fen[round]) bad = 1; seen[round,white]++ }
    /^\[TimeControl / { if ($2 != tc) bad = 1; clocks++ }
    /^\[Termination / && $2 != "normal" { bad = 1 }
    END {
        if (clocks != 2 * length(fen)) bad = 1
        for (i in fen)
            if (seen[i,"Blood"] != 1 || seen[i,opponent] != 1) bad = 1
        exit bad
    }
' openings.epd games.pgn || { echo "Incomplete or invalid pairs. Check $run" >&2; exit 1; }

grep -q "^Games: $((2*pairs))," match.log
grep -E '^(Results of |Elo:|LOS:|Games:|Ptnml)' match.log | tail -5 |
    sed -E '/^Elo: -?inf/s/.*/Elo: no finite estimate (one side scored zero)/' > summary.txt
if grep -q '^Elo: no finite' summary.txt; then
    echo "One side scored zero. No finite Elo estimate is available."
fi
echo "Verified $pairs pairs. Summary: $run/summary.txt"
