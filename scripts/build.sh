#!/usr/bin/env bash
set -euo pipefail

revision=edb0d9db6731067ec50ce619ff372b463bc4dd5d
source_dir=build/Stockfish
mkdir -p build
blood build --release --emit staticlib --emit-header build/chess_eval.h -o build/libchess_eval.a

if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth 1 --branch sf_19 https://github.com/official-stockfish/Stockfish.git "$source_dir"
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected Stockfish at $revision in $source_dir" >&2
    exit 1
fi

# Apply to a pristine tree. Refuse to overwrite local edits in the checkout.
if git -C "$source_dir" diff --quiet HEAD; then
    git -C "$source_dir" apply "$PWD/stockfish.patch"
fi
if ! git -C "$source_dir" diff HEAD | cmp -s - stockfish.patch; then
    echo "Stockfish changes differ from stockfish.patch. Move $source_dir aside and rebuild." >&2
    exit 1
fi

# 'all' bypasses the upstream NNUE download step.
make -s -C "$source_dir/src" -j"${JOBS:-$(nproc)}" ARCH=native BLOOD_DIR="$PWD/build" all
cp "$source_dir/src/stockfish" build/stockfish-blood
