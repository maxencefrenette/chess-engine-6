#!/usr/bin/env bash
set -euo pipefail

upstream=vendor/Stockfish
source_dir=build/stockfish-patched
git submodule update --init --checkout -- "$upstream"
revision=$(git -C "$upstream" rev-parse HEAD)

mkdir -p build
cargo rustc --locked --release -p chess-eval --lib --target-dir target -- -C target-cpu=native
cbindgen --crate chess-eval --output build/chess_eval.h
archive="$PWD/target/release/libchess_eval.a"

# Keep the submodule pristine and compile in a separate worktree.
if [[ ! -e "$source_dir" ]]; then
    # Allow reusing a missing worktree path after cleaning build/.
    git -C "$upstream" worktree add --force --detach "$PWD/$source_dir" "$revision"
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]]; then
    echo "Stockfish revision changed. Move $source_dir aside and rebuild." >&2
    exit 1
fi

# Apply to a pristine tree. Refuse to overwrite local edits in the checkout.
if git -C "$source_dir" diff --quiet HEAD; then
    git -C "$source_dir" apply "$PWD/stockfish.patch"
fi
if ! git -C "$source_dir" -c diff.suppressBlankEmpty=true diff -U1 --full-index HEAD | cmp -s - stockfish.patch; then
    echo "Stockfish changes differ from stockfish.patch. Move $source_dir aside and rebuild." >&2
    exit 1
fi

# 'all' bypasses the upstream NNUE download step.
make -s -C "$source_dir/src" -j"${JOBS:-$(nproc)}" ARCH=native \
    DEPENDFLAGS="-std=c++17 -I$PWD/build" \
    EXTRACXXFLAGS="-DNNUE_EMBEDDING_OFF -I$PWD/build" \
    EXTRALDFLAGS="$archive" \
    --eval="stockfish: $archive" all
cp "$source_dir/src/stockfish" build/stockfish-rust
