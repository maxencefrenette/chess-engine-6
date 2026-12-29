#!/usr/bin/env bash
set -euo pipefail

revision=221d01bda37e5378544665be046ba9bfe78ff30a
book=UHO_Lichess_4852_v1.epd
sha=4e298f11e8acfa106babe02968f2e61582145e7874c59284690b20b9650e0e07
mkdir -p build
tmp=$(mktemp -d build/book.XXXXXX)
trap 'rm -f "$tmp/book.zip" "$tmp/book.epd"; rmdir "$tmp"' EXIT
curl -fsSL --retry 3 "https://raw.githubusercontent.com/official-stockfish/books/$revision/$book.zip" -o "$tmp/book.zip"
echo "$sha  $tmp/book.zip" | sha256sum --check
unzip -p "$tmp/book.zip" "$book" > "$tmp/book.epd"
mv "$tmp/book.epd" "build/$book"
