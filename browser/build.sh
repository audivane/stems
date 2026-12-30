#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || $1 != /*.wasm ]]; then
    echo "usage: $0 /absolute/path/to/stems.wasm" >&2
    exit 2
fi
cd "$(dirname "$0")"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
# Keep source paths independent of the checkout and package layout.
printf -v CARGO_ENCODED_RUSTFLAGS '%s\037' \
    '-Ctarget-feature=+simd128' \
    "--remap-path-prefix=$HOME=/build" \
    "--remap-path-prefix=$PWD=/browser" \
    '--remap-path-prefix=src/../../standalone/src=src' \
    '--remap-path-prefix=src/../../src=src'
export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS%?}"
cargo build --locked --release --target wasm32-unknown-unknown
mkdir -p "$(dirname "$1")"
temp=$(mktemp "$1.XXXXXX")
trap 'rm -f "$temp"' EXIT
install -m 644 "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/audivane_stems_browser.wasm" "$temp"
mv -f "$temp" "$1"
