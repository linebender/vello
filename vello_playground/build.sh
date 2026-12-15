#!/usr/bin/env bash
# Builds Vello Playground into $CARGO_TARGET_DIR/vello_playground_web and optionally serves it.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: build.sh [--profile <release|dev>] [--serve] [--port <port>]

  --profile   Cargo profile (default: release).
  --serve     Serve the output directory after building.
  --port      Port used by --serve (default: 8000).

Requires the wasm-bindgen CLI version from Cargo.lock. Set WASM_BINDGEN to use a CLI that is not
on PATH.
EOF
}

profile=release
serve=0
port=8000
while (( $# )); do
    case "$1" in
        --profile) profile="$2"; shift ;;
        --serve) serve=1 ;;
        --port) port="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

crate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$crate_dir/.." && pwd)"
target_dir="${CARGO_TARGET_DIR:-$repo_root/target}"
if [[ "$target_dir" != /* ]]; then
    target_dir="$repo_root/$target_dir"
fi
out_dir="$target_dir/vello_playground_web"

case "$profile" in
    dev) profile_dir=debug ;;
    *) profile_dir="$profile" ;;
esac

cd "$repo_root"

# `--config` arrays merge with .cargo/config.toml, unlike RUSTFLAGS, which would drop its
# `getrandom_backend` cfg. The web-demo workflow builds with the same flags.
cargo build \
    --locked \
    --lib \
    --package vello_playground \
    --profile "$profile" \
    --target wasm32-unknown-unknown \
    --target-dir "$target_dir" \
    --config "target.wasm32-unknown-unknown.rustflags=['-Ctarget-feature=+simd128']"

# A CLI that does not match the `wasm-bindgen` crate fails with an opaque schema error, so check first.
locked_version="$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/version = |"/, ""); print; exit }' Cargo.lock)"
wasm_bindgen="${WASM_BINDGEN:-wasm-bindgen}"
found_version="$("$wasm_bindgen" --version 2>/dev/null || true)"
if [[ "$found_version" != "wasm-bindgen $locked_version" ]]; then
    printf 'error: need wasm-bindgen %s, found %s\n' "$locked_version" "${found_version:-no $wasm_bindgen}" >&2
    printf 'Install it with: cargo install wasm-bindgen-cli --version %s --locked --force\n' "$locked_version" >&2
    printf 'or set WASM_BINDGEN to a matching CLI.\n' >&2
    exit 1
fi

rm -rf "$out_dir"
mkdir -p "$out_dir/pkg"
"$wasm_bindgen" \
    --target web \
    --no-typescript \
    --out-dir "$out_dir/pkg" \
    "$target_dir/wasm32-unknown-unknown/$profile_dir/vello_playground.wasm"
cp -R "$crate_dir/web/." "$out_dir/"
cp "$repo_root/assets/splash-flower.jpg" "$out_dir/"

printf 'Built %s (profile: %s)\n' "$out_dir" "$profile"

if (( serve )); then
    printf 'Serving on http://localhost:%s/\n' "$port"
    exec python3 -m http.server --bind 127.0.0.1 --directory "$out_dir" "$port"
fi
