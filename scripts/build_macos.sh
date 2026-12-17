#!/usr/bin/env bash
# Release build for macOS (Apple Silicon; also works on Intel Macs).
#
# Produces in dist/:
#   wheels/biowave_core-*.whl        the native extension for the Python apps (installed into code/.venv)
#   biowave_mouse-macos-<arch>       the standalone Rust mouse controller
#   biowave_mouse-onnx-macos-<arch>  the same with ONNX Runtime built in (only with --onnx)
#   SHA256SUMS
# and runs the Rust and Python test suites against the installed wheel.
#
# Usage (from anywhere):
#   scripts/build_macos.sh [--onnx] [--skip-tests] [--e2e] [--python PATH]
#
#   --onnx        also build the ONNX variant of biowave_mouse (downloads ONNX Runtime once)
#   --skip-tests  build only
#   --e2e         also run the end-to-end mouse check (about 20 s)
#   --python P    Python to build the wheel for (default: code/.venv/bin/python; created if missing)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
PY="$ROOT/code/.venv/bin/python"
ONNX=0
TESTS=1
E2E=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --onnx) ONNX=1 ;;
    --skip-tests) TESTS=0 ;;
    --e2e) E2E=1 ;;
    --python) PY="$2"; shift ;;
    -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

step() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "this script is for macOS; use scripts/build_windows.ps1 on Windows"
ARCH="$(uname -m)"   # arm64 on Apple Silicon, x86_64 on Intel

# --- toolchain -----------------------------------------------------------------------------
step "Checking the toolchain"
if ! command -v cargo >/dev/null 2>&1 && [[ -f "$HOME/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
command -v cargo >/dev/null 2>&1 || die "Rust is not installed: https://rustup.rs (then open a new terminal)"
xcode-select -p >/dev/null 2>&1 || die "Xcode command line tools are missing: run  xcode-select --install"
echo "cargo:  $(cargo --version)"

if [[ ! -x "$PY" ]]; then
  [[ "$PY" == "$ROOT/code/.venv/bin/python" ]] || die "Python not found: $PY"
  step "Creating code/.venv"
  python3 -m venv "$ROOT/code/.venv"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r "$ROOT/requirements.txt"
fi
echo "python: $("$PY" --version) ($PY)"
# `python -m pip`, not the pip script: a moved venv can leave pip with a stale shebang.
"$PY" -m pip --version >/dev/null 2>&1 || die "pip is not available in $PY"
if ! "$PY" -m maturin --version >/dev/null 2>&1; then
  step "Installing maturin"
  "$PY" -m pip install "maturin>=1.9,<2"
fi
if [[ $TESTS -eq 1 ]] && ! "$PY" -m pytest --version >/dev/null 2>&1; then
  "$PY" -m pip install pytest
fi

mkdir -p "$DIST/wheels"

# --- Python extension wheel ----------------------------------------------------------------
step "Building the biowave_core wheel (release)"
rm -f "$DIST"/wheels/biowave_core-*.whl
(cd "$ROOT" && "$PY" -m maturin build --release --interpreter "$PY" --out "$DIST/wheels")
WHEEL="$(ls -t "$DIST"/wheels/biowave_core-*.whl | head -n 1)"
[[ -f "$WHEEL" ]] || die "no wheel was produced"

step "Installing the wheel into $(dirname "$(dirname "$PY")")"
"$PY" -m pip install --force-reinstall --no-deps "$WHEEL"
"$PY" -c "import biowave_core as b; print('biowave_core', b.__version__, 'OK, 11 channels ->', b.feature_count(11), 'features')"

# --- standalone mouse controller -----------------------------------------------------------
step "Building biowave_mouse (release)"
(cd "$ROOT/rust_core" && cargo build --release -p biowave_mouse)
cp "$ROOT/rust_core/target/release/biowave_mouse" "$DIST/biowave_mouse-macos-$ARCH"

if [[ $ONNX -eq 1 ]]; then
  step "Building biowave_mouse with ONNX Runtime (release)"
  # Separate target dir so the two variants do not rebuild each other.
  (cd "$ROOT/rust_core" && cargo build --release -p biowave_mouse --features onnx --target-dir target/onnx)
  cp "$ROOT/rust_core/target/onnx/release/biowave_mouse" "$DIST/biowave_mouse-onnx-macos-$ARCH"
fi

# --- tests ---------------------------------------------------------------------------------
if [[ $TESTS -eq 1 ]]; then
  step "Rust tests"
  (cd "$ROOT/rust_core" && cargo test --workspace --release)

  step "Python tests (against the installed wheel)"
  (cd "$ROOT/code" && QT_QPA_PLATFORM=offscreen "$PY" -m pytest -q)
fi
if [[ $E2E -eq 1 ]]; then
  step "End-to-end mouse check"
  (cd "$ROOT/code" && "$PY" benchmarks/rust_mouse_e2e.py)
fi

# --- summary -------------------------------------------------------------------------------
step "Checksums"
(cd "$DIST" && shasum -a 256 wheels/*.whl biowave_mouse-* > SHA256SUMS && cat SHA256SUMS)

step "Done"
ls -lh "$DIST" "$DIST/wheels"
cat <<EOF

Run the mouse controller (dry run first; the terminal needs Accessibility permission to move the cursor):
  dist/biowave_mouse-macos-$ARCH --model trained_model/<name>_model.bwmodel.json --wifi <device-ip> --dry-run
Install the wheel into another environment:
  <python> -m pip install $WHEEL
EOF
