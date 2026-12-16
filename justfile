# BioWave task runner (https://just.systems: `cargo install just`, `brew install just` or `winget install Casey.Just`).
# Same commands on macOS and Windows. Run `just` to list them.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

py := if os_family() == "windows" { "code\\.venv\\Scripts\\python.exe" } else { "code/.venv/bin/python" }
manifest := "rust_core/biowave_core/Cargo.toml"

# List the recipes
default:
    @just --list

# Build the Python extension into code/.venv for development (fast rebuild loop)
dev:
    {{py}} -m maturin develop --release -m {{manifest}}

# Release build: wheel + biowave_mouse into dist/, then all tests (add --onnx / -Onnx etc. as args)
[unix]
release *args:
    scripts/build_macos.sh {{args}}

# Release build: wheel + biowave_mouse into dist/, then all tests (add --onnx / -Onnx etc. as args)
[windows]
release *args:
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_windows.ps1 {{args}}

# Build the standalone mouse controller (add `onnx` for the ONNX Runtime variant)
mouse variant="":
    cd rust_core && cargo build --release -p biowave_mouse {{ if variant == "onnx" { "--features onnx --target-dir target/onnx" } else { "" } }}

# Run the mouse controller, e.g. `just run-mouse --model trained_model/x_model.bwmodel.json --wifi 192.168.4.1 --dry-run`
run-mouse *args:
    cd rust_core && cargo run --release -p biowave_mouse -- {{args}}

# Rust + Python tests
test: test-rust test-python

# Rust unit tests
test-rust:
    cd rust_core && cargo test --workspace

# Python test suite (uses the Rust extension when installed)
[unix]
test-python:
    cd code && QT_QPA_PLATFORM=offscreen ../{{py}} -m pytest -q

# Python test suite (uses the Rust extension when installed)
[windows]
test-python:
    cd code; $env:QT_QPA_PLATFORM = "offscreen"; ..\{{py}} -m pytest -q

# Python test suite with the Rust extension switched off (pure-Python fallback)
[unix]
test-python-fallback:
    cd code && QT_QPA_PLATFORM=offscreen BIOWAVE_DISABLE_RUST=1 ../{{py}} -m pytest -q

# Python test suite with the Rust extension switched off (pure-Python fallback)
[windows]
test-python-fallback:
    cd code; $env:QT_QPA_PLATFORM = "offscreen"; $env:BIOWAVE_DISABLE_RUST = "1"; ..\{{py}} -m pytest -q; Remove-Item Env:BIOWAVE_DISABLE_RUST

# End-to-end check of the mouse controller with a synthetic armband (about 20 s)
e2e: mouse
    cd code && ../{{py}} benchmarks/rust_mouse_e2e.py

# Python vs Rust speed comparison
bench:
    cd code && ../{{py}} -m benchmarks.benchmark_rust_features

# Lints: clippy on everything (incl. the ONNX variant)
lint:
    cd rust_core && cargo clippy --workspace --all-targets
    cd rust_core && cargo clippy -p biowave_mouse --all-targets --features onnx --target-dir target/onnx

# Export an existing .joblib model for the Rust mouse controller
export-model model:
    {{py}} code/features_ml/model_export.py {{model}}

# Start one of the Python apps (code/apps/): main, mouse_controller, biowave_lab_suite, emg_simulator_app or gesture_game_app
app name="main":
    cd code && ../{{py}} apps/{{name}}.py

# Remove build output (Rust target dir and dist/)
[unix]
clean:
    cd rust_core && cargo clean
    rm -rf dist

# Remove build output (Rust target dir and dist/)
[windows]
clean:
    cd rust_core; cargo clean
    if (Test-Path dist) { Remove-Item -Recurse -Force dist }
