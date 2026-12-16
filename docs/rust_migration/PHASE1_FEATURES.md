# Phase 1: Rust workspace and 231-D feature extractor

Status: done, not yet wired into the apps (that is Phase 2). Nothing in `code/*.py` changed.

## Files

| File | What it is |
|---|---|
| `pyproject.toml` | maturin build for the optional `biowave_core` Python extension |
| `rust_core/Cargo.toml` | Rust workspace; release profile `lto = "fat"`, `codegen-units = 1` |
| `rust_core/Cargo.lock` | Pinned dependency versions (commit it) |
| `rust_core/biowave_core/Cargo.toml` | Crate: `cdylib` (Python) + `rlib` (reused by `biowave_mouse` in Phase 4). `python` feature pulls in PyO3 0.30 + numpy 0.30 |
| `rust_core/biowave_core/src/features_231.rs` | Port of `rf_features.extract_window_features_legacy` + 4 Rust unit tests |
| `rust_core/biowave_core/src/lib.rs` | PyO3 module: `extract_231_features(window, sample_rate=500.0)`, `feature_count(n)`, version constants |
| `code/tests/test_rust_parity_features.py` | Parity gate (skips itself when the extension is absent) |
| `code/benchmarks/benchmark_rust_features.py` | Speed comparison |
| `.gitignore` | Adds `rust_core/target/` |

## How parity is exact

ZC, SSC and WAMP compare float32 differences against fixed thresholds (10, 8, 12), so a
one-ulp change in the mean-centred signal can flip a count on integer ADC data. The Rust code
reproduces NumPy's float32 arithmetic for centring and every time-domain statistic:

- `np.mean(arr, axis=0)` sums row by row when there are 2+ channels, and uses pairwise summation for one channel.
- 1-D `sum` / `mean` / `var` use NumPy's pairwise summation (8-way blocks of 128).

Spectral features and correlations are computed in float64 (within 1e-5 relative of NumPy).

## Results (Apple Silicon, Python 3.12, NumPy 2.5.4)

- Parity: 7 tests, 598 random/ADC/sinusoidal/8 EMG+3 IMU windows plus edge cases. Every integer feature and every median/peak frequency is identical; all other features are within `rtol=1e-5, atol=1e-5`.
- Full suite with Rust: **103 passed**. With the extension hidden: **96 passed, 7 skipped** (same as the Phase 0 baseline).
- Speed, 11 channels, mean per window:

| Window | Python legacy | Rust | Speed-up |
|---|---|---|---|
| 100 samples | 0.867 ms | 0.017 ms | 53x |
| 125 samples | 0.865 ms | 0.026 ms | 33x |
| 250 samples | 0.926 ms | 0.046 ms | 20x |
| 500 samples | 0.999 ms | 0.101 ms | 10x |

## Build and test

Needs Rust (`rustup`) and maturin in the project venv.

macOS (zsh), from `code/`:

```bash
.venv/bin/python -m pip install "maturin>=1.9,<2"
.venv/bin/python -m maturin develop --release -m ../rust_core/biowave_core/Cargo.toml
.venv/bin/python -m pytest -q
.venv/bin/python -m benchmarks.benchmark_rust_features
```

Windows (PowerShell), from `code\`:

```powershell
.venv\Scripts\python -m pip install "maturin>=1.9,<2"
.venv\Scripts\python -m maturin develop --release -m ..\rust_core\biowave_core\Cargo.toml
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m benchmarks.benchmark_rust_features
```

Rust unit tests (either OS, from `rust_core/`): `cargo test -p biowave_core`

Note: on this Mac, `code/.venv/bin/pip` points at an old folder (`CAPSTON_PROJECT/AntiGravity_IDE/...`), so use `.venv/bin/python -m pip` instead of `pip`.

## Known limits

- The Rust function expects a C-contiguous float32 `(samples, channels)` array. It does not transpose and rejects float64 and Fortran-ordered input. The Python wrapper in Phase 2 will convert and transpose, and fall back to Python for NaN windows.
- Not tested on Windows yet: nothing in the code is OS-specific, but the first Windows build should run the parity test.
