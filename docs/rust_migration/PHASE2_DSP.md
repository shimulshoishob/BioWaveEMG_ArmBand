# Phase 2: Causal DSP and calibration in Rust, wired into the apps

Status: done. The apps now use Rust for filtering, calibration and features when
`biowave_core` is installed, and fall back to the unchanged Python code when it is not.

## Files

| File | Change |
|---|---|
| `rust_core/biowave_core/src/dsp.rs` | New. `Preprocessor` (= `RealTimePreprocessor`) and `compute_calibration`, plus 5 Rust unit tests |
| `rust_core/biowave_core/src/lib.rs` | Exposes `biowave_core.Preprocessor` (process / get_state / set_state / reset / coefficients) and `biowave_core.compute_calibration` |
| `rust_core/biowave_core/src/features_231.rs` | Shares its NumPy-order float32 sum with `dsp.rs` (no behaviour change) |
| `code/core_engine/emg_v4_core.py` | `compute_calibration` and `RealTimePreprocessor.process` delegate to Rust; new `DSP_BACKEND`, `RealTimePreprocessor.backend` |
| `code/features_ml/rf_features.py` | `extract_window_features` now points at `extract_window_features_native` (Rust with fallback); `extract_window_features_legacy` is untouched and stays the reference; new `FEATURE_BACKEND` |
| `code/tests/test_rust_parity_dsp.py` | New parity gate (15 tests, ~2,250 subtests) |
| `code/benchmarks/benchmark_rust_features.py` | Adds filter and calibration timings |

## Fallback rules (zero-risk)

Python is used automatically when:

- `biowave_core` is not installed, or `BIOWAVE_DISABLE_RUST=1` is set in the environment.
- A feature window contains NaN/Inf (gap rows), or is column-major (NumPy sums those columns
  in a different order, which could move a ZC/SSC/WAMP count).
- The calibration profile is the float64 placeholder from an "insufficient samples" capture.
  The preprocessor then hands its exact filter state to Python and stays there.
- The Rust call raises anything unexpected (logged; the Python result is returned instead).

## Parity results

| Check | Result |
|---|---|
| Filter output, 80 random streams fed in random 1-63 row chunks, both normalisation modes | **Bit-identical** to Python |
| Filter state (`hp_x, hp_y, lp_y, z1, z2`) after every chunk | **Bit-identical** |
| Chunked streaming vs one pass over 2,000 samples | **Identical** |
| Filter coefficients (500 Hz and a 1 kHz/60 Hz config) | **Identical** |
| Calibration, 150 random captures + one channel per verdict (GOOD/DEAD/NOISY/WEAK/SATURATED/INVALID) + custom limits | **Identical** arrays, dtypes, verdicts and reason text |
| Feature dispatcher on C-ordered, column-sliced, single-column, row-sliced, transposed, float64 and list input | Integer features exact; rest within 1e-5 |

Full suite:

| Mode | Result |
|---|---|
| Rust installed | 118 passed |
| `BIOWAVE_DISABLE_RUST=1` | 103 passed, 15 skipped |
| Extension not installed | 96 passed, 22 skipped (same 96 as the Phase 0 baseline) |

All four apps (`main.py`, `mouse_controller.py`, `biowave_lab_suite.py`, `emg_simulator_app.py`)
start and run offscreen with the Rust backend selected.

## Speed (Apple Silicon)

| Operation | Python | Rust | Speed-up |
|---|---|---|---|
| Filter one 25 x 8 batch (one UDP packet's worth x 5) | 0.171 ms | 0.0023 ms | 74x |
| Calibration, 500 x 8 REST + FLEX (once per session) | 0.127 ms | 0.077 ms | 1.6x |
| 231 features, 100-sample window | 0.867 ms | 0.017 ms | 53x |

## Build and test

macOS (zsh), from `code/`:

```bash
.venv/bin/python -m maturin develop --release -m ../rust_core/biowave_core/Cargo.toml
.venv/bin/python -m pytest -q
BIOWAVE_DISABLE_RUST=1 .venv/bin/python -m pytest -q
.venv/bin/python -m benchmarks.benchmark_rust_features
```

Windows (PowerShell), from `code\`:

```powershell
.venv\Scripts\python -m maturin develop --release -m ..\rust_core\biowave_core\Cargo.toml
.venv\Scripts\python -m pytest -q
$env:BIOWAVE_DISABLE_RUST = "1"; .venv\Scripts\python -m pytest -q; Remove-Item Env:BIOWAVE_DISABLE_RUST
.venv\Scripts\python -m benchmarks.benchmark_rust_features
```

To go back to pure Python at any time without uninstalling: set `BIOWAVE_DISABLE_RUST=1`
before starting an app. To remove it: `python -m pip uninstall biowave_core`.

## Environment note

`code/.venv` was missing `pandas` and `matplotlib`, which `biowave_lab_suite.py` (and therefore
`mouse_controller.py`) import. That was already the case before this work, and neither is listed
in `requirements.txt`. I installed both into the venv so the apps could be started; consider adding
them to `requirements.txt`.
