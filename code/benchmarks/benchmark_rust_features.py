"""Benchmark: Rust `biowave_core` vs the Python reference (features, filters, calibration).

Run from ``code``:  ``python -m benchmarks.benchmark_rust_features``
Numbers are measured on the machine you run it on; nothing is hard-coded.
"""
from __future__ import annotations

# code/ is split into folders (apps, core_engine, features_ml, recording_study, look); make them importable.
import os as _os, sys as _sys
_CODE_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("look", "recording_study", "features_ml", "core_engine", "apps"):
    if _os.path.join(_CODE_DIR, _sub) not in _sys.path:
        _sys.path.insert(1, _os.path.join(_CODE_DIR, _sub))

import platform
import time

import numpy as np

from rf_features import extract_window_features_legacy, extract_window_features_optimized

try:
    import biowave_core
except ImportError:
    biowave_core = None


def measure(fn, iterations):
    for _ in range(max(5, iterations // 20)):  # warm-up (FFT plans, caches)
        fn()
    samples = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        start = time.perf_counter_ns(); fn(); samples[i] = time.perf_counter_ns() - start
    return samples / 1e6


def report(name, ms, baseline=None):
    speedup = f"  x{baseline.mean() / ms.mean():6.1f}" if baseline is not None else ""
    print(f"  {name:22} mean={ms.mean():8.4f} ms  p50={np.percentile(ms, 50):8.4f}  "
          f"p95={np.percentile(ms, 95):8.4f}  p99={np.percentile(ms, 99):8.4f}{speedup}")


def main(iterations=500):
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | {platform.machine()} {platform.system()}")
    if biowave_core is None:
        print("biowave_core is not installed: build it with maturin first (see pyproject.toml).")
    rng = np.random.default_rng(42)
    for n_samples in (100, 125, 250, 500):
        window = np.hstack([rng.normal(2048, 150, (n_samples, 8)).round(),
                            rng.uniform(-90, 90, (n_samples, 3))]).astype(np.float32)
        print(f"\nWindow {n_samples} samples x 11 channels -> 231 features ({iterations} runs)")
        legacy = measure(lambda: extract_window_features_legacy(window, 500), iterations)
        report("python legacy", legacy)
        report("python optimized", measure(lambda: extract_window_features_optimized(window, 500), iterations), legacy)
        if biowave_core is not None:
            report("rust biowave_core", measure(lambda: biowave_core.extract_231_features(window, 500.0), iterations), legacy)


def main_dsp(iterations=2000):
    import emg_v4_core
    from emg_v4_core import PreprocessingConfig, RealTimePreprocessor, compute_calibration
    rng = np.random.default_rng(0)
    rest = rng.normal(2048, 5, (500, 8)).astype(np.float32)
    flex = rng.normal(2048, 200, (500, 8)).astype(np.float32)
    profile = compute_calibration(rest, flex)
    batch = rng.normal(2048, 200, (25, 8)).astype(np.float32)
    python = RealTimePreprocessor(8, PreprocessingConfig(), profile); python._native = None
    print(f"\nPreprocess one 25 x 8 batch ({iterations} runs)")
    base = measure(lambda: python.process(batch), iterations)
    report("python", base)
    if emg_v4_core.DSP_BACKEND == "rust":
        rust = RealTimePreprocessor(8, PreprocessingConfig(), profile)
        report("rust biowave_core", measure(lambda: rust.process(batch), iterations), base)
    print("\nCalibration 500 x 8 REST + FLEX (200 runs)")
    saved, emg_v4_core._native = emg_v4_core._native, None
    base = measure(lambda: compute_calibration(rest, flex), 200)
    emg_v4_core._native = saved
    report("python", base)
    if saved is not None:
        report("rust biowave_core", measure(lambda: compute_calibration(rest, flex), 200), base)


if __name__ == "__main__":
    main()
    main_dsp()
