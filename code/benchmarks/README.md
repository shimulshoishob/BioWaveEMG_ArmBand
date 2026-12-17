<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:f39c12&height=110&section=header&text=%E2%8F%B1%EF%B8%8F%20benchmarks%2F&fontSize=40&fontColor=ffffff&desc=Measured%20on%20your%20machine%20%E2%80%94%20nothing%20hard-coded&descAlignY=78&descSize=14" alt="benchmarks banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/features-53%C3%97%20faster-f39c12" alt="Features"/>
  <img src="https://img.shields.io/badge/filters-74%C3%97%20faster-f39c12" alt="Filters"/>
  <img src="https://img.shields.io/badge/mouse%20e2e-~20%20s-1abc9c" alt="E2E"/>
  <img src="https://img.shields.io/badge/Rust-vs%20Python-000000?logo=rust" alt="Rust"/>
</p>

> Scripts that time the real-time path and check the Rust mouse program end to end. Every number is measured where you run it.

---

## 📦 Scripts

| Script | Run (from `code/`) | What it measures |
|---|---|---|
| `benchmark_rust_features.py` | `python -m benchmarks.benchmark_rust_features` or `just bench` | Rust vs Python for features (100–500-sample windows), filtering one batch, and calibration |
| `benchmark_realtime.py` | `python -m benchmarks.benchmark_realtime` | The Python real-time pipeline per stage: ring buffer, features, model |
| `rust_mouse_e2e.py` | `python benchmarks/rust_mouse_e2e.py` or `just e2e` | A synthetic armband streams BWIM v2 to `biowave_mouse --listen --dry-run`, which is calibrated, enabled, driven through UP and LEFT_CLICK gestures and a lossy stretch (about 20 s) |

`rust_mouse_e2e.py` options: `lr` uses a Logistic Regression model through ONNX (needs `just mouse onnx`); `path:X.bwmodel.json` uses any exported model.

---

## 📊 Reference results (Apple Silicon, Python 3.12)

| Operation | Python | Rust | Speed-up |
|---|---:|---:|---:|
| Features, 100-sample window, 11 channels | 0.867 ms | 0.017 ms | **53×** |
| Features, 500-sample window | 0.999 ms | 0.101 ms | **10×** |
| Filter one 25 × 8 batch | 0.171 ms | 0.0023 ms | **74×** |
| Calibration (once per session) | 0.127 ms | 0.077 ms | 1.6× |
| Features + 150-tree forest | 4.39 ms | 0.021 ms | **~200×** |
| Packet decode + sequence | 11.6 µs | 1.7 µs | **7×** |

Your numbers will differ; the ratios are what matter. Source: [`docs/rust_migration/`](../../docs/rust_migration).
