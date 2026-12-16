<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:000000,100:CE422B&height=120&section=header&text=%F0%9F%A6%80%20rust_core%2F&fontSize=44&fontColor=ffffff&desc=The%20native%20engine%20behind%20BioWave%20%E2%80%94%20same%20answers%2C%20a%20lot%20faster&descAlignY=78&descSize=14" alt="rust_core banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-edition%202024-000000?logo=rust&logoColor=white" alt="Rust"/>
  <img src="https://img.shields.io/badge/PyO3-0.30-CE422B" alt="PyO3"/>
  <img src="https://img.shields.io/badge/wheel-abi3%20(Python%203.9%2B)-3776AB?logo=python&logoColor=white" alt="abi3"/>
  <img src="https://img.shields.io/badge/cargo%20test-25%20passed-brightgreen" alt="Tests"/>
  <img src="https://img.shields.io/badge/biowave__mouse-1.4%20MB-orange" alt="Size"/>
  <img src="https://img.shields.io/badge/fallback-pure%20Python-lightgrey" alt="Fallback"/>
</p>

> A Cargo workspace with two crates. **`biowave_core`** is both a Python extension (`import biowave_core`) and a Rust library. **`biowave_mouse`** is a standalone mouse-control program built on it. The Python apps use Rust when it is installed and fall back to pure Python when it is not, and the parity tests prove both give the same numbers.

---

## 🧱 Layout

```text
rust_core/
├── Cargo.toml                 # workspace: fat LTO, codegen-units = 1, panic = unwind (for PyO3)
├── biowave_core/              # 📚 library + PyO3 extension      → biowave_core/README.md
│   └── src/
│       ├── lib.rs             #   Python bindings (feature "python")
│       ├── bwim_protocol.rs   #   BWIM v1/v2, USB COBS + CRC-16, HMAC-SHA256
│       ├── ring_buffer.rs     #   receive path
│       ├── ring_buffer/ingest.rs      #   UDP / USB threads, rtrb ring, stats
│       ├── ring_buffer/gap_engine.rs  #   sequencing, loss / reorder / restart, Valid=0 rows
│       ├── dsp.rs             #   causal band-pass / notch, REST/FLEX calibration
│       ├── features_231.rs    #   the exact feature vector (realfft)
│       ├── model.rs           #   .bwmodel.json, native Random Forest / Extra Trees
│       └── gating.rs          #   gate, vote, debounce, refractory, signal quality
├── biowave_mouse/             # 🖱️ standalone program             → biowave_mouse/README.md
│   ├── build.rs               #   macOS link fix for the ONNX build
│   └── src/ main.rs · pipeline.rs · classifier.rs · control.rs
└── target/                    # build output (gitignored)
```

```mermaid
flowchart LR
    subgraph biowave_core
        P["bwim_protocol"] --> RB["ring_buffer<br/>ingest + gap_engine"]
        RB --> DSP["dsp"] --> FE["features_231"] --> MO["model"] --> GA["gating"]
        LIB["lib.rs (PyO3)"]
    end
    LIB --> PY["🐍 code/ apps<br/>emg_v4_core · rf_features · model_runtime"]
    biowave_core --> BM["🖱️ biowave_mouse"]
```

---

## 🔌 Where Python uses Rust

| Python module | Rust part used | Switch |
|---|---|---|
| `features_ml/rf_features.py` | `extract_231_features` | automatic |
| `core_engine/emg_v4_core.py` | `Preprocessor`, `compute_calibration`, `assess_signal_quality` | automatic |
| `core_engine/emg_v4_core.py` → Wi-Fi receivers | `Ingest.udp` (receive thread outside the GIL) | automatic |
| `core_engine/emg_v4_core.py` → USB receivers | `Ingest.usb` | `BIOWAVE_RUST_USB=1` |
| `features_ml/model_runtime.py` | `ForestModel` (Random Forest / Extra Trees) | automatic |

`BIOWAVE_DISABLE_RUST=1` switches all of it off.

---

## 🛠️ Build

Needs Rust ([rustup.rs](https://rustup.rs)), `code/.venv` with `maturin`, and optionally [`just`](https://just.systems).

| Task | `just` | Without `just` |
|---|---|---|
| Install the extension into `code/.venv` | `just dev` | `code/.venv/bin/python -m maturin develop --release -m rust_core/biowave_core/Cargo.toml` |
| Build the mouse program | `just mouse` | `cd rust_core && cargo build --release -p biowave_mouse` |
| … with ONNX Runtime | `just mouse onnx` | `cargo build --release -p biowave_mouse --features onnx --target-dir target/onnx` |
| Rust tests | `just test-rust` | `cd rust_core && cargo test --workspace` |
| Rust + Python tests | `just test` | |
| Lints | `just lint` | `cargo clippy --workspace --all-targets` |
| Release (wheel + programs + tests into `dist/`) | `just release` | `scripts/build_macos.sh` / `scripts\build_windows.ps1` |

The wheel uses Python's stable ABI (`abi3-py39`): **one wheel per platform** works on Python 3.9 and newer.

---

## ⚡ Speed and parity

| | Python | Rust | |
|---|---:|---:|---|
| Features, 100-sample window | 0.867 ms | 0.017 ms | **53×** |
| Filter one 25 × 8 batch | 0.171 ms | 0.0023 ms | **74×** |
| Packet decode + sequence | 11.6 µs | 1.7 µs | **7×** |
| Features + 150-tree forest | 4.39 ms | 0.021 ms | **~200×** |
| Mouse program, running | ~180 MB | 8 MB, ~1 % CPU | |

| Parity check | Result |
|---|---|
| Features, 598 windows | integer features identical, others within 1e-5 |
| Filters and calibration | identical within float tolerance |
| Parser, gap engine, 190 random lossy streams | **identical payloads** |
| Forest probabilities | identical to scikit-learn |

Details of each step: [`docs/rust_migration/`](../docs/rust_migration).
