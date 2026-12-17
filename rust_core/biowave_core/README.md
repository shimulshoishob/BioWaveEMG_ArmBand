<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:000000,100:CE422B&height=110&section=header&text=%F0%9F%93%9A%20biowave__core&fontSize=40&fontColor=ffffff&desc=Rust%20library%20%2B%20Python%20extension%3A%20protocol%2C%20receive%2C%20DSP%2C%20features%2C%20models%2C%20gating&descAlignY=78&descSize=14" alt="biowave_core banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/crate-cdylib%20%2B%20rlib-CE422B?logo=rust" alt="Crate"/>
  <img src="https://img.shields.io/badge/PyO3-0.30%20%C2%B7%20numpy-3776AB?logo=python&logoColor=white" alt="PyO3"/>
  <img src="https://img.shields.io/badge/realfft-FFT-orange" alt="realfft"/>
  <img src="https://img.shields.io/badge/rtrb-lock--free%20ring-1abc9c" alt="rtrb"/>
  <img src="https://img.shields.io/badge/HMAC--SHA256-signing-6c5ce7" alt="HMAC"/>
</p>

> The native core. Built **with** the `python` feature it is the `biowave_core` Python module; built **without** it, it is a plain Rust library that `biowave_mouse` links against.

---

## 🧩 Modules

| File | Job | Mirrors (Python) |
|---|---|---|
| `bwim_protocol.rs` | Parse BWIM v1/v2 packets; CRC-16/CCITT-FALSE; COBS encode/decode; USB frame decoder; HMAC-SHA256 command signing | `emg_v4_core.parse_bwim_packet`, `UsbFrameDecoder`, `sign_message` |
| `ring_buffer/ingest.rs` | UDP and USB receive threads that never wait for Python's GIL; lock-free `rtrb` hand-off; transport stats; USB `INFO` / `USBSTART` / `USBPING` / `USBSTOP` | `WirelessStreamWorker`, `SerialWorker` |
| `ring_buffer/gap_engine.rs` | Packet sequencing (reorder, late, duplicate, restart), frame-ID continuity, `Valid=0` gap rows | `PacketSequencer`, `StreamAssembler` |
| `dsp.rs` | Causal band-pass and notch filters with per-sample state; REST/FLEX calibration | `RealTimePreprocessor`, `compute_calibration` |
| `features_231.rs` | The exact per-window feature vector for any channel count | `rf_features.extract_window_features_legacy` |
| `model.rs` | Load `.bwmodel.json`; evaluate Random Forest / Extra Trees with scikit-learn's float32 / float64 comparisons; map probabilities to classes | scikit-learn `predict_proba` |
| `gating.rs` | Confidence and margin gate, vote, debounce, click refractory, signal quality, sample ring, baseline tracker | `GestureDecisionEngine`, `assess_signal_quality` |
| `lib.rs` | PyO3 bindings | – |

---

## 🐍 Python API (`import biowave_core`)

| Kind | Names |
|---|---|
| Functions | `extract_231_features`, `feature_count`, `compute_calibration`, `assess_signal_quality`, `parse_bwim_packet`, `crc16_ccitt`, `cobs_encode`, `cobs_decode`, `encode_usb_frame`, `sign_message` |
| Classes | `Preprocessor`, `UsbFrameDecoder`, `StreamAssembler`, `Ingest` (`.udp`, `.usb`), `ForestModel`, `DecisionEngine`, `SampleRing`, `BaselineTracker` |

```python
import biowave_core as bc
model = bc.ForestModel.load("trained_model/random_forest/run_x/random_forest_model.bwmodel.json")
label, confidence, margin = model.predict(features)   # features: 1-D float32
```

You rarely call it directly: `emg_v4_core`, `rf_features` and `model_runtime` pick it up automatically.

---

## 🛠️ Build and test

```bash
just dev                     # maturin develop --release into code/.venv
cd rust_core && cargo test -p biowave_core
```

| Dependency | Why |
|---|---|
| `pyo3`, `numpy` (optional, `python` feature) | Python bindings, zero-copy arrays |
| `realfft` | Spectral features |
| `rtrb` | Lock-free single-producer / single-consumer ring |
| `socket2`, `serialport` | UDP with a large receive buffer; USB serial |
| `hmac`, `sha2`, `hex` | Signed control commands |
| `serde`, `serde_json` | `.bwmodel.json` |
