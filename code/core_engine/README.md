<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:1abc9c&height=110&section=header&text=%F0%9F%85%B1%EF%B8%8F%20core_engine%2F&fontSize=40&fontColor=ffffff&desc=Packets%20%C2%B7%20gaps%20%C2%B7%20filters%20%C2%B7%20calibration%20%C2%B7%20safety%20decisions%20%E2%80%94%20no%20GUI&descAlignY=78&descSize=14" alt="core_engine banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/GUI-none-lightgrey" alt="No GUI"/>
  <img src="https://img.shields.io/badge/BWIM-v1%20%2B%20v2-ff8c00" alt="BWIM"/>
  <img src="https://img.shields.io/badge/gaps-Valid%3D0%20rows-red" alt="Gaps"/>
  <img src="https://img.shields.io/badge/Rust%20backend-auto-000000?logo=rust" alt="Rust"/>
</p>

> The safety-critical building blocks shared by every app. Nothing here imports Qt, opens a window or moves the mouse, so everything can be unit tested and replayed.
> When the Rust extension `biowave_core` is installed, the hot paths run in Rust with **identical** results; otherwise they run in NumPy.

---

## 📦 Files

| File | What it does |
|---|---|
| 🧠 `emg_v4_core.py` | Protocol, sequencing, gap engine, filters, calibration, signal quality, decision engine |
| 🔁 `realtime_pipeline.py` | Ring buffer, per-stage latency profiler, latest-window mailbox |
| 🩺 `channel_quality.py` | Per-electrode contact rating from the REST and FLEX captures |

---

## 🧠 `emg_v4_core.py`

```mermaid
flowchart LR
    B["bytes<br/>UDP datagram / USB frame"] --> P["parse_bwim_packet<br/>UsbFrameDecoder"]
    P --> S["PacketSequencer<br/>reorder · late · duplicate · restart"]
    S --> A["StreamAssembler<br/>frame-ID continuity"]
    A --> PL["segments_to_payload<br/>batch + Valid + frame IDs"]
    PL --> PRE["RealTimePreprocessor<br/>band-pass · notch · normalise"]
    PRE --> Q["assess_signal_quality"]
    Q --> D["GestureDecisionEngine<br/>gate · vote · debounce · refractory"]
```

| Group | Names | Notes |
|---|---|---|
| **Protocol** | `parse_bwim_packet`, `BwimPacket`, `FRAME_DTYPE_V1/V2`, `BWIM_V2_HEADER` | v2: 28-byte header + 5 × 56-byte frames; v1 still accepted |
| **USB framing** | `crc16_ccitt`, `cobs_encode/decode`, `encode_usb_frame`, `UsbFrameDecoder` | `COBS(packet ‖ CRC16) ‖ 0x00`; text lines such as `INFO|…` are passed through |
| **Sequencing** | `PacketSequencer`, `TimestampUnwrapper` | Holds out-of-order packets for up to 5 packets or 50 ms; unwraps v1's 32-bit timestamps |
| **Gaps** | `StreamAssembler`, `GapSegment`, `segments_to_payload` | Missing frames become NaN rows with `Valid=0`, the right frame ID and timestamp `-1` |
| **Filters** | `PreprocessingConfig`, `RealTimePreprocessor` | Causal 20–220 Hz band-pass + 50 Hz notch, per-sample state |
| **Calibration** | `compute_calibration`, `CalibrationProfile` | REST/FLEX baselines, activation scale, dead / noisy / saturated channels |
| **Signal quality** | `assess_signal_quality`, `SignalQuality` | GOOD / SIGNAL_POOR from noise, flat lines and saturation |
| **Model check** | `validate_model_artifact`, `expected_feature_count` | Feature count = 15·N + N + N(N−1)/2 |
| **Decisions** | `GestureDecisionEngine`, `Decision` | Defaults: 65 % confidence, 10-point margin, 5-window vote, 3 in a row, 0.8 s click refractory |

**Backend flags** (set on import):

| Name | Meaning |
|---|---|
| `DSP_BACKEND` | `"rust"` or `"python"` |
| `NATIVE_INGEST` | Rust receive threads (`Ingest.udp`), used for Wi-Fi |
| `NATIVE_USB_INGEST` | Rust USB receiver, only with `BIOWAVE_RUST_USB=1` |

## 🔁 `realtime_pipeline.py`

| Class | Job |
|---|---|
| `SampleRingBuffer` | Fixed-size window buffer. `reset()` after a gap, so the next window holds only clean samples |
| `StageProfiler`, `LatencySnapshot` | Nanosecond timing per stage (receive, filter, features, model) with p50 / p95 |
| `LatestWindowMailbox` | Keeps only the newest window for the inference thread, so a slow model never builds a backlog |
| `SklearnBackend` | Minimal wrapper: features → label, confidence, margin |

## 🩺 `channel_quality.py`

Rates every EMG channel **GOOD / FAIR / POOR / NO SIGNAL** with a 0–100 score and plain advice, from data calibration already records:

| Measure | Why it says something about contact |
|---|---|
| Flex response (SNR, dB) | A well-coupled electrode rises clearly when the muscle works |
| Rest noise (RMS, counts) | A lifted or dry electrode is noisy at rest |
| Mains hum (%) | A poor contact picks up 50/60 Hz |
| Clipping, flat line | Saturated or dead inputs |

---

## 🧪 Tested by

`tests/test_emg_v4_core.py`, `test_sequencing.py`, `test_channel_quality.py`, and the Rust parity tests `test_rust_parity_dsp.py` and `test_rust_parity_ingest.py`.
