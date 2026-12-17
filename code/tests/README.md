<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:27ae60&height=110&section=header&text=%F0%9F%A7%AA%20tests%2F&fontSize=40&fontColor=ffffff&desc=152%20tests%20%C2%B7%20fake%20firmware%20%C2%B7%20Rust%20%3D%3D%20Python%20parity&descAlignY=78&descSize=14" alt="tests banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/pytest-152%20passed-brightgreen?logo=pytest&logoColor=white" alt="pytest"/>
  <img src="https://img.shields.io/badge/parity-Rust%20%3D%3D%20Python-000000?logo=rust" alt="Parity"/>
  <img src="https://img.shields.io/badge/Qt-offscreen-41CD52?logo=qt&logoColor=white" alt="Offscreen"/>
  <img src="https://img.shields.io/badge/hardware-not%20needed-lightgrey" alt="No hardware"/>
</p>

> The automated checks for everything in `code/`. They need no armband: fake firmware, fake devices and synthetic EMG stand in for the hardware. Windows open offscreen.

---

## ▶️ Running

```bash
cd code
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q                              # all
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q tests/test_mouse_controller.py  # one file
BIOWAVE_DISABLE_RUST=1 QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q       # pure Python
```

Or `just test` (Rust + Python) and `just test-python-fallback`. `conftest.py` puts every `code/` subfolder on the import path, so pytest also works from the repository root.

| Mode | Result |
|---|---|
| With Rust | ✅ 152 passed |
| Rust + `BIOWAVE_RUST_USB=1` | ✅ 152 passed |
| `BIOWAVE_DISABLE_RUST=1` | ✅ 135 passed, 17 skipped |
| Extension not installed | ✅ 106 passed, 46 skipped |

Skipped tests are the Rust parity checks, which need the extension.

---

## 🗂️ What each file checks

| Area | File | Tests | Checks |
|---|---|---:|---|
| 📡 Protocol | `test_emg_v4_core.py` | 15 | BWIM v1/v2 parsing, COBS/CRC, calibration, preprocessing, decisions |
| | `test_sequencing.py` | 11 | Loss, burst loss, reordering, duplicates, 32-bit wrap, device restart |
| | `test_control_protocol.py` | 7 | Signed commands and retries against a fake device (per-socket challenge) |
| 🔌 Transports | `test_wired_transport.py` | 1 | `SerialWorker` against fake USB firmware (`USBSTART`, COBS frames, `USBSTOP`) |
| | `test_wireless_transport.py` | 1 | Wi-Fi receiver over a real UDP socket |
| | `test_simulator_integration.py` | 2 | Simulator → app → recorded session, end to end |
| 🎙️ Recording | `test_session_recording.py` | 12 | Raw file, event → frame resolution, labels, quality report |
| | `test_study_meta.py` | 7 | Participant IDs, folder names, hand order |
| | `test_study_protocol.py` | 10 | Timings, blocks, breaks, pause and abort |
| | `test_repair_sessions.py` | 8 | Pilot-data repair rules, never editing in place |
| 🩺 Quality | `test_channel_quality.py` | 7 | GOOD / FAIR / POOR / NO SIGNAL ratings |
| 🤖 ML | `test_ml_models.py` | 8 | Segment loading, windowing, every model spec |
| | `test_training_dialog.py` | 4 | The Model Training window end to end on synthetic recordings |
| 🖱️ Mouse | `test_mouse_controller.py` | 11 | Firmware-2 replies, one-socket signing, Wi-Fi (Rust and Python) and USB receivers with loss, `.joblib` / `.bwmodel.json` / `.onnx` agreement, a full Wi-Fi run: connect → calibrate → *up* moves, *fist_close* clicks |
| 🦀 Parity | `test_rust_parity_features.py` | 7 | Rust features == Python features (598 windows) |
| | `test_rust_parity_dsp.py` | 15 | Rust filters and calibration == Python |
| | `test_rust_parity_ingest.py` | 12 | Rust parser, gap engine and receive threads == Python (190 random streams) |
| | `test_rust_parity_mouse.py` | 11 | Rust forest, gate and decision engine == the Python mouse app |
| 🖥️ UI | `test_ui_layout.py` | 3 | Every window fits laptop screens (Mac and Windows profiles) |

```mermaid
pie showData title Tests per area
    "Protocol & transports" : 37
    "Recording & study" : 37
    "ML & quality" : 19
    "Mouse controller" : 11
    "Rust parity" : 45
    "UI layout" : 3
```

---

## 🧰 Reusable fakes

| Fake | Defined in | Use it for |
|---|---|---|
| `FakeFirmware` | `test_wired_transport.py` | A TCP `socket://` armband that answers `INFO`, waits for `USBSTART` and streams COBS frames |
| `FakeDevice` | `test_control_protocol.py` | A UDP control port with per-sender challenges, like firmware 2.x |
| `make_v2_packet` | `test_emg_v4_core.py` | Building BWIM v2 packets with any sequence and frame IDs |
| `FakeArmband` | `test_mouse_controller.py` | A 500 Hz BWIM v2 stream whose gesture can change live |

> ⚠️ Tests use a throwaway key (`0123456789abcdef…`), never the real `device_secret.json`.
