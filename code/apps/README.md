<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:1abc9c&height=110&section=header&text=%F0%9F%85%B0%EF%B8%8F%20apps%2F&fontSize=40&fontColor=ffffff&desc=The%20five%20BioWave%20programs%20you%20run&descAlignY=78&descSize=14" alt="apps banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyQt5-desktop%20apps-41CD52?logo=qt&logoColor=white" alt="PyQt5"/>
  <img src="https://img.shields.io/badge/Wi--Fi%20%7C%20USB%20%7C%20Simulator-connect-1abc9c" alt="Links"/>
  <img src="https://img.shields.io/badge/ISO%209241--9-lab%20suite-2e8b57" alt="ISO"/>
  <img src="https://img.shields.io/badge/Firmware-2.x%20ready-E7352C?logo=espressif&logoColor=white" alt="Firmware"/>
</p>

> Every file here is a standalone PyQt5 program. They share the GUI-free modules in `core_engine/`, `features_ml/` and `recording_study/`, and the theme in `look/`.

---

## 🗺️ Overview

| App | Run | One-line job |
|---|---|---|
| 🧪 [`main.py`](#-mainpy--biosignal-studio) | `python code/apps/main.py` | Connect, view, calibrate, record, train, classify |
| 🖱️ [`mouse_controller.py`](#️-mouse_controllerpy--adaptive-mouse-controller) | `python code/apps/mouse_controller.py` | Turn gestures into cursor moves and clicks |
| 📊 [`biowave_lab_suite.py`](#-biowave_lab_suitepy--lab-suite) | `python code/apps/biowave_lab_suite.py` | ISO 9241-9 experiments, analysis, figures |
| 🎛️ [`emg_simulator_app.py`](#️-emg_simulator_apppy--emg-simulator) | `python code/apps/emg_simulator_app.py` | Fake EMG stream for work without hardware |
| 🎮 [`gesture_game_app.py`](#-gesture_game_apppy--lane-dash) | `python code/apps/gesture_game_app.py` | Small game controlled by predicted gestures |

```mermaid
flowchart LR
    SIM["🎛️ emg_simulator_app<br/>TCP 7000"] --> MAIN
    ARM["🦾 Armband<br/>Wi-Fi / USB"] --> MAIN["🧪 main.py"]
    ARM --> MOUSE["🖱️ mouse_controller.py"]
    SIM --> MOUSE
    MAIN -- "trained_model/" --> MOUSE
    MAIN -- "UDP 5005 predictions" --> GAME["🎮 gesture_game_app"]
    MOUSE -- "Open Lab Suite" --> LAB["📊 biowave_lab_suite"]
```

---

## 🧪 `main.py` – Biosignal Studio

The main research application (about 10,000 lines).

- **Connect** over Wi-Fi (discover, signed `START`, keepalive every 2 s in the background), USB (`USBSTART` binary stream), or the simulator (`socket://127.0.0.1:7000`).
- **Live view:** colour-coded channel plots, RMS / MAV, dominant frequency, band power, mains-noise score.
- **Packet Tracer:** packets/s, missing, late, duplicate and invalid packets, jitter, device counters.
- **Calibration:** REST + FLEX, with a per-electrode contact report (`channel_quality.py`).
- **Data Collection:** the study protocol (4 s prepare / 3 s perform / 3 s rest, 9 repetitions, blocks of 30 with breaks, a hand-switch break), pause and abort, with a checkpoint at every break. Writes to `Result/`.
- **Train Model:** a three-step window (recordings → models → results) for 10 models. Each model is saved as `.joblib` and exported to `.bwmodel.json` and `.onnx`.
- **Live classification** at up to 12 Hz with a 5-window vote, mirrored to the game on UDP 5005.
- Uses the Rust receiver, filters and features when `biowave_core` is installed.

## 🖱️ `mouse_controller.py` – Adaptive Mouse Controller

A lightweight app that goes straight from *connect* to *controlling the mouse*. It does not import `main.py`.

| Step | What happens |
|---|---|
| 1. Connect | **Wireless:** discover → signed `START` from one socket → keepalive thread. **Wired:** *Stream: Binary* (armband, `USBSTART` + `USBPING`, COBS frames) or *CSV text* (simulator). |
| 2. Load model | *Browse…* opens `.joblib`, `.bwmodel.json` or `.onnx`. `features_ml/model_runtime.py` picks the engine: Rust forest, scikit-learn, PyTorch or ONNX Runtime. |
| 3. Calibrate | REST + FLEX on the model's EMG channels (a 4-channel model uses Ch1–4). |
| 4. Map gestures | Each class → Move Up / Down / Left / Right, Left / Right / Double Click, or Ignore. |
| 5. Control | Confidence, margin, debounce, click refractory, speed and click cooldown are all adjustable. |

**Safety:** control starts off. It switches off on poor signal, packet loss, disconnect, a model error or a model change. A lost packet resets the window buffer, so a window that spans a gap is never classified. Moving the physical mouse into a screen corner aborts (PyAutoGUI fail-safe). The *Experiments & Analysis* section opens the lab suite against the live connection.

> The same controller also exists as a standalone Rust program: [`rust_core/biowave_mouse`](../../rust_core/biowave_mouse/README.md).

## 📊 `biowave_lab_suite.py` – Lab Suite

One tabbed window that merges the older experiment, logging and figure scripts.

| Tab | Purpose |
|---|---|
| Experiment Manager | Matched trials across *Standard Mouse*, *EMG Mouse*, *Fixed-Step* and *Adaptive* controllers |
| Task Launcher | The ISO 9241-9 multidirectional tapping task (13 targets, adjustable A and W) |
| Performance Analysis | Throughput `TP = IDe / MT`, movement time, error rate, re-entries, path efficiency |
| Figures | Publication figures (PDF / PNG) |
| Comparison | Comparison of sessions across dates and participants |

Heavy parsing runs on a background thread, and every tab scrolls, so nothing is clipped on small screens.

## 🎛️ `emg_simulator_app.py` – EMG Simulator

Generates synthetic multi-channel EMG with gesture-like bursts. In **TCP server** mode (port `7000`), connect any app to `socket://127.0.0.1:7000` and choose *CSV text*.

## 🎮 `gesture_game_app.py` – Lane Dash

A three-lane game. It only *listens* on `127.0.0.1:5005` for the predictions `main.py` publishes, so it never touches the EMG link. Keyboard fallback: ← / → move, Space = fist_close, ↓ = re-arm.

---

## ⌨️ Shortcuts

```bash
just app main
just app mouse_controller
just app biowave_lab_suite
just app emg_simulator_app
just app gesture_game_app
```
