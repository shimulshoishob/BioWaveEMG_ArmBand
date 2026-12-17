<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:000000,100:CE422B&height=110&section=header&text=%F0%9F%96%B1%EF%B8%8F%20biowave__mouse&fontSize=40&fontColor=ffffff&desc=Gesture%20mouse%20control%20in%20one%201.4%20MB%20program%20%E2%80%94%20no%20Python&descAlignY=78&descSize=14" alt="biowave_mouse banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/size-1.4%20MB-orange" alt="Size"/>
  <img src="https://img.shields.io/badge/memory-8%20MB-brightgreen" alt="Memory"/>
  <img src="https://img.shields.io/badge/decision-0.14%20ms%20median-1abc9c" alt="Latency"/>
  <img src="https://img.shields.io/badge/ONNX-optional-005CED?logo=onnx&logoColor=white" alt="ONNX"/>
  <img src="https://img.shields.io/badge/macOS%20%7C%20Windows%20%7C%20Linux-cursor-lightgrey" alt="OS"/>
</p>

> A command-line port of `code/apps/mouse_controller.py`: receive → filter → features → model → gate → cursor. It loads the `.bwmodel.json` that training writes next to every model.

---

## 🔄 Pipeline

```mermaid
flowchart LR
    SRC["--wifi IP · --usb PORT · --listen"] --> RX["biowave_core Ingest<br/>BWIM v1/v2, gaps"]
    RX --> PL["pipeline.rs<br/>filter · baseline · ring · quality"]
    PL --> CL["classifier.rs<br/>native forest or ONNX"]
    CL --> GT["gating<br/>confidence · margin · vote · debounce · refractory"]
    GT --> OS["enigo<br/>move / click"]
    CTRL["control.rs<br/>CHALLENGE · START · PING · STOP"] -.-> SRC
```

| File | Job |
|---|---|
| `main.rs` | Arguments, keyboard commands, keepalive, cursor actions |
| `pipeline.rs` | Filter or baseline, sample ring, gap handling, signal-quality check |
| `classifier.rs` | Native Random Forest / Extra Trees, or ONNX Runtime with `--features onnx` |
| `control.rs` | Wi-Fi control: `CHALLENGE` then the signed command from the same socket |
| `build.rs` | macOS link fix for the ONNX build |

---

## ▶️ Use

```bash
just mouse                                       # build (just mouse onnx for the ONNX variant)
rust_core/target/release/biowave_mouse \
    --model trained_model/random_forest/run_x/random_forest_model.bwmodel.json \
    --wifi 192.168.4.1 --dry-run
```

Then type **`c`** + Enter to calibrate (REST, then FLEX), **Enter** to turn mouse control on or off, and **`q`** + Enter (or Ctrl+C) to quit. The stream is stopped on the device when you quit. Start with `--dry-run`: it prints the actions instead of moving the cursor.

| Option | Default | Meaning |
|---|---|---|
| `--wifi IP` / `--usb PORT` / `--listen` | – | Source (`--listen` = only listen on UDP, e.g. the simulator) |
| `--key KEY` / `--secret-file PATH` | `$BIOWAVE_DEVICE_KEY` or `code/device_secret.json` | Device access key |
| `--port N` / `--baud N` | 5000 / 921600 | UDP port / USB baud |
| `--rest-sec` / `--flex-sec` | 3 / 3 | Calibration phases (3–10 s) |
| `--confidence PCT` / `--margin PCT` | 65 / 10 | Decision gate |
| `--debounce N` / `--refractory S` | 3 / 0.8 | Windows in a row / click refractory |
| `--speed PX` / `--cooldown S` | 30 / 1.0 | Cursor step / click cooldown |
| `--map CLASS=ACTION` | by gesture name (up → Move Up, …) | e.g. `--map fist_close="Left Click"` (repeatable) |
| `--dry-run`, `--verbose` | off | Print instead of acting; print every prediction |

> 🔒 **Safety:** control starts **off**. Any quality or packet-continuity failure switches it off, a gap needs a full window of clean samples, and parking the cursor in a screen corner switches it off.
> 🍏 On macOS the terminal needs **Accessibility** permission to move the cursor; the program tells you if it is missing.

---

## 📊 Compared with the Python app

| | `mouse_controller.py` | `biowave_mouse` |
|---|---|---|
| Features + 150-tree forest per window | 4.39 ms | 0.021 ms |
| Window → decision (median / p95) | – | 0.14 / 0.17 ms |
| 1D CNN | PyTorch / ONNX | ONNX build, 2.9 ms per window |
| Memory while running | ~180 MB | 8 MB |
| Size | Python + PyQt + NumPy + scikit-learn | 1.4 MB (28 MB with ONNX) |
| Interface | Window | Terminal |

End-to-end check with a synthetic armband: `just e2e` (about 20 s).
