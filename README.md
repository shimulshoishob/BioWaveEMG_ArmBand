<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b1d2a,50:0e5e6f,100:1abc9c&height=200&section=header&text=BioWave%20EMG%20Armband&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=8-channel%20sEMG%20%2B%20IMU%20%E2%80%A2%20gesture%20recognition%20%E2%80%A2%20hands-free%20mouse%20%E2%80%A2%20ISO%209241-9&descAlignY=58&descSize=16" alt="BioWave EMG Armband banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Rust-PyO3%20%2B%20maturin-000000?logo=rust&logoColor=white" alt="Rust"/>
  <img src="https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white" alt="PyQt5"/>
  <img src="https://img.shields.io/badge/Firmware-ESP32--S3%20%7C%20emg--imu--2.0.0-E7352C?logo=espressif&logoColor=white" alt="Firmware"/>
  <img src="https://img.shields.io/badge/Protocol-BWIM%20v2-ff8c00" alt="BWIM v2"/>
  <br/>
  <img src="https://img.shields.io/badge/Sampling-500%20Hz%20%C2%B7%208%20EMG%20%2B%203%20IMU-red" alt="Sampling"/>
  <img src="https://img.shields.io/badge/ML-10%20models%20%C2%B7%20joblib%20%7C%20bwmodel%20%7C%20ONNX-8a2be2" alt="ML"/>
  <img src="https://img.shields.io/badge/HCI-ISO%209241--9-2e8b57" alt="ISO 9241-9"/>
  <img src="https://img.shields.io/badge/Tests-152%20Python%20%2B%2025%20Rust-brightgreen" alt="Tests"/>
  <img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey" alt="Platform"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-teal" alt="MIT"/></a>
</p>

<p align="center">
  <b>BioWave</b> records surface EMG from an 8-channel ESP32-S3 armband, labels it frame by frame,<br/>
  trains gesture classifiers, and turns live gestures into mouse control, measured with ISO 9241-9 Fitts' Law tasks.<br/>
  The heavy real-time work (filters, features, packet receive, Random Forest) runs in <b>Rust</b>, with an automatic pure-Python fallback.
</p>

---

## 📑 Contents

| | | |
|---|---|---|
| [✨ Highlights](#-highlights) | [🏗️ Architecture](#️-architecture) | [🗂️ Repository map](#️-repository-map) |
| [🚀 Quick start](#-quick-start) | [🎮 The apps](#-the-apps) | [🔁 Workflow](#-end-to-end-workflow) |
| [🦾 Firmware & protocol](#-firmware--bwim-v2-protocol) | [🧠 Signal & features](#-signal-processing--feature-contract) | [🤖 Models](#-machine-learning-models) |
| [🦀 Rust core](#-rust-core) | [🧪 Tests](#-tests--quality) | [🛠️ Troubleshooting](#️-troubleshooting) |

---

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 📡 Acquisition you can trust
- **8 EMG channels at 500 Hz** (12-bit) + BNO08x roll / pitch / yaw
- **BWIM v2** binary stream over **Wi-Fi (UDP)** or **USB** (COBS + CRC-16)
- **HMAC-SHA256** signed control with one-time challenges per client
- **Every gap is explicit:** lost frames become `Valid=0` rows with the right frame ID; nothing is invented

</td>
<td width="50%" valign="top">

### 🧠 Recognition & control
- **10 models** in one training window (Random Forest … 1D CNN)
- Every model is saved as `.joblib` **+** `.bwmodel.json` **+** `.onnx`
- **Mouse controller** in Python *and* as a 1.4 MB **Rust** program
- Confidence + margin gate, 5-window vote, debounce, click refractory
- **ISO 9241-9** tapping task, throughput, publication figures

</td>
</tr>
</table>

| ⚡ Rust vs Python (Apple Silicon) | Python | Rust | Speed-up |
|---|---:|---:|---:|
| 231 features, 100-sample window | 0.867 ms | 0.017 ms | **53×** |
| Filter one 25 × 8 batch | 0.171 ms | 0.0023 ms | **74×** |
| Decode + sequence one packet | 11.6 µs | 1.7 µs | **7×** |
| Features + 150-tree forest (mouse) | 4.39 ms | 0.021 ms | **~200×** |
| Mouse program memory | ~180 MB | **8 MB** | |

Rust and Python give **identical** results; the parity tests check this. The numbers come from [`docs/rust_migration/`](docs/rust_migration).

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph HW["🦾 Hardware"]
        A["ESP32-S3 armband<br/>8× EMG @ 500 Hz<br/>BNO08x IMU"]
        S["EMG simulator<br/>TCP 7000 (CSV)"]
    end
    subgraph RX["📡 Receive (Rust or Python)"]
        R["BWIM v1/v2 parser<br/>COBS + CRC (USB)"]
        G["Sequencer + gap engine<br/>Valid=0 rows"]
    end
    subgraph CORE["⚙️ Core engine"]
        D["Causal band-pass / notch<br/>REST/FLEX calibration"]
        F["Window features<br/>(rf_features)"]
        M["Model runtime<br/>Rust forest · sklearn · ONNX · PyTorch"]
        Q["Decision engine<br/>gate · vote · debounce"]
    end
    subgraph APPS["🖥️ Apps"]
        MAIN["main.py<br/>scope · collect · train"]
        MOUSE["mouse_controller.py<br/>biowave_mouse (Rust)"]
        LAB["biowave_lab_suite.py<br/>ISO 9241-9"]
        GAME["gesture_game_app.py"]
    end
    A -- "UDP 5000 / USB 921600" --> R --> G --> D --> F --> M --> Q
    S -- "socket://127.0.0.1:7000" --> D
    Q --> MAIN & MOUSE
    MAIN -- "UDP 5005" --> GAME
    MOUSE --> LAB
    MAIN -- "recordings" --> T[("📁 Result/")]
    MAIN -- "models" --> TM[("📦 trained_model/")]
```

---

## 🗂️ Repository map

Every main folder has its own README that explains what is inside and how it works.

| Folder | What it holds | README |
|---|---|---|
| 🖥️ `code/` | All Python: apps, engine, ML, recording, theme, tests | [code](code/README.md) |
| &nbsp;&nbsp;↳ `apps/` | The five programs you run | [apps](code/apps/README.md) |
| &nbsp;&nbsp;↳ `core_engine/` | Packet parsing, gaps, filters, calibration, decisions | [core_engine](code/core_engine/README.md) |
| &nbsp;&nbsp;↳ `features_ml/` | Features, model zoo, export, model loader | [features_ml](code/features_ml/README.md) |
| &nbsp;&nbsp;↳ `recording_study/` | Continuous recorder, labelling, study rules | [recording_study](code/recording_study/README.md) |
| &nbsp;&nbsp;↳ `look/` | Dark theme and laptop-screen fitting | [look](code/look/README.md) |
| &nbsp;&nbsp;↳ `tests/` · `benchmarks/` · `tools/` | pytest suite, speed checks, repair and UI audit | [tests](code/tests/README.md) · [benchmarks](code/benchmarks/README.md) · [tools](code/tools/README.md) |
| 🦀 `rust_core/` | Rust workspace: `biowave_core` + `biowave_mouse` | [rust_core](rust_core/README.md) |
| 🔌 `additional /ESP32_S3 Setup/` | Armband firmware (V2 current, V1 legacy) | [firmware](additional%20/ESP32_S3%20Setup/README.md) |
| 📚 `additional /` | Notebooks, 1D-ResNet experiments, demo video | [additional](additional%20/README.md) |
| 📜 `scripts/` | Release builds for macOS and Windows | [scripts](scripts/README.md) |
| 📖 `docs/` | System documentation and Rust migration notes | [docs](docs/README.md) |
| 📁 `Result/` | New recordings from `main.py` | [Result](Result/README.md) |
| 🗃️ `dataset/` | Older recordings (made before `Result/`) | [dataset](dataset/README.md) |
| 📦 `trained_model/` | Trained models and their reports | [trained_model](trained_model/README.md) |
| `experiment_results/`, `performance_logs/` | Lab-suite trial logs | – |
| `justfile`, `pyproject.toml` | Task runner and Rust wheel build config | – |

---

## 🚀 Quick start

> [!TIP]
> No armband yet? Everything runs against the **EMG simulator** (`code/apps/emg_simulator_app.py`).

<details open>
<summary><b>🍏 macOS / 🐧 Linux</b></summary>

```bash
cd BioWaveEMG_ArmBand
python3.12 -m venv code/.venv
source code/.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# optional: ONNX models and building the Rust extension
python -m pip install onnxruntime skl2onnx onnx maturin
cp code/device_secret.example.json code/device_secret.json   # put in the same key as the firmware's secrets.h
```

> [!IMPORTANT]
> **macOS mouse control** needs Accessibility permission: *System Settings → Privacy & Security → Accessibility* → enable your Terminal or IDE.
> **Linux USB** needs `sudo usermod -a -G dialout $USER` (then log out and in again).

</details>

<details>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
cd C:\path\to\BioWaveEMG_ArmBand
python -m venv code\.venv
.\code\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install onnxruntime skl2onnx onnx maturin
copy code\device_secret.example.json code\device_secret.json
```

Allow Python through the firewall for **private networks** (UDP 5000 for data, 5001 for control).

</details>

<details>
<summary><b>🦀 Optional: build the Rust core (faster, same results)</b></summary>

Install Rust from [rustup.rs](https://rustup.rs) and [`just`](https://just.systems), then:

```bash
just dev        # builds biowave_core into code/.venv
just test       # Rust + Python tests
just mouse      # builds the standalone Rust mouse program
```

Without Rust everything still works: the apps fall back to pure Python automatically.
See [rust_core/README.md](rust_core/README.md).

</details>

---

## 🎮 The apps

All apps live in [`code/apps/`](code/apps/README.md). Run them from the repository root, or with `just app <name>`.

| App | Command | What it does |
|---|---|---|
| 🧪 **Biosignal Studio** | `python code/apps/main.py` | Live scope, packet tracer, calibration, guided data collection, training of 10 models, live classification |
| 🖱️ **Mouse Controller** | `python code/apps/mouse_controller.py` | Connect → load a model → calibrate → control the cursor with gestures |
| 📊 **Lab Suite** | `python code/apps/biowave_lab_suite.py` | ISO 9241-9 tapping task, experiment manager, analysis, figures, session comparison |
| 🎛️ **EMG Simulator** | `python code/apps/emg_simulator_app.py` | Synthetic EMG over TCP at `socket://127.0.0.1:7000` |
| 🎮 **Gesture Game** | `python code/apps/gesture_game_app.py` | "Lane Dash" game driven by `main.py`'s predictions (UDP 5005) |
| 🦀 **Rust mouse** | `just run-mouse --model M.bwmodel.json --wifi IP --dry-run` | The same mouse control as a 1.4 MB program with no Python |

### 🖱️ Mouse controller in short

- **Armband firmware 2.x:** BWIM v2 over **Wi-Fi** (key from `code/device_secret.json`) or **USB** (*Stream: Binary*). Pick *CSV text* for the simulator. Lost packets are never classified.
- **Any model file:** open `*_model.joblib`, `*_model.bwmodel.json` or `*_model.onnx` from `trained_model/`. Random Forest and Extra Trees run on the Rust forest, the 1D CNN on PyTorch or ONNX Runtime, the others on scikit-learn.
- **Channel matching:** a model trained on *N* EMG channels reads channels 1…*N* of the armband. Calibration and the signal check use the same channels.
- **Safety:** control starts **off** and switches itself off on poor signal, packet loss, disconnect or a model change. Moving the cursor into a screen corner aborts.

---

## 🔁 End-to-end workflow

```mermaid
flowchart LR
    C["1 · Connect<br/>Wi-Fi or USB"] --> K["2 · Calibrate<br/>REST 3 s + FLEX 3 s"]
    K --> R["3 · Record<br/>study protocol → Result/"]
    R --> T["4 · Train<br/>10 models → trained_model/"]
    T --> L["5 · Live control<br/>mouse_controller / biowave_mouse"]
    L --> E["6 · Evaluate<br/>ISO 9241-9 lab suite"]
```

1. **Connect** in `main.py` (*Wireless configuration* or *Port configuration*).
2. **Calibrate:** relax for 3 s, then flex for 3 s. Each electrode is rated GOOD, FAIR, POOR or NO SIGNAL.
3. **Record** with *Data Collection*: 4 s prepare → 3 s perform → 3 s rest, 9 repetitions per gesture per hand, with timed breaks. The output goes to `Result/<ID>_day<NN>_<hands>_<UTC>/`.
4. **Train** with *Train Model*: tick recordings and models, then compare accuracy, balanced accuracy, macro F1 and live latency side by side.
5. **Control** the mouse with the saved model.
6. **Evaluate** throughput and error rate with the lab suite.

---

## 🦾 Firmware & BWIM v2 protocol

The current firmware is [`EMG_IMU_WIFI_SETUP_V2.ino`](additional%20/ESP32_S3%20Setup/EMG_IMU_WIFI_SETUP_V2/EMG_IMU_WIFI_SETUP_V2.ino) (`emg-imu-2.0.0`). Details are in the [firmware README](additional%20/ESP32_S3%20Setup/README.md).

| Core | Task | Job |
|---|---|---|
| 1 | Acquisition (priority 3) | Reads 8 ADC channels every 2000 µs against an absolute deadline and packs 5 frames per packet |
| 0 | IMU (priority 2) | Polls the BNO08x and publishes the latest roll / pitch / yaw |
| 0 | Network (priority 2) | Wi-Fi state machine, signed control, UDP and USB sending |

**One packet** = 28-byte header + 5 × 56-byte frames = 308 bytes, about 100 packets per second.

| Header field | Type | | Frame field | Type |
|---|---|---|---|---|
| `magic` `"BWIM"` | char[4] | | `frameId` | u32 |
| `version` = 2 | u8 | | `frameTimestampUs` | u64 |
| `frameCount` = 5 | u8 | | `imuSampleId` | u32 |
| `frameSize` = 56 | u16 | | `imuTimestampUs` | u64 |
| `packetSequence` | u32 | | `emg[8]` (0–4095) | u16 |
| `queueDrops`, `acqOverruns`, `sendFailures` | u32 | | `roll, pitch, yaw` | f32 |
| `wifiReconnects` | u16 | | `imuFresh`, `flags` | u8 |
| `headerFlags` | u16 | | `reserved` | u16 |

| Link | Details |
|---|---|
| 📶 **Wi-Fi** | Data on UDP **5000**, control on UDP **5001**. `DISCOVER` → `HELLO\|id\|name\|mode\|ip\|imu\|streaming\|fw\|rate`. `START`, `PING` and `STOP` are signed with `HMAC-SHA256(command\|challenge\|payload)`. A challenge is tied to the sender's IP **and port**, used once, and valid for 30 s. The stream stops after 15 s without a signed keepalive. |
| 🔌 **USB** | **921600 baud**. `USBSTART` (binary), `USBSTARTCSV` (text), `USBPING` (keepalive, 5 s timeout), `USBSTOP`, `INFO`, `PROVISION\|ssid\|pass`. A binary frame is `COBS(packet ‖ CRC-16/CCITT-FALSE) ‖ 0x00`. |
| 🔑 **Secrets** | Copy `secrets.example.h` → `EMG_IMU_WIFI_SETUP_V2/secrets.h` and `code/device_secret.example.json` → `code/device_secret.json`, with **the same random key** in both. Both real files are gitignored. |

BWIM v1 (12-byte header, 48-byte frames) is no longer sent, but every receiver still accepts it.

---

## 🧠 Signal processing & feature contract

One shared feature extractor ([`rf_features.py`](code/features_ml/README.md), mirrored exactly in Rust) feeds training, `main.py`, the mouse controller and `biowave_mouse`.

For *N* channels the vector has **15·N + N + N(N−1)/2** values:

| Channels | Features | Typical use |
|---:|---:|---|
| 4 | 70 | 4-electrode models |
| 8 | 156 | 8 EMG channels (current recordings) |
| 11 | 231 | 8 EMG + 3 IMU (pilot recordings) |

Per channel: **MAV, RMS, IEMG, VAR, WL, ZC, SSC, WAMP, MNF, MDF, PKF, spectral entropy, and band power at 20–60, 60–120 and 120–220 Hz**. Then *N* RMS ratios and the pairwise channel covariances.

**Decision engine** (`GestureDecisionEngine`, in Python and Rust):

| Stage | Default |
|---|---|
| Minimum confidence | 65 % |
| Minimum margin (top-1 − top-2) | 10 points |
| Vote window | 5 windows, most common label |
| Consecutive agreement (debounce) | 3 windows |
| Click refractory | 0.8 s |
| Signal-quality gate | A POOR signal or packet loss switches control off |

---

## 🤖 Machine learning models

| Model | Folder | Input | Engine in the mouse controller |
|---|---|---|---|
| Random Forest | `random_forest` | features | 🦀 Rust forest |
| Extra Trees | `extra_trees` | features | 🦀 Rust forest |
| SVM (RBF) / SVM (linear) | `svm_rbf` / `svm_linear` | standardised features | scikit-learn |
| k-Nearest Neighbours | `knn` | standardised features | scikit-learn or ONNX |
| Logistic Regression | `logistic_regression` | standardised features | scikit-learn or ONNX |
| LDA | `lda` | features | scikit-learn or ONNX |
| Gradient Boosting | `gradient_boosting` | features | scikit-learn or ONNX |
| MLP | `mlp` | standardised features | scikit-learn or ONNX |
| 1D CNN | `cnn_1d` | raw window | PyTorch or ONNX |

Each run is saved in `trained_model/<model>/run_<date>_<time>/`: the model in three formats plus `training_setup.json`, `training_results.json`, `classification_report.txt`, `confusion_matrix.csv` and `training_summary.txt`. See [trained_model/README.md](trained_model/README.md).

---

## 🦀 Rust core

```mermaid
flowchart TB
    subgraph rust_core
        BC["biowave_core<br/>(PyO3 extension + Rust library)"]
        BM["biowave_mouse<br/>(standalone program)"]
    end
    BC -- "import biowave_core" --> PY["Python apps in code/"]
    BC -- "Rust crate" --> BM
```

| Module | What it does |
|---|---|
| `bwim_protocol.rs` | BWIM v1/v2 parser, USB COBS + CRC, HMAC signing |
| `ring_buffer/` | UDP and USB receive threads, lock-free hand-off, `Valid=0` gap engine |
| `dsp.rs` | Causal band-pass and notch filters, REST/FLEX calibration |
| `features_231.rs` | The exact feature vector (realfft) |
| `model.rs` | Loads `.bwmodel.json`; native Random Forest and Extra Trees |
| `gating.rs` | Confidence/margin gate, vote, debounce, refractory, signal quality |

Two switches: `BIOWAVE_DISABLE_RUST=1` forces pure Python, and `BIOWAVE_RUST_USB=1` turns on the Rust USB receiver (opt-in until it has been checked on the real armband). The full guide is [rust_core/README.md](rust_core/README.md).

---

## 🧪 Tests & quality

```bash
just test                                                             # Rust + Python
cd code && QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q   # Python only
```

| Mode | Result |
|---|---|
| With Rust | ✅ 152 passed |
| Rust + `BIOWAVE_RUST_USB=1` | ✅ 152 passed |
| `BIOWAVE_DISABLE_RUST=1` | ✅ 135 passed, 17 skipped |
| No extension installed | ✅ 106 passed, 46 skipped |
| `cargo test --workspace` | ✅ 25 passed |

The suite covers packet parsing, gaps and reordering, signed control against a fake device, the Wi-Fi and USB receivers against fake firmware, labelling, the study protocol, every model file format, Rust == Python parity, a full mouse-control run over Wi-Fi, and the window layout on laptop screens. Details are in [code/tests/README.md](code/tests/README.md).

> [!NOTE]
> Not yet checked on the real armband: the Rust USB receiver and the updated mouse controller. Real radio and USB timing are outside what the tests can cover.

---

## 🛠️ Troubleshooting

<details>
<summary><b>The cursor does not move (macOS)</b></summary>

Grant Accessibility permission to the Terminal or IDE (*System Settings → Privacy & Security → Accessibility*) and restart it.
</details>

<details>
<summary><b>Wi-Fi connects but no data arrives</b></summary>

- The PC and the armband must be on the same 2.4 GHz network.
- Allow Python through the firewall for UDP 5000 and 5001.
- `code/device_secret.json` must hold the **same key** as the firmware's `secrets.h`. The apps refuse an empty, placeholder or short (under 16 characters) key.
</details>

<details>
<summary><b>USB connects but nothing streams</b></summary>

Use **921600 baud** and *Stream: Binary* with firmware 2.x. The app sends `USBSTART` and then a `USBPING` every 2 s. For the simulator, choose *CSV text* and `socket://127.0.0.1:7000`.
</details>

<details>
<summary><b>"Model needs N features, the stream gives M"</b></summary>

The model was trained on a different channel count. A model with *N* EMG channels works on any stream with at least *N* EMG channels. It cannot use more channels than the stream has.
</details>

<details>
<summary><b>Qt platform plugin "cocoa" / "windows" not found</b></summary>

```bash
pip uninstall -y PyQt5 PyQt5-Qt5 PyQt5-sip && pip install PyQt5
```
</details>

---

## 📄 License & citation

MIT, see [LICENSE](LICENSE).

```bibtex
@misc{biowave2026,
  title  = {BioWave: Real-Time sEMG and IMU Human-Computer Interface and ISO 9241-9 Research Platform},
  author = {BioWave Team},
  year   = {2026},
  howpublished = {\url{https://github.com/shimulshoishob/BioWaveEMG_ArmBand}}
}
```

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:1abc9c,100:0b1d2a&height=100&section=footer" alt="footer"/>
</p>
