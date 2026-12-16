<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:1abc9c&height=110&section=header&text=%F0%9F%96%A5%EF%B8%8F%20code%2F&fontSize=40&fontColor=ffffff&desc=All%20Python%20for%20BioWave%20%E2%80%94%20apps%2C%20engine%2C%20ML%2C%20recording%2C%20theme%2C%20tests&descAlignY=78&descSize=14" alt="code banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyQt5-GUI-41CD52?logo=qt&logoColor=white" alt="PyQt5"/>
  <img src="https://img.shields.io/badge/NumPy%20%C2%B7%20scikit--learn%20%C2%B7%20PyTorch-ML-orange" alt="ML"/>
  <img src="https://img.shields.io/badge/Rust%20backend-optional-000000?logo=rust" alt="Rust"/>
  <img src="https://img.shields.io/badge/pytest-152%20passed-brightgreen?logo=pytest" alt="pytest"/>
</p>

> Everything the desktop side of BioWave does lives here, split into folders **by role**.
> Each module is imported by its plain name (`import emg_v4_core`, `import rf_features`, ...): every app adds the sibling folders to `sys.path` on start, and `tests/conftest.py` does the same for pytest.

---

## 🧭 Folders

| | Folder | Role | Key files |
|---|---|---|---|
| 🅰️ | [`apps/`](apps/README.md) | **Programs you run** (PyQt5 windows) | `main.py`, `mouse_controller.py`, `biowave_lab_suite.py`, `emg_simulator_app.py`, `gesture_game_app.py` |
| 🅱️ | [`core_engine/`](core_engine/README.md) | **Engine, no GUI**: packets, gaps, filters, calibration, decisions | `emg_v4_core.py`, `realtime_pipeline.py`, `channel_quality.py` |
| 🅲 | [`features_ml/`](features_ml/README.md) | **Features and machine learning** | `rf_features.py`, `ml_models.py`, `model_export.py`, `model_runtime.py` |
| 🅳 | [`recording_study/`](recording_study/README.md) | **Recording and study rules** | `session_recording.py`, `study_meta.py` |
| 🅴 | [`look/`](look/README.md) | **Look**: dark theme, HiDPI, screen fitting | `app_theme.py` |
| 🧪 | [`tests/`](tests/README.md) | pytest suite, including Rust == Python parity | 20 test files |
| ⏱️ | [`benchmarks/`](benchmarks/README.md) | Python vs Rust speed, Rust mouse end-to-end check | 3 scripts |
| 🔧 | [`tools/`](tools/README.md) | Pilot-data repair, laptop-screen UI audit | `repair_sessions.py`, `ui_audit.py` |
| 🖼️ | `images/gestures/` | Gesture pictures shown during data collection | `fist_close.png`, `up.png`, ... |

Other files:

| File | What it is |
|---|---|
| `device_secret.example.json` | Template for `device_secret.json`: the armband's access key (same as the firmware's `secrets.h`) |
| `device_secret.json` | Your real key. **Gitignored, never commit it.** |
| `LAB_SUITE_CHANGES.md` | Historical change notes from the lab-suite merge |
| `.venv/` | The project's Python environment (`just` and the build scripts use it) |

---

## 🔗 How the folders depend on each other

```mermaid
flowchart TD
    APPS["🅰️ apps"] --> CORE["🅱️ core_engine"]
    APPS --> ML["🅲 features_ml"]
    APPS --> REC["🅳 recording_study"]
    APPS --> LOOK["🅴 look"]
    ML --> CORE
    REC --> CORE
    CORE -. "optional" .-> RUST["🦀 biowave_core<br/>(rust_core/)"]
    ML -. "optional" .-> RUST
```

Only `apps/` imports Qt. `core_engine`, `features_ml` and `recording_study` have **no GUI**, so they can be tested and replayed on their own.

---

## ▶️ Running

From the repository root:

```bash
source code/.venv/bin/activate          # Windows: .\code\.venv\Scripts\Activate.ps1
python code/apps/main.py                # or: just app main
python code/apps/mouse_controller.py    # or: just app mouse_controller
```

Tests (from `code/`):

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

---

## 🌐 Environment switches

| Variable | Effect |
|---|---|
| `BIOWAVE_DISABLE_RUST=1` | Ignore the Rust extension; use pure Python everywhere |
| `BIOWAVE_RUST_USB=1` | Use the Rust USB receiver (Wi-Fi uses Rust by default when installed) |
| `QT_QPA_PLATFORM=offscreen` | Run windows without a screen (tests, CI) |

---

## 📤 Where output goes

| Output | Folder (repository root) |
|---|---|
| Recordings from *Data Collection* | [`Result/`](../Result/README.md) |
| Trained models | [`trained_model/`](../trained_model/README.md) |
| Lab-suite trials | `experiment_results/`, `performance_logs/` |
