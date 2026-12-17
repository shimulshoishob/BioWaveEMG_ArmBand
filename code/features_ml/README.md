<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:8a2be2&height=110&section=header&text=%F0%9F%85%B2%20features_ml%2F&fontSize=40&fontColor=ffffff&desc=Feature%20contract%20%C2%B7%20model%20zoo%20%C2%B7%20export%20%C2%B7%20model%20runtime&descAlignY=78&descSize=14" alt="features_ml banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/features-15N%2BN%2BN(N%E2%88%921)%2F2-8a2be2" alt="Features"/>
  <img src="https://img.shields.io/badge/models-10-blueviolet" alt="Models"/>
  <img src="https://img.shields.io/badge/formats-joblib%20%7C%20bwmodel.json%20%7C%20onnx-orange" alt="Formats"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="sklearn"/>
  <img src="https://img.shields.io/badge/PyTorch-1D%20CNN-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-005CED?logo=onnx&logoColor=white" alt="ONNX"/>
</p>

> Everything between a window of EMG samples and a gesture label: the features, the models, how they are saved, and how any saved model is loaded back for live use. No GUI here.

---

## 📦 Files

| File | What it does |
|---|---|
| 📐 `rf_features.py` | The **feature contract**: one window → one feature vector, used everywhere |
| 🏭 `ml_models.py` | Model zoo and training pipeline (reads recordings, windows, splits, fits, evaluates) |
| 📤 `model_export.py` | Writes `.bwmodel.json` and `.onnx` next to every `.joblib` |
| 🚀 `model_runtime.py` | Loads any of the three files and classifies one window with the fastest correct engine |

```mermaid
flowchart LR
    REC["signals_*.csv<br/>(Result/, dataset/)"] --> ML["ml_models<br/>load_segments → windows"]
    ML --> F["rf_features<br/>feature vector"]
    F --> FIT["fit_and_evaluate"]
    FIT --> J[".joblib"]
    J --> EX["model_export"]
    EX --> BW[".bwmodel.json"]
    EX --> OX[".onnx"]
    J & BW & OX --> RT["model_runtime<br/>load_model_file"]
    RT --> APP["mouse_controller.py"]
    BW --> RM["🦀 biowave_mouse"]
```

---

## 📐 `rf_features.py`

For a window of shape `(samples, N)` it returns **15·N + N + N(N−1)/2** float32 values:

| Per channel (15) | | |
|---|---|---|
| MAV · RMS · IEMG · VAR · WL | ZC · SSC · WAMP | MNF · MDF · PKF · spectral entropy · band power 20–60 / 60–120 / 120–220 Hz |

Then N RMS ratios and N(N−1)/2 pairwise covariances. **4 channels = 70, 8 = 156, 11 = 231.**

- `extract_window_features` picks the Rust extractor when it is available, otherwise the NumPy one. Both give the same numbers (`tests/test_rust_parity_features.py`).
- The features ignore a constant offset, so raw ADC counts and baseline-centred values give identical vectors.

## 🏭 `ml_models.py`

| Piece | Job |
|---|---|
| `load_segments`, `find_recordings`, `describe_session` | Read current (`signals_*.csv`) and pilot (`emg_data_*.csv`) recordings; a gap ends a segment, so windows never span one |
| `prepare_dataset`, `split_train_test` | Window length, stride, edge trim; hold out segments or whole recordings |
| `MODEL_SPECS`, `build_estimator` | 10 models with their tunable parameters (the GUI builds its forms from this) |
| `CNN1DClassifier` | PyTorch 1D CNN with a scikit-learn style API |
| `fit_and_evaluate` | Accuracy, balanced accuracy, macro F1, report, confusion matrix, live latency |

Models: Random Forest, Extra Trees, SVM (RBF), SVM (linear), k-NN, Logistic Regression, LDA, Gradient Boosting, MLP, 1D CNN.

## 📤 `model_export.py`

Runs automatically after training. For older models run it by hand:

```bash
python code/features_ml/model_export.py trained_model/random_forest/run_x/random_forest_model.joblib
# or: just export-model <path>
```

| Output | Content |
|---|---|
| `*_model.bwmodel.json` | Classes, window, stride, channels, sample rate, preprocessing version, probability-column map, and for Random Forest / Extra Trees **the trees themselves** |
| `*_model.onnx` | The same model in ONNX (skl2onnx; `torch.onnx` for the CNN), when the converter supports it. SVMs have no ONNX file. |

Exporting never makes training fail. The `.joblib` stays the source of truth.

## 🚀 `model_runtime.py`

`load_model_file(path)` accepts any of the three files and returns a `LoadedModel` with `.predict(window) → (label, confidence, margin)`.

| Model | File opened | Engine used |
|---|---|---|
| Random Forest / Extra Trees | `.joblib` or `.bwmodel.json` | 🦀 **Rust forest** (same probabilities as scikit-learn) |
| 1D CNN | `.joblib` | PyTorch (ONNX if PyTorch is missing) |
| Any other | `.joblib` or `.bwmodel.json` | scikit-learn |
| Any | `.onnx` | ONNX Runtime |

`check_compatibility(model, acquisition_channels, emg_channels, rate)` returns errors (wrong rate, too few channels, wrong feature count) and warnings, so a 4-channel model runs on the 8 EMG + 3 IMU armband stream using Ch1–4.

> ✅ Checked on all 11 trained runs: every file type gives the same label for every test window.

---

## 🧪 Tested by

`tests/test_ml_models.py`, `test_training_dialog.py`, `test_rust_parity_features.py`, `test_rust_parity_mouse.py`, `test_mouse_controller.py`.
