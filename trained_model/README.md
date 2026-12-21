<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:8a2be2&height=110&section=header&text=%F0%9F%93%A6%20trained_model%2F&fontSize=40&fontColor=ffffff&desc=Every%20trained%20gesture%20model%2C%20in%20three%20formats%2C%20with%20its%20report&descAlignY=78&descSize=14" alt="trained_model banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/.joblib-source%20of%20truth-F7931E?logo=scikitlearn&logoColor=white" alt="joblib"/>
  <img src="https://img.shields.io/badge/.bwmodel.json-Rust-CE422B?logo=rust&logoColor=white" alt="bwmodel"/>
  <img src="https://img.shields.io/badge/.onnx-ONNX%20Runtime-005CED?logo=onnx&logoColor=white" alt="onnx"/>
  <img src="https://img.shields.io/badge/models-10%20kinds-8a2be2" alt="10"/>
</p>

> *Train Model* in `main.py` saves each model it trains here (and only here): one folder per model kind, one sub-folder per run. After each training run the winner is also copied to `best_model/`.

---

## 🗂️ Layout

```text
trained_model/
├── best_model/                               ← copy of the best model from the latest training run
│   ├── <kind>_model.joblib (+ .bwmodel.json, reports …)
│   └── best_model_info.json                  ← which model won, its accuracy, where it was copied from
├── random_forest/
│   └── run_20261216_233704/
│       ├── random_forest_model.joblib        ← model + metadata (Python)
│       ├── random_forest_model.bwmodel.json  ← export for Rust (trees included for RF / ET)
│       ├── random_forest_model.onnx          ← ONNX copy (when the converter supports it)
│       ├── training_setup.json               ← recordings, window, stride, model settings
│       ├── training_results.json             ← metrics
│       ├── classification_report.txt
│       ├── confusion_matrix.csv
│       └── training_summary.txt
├── extra_trees/ · svm_rbf/ · svm_linear/ · knn/ · logistic_regression/
└── lda/ · gradient_boosting/ · mlp/ · cnn_1d/
```

## 🔑 Inside the `.joblib`

| Key | Example |
|---|---|
| `model` | the fitted estimator |
| `class_names` | `['fist_close', 'left', 'rest', 'right', 'up']` |
| `sample_rate` · `window_samples` · `stride_samples` | 500 · 100 · 25 |
| `input_channels` | number of EMG channels used (e.g. 4 → Ch1–4) |
| `input_kind` | `features` (classical models) or `window` (1D CNN) |
| `model_type`, `model_name`, `metrics` | |

## 🚀 Using a model

| Where | Open |
|---|---|
| `mouse_controller.py` → *Browse…* | any of `.joblib`, `.bwmodel.json`, `.onnx` |
| `main.py` → live classification | `.joblib` |
| `biowave_mouse --model` | `.bwmodel.json` |

Re-export an older model: `just export-model trained_model/<kind>/<run>/<kind>_model.joblib`.

> SVM models have no `.onnx` (their probabilities come from a custom softmax wrapper that the ONNX converter cannot translate); their `.bwmodel.json` points back to the `.joblib`.
