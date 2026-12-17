"""Load a trained gesture model and classify one window (no Qt, no GUI).

Every model the training dialog in main.py saves can be opened from any of its three files:

* ``*_model.joblib``       the source of truth (scikit-learn, or the PyTorch 1D CNN);
* ``*_model.bwmodel.json`` the export for the Rust mouse program (metadata, plus the trees of a
                           Random Forest / Extra Trees);
* ``*_model.onnx``         the ONNX copy (needs ``onnxruntime``), metadata read from the
                           ``.bwmodel.json`` next to it.

``load_model_file`` picks the fastest engine that gives the same answer:

* Random Forest / Extra Trees: the Rust forest (``biowave_core.ForestModel``, same probabilities as
  scikit-learn, see tests/test_rust_parity_mouse.py) when the extension and the ``.bwmodel.json``
  are present, else scikit-learn;
* the 1D CNN: PyTorch from the ``.joblib``, or its ONNX file when PyTorch is not installed;
* everything else: the ``.joblib`` model (also when the ``.bwmodel.json`` is opened), or the ONNX file
  when it is opened directly or is the only runnable file.

``LoadedModel.predict(window)`` returns ``(label, confidence, margin)`` with the same rules as the
mouse app always used (and as the Rust mouse program, ``interpret_proba`` in model.rs).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from emg_v4_core import LEGACY_PREPROCESSING_VERSION, expected_feature_count
from rf_features import _native as _rust
from rf_features import extract_window_features

MODEL_FILE_FILTER = "BioWave models (*.joblib *.bwmodel.json *.onnx);;Joblib (*.joblib);;Rust export (*.bwmodel.json);;ONNX (*.onnx)"
RAW_ADC_PREPROCESSING = "raw-adc"       # window models exported from the 1D ResNet notebook


def class_index_map(model_classes, class_names) -> list:
    """For each predict_proba column, its index into ``class_names`` (or -1); model_export uses the same rule."""
    out = []
    for cls_id in list(model_classes):
        idx = -1
        try:
            idx = int(cls_id)
        except Exception:
            text = str(cls_id)
            if text in class_names:
                idx = class_names.index(text)
        out.append(idx)
    return out


def interpret_proba(proba, index_map: list, class_names: list, model_classes: list):
    """(label, confidence, margin) from one row of class probabilities."""
    proba = np.asarray(proba, dtype=np.float64).reshape(-1)
    sorted_p = np.sort(proba)
    margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) > 1 else float(sorted_p[-1])
    raw_best = int(np.argmax(proba))
    if len(index_map) == len(proba) and len(class_names) > 0:
        confidences = np.zeros(len(class_names), dtype=np.float32)
        for i, idx in enumerate(index_map):
            if 0 <= idx < len(confidences):
                confidences[idx] = float(proba[i])
        best = float(np.max(confidences))
        pred_idx = int(np.argmax(confidences)) if best > 0 else raw_best
        if 0 <= pred_idx < len(class_names):
            label = class_names[pred_idx]
        else:
            label = str(model_classes[raw_best]) if raw_best < len(model_classes) else str(raw_best)
        conf = best if best > 0 else float(proba[raw_best])
        return label, conf, margin
    label = class_names[raw_best] if 0 <= raw_best < len(class_names) else str(raw_best)
    return label, float(proba[raw_best]), margin


def infer_channels_from_feature_count(count: int) -> int:
    for ch in range(1, 65):
        if expected_feature_count(ch) == int(count):
            return ch
    return 0


def torch_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


@dataclass
class LoadedModel:
    """A model ready for live use. ``predict(window)``: window is (samples, input_channels)."""
    path: str
    engine: str                       # "Rust forest" | "scikit-learn" | "PyTorch" | "ONNX Runtime"
    model_name: str
    class_names: list
    input_kind: str                   # "features" | "window"
    input_channels: int
    window_samples: int
    stride_samples: int
    sample_rate: float
    preprocessing_version: str
    feature_count: int = 0            # 0 for window models
    has_confidence: bool = True
    warnings: list = field(default_factory=list)
    _predict_proba: Optional[Callable[[np.ndarray], np.ndarray]] = None
    _predict_label: Optional[Callable[[np.ndarray], Any]] = None
    _index_map: list = field(default_factory=list)
    _model_classes: list = field(default_factory=list)
    _rust_predict: Optional[Callable[[np.ndarray], tuple]] = None

    def model_input(self, window: np.ndarray) -> np.ndarray:
        win = np.asarray(window, dtype=np.float32)
        if self.input_kind == "window":
            return np.ascontiguousarray(win)[None]                   # (1, samples, channels)
        return np.asarray(extract_window_features(win, sample_rate=int(self.sample_rate)),
                          dtype=np.float32).reshape(1, -1)

    def predict(self, window: np.ndarray):
        x = self.model_input(window)
        if self._rust_predict is not None:
            label, conf, margin = self._rust_predict(x[0])
            return label, conf, margin
        if self._predict_proba is not None:
            return interpret_proba(self._predict_proba(x)[0], self._index_map, self.class_names, self._model_classes)
        raw = self._predict_label(x)[0]
        if isinstance(raw, (int, np.integer)) and 0 <= int(raw) < len(self.class_names):
            return self.class_names[int(raw)], None, None
        # A classifier without probabilities gives no confidence: the safety gate keeps it UNKNOWN.
        return str(raw), None, None

    @property
    def summary(self) -> str:
        what = "raw window" if self.input_kind == "window" else f"{self.feature_count} features"
        return (f"{self.model_name} via {self.engine} | {len(self.class_names)} classes | {self.input_channels} ch | "
                f"window {self.window_samples} / stride {self.stride_samples} samples | {what}")


# ------------------------------------------------------------------------------------------ loaders
def _base(path: str) -> str:
    for suffix in (".bwmodel.json", ".joblib", ".onnx"):
        if path.endswith(suffix):
            return path[:-len(suffix)]
    return os.path.splitext(path)[0]


def _read_bwmodel(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        return meta if isinstance(meta, dict) and meta.get("format", "").startswith("biowave-model") else None
    except (OSError, ValueError):
        return None


def _onnx_engine(onnx_path: str, input_kind: str):
    import onnxruntime as ort    # optional dependency
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    outputs = sess.get_outputs()
    out_name = next((o.name for o in outputs if "prob" in o.name.lower()), outputs[-1].name)

    def proba(x):
        result = sess.run([out_name], {name: np.ascontiguousarray(x, dtype=np.float32)})[0]
        if isinstance(result, list):           # ZipMap output (list of {class: p}); exports turn it off
            result = np.asarray([[row[k] for k in sorted(row)] for row in result])
        return np.asarray(result, dtype=np.float64)
    return proba


def _rust_forest(bwmodel_path: str):
    if _rust is None or not hasattr(_rust, "ForestModel"):
        return None
    try:
        forest = _rust.ForestModel.load(bwmodel_path)
    except Exception:
        return None
    return forest if forest.has_forest else None


def _from_meta(path: str, meta: dict, **kw) -> LoadedModel:
    class_names = [str(c) for c in meta.get("class_names", [])]
    kind = str(meta.get("input_kind", "features"))
    channels = int(meta.get("input_channels") or 0)
    count = int(meta.get("feature_count") or 0)
    if channels <= 0 and count:
        channels = infer_channels_from_feature_count(count)
    if kind == "features" and not count and channels:
        count = expected_feature_count(channels)
    return LoadedModel(
        path=path, model_name=str(meta.get("model_name") or meta.get("model_type") or "Model"),
        class_names=class_names, input_kind=kind, input_channels=channels,
        window_samples=int(max(8, meta.get("window_samples", 100))),
        stride_samples=int(max(1, meta.get("stride_samples", meta.get("window_samples", 100)))),
        sample_rate=float(meta.get("sample_rate", 500)),
        preprocessing_version=str(meta.get("preprocessing_version") or LEGACY_PREPROCESSING_VERSION),
        feature_count=count if kind == "features" else 0,
        _index_map=list(meta.get("proba_class_index", [])), _model_classes=list(meta.get("model_classes", [])),
        **kw)


def load_bwmodel(path: str, *, prefer_rust: bool = True) -> LoadedModel:
    meta = _read_bwmodel(path)
    if meta is None:
        raise ValueError(f"{os.path.basename(path)} is not a BioWave model export (.bwmodel.json).")
    if prefer_rust and meta.get("model"):
        forest = _rust_forest(path)
        if forest is not None:
            return _from_meta(path, meta, engine="Rust forest", _rust_predict=forest.predict)
    # The .joblib next to it is exact (ONNX can differ in the last digits, kNN a little more).
    joblib_path = os.path.join(os.path.dirname(path), str(meta.get("source_joblib") or ""))
    if meta.get("source_joblib") and os.path.exists(joblib_path):
        try:
            return load_joblib(joblib_path, prefer_rust=False)
        except Exception:
            pass                                    # e.g. a CNN without PyTorch and no ONNX: try ONNX below
    onnx_file = meta.get("onnx_file")
    onnx_path = os.path.join(os.path.dirname(path), onnx_file) if onnx_file else ""
    if onnx_path and os.path.exists(onnx_path):
        try:
            return _from_meta(path, meta, engine="ONNX Runtime", _predict_proba=_onnx_engine(onnx_path, meta.get("input_kind")))
        except ImportError:
            pass
    if meta.get("model"):
        raise ValueError("This model's trees need the Rust extension (biowave_core); build it with `just dev`.")
    if onnx_path:
        raise ValueError("This model needs onnxruntime: pip install onnxruntime")
    raise ValueError("This export has no runnable model (no trees, no ONNX file, no .joblib next to it).")


def load_onnx(path: str) -> LoadedModel:
    meta_path = _base(path) + ".bwmodel.json"
    meta = _read_bwmodel(meta_path)
    if meta is None:
        raise ValueError(f"An ONNX model needs its metadata file next to it: {os.path.basename(meta_path)}")
    try:
        proba = _onnx_engine(path, meta.get("input_kind"))
    except ImportError as exc:
        raise ValueError("ONNX models need onnxruntime: pip install onnxruntime") from exc
    return _from_meta(path, meta, engine="ONNX Runtime", _predict_proba=proba)


def load_joblib(path: str, *, prefer_rust: bool = True) -> LoadedModel:
    import joblib
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("The .joblib file must hold a training artifact (a dict with a 'model').")
    model = artifact["model"]
    class_names = [str(x) for x in artifact.get("class_names", artifact.get("classes", []))]
    if not class_names and hasattr(model, "classes_"):
        class_names = [str(x) for x in getattr(model, "classes_", [])]
    kind = str(artifact.get("input_kind", "features") or "features")
    count = 0 if kind == "window" else int(getattr(model, "n_features_in_", 0) or 0)
    channels = artifact.get("input_channels")
    channels = int(channels) if channels is not None else (infer_channels_from_feature_count(count) if count else 0)
    warnings = []
    # No "preprocessing_version" (every model the training dialog saves): legacy baseline mode. The
    # features do not depend on the ADC baseline, so this matches training on raw recordings.
    if "sample_rate" not in artifact:
        warnings.append("No sample-rate metadata in the model: assuming 500 Hz.")
    if "input_channels" not in artifact:
        warnings.append("No channel metadata in the model: channel count taken from its feature count.")
    common = dict(
        path=path, model_name=str(artifact.get("model_name") or type(model).__name__), class_names=class_names,
        input_kind=kind, input_channels=channels,
        window_samples=int(max(8, artifact.get("window_samples", 100))),
        stride_samples=int(max(1, artifact.get("stride_samples", artifact.get("window_samples", 100)))),
        sample_rate=float(artifact.get("sample_rate", 500)),
        preprocessing_version=str(artifact.get("preprocessing_version", LEGACY_PREPROCESSING_VERSION)),
        feature_count=count if kind == "features" else (0 if kind == "window" else count),
        warnings=warnings)
    if kind == "features" and not common["feature_count"] and channels:
        common["feature_count"] = expected_feature_count(channels)
    model_classes = list(getattr(model, "classes_", []))
    base = _base(path)

    # Random Forest / Extra Trees: the Rust forest gives the same probabilities, far faster.
    if prefer_rust and kind == "features" and os.path.exists(base + ".bwmodel.json"):
        meta = _read_bwmodel(base + ".bwmodel.json")
        if meta and meta.get("model") and meta.get("source_joblib") in (None, os.path.basename(path)):
            forest = _rust_forest(base + ".bwmodel.json")
            if forest is not None and list(forest.class_names) == class_names:
                return LoadedModel(engine="Rust forest", _rust_predict=forest.predict, **common)

    if kind == "window" and not torch_available():
        if os.path.exists(base + ".onnx"):
            try:
                return LoadedModel(engine="ONNX Runtime", _predict_proba=_onnx_engine(base + ".onnx", kind),
                                   _index_map=class_index_map(model_classes, class_names) if model_classes else [],
                                   _model_classes=model_classes, **common)
            except ImportError:
                pass
        raise ValueError("This model is a 1D CNN: install PyTorch (pip install torch) or onnxruntime with its .onnx file.")

    engine = "PyTorch" if kind == "window" else "scikit-learn"
    if hasattr(model, "predict_proba"):
        return LoadedModel(engine=engine, _predict_proba=model.predict_proba,
                           _index_map=class_index_map(model_classes, class_names) if model_classes else [],
                           _model_classes=model_classes, **common)
    common["has_confidence"] = False
    return LoadedModel(engine=engine, _predict_label=model.predict, **common)


def load_model_file(path: str, *, prefer_rust: bool = True) -> LoadedModel:
    """Open a .joblib, .bwmodel.json or .onnx model (see the module docstring)."""
    path = str(path)
    if path.endswith(".bwmodel.json"):
        return load_bwmodel(path, prefer_rust=prefer_rust)
    if path.endswith(".onnx"):
        return load_onnx(path)
    return load_joblib(path, prefer_rust=prefer_rust)


def check_compatibility(model: LoadedModel, *, acquisition_channels: int, emg_channels: int,
                        acquisition_rate: float = 500.0):
    """(errors, warnings) for running ``model`` on a stream with these channels."""
    errors, warnings = [], list(model.warnings)
    if not model.class_names:
        errors.append("The model has no class names.")
    if abs(float(model.sample_rate) - float(acquisition_rate)) > 0.01:
        errors.append(f"Model sample rate ({model.sample_rate:g} Hz) differs from the device ({acquisition_rate:g} Hz).")
    if model.input_channels <= 0:
        errors.append("The model does not say how many channels it uses.")
    elif acquisition_channels and model.input_channels > acquisition_channels:
        errors.append(f"The model needs {model.input_channels} channels; this connection supplies {acquisition_channels}.")
    elif emg_channels and model.input_channels > emg_channels:
        warnings.append(f"The model uses {model.input_channels} columns: EMG plus {model.input_channels - emg_channels} IMU column(s).")
    elif emg_channels and model.input_channels < emg_channels:
        warnings.append(f"The model uses EMG channels 1-{model.input_channels} of {emg_channels}.")
    if model.input_kind == "features" and model.feature_count and model.input_channels > 0:
        expected = expected_feature_count(model.input_channels)
        if model.feature_count != expected:
            errors.append(f"The model has {model.feature_count} features; {model.input_channels} channels give {expected}.")
    return errors, warnings
