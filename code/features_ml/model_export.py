"""Export trained BioWave models for the standalone Rust mouse program (rust_core/biowave_mouse).

Next to every ``*_model.joblib`` this writes:

* ``*_model.bwmodel.json``: everything the Rust program needs to reproduce the Python mouse
  app: classes, window/stride, channels, sample rate, preprocessing version, how predict_proba
  columns map to class names, and, for Random Forest / Extra Trees, the trees themselves
  (evaluated natively in Rust with the same float32-vs-float64 comparisons as scikit-learn).
* ``*_model.onnx``: the same model in ONNX (skl2onnx for scikit-learn, torch.onnx for the 1D CNN)
  when the converter is installed and supports the model. The Rust program can run it when it is
  built with ``--features onnx``.

Exporting never raises into the caller: training must not fail because an export did.
The ``.joblib`` stays the source of truth for the Python apps.

Command line (existing models):  ``python code/features_ml/model_export.py path/to/model.joblib [...]``
"""
from __future__ import annotations

# code/ is split into folders (apps, core_engine, features_ml, recording_study, look); make them importable.
import os as _os, sys as _sys
_CODE_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("look", "recording_study", "features_ml", "core_engine", "apps"):
    if _os.path.join(_CODE_DIR, _sub) not in _sys.path:
        _sys.path.insert(1, _os.path.join(_CODE_DIR, _sub))

import json
import logging
import os
import sys
from typing import Any

import numpy as np

LOG = logging.getLogger("biowave.export")
BWMODEL_FORMAT = "biowave-model.v1"


def _class_index_map(model: Any, class_names: list) -> list:
    """For each predict_proba column, the index into class_names (or -1).

    Mirrors mouse_controller.InferenceWorker: ``int(cls_id)`` when that works, else the
    position of ``str(cls_id)`` in class_names. Empty when the columns cannot be mapped,
    in which case the Rust program, like Python, falls back to the raw argmax.
    """
    model_classes = list(getattr(model, "classes_", []))
    out = []
    for cls_id in model_classes:
        idx = -1
        try:
            idx = int(cls_id)
        except Exception:
            text = str(cls_id)
            if text in class_names:
                idx = class_names.index(text)
        out.append(idx)
    return out


def _forest_payload(model: Any) -> dict | None:
    """Trees of a RandomForest/ExtraTrees classifier with leaf probabilities, or None."""
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    if not isinstance(model, (RandomForestClassifier, ExtraTreesClassifier)):
        return None
    if getattr(model, "n_outputs_", 1) != 1:
        return None
    trees = []
    for est in model.estimators_:
        t = est.tree_
        value = np.asarray(t.value[:, 0, :], dtype=np.float64)
        # DecisionTreeClassifier.predict_proba: divide each row by its sum (0 -> 1).
        norm = value.sum(axis=1, keepdims=True)
        norm[norm == 0.0] = 1.0
        proba = value / norm
        trees.append({
            "left": t.children_left.astype(int).tolist(),
            "right": t.children_right.astype(int).tolist(),
            "feature": t.feature.astype(int).tolist(),
            "threshold": t.threshold.astype(float).tolist(),
            # Leaf rows only matter; internal rows are kept so node ids index directly.
            "proba": proba.tolist(),
        })
    return {"kind": "forest", "n_classes": int(model.n_classes_), "n_features": int(model.n_features_in_),
            "trees": trees}


def export_onnx(artifact: dict, onnx_path: str) -> tuple[bool, str]:
    """Write an ONNX copy of the model. Returns (written, reason)."""
    model = artifact.get("model")
    kind = artifact.get("input_kind", "features")
    channels = int(artifact.get("input_channels") or 0)
    try:
        if kind == "window":
            import torch  # only needed for the 1D CNN
            if not hasattr(model, "_ensure_net"):
                return False, "window model does not expose its torch network"
            net = model._ensure_net()
            scale = torch.from_numpy(np.asarray(model.scale_, dtype=np.float32))   # (1, 1, channels)

            class RawWindowToProba(torch.nn.Module):
                """CNN1DClassifier.predict_proba in one graph: raw (batch, samples, channels) in,
                class probabilities out (mean-centre, divide by training std, transpose, softmax)."""
                def __init__(self):
                    super().__init__()
                    self.net = net
                    self.register_buffer("scale", scale)

                def forward(self, window):
                    x = (window - window.mean(dim=1, keepdim=True)) / self.scale
                    return torch.softmax(self.net(x.transpose(1, 2)), dim=1)

            samples = int(artifact.get("window_samples") or 100)
            wrapper = RawWindowToProba().eval()
            export_kw = dict(input_names=["window"], output_names=["probabilities"],
                             dynamic_axes={"window": {0: "batch"}, "probabilities": {0: "batch"}}, opset_version=17)
            try:
                # The TorchScript exporter needs no extra package (torch >= 2.9 defaults to the
                # dynamo exporter, which requires onnxscript).
                torch.onnx.export(wrapper, torch.zeros(1, samples, channels), onnx_path, dynamo=False, **export_kw)
            except TypeError:  # torch < 2.1 has no `dynamo` argument
                torch.onnx.export(wrapper, torch.zeros(1, samples, channels), onnx_path, **export_kw)
            return True, "torch.onnx"
        from skl2onnx import to_onnx
        n_features = int(getattr(model, "n_features_in_", 0) or (15 * channels + channels + channels * (channels - 1) // 2))
        onx = to_onnx(model, np.zeros((1, n_features), dtype=np.float32),
                      options={id(model): {"zipmap": False}} if hasattr(model, "classes_") else None,
                      target_opset={"": 17, "ai.onnx.ml": 3})
        with open(onnx_path, "wb") as fh:
            fh.write(onx.SerializeToString())
        return True, "skl2onnx"
    except ImportError as exc:
        return False, f"converter not installed ({exc.name})"
    except Exception as exc:  # unsupported estimator (e.g. the custom SVM probability wrapper)
        return False, f"{type(exc).__name__}: {exc}"


def export_artifact(artifact: dict, joblib_path: str, *, onnx: bool = True) -> dict:
    """Write ``.bwmodel.json`` (and ``.onnx`` when possible) next to ``joblib_path``."""
    base = joblib_path[:-len(".joblib")] if joblib_path.endswith(".joblib") else joblib_path
    status = {"bwmodel": None, "onnx": None, "native_model": False, "onnx_reason": ""}
    try:
        from emg_v4_core import LEGACY_PREPROCESSING_VERSION
        model = artifact["model"]
        class_names = [str(c) for c in artifact.get("class_names", artifact.get("classes", []))]
        if not class_names and hasattr(model, "classes_"):
            class_names = [str(c) for c in model.classes_]
        meta = {
            "format": BWMODEL_FORMAT,
            "class_names": class_names,
            "proba_class_index": _class_index_map(model, class_names),
            "model_classes": [str(c) for c in getattr(model, "classes_", [])],
            "has_predict_proba": bool(hasattr(model, "predict_proba")),
            "window_samples": int(max(8, artifact.get("window_samples", 100))),
            "stride_samples": int(max(1, artifact.get("stride_samples", artifact.get("window_samples", 100)))),
            "input_channels": int(artifact.get("input_channels") or 0),
            "sample_rate": float(artifact.get("sample_rate", 500)),
            "preprocessing_version": artifact.get("preprocessing_version", LEGACY_PREPROCESSING_VERSION),
            "feature_count": int(getattr(model, "n_features_in_", 0) or 0),
            "input_kind": artifact.get("input_kind", "features"),
            "model_type": artifact.get("model_type", type(model).__name__),
            "model_name": artifact.get("model_name", type(model).__name__),
            "source_joblib": os.path.basename(joblib_path),
        }
        forest = _forest_payload(model) if meta["input_kind"] == "features" else None
        meta["model"] = forest
        status["native_model"] = forest is not None
        if onnx:
            onnx_path = base + ".onnx"
            ok, reason = export_onnx(artifact, onnx_path)
            status["onnx"] = onnx_path if ok else None
            status["onnx_reason"] = reason
            meta["onnx_file"] = os.path.basename(onnx_path) if ok else None
        json_path = base + ".bwmodel.json"
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, separators=(",", ":"))
        status["bwmodel"] = json_path
    except Exception as exc:
        LOG.warning("Model export for the Rust mouse program failed: %s", exc)
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def main(argv: list[str]) -> int:
    import joblib
    if not argv:
        print(__doc__)
        return 2
    code = 0
    for path in argv:
        status = export_artifact(joblib.load(path), path)
        print(f"{path}:")
        print(f"  bwmodel: {status.get('bwmodel')}  (native Rust model: {status['native_model']})")
        print(f"  onnx:    {status.get('onnx') or 'not written - ' + status.get('onnx_reason', '')}")
        if status.get("error"):
            print(f"  error:   {status['error']}")
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
