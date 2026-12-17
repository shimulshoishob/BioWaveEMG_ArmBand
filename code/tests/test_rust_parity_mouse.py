"""Parity gate for Phase 4: the Rust mouse program's logic vs the Python mouse app.

* model_export writes a .bwmodel.json whose native forest gives the same predict_proba as
  scikit-learn (RandomForest and ExtraTrees, integer and string classes).
* Label / confidence / margin match mouse_controller.InferenceWorker (run for real).
* DecisionEngine, SampleRing, the legacy baseline tracker and signal quality match
  emg_v4_core / realtime_pipeline / MouseControllerApp exactly.

Skipped when the optional `biowave_core` extension is not installed.
"""
import os
import tempfile
import types
import unittest

import numpy as np

import emg_v4_core
import model_export
from emg_v4_core import CalibrationProfile, GestureDecisionEngine, assess_signal_quality
from realtime_pipeline import SampleRingBuffer
from rf_features import extract_window_features_legacy

try:
    import biowave_core
except ImportError:  # pragma: no cover
    biowave_core = None

HAS_NATIVE = biowave_core is not None and hasattr(biowave_core, "ForestModel")
SKIP = "biowave_core (Phase 4 build) is not installed"


def _dataset(rng, n_windows=240, channels=3, n=100, n_classes=4):
    xs, ys = [], []
    for i in range(n_windows):
        y = i % n_classes
        win = rng.normal(0, 20 + 15 * y, size=(n, channels)).astype(np.float32)
        win[:, y % channels] += rng.normal(0, 30, size=n).astype(np.float32)
        xs.append(extract_window_features_legacy(win))
        ys.append(y)
    return np.vstack(xs).astype(np.float32), np.array(ys)


def _export(artifact, tmp):
    path = os.path.join(tmp, "m_model.joblib")
    status = model_export.export_artifact(artifact, path, onnx=False)
    assert status["bwmodel"], status
    return biowave_core.ForestModel.load(status["bwmodel"])


@unittest.skipUnless(HAS_NATIVE, SKIP)
class ForestParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(7)
        cls.X, cls.y = _dataset(cls.rng)
        cls.names = ["REST", "UP", "DOWN", "LEFT_CLICK"]
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _check(self, model, labels):
        model.fit(self.X, labels)
        native = _export({"model": model, "class_names": self.names, "window_samples": 100,
                          "stride_samples": 25, "input_channels": 3, "preprocessing_version": "v2"}, self.tmp.name)
        self.assertTrue(native.has_forest)
        self.assertEqual(native.class_names, self.names)
        self.assertEqual((native.window_samples, native.stride_samples, native.input_channels), (100, 25, 3))
        expected = model.predict_proba(self.X)
        for i in range(len(self.X)):
            got = native.predict_proba(self.X[i])
            np.testing.assert_allclose(got, expected[i], rtol=0, atol=1e-12)
        # Off-distribution inputs exercise every threshold comparison (x <= t goes left).
        probe = self.X[:50] + self.rng.normal(0, 1e-3, size=self.X[:50].shape).astype(np.float32)
        for row, exp in zip(probe, model.predict_proba(probe)):
            np.testing.assert_allclose(native.predict_proba(row), exp, rtol=0, atol=1e-12)
        return native

    def test_random_forest_integer_classes(self):
        from sklearn.ensemble import RandomForestClassifier
        self._check(RandomForestClassifier(n_estimators=25, random_state=0, n_jobs=1), self.y)

    def test_extra_trees_integer_classes(self):
        from sklearn.ensemble import ExtraTreesClassifier
        self._check(ExtraTreesClassifier(n_estimators=25, random_state=1, n_jobs=1), self.y)

    def test_string_classes(self):
        from sklearn.ensemble import RandomForestClassifier
        labels = np.array(self.names)[self.y]
        self._check(RandomForestClassifier(n_estimators=10, random_state=2, n_jobs=1), labels)

    def test_rejects_wrong_feature_count(self):
        from sklearn.ensemble import RandomForestClassifier
        native = self._check(RandomForestClassifier(n_estimators=3, random_state=3, n_jobs=1), self.y)
        with self.assertRaises(ValueError):
            native.predict_proba(np.zeros(5, dtype=np.float32))

    def test_non_forest_has_no_native_model(self):
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=200).fit(self.X, self.y)
        native = _export({"model": model, "class_names": self.names}, self.tmp.name)
        self.assertFalse(native.has_forest)
        with self.assertRaises(ValueError):
            native.predict_proba(self.X[0])


@unittest.skipUnless(HAS_NATIVE, SKIP)
class InferenceInterpretationTests(unittest.TestCase):
    """Rust label/confidence/margin vs the real mouse_controller.InferenceWorker."""

    def _python(self, model, names, window):
        import mouse_controller
        worker = mouse_controller.InferenceWorker(500)
        out = []

        def got(label, conf, margin, _ms):
            out.append((label, conf, margin))
            worker._running = False

        worker.prediction_ready.connect(got)
        worker.load_model(model, names, 500)
        worker.submit_window(window)
        worker.run()  # synchronous: returns after one prediction
        return out[0]

    def test_matches_inference_worker(self):
        from sklearn.ensemble import RandomForestClassifier
        rng = np.random.default_rng(11)
        X, y = _dataset(rng)
        windows = [rng.normal(0, s, size=(100, 3)).astype(np.float32) for s in (5, 20, 40, 60, 90)]
        cases = [
            (y, ["REST", "UP", "DOWN", "LEFT_CLICK"]),           # int classes -> class_names
            (np.array(["REST", "UP", "DOWN", "LEFT_CLICK"])[y],  # string classes found in names
             ["REST", "UP", "DOWN", "LEFT_CLICK"]),
            (np.array(["a", "b", "c", "d"])[y], ["REST", "UP"]),  # unmapped -> raw argmax rules
            (y, ["REST", "UP"]),                                   # out-of-range indices
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for labels, names in cases:
                model = RandomForestClassifier(n_estimators=15, random_state=4, n_jobs=1).fit(X, labels)
                native = _export({"model": model, "class_names": names}, tmp)
                for win in windows:
                    feats = extract_window_features_legacy(win)
                    exp = self._python(model, names, win)
                    got = native.predict(feats)
                    self.assertEqual(got[0], exp[0], (names, labels[:3]))
                    self.assertAlmostEqual(got[1], exp[1], delta=1e-12)
                    self.assertAlmostEqual(got[2], exp[2], delta=1e-12)


@unittest.skipUnless(HAS_NATIVE, SKIP)
class GatingParityTests(unittest.TestCase):
    def test_decision_engine_random_streams(self):
        rng = np.random.default_rng(3)
        labels = [None, "", "REST", "UNKNOWN", "UP", "DOWN", "LEFT_CLICK"]
        for trial in range(200):
            kw = dict(vote_windows=int(rng.integers(1, 7)), consecutive_required=int(rng.integers(1, 5)),
                      min_confidence=float(rng.uniform(.3, .9)), min_margin=float(rng.uniform(0, .3)),
                      refractory_s=float(rng.uniform(0, 1.5)))
            py, rs = GestureDecisionEngine(**kw), biowave_core.DecisionEngine(**kw)
            now = 0.0
            for _ in range(120):
                # Long runs of one label so the engine reaches ACTIVE/HELD often.
                label = labels[int(rng.integers(len(labels)))] if rng.random() < .3 else "UP"
                conf = None if rng.random() < .05 else float(rng.uniform(.2, 1))
                margin = None if rng.random() < .1 else float(rng.uniform(0, .6))
                good = bool(rng.random() > .05)
                d = py.update(label, conf, margin, good, now=now)
                self.assertEqual(rs.update(label, conf, margin, good), (d.state, d.action_allowed))
                now += float(rng.uniform(0, .4))
                if d.action_allowed and rng.random() < .5:
                    self.assertEqual(rs.trigger_click_once(now), py.trigger_click_once(now))

    def test_vote_tie_goes_to_earliest_label(self):
        py, rs = GestureDecisionEngine(consecutive_required=1), biowave_core.DecisionEngine(consecutive_required=1)
        for label in ["UP", "DOWN", "DOWN", "UP", "LEFT", "LEFT"]:
            d = py.update(label, .9, .5, True)
            self.assertEqual(rs.update(label, .9, .5, True), (d.state, d.action_allowed))

    def test_ring_buffer(self):
        rng = np.random.default_rng(5)
        for _ in range(50):
            ch, cap = int(rng.integers(1, 12)), int(rng.integers(5, 300))
            py, rs = SampleRingBuffer(ch, cap), biowave_core.SampleRing(ch, cap)
            for _ in range(60):
                n = int(rng.integers(0, cap + 40))
                x = rng.normal(size=(n, ch)).astype(np.float32)
                gap = bool(rng.random() < .1)
                self.assertEqual(rs.append(x, gap), py.append(x, discontinuity=gap))
                size = int(rng.integers(1, cap + 1))
                self.assertEqual(rs.has_window(size), py.has_window(size))
                if py.has_window(size):
                    cols = int(rng.integers(1, ch + 1))
                    np.testing.assert_array_equal(rs.latest(size, cols), py.latest(size)[:, :cols])

    def test_legacy_baseline(self):
        import mouse_controller
        rng = np.random.default_rng(9)
        for emg in (1, 4, 8):
            ch = emg + 3
            offsets = rng.normal(0, 20, size=ch).astype(np.float32)
            ns = types.SimpleNamespace(emg_channel_count=emg, baseline_offsets=offsets.copy())
            rs = biowave_core.BaselineTracker(offsets.copy(), emg)
            for _ in range(80):
                batch = rng.normal(0, 60, size=(int(rng.integers(1, 40)), ch)).astype(np.float32)
                batch[:, :emg] += rng.normal(0, 40)
                got = rs.apply(np.ascontiguousarray(batch))
                # .copy(): for one-row batches ascontiguousarray(batch.T) is a view and Python edits it in place.
                exp = mouse_controller.MouseControllerApp.apply_baseline(ns, batch.T.copy()).T
                np.testing.assert_array_equal(got, exp)
                np.testing.assert_array_equal(rs.offsets, ns.baseline_offsets)

    def test_signal_quality(self):
        rng = np.random.default_rng(13)
        verdicts = ["GOOD", "WEAK", "NOISY", "DEAD"]
        for _ in range(300):
            ch = int(rng.integers(1, 9))
            rest_std = rng.uniform(0, 10, size=ch).astype(np.float32)
            rest_std[rng.random(ch) < .2] = 0
            flex = rng.uniform(1, 30, size=ch).astype(np.float32)
            quality = [verdicts[int(i)] if rng.random() < .3 else "GOOD" for i in rng.integers(0, 4, size=ch)]
            prof = CalibrationProfile(np.zeros(ch, np.float32), rest_std, rest_std, flex, flex, flex, quality, True, [])
            win = (rng.normal(0, 1, size=(100, ch)) * rng.choice([0, 1e-5, 5, 100, 300], size=ch)).astype(np.float32)
            if rng.random() < .05:
                win[3, 0] = 70000
            if rng.random() < .03:
                win[5, 0] = np.nan
            exp = assess_signal_quality(win, prof)
            got = biowave_core.assess_signal_quality(win, rest_std, flex, quality)
            self.assertEqual(got, (exp.state, exp.channel_states, exp.reason))
        # Channel-count mismatch is INVALID, as in Python.
        exp = assess_signal_quality(np.ones((10, 2), np.float32), prof)
        got = biowave_core.assess_signal_quality(np.ones((10, 2), np.float32), rest_std, flex, quality)
        if ch != 2:
            self.assertEqual(got, (exp.state, exp.channel_states, exp.reason))


if __name__ == "__main__":
    unittest.main()
