"""Parity gate for Phase 2: Rust filters/calibration vs the Python reference in emg_v4_core.

* The Rust preprocessor must be bit-identical to the Python loop, including the float64
  filter state after every chunk (streaming in any chunk size == one pass).
* The Rust calibration must give identical statistics, verdicts and reason strings.
* The wiring in emg_v4_core / rf_features must fall back to Python cleanly.

Skipped when the optional `biowave_core` extension is not installed.
"""
import unittest

import numpy as np

import emg_v4_core
import rf_features
from emg_v4_core import CalibrationProfile, PreprocessingConfig, RealTimePreprocessor, compute_calibration

try:
    import biowave_core
except ImportError:  # pragma: no cover
    biowave_core = None

# The wiring tests need the backend switched on (BIOWAVE_DISABLE_RUST unset).
WIRED = biowave_core is not None and emg_v4_core.DSP_BACKEND == "rust" and rf_features.FEATURE_BACKEND == "rust"
SKIP_REASON = "biowave_core is not installed or BIOWAVE_DISABLE_RUST is set"

STATE_ATTRS = (("hp_x", "_hp_x"), ("hp_y", "_hp_y"), ("lp_y", "_lp_y"), ("z1", "_z1"), ("z2", "_z2"))


def _python_preprocessor(channels, config, profile):
    """A RealTimePreprocessor pinned to the pure-Python path."""
    p = RealTimePreprocessor(channels, config, profile)
    p._native = None
    return p


def _python_calibration(rest, flex, **kw):
    saved, emg_v4_core._native = emg_v4_core._native, None
    try:
        return compute_calibration(rest, flex, **kw)
    finally:
        emg_v4_core._native = saved


def _capture(rng, n, nc, rest_sd, flex_sd):
    rest = rng.normal(2048, rest_sd, (n, nc)).round().astype(np.float32)
    flex = rng.normal(2048, flex_sd, (n, nc)).round().astype(np.float32)
    return rest, flex


@unittest.skipUnless(WIRED, SKIP_REASON)
class RustPreprocessorParityTests(unittest.TestCase):
    def test_backend_selected(self):
        self.assertEqual(emg_v4_core.DSP_BACKEND, "rust")
        rest, flex = _capture(np.random.default_rng(0), 300, 4, 5, 80)
        p = RealTimePreprocessor(4, PreprocessingConfig(), compute_calibration(rest, flex))
        self.assertEqual(p.backend, "rust")

    def test_coefficients_identical(self):
        for cfg in (PreprocessingConfig(), PreprocessingConfig(sample_rate=1000, highpass_hz=10, lowpass_hz=450,
                                                               notch_hz=60, notch_q=25)):
            py = _python_preprocessor(1, cfg, None)
            rs = biowave_core.Preprocessor(1, sample_rate=cfg.sample_rate, highpass_hz=cfg.highpass_hz,
                                           lowpass_hz=cfg.lowpass_hz, notch_hz=cfg.notch_hz, notch_q=cfg.notch_q)
            c = rs.coefficients()
            for key in ("hp_a", "lp_a", "b0", "b1", "b2", "a1", "a2"):
                self.assertEqual(c[key], getattr(py, f"_{key}"), key)

    def test_streaming_chunks_bit_identical_with_state(self):
        rng = np.random.default_rng(42)
        for trial in range(40):
            nc = int(rng.choice([1, 3, 8])); n = int(rng.integers(300, 1500))
            rest, flex = _capture(rng, n, nc, rng.uniform(1, 40), rng.uniform(50, 400))
            profile = compute_calibration(rest, flex)
            for norm in ("activation_rms", "none"):
                cfg = PreprocessingConfig(normalization=norm)
                py = _python_preprocessor(nc, cfg, profile)
                rs = RealTimePreprocessor(nc, cfg, profile)
                self.assertEqual(rs.backend, "rust")
                x = rng.normal(2048, 250, (n, nc)).round().astype(np.float32)
                i = 0
                while i < n:
                    k = int(rng.integers(1, 64)); chunk = x[i:i + k]; i += k
                    with self.subTest(trial=trial, norm=norm, row=i):
                        np.testing.assert_array_equal(rs.process(chunk), py.process(chunk))
                        state = rs._native.get_state()
                        for key, attr in STATE_ATTRS:
                            np.testing.assert_array_equal(state[key], getattr(py, attr))

    def test_chunked_equals_single_pass(self):
        rng = np.random.default_rng(5)
        rest, flex = _capture(rng, 400, 8, 10, 200)
        profile = compute_calibration(rest, flex)
        x = rng.normal(2048, 250, (2000, 8)).astype(np.float32)
        whole = RealTimePreprocessor(8, PreprocessingConfig(), profile).process(x)
        streamed = RealTimePreprocessor(8, PreprocessingConfig(), profile)
        parts = [streamed.process(x[i:i + 25]) for i in range(0, 2000, 25)]
        np.testing.assert_array_equal(np.vstack(parts), whole)

    def test_non_contiguous_batch(self):
        rng = np.random.default_rng(6)
        rest, flex = _capture(rng, 400, 8, 10, 200)
        profile = compute_calibration(rest, flex)
        wide = rng.normal(2048, 250, (300, 11)).astype(np.float32)
        py = _python_preprocessor(8, PreprocessingConfig(), profile)
        rs = RealTimePreprocessor(8, PreprocessingConfig(), profile)
        np.testing.assert_array_equal(rs.process(wide[:, :8]), py.process(wide[:, :8]))

    def test_rejects_nan_and_keeps_state(self):
        rng = np.random.default_rng(7)
        rest, flex = _capture(rng, 300, 2, 5, 80)
        rs = RealTimePreprocessor(2, PreprocessingConfig(), compute_calibration(rest, flex))
        rs.process(np.full((10, 2), 2048, np.float32))
        before = rs._native.get_state()
        with self.assertRaises(ValueError):
            rs.process(np.array([[1.0, np.nan]], np.float32))
        with self.assertRaises(ValueError):
            rs.process(np.zeros((3, 5), np.float32))
        after = rs._native.get_state()
        for key, _ in STATE_ATTRS:
            np.testing.assert_array_equal(after[key], before[key])

    def test_float64_placeholder_profile_uses_python_path(self):
        # compute_calibration's "insufficient samples" profile has a float64 scale.
        profile = compute_calibration(np.zeros((10, 2), np.float32), np.zeros((10, 2), np.float32))
        self.assertEqual(np.asarray(profile.activation_scale).dtype, np.float64)
        rs = RealTimePreprocessor(2, PreprocessingConfig(), profile)
        py = _python_preprocessor(2, PreprocessingConfig(), profile)
        x = np.random.default_rng(8).normal(0, 100, (50, 2)).astype(np.float32)
        np.testing.assert_array_equal(rs.process(x[:20]), py.process(x[:20]))
        self.assertEqual(rs.backend, "python")
        np.testing.assert_array_equal(rs.process(x[20:]), py.process(x[20:]))

    def test_state_round_trip(self):
        rs = biowave_core.Preprocessor(3)
        x = np.random.default_rng(9).normal(0, 100, (40, 3)).astype(np.float32)
        z, one = np.zeros(3, np.float32), np.ones(3, np.float32)
        rs.process(x[:20], z, one)
        saved = rs.get_state()
        expected = rs.process(x[20:], z, one)
        rs.reset(); rs.set_state(saved)
        np.testing.assert_array_equal(rs.process(x[20:], z, one), expected)


@unittest.skipUnless(WIRED, SKIP_REASON)
class RustCalibrationParityTests(unittest.TestCase):
    FIELDS = ("rest_baseline", "rest_std", "rest_rms", "flex_rms", "flex_peak", "activation_scale")

    def assert_same(self, a: CalibrationProfile, b: CalibrationProfile):
        for name in self.FIELDS:
            x, y = getattr(a, name), getattr(b, name)
            self.assertEqual(np.asarray(x).dtype, np.asarray(y).dtype, name)
            np.testing.assert_array_equal(x, y, err_msg=name)
        self.assertEqual(a.quality, b.quality)
        self.assertEqual(a.reasons, b.reasons)
        self.assertEqual(a.valid, b.valid)
        self.assertEqual(a.normalization, b.normalization)

    def test_random_captures(self):
        rng = np.random.default_rng(11)
        for trial in range(150):
            nc = int(rng.choice([1, 2, 4, 8])); n = int(rng.choice([250, 251, 400, 999, 1000]))
            rest, flex = _capture(rng, n, nc, rng.uniform(0.2, 120), rng.uniform(0.2, 400))
            with self.subTest(trial=trial):
                self.assert_same(compute_calibration(rest, flex), _python_calibration(rest, flex))

    def test_every_verdict(self):
        rng = np.random.default_rng(12)
        n = 500
        good = rng.normal(2048, 5, n), rng.normal(2048, 200, n)
        cases = {
            "GOOD": good,
            "DEAD": (np.full(n, 1000.0), np.full(n, 1000.0)),
            "NOISY": (rng.normal(2048, 150, n), rng.normal(2048, 400, n)),
            "WEAK": (rng.normal(2048, 10, n), rng.normal(2048, 10, n)),
            "SATURATED": (good[0], np.where(np.arange(n) == 3, 65535, good[1])),
            "INVALID": (np.where(np.arange(n) == 9, np.nan, good[0]), good[1]),
        }
        rest = np.column_stack([c[0] for c in cases.values()]).astype(np.float32)
        flex = np.column_stack([c[1] for c in cases.values()]).astype(np.float32)
        with np.errstate(invalid="ignore"):
            rs, py = compute_calibration(rest, flex), _python_calibration(rest, flex)
        self.assertEqual(rs.quality, list(cases))
        self.assertEqual(rs.quality, py.quality)
        self.assertEqual(rs.reasons, py.reasons)
        for name in self.FIELDS:  # NaN in the INVALID column must match too
            np.testing.assert_array_equal(getattr(rs, name), getattr(py, name), err_msg=name)

    def test_custom_limits(self):
        rng = np.random.default_rng(13)
        rest, flex = _capture(rng, 400, 4, 20, 60)
        for kw in ({"saturation_limit": None}, {"rest_noise_limit": 10.0}, {"min_activation_ratio": 3.0},
                   {"dead_std": 50.0}, {"min_samples": 100}):
            with self.subTest(**kw):
                self.assert_same(compute_calibration(rest, flex, **kw), _python_calibration(rest, flex, **kw))

    def test_insufficient_and_shape_errors_unchanged(self):
        short = np.zeros((10, 2), np.float32)
        self.assert_same(compute_calibration(short, short), _python_calibration(short, short))
        with self.assertRaises(ValueError):
            compute_calibration(np.zeros((300, 2), np.float32), np.zeros((300, 3), np.float32))


@unittest.skipUnless(WIRED, SKIP_REASON)
class FeatureDispatchTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(21)

    def check(self, window):
        got = rf_features.extract_window_features(window, sample_rate=500)
        ref = rf_features.extract_window_features_legacy(window, sample_rate=500)
        self.assertEqual(got.shape, ref.shape)
        idx = np.arange(np.asarray(ref).size)
        n_ch = rf_features._ensure_window_shape(window).shape[1]
        exact = idx < 15 * n_ch
        exact &= np.isin(idx % 15, [5, 6, 7, 9, 10])
        np.testing.assert_array_equal(got[exact], ref[exact])
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

    def test_backend_selected(self):
        self.assertEqual(rf_features.FEATURE_BACKEND, "rust")
        self.assertIs(rf_features.extract_window_features, rf_features.extract_window_features_native)

    def test_layouts(self):
        wide = self.rng.normal(2048, 200, (250, 14)).round().astype(np.float32)
        cases = {
            "c_contiguous": np.ascontiguousarray(wide[:, :11]),
            "column_slice": wide[:, :11],
            "single_column_slice": wide[:, 3:4],
            "row_slice": wide[50:150, :8],
            "transposed_input": np.ascontiguousarray(wide[:100, :8].T),
            "float64_input": wide[:, :8].astype(np.float64),
            "list_input": wide[:20, :3].tolist(),
        }
        for name, window in cases.items():
            with self.subTest(case=name):
                self.check(window)

    def test_nan_window_falls_back_to_python(self):
        w = self.rng.normal(2048, 200, (100, 4)).astype(np.float32)
        w[10, 2] = np.nan
        with np.errstate(all="ignore"):
            got = rf_features.extract_window_features(w)
            ref = rf_features.extract_window_features_legacy(w)
        np.testing.assert_array_equal(got, ref)


if __name__ == "__main__":
    unittest.main()
