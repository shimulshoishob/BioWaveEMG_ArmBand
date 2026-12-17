"""Parity gate: Rust `biowave_core.extract_231_features` vs `rf_features.extract_window_features_legacy`.

The Rust extension is optional. When it is not installed these tests are skipped,
so the rest of the suite (and the apps) keep working on pure Python.

Tolerance: continuous features must satisfy ``np.isclose(rust, py, rtol=1e-5, atol=1e-5)``
(an absolute-only 1e-5 bound is meaningless for IEMG values around 5e4 in float32).
Integer features (ZC, SSC, WAMP) and the discrete frequency picks (median/peak Hz)
must match exactly.
"""
import unittest

import numpy as np

from rf_features import extract_window_features_legacy, feature_names

try:
    import biowave_core
except ImportError:  # pragma: no cover - exercised only without the Rust build
    biowave_core = None

RTOL = 1e-5
ATOL = 1e-5
SAMPLE_RATE = 500.0
EXACT_PER_CHANNEL = {5: "zc", 6: "ssc", 7: "wamp", 9: "median_hz", 10: "peak_hz"}


def _windows(seed=1234, count=600):
    """Random, ADC-like, sinusoidal and edge-case windows shaped (samples, channels)."""
    rng = np.random.default_rng(seed)
    lengths = [8, 9, 50, 100, 125, 128, 129, 150, 200, 250, 256, 300, 500]
    channels = [1, 2, 3, 4, 8, 11]
    for i in range(count):
        n = int(rng.choice(lengths)); ch = int(rng.choice(channels))
        if n < ch:
            continue
        kind = i % 5
        if kind == 0:      # 12-bit ADC counts around mid-rail (integers: threshold ties are common)
            w = rng.normal(2048, 200, (n, ch)).round()
        elif kind == 1:    # zero-mean float noise
            w = rng.normal(0, 50, (n, ch))
        elif kind == 2:    # EMG-like tones + noise
            t = np.arange(n) / SAMPLE_RATE
            w = np.stack([1000 * np.sin(2 * np.pi * (30 + 20 * c) * t) + rng.normal(0, 30, n) + 2048
                          for c in range(ch)], axis=1).round()
        elif kind == 3:    # full-scale uniform ADC
            w = rng.integers(0, 4096, (n, ch)).astype(np.float64)
        else:              # 8 EMG + 3 IMU (roll/pitch/yaw degrees) -> the 231-D contract
            n = max(n, 11); ch = 11
            emg = rng.normal(2048, 150, (n, 8)).round()
            imu = np.cumsum(rng.normal(0, 0.5, (n, 3)), axis=0) + rng.uniform(-90, 90, 3)
            w = np.hstack([emg, imu])
        yield np.ascontiguousarray(w, dtype=np.float32)


def _assert_parity(test, window):
    py = extract_window_features_legacy(window, sample_rate=SAMPLE_RATE)
    rs = biowave_core.extract_231_features(window, SAMPLE_RATE)
    test.assertEqual(rs.dtype, np.float32)
    test.assertEqual(rs.shape, py.shape)
    n_ch = window.shape[1]
    for k, name in EXACT_PER_CHANNEL.items():
        idx = np.arange(n_ch) * 15 + k
        np.testing.assert_array_equal(rs[idx], py[idx], err_msg=f"{name} differs for shape {window.shape}")
    close = np.isclose(rs, py, rtol=RTOL, atol=ATOL)
    if not close.all():
        names = feature_names(n_ch)
        bad = [(names[i], float(py[i]), float(rs[i])) for i in np.flatnonzero(~close)[:10]]
        test.fail(f"shape {window.shape}: features outside rtol={RTOL}, atol={ATOL}: {bad}")


@unittest.skipIf(biowave_core is None, "biowave_core (Rust extension) is not installed")
class RustFeatureParityTests(unittest.TestCase):
    def test_feature_count_contract(self):
        self.assertEqual(biowave_core.feature_count(11), 231)
        for n in range(1, 13):
            self.assertEqual(biowave_core.feature_count(n), len(feature_names(n)))

    def test_versions_match_python(self):
        from rf_features import FEATURE_EXTRACTOR_VERSION, FEATURE_SCHEMA_VERSION
        self.assertEqual(biowave_core.FEATURE_EXTRACTOR_VERSION, FEATURE_EXTRACTOR_VERSION)
        self.assertEqual(biowave_core.FEATURE_SCHEMA_VERSION, FEATURE_SCHEMA_VERSION)

    def test_231_contract_for_8_emg_plus_3_imu(self):
        rng = np.random.default_rng(7)
        window = np.hstack([rng.normal(2048, 150, (100, 8)).round(),
                            rng.uniform(-180, 180, (100, 3))]).astype(np.float32)
        out = biowave_core.extract_231_features(window, SAMPLE_RATE)
        self.assertEqual(out.shape, (231,))
        _assert_parity(self, window)

    def test_random_and_synthetic_windows(self):
        checked = 0
        for window in _windows():
            with self.subTest(shape=window.shape, index=checked):
                _assert_parity(self, window)
            checked += 1
        self.assertGreater(checked, 500)

    def test_edge_cases(self):
        cases = {
            "constant": np.full((100, 4), 2048, np.float32),
            "one_dead_channel": np.column_stack([np.random.default_rng(0).normal(0, 40, (100, 3)),
                                                 np.zeros(100)]).astype(np.float32),
            "single_channel": np.random.default_rng(1).normal(0, 40, (100, 1)).astype(np.float32),
            "too_short_for_fft": np.random.default_rng(2).normal(0, 40, (7, 3)).astype(np.float32),
            "two_samples": np.array([[0, 20, 5], [30, -10, 5]], np.float32),
            "single_sample": np.array([[5.0]], np.float32),
            "saturated": np.where(np.random.default_rng(3).random((100, 8)) > .5, 4095, 0).astype(np.float32),
        }
        for name, window in cases.items():
            with self.subTest(case=name):
                if window.shape[0] < window.shape[1]:
                    continue  # the Python reference would transpose; the wrapper handles that in Phase 2
                with np.errstate(all="ignore"):
                    _assert_parity(self, window)

    def test_other_sample_rates(self):
        rng = np.random.default_rng(11)
        for rate in (250.0, 1000.0, 2000.0):
            window = rng.normal(2048, 150, (200, 8)).round().astype(np.float32)
            with self.subTest(rate=rate):
                py = extract_window_features_legacy(window, sample_rate=rate)
                rs = biowave_core.extract_231_features(window, rate)
                np.testing.assert_allclose(rs, py, rtol=RTOL, atol=ATOL)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            biowave_core.extract_231_features(np.zeros((10, 0), np.float32))
        with self.assertRaises(ValueError):
            biowave_core.extract_231_features(np.zeros((10, 3), np.float32), 0.0)
        with self.assertRaises(ValueError):  # not C-contiguous
            biowave_core.extract_231_features(np.zeros((3, 10), np.float32).T)
        with self.assertRaises(TypeError):   # float64 must be converted by the caller
            biowave_core.extract_231_features(np.zeros((10, 3), np.float64))


if __name__ == "__main__":
    unittest.main()
