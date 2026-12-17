"""mouse_controller.py against firmware 2.x (BWIM v2 over Wi-Fi and USB) and the exported model files.

* protocol: HELLO / INFO replies with the sampling-rate field, signed commands from one socket;
* receivers: v2 packets over UDP (Rust and Python receive paths) and COBS frames over USB, with
  lost packets as Valid=0 rows;
* models: the same predictions from .joblib, .bwmodel.json (Rust forest) and .onnx;
* end to end: the app connects to a fake armband over Wi-Fi, calibrates, and turns UP and
  fist_close gestures into mouse actions with an 8-channel model on the 8 EMG + 3 IMU stream.
"""
import os
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

import joblib
import model_export
import model_runtime
import mouse_controller as mc
from emg_v4_core import BWIM_V2_HEADER, FRAME_DTYPE_V2
from rf_features import extract_window_features
from test_control_protocol import KEY, FakeDevice
from test_emg_v4_core import make_v2_packet
from test_wired_transport import FakeFirmware

QAPP = QApplication.instance() or QApplication([])
HAS_RUST_FOREST = model_runtime._rust is not None and hasattr(model_runtime._rust, "ForestModel")


def free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]; s.close()
    return port


def pump(seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        QAPP.processEvents(); time.sleep(0.005)


# ------------------------------------------------------------------------------------ synthetic EMG
GESTURE_CHANNEL = {"rest": None, "up": 0, "fist_close": 3}


def emg_block(rng, n, gesture):
    x = 2048.0 + rng.normal(0, 3, size=(n, 8))
    if gesture == "FLEX":
        x += rng.normal(0, 60, size=(n, 8))
    elif GESTURE_CHANNEL.get(gesture) is not None:
        ch = GESTURE_CHANNEL[gesture]
        x[:, ch] += rng.normal(0, 150, size=n); x[:, (ch + 1) % 8] += rng.normal(0, 60, size=n)
    return np.clip(np.round(x), 0, 4095)


def train_artifacts(folder, rng, kinds=("random_forest", "logistic_regression")):
    """Train small models on 8 EMG channels, saved like main.py's training dialog (+ export)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    names = ["fist_close", "rest", "up"]
    X, y = [], []
    for k, g in enumerate(names):
        for _ in range(120):
            X.append(extract_window_features((emg_block(rng, 100, g) - 2048.0).astype(np.float32), 500)); y.append(k)
    X, y = np.vstack(X), np.asarray(y)
    paths = {}
    for kind in kinds:
        model = (RandomForestClassifier(n_estimators=40, random_state=0, n_jobs=1) if kind == "random_forest"
                 else make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)))
        model.fit(X, y)
        artifact = {"model": model, "class_names": names, "sample_rate": 500, "window_samples": 100,
                    "stride_samples": 25, "input_channels": 8, "model_type": kind, "model_name": kind,
                    "input_kind": "features"}
        os.makedirs(os.path.join(folder, kind), exist_ok=True)
        path = os.path.join(folder, kind, f"{kind}_model.joblib")
        joblib.dump(artifact, path)
        model_export.export_artifact(artifact, path)
        paths[kind] = path
    return paths, X


class ProtocolTests(unittest.TestCase):
    def test_firmware_2_replies_are_parsed(self):
        dev = mc.ControlProtocol.parse_device_info("HELLO|abc|BioWave-EMG|STA|192.168.1.7|1|0|emg-imu-2.0.0|500", "192.168.1.7")
        self.assertEqual((dev.firmware, dev.sample_rate_hz, dev.imu_ready), ("emg-imu-2.0.0", 500.0, True))
        old = mc.ControlProtocol.parse_device_info("HELLO|abc|BioWave-EMG|STA|192.168.1.7|1|0|emg-imu-1.4", "192.168.1.7")
        self.assertIsNone(old.sample_rate_hz)
        info = mc.WiFiSerialProvisionProtocol.parse_info("INFO|abc|BioWave-EMG|1|1|emg-imu-2.0.0|500", "COM3")
        self.assertEqual((info.firmware, info.sample_rate_hz, info.wifi_saved), ("emg-imu-2.0.0", 500.0, True))

    def test_signed_command_uses_one_socket_and_retries(self):
        # The fake device (like the firmware) only accepts a command from the (ip, port) that got the challenge.
        dev = FakeDevice(drop_challenges=1); dev.start()
        with mock.patch.object(mc, "WIFI_CONTROL_PORT", dev.port):
            try:
                result = mc.ControlProtocol.authenticated_command("127.0.0.1", KEY, "PING", timeout=0.15,
                                                                   backoff=(0.01, 0.01, 0.01))
            finally:
                dev.running = False; dev.join(1)
        self.assertEqual(result, ["PONG"])

    def test_placeholder_key_is_refused_without_network(self):
        with self.assertRaises(RuntimeError):
            mc.ControlProtocol.ping("127.0.0.1", mc.PLACEHOLDER_DEVICE_ACCESS_KEY)


class ReceiverTests(unittest.TestCase):
    def _wifi(self, native):
        port = free_udp_port()
        got = []
        with mock.patch.object(mc, "NATIVE_INGEST", native):
            worker = mc.WirelessStreamWorker(port)
            worker.batch_received.connect(got.append, Qt.DirectConnection)
            worker.start(); time.sleep(0.3)
            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            for seq in [0, 1, 2, 4, 3, 5, 8, 9, 10]:              # 3/4 swapped, 6-7 lost
                tx.sendto(make_v2_packet(sequence=seq, first_frame=5 * seq), ("127.0.0.1", port))
                time.sleep(0.003)
            time.sleep(0.4)
            worker.stop()
        ids = np.concatenate([p["frame_ids"] for p in got])
        valid = np.concatenate([p["valid"] for p in got])
        self.assertTrue(np.array_equal(ids, np.arange(55)))
        self.assertTrue(np.array_equal(np.flatnonzero(valid == 0), np.arange(30, 40)))
        self.assertEqual(got[0]["batch"].shape[1], 11)
        self.assertEqual(worker.stats.packets_missing, 2)

    def test_wifi_v2_python_receiver(self):
        self._wifi(None)

    @unittest.skipUnless(mc.NATIVE_INGEST is not None, "Rust extension not installed")
    def test_wifi_v2_rust_receiver(self):
        self._wifi(mc.NATIVE_INGEST)

    def test_usb_binary_stream(self):
        fw = FakeFirmware(n_packets=30, drop={7}); fw.start()
        got = []
        worker = mc.SerialWorker(f"socket://127.0.0.1:{fw.port}", mc.DEFAULT_BAUD_RATE, 11, binary=True)
        worker.batch_received.connect(got.append, Qt.DirectConnection)
        worker.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and sum(len(p["batch"]) for p in got) < 150:
            time.sleep(0.02)
        worker.stop(); fw.join(3)
        self.assertEqual(fw.commands[:2], ["INFO", "USBSTART"])
        self.assertEqual(fw.commands[-1], "USBSTOP")
        valid = np.concatenate([p["valid"] for p in got])
        self.assertEqual(len(valid), 150)
        self.assertTrue(np.array_equal(np.flatnonzero(valid == 0), np.arange(35, 40)))   # packet 7 lost


class ModelRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.paths, cls.X = train_artifacts(cls.tmp.name, np.random.default_rng(0))
        rng = np.random.default_rng(1)
        cls.windows = [(emg_block(rng, 100, g) - 2048.0).astype(np.float32) for g in ("rest", "up", "fist_close") * 4]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _all(self, model):
        return [model.predict(w) for w in self.windows]

    def test_forest_joblib_bwmodel_and_onnx_agree(self):
        path = self.paths["random_forest"]
        base = path[:-len(".joblib")]
        sk = model_runtime.load_model_file(path, prefer_rust=False)
        self.assertEqual(sk.engine, "scikit-learn")
        reference = self._all(sk)
        if HAS_RUST_FOREST:
            for p in (path, base + ".bwmodel.json"):
                rust = model_runtime.load_model_file(p)
                self.assertEqual(rust.engine, "Rust forest")
                for (l1, c1, m1), (l2, c2, m2) in zip(reference, self._all(rust)):
                    self.assertEqual(l1, l2); self.assertAlmostEqual(c1, c2, delta=1e-12); self.assertAlmostEqual(m1, m2, delta=1e-12)
        if os.path.exists(base + ".onnx"):
            onnx = model_runtime.load_model_file(base + ".onnx")
            self.assertEqual(onnx.engine, "ONNX Runtime")
            for (l1, c1, _), (l2, c2, _) in zip(reference, self._all(onnx)):
                self.assertEqual(l1, l2); self.assertAlmostEqual(c1, c2, delta=1e-5)

    def test_pipeline_joblib_and_onnx_agree(self):
        path = self.paths["logistic_regression"]
        sk = model_runtime.load_model_file(path)
        self.assertEqual(sk.engine, "scikit-learn")
        self.assertEqual([p[0] for p in self._all(sk)], ["rest", "up", "fist_close"] * 4)
        onnx_path = path[:-len(".joblib")] + ".onnx"
        if os.path.exists(onnx_path):
            for (l1, c1, _), (l2, c2, _) in zip(self._all(sk), self._all(model_runtime.load_model_file(onnx_path))):
                self.assertEqual(l1, l2); self.assertAlmostEqual(c1, c2, delta=1e-4)
        # an exported .bwmodel.json without trees runs the exact .joblib next to it
        via_meta = model_runtime.load_model_file(path[:-len(".joblib")] + ".bwmodel.json")
        self.assertEqual(via_meta.engine, "scikit-learn")

    def test_compatibility_with_the_armband_stream(self):
        m = model_runtime.load_model_file(self.paths["random_forest"])
        errors, warnings = model_runtime.check_compatibility(m, acquisition_channels=11, emg_channels=8)
        self.assertEqual(errors, [])                                   # 8 EMG model on 8 EMG + 3 IMU: fine
        errors, _ = model_runtime.check_compatibility(m, acquisition_channels=4, emg_channels=4)
        self.assertTrue(errors)                                        # 4-channel simulator stream: not enough
        errors, _ = model_runtime.check_compatibility(m, acquisition_channels=11, emg_channels=8, acquisition_rate=250)
        self.assertTrue(errors)

    def test_inference_worker_api(self):
        sk = joblib.load(self.paths["random_forest"])
        worker = mc.InferenceWorker(500)
        out = []
        worker.prediction_ready.connect(lambda *a: (out.append(a), setattr(worker, "_running", False)))
        worker.load_model(sk["model"], sk["class_names"], 500)
        worker.submit_window(self.windows[1])
        worker.run()
        self.assertEqual(out[0][0], "up")


class FakeArmband(threading.Thread):
    """Streams BWIM v2 at 500 Hz (5 frames per packet) to 127.0.0.1:port; ``gesture`` can change live."""
    def __init__(self, port, seed=3):
        super().__init__(daemon=True)
        self.port, self.gesture, self.running, self.rng = port, "rest", True, np.random.default_rng(seed)

    def run(self):
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        start, seq = time.monotonic(), 0
        while self.running:
            f = np.zeros(5, dtype=FRAME_DTYPE_V2)
            f["frame_id"] = np.arange(5 * seq, 5 * seq + 5)
            f["frame_ts"] = 2000 * f["frame_id"].astype(np.uint64)
            f["emg"] = emg_block(self.rng, 5, self.gesture)
            f["imu"] = self.rng.normal(0, 0.2, size=(5, 3))
            header = BWIM_V2_HEADER.pack(b"BWIM", 2, 5, FRAME_DTYPE_V2.itemsize, seq, 0, 0, 0, 0, 0)
            tx.sendto(header + f.tobytes(), ("127.0.0.1", self.port))
            seq += 1
            time.sleep(max(0.0, start + seq * 0.01 - time.monotonic()))


class AppEndToEndTests(unittest.TestCase):
    def test_wifi_armband_calibrate_and_control(self):
        QMessageBox.critical = staticmethod(lambda *a, **k: self.fail(f"error dialog: {a[1:3]}"))
        QMessageBox.warning = staticmethod(lambda *a, **k: self.fail(f"warning dialog: {a[1:3]}"))
        port = free_udp_port()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(mc, "WIFI_STREAM_PORT", port), \
                mock.patch.object(mc.ControlProtocol, "start_stream", staticmethod(lambda *a, **k: ["STARTED"])), \
                mock.patch.object(mc.ControlProtocol, "stop_stream", staticmethod(lambda *a, **k: ["STOPPED"])), \
                mock.patch.object(mc.ControlProtocol, "ping", staticmethod(lambda *a, **k: ["PONG"])):
            paths, _ = train_artifacts(tmp, np.random.default_rng(0), kinds=("random_forest",))
            win = mc.MouseControllerApp()
            actions = []
            win.execute_mouse_action = actions.append                 # never move the real cursor in a test
            armband = FakeArmband(port); armband.start()
            try:
                self.assertTrue(win.load_model_path(paths["random_forest"]))
                win.txt_access_key.setText(KEY)
                device = mc.DeviceInfo("127.0.0.1", "id", "BioWave-EMG", "STA", "127.0.0.1", True, True, "emg-imu-2.0.0", 500.0)
                win.combo_devices.addItem(device.summary, device)
                win.combo_devices.setCurrentIndex(win.combo_devices.count() - 1)
                win.connect_wireless()
                self.assertTrue(win.is_connected)
                self.assertEqual(win.num_channels, 11)
                self.assertTrue(win.model_compatible, win.model_compatibility_message)
                self.assertTrue(win.btn_calibrate.isEnabled())

                # REST 3 s, then FLEX 3 s (the calibration timer drives the phases)
                win.start_calibration_sequence()
                pump(3.0)
                armband.gesture = "FLEX"
                pump(5.0, until=lambda: win.is_calibrated)
                armband.gesture = "rest"
                self.assertTrue(win.is_calibrated, win.lbl_cal_status.text())
                self.assertEqual(win.calibrated_channels, 8)

                win.btn_mouse_toggle.setChecked(True)
                self.assertTrue(win.mouse_control_active)
                pump(1.0)
                self.assertEqual(actions, [])                          # rest never acts
                armband.gesture = "up"
                pump(1.5)
                armband.gesture = "rest"
                pump(0.6)
                armband.gesture = "fist_close"
                pump(1.5)
                armband.gesture = "rest"
                pump(0.3)
                self.assertGreaterEqual(actions.count("Move Up"), 3, actions)
                self.assertIn("Left Click", actions)
                self.assertEqual(set(actions), {"Move Up", "Left Click"})
                self.assertEqual(win.last_signal_quality.state, "GOOD")
                self.assertEqual(win.serial_worker.stats.packets_missing, 0)
            finally:
                armband.running = False
                win.close()
                armband.join(1)


if __name__ == "__main__":
    unittest.main()
