"""
BioWave - Standalone Adaptive Mouse Controller
================================================
A fully self-sufficient companion to the BioWave EMG data-collection app
(main.py). It does NOT import or require main.py - it has its own wired
(USB/serial) and wireless (Wi-Fi) connectivity, its own REST/FLEX calibration
workflow, and its own real-time RF inference pipeline built on top of the
shared, unit-tested core modules (rf_features.py for feature extraction,
emg_v4_core.py for calibration/signal-quality/decision logic, and
realtime_pipeline.py for the sample ring buffer). Point it at a pretrained
model (trained in main.py) and it goes straight from "connect" to
"controlling the mouse" - no graphing, data collection, or training UI.

Device: armband firmware 2.x (EMG_IMU_WIFI_SETUP_V2): BWIM v2 packets (8 EMG + 3 IMU, 500 Hz)
over Wi-Fi (UDP 5000, signed START/PING/STOP on 5001) or USB (USBSTART, COBS + CRC-16 frames);
older BWIM v1 firmware and the CSV simulator still work. Lost packets become gap rows that are
never classified. The receive threads run in Rust when the biowave_core extension is installed.

Models: the *_model.joblib, *_model.bwmodel.json or *_model.onnx written by training (see
features_ml/model_runtime.py): Random Forest / Extra Trees run on the Rust forest, the 1D CNN on
PyTorch or ONNX Runtime, the rest on scikit-learn. A model trained on N EMG channels reads EMG
channels 1..N of the stream; calibration and the signal check cover those channels.

This is the single mouse-controller entry point; it replaces the former
Mouse_wireless_v2.py and Mouse_wireless_standalone_v3.py forks (see git
history / code/LAB_SUITE_CHANGES.md for that evolution).

Requires: PyQt5, numpy, joblib, pyserial, and pyautogui for actually moving
the cursor; onnxruntime only for .onnx models, torch only for 1D CNN .joblib files.
"""

# code/ is split into folders (apps, core_engine, features_ml, recording_study, look); make them importable.
import os as _os, sys as _sys
_CODE_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("look", "recording_study", "features_ml", "core_engine", "apps"):
    if _os.path.join(_CODE_DIR, _sub) not in _sys.path:
        _sys.path.insert(1, _os.path.join(_CODE_DIR, _sub))

import sys
import os
import json
import time
import threading
import socket
import hashlib
import hmac
import logging
from dataclasses import dataclass
from collections import deque
from typing import Optional
from urllib.parse import quote

import numpy as np
import serial
import serial.tools.list_ports

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QMessageBox, QFileDialog, QFrame,
    QGroupBox, QSpinBox, QDoubleSpinBox, QScrollArea, QTabWidget, QDialog,
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt5.QtGui import QFont

# Cross-platform theme (fonts/colors adapt automatically on Windows/macOS/Linux;
# apply_dark_title_bar() is a no-op on non-Windows platforms).
from app_theme import app_stylesheet, apply_dark_title_bar, configure_high_dpi, THEME_COLORS

# biowave_lab_suite merges performance_logger.py, performance_analysis.py,
# publication_figures.py, experiment_manager.py, data_tools_ui.py,
# controller_adapters.py, async_csv.py, and iso_9241_9_task.py into one tool.
from biowave_lab_suite import PerformanceLogger, PerformanceTarget, AnalysisSuiteWindow
from emg_v4_core import (
    EMG_CHANNELS, FRAME_DTYPE_V1, IMU_CHANNELS, LEGACY_PREPROCESSING_VERSION, NATIVE_INGEST, NATIVE_USB_INGEST,
    PREPROCESSING_VERSION, CalibrationProfile, GestureDecisionEngine, PreprocessingConfig, RealTimePreprocessor,
    SampleBatch, SignalQuality, StreamAssembler, UsbFrameDecoder, assess_signal_quality, compute_calibration,
    expected_feature_count, parse_bwim_packet, segments_to_payload,
)
from realtime_pipeline import SampleRingBuffer, StageProfiler
# The single canonical feature extractor, shared with the trainer in main.py.
# Controller and trainer therefore cannot drift feature ordering.
from rf_features import extract_window_features
# Loads .joblib / .bwmodel.json / .onnx models with the fastest matching engine.
from model_runtime import (
    MODEL_FILE_FILTER, RAW_ADC_PREPROCESSING, LoadedModel, check_compatibility, class_index_map, load_model_file,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOG = logging.getLogger("biowave.mouse")

HAS_RF_FEATURES = True

# Mouse control library.
try:
    import pyautogui
    pyautogui.FAILSAFE = True  # Slam the mouse to a screen corner to abort.
    HAS_PYAUTOGUI = True
except Exception:
    pyautogui = None
    HAS_PYAUTOGUI = False


# ============================== CONSTANTS ================================

# Must match the firmware (EMG_IMU_WIFI_SETUP_V2.ino, FW "emg-imu-2.x"): USB CDC at 921600 baud,
# UDP stream on 5000, control on 5001, BWIM v2 packets of 5 frames (8 EMG + 3 IMU) at 500 Hz.
DEFAULT_BAUD_RATE = 921600         # Wired EMG stream baud rate (firmware USB_SERIAL_BAUD).
USB_SERIAL_BAUD = 921600           # Same port speed for the INFO / PROVISION handshakes.
SERIAL_BOOT_WAIT_S = 3.5
SERIAL_RESPONSE_TIMEOUT_S = 15.0
USB_KEEPALIVE_INTERVAL_S = 2.0     # USBSTART until packets flow, then USBPING (firmware times out after 5 s).
SAMPLE_RATE = 500                  # Hz, matches the ESP32 firmware.
WINDOW_SIZE = 1000                 # Rolling sample buffer length (channels x samples).
DEFAULT_WIRED_CHANNELS = 4         # CSV text streams only (simulator / USBSTARTCSV); binary USB is always 8 + 3.

PLACEHOLDER_DEVICE_ACCESS_KEY = "CHANGE_THIS_TO_A_LONG_RANDOM_KEY"
DEFAULT_DEVICE_ACCESS_KEY = PLACEHOLDER_DEVICE_ACCESS_KEY      # kept for older imports
MIN_DEVICE_ACCESS_KEY_LEN = 16
DEVICE_SECRET_PATH = os.path.join(_CODE_DIR, "device_secret.json")   # gitignored, shared with main.py
WIFI_STREAM_PORT = 5000
WIFI_CONTROL_PORT = 5001
DISCOVERY_ADDRESS = "255.255.255.255"
DISCOVERY_TIMEOUT = 2.0            # total wait for replies; the request is repeated halfway (UDP is lossy)
CONTROL_TIMEOUT = 2.0
CONTROL_RETRY_BACKOFF_S = (0.2, 0.5, 1.0)   # waits before retry 1..3 of a control command
KEEPALIVE_INTERVAL_MS = 2000       # Periodic PING keeps the ESP32 stream alive (firmware timeout 15 s).
KEEPALIVE_MAX_FAILURES = 3         # Consecutive failed pings before we flag the link as lost.
UDP_RECV_BUFFER_BYTES = 4 * 1024 * 1024
STREAM_EMIT_INTERVAL_S = 0.020     # Receivers hand the UI one merged batch per ~20 ms.

WIRELESS_EMG_CHANNELS = EMG_CHANNELS                     # 8
WIRELESS_IMU_CHANNELS = IMU_CHANNELS                     # 3 (roll, pitch, yaw)
WIRELESS_TOTAL_CHANNELS = WIRELESS_EMG_CHANNELS + WIRELESS_IMU_CHANNELS
WIRELESS_FRAMES_PER_PACKET = 5
WIRELESS_FRAME_SIZE = FRAME_DTYPE_V1.itemsize            # header-less legacy frames (very old firmware)

CAL_TICK_MS = 100
CAL_REST_MS = 3000
CAL_FLEX_MS = 3000
CAL_DURATION_MIN_S = 3
CAL_DURATION_MAX_S = 10
BASE_ADAPT_ALPHA = 0.001           # Slow baseline drift compensation.
BASE_ADAPT_GUARD = 80.0            # Only adapt baseline while signal is near rest.
RF_LABEL_SMOOTH_WINDOW = 5         # Majority-vote smoothing window for displayed label.
GESTURE_MIN_CONFIDENCE_DEFAULT = 65.0
MAX_INFERENCE_PACKET_GAP = 1        # A larger loss invalidates a window; never classify it.

MOUSE_ACTIONS = [
    "Ignore",
    "Move Up", "Move Down", "Move Left", "Move Right",
    "Left Click", "Right Click", "Double Click",
]


# ============================ HELPER FUNCTIONS ============================

def sign_message(secret, *parts):
    message = "|".join(str(part) for part in parts)
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def access_key_problem(key):
    """Why ``key`` must not be used to talk to a device, or "" when it is acceptable."""
    key = str(key or "").strip()
    if not key:
        return "No device access key is set. Enter it, or put it in code/device_secret.json (see device_secret.example.json)."
    if key == PLACEHOLDER_DEVICE_ACCESS_KEY:
        return "The device access key is still the placeholder. Set a real key in secrets.h (firmware) and code/device_secret.json."
    if len(key) < MIN_DEVICE_ACCESS_KEY_LEN:
        return f"The device access key is too short (minimum {MIN_DEVICE_ACCESS_KEY_LEN} characters)."
    return ""


def load_device_access_key(path=DEVICE_SECRET_PATH):
    """Key from the gitignored device_secret.json (the same file main.py uses), or ""."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return str(json.load(fh).get("device_access_key", "")).strip()
    except (OSError, ValueError, AttributeError):
        return ""


def get_local_ip_for_target(target_ip):
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((target_ip, 1))
        return probe.getsockname()[0]
    finally:
        probe.close()


def _parse_rate_field(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def is_rest_label(label):
    """Training uses lower-case dataset names ("rest"); the safety gate expects REST."""
    return str(label or "").strip().lower() == "rest"


# ================================ DATACLASSES ==============================

@dataclass
class DeviceInfo:
    ip: str
    device_id: str
    device_name: str
    wifi_mode: str
    reported_ip: str
    imu_ready: bool
    streaming: bool
    firmware: str
    sample_rate_hz: Optional[float] = None

    @property
    def summary(self):
        return f"{self.device_name} @ {self.ip} ({self.wifi_mode})"


@dataclass
class SerialDeviceInfo:
    port_name: str
    device_id: str
    device_name: str
    imu_ready: bool
    wifi_saved: bool
    firmware: str
    sample_rate_hz: Optional[float] = None


# ============================ WIRELESS PROTOCOL =============================

class ControlProtocol:
    """UDP control-plane protocol of the ESP32 firmware: DISCOVER/HELLO, CHALLENGE, START/STOP/PING.

    Same behaviour as main.py: the firmware ties a challenge to the sender's (ip, port), so the
    CHALLENGE request and the signed command leave from one socket, and lost datagrams are retried
    with a fresh challenge."""

    @staticmethod
    def parse_device_info(message, source_ip):
        parts = message.strip().split("|")
        # 8 fields from firmware < 2.0; 2.0+ appends the sampling rate (Hz).
        if len(parts) not in (8, 9) or parts[0] != "HELLO":
            raise ValueError("Unexpected device response.")
        return DeviceInfo(
            ip=source_ip, device_id=parts[1], device_name=parts[2], wifi_mode=parts[3], reported_ip=parts[4],
            imu_ready=parts[5] == "1", streaming=parts[6] == "1", firmware=parts[7],
            sample_rate_hz=_parse_rate_field(parts[8]) if len(parts) > 8 else None,
        )

    @staticmethod
    def send_and_receive(message, target_ip, expect_multiple=False, timeout=CONTROL_TIMEOUT, broadcast=False):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.2 if expect_multiple else timeout)
        if broadcast:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        responses = []
        deadline = time.monotonic() + timeout
        try:
            sock.sendto(message.encode("utf-8"), (target_ip, WIFI_CONTROL_PORT))
            if expect_multiple:
                while time.monotonic() < deadline:
                    try:
                        data, addr = sock.recvfrom(2048)
                        responses.append((data.decode("utf-8", errors="replace"), addr[0]))
                    except socket.timeout:
                        continue
                return responses
            data, addr = sock.recvfrom(2048)
            return data.decode("utf-8", errors="replace"), addr[0]
        finally:
            sock.close()

    @staticmethod
    def local_ipv4_addresses():
        """This computer's usable IPv4 addresses (loopback and link-local excluded)."""
        found = set()
        try:
            found.update(socket.gethostbyname_ex(socket.gethostname())[2])
        except OSError:
            pass
        try:
            found.add(get_local_ip_for_target("8.8.8.8"))     # the adapter with the default route (nothing is sent)
        except OSError:
            pass
        return sorted(ip for ip in found if ip and not ip.startswith("127.") and not ip.startswith("169.254."))

    @staticmethod
    def discover(extra_targets=()):
        """Find BioWave devices on the LAN, from every local adapter (a single broadcast often leaves
        through a VPN / virtual adapter on Windows), to 255.255.255.255 and each /24 broadcast, twice."""
        socks = []
        for ip in ControlProtocol.local_ipv4_addresses() or [""]:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(0.05)
            try:
                sock.bind((ip, 0))
            except OSError:
                sock.close()
                continue
            socks.append((ip, sock))
        responses = []
        try:
            started = time.monotonic()
            sent_rounds = 0
            while time.monotonic() - started < DISCOVERY_TIMEOUT:
                if sent_rounds == 0 or (sent_rounds == 1 and time.monotonic() - started >= DISCOVERY_TIMEOUT / 2):
                    sent_rounds += 1
                    for ip, sock in socks:
                        targets = {DISCOVERY_ADDRESS, *extra_targets}
                        if ip:
                            targets.add(ip.rsplit(".", 1)[0] + ".255")
                        for target in targets:
                            try:
                                sock.sendto(b"DISCOVER", (target, WIFI_CONTROL_PORT))
                            except OSError:
                                pass
                for _, sock in socks:
                    try:
                        data, addr = sock.recvfrom(2048)
                        responses.append((data.decode("utf-8", errors="replace"), addr[0]))
                    except (socket.timeout, OSError):
                        continue
        finally:
            for _, sock in socks:
                sock.close()
        devices = {}
        for response, source_ip in responses:
            try:
                device = ControlProtocol.parse_device_info(response, source_ip)
                devices[device.ip] = device
            except ValueError:
                continue
        return list(devices.values())

    @staticmethod
    def get_challenge(target_ip, timeout=None):
        response, _ = ControlProtocol.send_and_receive("CHALLENGE", target_ip,
                                                       timeout=CONTROL_TIMEOUT if timeout is None else timeout)
        parts = response.strip().split("|")
        if len(parts) != 2 or parts[0] != "CHALLENGE":
            raise RuntimeError("Device did not return a valid challenge.")
        return parts[1]

    @staticmethod
    def _authenticated_once(target_ip, secret, command, payload, timeout):
        timeout = CONTROL_TIMEOUT if timeout is None else timeout
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        try:
            destination = (target_ip, WIFI_CONTROL_PORT)
            sock.sendto(b"CHALLENGE", destination)
            parts = sock.recvfrom(2048)[0].decode("utf-8", errors="replace").strip().split("|")
            if len(parts) != 2 or parts[0] != "CHALLENGE":
                raise RuntimeError("Device did not return a valid challenge.")
            challenge = parts[1]
            auth = sign_message(secret, command, challenge, *payload)
            sock.sendto("|".join([command, challenge, *payload, auth]).encode("utf-8"), destination)
            parts = sock.recvfrom(2048)[0].decode("utf-8", errors="replace").strip().split("|")
        finally:
            sock.close()
        if parts[0] == "ERR":
            detail = parts[1] if len(parts) > 1 else "UNKNOWN"
            raise RuntimeError(f"Device rejected command: {detail}")
        if parts[0] != "ACK":
            raise RuntimeError("Unexpected device acknowledgement.")
        return parts[1:]

    @staticmethod
    def authenticated_command(target_ip, secret, command, *payload, timeout=None, backoff=CONTROL_RETRY_BACKOFF_S):
        """One signed command, retried with a fresh challenge after lost datagrams. Blocking."""
        problem = access_key_problem(secret)
        if problem:
            raise RuntimeError(problem)
        last_error = None
        for attempt in range(len(backoff) + 1):
            if attempt:
                time.sleep(backoff[attempt - 1])
            try:
                return ControlProtocol._authenticated_once(target_ip, secret, command, payload, timeout)
            except (OSError, RuntimeError) as exc:      # socket.timeout is an OSError
                last_error = exc
        raise RuntimeError(f"{command} failed after {len(backoff) + 1} attempts: {last_error}")

    @staticmethod
    def start_stream(target_ip, secret, client_ip, client_port):
        return ControlProtocol.authenticated_command(target_ip, secret, "START", client_ip, str(client_port))

    @staticmethod
    def stop_stream(target_ip, secret):
        return ControlProtocol.authenticated_command(target_ip, secret, "STOP", backoff=(0.2,))

    @staticmethod
    def ping(target_ip, secret):
        return ControlProtocol.authenticated_command(target_ip, secret, "PING", backoff=(0.2,))


class WiFiSerialProvisionProtocol:
    """One-time USB handshake used to hand Wi-Fi credentials to a fresh ESP32."""

    @staticmethod
    def available_ports():
        return list(serial.tools.list_ports.comports())

    @staticmethod
    def _exchange_line(port_name, command, expected_prefixes, timeout=SERIAL_RESPONSE_TIMEOUT_S):
        try:
            with serial.Serial(port_name, USB_SERIAL_BAUD, timeout=0.3, write_timeout=1) as ser:
                ser.setDTR(False)
                ser.setRTS(False)
                time.sleep(0.15)
                time.sleep(SERIAL_BOOT_WAIT_S)
                ser.reset_input_buffer()
                ser.reset_output_buffer()
                ser.write((command + "\n").encode("utf-8"))
                ser.flush()
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    raw_line = ser.readline()
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace").strip().strip("\x00")
                    if any(line.startswith(prefix) for prefix in expected_prefixes):
                        return line
        except serial.SerialException as exc:
            raise RuntimeError(f"Serial communication failed on {port_name}: {exc}") from exc
        raise RuntimeError("The ESP32 did not return a serial response in time.")

    @staticmethod
    def parse_info(response, port_name=""):
        parts = response.strip().split("|")
        if len(parts) >= 2 and parts[0] == "ERR":
            raise RuntimeError(f"ESP32 returned an error: {parts[1]}")
        # 6 fields from firmware < 2.0; 2.0+ appends the sampling rate (Hz).
        if len(parts) not in (6, 7) or parts[0] != "INFO":
            raise RuntimeError(f"Unexpected serial response: {response}")
        return SerialDeviceInfo(
            port_name=port_name, device_id=parts[1], device_name=parts[2],
            imu_ready=parts[3] == "1", wifi_saved=parts[4] == "1", firmware=parts[5],
            sample_rate_hz=_parse_rate_field(parts[6]) if len(parts) > 6 else None,
        )

    @staticmethod
    def query_info(port_name):
        response = WiFiSerialProvisionProtocol._exchange_line(port_name, "INFO", expected_prefixes=("INFO|", "ERR|"))
        return WiFiSerialProvisionProtocol.parse_info(response, port_name)

    @staticmethod
    def provision(port_name, ssid, password):
        encoded_ssid = quote(ssid, safe="")
        encoded_password = quote(password, safe="")
        response = WiFiSerialProvisionProtocol._exchange_line(
            port_name, f"PROVISION|{encoded_ssid}|{encoded_password}",
            expected_prefixes=("ACK|", "ERR|"), timeout=8.0,
        )
        parts = response.split("|")
        if len(parts) >= 2 and parts[0] == "ACK" and parts[1] == "PROVISIONED":
            return
        if len(parts) >= 2 and parts[0] == "ERR":
            raise RuntimeError(f"ESP32 rejected provisioning: {parts[1]}")
        raise RuntimeError(f"Unexpected serial response: {response}")


# ============================== BACKGROUND THREADS ==========================

class LinkStats:
    """Packet-loss / jitter numbers for the status line, fed from the receiver's assembler stats."""

    def __init__(self):
        self.packets_received = 0
        self.packets_missing = 0
        self.frames_missing = 0
        self.invalid_packets = 0
        self.arrival_intervals = deque(maxlen=200)
        self._last_arrival = None

    def update(self, assembler_stats, arrival=None):
        if assembler_stats:
            self.packets_received = int(assembler_stats.get("packets_received", self.packets_received))
            self.packets_missing = int(assembler_stats.get("packets_missing", self.packets_missing))
            self.frames_missing = int(assembler_stats.get("frames_missing", self.frames_missing))
        if arrival is not None and np.isfinite(arrival):
            if self._last_arrival is not None and arrival > self._last_arrival:
                self.arrival_intervals.append(arrival - self._last_arrival)
            self._last_arrival = arrival

    @property
    def packet_loss_percent(self):
        total = self.packets_received + self.packets_missing
        return 100.0 * self.packets_missing / total if total else 0.0

    @property
    def jitter_ms(self):
        return float(np.std(self.arrival_intervals) * 1000.0) if len(self.arrival_intervals) > 1 else 0.0


def _frames_to_batch(frames):
    batch = np.empty((frames.shape[0], WIRELESS_TOTAL_CHANNELS), dtype=np.float32)
    batch[:, :WIRELESS_EMG_CHANNELS] = frames["emg"]
    batch[:, WIRELESS_EMG_CHANNELS:] = frames["imu"]
    return batch


class SerialWorker(QThread):
    """Reads a live EMG stream over USB/COM serial (or a socket:// simulator).

    * ``binary=True`` (real armband, firmware 2.x): sends USBSTART, then USBPING keepalives, and
      decodes COBS + CRC-16 framed BWIM v2 packets; lost frames become NaN rows with Valid=0.
      Payloads are dicts with the same keys as main.py's (``batch`` is 8 EMG + 3 IMU columns).
      With ``BIOWAVE_RUST_USB=1`` the Rust receive thread does this work.
    * ``binary=False``: the CSV text stream of the simulator (or USBSTARTCSV firmware mode).
    """
    batch_received = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    device_info_received = pyqtSignal(object)
    FLUSH_INTERVAL_S = 0.02

    def __init__(self, port_name, baud_rate, num_channels, batch_size=25, binary=False):
        super().__init__()
        self.port_name = port_name
        self.baud_rate = baud_rate
        self.num_channels = num_channels
        self.batch_size = batch_size
        self.binary = bool(binary)
        self.is_socket_url = str(port_name).strip().lower().startswith("socket://")
        self._running = True
        self._serial = None
        self.stats = LinkStats()
        self.device_info = None
        self._packet_counter = 0

    def _close_serial(self, send_stop=False):
        try:
            if self._serial and self._serial.is_open:
                if send_stop and self.binary:
                    try:
                        self._serial.write(b"USBSTOP\n")
                        self._serial.flush()
                    except Exception:
                        pass
                self._serial.close()
        except Exception:
            pass
        self._serial = None

    def _open_serial(self):
        ser = serial.serial_for_url(self.port_name, self.baud_rate, timeout=0.02, write_timeout=1.0, do_not_open=True)
        if self.binary:
            try:
                ser.dtr = False   # do not reset the ESP32 when the port opens
                ser.rts = False
            except Exception:
                pass
        ser.open()
        try:
            ser.set_buffer_size(rx_size=262144)   # Windows only; headroom against UI stalls
        except Exception:
            pass
        try:
            ser.reset_input_buffer()
        except Exception:
            pass
        return ser

    def _note_info(self, line):
        if line and self.device_info is None:
            try:
                self.device_info = WiFiSerialProvisionProtocol.parse_info(line, self.port_name)
                self.device_info_received.emit(self.device_info)
            except Exception:
                pass

    # -- binary (BWIM v2 over COBS) ---------------------------------------------------
    def _run_binary_native(self, native):
        try:
            ing = native.Ingest.usb(self.port_name, int(self.baud_rate), time.monotonic(),
                                    keepalive=USB_KEEPALIVE_INTERVAL_S, emit_interval=STREAM_EMIT_INTERVAL_S)
        except Exception:
            LOG.exception("Rust USB receiver unavailable; using Python")
            return False
        try:
            while self._running:
                for item in ing.poll(0.05):
                    if isinstance(item, dict):
                        self.batch_received.emit(item)
                    elif item[0] == "error" and self._running:
                        self.error_occurred.emit(str(item[1]))
                        self._running = False
                stats = ing.stats()
                self.stats.update(stats.get("assembler"), time.monotonic())
                self._note_info(stats.get("info_line"))
        finally:
            ing.stop()
            for item in ing.poll(0):
                if isinstance(item, dict):
                    self.batch_received.emit(item)
        return True

    def _run_binary_python(self):
        decoder = UsbFrameDecoder()
        asm = StreamAssembler()
        pending, last_flush = [], time.monotonic()
        last_command = last_packet = 0.0
        while self._running:
            try:
                if self._serial is None or not self._serial.is_open:
                    self._serial = self._open_serial()
                    decoder = UsbFrameDecoder()
                    last_command = last_packet = 0.0
                    self._serial.write(b"INFO\n")
                now = time.monotonic()
                if now - last_command >= USB_KEEPALIVE_INTERVAL_S:
                    streaming = last_packet and (now - last_packet) < USB_KEEPALIVE_INTERVAL_S
                    self._serial.write(b"USBPING\n" if streaming else b"USBSTART\n")
                    last_command = now
                chunk = self._serial.read(max(1, self._serial.in_waiting))
                now = time.monotonic()
                if chunk:
                    packets, bad = decoder.feed(chunk)
                    self._note_info(decoder.info_line)
                    self.stats.invalid_packets += bad
                    for pkt in packets:
                        last_packet = now
                        pending.extend(asm.push(pkt, now))
                pending.extend(asm.poll(now))
                if pending and (now - last_flush) >= STREAM_EMIT_INTERVAL_S:
                    self.batch_received.emit(segments_to_payload(pending, now, "wired_binary"))
                    self.stats.update(asm.stats(), now)
                    pending, last_flush = [], now
            except Exception as e:
                if not self._running:
                    break
                self._close_serial()
                self.error_occurred.emit(str(e))
                break
        pending.extend(asm.flush())
        if pending:
            self.batch_received.emit(segments_to_payload(pending, time.monotonic(), "wired_binary"))

    # -- CSV text ---------------------------------------------------------------------
    def _emit_csv(self, batch):
        arr = np.asarray(batch, dtype=np.float32)
        packet_no = self._packet_counter
        self._packet_counter += 1
        self.batch_received.emit({"batch": arr, "packet_numbers": np.full(arr.shape[0], packet_no, dtype=np.int64),
                                  "source": "serial", "host_received_monotonic": time.monotonic()})

    def _run_csv(self):
        nch = int(self.num_channels)
        tail = b""
        batch = []
        last_flush = time.monotonic()
        while self._running:
            try:
                if self._serial is None or not self._serial.is_open:
                    self._serial = self._open_serial()
                    tail = b""
                waiting = self._serial.in_waiting
                chunk = self._serial.read(waiting if waiting else 1)
                now = time.monotonic()
                if chunk:
                    lines = (tail + chunk).split(b"\n")
                    tail = lines.pop()
                    for raw_line in lines:
                        parts = raw_line.replace(b",", b" ").split()
                        if len(parts) < nch:
                            continue
                        try:
                            batch.append([float(x) for x in parts[:nch]])
                        except ValueError:
                            continue
                else:
                    time.sleep(0.001)
                if batch and (len(batch) >= self.batch_size or (now - last_flush) >= self.FLUSH_INTERVAL_S):
                    self._emit_csv(batch)
                    batch, last_flush = [], now
            except Exception as e:
                if not self._running:
                    break
                self._close_serial()
                tail = b""
                if self.is_socket_url:
                    time.sleep(0.3)             # the simulator may restart; reconnect quietly
                    continue
                self.error_occurred.emit(str(e))
                break
        if batch:
            self._emit_csv(batch)

    def run(self):
        try:
            if self.binary:
                native = NATIVE_USB_INGEST
                if not (native is not None and "://" not in str(self.port_name) and self._run_binary_native(native)):
                    self._run_binary_python()
            else:
                self._run_csv()
        finally:
            self._close_serial(send_stop=True)

    def stop(self):
        self._running = False
        self.wait()


class WirelessStreamWorker(QThread):
    """Receives the UDP BWIM stream (v2 from firmware 2.x, v1 from older firmware).

    Packets are put back in order by a small reorder buffer; lost packets become NaN rows with the
    right frame IDs and Valid=0, so a window is never classified across a gap. Payloads are dicts
    like main.py's. The Rust receive thread is used when the extension is installed."""
    batch_received = pyqtSignal(object)
    error_occurred = pyqtSignal(str)

    def __init__(self, port=WIFI_STREAM_PORT):
        super().__init__()
        self.port = int(port)
        self._running = True
        self._sock = None
        self._ingest = None
        self._fallback_packet_sequence = 0
        self.assembler = StreamAssembler()
        self.stats = LinkStats()

    def _legacy_payload(self, frames, source):
        batch = _frames_to_batch(frames)
        packet_no = int(self._fallback_packet_sequence)
        self._fallback_packet_sequence += 1
        return {"batch": batch, "packet_numbers": np.full(batch.shape[0], packet_no, dtype=np.int64), "source": source}

    def _handle_datagram(self, data, arrival):
        """Returns (segments, legacy_payload)."""
        pkt = parse_bwim_packet(data)
        if pkt is not None:
            return self.assembler.push(pkt, arrival), None
        size = len(data)
        if size in (WIRELESS_FRAME_SIZE * WIRELESS_FRAMES_PER_PACKET, WIRELESS_FRAME_SIZE):
            frames = np.frombuffer(data, dtype=FRAME_DTYPE_V1, count=size // WIRELESS_FRAME_SIZE)
            return [], self._legacy_payload(frames, "wireless_legacy")
        self.stats.invalid_packets += 1
        return [], None

    def run(self):
        if NATIVE_INGEST is not None and self._run_native(NATIVE_INGEST):
            return
        self._run_python()

    def _run_native(self, native):
        try:
            ing = native.Ingest.udp(self.port, time.monotonic(), recv_buffer=UDP_RECV_BUFFER_BYTES,
                                    emit_interval=STREAM_EMIT_INTERVAL_S)
        except Exception:
            LOG.exception("Rust UDP receiver unavailable; using Python")
            return False
        self._ingest = ing

        def handle(items):
            for item in items:
                if isinstance(item, dict):
                    self.batch_received.emit(item)
                elif item[0] == "raw":
                    _segments, legacy = self._handle_datagram(item[1], item[2])
                    if legacy is not None:
                        self.batch_received.emit(legacy)
                elif item[0] == "error":
                    LOG.warning("%s", item[1])

        try:
            while self._running and ing.running:
                handle(ing.poll(0.05))
                self.stats.update(ing.stats().get("assembler"), time.monotonic())
            ing.stop()
            handle(ing.poll(0))
        except Exception as exc:
            if self._running:
                self.error_occurred.emit(f"Wireless stream error: {exc}")
        finally:
            ing.stop()
            self._ingest = None
        return True

    def _run_python(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, UDP_RECV_BUFFER_BYTES)
        except OSError:
            pass
        try:
            self._sock.bind(("0.0.0.0", self.port))
        except OSError as exc:
            self.error_occurred.emit(f"Cannot listen on UDP port {self.port}: {exc}")
            return
        self._sock.settimeout(0.02)
        pending, last_emit = [], time.monotonic()
        try:
            while self._running:
                try:
                    data, _addr = self._sock.recvfrom(2048)
                except socket.timeout:
                    data = None
                except OSError:
                    break
                now = time.monotonic()
                if data is not None:
                    segments, legacy = self._handle_datagram(data, now)
                    pending.extend(segments)
                    if legacy is not None:
                        if pending:
                            self.batch_received.emit(segments_to_payload(pending, now, "wireless"))
                            pending = []
                        self.batch_received.emit(legacy)
                pending.extend(self.assembler.poll(now))
                if pending and (data is None or (now - last_emit) >= STREAM_EMIT_INTERVAL_S):
                    self.batch_received.emit(segments_to_payload(pending, now, "wireless"))
                    self.stats.update(self.assembler.stats(), now)
                    pending, last_emit = [], now
            pending.extend(self.assembler.flush())
            if pending:
                self.batch_received.emit(segments_to_payload(pending, time.monotonic(), "wireless"))
        except Exception as exc:
            if self._running:
                self.error_occurred.emit(f"Wireless stream error: {exc}")
        finally:
            try:
                if self._sock is not None:
                    self._sock.close()
            except Exception:
                pass
            self._sock = None

    def stop(self):
        self._running = False
        try:
            if self._sock is not None:
                self._sock.close()
        except Exception:
            pass
        self.wait(2000)


class KeepaliveWorker(QThread):
    """Sends the signed PING every 2 s off the GUI thread (a lost reply would otherwise freeze the UI)."""
    ping_result = pyqtSignal(bool, str)

    def __init__(self, device_ip, access_key, interval_s=KEEPALIVE_INTERVAL_MS / 1000.0):
        super().__init__()
        self.device_ip, self.access_key, self.interval_s = device_ip, access_key, float(interval_s)
        self._stop = threading.Event()

    def run(self):
        while not self._stop.wait(self.interval_s):
            try:
                ControlProtocol.ping(self.device_ip, self.access_key)
                self.ping_result.emit(True, "")
            except Exception as exc:
                if self._stop.is_set():
                    break
                self.ping_result.emit(False, str(exc))

    def stop(self):
        self._stop.set()
        self.wait(5000)


class InferenceWorker(QThread):
    """Runs the loaded model on the newest window (features + classifier, or the raw window for a 1D CNN)."""
    # label, confidence (None if unavailable), top-1/top-2 margin, inference ms
    prediction_ready = pyqtSignal(str, object, object, float)
    inference_error = pyqtSignal(str)

    def __init__(self, sample_rate):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.runner = None
        self._window = None
        self._running = True
        self._lock = threading.Lock()
        self._event = threading.Event()

    @property
    def model(self):
        return self.runner

    def load_runner(self, runner):
        """Use a model_runtime.LoadedModel (any engine)."""
        with self._lock:
            self.runner = runner
            self._window = None
        self._event.clear()

    def load_model(self, model, class_names, sample_rate=None, input_kind="features"):
        """Use an in-memory scikit-learn / PyTorch model (kept for older callers and the parity tests)."""
        names = [str(x) for x in list(class_names or [])]
        model_classes = list(getattr(model, "classes_", []))
        runner = LoadedModel(
            path="", engine="scikit-learn", model_name=type(model).__name__, class_names=names,
            input_kind=input_kind, input_channels=0, window_samples=100, stride_samples=100,
            sample_rate=float(sample_rate or self.sample_rate), preprocessing_version="",
            has_confidence=hasattr(model, "predict_proba"),
            _predict_proba=model.predict_proba if hasattr(model, "predict_proba") else None,
            _predict_label=None if hasattr(model, "predict_proba") else model.predict,
            _index_map=class_index_map(model_classes, names) if model_classes else [],
            _model_classes=model_classes)
        self.load_runner(runner)

    def clear_model(self):
        self.load_runner(None)

    def submit_window(self, window):
        with self._lock:
            self._window = window
        self._event.set()

    def run(self):
        while self._running:
            self._event.wait(0.1)
            if not self._running:
                break
            if not self._event.is_set():
                continue
            self._event.clear()
            with self._lock:
                win, runner = self._window, self.runner
                self._window = None
            if win is None or runner is None:
                continue
            try:
                started = time.monotonic()
                label, conf, margin = runner.predict(win)
                self.prediction_ready.emit(str(label), conf, margin, (time.monotonic() - started) * 1000.0)
            except Exception as e:
                LOG.exception("Inference error")
                self.inference_error.emit(str(e))

    def stop(self):
        self._running = False
        self._event.set()
        self.wait()

# ================================ DIALOGS ==================================

class ProvisionDialog(QDialog):
    """One-off USB step: hand Wi-Fi credentials to a fresh ESP32 device."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Provision Wireless Device (USB)")
        self.resize(480, 300)
        self.setModal(True)

        layout = QVBoxLayout(self)
        intro = QLabel("Connect the ESP32 over USB, pick its port, then send your Wi-Fi credentials.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        port_row = QHBoxLayout()
        port_row.addWidget(QLabel("USB Port:"))
        self.combo_port = QComboBox()
        port_row.addWidget(self.combo_port, 1)
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh_ports)
        port_row.addWidget(btn_refresh)
        layout.addLayout(port_row)

        btn_info = QPushButton("Query Device Info")
        btn_info.clicked.connect(self.query_info)
        layout.addWidget(btn_info)

        self.lbl_info = QLabel("No device queried yet.")
        self.lbl_info.setWordWrap(True)
        layout.addWidget(self.lbl_info)

        form = QFormLayout()
        self.txt_ssid = QLineEdit()
        form.addRow("Wi-Fi SSID:", self.txt_ssid)
        self.txt_password = QLineEdit()
        self.txt_password.setEchoMode(QLineEdit.Password)
        form.addRow("Wi-Fi Password:", self.txt_password)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.btn_send = QPushButton("Send Credentials")
        self.btn_send.clicked.connect(self.send_credentials)
        btn_row.addWidget(self.btn_send)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        self.refresh_ports()

    def refresh_ports(self):
        self.combo_port.clear()
        for p in WiFiSerialProvisionProtocol.available_ports():
            self.combo_port.addItem(f"{p.device} - {p.description}", p.device)

    def _selected_port(self):
        data = self.combo_port.currentData()
        if data:
            return data
        text = self.combo_port.currentText()
        return text.split()[0] if text else ""

    def query_info(self):
        port = self._selected_port()
        if not port:
            QMessageBox.warning(self, "No Port", "Select a USB port first.")
            return
        try:
            info = WiFiSerialProvisionProtocol.query_info(port)
            self.lbl_info.setText(
                f"{info.device_name} | FW={info.firmware} | IMU ready={info.imu_ready} | Wi-Fi saved={info.wifi_saved}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Query Failed", str(e))

    def send_credentials(self):
        port = self._selected_port()
        ssid = self.txt_ssid.text().strip()
        password = self.txt_password.text()
        if not port or not ssid:
            QMessageBox.warning(self, "Missing Info", "Select a port and enter an SSID.")
            return
        try:
            WiFiSerialProvisionProtocol.provision(port, ssid, password)
            QMessageBox.information(self, "Provisioned", "Wi-Fi credentials sent. The device will reboot onto your network.")
        except Exception as e:
            QMessageBox.critical(self, "Provisioning Failed", str(e))


class CalibrationDialog(QDialog):
    """Guides the user through a REST -> FLEX capture used to zero the baseline."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration")
        self.resize(420, 220)
        self.setModal(True)
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)

        layout = QVBoxLayout(self)
        self.lbl_phase = QLabel("REST")
        self.lbl_phase.setAlignment(Qt.AlignCenter)
        f = QFont()
        f.setPointSize(22)
        f.setBold(True)
        self.lbl_phase.setFont(f)
        layout.addWidget(self.lbl_phase)

        self.lbl_instruction = QLabel("")
        self.lbl_instruction.setWordWrap(True)
        self.lbl_instruction.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.lbl_instruction)

        self.lbl_countdown = QLabel("")
        self.lbl_countdown.setAlignment(Qt.AlignCenter)
        cf = QFont()
        cf.setPointSize(16)
        self.lbl_countdown.setFont(cf)
        layout.addWidget(self.lbl_countdown)

        self.btn_cancel = QPushButton("Cancel")
        layout.addWidget(self.btn_cancel)

    def set_phase(self, name, instruction, remaining_ms, total_ms):
        self.lbl_phase.setText(name)
        self.lbl_instruction.setText(instruction)
        self.lbl_countdown.setText(f"{max(0, remaining_ms) / 1000.0:0.1f}s remaining")

    def set_finished(self, summary):
        self.lbl_phase.setText("Done")
        self.lbl_instruction.setText(summary)
        self.lbl_countdown.setText("")
        self.btn_cancel.setText("Close")


# ============================== MAIN APPLICATION ============================

class MouseControllerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BioWave - Standalone Mouse Controller")
        # A resizable window (not a fixed size) plus the QScrollArea wrapper
        # added in init_ui() means every control stays reachable no matter
        # what display ratio/scaling a MacBook (or any screen) uses - nothing
        # gets clipped, it just scrolls.
        self.resize(1040, 660)
        self.setMinimumSize(760, 520)
        self.apply_dark_theme()
        self._lab_suite_window = None

        # --- connection state ---
        self.serial_worker = None
        self.connection_medium = ""   # "wired" | "wireless"
        self.is_connected = False
        self.current_device = None
        self.discovered_devices = []
        # The same gitignored code/device_secret.json as main.py; the field below can override it.
        self.wireless_access_key = load_device_access_key()
        self.keepalive_worker = None
        self.num_channels = DEFAULT_WIRED_CHANNELS
        self.emg_channel_count = DEFAULT_WIRED_CHANNELS

        # --- model state ---
        self.model_loaded = False
        self.loaded_model = None           # model_runtime.LoadedModel
        self.rf_model_path = ""
        self.rf_input_kind = "features"
        self.rf_class_names = []
        self.rf_window_samples = 100
        self.rf_stride_samples = 25
        self.rf_model_input_channels = DEFAULT_WIRED_CHANNELS
        self.rf_model_sample_rate = SAMPLE_RATE
        self.rf_preprocessing_version = LEGACY_PREPROCESSING_VERSION
        self.model_compatible = False
        self.model_compatibility_message = "No model loaded."
        self.model_expected_feature_count = None

        # --- calibration state ---
        self.is_calibrated = False
        self.calibration_active = False
        self.calibration_dialog = None
        self.calibration_timer = QTimer(self)
        self.calibration_timer.timeout.connect(self.on_calibration_tick)
        self.keepalive_failures = 0
        self.cal_rest_seconds = CAL_REST_MS // 1000
        self.cal_flex_seconds = CAL_FLEX_MS // 1000
        self.calibration_phases = []
        self.current_cal_phase_idx = -1
        self.current_phase_key = ""
        self.current_phase_remaining_ms = 0
        self.current_phase_total_ms = 0
        self.rest_capture = []
        self.flex_capture = []
        self.baseline_offsets = np.zeros(1, dtype=np.float32)
        self.calibration_profile = None
        self.calibrated_channels = 0       # EMG channels the calibration (and signal check) covers
        self.preprocessor = None

        # --- streaming buffer state ---
        self.data_buffer = None            # (channels, WINDOW_SIZE), baseline-centered
        self.sample_ring = None            # canonical ring: (samples, channels)
        self.pipeline_profiler = StageProfiler()
        self._buffer_lock = threading.RLock()
        self.rf_valid_sample_count = 0
        self.rf_samples_since_submit = 0
        self.rf_last_pred_label = "N/A"
        self.rf_last_pred_conf = 0.0
        self.rf_label_history = deque(maxlen=RF_LABEL_SMOOTH_WINDOW)
        self.last_signal_quality = None
        self.last_batch_received_monotonic = 0.0
        self.stream_invalid_until = 0.0
        self.decision_engine = GestureDecisionEngine()

        # --- mouse control state ---
        self.class_action_map = {}
        self.mapping_combos = []
        self.mouse_control_active = False
        self.last_click_time = 0.0
        self.performance_logger = PerformanceLogger()

        self.init_ui()

        self.inference_worker = InferenceWorker(SAMPLE_RATE)
        self.inference_worker.prediction_ready.connect(self.on_prediction_ready)
        self.inference_worker.inference_error.connect(self.on_inference_error)
        self.inference_worker.start()

    # ---------------------------------------------------------------- theme
    def apply_dark_theme(self):
        # app_stylesheet() picks a native-looking font per OS (Segoe UI on
        # Windows, the system Sans Serif family - San Francisco - on macOS,
        # etc.) instead of hardcoding a Windows-only font family.
        self.setStyleSheet(app_stylesheet(13))
        apply_dark_title_bar(self)  # no-op on macOS/Linux, dark titlebar on Windows

    # ------------------------------------------------------------------ UI
    def init_ui(self):
        central = QWidget()
        outer = QHBoxLayout(central)
        outer.setSpacing(14)

        # Wrapping the whole layout in a resizable QScrollArea means that
        # shrinking the window (any MacBook display ratio, split-screen,
        # external-monitor scaling, etc.) never hides a control behind the
        # window edge - the content scrolls instead of clipping.
        outer_scroll = QScrollArea()
        outer_scroll.setWidgetResizable(True)
        outer_scroll.setFrameShape(QFrame.NoFrame)
        outer_scroll.setWidget(central)
        self.setCentralWidget(outer_scroll)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # --- LEFT COLUMN: setup steps (connect -> load model -> calibrate) ---

        # Connection
        grp_conn = QGroupBox("Connect Device")
        conn_layout = QVBoxLayout(grp_conn)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_wired_tab_widget(), "Wired (USB / Serial)")
        self.tabs.addTab(self.build_wireless_tab_widget(), "Wireless (Wi-Fi)")
        conn_layout.addWidget(self.tabs)
        self.lbl_conn_status = QLabel("Status: Disconnected")
        self.lbl_conn_status.setAlignment(Qt.AlignCenter)
        conn_layout.addWidget(self.lbl_conn_status)
        left_col.addWidget(grp_conn)

        # Model
        grp_model = QGroupBox("Load Pretrained Model")
        model_outer = QVBoxLayout(grp_model)
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Model:"))
        self.txt_model_path = QLineEdit()
        self.txt_model_path.setReadOnly(True)
        self.txt_model_path.setPlaceholderText(".joblib, .bwmodel.json or .onnx from trained_model/")
        model_layout.addWidget(self.txt_model_path, 1)
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self.browse_model)
        model_layout.addWidget(btn_browse)
        model_outer.addLayout(model_layout)
        self.lbl_model_info = QLabel("No model loaded.")
        self.lbl_model_info.setWordWrap(True)
        self.lbl_model_info.setStyleSheet("color: #A9C2CF;")
        model_outer.addWidget(self.lbl_model_info)
        left_col.addWidget(grp_model)

        # Calibration
        grp_cal = QGroupBox("Calibrate")
        cal_layout = QVBoxLayout(grp_cal)
        cal_form = QFormLayout()
        self.spin_rest_sec = QSpinBox()
        self.spin_rest_sec.setRange(CAL_DURATION_MIN_S, CAL_DURATION_MAX_S)
        self.spin_rest_sec.setValue(self.cal_rest_seconds)
        self.spin_rest_sec.setSuffix(" sec")
        cal_form.addRow("Rest duration:", self.spin_rest_sec)
        self.spin_flex_sec = QSpinBox()
        self.spin_flex_sec.setRange(CAL_DURATION_MIN_S, CAL_DURATION_MAX_S)
        self.spin_flex_sec.setValue(self.cal_flex_seconds)
        self.spin_flex_sec.setSuffix(" sec")
        cal_form.addRow("Flex duration:", self.spin_flex_sec)
        cal_layout.addLayout(cal_form)
        self.btn_calibrate = QPushButton("Calibrate")
        self.btn_calibrate.setEnabled(False)
        self.btn_calibrate.clicked.connect(self.start_calibration_sequence)
        cal_layout.addWidget(self.btn_calibrate)
        self.lbl_cal_status = QLabel("Connect and load a model to calibrate.")
        self.lbl_cal_status.setWordWrap(True)
        self.lbl_cal_status.setStyleSheet("color: #A9C2CF;")
        cal_layout.addWidget(self.lbl_cal_status)
        left_col.addWidget(grp_cal)
        left_col.addStretch(1)

        # --- RIGHT COLUMN: mapping, settings, and live control ---

        # Mapping
        grp_map = QGroupBox("Gesture to Mouse-Action Mapping")
        map_layout = QVBoxLayout(grp_map)
        self.scroll_map = QScrollArea()
        self.scroll_map.setWidgetResizable(True)
        self.map_content = QWidget()
        self.map_form = QFormLayout(self.map_content)
        self.scroll_map.setWidget(self.map_content)
        map_layout.addWidget(self.scroll_map)
        self.lbl_map_hint = QLabel("Load a model to view your classes.")
        self.lbl_map_hint.setStyleSheet("color: #A9C2CF;")
        self.map_form.addRow(self.lbl_map_hint)
        right_col.addWidget(grp_map, 1)

        # Settings
        grp_settings = QGroupBox("Control Settings")
        set_layout = QFormLayout(grp_settings)
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(10.0, 99.9)
        self.spin_conf.setValue(GESTURE_MIN_CONFIDENCE_DEFAULT)
        self.spin_conf.setSuffix("%")
        set_layout.addRow("Minimum Confidence:", self.spin_conf)

        self.spin_margin = QDoubleSpinBox()
        self.spin_margin.setRange(0.0, 50.0)
        self.spin_margin.setValue(self.decision_engine.min_margin * 100.0)
        self.spin_margin.setSuffix(" pts")
        self.spin_margin.setToolTip(
            "Required gap between the top prediction and the runner-up (often Rest) "
            "before a gesture is allowed to act. Raise this if Rest keeps triggering moves/clicks."
        )
        self.spin_margin.valueChanged.connect(lambda v: setattr(self.decision_engine, "min_margin", v / 100.0))
        set_layout.addRow("Confidence Margin:", self.spin_margin)

        self.spin_debounce = QSpinBox()
        self.spin_debounce.setRange(1, 10)
        self.spin_debounce.setValue(self.decision_engine.consecutive_required)
        self.spin_debounce.setSuffix(" frames")
        self.spin_debounce.setToolTip("Consecutive matching windows required before a gesture is allowed to act.")
        self.spin_debounce.valueChanged.connect(lambda v: setattr(self.decision_engine, "consecutive_required", v))
        set_layout.addRow("Debounce Count:", self.spin_debounce)

        self.spin_click_refractory = QDoubleSpinBox()
        self.spin_click_refractory.setRange(0.1, 5.0)
        self.spin_click_refractory.setValue(self.decision_engine.refractory_s)
        self.spin_click_refractory.setSuffix(" sec")
        self.spin_click_refractory.setToolTip("Minimum time between clicks, regardless of gesture activity.")
        self.spin_click_refractory.valueChanged.connect(lambda v: setattr(self.decision_engine, "refractory_s", v))
        set_layout.addRow("Click Refractory:", self.spin_click_refractory)

        self.spin_speed = QSpinBox()
        self.spin_speed.setRange(1, 150)
        self.spin_speed.setValue(30)
        self.spin_speed.setSuffix(" px")
        set_layout.addRow("Mouse Speed (per tick):", self.spin_speed)
        self.spin_cooldown = QDoubleSpinBox()
        self.spin_cooldown.setRange(0.1, 5.0)
        self.spin_cooldown.setValue(1.0)
        self.spin_cooldown.setSuffix(" sec")
        set_layout.addRow("Click Cooldown:", self.spin_cooldown)
        right_col.addWidget(grp_settings)

        # Live status + control
        grp_live = QGroupBox("Live Control")
        live_layout = QVBoxLayout(grp_live)

        self.lbl_status = QLabel("Status: Idle")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        self.lbl_status.setStyleSheet("color: #A9C2CF;")
        live_layout.addWidget(self.lbl_status)

        self.lbl_prediction = QLabel("REST")
        self.lbl_prediction.setAlignment(Qt.AlignCenter)
        self.lbl_prediction.setFont(QFont("Arial", 26, QFont.Bold))
        self.lbl_prediction.setStyleSheet("color: #6F8A99;")
        live_layout.addWidget(self.lbl_prediction)

        self.lbl_conf = QLabel("Conf: 0.0%")
        self.lbl_conf.setAlignment(Qt.AlignCenter)
        live_layout.addWidget(self.lbl_conf)

        self.lbl_diagnostics = QLabel("Signal: WAITING | Calibration: NOT VALID | Packet loss: n/a")
        self.lbl_diagnostics.setWordWrap(True)
        self.lbl_diagnostics.setAlignment(Qt.AlignCenter)
        self.lbl_diagnostics.setStyleSheet("color: #A9C2CF;")
        live_layout.addWidget(self.lbl_diagnostics)

        self.btn_mouse_toggle = QPushButton("ENABLE MOUSE CONTROL")
        self.btn_mouse_toggle.setStyleSheet("background-color: #2e7d32; font-size: 16px; padding: 12px;")
        self.btn_mouse_toggle.setCheckable(True)
        self.btn_mouse_toggle.setEnabled(False)
        self.btn_mouse_toggle.toggled.connect(self.toggle_mouse_control)
        live_layout.addWidget(self.btn_mouse_toggle)

        lbl_safety = QLabel("Safety Feature: move the physical mouse to a screen corner to abort!")
        lbl_safety.setWordWrap(True)
        lbl_safety.setAlignment(Qt.AlignCenter)
        lbl_safety.setStyleSheet("color: #BF092F; font-size: 11px;")
        live_layout.addWidget(lbl_safety)

        right_col.addWidget(grp_live)

        # Experiments & Analysis launcher - opens the merged Lab Suite
        # (Experiment Manager, ISO 9241-9 task, Performance Analysis,
        # Publication Figures, Session Comparison) as its own tabbed window.
        grp_lab = QGroupBox("Experiments && Analysis")
        lab_layout = QVBoxLayout(grp_lab)
        lbl_lab = QLabel("Run matched controller experiments, analyze logs, and export figures/tables.")
        lbl_lab.setWordWrap(True)
        lbl_lab.setStyleSheet(f"color: {THEME_COLORS['muted']};")
        lab_layout.addWidget(lbl_lab)
        self.btn_open_lab_suite = QPushButton("Open Lab Suite")
        self.btn_open_lab_suite.clicked.connect(self.open_lab_suite)
        lab_layout.addWidget(self.btn_open_lab_suite)
        right_col.addWidget(grp_lab)

        outer.addLayout(left_col, 1)
        outer.addLayout(right_col, 1)

        if not HAS_PYAUTOGUI:
            QMessageBox.warning(self, "Missing Library", "pyautogui not found. Run: pip install pyautogui")
        if not HAS_RF_FEATURES:
            QMessageBox.warning(self, "Missing File", "rf_features.py must be in the same folder as this script.")

    # -------------------------------------------------------------- lab suite
    def open_lab_suite(self):
        """Open the merged Experiment Manager / Analysis / Figures window.

        The suite is created lazily and kept alive on ``self`` so it isn't
        garbage-collected the moment this method returns, and so calling it
        again just re-raises the existing window instead of duplicating it.
        """
        if self._lab_suite_window is None:
            self._lab_suite_window = AnalysisSuiteWindow(
                emg_controller=self,
                performance_logger_instance=self.performance_logger,
            )
        self._lab_suite_window.show()
        self._lab_suite_window.raise_()
        self._lab_suite_window.activateWindow()

    def _build_wired_tab_widget(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        port_row = QHBoxLayout()
        port_row.addWidget(QLabel("Port:"))
        self.combo_ports = QComboBox()
        port_row.addWidget(self.combo_ports, 1)
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh_wired_ports)
        port_row.addWidget(btn_refresh)
        layout.addLayout(port_row)

        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Stream:"))
        self.combo_wired_format = QComboBox()
        self.combo_wired_format.addItem("Binary BWIM v2 (armband firmware 2.x, 8 EMG + 3 IMU)", "binary")
        self.combo_wired_format.addItem("CSV text (simulator / USBSTARTCSV)", "csv")
        self.combo_wired_format.currentIndexChanged.connect(self._sync_wired_format)
        fmt_row.addWidget(self.combo_wired_format, 1)
        layout.addLayout(fmt_row)

        chan_row = QHBoxLayout()
        chan_row.addWidget(QLabel("CSV channels:"))
        self.spin_wired_channels = QSpinBox()
        self.spin_wired_channels.setRange(2, 11)
        self.spin_wired_channels.setValue(DEFAULT_WIRED_CHANNELS)
        self.spin_wired_channels.setToolTip("Columns per CSV line (EMG first). The binary stream is always 8 EMG + 3 IMU.")
        chan_row.addWidget(self.spin_wired_channels)
        chan_row.addStretch()
        layout.addLayout(chan_row)

        self.btn_wired_connect = QPushButton("Connect")
        self.btn_wired_connect.clicked.connect(self.toggle_wired_connection)
        layout.addWidget(self.btn_wired_connect)

        self.combo_ports.currentIndexChanged.connect(self._auto_wired_format)
        self.refresh_wired_ports()
        self._auto_wired_format()
        return w

    def _selected_wired_port(self):
        port = self.combo_ports.currentData()
        if not port:
            text = self.combo_ports.currentText()
            port = text.split()[0] if text else ""
        return str(port or "")

    def _auto_wired_format(self, *_):
        """The simulator speaks CSV; a real armband port defaults to the binary stream."""
        is_sim = self._selected_wired_port().lower().startswith("socket://")
        self.combo_wired_format.setCurrentIndex(self.combo_wired_format.findData("csv" if is_sim else "binary"))
        self._sync_wired_format()

    def _sync_wired_format(self, *_):
        self.spin_wired_channels.setEnabled(self.combo_wired_format.currentData() == "csv")

    def build_wireless_tab_widget(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("Access Key:"))
        self.txt_access_key = QLineEdit(self.wireless_access_key)
        self.txt_access_key.setEchoMode(QLineEdit.Password)
        self.txt_access_key.setPlaceholderText("from code/device_secret.json, or type it")
        key_row.addWidget(self.txt_access_key, 1)
        layout.addLayout(key_row)

        device_row = QHBoxLayout()
        device_row.addWidget(QLabel("Device:"))
        self.combo_devices = QComboBox()
        device_row.addWidget(self.combo_devices, 1)
        btn_discover = QPushButton("Discover")
        btn_discover.clicked.connect(self.discover_wireless_devices)
        device_row.addWidget(btn_discover)
        layout.addLayout(device_row)

        self.lbl_device_info = QLabel("No wireless device discovered yet.")
        self.lbl_device_info.setWordWrap(True)
        self.lbl_device_info.setStyleSheet("color: #A9C2CF;")
        layout.addWidget(self.lbl_device_info)
        self.combo_devices.currentIndexChanged.connect(self._refresh_device_info)

        btn_provision = QPushButton("Provision New Device (USB)")
        btn_provision.clicked.connect(self.open_provision_dialog)
        layout.addWidget(btn_provision)

        self.btn_wireless_connect = QPushButton("Connect Wireless")
        self.btn_wireless_connect.clicked.connect(self.toggle_wireless_connection)
        layout.addWidget(self.btn_wireless_connect)

        return w

    # --------------------------------------------------------------- wired
    def refresh_wired_ports(self):
        self.combo_ports.clear()
        self.combo_ports.addItem("socket://127.0.0.1:7000 (Simulator)", "socket://127.0.0.1:7000")
        for p in serial.tools.list_ports.comports():
            self.combo_ports.addItem(f"{p.device} - {p.description}", p.device)

    def toggle_wired_connection(self):
        if self.is_connected:
            self.disconnect_stream()
        else:
            self.connect_wired()

    def connect_wired(self):
        port = self._selected_wired_port()
        if not port:
            QMessageBox.warning(self, "No Port", "Please select a valid serial port.")
            return

        binary = self.combo_wired_format.currentData() == "binary"
        if binary:
            self.num_channels = WIRELESS_TOTAL_CHANNELS
            self.emg_channel_count = WIRELESS_EMG_CHANNELS
        else:
            self.num_channels = int(self.spin_wired_channels.value())
            self.emg_channel_count = min(self.num_channels, WIRELESS_EMG_CHANNELS)
        self._reset_stream_state()

        self.serial_worker = SerialWorker(port, DEFAULT_BAUD_RATE, self.num_channels, batch_size=25, binary=binary)
        self.serial_worker.batch_received.connect(self.on_stream_batch)
        self.serial_worker.error_occurred.connect(self.on_stream_error)
        self.serial_worker.device_info_received.connect(self.on_serial_device_info)
        self.serial_worker.start()

        self.connection_medium = "wired"
        self.is_connected = True
        self.btn_wired_connect.setText("Disconnect")
        self.btn_wireless_connect.setEnabled(False)
        kind = "binary, 8 EMG + 3 IMU" if binary else f"CSV, {self.num_channels} ch"
        self.lbl_conn_status.setText(f"Status: Connected (wired, {kind})")
        self.lbl_conn_status.setStyleSheet("color: #3B9797;")
        self.check_ready_state()

    def on_serial_device_info(self, info):
        rate = f", {info.sample_rate_hz:g} Hz" if info.sample_rate_hz else ""
        self.lbl_conn_status.setText(f"Status: Connected (wired, {info.device_name}, FW {info.firmware}{rate})")
        if info.sample_rate_hz and abs(info.sample_rate_hz - SAMPLE_RATE) > 0.01:
            QMessageBox.warning(self, "Sampling Rate", f"The device samples at {info.sample_rate_hz:g} Hz; this app expects {SAMPLE_RATE} Hz.")

    # ------------------------------------------------------------ wireless
    def discover_wireless_devices(self):
        try:
            self.discovered_devices = ControlProtocol.discover()
        except Exception as exc:
            QMessageBox.warning(self, "Discovery Failed", str(exc))
            return
        self.combo_devices.clear()
        for device in self.discovered_devices:
            self.combo_devices.addItem(device.summary, device)
        if not self.discovered_devices:
            self.lbl_device_info.setText("No BioWave wireless devices replied on the current Wi-Fi.")
        self._refresh_device_info()

    def _refresh_device_info(self):
        device = self.combo_devices.currentData()
        if not isinstance(device, DeviceInfo):
            return
        rate = f" | {device.sample_rate_hz:g} Hz" if device.sample_rate_hz else ""
        self.lbl_device_info.setText(
            f"{device.device_name} | IP={device.ip} | Mode={device.wifi_mode} | FW={device.firmware} | IMU ready={device.imu_ready}{rate}"
        )

    def open_provision_dialog(self):
        dlg = ProvisionDialog(self)
        dlg.exec_()

    def toggle_wireless_connection(self):
        if self.is_connected:
            self.disconnect_stream()
        else:
            self.connect_wireless()

    def connect_wireless(self):
        device = self.combo_devices.currentData()
        if not isinstance(device, DeviceInfo):
            QMessageBox.warning(self, "No Device", "Discover and select a wireless device first.")
            return
        access_key = self.txt_access_key.text().strip()
        problem = access_key_problem(access_key)
        if problem:
            QMessageBox.warning(self, "Access Key", problem)
            return
        self.wireless_access_key = access_key

        self.num_channels = WIRELESS_TOTAL_CHANNELS
        self.emg_channel_count = WIRELESS_EMG_CHANNELS
        self._reset_stream_state()

        try:
            self.serial_worker = WirelessStreamWorker(WIFI_STREAM_PORT)
            self.serial_worker.batch_received.connect(self.on_stream_batch)
            self.serial_worker.error_occurred.connect(self.on_stream_error)
            self.serial_worker.start()

            client_ip = get_local_ip_for_target(device.ip)
            ControlProtocol.start_stream(device.ip, self.wireless_access_key, client_ip, WIFI_STREAM_PORT)
            self.keepalive_worker = KeepaliveWorker(device.ip, self.wireless_access_key)
            self.keepalive_worker.ping_result.connect(self.on_keepalive_result)
            self.keepalive_worker.start()

            self.current_device = device
            self.connection_medium = "wireless"
            self.is_connected = True
            self.keepalive_failures = 0
            self.btn_wireless_connect.setText("Disconnect")
            self.btn_wired_connect.setEnabled(False)
            self.lbl_conn_status.setText(f"Status: Connected (wireless, {device.summary})")
            self.lbl_conn_status.setStyleSheet("color: #3B9797;")
            self.check_ready_state()
        except Exception as exc:
            if self.serial_worker:
                self.serial_worker.stop()
                self.serial_worker = None
            QMessageBox.critical(self, "Wireless Connection Error", str(exc))

    # ------------------------------------------------------------ keepalive
    def on_keepalive_result(self, ok, message):
        """PING replies from KeepaliveWorker; the firmware stops streaming after 15 s without one."""
        if not self.is_connected or self.connection_medium != "wireless":
            return
        if ok:
            if self.keepalive_failures >= KEEPALIVE_MAX_FAILURES and self.current_device is not None:
                self.lbl_conn_status.setText(f"Status: Connected (wireless, {self.current_device.summary})")
                self.lbl_conn_status.setStyleSheet("color: #3B9797;")
            self.keepalive_failures = 0
            return
        self.keepalive_failures += 1
        LOG.warning("Keepalive failed (%d): %s", self.keepalive_failures, message)
        if self.keepalive_failures >= KEEPALIVE_MAX_FAILURES:
            self.lbl_conn_status.setText("Status: Wireless keepalive lost")
            self.lbl_conn_status.setStyleSheet("color: #f57c00;")
            self.disable_mouse_control("Wireless connection lost")

    def on_stream_error(self, message):
        LOG.error("Stream error: %s", message)
        self.disable_mouse_control("Connection error")
        QMessageBox.warning(self, "Stream Error", message)

    # ------------------------------------------------------------- shared
    def disconnect_stream(self):
        self.stop_calibration_if_running()
        if self.keepalive_worker is not None:
            self.keepalive_worker.stop()
            self.keepalive_worker = None
        if self.connection_medium == "wireless" and self.current_device is not None and self.wireless_access_key:
            try:
                ControlProtocol.stop_stream(self.current_device.ip, self.wireless_access_key)
            except Exception:
                pass

        if self.serial_worker:
            try:
                self.serial_worker.batch_received.disconnect()
                self.serial_worker.error_occurred.disconnect()
            except Exception:
                pass
            self.serial_worker.stop()
            self.serial_worker = None

        self.is_connected = False
        self.is_calibrated = False
        self.preprocessor = None
        self.calibration_profile = None
        self.calibrated_channels = 0
        self.disable_mouse_control("Disconnected")
        self.current_device = None
        self.connection_medium = ""
        self.keepalive_failures = 0

        self.btn_wired_connect.setText("Connect")
        self.btn_wired_connect.setEnabled(True)
        self.btn_wireless_connect.setText("Connect Wireless")
        self.btn_wireless_connect.setEnabled(True)
        self.lbl_conn_status.setText("Status: Disconnected")
        self.lbl_conn_status.setStyleSheet("color: #A9C2CF;")
        self.lbl_cal_status.setText("Connect and load a model to calibrate.")
        self.btn_mouse_toggle.setChecked(False)
        self.check_ready_state()

    def _reset_stream_state(self):
        with self._buffer_lock:
            self.data_buffer = np.zeros((self.num_channels, WINDOW_SIZE), dtype=np.float32)
            self.sample_ring = SampleRingBuffer(self.num_channels, WINDOW_SIZE)
        self.baseline_offsets = np.zeros(self.num_channels, dtype=np.float32)
        self.rf_valid_sample_count = 0
        self.rf_samples_since_submit = 0
        self.is_calibrated = False
        self.calibration_active = False
        self.rest_capture = []
        self.flex_capture = []

    # ------------------------------------------------------------- model
    def browse_model(self):
        start = os.path.join(os.path.dirname(_CODE_DIR), "trained_model")
        path, _ = QFileDialog.getOpenFileName(self, "Select Model", start if os.path.isdir(start) else "", MODEL_FILE_FILTER)
        if path:
            self.load_model_path(path)

    def load_model_path(self, path):
        """Load a .joblib, .bwmodel.json or .onnx model (see features_ml/model_runtime.py). Returns True on success."""
        try:
            model = load_model_file(path)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load model:\n{e}")
            return False
        self.loaded_model = model
        self.rf_window_samples = model.window_samples
        self.rf_stride_samples = model.stride_samples
        self.rf_model_input_channels = int(max(1, model.input_channels))
        self.rf_model_sample_rate = int(model.sample_rate)
        self.rf_class_names = list(model.class_names)
        self.rf_model_path = path
        self.rf_input_kind = model.input_kind
        self.rf_preprocessing_version = model.preprocessing_version
        self.model_expected_feature_count = model.feature_count or None
        self.inference_worker.load_runner(model)
        self.txt_model_path.setText(path)
        self.build_mapping_ui(self.rf_class_names)
        self.model_loaded = True
        # A calibration covers the EMG channels the model reads; a model that reads more needs a new one.
        if self.is_calibrated and self.calibrated_channels != self.model_emg_channels():
            self.is_calibrated = False
            self.preprocessor = None
            self.disable_mouse_control("Model changed: calibrate again")
        self.refresh_model_compatibility()
        if self.model_compatible and self.loaded_model.warnings:
            LOG.info("Model notes: %s", "; ".join(self.loaded_model.warnings))
        self.check_ready_state()
        if not self.model_compatible and self.is_connected:
            QMessageBox.warning(self, "Model Not Usable With This Connection", self.model_compatibility_message)
        return True

    def model_emg_channels(self):
        """EMG channels the loaded model reads (the rest of its input, if any, are IMU columns)."""
        emg = int(self.emg_channel_count or 0)
        if self.loaded_model is None:
            return emg
        return int(max(1, min(self.rf_model_input_channels, emg or self.rf_model_input_channels)))

    def refresh_model_compatibility(self):
        if self.loaded_model is None:
            self.model_compatible = False
            self.model_compatibility_message = "No model loaded."
            return
        acquisition = self.num_channels if self.is_connected else 0
        emg = self.emg_channel_count if self.is_connected else 0
        errors, warnings = check_compatibility(self.loaded_model, acquisition_channels=acquisition,
                                               emg_channels=emg, acquisition_rate=SAMPLE_RATE)
        self.model_compatible = not errors
        self.model_compatibility_message = "\n".join(errors) if errors else ("\n".join(warnings) or "Model compatible.")
        info = self.loaded_model.summary
        if errors:
            info += "\nNot usable: " + " ".join(errors)
        elif warnings:
            info += "\n" + " ".join(warnings)
        self.lbl_model_info.setText(info)
        self.lbl_model_info.setStyleSheet("color: #f57c00;" if errors else "color: #A9C2CF;")

    def build_mapping_ui(self, class_names):
        while self.map_form.count():
            item = self.map_form.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.mapping_combos = []
        self.class_action_map = {}

        for cls in class_names:
            combo = QComboBox()
            combo.addItems(MOUSE_ACTIONS)

            clower = cls.lower()
            if "up" in clower:
                combo.setCurrentText("Move Up")
            elif "down" in clower:
                combo.setCurrentText("Move Down")
            elif "left" in clower and "click" not in clower:
                combo.setCurrentText("Move Left")
            elif "right" in clower and "click" not in clower:
                combo.setCurrentText("Move Right")
            elif "double" in clower:
                combo.setCurrentText("Double Click")
            elif "right" in clower and "click" in clower:
                combo.setCurrentText("Right Click")
            elif "click" in clower or "fist" in clower:
                combo.setCurrentText("Left Click")
            else:
                combo.setCurrentText("Ignore")

            combo.currentTextChanged.connect(lambda text, c=cls: self.update_map(c, text))
            self.update_map(cls, combo.currentText())

            self.map_form.addRow(f"Gesture: {cls}", combo)
            self.mapping_combos.append(combo)

    def update_map(self, cls, action):
        self.class_action_map[cls] = action

    def check_ready_state(self):
        # Re-check when a connection changes what the stream supplies (CSV channels, or 8 EMG + 3 IMU).
        if self.model_loaded:
            self.refresh_model_compatibility()
        ready = self.model_loaded and self.is_connected and self.model_compatible
        self.btn_calibrate.setEnabled(ready and not self.calibration_active)
        control_ready = ready and self.is_calibrated
        self.btn_mouse_toggle.setEnabled(control_ready and HAS_PYAUTOGUI)
        if not control_ready and self.btn_mouse_toggle.isChecked():
            self.btn_mouse_toggle.setChecked(False)
        if ready and not self.is_calibrated:
            self.lbl_cal_status.setText("Ready to calibrate. Click Calibrate and follow the prompts.")
        elif not ready:
            self.lbl_cal_status.setText(self.model_compatibility_message if self.model_loaded and self.is_connected and not self.model_compatible else "Connect and load a model to calibrate.")

    # ---------------------------------------------------------- calibration
    def start_calibration_sequence(self):
        if not self.is_connected or self.calibration_active:
            return
        self.cal_rest_seconds = int(self.spin_rest_sec.value())
        self.cal_flex_seconds = int(self.spin_flex_sec.value())
        self.calibration_phases = [
            {"key": "rest", "name": "REST", "duration_ms": self.cal_rest_seconds * 1000,
             "instruction": "Keep your arm fully relaxed. Do not move."},
            {"key": "flex", "name": "FLEX", "duration_ms": self.cal_flex_seconds * 1000,
             "instruction": "Flex the target muscle steadily until this phase ends."},
        ]
        self.calibration_active = True
        self.is_calibrated = False
        self.rest_capture = []
        self.flex_capture = []
        self.current_cal_phase_idx = -1
        self.rf_valid_sample_count = 0
        self.rf_samples_since_submit = 0

        self.btn_calibrate.setEnabled(False)
        self.lbl_cal_status.setText("Calibrating - follow the on-screen prompts.")

        self.calibration_dialog = CalibrationDialog(self)
        self.calibration_dialog.btn_cancel.clicked.connect(self.cancel_calibration_sequence)
        self.calibration_dialog.show()

        self.begin_next_calibration_phase()

    def begin_next_calibration_phase(self):
        self.current_cal_phase_idx += 1
        if self.current_cal_phase_idx >= len(self.calibration_phases):
            self.finish_calibration_sequence()
            return
        phase = self.calibration_phases[self.current_cal_phase_idx]
        self.current_phase_key = phase["key"]
        self.current_phase_total_ms = phase["duration_ms"]
        self.current_phase_remaining_ms = phase["duration_ms"]
        if self.calibration_dialog:
            self.calibration_dialog.set_phase(phase["name"], phase["instruction"],
                                               self.current_phase_remaining_ms, self.current_phase_total_ms)
        self.calibration_timer.start(CAL_TICK_MS)

    def on_calibration_tick(self):
        if not self.calibration_active:
            self.calibration_timer.stop()
            return
        self.current_phase_remaining_ms -= CAL_TICK_MS
        phase = self.calibration_phases[self.current_cal_phase_idx]
        if self.calibration_dialog:
            self.calibration_dialog.set_phase(phase["name"], phase["instruction"],
                                               self.current_phase_remaining_ms, self.current_phase_total_ms)
        if self.current_phase_remaining_ms <= 0:
            self.calibration_timer.stop()
            self.begin_next_calibration_phase()

    def finish_calibration_sequence(self):
        self.calibration_timer.stop()
        self.calibration_active = False

        if len(self.rest_capture) == 0 or len(self.flex_capture) == 0:
            self.lbl_cal_status.setText("Calibration failed: no REST samples captured.")
            QMessageBox.warning(self, "Calibration Failed", "No REST samples were captured.")
            self.check_ready_state()
            if self.calibration_dialog:
                self.calibration_dialog.close()
                self.calibration_dialog = None
            return

        rest = np.vstack(self.rest_capture).astype(np.float32)  # (samples, channels)
        flex = np.vstack(self.flex_capture).astype(np.float32)
        emg_count = int(min(self.emg_channel_count, rest.shape[1]))
        # Electrodes the model does not read (e.g. channels 5-8 for a 4-channel model) must not block it.
        cal_count = int(min(self.model_emg_channels(), emg_count))
        try:
            self.calibration_profile = compute_calibration(rest[:, :cal_count], flex[:, :cal_count])
        except ValueError as exc:
            self.lbl_cal_status.setText(f"Calibration failed: {exc}")
            self.check_ready_state()
            return
        if not self.calibration_profile.valid:
            report = ", ".join(f"CH{i + 1} {q}" for i, q in enumerate(self.calibration_profile.quality))
            self.lbl_cal_status.setText("Calibration rejected: " + report)
            QMessageBox.warning(self, "Calibration Rejected", "Unsafe channel quality:\n" + "\n".join(self.calibration_profile.reasons))
            self.check_ready_state()
            return
        self.baseline_offsets = np.zeros(self.num_channels, dtype=np.float32)
        if emg_count > 0:
            self.baseline_offsets[:emg_count] = np.median(rest[:, :emg_count], axis=0).astype(np.float32)
        self.calibrated_channels = cal_count

        with self._buffer_lock:
            if self.sample_ring is not None:
                self.sample_ring.reset()
        self.rf_valid_sample_count = 0
        self.rf_samples_since_submit = 0
        # Rebuilt fresh so its rolling vote history can't span the calibration
        # boundary, but every user-tuned setting (confidence/margin/debounce/
        # click refractory) carries over instead of silently resetting to defaults.
        self.decision_engine = GestureDecisionEngine(
            min_confidence=self.spin_conf.value() / 100.0,
            min_margin=self.spin_margin.value() / 100.0,
            consecutive_required=self.spin_debounce.value(),
            refractory_s=self.spin_click_refractory.value(),
        )
        # Existing V3 models were trained on baseline-centered ADC values.
        # Activating V4 filtering/normalization without matching model metadata
        # would alter feature order/scale and invalidate those models.
        self.preprocessor = None
        if self.rf_preprocessing_version == PREPROCESSING_VERSION:
            cfg = PreprocessingConfig(sample_rate=SAMPLE_RATE)
            self.preprocessor = RealTimePreprocessor(cal_count, cfg, self.calibration_profile)
        self.is_calibrated = True

        summary = (
            f"Calibration complete.\n"
            f"Baseline (ADC): {np.array2string(self.baseline_offsets, precision=1)}\n"
            f"Channel quality: {', '.join(f'CH{i + 1} {q}' for i, q in enumerate(self.calibration_profile.quality))}\n"
            f"REST/FLEX duration: {self.cal_rest_seconds}s / {self.cal_flex_seconds}s"
        )
        self.lbl_cal_status.setText("Calibrated - live inference running.")
        if self.calibration_dialog:
            self.calibration_dialog.set_finished(summary)
            QTimer.singleShot(900, self._close_calibration_dialog)
        self.check_ready_state()

    def _close_calibration_dialog(self):
        if self.calibration_dialog:
            self.calibration_dialog.close()
            self.calibration_dialog = None

    def stop_calibration_if_running(self):
        if self.calibration_active:
            self.calibration_active = False
            self.calibration_timer.stop()
            self.current_phase_key = ""
        if self.calibration_dialog:
            self.calibration_dialog.close()
            self.calibration_dialog = None
        self.check_ready_state()

    def cancel_calibration_sequence(self):
        self.stop_calibration_if_running()
        self.lbl_cal_status.setText("Calibration canceled.")

    # ----------------------------------------------------------- streaming
    def apply_baseline(self, raw_batch_T):
        # raw_batch_T shape: (channels, samples)
        adjusted = np.ascontiguousarray(raw_batch_T, dtype=np.float32)
        emg_count = int(min(self.emg_channel_count, adjusted.shape[0]))
        if emg_count <= 0:
            return adjusted

        centered = adjusted[:emg_count, :] - self.baseline_offsets[:emg_count, np.newaxis]
        for ch in range(emg_count):
            near_rest = np.abs(centered[ch, :]) < BASE_ADAPT_GUARD
            if np.any(near_rest):
                mean_err = float(np.mean(centered[ch, near_rest]))
                self.baseline_offsets[ch] += BASE_ADAPT_ALPHA * mean_err

        adjusted[:emg_count, :] = adjusted[:emg_count, :] - self.baseline_offsets[:emg_count, np.newaxis]
        return adjusted

    @staticmethod
    def _unpack_stream_payload(payload):
        """(samples with gap rows removed, missing packets before them, arrival time).

        Receivers send dicts (main.py format: NaN gap rows with valid == 0, packet_gap, gap_frames);
        SampleBatch and plain arrays are still accepted."""
        if isinstance(payload, dict):
            batch = np.asarray(payload.get("batch", []), dtype=np.float32)
            gap = int(payload.get("packet_gap") or 0)
            gap_frames = int(payload.get("gap_frames") or 0)
            if gap_frames > 0:
                gap = max(gap, -(-gap_frames // WIRELESS_FRAMES_PER_PACKET))
            if payload.get("restart"):
                gap = max(gap, 1)
            valid = payload.get("valid")
            if valid is not None and batch.ndim == 2 and len(valid) == batch.shape[0] and not np.all(valid):
                batch = batch[np.asarray(valid, dtype=bool)]
            arrival = payload.get("host_received_monotonic") or time.monotonic()
            return batch, gap, float(arrival)
        if isinstance(payload, SampleBatch):
            return np.asarray(payload.samples, dtype=np.float32), int(payload.gap_before or 0), payload.host_received_monotonic
        return np.asarray(payload, dtype=np.float32), 0, time.monotonic()

    def on_stream_batch(self, payload):
        batch, gap, arrival = self._unpack_stream_payload(payload)
        if self.sample_ring is None or batch.ndim != 2:
            return
        self.last_batch_received_monotonic = arrival
        if gap:
            # No synthetic EMG is inserted.  Resetting the valid count forces a
            # fully observed window after any gap; large gaps additionally block
            # control immediately until a clean window has accumulated.
            self.rf_valid_sample_count = 0
            self.rf_samples_since_submit = 0
            with self._buffer_lock:
                self.sample_ring.reset()
            if gap > MAX_INFERENCE_PACKET_GAP:
                self.stream_invalid_until = time.monotonic() + (self.rf_window_samples / SAMPLE_RATE)
            LOG.warning("Stream gap: %d packet(s); inference window invalidated", gap)
        if batch.shape[0] == 0 or batch.shape[1] != self.num_channels:
            return

        if self.calibration_active:
            if self.current_phase_key == "rest":
                self.rest_capture.append(batch.copy())
            elif self.current_phase_key == "flex":
                self.flex_capture.append(batch.copy())
            return

        if not self.is_calibrated:
            return

        raw_T = batch.T  # (channels, samples)
        cal = int(self.calibrated_channels)
        if self.preprocessor is not None and cal > 0:
            processed_emg = self.preprocessor.process(batch[:, :cal]).T
            centered = raw_T.copy()
            centered[:cal] = processed_emg
        elif self.rf_preprocessing_version == RAW_ADC_PREPROCESSING:
            centered = np.ascontiguousarray(raw_T, dtype=np.float32)       # the model was trained on raw ADC counts
        else:
            centered = self.apply_baseline(raw_T)
        num_new = centered.shape[1]

        ring_started = time.perf_counter_ns()
        with self._buffer_lock:
            # One write per sample batch; no O(WINDOW_SIZE) shift/copy.
            self.sample_ring.append(centered.T, discontinuity=False)
        self.pipeline_profiler.record_ns("buffer_append", ring_started)
        self.rf_valid_sample_count = self.sample_ring.sample_count
        self.rf_samples_since_submit += num_new

        model_ch = int(max(1, self.rf_model_input_channels))
        if (self.rf_samples_since_submit >= self.rf_stride_samples
                and self.sample_ring.has_window(self.rf_window_samples)
                and self.num_channels >= model_ch):
            self.rf_samples_since_submit = 0
            with self._buffer_lock:
                # A single final chronological copy is required by sklearn/FFT.
                full = self.sample_ring.latest(self.rf_window_samples)
            win = np.ascontiguousarray(full[:, :model_ch])
            profile = self.calibration_profile
            # The signal check covers the EMG channels the model reads (IMU columns are not EMG).
            if profile is not None and len(profile.quality) == cal and cal > 0:
                quality = assess_signal_quality(full[:, :cal], profile)
            else:
                quality = SignalQuality("SIGNAL_POOR", [], "uncalibrated")
            self.last_signal_quality = quality
            if quality.state != "GOOD" or time.monotonic() < self.stream_invalid_until:
                self.disable_mouse_control("Signal quality or packet continuity failed")
                self.update_diagnostics(quality)
                return
            self.update_diagnostics(quality)
            self.inference_worker.submit_window(win)

    # --------------------------------------------------------- prediction
    def update_diagnostics(self, quality=None, inference_ms=None):
        quality = quality or self.last_signal_quality
        q = quality.state if quality else "WAITING"
        channel_text = ""
        if quality and quality.channel_states:
            channel_text = " | " + ", ".join(f"CH{i + 1} {s}" for i, s in enumerate(quality.channel_states))
        packet = "n/a"
        stats = getattr(self.serial_worker, "stats", None)
        if stats is not None and (isinstance(self.serial_worker, WirelessStreamWorker) or getattr(self.serial_worker, "binary", False)):
            packet = f"{stats.packet_loss_percent:.2f}% (jitter {stats.jitter_ms:.1f} ms)"
        latency = f" | inference {inference_ms:.1f} ms" if inference_ms is not None else ""
        calibration = "VALID" if self.is_calibrated else "NOT VALID"
        self.lbl_diagnostics.setText(f"Signal: {q} | Calibration: {calibration} | Packet loss: {packet}{latency}{channel_text}")

    def on_inference_error(self, message):
        LOG.error("Model inference failed: %s", message)
        self.disable_mouse_control("Model inference error")
        self.lbl_prediction.setText("UNKNOWN")
        self.lbl_status.setText("Status: Model error; mouse disabled")

    def on_prediction_ready(self, label, conf, margin, inference_ms):
        conf_pct = (conf * 100.0) if conf is not None else None

        self.lbl_prediction.setText(label.upper())
        self.lbl_conf.setText(f"Conf: {conf_pct:.1f}%" if conf_pct is not None else "Conf: unavailable")
        quality_good = self.last_signal_quality is not None and self.last_signal_quality.state == "GOOD"
        self.decision_engine.min_confidence = self.spin_conf.value() / 100.0
        # Training names the rest class "rest"; the safety gate treats only REST as rest.
        decision = self.decision_engine.update("REST" if is_rest_label(label) else label, conf, margin, quality_good)
        self.update_diagnostics(inference_ms=inference_ms)

        if not decision.action_allowed or self.class_action_map.get(label) == "Ignore":
            self.lbl_prediction.setStyleSheet("color: #6F8A99;")
            return

        self.lbl_prediction.setStyleSheet("color: #3B9797;")

        if self.mouse_control_active:
            action = self.class_action_map.get(label, "Ignore")
            if "Click" in action and not self.decision_engine.trigger_click_once():
                return
            self.execute_mouse_action(action)

    # --------------------------------------------------------------- mouse
    def toggle_mouse_control(self, checked):
        self.mouse_control_active = checked and HAS_PYAUTOGUI and self.is_connected and self.is_calibrated and self.model_compatible
        if checked:
            self.btn_mouse_toggle.setText("STOP MOUSE CONTROL")
            self.btn_mouse_toggle.setStyleSheet("background-color: #BF092F; font-size: 16px; padding: 12px;")
        else:
            self.btn_mouse_toggle.setText("ENABLE MOUSE CONTROL")
            self.btn_mouse_toggle.setStyleSheet("background-color: #2e7d32; font-size: 16px; padding: 12px;")

    def disable_mouse_control(self, reason):
        """Single fail-safe path used for model, link, packet, and quality failures."""
        if self.mouse_control_active:
            LOG.warning("Mouse control disabled: %s", reason)
        self.mouse_control_active = False
        if self.btn_mouse_toggle.isChecked():
            self.btn_mouse_toggle.setChecked(False)
        self.lbl_status.setText(f"Status: {reason}")

    def set_performance_target(self, target_id, center_x, center_y, radius):
        """Open a performance-logging trial when an experiment displays a target."""
        self.performance_logger.set_target(target_id, center_x, center_y, radius)

    def execute_mouse_action(self, action):
        if action == "Ignore":
            return
        speed = self.spin_speed.value()
        now = time.time()
        try:
            if action == "Move Up":
                pyautogui.move(0, -speed)
            elif action == "Move Down":
                pyautogui.move(0, speed)
            elif action == "Move Left":
                pyautogui.move(-speed, 0)
            elif action == "Move Right":
                pyautogui.move(speed, 0)
            if action in ("Move Up", "Move Down", "Move Left", "Move Right"):
                cursor = pyautogui.position()
                self.performance_logger.log_movement(cursor.x, cursor.y, action)
            elif "Click" in action:
                if now - self.last_click_time > self.spin_cooldown.value():
                    if action == "Left Click":
                        pyautogui.click(button="left")
                    elif action == "Right Click":
                        pyautogui.click(button="right")
                    elif action == "Double Click":
                        pyautogui.doubleClick()
                    self.last_click_time = now
                    cursor = pyautogui.position()
                    self.performance_logger.log_click(cursor.x, cursor.y, action)
        except pyautogui.FailSafeException:
            self.btn_mouse_toggle.setChecked(False)
            QMessageBox.critical(self, "Safety Triggered", "Mouse hit the screen corner. Control disabled for safety.")

    # ------------------------------------------------------------- window
    def closeEvent(self, event):
        self.disconnect_stream()
        if self.inference_worker:
            self.inference_worker.stop()
        self.performance_logger.stop()
        if self._lab_suite_window is not None:
            self._lab_suite_window.close()
        event.accept()


if __name__ == "__main__":
    configure_high_dpi()
    app = QApplication(sys.argv)
    window = MouseControllerApp()
    window.show()
    sys.exit(app.exec_())
