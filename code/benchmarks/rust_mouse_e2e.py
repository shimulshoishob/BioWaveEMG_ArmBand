"""End-to-end check of the Rust mouse program: a synthetic armband streams BWIM v2 over UDP
to ``biowave_mouse --listen --dry-run``, which is calibrated, enabled and driven through UP and
LEFT_CLICK gestures and a lossy stretch. Takes about 20 s (the stream runs in real time).

    cargo build --release -p biowave_mouse          (in rust_core/)
    python benchmarks/rust_mouse_e2e.py             (in code/)
    python benchmarks/rust_mouse_e2e.py lr          (needs a --features onnx build: ONNX path)
    python benchmarks/rust_mouse_e2e.py path:X.bwmodel.json   (any exported model)
"""

# code/ is split into folders (apps, core_engine, features_ml, recording_study, look); make them importable.
import os as _os, sys as _sys
_CODE_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _sub in ("look", "recording_study", "features_ml", "core_engine", "apps"):
    if _os.path.join(_CODE_DIR, _sub) not in _sys.path:
        _sys.path.insert(1, _os.path.join(_CODE_DIR, _sub))

import os, socket, subprocess, sys, tempfile, threading, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from emg_v4_core import BWIM_V2_HEADER, FRAME_DTYPE_V2
from rf_features import extract_window_features_legacy
from sklearn.ensemble import RandomForestClassifier
import joblib, model_export

ROOT = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(ROOT, "rust_core", "target", "release", "biowave_mouse" + (".exe" if os.name == "nt" else ""))
if not os.path.exists(BIN):
    sys.exit(f"{BIN} not found: run `cargo build --release -p biowave_mouse` in rust_core/ first")
OUT = tempfile.mkdtemp(prefix="biowave_e2e_")
rng = np.random.default_rng(0)
GEST = {"REST": None, "UP": 0, "LEFT_CLICK": 3}

def emg_block(n, gesture, base=2048.0):
    x = base + rng.normal(0, 3, size=(n, 8))
    ch = GEST.get(gesture)
    if gesture == "FLEX":
        x += rng.normal(0, 60, size=(n, 8))
    elif ch is not None:
        x[:, ch] += rng.normal(0, 150, size=n); x[:, (ch + 1) % 8] += rng.normal(0, 60, size=n)
    return np.clip(np.round(x), 0, 4095)

def imu_block(n):
    return rng.normal(0, 0.2, size=(n, 3))

# Train a legacy-preprocessing (baseline-centred) 11-channel model.
X, y = [], []
for k, g in enumerate(["REST", "UP", "LEFT_CLICK"]):
    for _ in range(150):
        w = np.hstack([emg_block(100, g) - 2048.0, imu_block(100)]).astype(np.float32)
        X.append(extract_window_features_legacy(w)); y.append(k)
KIND = sys.argv[1] if len(sys.argv) > 1 else "rf"
if KIND == "lr":
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(np.vstack(X), y)
else:
    model = RandomForestClassifier(n_estimators=60, random_state=0, n_jobs=1).fit(np.vstack(X), y)
art = {"model": model, "class_names": ["REST", "UP", "LEFT_CLICK"], "window_samples": 100, "stride_samples": 25,
       "input_channels": 11, "sample_rate": 500, "preprocessing_version": "legacy-baseline-v1"}
jl = os.path.join(OUT, "e2e_model.joblib"); joblib.dump(art, jl)
st = model_export.export_artifact(art, jl, onnx=(KIND == 'lr'))
if KIND.startswith("path:"):
    st = {"bwmodel": KIND[5:]}
print('export', st)
port = 5600 + int(rng.integers(0, 300))
proc = subprocess.Popen([BIN, "--model", st["bwmodel"], "--listen", "--port", str(port), "--dry-run"],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
lines = []
threading.Thread(target=lambda: [lines.append(l) for l in proc.stdout], daemon=True).start()
time.sleep(0.5)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
seq, fid, ts = 0, 0, 10_000_000_000

def send(gesture, seconds, drop_every=0):
    global seq, fid, ts
    t_next = time.monotonic()
    for i in range(int(seconds * 100)):
        frames = np.zeros(5, dtype=FRAME_DTYPE_V2)
        frames["frame_id"] = np.arange(fid, fid + 5); frames["imu_id"] = frames["frame_id"]
        frames["frame_ts"] = ts + 2000 * np.arange(5, dtype=np.uint64); frames["imu_ts"] = frames["frame_ts"]
        frames["emg"] = emg_block(5, gesture); frames["imu"] = imu_block(5); frames["fresh"] = 1
        pkt = BWIM_V2_HEADER.pack(b"BWIM", 2, 5, FRAME_DTYPE_V2.itemsize, seq, 0, 0, 0, 0, 0) + frames.tobytes()
        if not (drop_every and i % drop_every == drop_every - 1):
            sock.sendto(pkt, ("127.0.0.1", port))
        seq += 1; fid += 5; ts += 10_000
        t_next += 0.01
        time.sleep(max(0.0, t_next - time.monotonic()))

def cmd(c):
    proc.stdin.write(c + "\n"); proc.stdin.flush()

send("REST", 1.0)
cmd("c")
send("REST", 3.2)
send("FLEX", 3.2)
send("REST", 0.5)
cmd("")                       # mouse control ON (dry run)
send("REST", 2.5)
send("UP", 2.0)
send("REST", 1.0)
send("LEFT_CLICK", 2.0)
send("REST", 1.0)
send("UP", 2.0, drop_every=40)   # packet loss: control must switch off
cmd("q")
proc.wait(timeout=10)
time.sleep(0.2)
out = "".join(lines)
print(out)
print("exit code", proc.returncode)
if KIND == "rf":
    checks = {"calibrated": "Calibration complete" in out, "moved up": "Move Up" in out,
              "clicked": "Left Click" in out and out.count("[dry-run] Left Click") <= 3,
              "clean exit": proc.returncode == 0 and "Stopped." in out}
    print(checks)
    sys.exit(0 if all(checks.values()) else 1)
sys.exit(proc.returncode)
