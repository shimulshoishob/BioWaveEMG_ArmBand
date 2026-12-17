# Phase 4: Standalone Rust mouse controller (`biowave_mouse`)

Status: done. `biowave_mouse` is a single 1.4 MB program. It receives the armband stream, runs the
mouse app's whole pipeline natively, and moves the cursor. Training still happens in Python; every
trained model is now also exported in a form the Rust program loads.

> **Update (2026-12-17):** `mouse_controller.py` has since been updated for firmware 2.x as well: BWIM v2
> over Wi-Fi and USB (binary, COBS + CRC), gap rows, one-socket signed commands, HELLO / INFO with the rate
> field, a background keepalive, and loading of `.joblib`, `.bwmodel.json` or `.onnx` through
> `code/features_ml/model_runtime.py` (Rust forest for Random Forest / Extra Trees). Its signal check now
> uses the model's EMG channels, so differences 1 and 2 below no longer apply. Tests:
> `code/tests/test_mouse_controller.py`.

```
UDP / USB (BWIM v1+v2, gap rows) -> causal filter (v2) or adaptive baseline (legacy) -> ring buffer
 -> every stride, once a gap-free window exists: signal quality -> 231 features -> model
 -> confidence + margin gate -> 5-window vote -> N consecutive -> click refractory + cooldown -> cursor
```

## Files

| File | What it is |
|---|---|
| `code/features_ml/model_export.py` | Writes `*.bwmodel.json` (classes, window, stride, channels, preprocessing, probability-column mapping and, for Random Forest / Extra Trees, every tree) and `*.onnx` next to a `.joblib`. Never raises. Command line: `python model_export.py model.joblib` |
| `code/apps/main.py` | `_save_training_run` calls the exporter after `joblib.dump`; the result is stored as `rust_export` in the run's results (failures are logged, training is never affected) |
| `EMG_1D_CNN/1D_ResNet.ipynb` | New last cell: exports the ResNet to ONNX (raw ADC in, StandardScaler and softmax inside the graph) plus a `.bwmodel.json`, and checks ONNX Runtime against PyTorch |
| `rust_core/biowave_core/src/model.rs` | Loads `.bwmodel.json`; native forest `predict_proba`; label/confidence/margin rules of `InferenceWorker` |
| `rust_core/biowave_core/src/gating.rs` | `DecisionEngine` (= `GestureDecisionEngine`), `SampleRing` (= `SampleRingBuffer`), `BaselineTracker` (= `apply_baseline`), `assess_signal_quality` |
| `rust_core/biowave_core/src/lib.rs` | Python API for the parity tests: `ForestModel`, `DecisionEngine`, `SampleRing`, `BaselineTracker`, `assess_signal_quality` |
| `rust_core/biowave_mouse/` | The program: `main.rs` (command line, console, Wi-Fi/USB, cursor), `pipeline.rs` (signal path), `classifier.rs` (forest or ONNX), `control.rs` (CHALLENGE/START/PING/STOP), `build.rs` (macOS ONNX link fix) |
| `code/tests/test_rust_parity_mouse.py` | Parity gate (11 tests) |
| `code/benchmarks/rust_mouse_e2e.py` | End-to-end check: synthetic armband over UDP into `biowave_mouse --listen --dry-run` |

## Behaviour kept from `mouse_controller.py`

- Same defaults: confidence 65 %, margin 10 %, 3 consistent windows, 5-window vote, click refractory 0.8 s,
  click cooldown 1.0 s, 30 px steps, REST/FLEX 3 s each. All can be changed on the command line, within the
  same ranges as the app's spin boxes.
- Same automatic gesture-to-action mapping (up, down, left, right, double, right click, click/fist, else
  Ignore); `--map CLASS=ACTION` overrides it.
- Same calibration: REST/FLEX capture, at least 250 samples each, verdicts, rejection of unsafe channels,
  REST median as the baseline, fresh decision engine afterwards.
- Same preprocessing choice from the model's metadata: `v2` = causal filter + activation scaling on EMG,
  anything else = legacy adaptive baseline.
- Same gap rule: any gap requires a full new 1,000-sample ring before the next window; a gap of more than
  1 packet also blocks control for one window length.
- Same safety: mouse control starts **off** and the user turns it on (Enter, in place of the button); a
  quality or continuity failure turns it off; a cursor parked in a screen corner turns it off (pyautogui's
  fail-safe); `--dry-run` prints actions instead of moving.
- Same Wi-Fi control plane: CHALLENGE, HMAC-signed START with this computer's IP and port 5000, PING every
  2 s, STOP on exit (including Ctrl+C). The key comes from `--key`, `BIOWAVE_DEVICE_KEY` or
  `code/device_secret.json`; the placeholder key is refused, as in `main.py`.

## Differences from `mouse_controller.py` (deliberate)

1. **Receives BWIM v2 and gap rows.** The Python mouse app only accepts v1 packets of 252 bytes over Wi-Fi and
   CSV text over USB. `biowave_mouse` uses the Phase 3 receiver (v1 + v2, reordering, Valid=0 gap rows) for
   both Wi-Fi and USB (921,600 baud binary, as `main.py`).
2. **Signal quality is judged on the EMG columns.** Found while porting: the Python app passes all model
   columns to `assess_signal_quality`, but its calibration profile has only the 8 EMG channels. Any model
   that includes the 3 IMU columns (every 231-feature model) therefore gets `SIGNAL_POOR` on every window,
   so mouse control switches itself off. The Rust program checks the model's EMG columns against the EMG
   profile. The Python app is not changed; tell me if you want the same fix there.
3. **Runs window models (1D CNN / ResNet) through ONNX** when built with `--features onnx`. The Python
   mouse app always computes features, so it cannot run them.

## Parity results

| Check | Result |
|---|---|
| Native forest vs scikit-learn `predict_proba` (Random Forest, Extra Trees; integer and string classes; 240 windows plus perturbed copies that test every threshold) | Max difference below 1e-12 |
| Label, confidence and margin vs the real `InferenceWorker` (int classes, string classes, unmapped classes, out-of-range class lists) | Identical |
| `DecisionEngine` vs `GestureDecisionEngine`: 200 random settings x 120 windows, including clicks and vote ties | Identical states, permissions and click decisions |
| `SampleRing` vs `SampleRingBuffer`: 50 random sizes, gaps and window reads | Identical |
| Baseline tracker vs `apply_baseline` (1, 4 and 8 EMG channels, 80 batches each) | Bit-identical output and offsets |
| `assess_signal_quality`: 300 random windows and profiles (dead, noisy, saturated, NaN) | Identical states and reasons |
| CNN export (`CNN1DClassifier`) through ONNX Runtime vs PyTorch | Max difference 3e-8 |
| ResNet notebook export cell (run on a synthetic dataset) | ONNX vs PyTorch 6e-8 |

End to end (`benchmarks/rust_mouse_e2e.py`): the program receives the synthetic stream, calibrates
(all channels GOOD), produces Move Up on the UP gesture and rate-limited Left Clicks on LEFT_CLICK, stops
producing actions after packet loss, sends nothing when control is off, and exits cleanly on `q`.
The same run works with a scikit-learn pipeline (ONNX) and with the exported ResNet.

Full suite:

| Mode | Result |
|---|---|
| Rust (default) | 141 passed |
| `BIOWAVE_RUST_USB=1` | 141 passed |
| `BIOWAVE_DISABLE_RUST=1` | 125 passed, 16 skipped |
| Extension not installed | 96 passed, 45 skipped (Phase 0 baseline) |

Rust: 25 unit tests pass; `cargo clippy --workspace --all-targets` and `--features onnx` are clean. All four
apps start.

## Size and speed

| | Python mouse app | `biowave_mouse` |
|---|---|---|
| Per window: features + 60-tree forest | 2.35 ms | 0.018 ms |
| Per window: features + 150-tree forest | 4.39 ms | 0.021 ms |
| In the running program (window -> decision, median / p95) | | 0.14 ms / 0.17 ms |
| 1D ResNet per window (ONNX, CPU) | not supported | 2.9 ms |
| Program size | Python + PyQt + NumPy + scikit-learn | 1.4 MB (28 MB with `--features onnx`) |

## Using it

1. Train as usual in `main.py`. Next to `..._model.joblib` you now get `..._model.bwmodel.json` (and `.onnx`).
   For older models: `python code/features_ml/model_export.py path/to/model.joblib`.
2. Run (dry run first: it prints the actions without moving the cursor):

```bash
rust_core/target/release/biowave_mouse --model trained_model/<name>_model.bwmodel.json --wifi 192.168.4.1 --dry-run
```

3. Type `c` + Enter and follow REST/FLEX, then press Enter to turn mouse control on and off; `q` + Enter or
   Ctrl+C quits (the stream is stopped on the device). `--usb /dev/cu.usbserial-XXXX` (macOS) or `--usb COM5`
   (Windows) instead of `--wifi`; `--help` lists every option.

On macOS the terminal needs Accessibility permission (System Settings > Privacy & Security > Accessibility)
to move the cursor; the program says so if it is missing.

## Build and test

macOS, from `rust_core/`:

```bash
cargo build --release -p biowave_mouse
cargo test --workspace
cargo build --release -p biowave_mouse --features onnx
```

then from `code/`:

```bash
.venv/bin/python -m maturin develop --release -m ../rust_core/biowave_core/Cargo.toml
.venv/bin/python -m pytest -q
.venv/bin/python benchmarks/rust_mouse_e2e.py
```

Windows (PowerShell), from `rust_core\`:

```powershell
cargo build --release -p biowave_mouse
cargo test --workspace
cargo build --release -p biowave_mouse --features onnx
```

then from `code\`:

```powershell
.venv\Scripts\python -m maturin develop --release -m ..\rust_core\biowave_core\Cargo.toml
.venv\Scripts\python -m pytest -q
.venv\Scripts\python benchmarks\rust_mouse_e2e.py
```

The program is `rust_core\target\release\biowave_mouse.exe`. The ONNX build downloads ONNX Runtime once
at build time (on macOS it is linked into the program; not yet tried on Windows). Windows Firewall may ask
once to allow incoming UDP on port 5000.

## Not done in this phase, and why

- **Not yet run on the real armband or a real cursor.** Everything above used synthetic streams and
  `--dry-run`. First real run: `--dry-run`, then without it.
- **No GUI.** The plan asked for a standalone program; the console replaces the buttons. A small window can
  come later if wanted.
- ~~The Python mouse app is unchanged~~: updated on 2026-12-17 (see the note at the top).
- New Python packages in `code/.venv` for the export: `skl2onnx`, `onnx`, `onnxruntime` (not added to
  `requirements.txt`; the export skips ONNX cleanly without them).
