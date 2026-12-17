# Phase 0: Repository audit and baseline (Rust migration)

Branch: `Rust` at `b96a5d0`. Audited 2026-12-16. No source files changed in this phase.

## Baseline

| Item | Result |
|---|---|
| `pytest` (code/.venv, Python 3.12, `QT_QPA_PLATFORM=offscreen`) | **96 passed, 12 subtests passed** (64 s) |
| Machine | macOS arm64 (Apple Silicon) |
| NumPy / SciPy / scikit-learn | 2.5.4 / 1.18.1 / 1.9.1 |
| Rust toolchain (`cargo`, `rustc`, `maturin`) | **Not installed** |
| `torch`, `onnx`, `skl2onnx`, `numba` in venv | Not installed (numba path falls back to pure Python) |

Command used:

```bash
cd code && QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

## The code differs from `new_version.md` in six places

The code is the real contract: deployed `.joblib` models were trained on what the code computes.
Each Rust port must match the **code**, not the description in the plan.

| # | Plan says | Code actually does | Where |
|---|---|---|---|
| 1 | 231-D tail = N(N-1)/2 pairwise **covariances** | Pairwise **Pearson correlations** (`np.corrcoef`), with dead channels (std <= 1e-8) zeroed and diagonal forced to 1 | `rf_features.py:183-200` |
| 2 | BWIM v2 frame = 48 bytes | **v1** frame = 48 bytes (u32 timestamps, 3-byte pad). **v2** frame = **56 bytes** (u64 `frame_ts`/`imu_ts`, `fresh` u8, `flags` u8, `reserved` u16). v1 header 12 B, v2 header 28 B (adds 4 device counters + flags) | `emg_v4_core.py:342-401` |
| 3 | Causal IIR **Butterworth** bandpass via biquads | One-pole high-pass 20 Hz -> one-pole low-pass 220 Hz -> RBJ notch 50 Hz Q=30, all in float64 state, per-sample | `emg_v4_core.py:141-192` |
| 4 | Confidence 0.75, 60% majority vote, 250 ms click debounce | `GestureDecisionEngine` defaults: min_confidence **0.65**, min_margin **0.10**, vote window 5 (plain most-common, no 60% rule), **3 consecutive** windows, click refractory **0.8 s**. GUI default 65% (`GESTURE_MIN_CONFIDENCE_DEFAULT`) | `emg_v4_core.py:266-298`, `mouse_controller.py:119-120` |
| 5 | Parity gate `max_abs_diff < 1e-5` | Impossible as an absolute bound: features reach ~5e4 (IEMG) in float32. Python's own optimized extractor already differs from the legacy one by **1.5e-5**. Use `np.allclose(rust, py, rtol=1e-5, atol=1e-5)` per feature, plus exact equality on the integer counts (ZC/SSC/WAMP) | measured |
| 6 | Mouse app thresholds fixed | Confidence, margin, debounce count and refractory are user-tunable spin boxes in `mouse_controller.py` (lines 961-990, 1531-1535); the Rust mouse must take them as config | `mouse_controller.py` |

## Exact contracts to reproduce

### `rf_features.extract_window_features_legacy(window, sample_rate=500) -> float32[15N + N + N(N-1)/2]`

- Input cast to float32; if `rows < cols` the window is transposed (samples x channels).
- Each channel is mean-centred (float32) before every feature.
- Per channel, in order: `mav, rms, iemg, var, wl, zc, ssc, wamp, mean_hz, median_hz, peak_hz, spec_entropy, bp20_60, bp60_120, bp120_220`.
- Thresholds (on centred signal): **ZC** sign change *and* `|x[i]-x[i+1]| >= 10.0`; **SSC** `(s1*s2) > 0` and `|s1|+|s2| >= 8.0`; **WAMP** `|dx| >= 12.0`.
- Spectrum: re-centre, `np.hanning(n)` (float32), `|rfft|^2`, bins at `rfftfreq(n, 1/fs)`, kept where `20 <= f <= 220`. `total = sum + 1e-9`.
  Median = first bin where cumsum >= 0.5 x total. Entropy = `-sum(p log2(p+1e-12)) / log2(len(p)+1e-9)`.
  Bands are `[lo, hi)` in percent of total. If `n < 8` or no bins in range, all seven spectral values are 0.
- Then `rms_i / (mean(rms) + 1e-9)` for each channel.
- Then upper-triangle correlations `(a<b)` in row-major order.
- 11 channels (8 EMG + 3 IMU) -> 165 + 11 + 55 = **231**.

### `emg_v4_core.RealTimePreprocessor` (per sample, float64 state, output float32)

```
centered = x - rest_baseline
dt = 1/fs
hp_a = 1 / (1 + 1/(2*pi*20*dt));  hp = hp_a*(hp_prev + centered - x_prev)
lp_a = dt / (1/(2*pi*220) + dt);   lp = lp_prev + lp_a*(hp - lp_prev)
w0 = 2*pi*50/fs; alpha = sin(w0)/(2*30)
b = [1, -2cos w0, 1]/(1+alpha); a1 = -2cos w0/(1+alpha); a2 = (1-alpha)/(1+alpha)
y = b0*lp + z1; z1 = b1*lp - a1*y + z2; z2 = b2*lp - a2*y    (transposed DF-II)
out = y / activation_scale   (unless normalization == "none")
```

Rejects non-finite input with `ValueError`. State persists across `process()` calls.

### `emg_v4_core.compute_calibration(rest, flex, min_samples=250, dead_std=1e-3, rest_noise_limit=80.0, min_activation_ratio=1.25, saturation_limit=65534.0)`

Baseline = per-channel median of REST. Quality checks in order: INVALID (NaN/Inf) -> SATURATED -> DEAD -> NOISY (rest std > 80) -> WEAK (flex RMS < max(1.25 x rest RMS, 2e-3)) -> GOOD. `activation_scale = max(flex_rms, 1e-6)`.

### Gap integrity (`StreamAssembler`, `segments_to_payload`)

- `PacketSequencer`: reorder buffer `max_pending=5`, `max_wait_s=0.050`; uint32 wrap; late window 1000 packets, beyond that = device restart; duplicates tracked in a 256-entry ring.
- Gaps detected from both packet sequence and frame-ID jumps; capped at 5,000,000 frames.
- Gap rows: NaN in all 11 columns, `valid=0`, exact frame IDs, `-1` timestamps/IMU IDs, `host_received_s = NaN`; packet numbers filled only when frames divide evenly per packet, else -1.
- v1 timestamps are unwrapped (u32 -> monotonic i64); v2 are already u64.

### Transport

- UDP data port 5000, control port 5001, HMAC-SHA256 hex of the command with the secret from `device_secret.json` (`main.py:877`, `mouse_controller.py:134`).
- USB: COBS + CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) little-endian, frame terminator `0x00`, max 2048 bytes; text lines containing `|` are ignored (`INFO|...` kept).
- Simulator: `socket://127.0.0.1:7000`. Game mirror: UDP 5005.

### Call sites that a Rust backend must keep working

- `rf_features.extract_window_features`: `main.py:114`, `mouse_controller.py:580`, `ml_models.py:275,279,675`, `realtime_pipeline.py:18`.
- `RealTimePreprocessor`, `compute_calibration`, `GestureDecisionEngine`: `mouse_controller.py:843,1508,1531,1543`.
- `StreamAssembler`, `UsbFrameDecoder`, `parse_bwim_packet`: `main.py:103,637`; tests in `tests/test_sequencing.py`.

## Before Phase 1

1. Install Rust on this Mac: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`, then `.venv/bin/pip install maturin`.
2. Confirm the six differences above are resolved in favour of the code.
