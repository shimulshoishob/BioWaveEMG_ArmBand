# Phase 3: BWIM receive thread and Valid=0 gap engine in Rust

Status: done. `main.py`'s Wi-Fi receiver runs on a Rust OS thread by default; the Rust USB
receiver is built and tested but **opt-in** (`BIOWAVE_RUST_USB=1`) until it has been run on the armband.

## Files

| File | What it is |
|---|---|
| `rust_core/biowave_core/src/bwim_protocol.rs` | BWIM v1/v2 parser, CRC-16/CCITT-FALSE, COBS, USB frame decoder, HMAC-SHA256 `sign_message` |
| `rust_core/biowave_core/src/ring_buffer/gap_engine.rs` | `PacketSequencer`, `StreamAssembler`, v1 timestamp unwrap, `segments_to_payload` (gap rows) |
| `rust_core/biowave_core/src/ring_buffer/ingest.rs` | Receive threads (UDP, USB serial), lock-free SPSC hand-off (`rtrb`), transport stats |
| `rust_core/biowave_core/src/lib.rs` | Python API: `parse_bwim_packet`, `crc16_ccitt`, `cobs_encode/decode`, `encode_usb_frame`, `sign_message`, `UsbFrameDecoder`, `StreamAssembler`, `Ingest.udp(...)`, `Ingest.usb(...)` |
| `code/core_engine/emg_v4_core.py` | Adds `NATIVE_INGEST` and `NATIVE_USB_INGEST` switches (no other change) |
| `code/apps/main.py` | `WirelessStreamWorker` and `SerialWorker` binary mode try Rust first and fall back to their original loops (kept as `_run_python` / `_run_binary_python`); `PacketTracer.observe_native` |
| `code/tests/test_rust_parity_ingest.py` | Parity gate (12 tests) |

## Protocol facts the port follows (from the code, not the plan)

- **v1**: 12-byte header, 48-byte frames, u32 timestamps (unwrapped to i64 on the host).
- **v2**: 28-byte header (adds queue drops, acquisition overruns, send failures as u32; Wi-Fi reconnects and flags as u16), **56-byte** frames with u64 timestamps, a flags byte (bit 0 = late) and u16 reserved.
- Reorder buffer: 5 packets / 50 ms; 1,000-packet late window; device restarts detected from sequence or frame-ID going backwards.
- Gap rows: NaN in all 11 channels, `valid = 0`, exact frame IDs, `-1` timestamps and IMU IDs, `NaN` host time; packet numbers filled only when the missing frames divide evenly over the missing packets.

## How it is wired (zero-risk)

- The Rust thread does what the Python loop did: drain the socket, decode, sequence, merge for 20 ms, hand over one payload dict with **the same keys, dtypes and shapes**.
- Datagrams that are not BWIM (headerless legacy frames, junk) are handed back raw and go through the original Python legacy handling.
- Host times are on Python's `time.monotonic()` axis (the thread is given it at start-up).
- `PacketTracer` gets the thread's counters as differences, so the tracer window's reset still starts from zero.
- Python takes over automatically when the extension is missing, `BIOWAVE_DISABLE_RUST=1` is set, the Rust receiver cannot start, or (USB) the port is a pyserial URL such as the `socket://127.0.0.1:7000` simulator.
- Nothing can be lost at the hand-off: if the UI stalls, payloads wait in an overflow queue behind the 4,096-slot ring.

## Parity results

| Check | Result |
|---|---|
| Packet parsing: v1, v2, wrapped IDs, 10 malformed cases, 50 random byte strings | Identical fields and counters |
| CRC, COBS encode/decode, USB frame encoding, 0-600 byte inputs incl. all-zero | Identical bytes |
| USB decoder: packets, boot text, `INFO|` line, corrupt and oversize frames, fed in random chunks | Identical packets, bad counts and info line |
| HMAC command signing (incl. empty and Unicode secrets) | Identical hex |
| Assembler: 190 random v1/v2 streams with loss, reordering, duplicates, late packets, frame-ID jumps, reboots, wrap-around; >1,000 payloads compared | **Identical payloads** (every key, dtype, NaN) and identical stats |
| Rust UDP thread over a real socket, 400-packet random stream | Same rows as the Python assembler; same counts |
| `main.WirelessStreamWorker` Rust path vs Python path over real UDP (incl. a legacy packet and junk) | Same rows and same tracer counts (received, missing, out-of-order, late, duplicate, frames missing, invalid, samples, bytes, device counters) |
| Rust USB thread on a pseudo-terminal acting as the armband | Correct rows and gap, `INFO` captured, 1 bad frame counted, commands `INFO, USBSTART, USBPING, ..., USBSTOP` |

Full suite:

| Mode | Result |
|---|---|
| Rust (default) | 130 passed |
| Rust + `BIOWAVE_RUST_USB=1` | 130 passed |
| `BIOWAVE_DISABLE_RUST=1` | 114 passed, 16 skipped |
| Extension not installed | 96 passed, 34 skipped (Phase 0 baseline) |

All four apps start with the Rust backends selected. Rust unit tests: 17 passed; `cargo clippy`: clean.

Cost per packet (decode + sequence + payload): Python 11.6 us, Rust 1.7 us (including the Python
call). The bigger gain is that the Rust thread never waits for Python's GIL, so a busy UI can no
longer delay draining the socket.

## Not done in this phase, and why

- **USB receiver is opt-in.** It passed every test here, but serial-port open behaviour (DTR/RTS on the
  ESP32-S3) can only be confirmed on the real armband. To try it: `BIOWAVE_RUST_USB=1 python apps/main.py` (from `code/`).
- **TCP simulator (`socket://127.0.0.1:7000`) stays on Python.** It sends CSV text, not BWIM, and runs
  through pyserial's URL handler. There is nothing to speed up there.
- **`realtime_pipeline.py` unchanged.** It is not on the receive path; `main.py` is, so that is where the
  receiver was wired. The oscilloscope, CSV/binary session logger and game mirror are untouched.

## Found while auditing (not changed)

`mouse_controller.py`'s own Wi-Fi receiver only accepts **BWIM v1** packets of exactly 252 bytes, so
v2 packets (308 bytes, what `main.py` treats as the current format) are silently ignored there, and it
has no gap rows. Its USB path reads CSV text only. Phase 4's Rust mouse program uses the v2-aware
receiver from this phase.

**Fixed on 2026-12-17:** `mouse_controller.py` now receives BWIM v1 and v2 over Wi-Fi (Rust `Ingest.udp`
when available) and binary USB, with `Valid=0` gap rows.

## Build and test

macOS, from `code/`:

```bash
.venv/bin/python -m maturin develop --release -m ../rust_core/biowave_core/Cargo.toml
.venv/bin/python -m pytest -q
BIOWAVE_RUST_USB=1 .venv/bin/python -m pytest -q
BIOWAVE_DISABLE_RUST=1 .venv/bin/python -m pytest -q
```

Windows (PowerShell), from `code\`:

```powershell
.venv\Scripts\python -m maturin develop --release -m ..\rust_core\biowave_core\Cargo.toml
.venv\Scripts\python -m pytest -q
$env:BIOWAVE_RUST_USB = "1"; .venv\Scripts\python -m pytest -q; Remove-Item Env:BIOWAVE_RUST_USB
```

On Windows the pseudo-terminal USB test is skipped. Windows reports an unreachable UDP peer as
"connection reset", and the Rust receiver ignores that as Python's does.
