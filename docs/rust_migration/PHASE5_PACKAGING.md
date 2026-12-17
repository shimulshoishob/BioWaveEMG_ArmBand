# Phase 5: Cross-platform packaging and automation

Status: done on macOS (Apple Silicon), where the release script ran end to end. The Windows script is
written to match it but could not be run here: it needs a first run on a Windows 11 machine.

## Files

| File | What it is |
|---|---|
| `scripts/build_macos.sh` | Release build for macOS: wheel, `biowave_mouse` (and the ONNX variant with `--onnx`), Rust + Python tests, checksums |
| `scripts/build_windows.ps1` | The same for Windows 10/11 (x64 or ARM64) |
| `justfile` | One set of commands for both systems (`just dev`, `just test`, `just release`, `just mouse`, ...) |
| `rust_core/biowave_core/Cargo.toml` | The extension now uses Python's stable ABI (`abi3-py39`) |
| `pyproject.toml` | Header comment updated (dev and release commands) |
| `.gitignore` | Adds `dist/` |

## What a release build does

1. Checks the tools: Rust (finds `~/.cargo` even when it is not on PATH), Xcode command line tools
   (macOS) or the MSVC toolchain (Windows), the Python environment. If `code/.venv` does not exist it is
   created from `requirements.txt`; maturin and pytest are installed into it if missing.
2. Builds the `biowave_core` wheel in release mode into `dist/wheels/` and installs it into `code/.venv`,
   replacing the development install, so the tests run against exactly what is shipped.
3. Builds `biowave_mouse` and copies it to `dist/` with the platform in its name. With `--onnx` / `-Onnx`
   it also builds the ONNX Runtime variant, in its own target folder so the two builds don't rebuild
   each other.
4. Runs the Rust tests and the full Python suite (skip them with `--skip-tests` / `-SkipTests`; add the
   20 s end-to-end mouse check with `--e2e` / `-E2E`).
5. Writes `dist/SHA256SUMS` and prints how to run the program and install the wheel.

Every step stops the build on the first failure.

## One wheel for every Python version

The wheel was tied to one Python version (`cp312`). The extension now builds against Python's stable
ABI, so a single wheel per platform (`biowave_core-0.1.0-cp39-abi3-macosx_11_0_arm64.whl`, 632 KB)
installs on Python 3.9 and newer. It was checked on Python 3.12 (the project venv, full suite) and in a
fresh Python 3.14 environment with NumPy 2.5. Speed did not change:

| Per call | Before (cp312) | After (abi3) |
|---|---|---|
| 231 features, 100-sample window | 0.017 ms | 0.016 ms |
| Filter one 25 x 8 batch | 0.0023 ms | 0.0024 ms |

## macOS run (this machine)

`scripts/build_macos.sh --onnx --e2e`: exit 0 in 2 min 10 s.

| Output | Size |
|---|---|
| `dist/wheels/biowave_core-0.1.0-cp39-abi3-macosx_11_0_arm64.whl` | 632 KB |
| `dist/biowave_mouse-macos-arm64` | 1.3 MB |
| `dist/biowave_mouse-onnx-macos-arm64` (ONNX Runtime linked in, no extra library needed) | 27 MB |

Rust tests 25 passed, Python suite 141 passed against the installed wheel, end-to-end check passed.
The `justfile` was checked with `just` 1.59 (`--list`, `dev`, `test-rust`, `mouse`, `export-model`, and
dry runs of the rest).

## Commands

macOS:

```bash
scripts/build_macos.sh                 # wheel + mouse program + tests
scripts/build_macos.sh --onnx --e2e    # also the ONNX variant and the end-to-end check
```

Windows (PowerShell, from the repository folder):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Onnx -E2E
```

With `just` installed (`brew install just`, `winget install Casey.Just` or `cargo install just`), the same
commands work on both systems:

```bash
just                # list everything
just dev            # rebuild the extension into code/.venv while developing
just test           # Rust + Python tests
just release        # the release build above (arguments are passed through, e.g. just release --onnx)
just mouse onnx     # build only the mouse program (ONNX variant)
just run-mouse --model trained_model/x_model.bwmodel.json --wifi 192.168.4.1 --dry-run
just export-model trained_model/x_model.joblib
just app mouse_controller
```

## Windows prerequisites

- Rust with the MSVC toolchain (the default from https://rustup.rs).
- Visual Studio Build Tools with "Desktop development with C++" (the linker Rust uses).
- Python 3.9 or newer (`py` launcher or `python` on PATH).

## Not done, and why

- **Windows not run.** No Windows machine or PowerShell here. The script mirrors the macOS one step
  by step, and native commands are checked for errors after every call. The first Windows run may
  need small fixes. If the ONNX variant links ONNX Runtime as a DLL there, the script copies the DLL
  into `dist/` next to the `.exe`.
- **No code signing or notarisation.** Builds are for your own machines. A downloaded macOS binary
  would need `xattr -d com.apple.quarantine` or signing; Windows may show SmartScreen.
- **No universal2 (Intel + Apple Silicon) macOS binary.** The plan targets Apple Silicon. The script
  builds for whichever Mac it runs on.
- **`just` installed on this Mac** with `cargo install just` (in `~/.cargo/bin`) to test the justfile.
