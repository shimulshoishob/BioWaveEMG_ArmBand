<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:34495e&height=110&section=header&text=%F0%9F%93%9C%20scripts%2F&fontSize=40&fontColor=ffffff&desc=One-command%20release%20builds%20for%20macOS%20and%20Windows&descAlignY=78&descSize=14" alt="scripts banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-build__macos.sh-000000?logo=apple&logoColor=white" alt="macOS"/>
  <img src="https://img.shields.io/badge/Windows-build__windows.ps1-0078D6?logo=windows&logoColor=white" alt="Windows"/>
  <img src="https://img.shields.io/badge/output-dist%2F-1abc9c" alt="dist"/>
</p>

> Each script builds the Rust wheel and the `biowave_mouse` program, installs the wheel into `code/.venv`, runs the Rust and Python tests, and writes checksums. `just release` calls the right one for your system.

---

| Script | System | Run |
|---|---|---|
| 🍏 `build_macos.sh` | macOS (Apple Silicon or Intel) | `scripts/build_macos.sh [--onnx] [--skip-tests] [--e2e] [--python PATH]` |
| 🪟 `build_windows.ps1` | Windows 10/11 (x64 or ARM64) | `powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 [-Onnx] [-SkipTests] [-E2E]` |

| Option | Effect |
|---|---|
| `--onnx` / `-Onnx` | Also build the ONNX Runtime variant of `biowave_mouse` (downloads ONNX Runtime once) |
| `--skip-tests` / `-SkipTests` | Build only |
| `--e2e` / `-E2E` | Also run the end-to-end mouse check (about 20 s) |
| `--python PATH` | Python to build for (default `code/.venv`, created if missing) |

```mermaid
flowchart LR
    T["Check tools<br/>Rust · compiler · venv"] --> W["maturin build<br/>abi3 wheel"]
    W --> I["Install wheel<br/>into code/.venv"]
    I --> M["cargo build<br/>biowave_mouse (+ onnx)"]
    M --> X["cargo test + pytest<br/>(+ e2e)"]
    X --> S["dist/ + SHA256SUMS"]
```

**Output in `dist/`** (gitignored):

```text
dist/
├── wheels/biowave_core-0.1.0-cp39-abi3-<platform>.whl
├── biowave_mouse-<os>-<arch>
├── biowave_mouse-onnx-<os>-<arch>     (with --onnx)
└── SHA256SUMS
```

> ✅ The macOS script has run end to end. The Windows script mirrors it but still needs a first run on a Windows machine.
