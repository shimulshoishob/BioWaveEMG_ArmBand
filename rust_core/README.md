# rust_core: native Rust workspace

```
BioWaveEMG_ArmBand/
├── rust_core/                          # Native Rust workspace
│   ├── Cargo.toml
│   ├── biowave_core/                   # PyO3 library -> `import biowave_core` in Python (also used by biowave_mouse)
│   │   └── src/
│   │       ├── lib.rs                  # PyO3 Python bindings
│   │       ├── bwim_protocol.rs        # BWIM v1 (48-byte frames) / v2 (56-byte frames) parser, USB COBS+CRC framing, HMAC-SHA256
│   │       ├── ring_buffer.rs          # Receive path: lock-free SPSC hand-off ring + Valid=0 gap engine
│   │       ├── ring_buffer/
│   │       │   ├── ingest.rs           #   UDP / USB receive threads, rtrb ring, transport stats
│   │       │   └── gap_engine.rs       #   packet sequencing, loss/reorder/restart detection, Valid=0 gap rows
│   │       ├── dsp.rs                  # Causal band-pass/notch filters & REST/FLEX calibration
│   │       ├── features_231.rs         # Exact 231-D canonical feature extractor (realfft, built on rustfft)
│   │       ├── model.rs                # Loads exported models (.bwmodel.json); native Random Forest / Extra Trees
│   │       └── gating.rs               # Confidence/margin gate, majority vote, debounce, click refractory, signal quality
│   └── biowave_mouse/                  # Standalone zero-Python mouse controller program
│       ├── build.rs                    # macOS link fix for the optional ONNX build
│       └── src/
│           ├── main.rs                 # Reads BWIM -> DSP -> 231-D -> model -> majority vote -> OS mouse
│           ├── pipeline.rs             #   filter/baseline, ring, gap handling, quality check
│           ├── classifier.rs           #   native forest, or ONNX Runtime with `--features onnx`
│           └── control.rs              #   Wi-Fi CHALLENGE / START / PING / STOP
├── code/                               # Python PyQt5 apps (UI and protocols unchanged)
│   ├── main.py                         # Uses biowave_core for live DSP, 231-D features and the Wi-Fi/USB receiver
│   ├── mouse_controller.py             # Original Python mouse app (unchanged)
│   ├── biowave_lab_suite.py            # ISO 9241-9 Fitts' Law suite & publication figures
│   ├── emg_simulator_app.py            # TCP 7000 synthetic stream generator
│   ├── model_export.py                 # .joblib -> .bwmodel.json / .onnx for biowave_mouse
│   └── tests/                          # pytest suite, incl. Rust == Python parity tests
├── ESP32_S3 Setup/                     # FreeRTOS 500 Hz EMG + 200 Hz IMU firmware
├── scripts/                            # build_macos.sh, build_windows.ps1 (release builds into dist/)
├── justfile                            # Cross-platform task runner (macOS zsh & Windows PowerShell)
└── pyproject.toml                      # Maturin build config: one abi3 wheel per platform for Python 3.9+
```

Build and test: see `docs/rust_migration/PHASE5_PACKAGING.md` (`just dev`, `just test`, `just release`).
