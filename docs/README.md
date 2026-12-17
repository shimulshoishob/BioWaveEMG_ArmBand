<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:16a085&height=110&section=header&text=%F0%9F%93%96%20docs%2F&fontSize=40&fontColor=ffffff&desc=System%20documentation%20and%20the%20Rust%20migration%20log&descAlignY=78&descSize=14" alt="docs banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/system%20doc-v2.0.0-16a085" alt="System doc"/>
  <img src="https://img.shields.io/badge/Rust%20migration-6%20phases-CE422B?logo=rust" alt="Phases"/>
</p>

> Long-form documentation. Start with the system document; read the migration notes when you need the details of a Rust component.

---

## 📘 System documentation

| Document | Covers |
|---|---|
| [`BioWave_EMG_Documentation.md`](BioWave_EMG_Documentation.md) | Firmware, BWIM v2 format, transports, control security, the desktop app, the receive pipeline, the study protocol, recording format, labels, training, the mouse controller, the Rust core, testing, hardware acceptance, known limits |

## 🦀 Rust migration log (`rust_migration/`)

```mermaid
timeline
    title From pure Python to a Rust + Python hybrid
    Phase 0 : Audit and baseline
    Phase 1 : 231-D features in Rust
    Phase 2 : Filters and calibration
    Phase 3 : Receive threads and gap engine
    Phase 4 : Standalone Rust mouse
    Phase 5 : Packaging for macOS and Windows
```

| Phase | Document | Result |
|---|---|---|
| 0 | [`PHASE0_AUDIT.md`](rust_migration/PHASE0_AUDIT.md) | Exact contracts the Rust code must reproduce; where the plan differed from the code |
| 1 | [`PHASE1_FEATURES.md`](rust_migration/PHASE1_FEATURES.md) | Rust feature extractor, identical output, up to 53× faster |
| 2 | [`PHASE2_DSP.md`](rust_migration/PHASE2_DSP.md) | Causal filters and calibration in Rust, 74× faster filtering |
| 3 | [`PHASE3_INGEST.md`](rust_migration/PHASE3_INGEST.md) | Rust UDP / USB receive threads and `Valid=0` gap engine |
| 4 | [`PHASE4_MOUSE.md`](rust_migration/PHASE4_MOUSE.md) | `biowave_mouse`, model export, mouse-controller update for firmware 2.x |
| 5 | [`PHASE5_PACKAGING.md`](rust_migration/PHASE5_PACKAGING.md) | `justfile`, release scripts, one abi3 wheel per platform |

Each phase note lists its files, parity results, speed and what was deliberately left out.
