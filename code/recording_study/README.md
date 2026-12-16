<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:e67e22&height=110&section=header&text=%F0%9F%85%B3%20recording_study%2F&fontSize=40&fontColor=ffffff&desc=Continuous%20recording%20%C2%B7%20frame-exact%20labels%20%C2%B7%20study%20rules&descAlignY=78&descSize=14" alt="recording_study banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/labels-frame%20exact-e67e22" alt="Labels"/>
  <img src="https://img.shields.io/badge/gaps-explicit-red" alt="Gaps"/>
  <img src="https://img.shields.io/badge/participants-pseudonymous-6c5ce7" alt="Pseudonymous"/>
  <img src="https://img.shields.io/badge/output-Result%2F-1abc9c" alt="Result"/>
</p>

> How a study session becomes a clean, traceable dataset: every frame is kept, labels switch at an exact device frame, every gap is visible, and no participant name is ever stored. No GUI here; `main.py` drives it.

---

## 📦 Files

| File | What it does |
|---|---|
| 🎙️ `session_recording.py` | Continuous recorder, event log, frame-exact labelling, quality report |
| 📋 `study_meta.py` | Participant IDs, folder names, hand-order counterbalancing, metadata JSON |

---

## 🎙️ `session_recording.py`

```mermaid
sequenceDiagram
    participant RX as Receiver
    participant W as ContinuousRecorder (writer thread)
    participant P as Protocol (main.py)
    participant F as finalize_session
    RX->>W: every frame, gap rows included
    W->>W: append to raw_*.bin (80-byte records)
    P->>P: EventLog: phase changes with monotonic time
    Note over P,F: at every break (checkpoint) and at the end
    P->>F: events + raw file
    F->>F: event time → device frame ID (+ latency estimate)
    F-->>P: signals_*.csv · events_*.csv · quality_*.json
```

1. **Record everything.** A writer thread appends every frame, including NaN gap frames, to `raw_<session>.bin`. Memory stays bounded and nothing is discarded.
2. **Log events, not labels.** The protocol logs only phase changes (prepare, perform, rest, break, pause …) with a host monotonic time.
3. **Resolve to frames.** Each event is mapped to the newest device frame at that time, corrected by an estimated transport latency.
4. **Label by frame ID.** The raw file is streamed through the event table, so a label switches at an exact sample.

| Output | Content |
|---|---|
| `signals_<session>.csv` | One row per device frame: frame ID, timestamp, `Valid`, Ch1–Ch8 (raw ADC), IMU, label, phase, hand, trial |
| `events_<session>.csv` | Phase changes with resolved and uncorrected frame IDs and the latency estimate |
| `quality_<session>.json` | Valid ratio, packets received / missing / late / duplicate, gap list, device counters, clipping, expected vs actual frames |
| `raw_<session>.bin` | The unlabelled frame stream the other files come from |

## 📋 `study_meta.py`

| Rule | Detail |
|---|---|
| Participant ID | Must match `S` + 2–3 digits (e.g. `S03`), a pseudonym |
| Folder name | `<ID>_day<NN>_<hand-order>_<UTC>`, e.g. `S03_day01_left-right_20261103T012608Z` |
| Hand order | Odd IDs start left, even IDs start right; a manual override is recorded |
| Metadata | `build_metadata_json` gathers device, firmware, protocol and environment details |

---

## 🧪 Tested by

`tests/test_session_recording.py`, `test_study_meta.py`, `test_study_protocol.py`.
