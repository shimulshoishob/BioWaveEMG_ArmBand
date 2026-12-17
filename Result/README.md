<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:1abc9c&height=110&section=header&text=%F0%9F%93%81%20Result%2F&fontSize=40&fontColor=ffffff&desc=Where%20new%20recording%20sessions%20are%20saved&descAlignY=78&descSize=14" alt="Result banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/written%20by-main.py-1abc9c" alt="main.py"/>
  <img src="https://img.shields.io/badge/labels-frame%20exact-e67e22" alt="Labels"/>
  <img src="https://img.shields.io/badge/gaps-Valid%3D0-red" alt="Gaps"/>
  <img src="https://img.shields.io/badge/names-never%20stored-6c5ce7" alt="Pseudonymous"/>
</p>

> Every session recorded with **Data Collection** in `main.py` is saved here, one folder per session. *Train Model → Scan Dataset Folder* reads this folder (and the older `dataset/`).

---

## 🗂️ One session

```text
Result/
└── S03_day01_left-right_20261103T012608Z/     <ID>_day<NN>_<hand order>_<UTC start>
    ├── signals_<session>.csv     one row per device frame, raw ADC, labelled
    ├── events_<session>.csv      phase changes with resolved frame IDs
    ├── quality_<session>.json    loss, gaps, device counters, clipping
    ├── metadata_<session>.json   participant (pseudonym), device, protocol, environment
    ├── metadata_<session>.txt    the same as text
    └── raw_<session>.bin         unlabelled frame stream (the source of the others)
```

Practice / demo sessions get a `practice_` prefix.

## 📋 `signals_*.csv` columns

| Column | Meaning |
|---|---|
| `Device_Frame_ID` | Frame counter from the armband (one per 2 ms) |
| `Device_Timestamp_us` | µs since the first valid frame; `-1` on gap rows |
| `Packet_Sequence` | BWIM packet number |
| `Valid` | `1` = received, `0` = lost (channels are `nan`) |
| `Late_Flag` | Sample taken after its deadline |
| `Ch1 … Ch8` | Raw ADC counts 0–4095 (no filtering) |
| `IMU_roll`, `IMU_pitch`, `IMU_yaw`, `IMU_Sample_ID`, `IMU_Fresh` | Orientation |
| `Host_Received_s` | Host monotonic seconds since recording start |
| `Label`, `Label_Code`, `Phase`, `Hand`, `Trial_ID` | What the participant was doing |

> 💡 Training uses only `perform` and `rest` rows with `Valid=1`, and a gap always ends a segment.
> 🔒 Recordings are research data: share them only as your ethics approval allows.
