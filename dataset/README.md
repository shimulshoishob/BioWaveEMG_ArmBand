<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:95a5a6&height=110&section=header&text=%F0%9F%97%83%EF%B8%8F%20dataset%2F&fontSize=40&fontColor=ffffff&desc=Recordings%20made%20before%20Result%2F%20existed&descAlignY=78&descSize=14" alt="dataset banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-read%20only-lightgrey" alt="Read only"/>
  <img src="https://img.shields.io/badge/new%20recordings-%E2%86%92%20Result%2F-1abc9c" alt="Result"/>
</p>

> Older sessions. New recordings go to [`Result/`](../Result/README.md); this folder is kept as it is and is still listed by *Train Model → Scan Dataset Folder*.

---

| Content | Format |
|---|---|
| `S01_day01_left_…/` | Current format (`signals_*.csv`, `events_*.csv`, `quality_*.json`, `metadata_*`, `raw_*.bin`), same as `Result/` |
| `emg_data_*.csv` (pilot, if present) | Older single-file format; may contain silent packet loss |

## 🩹 Repairing pilot files

```bash
python code/tools/repair_sessions.py        # writes dataset_repaired/, never edits dataset/
```

It restores packet order, turns real loss into `Valid=0` rows, renames sessions to `PILOT_001…`, and marks them `pilot`. See [`code/tools/README.md`](../code/tools/README.md).
