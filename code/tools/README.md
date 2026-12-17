<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:7f8c8d&height=110&section=header&text=%F0%9F%94%A7%20tools%2F&fontSize=40&fontColor=ffffff&desc=Pilot-data%20repair%20%C2%B7%20laptop-screen%20UI%20audit&descAlignY=78&descSize=14" alt="tools banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/repair-never%20in%20place-red" alt="Repair"/>
  <img src="https://img.shields.io/badge/UI%20audit-5%20screen%20profiles-1abc9c" alt="Audit"/>
</p>

> Command-line helpers that are not part of any app.

---

## 🩹 `repair_sessions.py`: fix pilot recordings

```bash
python code/tools/repair_sessions.py                     # reads dataset/, writes dataset_repaired/
python code/tools/repair_sessions.py --dataset D --out O --map-file code/participant_map.json
```

For each pilot `emg_data_*.csv` it:

1. sorts rows by `Packet_Number` inside each trial;
2. classifies every packet-number jump:
   - inside a cycle → **real loss**;
   - between cycles, the session's regular jump → the **unrecorded prepare** period;
   - smaller than that → real loss; anything else → *unrecorded_other* (breaks, hand switches);
3. inserts NaN rows with `Valid=0` **only for real loss** (timestamps are never invented);
4. writes a gap table and a quality JSON marked `pilot`.

| Safety rule | How |
|---|---|
| Source is never edited | Output always goes to a separate folder |
| No names | Sessions are renamed `PILOT_001…`; the alias map goes to the gitignored `code/participant_map.json` |

## 📐 `ui_audit.py`: check every window on laptop screens

```bash
python code/tools/ui_audit.py --profile mac13 --shots out/
```

| Profile | Usable screen | Base font |
|---|---|---|
| `mac13` | 1440 × 805 | 14 px |
| `mac_small` | 1280 × 690 | 12 px |
| `win125` | 1536 × 816 | 14 px |
| `win150` | 1280 × 672 | 12 px |
| `win_hd` | 1366 × 728 | 13 px |

It flags widgets squeezed below their minimum size, text wider than its widget, inputs shorter than their text, and controls pushed outside the window without a scroll area. `--shots` saves a screenshot per window. `tests/test_ui_layout.py` runs it in the test suite.
