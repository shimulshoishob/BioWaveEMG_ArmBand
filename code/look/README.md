<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:2c3e50&height=110&section=header&text=%F0%9F%85%B4%20look%2F&fontSize=40&fontColor=1abc9c&desc=One%20dark%20theme%20for%20every%20BioWave%20window&descAlignY=78&descSize=14&descColor=ffffff" alt="look banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/theme-dark-0b1d2a" alt="Dark"/>
  <img src="https://img.shields.io/badge/HiDPI-Retina%20%7C%20150%25%20Windows-1abc9c" alt="HiDPI"/>
  <img src="https://img.shields.io/badge/fits-13%22%20MacBook%20%C2%B7%201366%C3%97768-orange" alt="Fits"/>
</p>

> `app_theme.py` gives all five apps the same look and makes sure every window fits a laptop screen.

---

## 🎨 What `app_theme.py` provides

| Function | Job |
|---|---|
| `configure_high_dpi()` | Turn on HiDPI scaling before the `QApplication` is created |
| `apply_dark_theme(app)` | Palette and stylesheet (teal accents on a dark navy background) |
| `apply_dark_title_bar(window)` | Dark native title bar on Windows (where supported) |
| `default_font_family()`, `recommended_font_px()` | System font; base size scaled to the screen height |
| `control_height()` | Minimum height for inputs and buttons, derived from the font |
| `fit_window_to_screen()`, `clamp_minimum_size()`, `install_screen_fit_filter()` | Size windows to the usable screen (menu bar, dock and taskbar excluded) |
| `wrap_in_scroll_area()`, `scrolling_layout()` | Scrollable dialog bodies so no option is ever pushed off-screen |
| `themed_button_style()`, `themed_label_style()`, `themed_status_color()` | Consistent buttons, labels and GOOD / WARN / BAD colours |
| `ensure_ui_icons()` | Draws the small tick and arrow glyphs the stylesheet uses, once, into a cache folder |

## ✅ How it is checked

```bash
python code/tools/ui_audit.py --profile mac13 --shots out/
```

The audit opens every window at emulated laptop screens (`mac13`, `mac_small`, `win125`, `win150`, `win_hd`) and reports clipped or unreachable controls. `tests/test_ui_layout.py` runs it automatically.
