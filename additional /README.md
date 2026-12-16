<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:9b59b6&height=110&section=header&text=%F0%9F%93%9A%20additional%2F&fontSize=40&fontColor=ffffff&desc=Firmware%20%C2%B7%20notebooks%20%C2%B7%201D-ResNet%20experiments%20%C2%B7%20demo%20video&descAlignY=78&descSize=14" alt="additional banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ESP32--S3-firmware-E7352C?logo=espressif&logoColor=white" alt="Firmware"/>
  <img src="https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter"/>
  <img src="https://img.shields.io/badge/PyTorch-1D%20ResNet-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
</p>

> Material that supports the project but is not part of the desktop apps. The folder name ends with a space (`additional /`), so put it in quotes in a terminal.

---

| Item | What it is |
|---|---|
| 🔌 [`ESP32_S3 Setup/`](ESP32_S3%20Setup/README.md) | **Armband firmware**: V2 (current, `emg-imu-2.0.0`, BWIM v2) and V1 (legacy) |
| 🧠 `EMG_1D_CNN/1D_ResNet.ipynb` | Exploratory deep-learning notebook: a 1D residual network trained directly on raw multi-channel windows |
| 🗃️ `EMG_1D_CNN/dataset/` | Early pilot CSVs (`emg_data_*.csv`) used by that notebook |
| 📊 `updated_emg_sensor_and_dataset_analyser.ipynb` | Exploratory data analysis of the recordings |
| 📊 `Analysis.backup_before_ai_report.ipynb` | Earlier backup of the analysis notebook |
| 🎬 `ProjectVideo/RoboticArm_Capstone-B_FALL-26.mp4` | Demo video: robotic arm driven by EMG |
| 📝 `ProjectVideo/new_version.md` | The original brief for the Rust + Python hybrid version |

> [!NOTE]
> The 1D CNN that you can train in the app lives in `code/features_ml/ml_models.py` (`CNN1DClassifier`). The notebook here is the earlier research version.

```bash
# open the notebooks
code/.venv/bin/python -m pip install jupyter
code/.venv/bin/python -m jupyter lab "additional /"
```
