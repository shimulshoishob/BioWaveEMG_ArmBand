<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:0b1d2a,100:E7352C&height=120&section=header&text=%F0%9F%94%8C%20ESP32-S3%20Firmware&fontSize=42&fontColor=ffffff&desc=8%C3%97%20EMG%20%40%20500%20Hz%20%2B%20BNO08x%20IMU%20%E2%86%92%20BWIM%20v2%20over%20Wi-Fi%20or%20USB&descAlignY=78&descSize=14" alt="firmware banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/MCU-ESP32--S3-E7352C?logo=espressif&logoColor=white" alt="ESP32-S3"/>
  <img src="https://img.shields.io/badge/Arduino%20core-esp32%203.3.x-00979D?logo=arduino&logoColor=white" alt="Arduino"/>
  <img src="https://img.shields.io/badge/FreeRTOS-dual%20core-2c3e50" alt="FreeRTOS"/>
  <img src="https://img.shields.io/badge/firmware-emg--imu--2.0.0-ff8c00" alt="FW"/>
  <img src="https://img.shields.io/badge/USB-921600%20baud-1abc9c" alt="USB"/>
  <img src="https://img.shields.io/badge/control-HMAC--SHA256-6c5ce7" alt="HMAC"/>
</p>

> The code that runs on the armband. It samples 8 EMG channels at exactly 500 Hz, attaches the latest IMU orientation to every frame, and streams 5-frame **BWIM** packets over Wi-Fi (UDP) or USB.

---

## 📁 Contents

| Path | What it is | Status |
|---|---|---|
| `EMG_IMU_WIFI_SETUP_V2/EMG_IMU_WIFI_SETUP_V2.ino` | Firmware **2.0.0**, BWIM **v2** (56-byte frames, 64-bit timestamps, device counters), USB binary + CSV, per-client challenges | ✅ **Current** |
| `EMG_IMU_WIFI_SETUP/EMG_IMU_WIFI_SETUP.ino` | Firmware 1.6.0, BWIM v1 (48-byte frames) | 🗄️ Legacy |
| `secrets.example.h` | Template for the device access key | Copy it |
| `EMG_IMU_WIFI_SETUP_V2/secrets.h` | Your real key | 🔒 **Gitignored, never share** |

---

## 🔧 Hardware

| Item | Detail |
|---|---|
| EMG inputs | GPIO **1, 2, 4, 5, 6, 7, 9, 10**; 12-bit ADC, 11 dB attenuation. Keep signals within **0–3.3 V** even if the EMG modules run on 5 V. |
| IMU | BNO080 / BNO08x over SPI: RST 11, INT 12, CS 13, MOSI 14, MISO 15, SCK 16; rotation vector every 5 ms |
| Library | SparkFun BNO08x Arduino Library |
| Board setting | *ESP32S3 Dev Module* |

## 🧵 Tasks

```mermaid
flowchart LR
    subgraph C1["Core 1"]
        ACQ["Acquisition · prio 3<br/>8 ADC reads every 2000 µs<br/>absolute 64-bit deadline"]
    end
    subgraph C0["Core 0"]
        IMU["IMU · prio 2<br/>latest roll / pitch / yaw"]
        NET["Network · prio 2<br/>Wi-Fi state machine · control · send"]
    end
    ACQ -- "queue of 64 packets<br/>(oldest dropped + counted)" --> NET
    IMU -- "latest sample" --> ACQ
    NET -- "UDP 5000" --> HOST["💻 Host"]
    NET -- "USB COBS frames" --> HOST
```

---

## 🚀 Build and flash

1. Install Arduino core **esp32 3.3.x** and the **SparkFun BNO08x** library.
2. Create the key file:
   ```bash
   cp "additional /ESP32_S3 Setup/secrets.example.h" "additional /ESP32_S3 Setup/EMG_IMU_WIFI_SETUP_V2/secrets.h"
   python3 -c "import secrets; print(secrets.token_hex(24))"   # paste this into DEVICE_ACCESS_KEY_VALUE
   ```
3. Put the **same key** in `code/device_secret.json` (copy `code/device_secret.example.json`).
4. Open `EMG_IMU_WIFI_SETUP_V2.ino`, pick *ESP32S3 Dev Module*, compile and upload. Compilation stops with a clear message if `secrets.h` is missing, still the placeholder, or shorter than 16 characters.
5. Store Wi-Fi credentials from the app (USB provisioning dialog) or with `PROVISION|ssid|pass` over USB.

---

## 📡 Protocol summary

**Packet:** 28-byte header (`"BWIM"`, version 2, 5 frames, frame size 56, sequence, queue drops, acquisition overruns, send failures, Wi-Fi reconnects, flags) + 5 frames of 56 bytes (frame ID, µs timestamp, IMU sample ID and timestamp, 8 × EMG u16, roll / pitch / yaw f32, `imuFresh`, late flag).

| Wi-Fi control (UDP 5001) | Reply |
|---|---|
| `DISCOVER` | `HELLO\|id\|name\|mode\|ip\|imu\|streaming\|fw\|rateHz` |
| `CHALLENGE` | `CHALLENGE\|<16 hex>` (4 slots, keyed by sender IP **and port**, 30 s, single use) |
| `START\|challenge\|clientIp\|clientPort\|auth` | `ACK\|STARTED` |
| `PING\|challenge\|auth` | `ACK\|PONG` (stream stops after 15 s without one) |
| `STOP\|challenge\|auth` | `ACK\|STOPPED` |

`auth` = HMAC-SHA256 hex of `command|challenge[|payload]`. Send `CHALLENGE` and the signed command **from the same socket**.

| USB command (921600 baud) | Effect |
|---|---|
| `USBSTART` | Binary stream: `COBS(packet ‖ CRC-16/CCITT-FALSE) ‖ 0x00` |
| `USBSTARTCSV` | Text stream `e1..e8,roll,pitch,yaw` |
| `USBPING` | Keepalive (the stream stops after 5 s without a command) |
| `USBSTOP` | Stop |
| `INFO` | `INFO\|id\|name\|imu\|wifiSaved\|fw\|rateHz` |
| `PROVISION\|ssid\|pass` | Save Wi-Fi (URL-encoded) and restart |

Full field tables: [`docs/BioWave_EMG_Documentation.md`](../../docs/BioWave_EMG_Documentation.md#3-firmware).

> ⚠️ Software-timed `analogRead` at 500 Hz; DMA sampling is not implemented. Not yet validated end to end on the final hardware.
