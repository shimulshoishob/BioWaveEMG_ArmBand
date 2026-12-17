//! BWIM wire format (v1 and v2), USB framing (COBS + CRC-16) and HMAC command signing.
//!
//! Rust port of the protocol section of `code/core_engine/emg_v4_core.py` and of `sign_message` in
//! `code/apps/main.py` / `code/apps/mouse_controller.py`. Byte layouts (little-endian, packed):
//!
//! | Part | v1 | v2 |
//! |---|---|---|
//! | Header | 12 B: magic, version u8, frames u8, frame size u16, sequence u32 | 28 B: v1 header + queue drops u32, acq overruns u32, send failures u32, Wi-Fi reconnects u16, flags u16 |
//! | Frame | 48 B: frame id u32, frame ts u32, IMU id u32, IMU ts u32, EMG 8 x u16, roll/pitch/yaw 3 x f32, fresh u8, 3 pad | 56 B: frame id u32, frame ts u64, IMU id u32, IMU ts u64, EMG 8 x u16, 3 x f32, fresh u8, flags u8, reserved u16 |

use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;

pub const MAGIC: &[u8; 4] = b"BWIM";
pub const V1_HEADER: usize = 12;
pub const V2_HEADER: usize = 28;
pub const V1_FRAME: usize = 48;
pub const V2_FRAME: usize = 56;
pub const EMG_CHANNELS: usize = 8;
pub const IMU_CHANNELS: usize = 3;
pub const TOTAL_CHANNELS: usize = EMG_CHANNELS + IMU_CHANNELS;
pub const FRAME_FLAG_LATE: u8 = 0x01;
pub const USB_MAX_FRAME_BYTES: usize = 2048;

/// One frame, always in the v2 (widened) representation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Frame {
    pub frame_id: u32,
    /// Device timestamp in microseconds. v1 values are unwrapped by the assembler and may be
    /// stored here as the two's-complement of a negative i64 (exactly like the NumPy u8 field).
    pub frame_ts: u64,
    pub imu_id: u32,
    pub imu_ts: u64,
    pub emg: [u16; EMG_CHANNELS],
    pub imu: [f32; IMU_CHANNELS],
    pub fresh: u8,
    pub flags: u8,
}

/// Device health counters carried by every v2 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceCounters {
    pub queue_drops: u32,
    pub acq_overruns: u32,
    pub send_failures: u32,
    pub wifi_reconnects: u16,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Packet {
    pub version: u8,
    pub sequence: u32,
    pub frames: Vec<Frame>,
    pub counters: Option<DeviceCounters>,
    /// Host monotonic time (seconds) when it was received; set by the assembler.
    pub arrival: f64,
}

#[inline]
fn u16_at(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
#[inline]
fn u32_at(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(d[o..o + 4].try_into().unwrap())
}
#[inline]
fn u64_at(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(d[o..o + 8].try_into().unwrap())
}
#[inline]
fn f32_at(d: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(d[o..o + 4].try_into().unwrap())
}

/// Decode a BWIM v1 or v2 packet; `None` when it is not a well-formed packet
/// (same acceptance rules as `parse_bwim_packet`).
pub fn parse_packet(data: &[u8]) -> Option<Packet> {
    let size = data.len();
    if size < V1_HEADER || &data[..4] != MAGIC {
        return None;
    }
    let version = data[4];
    let count = data[5] as usize;
    let frame_size = u16_at(data, 6) as usize;
    let sequence = u32_at(data, 8);
    let (header, expected_frame, counters) = match version {
        1 => (V1_HEADER, V1_FRAME, None),
        2 => {
            if size < V2_HEADER {
                return None;
            }
            let c = DeviceCounters {
                queue_drops: u32_at(data, 12),
                acq_overruns: u32_at(data, 16),
                send_failures: u32_at(data, 20),
                wifi_reconnects: u16_at(data, 24),
            };
            (V2_HEADER, V2_FRAME, Some(c))
        }
        _ => return None,
    };
    if count < 1 || frame_size != expected_frame || count * frame_size != size - header {
        return None;
    }
    let mut frames = Vec::with_capacity(count);
    for k in 0..count {
        let f = &data[header + k * frame_size..header + (k + 1) * frame_size];
        let mut emg = [0u16; EMG_CHANNELS];
        let mut imu = [0f32; IMU_CHANNELS];
        let frame = if version == 1 {
            for (c, e) in emg.iter_mut().enumerate() {
                *e = u16_at(f, 16 + 2 * c);
            }
            for (c, v) in imu.iter_mut().enumerate() {
                *v = f32_at(f, 32 + 4 * c);
            }
            Frame {
                frame_id: u32_at(f, 0),
                frame_ts: u32_at(f, 4) as u64,
                imu_id: u32_at(f, 8),
                imu_ts: u32_at(f, 12) as u64,
                emg,
                imu,
                fresh: f[44],
                flags: 0,
            }
        } else {
            for (c, e) in emg.iter_mut().enumerate() {
                *e = u16_at(f, 24 + 2 * c);
            }
            for (c, v) in imu.iter_mut().enumerate() {
                *v = f32_at(f, 40 + 4 * c);
            }
            Frame {
                frame_id: u32_at(f, 0),
                frame_ts: u64_at(f, 4),
                imu_id: u32_at(f, 12),
                imu_ts: u64_at(f, 16),
                emg,
                imu,
                fresh: f[52],
                flags: f[53],
            }
        };
        frames.push(frame);
    }
    Some(Packet { version, sequence, frames, counters, arrival: f64::NAN })
}

/// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF), matching the firmware.
pub fn crc16_ccitt(data: &[u8], init: u16) -> u16 {
    let mut crc = init;
    for &byte in data {
        crc ^= (byte as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };
        }
    }
    crc
}

pub fn cobs_encode(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8];
    let (mut code_index, mut code) = (0usize, 1u8);
    for &byte in data {
        if byte == 0 {
            out[code_index] = code;
            code_index = out.len();
            code = 1;
            out.push(0);
        } else {
            out.push(byte);
            code += 1;
            if code == 0xFF {
                out[code_index] = code;
                code_index = out.len();
                code = 1;
                out.push(0);
            }
        }
    }
    out[code_index] = code;
    out
}

/// Inverse of [`cobs_encode`]; `None` for a malformed block.
pub fn cobs_decode(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    let (mut i, n) = (0usize, data.len());
    while i < n {
        let code = data[i] as usize;
        if code == 0 {
            return None;
        }
        let end = i + code;
        if end > n {
            return None;
        }
        out.extend_from_slice(&data[i + 1..end]);
        i = end;
        if code < 0xFF && i < n {
            out.push(0);
        }
    }
    Some(out)
}

/// What the firmware writes for one packet: COBS(packet + CRC16 LE) + 0x00.
pub fn encode_usb_frame(packet: &[u8]) -> Vec<u8> {
    let mut body = packet.to_vec();
    body.extend_from_slice(&crc16_ccitt(packet, 0xFFFF).to_le_bytes());
    let mut out = cobs_encode(&body);
    out.push(0);
    out
}

fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn strip(b: &[u8]) -> &[u8] {
    let start = b.iter().position(|&c| !is_ascii_ws(c)).unwrap_or(b.len());
    let end = b.iter().rposition(|&c| !is_ascii_ws(c)).map_or(start, |e| e + 1);
    &b[start..end.max(start)]
}

/// Incremental splitter/decoder for the binary USB stream (`UsbFrameDecoder`).
#[derive(Debug, Default)]
pub struct UsbFrameDecoder {
    tail: Vec<u8>,
    /// Most recent "INFO|..." reply seen on the stream.
    pub info_line: String,
}

impl UsbFrameDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `(packets, bad)`; `bad` counts frames failing COBS/CRC/format checks.
    /// Plain text lines (boot messages, INFO replies) are recognised and not counted.
    pub fn feed(&mut self, chunk: &[u8]) -> (Vec<Packet>, usize) {
        let mut packets = Vec::new();
        let mut bad = 0usize;
        let mut parts: Vec<Vec<u8>> = chunk.split(|&b| b == 0).map(|p| p.to_vec()).collect();
        let mut first = std::mem::take(&mut self.tail);
        first.extend_from_slice(&parts[0]);
        parts[0] = first;
        self.tail = parts.pop().unwrap_or_default();
        if self.tail.len() > USB_MAX_FRAME_BYTES {
            self.tail.clear();
            bad += 1;
        }
        for frame in parts {
            if frame.is_empty() {
                continue;
            }
            let decoded = if frame.len() <= USB_MAX_FRAME_BYTES { cobs_decode(&frame) } else { None };
            if let Some(dec) = decoded
                && dec.len() > 2
            {
                let (body, crc) = dec.split_at(dec.len() - 2);
                if u16::from_le_bytes([crc[0], crc[1]]) == crc16_ccitt(body, 0xFFFF)
                    && let Some(p) = parse_packet(body)
                {
                    packets.push(p);
                    continue;
                }
            }
            if looks_like_text(&frame) {
                let left = &frame[frame.iter().position(|&c| !is_ascii_ws(c)).unwrap_or(frame.len())..];
                if left.starts_with(b"INFO|") {
                    self.info_line = String::from_utf8_lossy(strip(&frame)).into_owned();
                }
                continue;
            }
            bad += 1;
        }
        (packets, bad)
    }
}

fn looks_like_text(frame: &[u8]) -> bool {
    let s = strip(frame);
    !s.is_empty() && s.contains(&b'|') && s.iter().all(|&b| (32..127).contains(&b) || b == 9 || b == 10 || b == 13)
}

/// `sign_message(secret, *parts)`: hex HMAC-SHA256 of the parts joined by "|".
pub fn sign_message(secret: &str, parts: &[String]) -> String {
    let message = parts.join("|");
    let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key length");
    mac.update(message.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Build a v2 packet (same helper as code/tests/test_emg_v4_core.py::make_v2_packet).
    pub fn make_v2_packet(sequence: u32, first_frame: u32, ts0: u64, n: usize) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&[2, n as u8]);
        out.extend_from_slice(&(V2_FRAME as u16).to_le_bytes());
        out.extend_from_slice(&sequence.to_le_bytes());
        for v in [1u32, 0, 0] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        for k in 0..n {
            let fid = first_frame.wrapping_add(k as u32);
            out.extend_from_slice(&fid.to_le_bytes());
            out.extend_from_slice(&(ts0 + 2000 * k as u64).to_le_bytes());
            out.extend_from_slice(&fid.to_le_bytes());
            out.extend_from_slice(&(ts0 + 2000 * k as u64).to_le_bytes());
            for c in 0..8u16 {
                out.extend_from_slice(&(1000 + c).to_le_bytes());
            }
            for v in [1.5f32, -2.5, 3.0] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&[1, 0, 0, 0]);
        }
        out
    }

    #[test]
    fn parses_v2() {
        let raw = make_v2_packet(7, 100, 5_000_000_000, 5);
        let p = parse_packet(&raw).unwrap();
        assert_eq!((p.version, p.sequence, p.frames.len()), (2, 7, 5));
        assert_eq!(p.frames[4].frame_id, 104);
        assert_eq!(p.frames[1].frame_ts, 5_000_002_000);
        assert_eq!(p.frames[0].emg[7], 1007);
        assert_eq!(p.frames[0].imu, [1.5, -2.5, 3.0]);
        assert_eq!(p.counters.unwrap().queue_drops, 1);
    }

    #[test]
    fn rejects_bad_packets() {
        let raw = make_v2_packet(1, 0, 0, 5);
        assert!(parse_packet(&raw[..raw.len() - 1]).is_none());
        assert!(parse_packet(b"XXXX").is_none());
        let mut v3 = raw.clone();
        v3[4] = 3;
        assert!(parse_packet(&v3).is_none());
    }

    #[test]
    fn usb_round_trip_and_text_lines() {
        let raw = make_v2_packet(3, 15, 0, 5);
        let mut stream = b"boot|ok\n\0".to_vec();
        stream.extend(encode_usb_frame(&raw));
        stream.extend(b"INFO|id=1|fw=2\r\n\0");
        stream.extend([5, 1, 2, 0]); // garbage frame
        let mut dec = UsbFrameDecoder::new();
        let (a, bad_a) = dec.feed(&stream[..10]);
        let (b, bad_b) = dec.feed(&stream[10..]);
        assert_eq!(a.len() + b.len(), 1);
        assert_eq!(bad_a + bad_b, 1);
        assert_eq!(dec.info_line, "INFO|id=1|fw=2");
    }

    #[test]
    fn hmac_known_vector() {
        // RFC 4231 test case 2: key "Jefe", data "what do ya want for nothing?"
        assert_eq!(
            sign_message("Jefe", &["what do ya want for nothing?".to_string()]),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }
}
