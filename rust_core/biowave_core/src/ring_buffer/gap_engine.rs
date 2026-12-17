//! Sequencing and gap integrity: Rust port of `PacketSequencer`, `StreamAssembler`,
//! `TimestampUnwrapper` and `segments_to_payload` from `code/core_engine/emg_v4_core.py`.
//!
//! Contract (unchanged): packets are released in sequence order; packets that never arrive
//! become explicit gap rows (NaN in every channel, `valid = 0`, the exact frame IDs,
//! timestamps and IMU IDs of -1, `host_received_s = NaN`); late and duplicate packets are
//! counted and never inserted; nothing is ever invented.

use crate::bwim_protocol::{DeviceCounters, FRAME_FLAG_LATE, Packet, TOTAL_CHANNELS};
use std::collections::{HashMap, HashSet, VecDeque};

pub const SEQ_MASK: u32 = 0xFFFF_FFFF;
pub const SEQ_HALF: u32 = 0x8000_0000;
pub const LATE_WINDOW_PACKETS: u32 = 1000;
pub const MAX_FILL_FRAMES: u32 = 5_000_000;
const RECENT_CAPACITY: usize = 256;

/// Frames the device produced but the host never received.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GapSegment {
    pub first_frame_id: u32,
    pub frame_count: u32,
    /// -1 when the missing packets are not identifiable.
    pub first_sequence: i64,
    pub packet_count: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    Packet(Packet),
    Gap(GapSegment),
    Restart,
}

#[derive(Debug, Clone, PartialEq)]
enum Released {
    Packet(Packet),
    Gap(u32, u32), // (first missing sequence, packets missing)
    Restart,
}

/// Releases packets in sequence order and reports what never arrived.
#[derive(Debug)]
pub struct PacketSequencer {
    pub max_pending: usize,
    pub max_wait_s: f64,
    next: Option<u32>,
    pending: HashMap<u32, (Packet, f64)>,
    recent: VecDeque<u32>,
    recent_set: HashSet<u32>,
    pub received: u64,
    pub duplicates: u64,
    pub late: u64,
    pub missing: u64,
    pub reordered: u64,
    pub restarts: u64,
}

impl PacketSequencer {
    pub fn new(max_pending: usize, max_wait_s: f64) -> Self {
        PacketSequencer {
            max_pending,
            max_wait_s,
            next: None,
            pending: HashMap::new(),
            recent: VecDeque::with_capacity(RECENT_CAPACITY),
            recent_set: HashSet::new(),
            received: 0,
            duplicates: 0,
            late: 0,
            missing: 0,
            reordered: 0,
            restarts: 0,
        }
    }

    fn remember(&mut self, seq: u32) {
        // Python: deque(maxlen=256) + a set; the set drops the oldest entry's value even if
        // a newer copy of the same number is still in the deque (kept identical here).
        if self.recent.len() == RECENT_CAPACITY
            && let Some(old) = self.recent.pop_front() {
                self.recent_set.remove(&old);
            }
        self.recent.push_back(seq);
        self.recent_set.insert(seq);
    }

    fn drain(&mut self, out: &mut Vec<Released>) {
        while let Some(next) = self.next {
            match self.pending.remove(&next) {
                Some((pkt, _)) => {
                    out.push(Released::Packet(pkt));
                    self.remember(next);
                    self.next = Some(next.wrapping_add(1));
                }
                None => break,
            }
        }
    }

    fn advance_over_gap(&mut self, out: &mut Vec<Released>) {
        let next = self.next.expect("advance_over_gap needs a release point");
        let nearest = *self
            .pending
            .keys()
            .min_by_key(|&&s| s.wrapping_sub(next))
            .expect("advance_over_gap needs a pending packet");
        let missing = nearest.wrapping_sub(next);
        out.push(Released::Gap(next, missing));
        self.missing += missing as u64;
        self.next = Some(nearest);
        self.drain(out);
    }

    fn push(&mut self, packet: Packet, now: f64) -> Vec<Released> {
        let mut out = Vec::new();
        let seq = packet.sequence;
        self.received += 1;
        let next = *self.next.get_or_insert(seq);
        let delta = seq.wrapping_sub(next);
        if delta >= SEQ_HALF {
            let behind = 0u32.wrapping_sub(delta); // SEQ_MASK + 1 - delta
            if self.recent_set.contains(&seq) {
                self.duplicates += 1;
            } else if behind <= LATE_WINDOW_PACKETS {
                self.late += 1;
            } else {
                self.restarts += 1;
                out.extend(self.flush());
                out.push(Released::Restart);
                self.next = Some(seq);
                self.pending.insert(seq, (packet, now));
                self.drain(&mut out);
            }
            return out;
        }
        if self.pending.contains_key(&seq) {
            self.duplicates += 1;
            return out;
        }
        if delta != 0 {
            self.reordered += 1;
        }
        self.pending.insert(seq, (packet, now));
        self.drain(&mut out);
        while self.pending.len() > self.max_pending {
            self.advance_over_gap(&mut out);
        }
        out
    }

    fn poll(&mut self, now: f64) -> Vec<Released> {
        let mut out = Vec::new();
        loop {
            let oldest = self.pending.values().map(|(_, a)| *a).fold(f64::INFINITY, f64::min);
            if self.pending.is_empty() || now - oldest < self.max_wait_s {
                break;
            }
            self.advance_over_gap(&mut out);
        }
        out
    }

    fn flush(&mut self) -> Vec<Released> {
        let mut out = Vec::new();
        while !self.pending.is_empty() {
            self.advance_over_gap(&mut out);
        }
        out
    }
}

/// Turns wrapping uint32 microsecond counters (BWIM v1) into a monotonic int64.
#[derive(Debug, Default)]
struct TimestampUnwrapper {
    last: Option<(i64, i64)>, // (last raw, last out)
}

impl TimestampUnwrapper {
    fn unwrap(&mut self, raw: i64) -> i64 {
        const SPAN: i64 = 1 << 32;
        let (last_raw, last_out) = *self.last.get_or_insert((raw, raw));
        let delta = (raw - last_raw + SPAN / 2).rem_euclid(SPAN) - SPAN / 2;
        let out = last_out + delta;
        self.last = Some((raw, out));
        out
    }
}

/// Loss / late / duplicate counters (`StreamAssembler.stats()`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AssemblerStats {
    pub packets_received: u64,
    pub packets_missing: u64,
    pub packets_late: u64,
    pub packets_duplicate: u64,
    pub packets_reordered: u64,
    pub frames_missing: u64,
    pub device_restarts: u64,
    pub device_counters: Option<DeviceCounters>,
}

/// PacketSequencer + frame-ID continuity + gap detection, producing ordered segments.
#[derive(Debug)]
pub struct StreamAssembler {
    pub sequencer: PacketSequencer,
    unwrapper: TimestampUnwrapper,
    last_frame_id: Option<u32>,
    seq_gap: Option<(u32, u32)>,
    pub gaps: Vec<GapSegment>,
    pub missing_frames: u64,
    pub device_restarts: u64,
    pub last_counters: Option<DeviceCounters>,
}

impl Default for StreamAssembler {
    fn default() -> Self {
        Self::new(5, 0.050)
    }
}

impl StreamAssembler {
    pub fn new(max_pending: usize, max_wait_s: f64) -> Self {
        StreamAssembler {
            sequencer: PacketSequencer::new(max_pending, max_wait_s),
            unwrapper: TimestampUnwrapper::default(),
            last_frame_id: None,
            seq_gap: None,
            gaps: Vec::new(),
            missing_frames: 0,
            device_restarts: 0,
            last_counters: None,
        }
    }

    fn consume(&mut self, released: Vec<Released>) -> Vec<Segment> {
        let mut segments = Vec::new();
        for item in released {
            let mut pkt = match item {
                Released::Gap(first, count) => {
                    self.seq_gap = Some((first, count));
                    continue;
                }
                Released::Restart => {
                    self.device_restarts += 1;
                    self.last_frame_id = None;
                    self.seq_gap = None;
                    segments.push(Segment::Restart);
                    continue;
                }
                Released::Packet(p) => p,
            };
            if pkt.version == 1 {
                for f in pkt.frames.iter_mut() {
                    f.frame_ts = self.unwrapper.unwrap(f.frame_ts as i64) as u64;
                }
            }
            let first = pkt.frames[0].frame_id;
            if let Some(last) = self.last_frame_id {
                let expected = last.wrapping_add(1);
                let jump = first.wrapping_sub(expected);
                if 0 < jump && jump < SEQ_HALF {
                    let (seq_first, seq_count) = match self.seq_gap {
                        Some((s, c)) => (s as i64, c),
                        None => (-1, 0),
                    };
                    let gap = GapSegment {
                        first_frame_id: expected,
                        frame_count: jump.min(MAX_FILL_FRAMES),
                        first_sequence: seq_first,
                        packet_count: seq_count,
                    };
                    self.gaps.push(gap);
                    self.missing_frames += gap.frame_count as u64;
                    segments.push(Segment::Gap(gap));
                } else if jump >= SEQ_HALF {
                    self.device_restarts += 1;
                    segments.push(Segment::Restart);
                }
            }
            self.seq_gap = None;
            self.last_frame_id = Some(pkt.frames[pkt.frames.len() - 1].frame_id);
            if pkt.counters.is_some() {
                self.last_counters = pkt.counters;
            }
            segments.push(Segment::Packet(pkt));
        }
        segments
    }

    pub fn push(&mut self, mut packet: Packet, now: f64) -> Vec<Segment> {
        packet.arrival = now;
        let released = self.sequencer.push(packet, now);
        self.consume(released)
    }

    pub fn poll(&mut self, now: f64) -> Vec<Segment> {
        let released = self.sequencer.poll(now);
        self.consume(released)
    }

    pub fn flush(&mut self) -> Vec<Segment> {
        let released = self.sequencer.flush();
        self.consume(released)
    }

    pub fn missing_packets(&self) -> u64 {
        self.sequencer.missing
    }

    pub fn stats(&self) -> AssemblerStats {
        let s = &self.sequencer;
        AssemblerStats {
            packets_received: s.received,
            packets_missing: s.missing,
            packets_late: s.late,
            packets_duplicate: s.duplicates,
            packets_reordered: s.reordered,
            frames_missing: self.missing_frames,
            device_restarts: self.device_restarts,
            device_counters: self.last_counters,
        }
    }
}

/// Per-sample arrays the GUI consumes (`segments_to_payload`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Payload {
    /// Row-major (rows, 11) float32: 8 EMG + roll/pitch/yaw; NaN rows for gaps.
    pub batch: Vec<f32>,
    pub packet_numbers: Vec<i64>,
    pub frame_ids: Vec<i64>,
    pub emg_timestamps: Vec<i64>,
    pub imu_ids: Vec<i64>,
    pub imu_timestamps: Vec<i64>,
    pub imu_fresh: Vec<u8>,
    pub late_flags: Vec<u8>,
    pub valid: Vec<u8>,
    pub host_received_s: Vec<f64>,
    pub source: String,
    pub host_received_monotonic: f64,
    pub packet_gap: u64,
    pub gap_frames: u64,
    pub device_counters: Option<DeviceCounters>,
    pub restart: bool,
    /// True when no packet or gap rows were produced (Python then returns float64 zeros).
    pub empty: bool,
}

impl Payload {
    pub fn rows(&self) -> usize {
        self.valid.len()
    }
}

pub fn segments_to_payload(segments: &[Segment], arrival: f64, source: &str) -> Payload {
    let mut p = Payload { source: source.to_string(), host_received_monotonic: arrival, ..Default::default() };
    let mut any_rows = false;
    for seg in segments {
        match seg {
            Segment::Gap(g) => {
                any_rows = true;
                let n = g.frame_count as usize;
                p.batch.extend(std::iter::repeat_n(f32::NAN, n * TOTAL_CHANNELS));
                p.frame_ids.extend((0..n as u64).map(|k| ((g.first_frame_id as u64 + k) & SEQ_MASK as u64) as i64));
                let pc = g.packet_count as usize;
                let per_packet = if pc != 0 && n.is_multiple_of(pc) { n / pc } else { 0 };
                if per_packet == 0 {
                    p.packet_numbers.extend(std::iter::repeat_n(-1i64, n));
                } else {
                    p.packet_numbers.extend(
                        (0..n).map(|k| (g.first_sequence + (k / per_packet) as i64) & SEQ_MASK as i64),
                    );
                }
                p.emg_timestamps.extend(std::iter::repeat_n(-1i64, n));
                p.imu_ids.extend(std::iter::repeat_n(-1i64, n));
                p.imu_timestamps.extend(std::iter::repeat_n(-1i64, n));
                p.imu_fresh.extend(std::iter::repeat_n(0u8, n));
                p.late_flags.extend(std::iter::repeat_n(0u8, n));
                p.valid.extend(std::iter::repeat_n(0u8, n));
                p.host_received_s.extend(std::iter::repeat_n(f64::NAN, n));
                p.packet_gap += g.packet_count as u64;
                p.gap_frames += n as u64;
            }
            Segment::Restart => p.restart = true,
            Segment::Packet(pkt) => {
                any_rows = true;
                for f in &pkt.frames {
                    p.batch.extend(f.emg.iter().map(|&v| v as f32));
                    p.batch.extend_from_slice(&f.imu);
                    p.packet_numbers.push(pkt.sequence as i64);
                    p.frame_ids.push(f.frame_id as i64);
                    p.emg_timestamps.push(f.frame_ts as i64);
                    p.imu_ids.push(f.imu_id as i64);
                    p.imu_timestamps.push(f.imu_ts as i64);
                    p.imu_fresh.push(f.fresh);
                    p.late_flags.push(f.flags & FRAME_FLAG_LATE);
                    p.valid.push(1);
                    p.host_received_s.push(pkt.arrival);
                }
                if pkt.counters.is_some() {
                    p.device_counters = pkt.counters;
                }
            }
        }
    }
    p.empty = !any_rows;
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bwim_protocol::{parse_packet, tests::make_v2_packet};

    fn pkt(seq: u32) -> Packet {
        parse_packet(&make_v2_packet(seq, 5 * seq, 0, 5)).unwrap()
    }

    #[test]
    fn loss_reorder_duplicate() {
        let mut asm = StreamAssembler::default();
        let mut segs = Vec::new();
        for (i, seq) in [0u32, 1, 2, 4, 3, 5, 5, 8, 9, 10].into_iter().enumerate() {
            segs.extend(asm.push(pkt(seq), i as f64 * 0.003));
        }
        segs.extend(asm.flush());
        let p = segments_to_payload(&segs, 1.0, "wireless");
        assert_eq!(p.frame_ids, (0..55).collect::<Vec<i64>>());
        let gaps: Vec<usize> = p.valid.iter().enumerate().filter(|(_, v)| **v == 0).map(|(i, _)| i).collect();
        assert_eq!(gaps, (30..40).collect::<Vec<_>>());
        assert_eq!(&p.packet_numbers[30..40], &[6, 6, 6, 6, 6, 7, 7, 7, 7, 7]);
        assert!(p.batch[30 * 11..40 * 11].iter().all(|v| v.is_nan()));
        let s = asm.stats();
        assert_eq!((s.packets_missing, s.packets_duplicate, s.frames_missing), (2, 1, 10));
    }

    #[test]
    fn poll_declares_gap_after_wait() {
        let mut asm = StreamAssembler::new(5, 0.05);
        assert_eq!(asm.push(pkt(0), 0.0).len(), 1);
        assert!(asm.push(pkt(2), 0.01).is_empty());
        assert!(asm.poll(0.03).is_empty());
        let segs = asm.poll(0.07);
        assert!(matches!(segs[0], Segment::Gap(GapSegment { first_frame_id: 5, frame_count: 5, first_sequence: 1, packet_count: 1 })));
    }

    #[test]
    fn v1_timestamps_unwrap() {
        let mut u = TimestampUnwrapper::default();
        assert_eq!(u.unwrap(4_294_967_000), 4_294_967_000);
        assert_eq!(u.unwrap(704), 4_294_968_000);
    }
}
