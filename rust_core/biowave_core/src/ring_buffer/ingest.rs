//! Dedicated OS-thread receivers for the BWIM stream (UDP and USB serial).
//!
//! Each receiver mirrors the loop of the Python worker it replaces (`WirelessStreamWorker.run`
//! and `SerialWorker._run_binary` in `code/apps/main.py`): drain the transport, decode, sequence
//! through [`StreamAssembler`], merge segments for ~20 ms, and hand one payload to the
//! consumer. The hand-off is a lock-free single-producer/single-consumer ring (`rtrb`); if
//! the consumer stalls, items wait in a local overflow queue, so nothing is ever dropped
//! (the Python version queued Qt signals without bound, with the same effect).
//!
//! Host time: all arrival times are expressed on the caller's clock. The caller passes its
//! `time.monotonic()` at start-up; the thread adds the elapsed `Instant` time to it.

use crate::bwim_protocol::{Packet, UsbFrameDecoder, parse_packet};
use crate::ring_buffer::gap_engine::{AssemblerStats, Payload, Segment, StreamAssembler, segments_to_payload};
use rtrb::{Consumer, Producer, RingBuffer};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const RING_CAPACITY: usize = 4096;
pub const ARRIVAL_HISTORY: usize = 200; // WirelessStats.arrival_intervals maxlen

#[derive(Debug, Clone, Copy)]
pub struct IngestConfig {
    /// Merge interval before a payload is handed over (STREAM_EMIT_INTERVAL_S).
    pub emit_interval_s: f64,
    /// Transport read timeout (0.02 s in both Python workers).
    pub read_timeout_s: f64,
    pub max_pending: usize,
    pub max_wait_s: f64,
}

impl Default for IngestConfig {
    fn default() -> Self {
        IngestConfig { emit_interval_s: 0.020, read_timeout_s: 0.020, max_pending: 5, max_wait_s: 0.050 }
    }
}

/// What the receive thread hands to the consumer.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // payloads are moved, never copied
pub enum Item {
    Payload(Payload),
    /// A datagram that is not a BWIM packet (legacy raw frames or garbage), for the caller's
    /// own legacy handling; `arrival` is on the caller's clock.
    Raw { data: Vec<u8>, arrival: f64 },
    /// The transport failed; the thread has stopped reading.
    Error(String),
}

/// Transport counters (what `PacketTracer.observe_packet` / `observe_invalid_packet` record).
#[derive(Debug, Clone, Default)]
pub struct TransportStats {
    pub packets_received: u64,
    pub invalid_packets: u64,
    pub samples: u64,
    pub bytes: u64,
    pub last_arrival: Option<f64>,
    pub max_gap_s: f64,
    pub arrival_intervals: VecDeque<f64>,
    pub assembler: AssemblerStats,
    pub info_line: String,
}

impl TransportStats {
    fn observe_packet(&mut self, frames: usize, bytes: usize, arrival: f64) {
        self.packets_received += 1;
        if let Some(last) = self.last_arrival {
            if self.arrival_intervals.len() == ARRIVAL_HISTORY {
                self.arrival_intervals.pop_front();
            }
            self.arrival_intervals.push_back(arrival - last);
            self.max_gap_s = self.max_gap_s.max(arrival - last);
        }
        self.last_arrival = Some(arrival);
        self.samples += frames as u64;
        self.bytes += bytes as u64;
    }

    /// Population standard deviation of the recent inter-arrival times, in ms (WirelessStats.jitter_ms).
    pub fn jitter_ms(&self) -> f64 {
        let n = self.arrival_intervals.len();
        if n < 2 {
            return 0.0;
        }
        let mean = self.arrival_intervals.iter().sum::<f64>() / n as f64;
        let var = self.arrival_intervals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
        var.sqrt() * 1000.0
    }
}

#[derive(Default)]
struct Notify {
    ready: Mutex<bool>,
    cv: Condvar,
}

impl Notify {
    fn signal(&self) {
        let mut r = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        *r = true;
        self.cv.notify_one();
    }

    fn wait(&self, timeout: Duration) {
        let r = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        let (mut r, _) = self.cv.wait_timeout_while(r, timeout, |ready| !*ready).unwrap_or_else(|e| e.into_inner());
        *r = false;
    }
}

struct Shared {
    running: AtomicBool,
    stats: Mutex<TransportStats>,
    notify: Notify,
    /// Items still in the overflow queue when the thread exited; handed out after the ring.
    leftover: Mutex<VecDeque<Item>>,
}

/// Producer side used by the receive thread.
struct Outbox {
    producer: Producer<Item>,
    overflow: VecDeque<Item>,
    shared: Arc<Shared>,
}

impl Outbox {
    fn send(&mut self, item: Item) {
        self.overflow.push_back(item);
        self.pump();
    }

    fn pump(&mut self) {
        let mut sent = false;
        while let Some(item) = self.overflow.pop_front() {
            match self.producer.push(item) {
                Ok(()) => sent = true,
                Err(rtrb::PushError::Full(item)) => {
                    self.overflow.push_front(item);
                    break;
                }
            }
        }
        if sent {
            self.shared.notify.signal();
        }
    }

    /// At shutdown, park whatever the ring could not take so the consumer still gets it.
    fn close(&mut self) {
        self.pump();
        if !self.overflow.is_empty() {
            let mut left = self.shared.leftover.lock().unwrap_or_else(|e| e.into_inner());
            left.extend(self.overflow.drain(..));
        }
        self.shared.notify.signal();
    }
}

/// Clock on the caller's `time.monotonic()` axis.
#[derive(Clone, Copy)]
struct HostClock {
    origin: Instant,
    origin_host_s: f64,
}

impl HostClock {
    fn now(&self) -> f64 {
        self.origin_host_s + self.origin.elapsed().as_secs_f64()
    }
}

/// Common sequencing/emission state shared by both transports.
struct Pipeline {
    asm: StreamAssembler,
    pending: Vec<Segment>,
    last_emit: f64,
    source: &'static str,
    out: Outbox,
}

impl Pipeline {
    fn sync_stats(&self) {
        let mut st = self.out.shared.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.assembler = self.asm.stats();
    }

    fn emit(&mut self, now: f64) {
        if !self.pending.is_empty() {
            let payload = segments_to_payload(&self.pending, now, self.source);
            self.pending.clear();
            self.sync_stats();
            self.out.send(Item::Payload(payload));
        } else {
            self.sync_stats();
        }
    }

    fn push(&mut self, pkt: Packet, now: f64) {
        let segs = self.asm.push(pkt, now);
        self.pending.extend(segs);
    }

    fn poll(&mut self, now: f64) {
        let segs = self.asm.poll(now);
        self.pending.extend(segs);
    }

    fn finish(&mut self, now: f64) {
        let segs = self.asm.flush();
        self.pending.extend(segs);
        self.emit(now);
        self.out.close();
    }
}

/// Handle to a running receiver; dropping it stops the thread.
pub struct Ingest {
    shared: Arc<Shared>,
    consumer: Consumer<Item>,
    thread: Option<JoinHandle<()>>,
    pub local_addr: Option<SocketAddr>,
}

impl Ingest {
    fn spawn<F>(host_now_s: f64, cfg: IngestConfig, source: &'static str, name: &str, body: F) -> std::io::Result<Self>
    where
        F: FnOnce(Pipeline, HostClock, Arc<Shared>) + Send + 'static,
    {
        let (producer, consumer) = RingBuffer::new(RING_CAPACITY);
        let shared = Arc::new(Shared {
            running: AtomicBool::new(true),
            stats: Mutex::new(TransportStats::default()),
            notify: Notify::default(),
            leftover: Mutex::new(VecDeque::new()),
        });
        let clock = HostClock { origin: Instant::now(), origin_host_s: host_now_s };
        let pipeline = Pipeline {
            asm: StreamAssembler::new(cfg.max_pending, cfg.max_wait_s),
            pending: Vec::new(),
            last_emit: clock.now(),
            source,
            out: Outbox { producer, overflow: VecDeque::new(), shared: shared.clone() },
        };
        let sh = shared.clone();
        let thread = std::thread::Builder::new().name(name.to_string()).spawn(move || body(pipeline, clock, sh))?;
        Ok(Ingest { shared, consumer, thread: Some(thread), local_addr: None })
    }

    /// Start a UDP receiver bound to `bind` (e.g. "0.0.0.0:5000").
    pub fn udp(bind: &str, recv_buffer_bytes: usize, host_now_s: f64, cfg: IngestConfig) -> std::io::Result<Self> {
        let addr: SocketAddr = bind
            .parse()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{bind}: {e}")))?;
        let sock = socket2::Socket::new(socket2::Domain::for_address(addr), socket2::Type::DGRAM, Some(socket2::Protocol::UDP))?;
        sock.set_reuse_address(true)?;
        let _ = sock.set_recv_buffer_size(recv_buffer_bytes); // best effort, like the Python worker
        sock.bind(&addr.into())?;
        let sock: UdpSocket = sock.into();
        sock.set_read_timeout(Some(Duration::from_secs_f64(cfg.read_timeout_s.max(0.001))))?;
        let local = sock.local_addr().ok();
        let mut ing = Self::spawn(host_now_s, cfg, "wireless", "biowave-udp", move |p, clock, sh| {
            run_udp(sock, p, clock, sh, cfg)
        })?;
        ing.local_addr = local;
        Ok(ing)
    }

    /// Start a USB serial receiver (BWIM v2 over COBS, USBSTART/USBPING/USBSTOP keepalive).
    pub fn usb_serial(port: &str, baud: u32, host_now_s: f64, cfg: IngestConfig, keepalive_s: f64) -> std::io::Result<Self> {
        let port = port.to_string();
        Self::spawn(host_now_s, cfg, "wired_binary", "biowave-usb", move |p, clock, sh| {
            run_usb(&port, baud, p, clock, sh, cfg, keepalive_s)
        })
    }

    /// Take everything available; waits up to `timeout` if nothing is ready yet.
    pub fn poll(&mut self, timeout: Duration) -> Vec<Item> {
        let mut items = self.take_ready();
        if items.is_empty() && !timeout.is_zero() {
            self.shared.notify.wait(timeout);
            items = self.take_ready();
        }
        items
    }

    fn take_ready(&mut self) -> Vec<Item> {
        let mut items = Vec::new();
        while let Ok(item) = self.consumer.pop() {
            items.push(item);
        }
        // Leftovers are only written after the thread's final push, so they always come
        // after everything that went through the ring.
        if self.consumer.is_empty() {
            let mut left = self.shared.leftover.lock().unwrap_or_else(|e| e.into_inner());
            items.extend(left.drain(..));
        }
        items
    }

    pub fn stats(&self) -> TransportStats {
        self.shared.stats.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn is_running(&self) -> bool {
        self.thread.as_ref().is_some_and(|t| !t.is_finished())
    }

    /// Ask the thread to stop and wait for it (it flushes the reorder buffer first).
    pub fn stop(&mut self) {
        self.shared.running.store(false, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join(); // the thread exits within one read timeout and never blocks on the ring
        }
    }
}

impl Drop for Ingest {
    fn drop(&mut self) {
        self.shared.running.store(false, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run_udp(sock: UdpSocket, mut p: Pipeline, clock: HostClock, sh: Arc<Shared>, cfg: IngestConfig) {
    let mut buf = [0u8; 2048];
    while sh.running.load(Ordering::Relaxed) {
        let data = match sock.recv_from(&mut buf) {
            Ok((n, _)) => Some(n),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => None,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            // Windows reports ICMP port-unreachable on a UDP socket as ConnectionReset; it is
            // not a receive failure, so keep reading.
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => continue,
            Err(e) => {
                p.out.send(Item::Error(format!("Wireless stream error: {e}")));
                break;
            }
        };
        p.out.pump();
        let now = clock.now();
        if let Some(n) = data {
            let bytes = &buf[..n];
            match parse_packet(bytes) {
                Some(pkt) => {
                    sh.stats.lock().unwrap_or_else(|e| e.into_inner()).observe_packet(pkt.frames.len(), n, now);
                    p.push(pkt, now);
                }
                None => {
                    // Python: emit pending segments first, then hand over the legacy datagram.
                    p.emit(now);
                    p.out.send(Item::Raw { data: bytes.to_vec(), arrival: now });
                }
            }
        }
        p.poll(now);
        if !p.pending.is_empty() && (data.is_none() || now - p.last_emit >= cfg.emit_interval_s) {
            p.emit(now);
            p.last_emit = now;
        }
    }
    p.finish(clock.now());
}

fn run_usb(
    port_name: &str,
    baud: u32,
    mut p: Pipeline,
    clock: HostClock,
    sh: Arc<Shared>,
    cfg: IngestConfig,
    keepalive_s: f64,
) {
    let open = || -> serialport::Result<Box<dyn serialport::SerialPort>> {
        let mut port = serialport::new(port_name, baud)
            .timeout(Duration::from_secs_f64(cfg.read_timeout_s.max(0.001)))
            .dtr_on_open(false) // do not reset the ESP32 when the port opens
            .open()?;
        let _ = port.write_request_to_send(false);
        let _ = port.clear(serialport::ClearBuffer::Input);
        Ok(port)
    };
    let mut port = match open() {
        Ok(port) => port,
        Err(e) => {
            p.out.send(Item::Error(e.to_string()));
            p.finish(clock.now());
            return;
        }
    };
    let mut decoder = UsbFrameDecoder::new();
    let mut last_command: Option<f64> = None;
    let mut last_packet: Option<f64> = None;
    let mut failed = false;
    let mut buf = vec![0u8; 65536];
    if let Err(e) = port.write_all(b"INFO\n") {
        p.out.send(Item::Error(e.to_string()));
        failed = true;
    }
    while !failed && sh.running.load(Ordering::Relaxed) {
        p.out.pump();
        let now = clock.now();
        if last_command.is_none_or(|t| now - t >= keepalive_s) {
            let streaming = last_packet.is_some_and(|t| now - t < keepalive_s);
            let cmd: &[u8] = if streaming { b"USBPING\n" } else { b"USBSTART\n" };
            if let Err(e) = port.write_all(cmd) {
                p.out.send(Item::Error(e.to_string()));
                failed = true;
                break;
            }
            last_command = Some(now);
        }
        let waiting = port.bytes_to_read().unwrap_or(0) as usize;
        let want = waiting.clamp(1, buf.len());
        let n = match port.read(&mut buf[..want]) {
            Ok(n) => n,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => 0,
            Err(e) => {
                p.out.send(Item::Error(e.to_string()));
                failed = true;
                break;
            }
        };
        let now = clock.now();
        if n > 0 {
            let (packets, bad) = decoder.feed(&buf[..n]);
            {
                let mut st = sh.stats.lock().unwrap_or_else(|e| e.into_inner());
                st.invalid_packets += bad as u64;
                if !decoder.info_line.is_empty() && st.info_line.is_empty() {
                    st.info_line = decoder.info_line.clone();
                }
                for pkt in &packets {
                    st.observe_packet(pkt.frames.len(), 0, now);
                }
            }
            for pkt in packets {
                last_packet = Some(now);
                p.push(pkt, now);
            }
        }
        p.poll(now);
        if !p.pending.is_empty() && now - p.last_emit >= cfg.emit_interval_s {
            p.emit(now);
            p.last_emit = now;
        }
    }
    p.finish(clock.now());
    if !failed {
        // No flush(): on POSIX it is tcdrain(), which blocks until the other side reads.
        // write_all() already honours the port timeout.
        let _ = port.write_all(b"USBSTOP\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bwim_protocol::tests::make_v2_packet;

    #[test]
    fn udp_end_to_end_with_loss() {
        let mut ing = Ingest::udp("127.0.0.1:0", 1 << 20, 100.0, IngestConfig::default()).unwrap();
        let addr = ing.local_addr.unwrap();
        let tx = UdpSocket::bind("127.0.0.1:0").unwrap();
        std::thread::sleep(Duration::from_millis(50));
        for seq in [0u32, 1, 2, 4, 3, 5, 5, 8, 9, 10] {
            tx.send_to(&make_v2_packet(seq, 5 * seq, 0, 5), addr).unwrap();
            std::thread::sleep(Duration::from_millis(3));
        }
        tx.send_to(b"not a packet", addr).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        ing.stop();
        let mut frame_ids = Vec::new();
        let mut valid = Vec::new();
        let mut raw = 0;
        for item in ing.poll(Duration::ZERO) {
            match item {
                Item::Payload(p) => {
                    assert!(p.host_received_monotonic >= 100.0);
                    frame_ids.extend(p.frame_ids);
                    valid.extend(p.valid);
                }
                Item::Raw { .. } => raw += 1,
                Item::Error(e) => panic!("{e}"),
            }
        }
        assert_eq!(frame_ids, (0..55).collect::<Vec<i64>>());
        assert_eq!(valid.iter().filter(|v| **v == 0).count(), 10);
        assert_eq!(raw, 1);
        let st = ing.stats();
        assert_eq!(st.packets_received, 10);
        assert_eq!(st.assembler.packets_missing, 2);
    }
}
