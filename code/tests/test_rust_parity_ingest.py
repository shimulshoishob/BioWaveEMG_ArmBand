"""Parity gate for Phase 3: Rust BWIM protocol, gap engine and receive threads.

* parse / COBS / CRC / USB decoding / HMAC signing must equal the Python functions.
* The Rust StreamAssembler must emit payloads identical to
  ``segments_to_payload(StreamAssembler(...))``: same keys, dtypes, shapes and values,
  including the NaN/Valid=0 gap rows, packet numbers, -1 timestamps and counters.
* main.WirelessStreamWorker must produce the same payloads and tracer numbers on the Rust
  path as on the Python path, over a real UDP socket.

Skipped when the optional `biowave_core` extension is not installed.
"""
import os
import socket
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

import emg_v4_core as core
from emg_v4_core import (StreamAssembler, UsbFrameDecoder, cobs_decode, cobs_encode, crc16_ccitt,
                         encode_usb_frame, parse_bwim_packet, segments_to_payload)
from test_emg_v4_core import make_v1_packet, make_v2_packet

try:
    import biowave_core
except ImportError:  # pragma: no cover
    biowave_core = None

SKIP = biowave_core is None or not hasattr(biowave_core, "Ingest")


def assert_payload_equal(test, a, b, ctx=""):
    test.assertEqual(list(a.keys()), list(b.keys()), ctx)
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, np.ndarray):
            test.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), f"{ctx} {key}")
            test.assertTrue(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), f"{ctx} {key}: {x} != {y}")
        else:
            test.assertEqual(x, y, f"{ctx} {key}")


def v1_packet(sequence, first_frame, ts0):
    frames = np.zeros(5, dtype=core.FRAME_DTYPE_V1)
    frames["frame_id"] = (first_frame + np.arange(5)) & 0xFFFFFFFF
    frames["frame_ts"] = (ts0 + 2000 * np.arange(5)) & 0xFFFFFFFF
    frames["imu_id"] = frames["frame_id"]
    frames["emg"] = np.arange(40).reshape(5, 8)
    frames["imu"] = -7.25
    frames["fresh"] = 1
    return core.BWIM_V1_HEADER.pack(b"BWIM", 1, 5, 48, sequence & 0xFFFFFFFF) + frames.tobytes()


def stream_script(rng, steps, v1=False):
    """Yield (datagram, time) pairs with loss, reordering, duplicates, late packets,
    frame-ID-only jumps, device restarts and sequence/timestamp wrap-around."""
    seq = int(rng.integers(0, 2**32)) if rng.random() < .3 else 0
    fid = int(rng.integers(0, 2**32)) if rng.random() < .3 else 0
    ts = int(rng.integers(2**32 - 50_000, 2**32)) if v1 else int(rng.integers(0, 2**40))
    t = 0.0
    held = []
    for _ in range(steps):
        r = rng.random()
        if r < .08:                                   # lose 1-4 packets
            k = int(rng.integers(1, 5)); seq += k; fid += 5 * k; ts += 10_000 * k
        elif r < .11:                                 # frames lost while Wi-Fi was down
            k = int(rng.integers(1, 40)); fid += k; ts += 2000 * k
        elif r < .12:                                 # device reboot
            seq = int(rng.integers(0, 2**32)); fid = int(rng.integers(0, 2**32))
        make = (lambda s, f, x: v1_packet(s, f, x)) if v1 else (
            lambda s, f, x: make_v2_packet(sequence=s & 0xFFFFFFFF, first_frame=f & 0xFFFFFFFF, ts0=x))
        pkt = make(seq, fid, ts)
        seq += 1; fid += 5; ts += 10_000
        t += float(rng.choice([0.0005, 0.002, 0.01, 0.03, 0.07]))
        if rng.random() < .08:                        # hold this one back: reordered or late
            held.append(pkt); continue
        if held and rng.random() < .5:
            yield held.pop(0), t
        if rng.random() < .03:
            yield pkt, t                              # duplicate
        if rng.random() < .02:
            yield b"BWIM\x02" + bytes(rng.integers(0, 256, int(rng.integers(0, 80)), dtype=np.uint8)), t
        yield pkt, t
    for pkt in held:
        t += 0.001
        yield pkt, t


@unittest.skipIf(SKIP, "biowave_core (Rust extension) is not installed")
class ProtocolParityTests(unittest.TestCase):
    def test_parse_matches(self):
        rng = np.random.default_rng(1)
        cases = [make_v2_packet(), make_v1_packet(), v1_packet(9, 2**32 - 2, 2**32 - 3000),
                 make_v2_packet(count=2), b"", b"BWIM", b"BWIM\x01", b"XXXX" + make_v2_packet()[4:],
                 make_v2_packet()[:-1], make_v2_packet() + b"\x00"]
        cases += [bytes(rng.integers(0, 256, int(n), dtype=np.uint8)) for n in rng.integers(0, 400, 50)]
        for raw in cases:
            py, rs = parse_bwim_packet(raw), biowave_core.parse_bwim_packet(raw)
            self.assertEqual(py is None, rs is None, raw[:12])
            if py is None:
                continue
            self.assertEqual((py.version, py.sequence), (rs["version"], rs["sequence"]))
            for name in ("frame_id", "frame_ts", "imu_id", "imu_ts", "emg", "imu", "fresh", "flags"):
                np.testing.assert_array_equal(np.asarray(py.frames[name]), rs[name], err_msg=name)
            self.assertEqual(py.device_counters, rs["device_counters"])

    def test_crc_cobs_usb_frame(self):
        rng = np.random.default_rng(2)
        for n in [0, 1, 253, 254, 255, 256, 600]:
            data = bytes(rng.integers(0, 256, n, dtype=np.uint8))
            zeros = bytes(n)
            for d in (data, zeros):
                self.assertEqual(biowave_core.crc16_ccitt(d), crc16_ccitt(d))
                self.assertEqual(biowave_core.cobs_encode(d), cobs_encode(d))
                self.assertEqual(biowave_core.cobs_decode(cobs_encode(d)), cobs_decode(cobs_encode(d)))
                self.assertEqual(biowave_core.encode_usb_frame(d), encode_usb_frame(d))
        for junk in (b"\x00", b"\x05\x01", b"\x02\x01\x00\x03"):
            self.assertEqual(biowave_core.cobs_decode(junk), cobs_decode(junk))

    def test_usb_decoder(self):
        rng = np.random.default_rng(3)
        stream = b"boot ok|1\r\n\x00" + b"".join(encode_usb_frame(make_v2_packet(sequence=s)) for s in range(20))
        stream += b"  INFO|id=AB|fw=2.1|rate=500 \r\n\x00" + b"\x05\x01\x02\x00" + bytes(3000) + b"\xff" * 2100 + b"\x00"
        stream += encode_usb_frame(make_v1_packet(sequence=99))
        py, rs = UsbFrameDecoder(), biowave_core.UsbFrameDecoder()
        i = 0
        while i < len(stream):
            k = int(rng.integers(1, 300)); chunk = stream[i:i + k]; i += k
            p_pkts, p_bad = py.feed(chunk)
            r_seqs, r_bad = rs.feed(chunk)
            self.assertEqual([p.sequence for p in p_pkts], r_seqs)
            self.assertEqual(p_bad, r_bad)
        self.assertEqual(py.info_line, rs.info_line)

    def test_sign_message(self):
        import main
        for secret, parts in [("k3y", ("START", 12, 1.5)), ("", ()), ("ß-unicode", ("WIFI", "ssid|x", None))]:
            self.assertEqual(biowave_core.sign_message(secret, *parts), main.sign_message(secret, *parts))


@unittest.skipIf(SKIP, "biowave_core (Rust extension) is not installed")
class AssemblerParityTests(unittest.TestCase):
    def run_script(self, seed, v1=False, max_pending=5, max_wait=0.05):
        rng = np.random.default_rng(seed)
        py, rs = StreamAssembler(max_pending, max_wait), biowave_core.StreamAssembler(max_pending, max_wait)
        pending, compared = [], 0
        for raw, t in stream_script(rng, int(rng.integers(20, 200)), v1=v1):
            pkt = parse_bwim_packet(raw)
            if pkt is not None:
                pending += py.push(pkt, t)
            self.assertEqual(rs.push(raw, t), pkt is not None)
            pending += py.poll(t); rs.poll(t)
            if rng.random() < .4:
                got = rs.take_payload(t, "wireless")
                if pending:
                    assert_payload_equal(self, segments_to_payload(pending, t, "wireless"), got, f"seed {seed}")
                    compared += 1
                else:
                    self.assertIsNone(got)
                pending = []
        pending += py.flush(); rs.flush()
        got = rs.take_payload(99.0, "wired_binary")
        if pending:
            assert_payload_equal(self, segments_to_payload(pending, 99.0, "wired_binary"), got, f"seed {seed} flush")
        self.assertEqual(py.stats(), rs.stats())
        return compared

    def test_v2_streams(self):
        total = sum(self.run_script(seed, max_pending=int(1 + seed % 7)) for seed in range(150))
        self.assertGreater(total, 1000)

    def test_v1_streams_with_timestamp_wrap(self):
        for seed in range(40):
            self.run_script(1000 + seed, v1=True)

    def test_existing_scenario(self):
        py, rs = StreamAssembler(), biowave_core.StreamAssembler()
        segs = []
        for i, seq in enumerate([0, 1, 2, 4, 3, 5, 5, 8, 9, 10]):
            raw = make_v2_packet(sequence=seq, first_frame=5 * seq)
            segs += py.push(parse_bwim_packet(raw), i * 0.003); rs.push(raw, i * 0.003)
        segs += py.flush(); rs.flush()
        got = rs.take_payload(1.0, "wireless")
        assert_payload_equal(self, segments_to_payload(segs, 1.0, "wireless"), got)
        np.testing.assert_array_equal(np.flatnonzero(got["valid"] == 0), np.arange(30, 40))
        self.assertTrue(np.isnan(got["batch"][got["valid"] == 0]).all())
        self.assertTrue((got["emg_timestamps"][got["valid"] == 0] == -1).all())


@unittest.skipIf(SKIP, "biowave_core (Rust extension) is not installed")
class UdpIngestTests(unittest.TestCase):
    def free_port(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]; s.close()
        return port

    def test_thread_payloads_match_python_assembler(self):
        rng = np.random.default_rng(7)
        script = list(stream_script(rng, 400))
        ing = biowave_core.Ingest.udp(self.free_port(), time.monotonic(), host="127.0.0.1")
        port = ing.local_port
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for raw, _ in script:
            tx.sendto(raw, ("127.0.0.1", port))
            time.sleep(0.0005)
        time.sleep(0.2)
        ing.stop()
        items = ing.poll(0)
        payloads = [i for i in items if isinstance(i, dict)]
        raws = [i for i in items if isinstance(i, tuple) and i[0] == "raw"]
        self.assertFalse([i for i in items if isinstance(i, tuple) and i[0] == "error"])
        # Same datagrams through the Python assembler, all at once (arrival times differ, so
        # compare everything except host_received_s / host_received_monotonic).
        py = StreamAssembler(); segs = []
        for raw, _ in script:
            pkt = parse_bwim_packet(raw)
            if pkt is not None:
                segs += py.push(pkt, 0.0)
        segs += py.flush()
        ref = segments_to_payload(segs, 0.0, "wireless")
        for key in ("batch", "packet_numbers", "frame_ids", "emg_timestamps", "imu_ids", "imu_timestamps",
                    "imu_fresh", "late_flags", "valid"):
            got = np.concatenate([p[key] for p in payloads])
            self.assertTrue(np.array_equal(got, ref[key], equal_nan=got.dtype.kind == "f"), key)
        self.assertEqual(len(raws), sum(parse_bwim_packet(r) is None for r, _ in script))
        stats = ing.stats()
        self.assertEqual(stats["packets_received"], sum(parse_bwim_packet(r) is not None for r, _ in script))
        self.assertEqual(stats["assembler"]["packets_missing"], py.stats()["packets_missing"])

    def test_host_clock_and_stop(self):
        before = time.monotonic()
        ing = biowave_core.Ingest.udp(self.free_port(), time.monotonic(), host="127.0.0.1")
        self.assertTrue(ing.running)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tx.sendto(make_v2_packet(sequence=1), ("127.0.0.1", ing.local_port))
        items = []
        deadline = time.monotonic() + 2
        while not items and time.monotonic() < deadline:
            items = ing.poll(0.1)
        after = time.monotonic()
        self.assertTrue(items)
        arrival = items[0]["host_received_s"][0]
        self.assertTrue(before <= arrival <= after, (before, arrival, after))
        ing.stop()
        self.assertFalse(ing.running)

    def test_bind_conflict_raises(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", 0))
        try:
            with self.assertRaises(OSError):
                biowave_core.Ingest.udp(s.getsockname()[1], time.monotonic(), host="256.0.0.1")
        finally:
            s.close()


@unittest.skipIf(SKIP or os.name != "posix", "needs biowave_core and a POSIX pseudo-terminal")
class UsbIngestPtyTests(unittest.TestCase):
    """The Rust USB receiver against a pseudo-terminal standing in for the armband.

    Baud 0 tells the serial library it is a pseudo-terminal (macOS refuses to set a real
    baud rate on one). Everything else is the code path a real COM port uses.
    """

    def test_stream_commands_gaps_and_info(self):
        import select
        import threading
        import tty
        master, slave = os.openpty(); tty.setraw(master)
        seen, stop = bytearray(), threading.Event()

        def device_side():
            while not stop.is_set():
                ready, _, _ = select.select([master], [], [], 0.05)
                if ready:
                    seen.extend(os.read(master, 1024))

        reader = threading.Thread(target=device_side, daemon=True); reader.start()
        try:
            ing = biowave_core.Ingest.usb(os.ttyname(slave), 0, time.monotonic(), keepalive=0.3)
            time.sleep(0.2)
            sequences = [0, 1, 2, 4, 5, 6]                      # packet 3 lost on the wire
            stream = b"boot|ok\r\n\x00INFO|id=AB12|fw=2.0|rate=500\n\x00"
            stream += b"".join(encode_usb_frame(make_v2_packet(sequence=s, first_frame=5 * s)) for s in sequences)
            stream += b"\x05\x01\x02\x00"                           # one corrupt frame
            for i in range(0, len(stream), 37):
                os.write(master, stream[i:i + 37]); time.sleep(0.002)
            time.sleep(0.8)
            ing.stop()
            items = ing.poll(0)
        finally:
            stop.set(); reader.join(1)
            os.close(master); os.close(slave)
        payloads = [i for i in items if isinstance(i, dict)]
        self.assertEqual([i for i in items if not isinstance(i, dict)], [])
        py = StreamAssembler(); segs = []
        for s in sequences:
            segs += py.push(parse_bwim_packet(make_v2_packet(sequence=s, first_frame=5 * s)), 0.0)
        segs += py.flush()
        ref = segments_to_payload(segs, 0.0, "wired_binary")
        for key in ("batch", "packet_numbers", "frame_ids", "emg_timestamps", "valid", "late_flags"):
            got = np.concatenate([p[key] for p in payloads])
            self.assertTrue(np.array_equal(got, ref[key], equal_nan=got.dtype.kind == "f"), key)
        self.assertEqual({p["source"] for p in payloads}, {"wired_binary"})
        stats = ing.stats()
        self.assertEqual((stats["packets_received"], stats["invalid_packets"]), (6, 1))
        self.assertEqual(stats["info_line"], "INFO|id=AB12|fw=2.0|rate=500")
        commands = bytes(seen).split(b"\n")
        self.assertEqual(commands[:2], [b"INFO", b"USBSTART"])
        self.assertIn(b"USBPING", commands)
        self.assertEqual(commands[-2:], [b"USBSTOP", b""])


@unittest.skipIf(SKIP or core.NATIVE_INGEST is None, "Rust receive thread not enabled")
class MainWirelessWorkerParityTests(unittest.TestCase):
    """main.WirelessStreamWorker on the Rust path vs the Python path, over real UDP."""

    def run_worker(self, script, native):
        from PyQt5.QtCore import QCoreApplication, Qt
        import main as app
        QCoreApplication.instance() or QCoreApplication([])
        saved = core.NATIVE_INGEST
        core.NATIVE_INGEST = saved if native else None
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]; probe.close()
            tracer = app.PacketTracer(); tracer.reset("wireless", 5)
            worker = app.WirelessStreamWorker(port, tracer=tracer)
            got = []
            worker.batch_received.connect(got.append, Qt.DirectConnection)
            worker.start(); time.sleep(0.25)
            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            for raw in script:
                tx.sendto(raw, ("127.0.0.1", port))
                time.sleep(0.002)
            time.sleep(0.4)
            worker.stop()
            return got, tracer.snapshot()
        finally:
            core.NATIVE_INGEST = saved

    def test_same_payloads_and_tracer_counts(self):
        rng = np.random.default_rng(11)
        script = [raw for raw, _ in stream_script(rng, 150)]
        legacy = bytes(np.zeros(48 * 5, np.uint8))            # headerless legacy packet -> Python handling
        script = script[:40] + [legacy, b"junk"] + script[40:]
        rs_payloads, rs_snap = self.run_worker(script, native=True)
        py_payloads, py_snap = self.run_worker(script, native=False)
        self.assertEqual([p["source"] for p in rs_payloads if p["source"] != "wireless"],
                         [p["source"] for p in py_payloads if p["source"] != "wireless"])
        for key in ("batch", "packet_numbers", "frame_ids", "emg_timestamps", "imu_ids", "imu_timestamps",
                    "imu_fresh", "late_flags", "valid"):
            a = np.concatenate([p[key] for p in rs_payloads if p["source"] == "wireless"])
            b = np.concatenate([p[key] for p in py_payloads if p["source"] == "wireless"])
            self.assertTrue(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), key)
        for key in ("received", "missing", "out_of_order", "late", "duplicate", "frames_missing", "invalid",
                    "samples", "bytes", "device_counters"):
            self.assertEqual(rs_snap[key], py_snap[key], key)


if __name__ == "__main__":
    unittest.main()
