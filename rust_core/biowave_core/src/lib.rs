//! BioWave native core.
//!
//! * [`features_231`]: the canonical RF feature extractor (15 per channel + RMS ratios + correlations).
//! * [`dsp`]: causal band-pass + notch preprocessor and REST/FLEX calibration.
//! * [`bwim_protocol`]: BWIM v1/v2 packet parser, USB framing (COBS + CRC) and HMAC command signing.
//! * [`ring_buffer`]: receive threads, lock-free hand-off ring and the Valid=0 gap engine.
//! * [`model`], [`gating`]: exported models and the mouse controller's decision logic.
//!
//! With the `python` feature (enabled by maturin) this crate is also the `biowave_core`
//! Python extension module. Every function here has a pure-Python reference in `code/`
//! and a parity test in `code/tests/`.

pub mod bwim_protocol;
pub mod dsp;
pub mod features_231;
pub mod gating;
pub mod model;
pub mod ring_buffer;

#[cfg(feature = "python")]
mod python {
    use crate::dsp;
    use crate::features_231 as f;
    use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    fn c_slice<'a>(a: &'a PyReadonlyArray2<'_, f32>, what: &str) -> PyResult<&'a [f32]> {
        // as_slice() also accepts Fortran-ordered arrays (in column-major order), so check
        // C order explicitly: the Rust code reads data[row * channels + channel].
        if !a.is_c_contiguous() {
            return Err(PyValueError::new_err(format!("{what} must be a C-contiguous float32 array")));
        }
        a.as_slice().map_err(|_| PyValueError::new_err(format!("{what} must be a C-contiguous float32 array")))
    }

    fn slice1<'a>(a: &'a PyReadonlyArray1<'_, f32>, what: &str) -> PyResult<&'a [f32]> {
        a.as_slice().map_err(|_| PyValueError::new_err(format!("{what} must be a contiguous float32 array")))
    }

    /// extract_231_features(window, sample_rate=500.0) -> numpy.ndarray[float32]
    ///
    /// `window` is a C-contiguous float32 array shaped (samples, channels). Returns the
    /// 15N + N + N(N-1)/2 feature vector of rf_features.extract_window_features_legacy
    /// (231 values for 8 EMG + 3 IMU channels). Does not transpose; the Python wrapper does.
    #[pyfunction]
    #[pyo3(signature = (window, sample_rate = 500.0))]
    fn extract_231_features<'py>(
        py: Python<'py>,
        window: PyReadonlyArray2<'py, f32>,
        sample_rate: f64,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let shape = window.shape();
        let (n_samples, n_channels) = (shape[0], shape[1]);
        let data = c_slice(&window, "window")?;
        let out = py
            .detach(|| f::extract_features(data, n_samples, n_channels, sample_rate))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// feature_count(n_channels) -> int
    #[pyfunction]
    fn feature_count(n_channels: usize) -> usize {
        f::feature_count(n_channels)
    }

    /// Causal, stateful band-pass + notch processor (emg_v4_core.RealTimePreprocessor).
    #[pyclass(name = "Preprocessor", module = "biowave_core")]
    struct PyPreprocessor {
        inner: dsp::Preprocessor,
    }

    #[pymethods]
    impl PyPreprocessor {
        #[new]
        #[pyo3(signature = (channels, sample_rate = 500.0, highpass_hz = 20.0, lowpass_hz = 220.0, notch_hz = 50.0, notch_q = 30.0))]
        fn new(channels: usize, sample_rate: f64, highpass_hz: f64, lowpass_hz: f64, notch_hz: f64, notch_q: f64) -> PyResult<Self> {
            let cfg = dsp::PreprocessingConfig { sample_rate, highpass_hz, lowpass_hz, notch_hz, notch_q };
            dsp::Preprocessor::new(channels, &cfg)
                .map(|inner| PyPreprocessor { inner })
                .map_err(|e| PyValueError::new_err(e.to_string()))
        }

        #[getter]
        fn channels(&self) -> usize {
            self.inner.channels()
        }

        /// process(samples, baseline, scale, normalize=True) -> float32 (rows, channels)
        #[pyo3(signature = (samples, baseline, scale, normalize = true))]
        fn process<'py>(
            &mut self,
            py: Python<'py>,
            samples: PyReadonlyArray2<'py, f32>,
            baseline: PyReadonlyArray1<'py, f32>,
            scale: PyReadonlyArray1<'py, f32>,
            normalize: bool,
        ) -> PyResult<Bound<'py, PyArray2<f32>>> {
            let shape = samples.shape();
            let (rows, cols) = (shape[0], shape[1]);
            if cols != self.inner.channels() {
                return Err(PyValueError::new_err("invalid sample batch for preprocessing"));
            }
            let data = c_slice(&samples, "samples")?;
            let base = slice1(&baseline, "baseline")?;
            let sc = slice1(&scale, "scale")?;
            let inner = &mut self.inner;
            let out = py
                .detach(|| inner.process(data, base, sc, normalize))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let arr = PyArray1::from_vec(py, out);
            arr.reshape([rows, cols])
        }

        fn reset(&mut self) {
            self.inner.reset();
        }

        /// Filter coefficients as a dict (hp_a, lp_a, b0, b1, b2, a1, a2).
        fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let c = self.inner.coefficients();
            let d = PyDict::new(py);
            for (k, v) in [("hp_a", c.hp_a), ("lp_a", c.lp_a), ("b0", c.b0), ("b1", c.b1), ("b2", c.b2), ("a1", c.a1), ("a2", c.a2)] {
                d.set_item(k, v)?;
            }
            Ok(d)
        }

        /// Filter state as a dict of float64 arrays (hp_x, hp_y, lp_y, z1, z2).
        fn get_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let s = self.inner.state();
            let d = PyDict::new(py);
            for (k, v) in [("hp_x", &s.hp_x), ("hp_y", &s.hp_y), ("lp_y", &s.lp_y), ("z1", &s.z1), ("z2", &s.z2)] {
                d.set_item(k, PyArray1::from_slice(py, v))?;
            }
            Ok(d)
        }

        fn set_state(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
            let get = |k: &str| -> PyResult<Vec<f64>> {
                let item = state.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("missing state key {k}")))?;
                item.extract::<Vec<f64>>()
            };
            let st = dsp::FilterState { hp_x: get("hp_x")?, hp_y: get("hp_y")?, lp_y: get("lp_y")?, z1: get("z1")?, z2: get("z2")? };
            self.inner.set_state(st).map_err(|e| PyValueError::new_err(e.to_string()))
        }
    }

    /// compute_calibration(rest, flex, dead_std=1e-3, rest_noise_limit=80.0,
    ///                     min_activation_ratio=1.25, saturation_limit=65534.0) -> dict
    ///
    /// REST/FLEX statistics and per-channel verdicts. The caller checks shapes and the
    /// minimum sample count (emg_v4_core.compute_calibration does).
    #[pyfunction]
    #[pyo3(signature = (rest, flex, dead_std = 1e-3, rest_noise_limit = 80.0, min_activation_ratio = 1.25, saturation_limit = Some(65534.0)))]
    fn compute_calibration<'py>(
        py: Python<'py>,
        rest: PyReadonlyArray2<'py, f32>,
        flex: PyReadonlyArray2<'py, f32>,
        dead_std: f64,
        rest_noise_limit: f64,
        min_activation_ratio: f64,
        saturation_limit: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let nc = rest.shape()[1];
        if flex.shape()[1] != nc {
            return Err(PyValueError::new_err("REST and FLEX must be 2-D with identical channel count"));
        }
        let r = c_slice(&rest, "rest")?;
        let fl = c_slice(&flex, "flex")?;
        let limits = dsp::CalibrationLimits { dead_std, rest_noise_limit, min_activation_ratio, saturation_limit };
        let cal = py
            .detach(|| dsp::compute_calibration(r, fl, nc, &limits))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("rest_baseline", PyArray1::from_vec(py, cal.rest_baseline))?;
        d.set_item("rest_std", PyArray1::from_vec(py, cal.rest_std))?;
        d.set_item("rest_rms", PyArray1::from_vec(py, cal.rest_rms))?;
        d.set_item("flex_rms", PyArray1::from_vec(py, cal.flex_rms))?;
        d.set_item("flex_peak", PyArray1::from_vec(py, cal.flex_peak))?;
        d.set_item("activation_scale", PyArray1::from_vec(py, cal.activation_scale))?;
        d.set_item("quality", cal.quality)?;
        d.set_item("reasons", cal.reasons)?;
        d.set_item("valid", cal.valid)?;
        Ok(d)
    }

    // ------------------------------------------------------------------------------------
    // Phase 3: BWIM protocol, gap engine and receive threads
    // ------------------------------------------------------------------------------------
    use crate::bwim_protocol as bwim;
    use crate::ring_buffer::gap_engine as stream;
    use crate::ring_buffer::ingest;
    use pyo3::types::{PyBytes, PyList, PyTuple};
    use std::time::Duration;

    fn counters_dict<'py>(py: Python<'py>, c: Option<bwim::DeviceCounters>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if let Some(c) = c {
            d.set_item("queue_drops", c.queue_drops)?;
            d.set_item("acq_overruns", c.acq_overruns)?;
            d.set_item("send_failures", c.send_failures)?;
            d.set_item("wifi_reconnects", c.wifi_reconnects)?;
        }
        Ok(d)
    }

    /// The dict `segments_to_payload` builds, with the same keys, dtypes and shapes.
    fn payload_dict<'py>(py: Python<'py>, p: stream::Payload) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if p.empty {
            // segments_to_payload returns float64 zeros when there are no rows.
            d.set_item("batch", PyArray1::<f64>::zeros(py, [0], false).reshape([0, bwim::TOTAL_CHANNELS])?)?;
            for k in ["packet_numbers", "frame_ids", "emg_timestamps", "imu_ids", "imu_timestamps", "imu_fresh",
                      "late_flags", "valid", "host_received_s"] {
                d.set_item(k, PyArray1::<f64>::zeros(py, [0], false))?;
            }
        } else {
            let rows = p.rows();
            d.set_item("batch", PyArray1::from_vec(py, p.batch).reshape([rows, bwim::TOTAL_CHANNELS])?)?;
            d.set_item("packet_numbers", PyArray1::from_vec(py, p.packet_numbers))?;
            d.set_item("frame_ids", PyArray1::from_vec(py, p.frame_ids))?;
            d.set_item("emg_timestamps", PyArray1::from_vec(py, p.emg_timestamps))?;
            d.set_item("imu_ids", PyArray1::from_vec(py, p.imu_ids))?;
            d.set_item("imu_timestamps", PyArray1::from_vec(py, p.imu_timestamps))?;
            d.set_item("imu_fresh", PyArray1::from_vec(py, p.imu_fresh))?;
            d.set_item("late_flags", PyArray1::from_vec(py, p.late_flags))?;
            d.set_item("valid", PyArray1::from_vec(py, p.valid))?;
            d.set_item("host_received_s", PyArray1::from_vec(py, p.host_received_s))?;
        }
        d.set_item("source", p.source)?;
        d.set_item("host_received_monotonic", p.host_received_monotonic)?;
        d.set_item("packet_gap", p.packet_gap)?;
        d.set_item("gap_frames", p.gap_frames)?;
        d.set_item("device_counters", counters_dict(py, p.device_counters)?)?;
        d.set_item("restart", p.restart)?;
        Ok(d)
    }

    fn assembler_stats_dict<'py>(py: Python<'py>, s: &stream::AssemblerStats) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("packets_received", s.packets_received)?;
        d.set_item("packets_missing", s.packets_missing)?;
        d.set_item("packets_late", s.packets_late)?;
        d.set_item("packets_duplicate", s.packets_duplicate)?;
        d.set_item("packets_reordered", s.packets_reordered)?;
        d.set_item("frames_missing", s.frames_missing)?;
        d.set_item("device_restarts", s.device_restarts)?;
        d.set_item("device_counters", counters_dict(py, s.device_counters)?)?;
        Ok(d)
    }

    /// parse_bwim_packet(data) -> dict | None. Frames are returned as column arrays.
    #[pyfunction]
    fn parse_bwim_packet<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(p) = bwim::parse_packet(data) else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("version", p.version)?;
        d.set_item("sequence", p.sequence)?;
        let n = p.frames.len();
        d.set_item("frame_id", PyArray1::from_iter(py, p.frames.iter().map(|f| f.frame_id)))?;
        d.set_item("frame_ts", PyArray1::from_iter(py, p.frames.iter().map(|f| f.frame_ts)))?;
        d.set_item("imu_id", PyArray1::from_iter(py, p.frames.iter().map(|f| f.imu_id)))?;
        d.set_item("imu_ts", PyArray1::from_iter(py, p.frames.iter().map(|f| f.imu_ts)))?;
        d.set_item("emg", PyArray1::from_iter(py, p.frames.iter().flat_map(|f| f.emg)).reshape([n, bwim::EMG_CHANNELS])?)?;
        d.set_item("imu", PyArray1::from_iter(py, p.frames.iter().flat_map(|f| f.imu)).reshape([n, bwim::IMU_CHANNELS])?)?;
        d.set_item("fresh", PyArray1::from_iter(py, p.frames.iter().map(|f| f.fresh)))?;
        d.set_item("flags", PyArray1::from_iter(py, p.frames.iter().map(|f| f.flags)))?;
        d.set_item("device_counters", counters_dict(py, p.counters)?)?;
        Ok(Some(d))
    }

    #[pyfunction]
    #[pyo3(signature = (data, crc = 0xFFFF))]
    fn crc16_ccitt(data: &[u8], crc: u16) -> u16 {
        bwim::crc16_ccitt(data, crc)
    }

    #[pyfunction]
    fn cobs_encode<'py>(py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &bwim::cobs_encode(data))
    }

    #[pyfunction]
    fn cobs_decode<'py>(py: Python<'py>, data: &[u8]) -> Option<Bound<'py, PyBytes>> {
        bwim::cobs_decode(data).map(|v| PyBytes::new(py, &v))
    }

    #[pyfunction]
    fn encode_usb_frame<'py>(py: Python<'py>, packet: &[u8]) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &bwim::encode_usb_frame(packet))
    }

    /// sign_message(secret, *parts) -> hex HMAC-SHA256 of "|".join(str(p) for p in parts)
    #[pyfunction]
    #[pyo3(signature = (secret, *parts))]
    fn sign_message(secret: &str, parts: &Bound<'_, PyTuple>) -> PyResult<String> {
        let parts: Vec<String> = parts.iter().map(|p| p.str().map(|s| s.to_string())).collect::<PyResult<_>>()?;
        Ok(bwim::sign_message(secret, &parts))
    }

    /// Incremental USB splitter/decoder (emg_v4_core.UsbFrameDecoder).
    #[pyclass(name = "UsbFrameDecoder", module = "biowave_core")]
    #[derive(Default)]
    struct PyUsbFrameDecoder {
        inner: bwim::UsbFrameDecoder,
    }

    #[pymethods]
    impl PyUsbFrameDecoder {
        #[new]
        fn new() -> Self {
            Self::default()
        }

        /// feed(chunk) -> (number of packets, bad); packets are parsed and counted only.
        fn feed(&mut self, chunk: &[u8]) -> (Vec<u32>, usize) {
            let (packets, bad) = self.inner.feed(chunk);
            (packets.iter().map(|p| p.sequence).collect(), bad)
        }

        #[getter]
        fn info_line(&self) -> String {
            self.inner.info_line.clone()
        }
    }

    /// Sequencer + gap engine (emg_v4_core.StreamAssembler) with segments_to_payload built in.
    #[pyclass(name = "StreamAssembler", module = "biowave_core")]
    struct PyStreamAssembler {
        inner: stream::StreamAssembler,
        pending: Vec<stream::Segment>,
    }

    #[pymethods]
    impl PyStreamAssembler {
        #[new]
        #[pyo3(signature = (max_pending = 5, max_wait_s = 0.050))]
        fn new(max_pending: usize, max_wait_s: f64) -> Self {
            PyStreamAssembler { inner: stream::StreamAssembler::new(max_pending, max_wait_s), pending: Vec::new() }
        }

        /// push(datagram, now) -> bool. False (nothing queued) when it is not a BWIM packet.
        fn push(&mut self, data: &[u8], now: f64) -> bool {
            match bwim::parse_packet(data) {
                Some(p) => {
                    let segs = self.inner.push(p, now);
                    self.pending.extend(segs);
                    true
                }
                None => false,
            }
        }

        fn poll(&mut self, now: f64) {
            let segs = self.inner.poll(now);
            self.pending.extend(segs);
        }

        fn flush(&mut self) {
            let segs = self.inner.flush();
            self.pending.extend(segs);
        }

        /// Payload of everything released since the last call, or None if nothing was released.
        fn take_payload<'py>(&mut self, py: Python<'py>, arrival: f64, source: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
            if self.pending.is_empty() {
                return Ok(None);
            }
            let p = stream::segments_to_payload(&self.pending, arrival, source);
            self.pending.clear();
            payload_dict(py, p).map(Some)
        }

        fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            assembler_stats_dict(py, &self.inner.stats())
        }
    }

    /// Background receiver running on its own OS thread (UDP or USB serial).
    #[pyclass(name = "Ingest", module = "biowave_core")]
    struct PyIngest {
        // Mutex makes the handle Sync for PyO3; only one Python thread polls it in practice.
        inner: std::sync::Mutex<Option<ingest::Ingest>>,
    }

    impl PyIngest {
        fn wrap(ing: ingest::Ingest) -> Self {
            PyIngest { inner: std::sync::Mutex::new(Some(ing)) }
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, Option<ingest::Ingest>> {
            self.inner.lock().unwrap_or_else(|e| e.into_inner())
        }
    }

    fn io_err(e: std::io::Error) -> PyErr {
        pyo3::exceptions::PyOSError::new_err(e.to_string())
    }

    #[pymethods]
    impl PyIngest {
        /// Ingest.udp(port, host_now, host="0.0.0.0", recv_buffer=4 MiB, emit_interval=0.02,
        ///            read_timeout=0.02, max_pending=5, max_wait=0.05)
        #[staticmethod]
        #[pyo3(signature = (port, host_now, host = "0.0.0.0", recv_buffer = 4 * 1024 * 1024, emit_interval = 0.020,
                            read_timeout = 0.020, max_pending = 5, max_wait = 0.050))]
        #[allow(clippy::too_many_arguments)]
        fn udp(port: u16, host_now: f64, host: &str, recv_buffer: usize, emit_interval: f64, read_timeout: f64,
               max_pending: usize, max_wait: f64) -> PyResult<Self> {
            let cfg = ingest::IngestConfig { emit_interval_s: emit_interval, read_timeout_s: read_timeout, max_pending, max_wait_s: max_wait };
            let ing = ingest::Ingest::udp(&format!("{host}:{port}"), recv_buffer, host_now, cfg).map_err(io_err)?;
            Ok(PyIngest::wrap(ing))
        }

        /// Ingest.usb(port, baud, host_now, keepalive=2.0, emit_interval=0.02, read_timeout=0.02, ...)
        #[staticmethod]
        #[pyo3(signature = (port, baud, host_now, keepalive = 2.0, emit_interval = 0.020, read_timeout = 0.020,
                            max_pending = 5, max_wait = 0.050))]
        #[allow(clippy::too_many_arguments)]
        fn usb(port: &str, baud: u32, host_now: f64, keepalive: f64, emit_interval: f64, read_timeout: f64,
               max_pending: usize, max_wait: f64) -> PyResult<Self> {
            let cfg = ingest::IngestConfig { emit_interval_s: emit_interval, read_timeout_s: read_timeout, max_pending, max_wait_s: max_wait };
            let ing = ingest::Ingest::usb_serial(port, baud, host_now, cfg, keepalive).map_err(io_err)?;
            Ok(PyIngest::wrap(ing))
        }

        #[getter]
        fn local_port(&self) -> Option<u16> {
            self.lock().as_ref().and_then(|i| i.local_addr).map(|a| a.port())
        }

        #[getter]
        fn running(&self) -> bool {
            self.lock().as_ref().is_some_and(|i| i.is_running())
        }

        /// poll(timeout=0.05) -> list of items in arrival order:
        ///   dict                         a payload (same keys as segments_to_payload)
        ///   ("raw", bytes, arrival)      a datagram that is not a BWIM packet
        ///   ("error", message)           the transport failed and the thread stopped reading
        #[pyo3(signature = (timeout = 0.05))]
        fn poll<'py>(&self, py: Python<'py>, timeout: f64) -> PyResult<Bound<'py, PyList>> {
            let list = PyList::empty(py);
            let items = py.detach(|| {
                let mut guard = self.lock();
                match guard.as_mut() {
                    Some(ing) => ing.poll(Duration::from_secs_f64(timeout.max(0.0))),
                    None => Vec::new(),
                }
            });
            for item in items {
                match item {
                    ingest::Item::Payload(p) => list.append(payload_dict(py, p)?)?,
                    ingest::Item::Raw { data, arrival } => {
                        list.append(("raw", PyBytes::new(py, &data), arrival))?
                    }
                    ingest::Item::Error(msg) => list.append(("error", msg))?,
                }
            }
            Ok(list)
        }

        fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            let Some(s) = self.lock().as_ref().map(|i| i.stats()) else { return Ok(d) };
            d.set_item("packets_received", s.packets_received)?;
            d.set_item("invalid_packets", s.invalid_packets)?;
            d.set_item("samples", s.samples)?;
            d.set_item("bytes", s.bytes)?;
            d.set_item("last_arrival", s.last_arrival)?;
            d.set_item("max_gap_s", s.max_gap_s)?;
            d.set_item("jitter_ms", s.jitter_ms())?;
            d.set_item("arrival_intervals", s.arrival_intervals.iter().copied().collect::<Vec<f64>>())?;
            d.set_item("info_line", s.info_line.clone())?;
            d.set_item("assembler", assembler_stats_dict(py, &s.assembler)?)?;
            Ok(d)
        }

        /// Stop the thread (flushes the reorder buffer); remaining items stay available to poll().
        fn stop(&self, py: Python<'_>) {
            py.detach(|| {
                if let Some(ing) = self.lock().as_mut() {
                    ing.stop();
                }
            });
        }
    }

    // ------------------------------------------------------------------------------------
    // Phase 4: exported models and the mouse app's gating logic
    // ------------------------------------------------------------------------------------
    use crate::gating;
    use crate::model;

    /// ForestModel.load(path) / ForestModel.from_json(text): a `*.bwmodel.json` file.
    #[pyclass(name = "ForestModel", module = "biowave_core")]
    struct PyForestModel {
        inner: model::LoadedModel,
    }

    fn model_err(e: model::ModelError) -> PyErr {
        PyValueError::new_err(e.to_string())
    }

    impl PyForestModel {
        fn forest(&self) -> PyResult<&model::Forest> {
            self.inner.forest.as_ref().ok_or_else(|| PyValueError::new_err("this model has no native forest (use its ONNX file)"))
        }
    }

    #[pymethods]
    impl PyForestModel {
        #[staticmethod]
        fn load(path: std::path::PathBuf) -> PyResult<Self> {
            Ok(PyForestModel { inner: model::LoadedModel::load(&path).map_err(model_err)? })
        }

        #[staticmethod]
        fn from_json(text: &str) -> PyResult<Self> {
            Ok(PyForestModel { inner: model::LoadedModel::from_json_str(text).map_err(model_err)? })
        }

        #[getter]
        fn class_names(&self) -> Vec<String> {
            self.inner.meta.class_names.clone()
        }

        #[getter]
        fn window_samples(&self) -> usize {
            self.inner.meta.window_samples
        }

        #[getter]
        fn stride_samples(&self) -> usize {
            self.inner.meta.stride_samples
        }

        #[getter]
        fn input_channels(&self) -> usize {
            self.inner.meta.input_channels
        }

        #[getter]
        fn preprocessing_version(&self) -> String {
            self.inner.meta.preprocessing_version.clone()
        }

        #[getter]
        fn has_forest(&self) -> bool {
            self.inner.forest.is_some()
        }

        #[getter]
        fn n_trees(&self) -> usize {
            self.inner.forest.as_ref().map_or(0, |f| f.n_trees())
        }

        /// predict_proba(features: float32[n_features]) -> float64[n_classes]
        fn predict_proba<'py>(&self, py: Python<'py>, features: PyReadonlyArray1<'py, f32>) -> PyResult<Bound<'py, PyArray1<f64>>> {
            let forest = self.forest()?;
            let x = slice1(&features, "features")?;
            if x.len() != forest.n_features {
                return Err(PyValueError::new_err(format!("expected {} features, got {}", forest.n_features, x.len())));
            }
            Ok(PyArray1::from_vec(py, py.detach(|| forest.predict_proba(x))))
        }

        /// predict(features) -> (label, confidence, margin), as mouse_controller.InferenceWorker.
        fn predict(&self, py: Python<'_>, features: PyReadonlyArray1<'_, f32>) -> PyResult<(String, Option<f64>, Option<f64>)> {
            let forest = self.forest()?;
            let x = slice1(&features, "features")?;
            if x.len() != forest.n_features {
                return Err(PyValueError::new_err(format!("expected {} features, got {}", forest.n_features, x.len())));
            }
            let p = py.detach(|| model::interpret_proba(&self.inner.meta, &forest.predict_proba(x)));
            Ok((p.label, p.confidence, p.margin))
        }

        /// interpret(proba: float64[n]) -> (label, confidence, margin)
        fn interpret(&self, proba: PyReadonlyArray1<'_, f64>) -> PyResult<(String, Option<f64>, Option<f64>)> {
            let p = proba.as_slice().map_err(|_| PyValueError::new_err("proba must be contiguous float64"))?;
            let r = model::interpret_proba(&self.inner.meta, p);
            Ok((r.label, r.confidence, r.margin))
        }
    }

    /// DecisionEngine(vote_windows=5, consecutive_required=3, min_confidence=0.65, min_margin=0.10, refractory_s=0.8)
    #[pyclass(name = "DecisionEngine", module = "biowave_core")]
    struct PyDecisionEngine {
        inner: gating::DecisionEngine,
    }

    #[pymethods]
    impl PyDecisionEngine {
        #[new]
        #[pyo3(signature = (vote_windows = 5, consecutive_required = 3, min_confidence = 0.65, min_margin = 0.10, refractory_s = 0.8))]
        fn new(vote_windows: usize, consecutive_required: usize, min_confidence: f64, min_margin: f64, refractory_s: f64) -> Self {
            let config = gating::DecisionConfig { vote_windows, consecutive_required, min_confidence, min_margin, refractory_s };
            PyDecisionEngine { inner: gating::DecisionEngine::new(config) }
        }

        /// update(label, confidence, margin, quality_good) -> (state, action_allowed)
        fn update(&mut self, label: Option<&str>, confidence: Option<f64>, margin: Option<f64>, quality_good: bool) -> (String, bool) {
            let d = self.inner.update(label, confidence, margin, quality_good);
            (d.state, d.action_allowed)
        }

        fn trigger_click_once(&mut self, now: f64) -> bool {
            self.inner.trigger_click_once(now)
        }
    }

    /// SampleRing(channels, capacity): SampleRingBuffer with gap recovery.
    #[pyclass(name = "SampleRing", module = "biowave_core")]
    struct PySampleRing {
        inner: gating::SampleRing,
    }

    #[pymethods]
    impl PySampleRing {
        #[new]
        fn new(channels: usize, capacity: usize) -> PyResult<Self> {
            if channels == 0 || capacity == 0 {
                return Err(PyValueError::new_err("channels and capacity must be positive"));
            }
            Ok(PySampleRing { inner: gating::SampleRing::new(channels, capacity) })
        }

        #[pyo3(signature = (samples, discontinuity = false))]
        fn append(&mut self, samples: PyReadonlyArray2<'_, f32>, discontinuity: bool) -> PyResult<usize> {
            if samples.shape()[1] != self.inner.channels {
                return Err(PyValueError::new_err("sample shape does not match ring channels"));
            }
            Ok(self.inner.append(c_slice(&samples, "samples")?, discontinuity))
        }

        fn has_window(&self, size: usize) -> bool {
            self.inner.has_window(size)
        }

        #[pyo3(signature = (size, cols = None))]
        fn latest<'py>(&self, py: Python<'py>, size: usize, cols: Option<usize>) -> PyResult<Bound<'py, PyArray2<f32>>> {
            let cols = cols.unwrap_or(self.inner.channels);
            let v = self.inner.latest(size, cols).ok_or_else(|| PyValueError::new_err("no continuous window available"))?;
            PyArray1::from_vec(py, v).reshape([size, cols])
        }

        fn reset(&mut self) {
            self.inner.reset()
        }
    }

    /// BaselineTracker(offsets, emg_channels): the mouse app's legacy apply_baseline.
    #[pyclass(name = "BaselineTracker", module = "biowave_core")]
    struct PyBaselineTracker {
        inner: gating::BaselineTracker,
    }

    #[pymethods]
    impl PyBaselineTracker {
        #[new]
        fn new(offsets: PyReadonlyArray1<'_, f32>, emg_channels: usize) -> PyResult<Self> {
            let o = slice1(&offsets, "offsets")?.to_vec();
            if emg_channels > o.len() {
                return Err(PyValueError::new_err("emg_channels exceeds offsets length"));
            }
            Ok(PyBaselineTracker { inner: gating::BaselineTracker::new(o, emg_channels) })
        }

        /// apply(batch: float32[rows, channels]) -> adjusted copy
        fn apply<'py>(&mut self, py: Python<'py>, batch: PyReadonlyArray2<'py, f32>) -> PyResult<Bound<'py, PyArray2<f32>>> {
            let (rows, ch) = (batch.shape()[0], batch.shape()[1]);
            let mut v = c_slice(&batch, "batch")?.to_vec();
            self.inner.apply(&mut v, ch);
            PyArray1::from_vec(py, v).reshape([rows, ch])
        }

        #[getter]
        fn offsets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
            PyArray1::from_vec(py, self.inner.offsets.clone())
        }
    }

    /// assess_signal_quality(window, rest_std, flex_rms, quality) -> (state, channel_states, reason)
    #[pyfunction]
    fn assess_signal_quality(
        window: PyReadonlyArray2<'_, f32>,
        rest_std: PyReadonlyArray1<'_, f32>,
        flex_rms: PyReadonlyArray1<'_, f32>,
        quality: Vec<String>,
    ) -> PyResult<(String, Vec<String>, String)> {
        let cols = window.shape()[1];
        let q = gating::assess_signal_quality_parts(
            c_slice(&window, "window")?,
            cols,
            slice1(&rest_std, "rest_std")?,
            slice1(&flex_rms, "flex_rms")?,
            &quality,
        );
        Ok((q.state, q.channel_states, q.reason))
    }

    #[pymodule]
    fn biowave_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("FEATURE_EXTRACTOR_VERSION", f::FEATURE_EXTRACTOR_VERSION)?;
        m.add("FEATURE_SCHEMA_VERSION", f::FEATURE_SCHEMA_VERSION)?;
        m.add_function(wrap_pyfunction!(extract_231_features, m)?)?;
        m.add_function(wrap_pyfunction!(feature_count, m)?)?;
        m.add_function(wrap_pyfunction!(compute_calibration, m)?)?;
        m.add_class::<PyPreprocessor>()?;
        m.add_function(wrap_pyfunction!(parse_bwim_packet, m)?)?;
        m.add_function(wrap_pyfunction!(crc16_ccitt, m)?)?;
        m.add_function(wrap_pyfunction!(cobs_encode, m)?)?;
        m.add_function(wrap_pyfunction!(cobs_decode, m)?)?;
        m.add_function(wrap_pyfunction!(encode_usb_frame, m)?)?;
        m.add_function(wrap_pyfunction!(sign_message, m)?)?;
        m.add_class::<PyUsbFrameDecoder>()?;
        m.add_class::<PyStreamAssembler>()?;
        m.add_class::<PyIngest>()?;
        m.add_class::<PyForestModel>()?;
        m.add_class::<PyDecisionEngine>()?;
        m.add_class::<PySampleRing>()?;
        m.add_class::<PyBaselineTracker>()?;
        m.add_function(wrap_pyfunction!(assess_signal_quality, m)?)?;
        Ok(())
    }
}
