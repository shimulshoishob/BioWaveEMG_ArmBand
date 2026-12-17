//! The mouse app's per-batch signal path (MouseControllerApp.on_stream_batch and
//! finish_calibration_sequence), free of I/O so it can be tested offline.
//!
//! samples -> (v2: causal filter on EMG | legacy: adaptive baseline) -> ring buffer
//!         -> every `stride` samples, once a gap-free window exists: signal quality -> window

use biowave_core::dsp::{self, Calibration, CalibrationLimits, PreprocessingConfig, Preprocessor};
use biowave_core::gating::{BaselineTracker, SampleRing, SignalQuality, assess_signal_quality_parts};

/// How samples are conditioned before the ring buffer, from the model's `preprocessing_version`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preprocessing {
    /// "v2": causal band-pass + notch, divided by the calibration activation scale.
    V2Filtered,
    /// Anything else (legacy-baseline-v1): REST median subtracted, slowly adapted.
    LegacyBaseline,
    /// "raw-adc": untouched ADC values (models that normalise inside their own graph).
    RawAdc,
}

impl Preprocessing {
    pub fn from_version(v: &str) -> Self {
        match v {
            "v2" => Preprocessing::V2Filtered,
            "raw-adc" => Preprocessing::RawAdc,
            _ => Preprocessing::LegacyBaseline,
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            Preprocessing::V2Filtered => "v2 filtered",
            Preprocessing::LegacyBaseline => "legacy baseline",
            Preprocessing::RawAdc => "raw ADC",
        }
    }
}
pub const RING_CAPACITY: usize = 1000; // WINDOW_SIZE in mouse_controller.py
pub const MIN_CALIBRATION_SAMPLES: usize = 250; // compute_calibration(min_samples=250)
pub const MAX_INFERENCE_PACKET_GAP: u64 = 1;

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub total_channels: usize,
    pub emg_channels: usize,
    pub sample_rate: f64,
    pub window: usize,
    pub stride: usize,
    pub model_channels: usize,
    pub preprocessing: Preprocessing,
}

pub struct CalibrationResult {
    pub profile: Calibration,
    pub baseline_offsets: Vec<f32>,
}

/// What the pipeline produced for one stride.
#[derive(Debug)]
pub enum WindowEvent {
    /// Quality or packet continuity failed: the app disables mouse control.
    Blocked(SignalQuality, &'static str),
    /// A gap-free, quality-approved window (row-major `(window, model_channels)`).
    Ready(Vec<f32>, SignalQuality),
}

pub struct Pipeline {
    pub cfg: PipelineConfig,
    ring: SampleRing,
    profile: Option<Calibration>,
    preprocessor: Option<Preprocessor>,
    baseline: Option<BaselineTracker>,
    samples_since_submit: usize,
    invalid_until: f64,
    scratch: Vec<f32>,
}

impl Pipeline {
    pub fn new(cfg: PipelineConfig) -> Self {
        let ring = SampleRing::new(cfg.total_channels, RING_CAPACITY.max(cfg.window));
        Pipeline { cfg, ring, profile: None, preprocessor: None, baseline: None, samples_since_submit: 0, invalid_until: f64::NEG_INFINITY, scratch: Vec::new() }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_calibrated(&self) -> bool {
        self.profile.is_some()
    }

    /// finish_calibration_sequence: REST/FLEX rows (row-major, `total_channels` wide).
    pub fn calibrate(&mut self, rest: &[f32], flex: &[f32]) -> Result<CalibrationResult, String> {
        let (c, e) = (self.cfg.total_channels, self.cfg.emg_channels.min(self.cfg.total_channels));
        let emg_cols = |rows: &[f32]| -> Vec<f32> { rows.chunks_exact(c).flat_map(|r| r[..e].iter().copied()).collect() };
        let (rest_e, flex_e) = (emg_cols(rest), emg_cols(flex));
        if rest_e.is_empty() || flex_e.is_empty() {
            return Err("no REST samples were captured".into());
        }
        if rest_e.len() / e < MIN_CALIBRATION_SAMPLES || flex_e.len() / e < MIN_CALIBRATION_SAMPLES {
            return Err("Insufficient REST or FLEX samples".into());
        }
        let profile = dsp::compute_calibration(&rest_e, &flex_e, e, &CalibrationLimits::default()).map_err(|err| err.to_string())?;
        if !profile.valid {
            return Err(format!("unsafe channel quality: {}", profile.reasons.join("; ")));
        }
        let mut offsets = vec![0.0f32; c];
        offsets[..e].copy_from_slice(&profile.rest_baseline); // np.median(rest[:, :emg], axis=0)
        self.ring.reset();
        self.samples_since_submit = 0;
        self.preprocessor = None;
        self.baseline = None;
        match self.cfg.preprocessing {
            Preprocessing::V2Filtered => {
                let pc = PreprocessingConfig { sample_rate: self.cfg.sample_rate, ..Default::default() };
                self.preprocessor = Some(Preprocessor::new(e, &pc).map_err(|err| err.to_string())?);
            }
            Preprocessing::LegacyBaseline => self.baseline = Some(BaselineTracker::new(offsets.clone(), e)),
            Preprocessing::RawAdc => {}
        }
        self.profile = Some(profile.clone());
        Ok(CalibrationResult { profile, baseline_offsets: offsets })
    }

    /// One contiguous run of valid rows. `discontinuity`: rows were lost right before it.
    /// `packet_gap`: packets lost (more than MAX_INFERENCE_PACKET_GAP blocks control for a window).
    pub fn push(&mut self, rows: &[f32], discontinuity: bool, packet_gap: u64, now: f64, out: &mut Vec<WindowEvent>) -> Result<(), String> {
        let c = self.cfg.total_channels;
        let n = rows.len() / c;
        if n == 0 {
            return Ok(());
        }
        if discontinuity {
            self.samples_since_submit = 0;
            if packet_gap > MAX_INFERENCE_PACKET_GAP {
                self.invalid_until = now + self.cfg.window as f64 / self.cfg.sample_rate;
            }
        }
        let Some(profile) = self.profile.as_ref() else { return Ok(()) };
        let e = self.cfg.emg_channels.min(c);
        self.scratch.clear();
        self.scratch.extend_from_slice(rows);
        if let Some(pre) = self.preprocessor.as_mut() {
            let emg: Vec<f32> = rows.chunks_exact(c).flat_map(|r| r[..e].iter().copied()).collect();
            let normalize = true; // PreprocessingConfig.normalization == "activation_rms"
            let filtered = pre
                .process(&emg, &profile.rest_baseline, &profile.activation_scale, normalize)
                .map_err(|err| err.to_string())?;
            for (dst, src) in self.scratch.chunks_exact_mut(c).zip(filtered.chunks_exact(e)) {
                dst[..e].copy_from_slice(src);
            }
        } else if let Some(b) = self.baseline.as_mut() {
            b.apply(&mut self.scratch, c);
        }
        self.ring.append(&self.scratch, discontinuity);
        self.samples_since_submit += n;

        let model_ch = self.cfg.model_channels.max(1);
        if self.samples_since_submit >= self.cfg.stride && self.ring.has_window(self.cfg.window) && c >= model_ch {
            self.samples_since_submit = 0;
            let win = self.ring.latest(self.cfg.window, model_ch).expect("has_window checked");
            // Quality is judged on the model's EMG columns against the EMG calibration profile.
            // (The Python app passes all model columns, IMU included, so an 11-channel model
            // never passes there; see docs/rust_migration/PHASE4_MOUSE.md.)
            let k = model_ch.min(e);
            let emg_win: Vec<f32> = win.chunks_exact(model_ch).flat_map(|r| r[..k].iter().copied()).collect();
            let q = assess_signal_quality_parts(&emg_win, k, &profile.rest_std[..k], &profile.flex_rms[..k], &profile.quality[..k]);
            if q.state != "GOOD" || now < self.invalid_until {
                out.push(WindowEvent::Blocked(q, "Signal quality or packet continuity failed"));
            } else {
                out.push(WindowEvent::Ready(win, q));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(mode: Preprocessing) -> PipelineConfig {
        PipelineConfig { total_channels: 3, emg_channels: 2, sample_rate: 500.0, window: 100, stride: 25, model_channels: 3, preprocessing: mode }
    }

    fn noise(seed: &mut u64, rows: usize, c: usize, sd: f32, offset: f32) -> Vec<f32> {
        (0..rows * c)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                offset + sd * ((*seed % 2000) as f32 / 1000.0 - 1.0)
            })
            .collect()
    }

    #[test]
    fn windows_after_calibration_and_gaps() {
        for mode in [Preprocessing::LegacyBaseline, Preprocessing::V2Filtered, Preprocessing::RawAdc] {
            let mut p = Pipeline::new(cfg(mode));
            let mut s = 1u64;
            let rest = noise(&mut s, 500, 3, 2.0, 1000.0);
            let flex = noise(&mut s, 500, 3, 40.0, 1000.0);
            p.calibrate(&rest, &flex).unwrap();
            let mut ev = Vec::new();
            for _ in 0..8 {
                p.push(&noise(&mut s, 25, 3, 20.0, 1000.0), false, 0, 0.0, &mut ev).unwrap();
            }
            assert_eq!(ev.len(), 5, "windows at 100,125,...,200 samples");
            ev.clear();
            // A one-packet gap: a full new ring (1000 samples) is needed, no early window.
            p.push(&noise(&mut s, 25, 3, 20.0, 1000.0), true, 1, 1.0, &mut ev).unwrap();
            for _ in 0..38 {
                p.push(&noise(&mut s, 25, 3, 20.0, 1000.0), false, 0, 1.0, &mut ev).unwrap();
            }
            assert!(ev.is_empty());
            p.push(&noise(&mut s, 25, 3, 20.0, 1000.0), false, 0, 1.0, &mut ev).unwrap();
            assert_eq!(ev.len(), 1);
        }
    }

    #[test]
    fn rejects_short_calibration() {
        let mut p = Pipeline::new(cfg(Preprocessing::V2Filtered));
        let mut s = 3u64;
        assert!(p.calibrate(&noise(&mut s, 100, 3, 2.0, 0.0), &noise(&mut s, 500, 3, 40.0, 0.0)).is_err());
        assert!(!p.is_calibrated());
    }
}
