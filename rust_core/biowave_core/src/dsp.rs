//! Rust port of the causal preprocessing and calibration in `code/core_engine/emg_v4_core.py`.
//!
//! * [`Preprocessor`] = `RealTimePreprocessor`: baseline removal, one-pole high-pass,
//!   one-pole low-pass, RBJ notch (transposed direct form II), optional activation
//!   normalisation. State is float64 and persists across `process` calls exactly like
//!   the Python object, so streaming in chunks of any size gives the same output as
//!   one call over the whole signal.
//! * [`compute_calibration`] = `compute_calibration`: REST/FLEX statistics and the
//!   INVALID / SATURATED / DEAD / NOISY / WEAK / GOOD channel verdicts.
//!
//! Both reproduce the Python arithmetic operation by operation (same order, same
//! float32/float64 widths), so results are bit-identical on IEEE-754 hardware.

use std::f64::consts::PI;

// ---------------------------------------------------------------------------------------------
// Preprocessor
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreprocessingConfig {
    pub sample_rate: f64,
    pub highpass_hz: f64,
    pub lowpass_hz: f64,
    pub notch_hz: f64,
    pub notch_q: f64,
}

impl Default for PreprocessingConfig {
    fn default() -> Self {
        PreprocessingConfig { sample_rate: 500.0, highpass_hz: 20.0, lowpass_hz: 220.0, notch_hz: 50.0, notch_q: 30.0 }
    }
}

/// Filter coefficients, computed exactly as `RealTimePreprocessor.__init__` does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficients {
    pub hp_a: f64,
    pub lp_a: f64,
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Coefficients {
    pub fn new(c: &PreprocessingConfig) -> Result<Self, DspError> {
        if !(0.0 < c.highpass_hz && c.highpass_hz < c.lowpass_hz && c.lowpass_hz < c.sample_rate / 2.0) {
            return Err(DspError::InvalidBand);
        }
        let dt = 1.0 / c.sample_rate;
        let hp_a = 1.0 / (1.0 + 1.0 / (2.0 * PI * c.highpass_hz * dt));
        let lp_a = dt / ((1.0 / (2.0 * PI * c.lowpass_hz)) + dt);
        let w0 = 2.0 * PI * c.notch_hz / c.sample_rate;
        let alpha = w0.sin() / (2.0 * c.notch_q);
        let (b0, b1, b2) = (1.0, -2.0 * w0.cos(), 1.0);
        let (a0, a1, a2) = (1.0 + alpha, -2.0 * w0.cos(), 1.0 - alpha);
        Ok(Coefficients { hp_a, lp_a, b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DspError {
    InvalidBand,
    NoChannels,
    ShapeMismatch,
    NonFinite,
    ProfileLength,
}

impl std::fmt::Display for DspError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DspError::InvalidBand => "invalid causal band-pass configuration",
            DspError::NoChannels => "channels must be positive",
            DspError::ShapeMismatch | DspError::NonFinite => "invalid sample batch for preprocessing",
            DspError::ProfileLength => "baseline/scale length does not match channel count",
        })
    }
}

impl std::error::Error for DspError {}

/// Per-channel float64 filter state (Python: `_hp_x, _hp_y, _lp_y, _z1, _z2`).
#[derive(Debug, Clone, PartialEq)]
pub struct FilterState {
    pub hp_x: Vec<f64>,
    pub hp_y: Vec<f64>,
    pub lp_y: Vec<f64>,
    pub z1: Vec<f64>,
    pub z2: Vec<f64>,
}

impl FilterState {
    fn zeros(n: usize) -> Self {
        FilterState { hp_x: vec![0.0; n], hp_y: vec![0.0; n], lp_y: vec![0.0; n], z1: vec![0.0; n], z2: vec![0.0; n] }
    }
}

#[derive(Debug, Clone)]
pub struct Preprocessor {
    channels: usize,
    coef: Coefficients,
    state: FilterState,
}

impl Preprocessor {
    pub fn new(channels: usize, config: &PreprocessingConfig) -> Result<Self, DspError> {
        if channels == 0 {
            return Err(DspError::NoChannels);
        }
        Ok(Preprocessor { channels, coef: Coefficients::new(config)?, state: FilterState::zeros(channels) })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn coefficients(&self) -> Coefficients {
        self.coef
    }

    pub fn state(&self) -> &FilterState {
        &self.state
    }

    pub fn set_state(&mut self, state: FilterState) -> Result<(), DspError> {
        let n = self.channels;
        if [&state.hp_x, &state.hp_y, &state.lp_y, &state.z1, &state.z2].iter().any(|v| v.len() != n) {
            return Err(DspError::ShapeMismatch);
        }
        self.state = state;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.state = FilterState::zeros(self.channels);
    }

    /// Filter a row-major `(rows, channels)` float32 batch into `out` (same shape).
    ///
    /// `baseline` and `scale` are the calibration profile's `rest_baseline` and
    /// `activation_scale` (float32). With `normalize == false` the output stays in
    /// centred ADC units (`normalization == "none"`). A batch containing NaN/Inf is
    /// rejected before any state changes, like the Python version.
    pub fn process_into(
        &mut self,
        samples: &[f32],
        baseline: &[f32],
        scale: &[f32],
        normalize: bool,
        out: &mut [f32],
    ) -> Result<(), DspError> {
        let nc = self.channels;
        if !samples.len().is_multiple_of(nc) || out.len() != samples.len() {
            return Err(DspError::ShapeMismatch);
        }
        if baseline.len() != nc || (normalize && scale.len() != nc) {
            return Err(DspError::ProfileLength);
        }
        if !samples.iter().all(|v| v.is_finite()) {
            return Err(DspError::NonFinite);
        }
        let c = self.coef;
        let s = &mut self.state;
        for (row, orow) in samples.chunks_exact(nc).zip(out.chunks_exact_mut(nc)) {
            for ch in 0..nc {
                let centered = row[ch] as f64 - baseline[ch] as f64;
                let hp = c.hp_a * (s.hp_y[ch] + centered - s.hp_x[ch]);
                s.hp_x[ch] = centered;
                s.hp_y[ch] = hp;
                let lp = s.lp_y[ch] + c.lp_a * (hp - s.lp_y[ch]);
                s.lp_y[ch] = lp;
                let y = c.b0 * lp + s.z1[ch];
                s.z1[ch] = c.b1 * lp - c.a1 * y + s.z2[ch];
                s.z2[ch] = c.b2 * lp - c.a2 * y;
                orow[ch] = if normalize { (y / scale[ch] as f64) as f32 } else { y as f32 };
            }
        }
        Ok(())
    }

    pub fn process(&mut self, samples: &[f32], baseline: &[f32], scale: &[f32], normalize: bool) -> Result<Vec<f32>, DspError> {
        let mut out = vec![0.0f32; samples.len()];
        self.process_into(samples, baseline, scale, normalize, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationLimits {
    pub dead_std: f64,
    pub rest_noise_limit: f64,
    pub min_activation_ratio: f64,
    pub saturation_limit: Option<f64>,
}

impl Default for CalibrationLimits {
    fn default() -> Self {
        CalibrationLimits { dead_std: 1e-3, rest_noise_limit: 80.0, min_activation_ratio: 1.25, saturation_limit: Some(65534.0) }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    pub rest_baseline: Vec<f32>,
    pub rest_std: Vec<f32>,
    pub rest_rms: Vec<f32>,
    pub flex_rms: Vec<f32>,
    pub flex_peak: Vec<f32>,
    pub activation_scale: Vec<f32>,
    pub quality: Vec<&'static str>,
    pub reasons: Vec<String>,
    pub valid: bool,
}

/// NumPy float32 sum down axis 0 of a C-contiguous (rows, nc) array: sequential per column
/// for nc >= 2, pairwise for a single contiguous column.
fn axis0_sum(data: &[f32], nc: usize, map: impl Fn(usize, f32) -> f32) -> Vec<f32> {
    if nc == 1 {
        let v: Vec<f32> = data.iter().map(|&x| map(0, x)).collect();
        vec![crate::features_231::np_pairwise_sum(&v)]
    } else {
        let mut sums = vec![0.0f32; nc];
        for row in data.chunks_exact(nc) {
            for c in 0..nc {
                sums[c] += map(c, row[c]);
            }
        }
        sums
    }
}

/// np.median(x, axis=0) for one float32 column (NaN if the column has a NaN).
fn median_f32(mut col: Vec<f32>) -> f32 {
    if col.iter().any(|v| v.is_nan()) {
        return f32::NAN;
    }
    col.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    let n = col.len();
    if n % 2 == 1 {
        col[n / 2]
    } else {
        // np.mean of the two middle values: (0 + a + b) / 2 in float32.
        (0.0f32 + col[n / 2 - 1] + col[n / 2]) / 2.0
    }
}

/// `compute_calibration` for `rows >= min_samples` (the caller handles the
/// insufficient-samples case, which returns float64 placeholders in Python).
pub fn compute_calibration(
    rest: &[f32],
    flex: &[f32],
    channels: usize,
    limits: &CalibrationLimits,
) -> Result<Calibration, DspError> {
    let nc = channels;
    if nc == 0 {
        return Err(DspError::NoChannels);
    }
    if rest.is_empty() || flex.is_empty() || !rest.len().is_multiple_of(nc) || !flex.len().is_multiple_of(nc) {
        return Err(DspError::ShapeMismatch);
    }
    let (nr, nf) = (rest.len() / nc, flex.len() / nc);

    let baseline: Vec<f32> = (0..nc)
        .map(|c| median_f32(rest.chunks_exact(nc).map(|r| r[c]).collect()))
        .collect();

    // rest_std = np.std(rest - baseline, axis=0): mean, deviation, square, mean, sqrt (float32).
    let rest_sum = axis0_sum(rest, nc, |c, v| v - baseline[c]);
    let rest_mean: Vec<f32> = rest_sum.iter().map(|&s| s / nr as f32).collect();
    let rest_dev2 = axis0_sum(rest, nc, |c, v| {
        let d = (v - baseline[c]) - rest_mean[c];
        d * d
    });
    let rest_std: Vec<f32> = rest_dev2.iter().map(|&s| (s / nr as f32).sqrt()).collect();

    let rest_sq = axis0_sum(rest, nc, |c, v| {
        let d = v - baseline[c];
        d * d
    });
    let rest_rms: Vec<f32> = rest_sq.iter().map(|&s| (s / nr as f32).sqrt()).collect();
    let flex_sq = axis0_sum(flex, nc, |c, v| {
        let d = v - baseline[c];
        d * d
    });
    let flex_rms: Vec<f32> = flex_sq.iter().map(|&s| (s / nf as f32).sqrt()).collect();

    // np.max(np.abs(flex_centered), axis=0); NaN propagates.
    let mut flex_peak = vec![f32::NEG_INFINITY; nc];
    for row in flex.chunks_exact(nc) {
        for c in 0..nc {
            let v = (row[c] - baseline[c]).abs();
            if v.is_nan() || flex_peak[c].is_nan() {
                flex_peak[c] = f32::NAN;
            } else if v > flex_peak[c] {
                flex_peak[c] = v;
            }
        }
    }
    let scale: Vec<f32> = flex_rms
        .iter()
        .map(|&v| if v.is_nan() { f32::NAN } else { v.max(1e-6f32) })
        .collect();

    let mut quality = Vec::with_capacity(nc);
    let mut reasons = Vec::new();
    for c in 0..nc {
        let finite = rest.chunks_exact(nc).all(|r| r[c].is_finite()) && flex.chunks_exact(nc).all(|r| r[c].is_finite());
        let saturated = limits.saturation_limit.is_some_and(|lim| {
            let lim = lim as f32;
            rest.chunks_exact(nc).any(|r| r[c].abs() >= lim) || flex.chunks_exact(nc).any(|r| r[c].abs() >= lim)
        });
        let rest_std_c = rest_std[c] as f64;
        let flex_rms_c = flex_rms[c] as f64;
        // Python: max(rest_rms[ch] * ratio, dead_std * 2); the product is float32.
        let weak_threshold = ((rest_rms[c] * limits.min_activation_ratio as f32) as f64).max(limits.dead_std * 2.0);
        let (q, why) = if !finite {
            ("INVALID", Some("NaN/Inf"))
        } else if saturated {
            ("SATURATED", Some("saturated"))
        } else if rest_std_c <= limits.dead_std && flex_rms_c <= limits.dead_std {
            ("DEAD", Some("no measurable signal"))
        } else if rest_std_c > limits.rest_noise_limit {
            ("NOISY", Some("unstable REST"))
        } else if flex_rms_c < weak_threshold {
            ("WEAK", Some("insufficient FLEX activation"))
        } else {
            ("GOOD", None)
        };
        quality.push(q);
        if let Some(text) = why {
            reasons.push(format!("CH{}: {}", c + 1, text));
        }
    }
    let valid = quality.iter().all(|&q| q == "GOOD");
    Ok(Calibration {
        rest_baseline: baseline,
        rest_std,
        rest_rms,
        flex_rms,
        flex_peak,
        activation_scale: scale,
        quality,
        reasons,
        valid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile_ones(n: usize) -> (Vec<f32>, Vec<f32>) {
        (vec![0.0; n], vec![1.0; n])
    }

    #[test]
    fn chunked_streaming_equals_single_pass() {
        let cfg = PreprocessingConfig::default();
        let n = 3;
        let samples: Vec<f32> = (0..600 * n).map(|i| ((i as f32) * 0.37).sin() * 300.0 + 2048.0).collect();
        let (base, scale) = profile_ones(n);
        let mut whole = Preprocessor::new(n, &cfg).unwrap();
        let expected = whole.process(&samples, &base, &scale, true).unwrap();
        let mut chunked = Preprocessor::new(n, &cfg).unwrap();
        let mut got = Vec::new();
        for chunk in samples.chunks(7 * n) {
            got.extend(chunked.process(chunk, &base, &scale, true).unwrap());
        }
        assert_eq!(expected, got);
        assert_eq!(whole.state(), chunked.state());
    }

    #[test]
    fn rejects_nan_without_touching_state() {
        let mut p = Preprocessor::new(2, &PreprocessingConfig::default()).unwrap();
        let (base, scale) = profile_ones(2);
        p.process(&[1.0, 2.0], &base, &scale, true).unwrap();
        let before = p.state().clone();
        assert_eq!(p.process(&[1.0, f32::NAN], &base, &scale, true), Err(DspError::NonFinite));
        assert_eq!(p.state(), &before);
    }

    #[test]
    fn rejects_invalid_band() {
        let cfg = PreprocessingConfig { lowpass_hz: 260.0, ..Default::default() };
        assert_eq!(Preprocessor::new(1, &cfg).unwrap_err(), DspError::InvalidBand);
    }

    #[test]
    fn notch_attenuates_mains() {
        let cfg = PreprocessingConfig::default();
        let mut p = Preprocessor::new(1, &cfg).unwrap();
        let x: Vec<f32> = (0..5000).map(|i| (2.0 * std::f32::consts::PI * 50.0 * i as f32 / 500.0).sin() * 1000.0).collect();
        let y = p.process(&x, &[0.0], &[1.0], false).unwrap();
        let tail_peak = y[4000..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(tail_peak < 50.0, "50 Hz residual {tail_peak}");
    }

    #[test]
    fn calibration_flags_dead_and_good() {
        let n = 300;
        let mut rest = Vec::new();
        let mut flex = Vec::new();
        for i in 0..n {
            let r = ((i * 7919) % 13) as f32 - 6.0;
            rest.extend([2048.0 + r, 1000.0]);
            flex.extend([2048.0 + 20.0 * r, 1000.0]);
        }
        let cal = compute_calibration(&rest, &flex, 2, &CalibrationLimits::default()).unwrap();
        assert_eq!(cal.quality, vec!["GOOD", "DEAD"]);
        assert_eq!(cal.reasons, vec!["CH2: no measurable signal".to_string()]);
        assert!(!cal.valid);
    }
}
