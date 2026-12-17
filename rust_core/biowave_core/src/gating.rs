//! The mouse app's real-time safety logic, ported from `code/core_engine/emg_v4_core.py`,
//! `code/core_engine/realtime_pipeline.py` and `code/apps/mouse_controller.py`:
//!
//! * [`DecisionEngine`] = `GestureDecisionEngine`: confidence + margin gate, 5-window majority
//!   vote, N consecutive windows before acting, click refractory period.
//! * [`SampleRing`] = `SampleRingBuffer`: after any gap a full buffer of new samples is needed.
//! * [`BaselineTracker`] = `MouseControllerApp.apply_baseline` for legacy (non-v2) models.
//! * [`assess_signal_quality`] = `assess_signal_quality`.

use crate::dsp::Calibration;
use std::collections::VecDeque;

// ---------------------------------------------------------------------------------------------
// Decision engine
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionConfig {
    pub vote_windows: usize,
    pub consecutive_required: usize,
    pub min_confidence: f64,
    pub min_margin: f64,
    pub refractory_s: f64,
}

impl Default for DecisionConfig {
    /// `GestureDecisionEngine()` defaults (the mouse app's spin boxes start from these, except
    /// the confidence box, which starts at 65 % = the same value).
    fn default() -> Self {
        DecisionConfig { vote_windows: 5, consecutive_required: 3, min_confidence: 0.65, min_margin: 0.10, refractory_s: 0.8 }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub state: String,
    pub action_allowed: bool,
}

#[derive(Debug, Clone)]
pub struct DecisionEngine {
    pub config: DecisionConfig,
    history: VecDeque<String>,
    active: Option<String>,
    candidate: Option<String>,
    candidate_count: usize,
    last_click: f64,
}

impl DecisionEngine {
    pub fn new(config: DecisionConfig) -> Self {
        DecisionEngine {
            config,
            history: VecDeque::with_capacity(config.vote_windows),
            active: None,
            candidate: None,
            candidate_count: 0,
            last_click: f64::NEG_INFINITY,
        }
    }

    /// `collections.Counter(history).most_common(1)[0][0]`: highest count, ties to the label
    /// that first appears earliest in the history.
    fn voted(&self) -> String {
        let mut order: Vec<(&String, usize)> = Vec::new();
        for label in &self.history {
            match order.iter_mut().find(|(l, _)| *l == label) {
                Some((_, c)) => *c += 1,
                None => order.push((label, 1)),
            }
        }
        let mut best = 0;
        for (i, (_, c)) in order.iter().enumerate() {
            if *c > order[best].1 {
                best = i;
            }
        }
        order[best].0.clone()
    }

    pub fn update(&mut self, label: Option<&str>, confidence: Option<f64>, margin: Option<f64>, quality_good: bool) -> Decision {
        let cfg = self.config;
        let valid = quality_good
            && !matches!(label, None | Some("") | Some("REST") | Some("UNKNOWN"))
            && confidence.is_some_and(|c| c >= cfg.min_confidence)
            && margin.is_none_or(|m| m >= cfg.min_margin);
        if !valid {
            self.history.clear();
            self.candidate = None;
            self.candidate_count = 0;
            self.active = None;
            let state = if label == Some("REST") && quality_good { "REST" } else { "UNKNOWN" };
            return Decision { state: state.into(), action_allowed: false };
        }
        let label = label.unwrap().to_string();
        if self.history.len() == cfg.vote_windows.max(1) {
            self.history.pop_front();
        }
        self.history.push_back(label);
        let voted = self.voted();
        if self.candidate.as_ref() != Some(&voted) {
            self.candidate = Some(voted.clone());
            self.candidate_count = 1;
        } else {
            self.candidate_count += 1;
        }
        if self.candidate_count < cfg.consecutive_required {
            return Decision { state: "GESTURE_CANDIDATE".into(), action_allowed: false };
        }
        if self.active.as_ref() != Some(&voted) {
            self.active = Some(voted.clone());
            return Decision { state: format!("{voted}_ACTIVE"), action_allowed: true };
        }
        Decision { state: format!("{voted}_HELD"), action_allowed: true }
    }

    /// True (and starts the refractory period) unless a click happened within `refractory_s`.
    pub fn trigger_click_once(&mut self, now: f64) -> bool {
        if now - self.last_click < self.config.refractory_s {
            return false;
        }
        self.last_click = now;
        true
    }
}

// ---------------------------------------------------------------------------------------------
// Ring buffer
// ---------------------------------------------------------------------------------------------

/// Fixed-size ring with explicit gap recovery (`SampleRingBuffer`).
#[derive(Debug, Clone)]
pub struct SampleRing {
    pub channels: usize,
    pub capacity: usize,
    data: Vec<f32>,
    write_index: usize,
    pub sample_count: usize,
    generation: u64,
    invalid_until_generation: u64,
}

impl SampleRing {
    pub fn new(channels: usize, capacity: usize) -> Self {
        assert!(channels > 0 && capacity > 0, "channels and capacity must be positive");
        SampleRing { channels, capacity, data: vec![0.0; channels * capacity], write_index: 0, sample_count: 0, generation: 0, invalid_until_generation: 0 }
    }

    pub fn reset(&mut self) {
        self.write_index = 0;
        self.sample_count = 0;
        self.generation = 0;
        self.invalid_until_generation = 0;
    }

    /// Append row-major samples; `discontinuity` requires a whole new buffer before a window.
    pub fn append(&mut self, samples: &[f32], discontinuity: bool) -> usize {
        let c = self.channels;
        assert_eq!(samples.len() % c, 0, "sample shape does not match ring channels");
        let n = samples.len() / c;
        if n == 0 {
            return 0;
        }
        if discontinuity {
            self.sample_count = 0;
            self.invalid_until_generation = self.generation + self.capacity as u64;
        }
        if n >= self.capacity {
            self.data.copy_from_slice(&samples[(n - self.capacity) * c..]);
            self.write_index = 0;
            self.sample_count = self.capacity;
        } else {
            let first = n.min(self.capacity - self.write_index);
            self.data[self.write_index * c..(self.write_index + first) * c].copy_from_slice(&samples[..first * c]);
            let rest = n - first;
            if rest > 0 {
                self.data[..rest * c].copy_from_slice(&samples[first * c..]);
            }
            self.write_index = (self.write_index + n) % self.capacity;
            self.sample_count = (self.sample_count + n).min(self.capacity);
        }
        self.generation += n as u64;
        n
    }

    pub fn has_window(&self, size: usize) -> bool {
        0 < size && size <= self.capacity && self.sample_count >= size && self.generation >= self.invalid_until_generation
    }

    /// Latest `size` rows, chronological, keeping only the first `cols` columns (row-major).
    pub fn latest(&self, size: usize, cols: usize) -> Option<Vec<f32>> {
        if !self.has_window(size) || cols == 0 || cols > self.channels {
            return None;
        }
        let c = self.channels;
        let start = (self.write_index + self.capacity - size) % self.capacity;
        let mut out = Vec::with_capacity(size * cols);
        for k in 0..size {
            let row = (start + k) % self.capacity;
            out.extend_from_slice(&self.data[row * c..row * c + cols]);
        }
        Some(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Legacy baseline tracking
// ---------------------------------------------------------------------------------------------

pub const BASE_ADAPT_ALPHA: f64 = 0.001;
pub const BASE_ADAPT_GUARD: f32 = 80.0;

/// `apply_baseline`: subtract the REST median and slowly follow drift while near rest.
#[derive(Debug, Clone)]
pub struct BaselineTracker {
    pub offsets: Vec<f32>,
    pub emg_channels: usize,
}

impl BaselineTracker {
    pub fn new(offsets: Vec<f32>, emg_channels: usize) -> Self {
        BaselineTracker { offsets, emg_channels }
    }

    /// In-place on a row-major `(rows, channels)` batch; only the first `emg_channels` change.
    pub fn apply(&mut self, batch: &mut [f32], channels: usize) {
        let rows = batch.len() / channels;
        let emg = self.emg_channels.min(channels);
        let mut sel: Vec<f32> = Vec::with_capacity(rows);
        for ch in 0..emg {
            sel.clear();
            for r in 0..rows {
                let centered = batch[r * channels + ch] - self.offsets[ch];
                if centered.abs() < BASE_ADAPT_GUARD {
                    sel.push(centered);
                }
            }
            if !sel.is_empty() {
                let mean_err = crate::features_231::np_pairwise_sum(&sel) / sel.len() as f32;
                self.offsets[ch] += (BASE_ADAPT_ALPHA * mean_err as f64) as f32;
            }
        }
        for r in 0..rows {
            for ch in 0..emg {
                batch[r * channels + ch] -= self.offsets[ch];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Signal quality
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct SignalQuality {
    pub state: String,
    pub channel_states: Vec<String>,
    pub reason: String,
}

/// `assess_signal_quality(window, profile)` on a row-major `(rows, cols)` window.
pub fn assess_signal_quality(window: &[f32], cols: usize, profile: &Calibration) -> SignalQuality {
    assess_signal_quality_parts(window, cols, &profile.rest_std, &profile.flex_rms, &profile.quality)
}

/// [`assess_signal_quality`] with the profile's three relevant fields passed separately.
pub fn assess_signal_quality_parts<S: AsRef<str>>(
    window: &[f32],
    cols: usize,
    rest_std: &[f32],
    flex_rms: &[f32],
    quality: &[S],
) -> SignalQuality {
    const SATURATION: f64 = 65534.0;
    const MAX_NOISE_MULTIPLIER: f32 = 8.0;
    const MIN_ACTIVE_STD: f64 = 1e-4;
    let n_prof = quality.len();
    if cols != n_prof || rest_std.len() != n_prof || flex_rms.len() != n_prof || window.is_empty() || !window.iter().all(|v| v.is_finite()) {
        return SignalQuality {
            state: "SIGNAL_POOR".into(),
            channel_states: vec!["INVALID".into(); n_prof],
            reason: "missing or non-finite samples".into(),
        };
    }
    let rows = window.len() / cols;
    let mut col = Vec::with_capacity(rows);
    let mut scratch = Vec::with_capacity(rows);
    let mut states = Vec::with_capacity(cols);
    for ch in 0..cols {
        col.clear();
        col.extend((0..rows).map(|r| window[r * cols + ch]));
        let std = crate::features_231::np_std(&col, &mut scratch) as f64;
        let peak = col.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
        let noisy_limit = (MAX_NOISE_MULTIPLIER * flex_rms[ch].max(rest_std[ch])) as f64;
        let s = if peak >= SATURATION {
            "SATURATED".to_string()
        } else if std <= MIN_ACTIVE_STD {
            "DEAD".to_string()
        } else if rest_std[ch] > 0.0 && std > noisy_limit {
            "NOISY".to_string()
        } else {
            quality[ch].as_ref().to_string()
        };
        states.push(s);
    }
    let bad: Vec<&str> = states.iter().filter(|s| *s != "GOOD").map(|s| s.as_str()).collect();
    SignalQuality {
        state: if bad.is_empty() { "GOOD".into() } else { "SIGNAL_POOR".into() },
        reason: bad.join(", "),
        channel_states: states,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> DecisionEngine {
        DecisionEngine::new(DecisionConfig::default())
    }

    #[test]
    fn needs_three_consistent_windows() {
        let mut e = engine();
        assert_eq!(e.update(Some("UP"), Some(0.9), Some(0.5), true).state, "GESTURE_CANDIDATE");
        assert_eq!(e.update(Some("UP"), Some(0.9), Some(0.5), true).state, "GESTURE_CANDIDATE");
        let d = e.update(Some("UP"), Some(0.9), Some(0.5), true);
        assert_eq!((d.state.as_str(), d.action_allowed), ("UP_ACTIVE", true));
        assert_eq!(e.update(Some("UP"), Some(0.9), Some(0.5), true).state, "UP_HELD");
        assert_eq!(e.update(Some("UP"), Some(0.5), Some(0.5), true).state, "UNKNOWN");
        assert_eq!(e.update(Some("REST"), Some(0.9), None, true).state, "REST");
    }

    #[test]
    fn click_refractory() {
        let mut e = engine();
        assert!(e.trigger_click_once(10.0));
        assert!(!e.trigger_click_once(10.5));
        assert!(e.trigger_click_once(10.8));
    }

    #[test]
    fn ring_requires_full_buffer_after_gap() {
        let mut r = SampleRing::new(2, 10);
        r.append(&[1.0; 2 * 8], false);
        assert!(r.has_window(8));
        r.append(&[2.0; 2 * 4], true);
        assert!(!r.has_window(4));
        r.append(&[3.0; 2 * 6], false);
        assert!(r.has_window(10));
        assert_eq!(r.latest(3, 1).unwrap(), vec![3.0, 3.0, 3.0]);
    }
}
