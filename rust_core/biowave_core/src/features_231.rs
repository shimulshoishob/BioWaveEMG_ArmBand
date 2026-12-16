//! Rust port of `code/features_ml/rf_features.py::extract_window_features_legacy`.
//!
//! The Python function is the contract: deployed joblib models were trained on
//! what it computes. This port reproduces it feature by feature, in the same
//! order:
//!
//! * per channel (15): MAV, RMS, IEMG, VAR, WL, ZC, SSC, WAMP, mean Hz,
//!   median Hz, peak Hz, spectral entropy, band power % 20-60 / 60-120 / 120-220 Hz
//! * per channel RMS ratio (N)
//! * upper-triangle Pearson correlations (N(N-1)/2)
//!
//! For 11 channels (8 EMG + 3 IMU) that is 165 + 11 + 55 = 231 values.
//!
//! ## Rounding
//! The integer features (ZC, SSC, WAMP) compare float32 differences against
//! hard thresholds, so a one-ulp difference in the mean-centred signal can flip
//! a count. The centring and every time-domain statistic therefore replicate
//! NumPy's float32 arithmetic exactly:
//!
//! * `np.mean(arr, axis=0)` on a C-contiguous `(samples, channels)` float32
//!   array sums row by row (sequentially) when there are >= 2 channels, and
//!   uses NumPy's pairwise summation when there is a single (contiguous) column.
//! * 1-D reductions (`np.sum`, `np.mean`, `np.var`) use NumPy's pairwise
//!   summation (8-way unrolled blocks of 128).
//!
//! The spectral features and correlations are computed in float64 (NumPy also
//! uses float64 for the correlation; its float32 FFT differs from an exact FFT by
//! ~1e-7 relative, well inside the parity tolerance).

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;
use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

pub const FEATURE_EXTRACTOR_VERSION: &str = "rf_features.v1";
pub const FEATURE_SCHEMA_VERSION: &str = "emg-rf-15+rms-ratio+corr.v1";
pub const FEATURES_PER_CHANNEL: usize = 15;

pub const FFT_MIN_HZ: f64 = 20.0;
pub const FFT_MAX_HZ: f64 = 220.0;
pub const BANDS: [(f64, f64); 3] = [(20.0, 60.0), (60.0, 120.0), (120.0, 220.0)];

pub const ZC_THRESH: f32 = 10.0;
pub const SSC_THRESH: f32 = 8.0;
pub const WAMP_THRESH: f32 = 12.0;

/// Number of features for `n_channels` channels: 15N + N + N(N-1)/2.
pub const fn feature_count(n_channels: usize) -> usize {
    FEATURES_PER_CHANNEL * n_channels + n_channels + n_channels * n_channels.saturating_sub(1) / 2
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeatureError {
    NoChannels,
    NoSamples,
    ShapeMismatch { len: usize, samples: usize, channels: usize },
    BadSampleRate,
}

impl std::fmt::Display for FeatureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FeatureError::NoChannels => write!(f, "window must have at least 1 channel"),
            FeatureError::NoSamples => write!(f, "window must have at least 1 sample"),
            FeatureError::ShapeMismatch { len, samples, channels } => write!(
                f,
                "data length {len} does not equal samples ({samples}) x channels ({channels})"
            ),
            FeatureError::BadSampleRate => write!(f, "sample_rate must be finite and > 0"),
        }
    }
}

impl std::error::Error for FeatureError {}

// ---------------------------------------------------------------------------------------------
// NumPy-compatible float32 summation
// ---------------------------------------------------------------------------------------------

const PW_BLOCKSIZE: usize = 128;

/// NumPy's `FLOAT_pairwise_sum` over `n` items read through `get(i)`.
#[inline]
fn pairwise_sum_by<F: Fn(usize) -> f32 + Copy>(get: F, offset: usize, n: usize) -> f32 {
    if n < 8 {
        let mut res = 0.0f32;
        for i in 0..n {
            res += get(offset + i);
        }
        res
    } else if n <= PW_BLOCKSIZE {
        let mut r = [0.0f32; 8];
        for (j, slot) in r.iter_mut().enumerate() {
            *slot = get(offset + j);
        }
        let mut i = 8;
        let limit = n - (n % 8);
        while i < limit {
            for (j, slot) in r.iter_mut().enumerate() {
                *slot += get(offset + i + j);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += get(offset + i);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum_by(get, offset, n2) + pairwise_sum_by(get, offset + n2, n - n2)
    }
}

#[inline]
fn pairwise_sum(a: &[f32]) -> f32 {
    pairwise_sum_by(|i| a[i], 0, a.len())
}

/// NumPy's float32 pairwise summation of a 1-D array (shared with [`crate::dsp`]).
pub(crate) fn np_pairwise_sum(a: &[f32]) -> f32 {
    pairwise_sum(a)
}

/// `np.mean` of a 1-D float32 array.
#[inline]
fn np_mean(a: &[f32]) -> f32 {
    pairwise_sum(a) / a.len() as f32
}

/// `np.var` (ddof=0) of a 1-D float32 array.
fn np_var(a: &[f32], scratch: &mut Vec<f32>) -> f32 {
    let m = np_mean(a);
    scratch.clear();
    scratch.extend(a.iter().map(|&v| {
        let d = v - m;
        d * d
    }));
    pairwise_sum(scratch) / a.len() as f32
}

/// `np.std` (ddof=0) of a 1-D float32 array (shared with [`crate::gating`]).
pub(crate) fn np_std(a: &[f32], scratch: &mut Vec<f32>) -> f32 {
    np_var(a, scratch).sqrt()
}

// ---------------------------------------------------------------------------------------------
// Cached spectral constants (Hanning window, FFT plan, frequency bins) per (n, sample_rate)
// ---------------------------------------------------------------------------------------------

struct SpectralPlan {
    hanning: Vec<f32>,
    freqs: Vec<f64>,
    fft: Arc<dyn realfft::RealToComplex<f64>>,
}

impl SpectralPlan {
    fn new(n: usize, sample_rate: f64) -> Self {
        // np.hanning(M): 0.5 + 0.5*cos(pi*k/(M-1)) for k = 1-M, 3-M, ..., M-1; cast to float32.
        let hanning = if n == 1 {
            vec![1.0f32]
        } else {
            let m1 = (n - 1) as f64;
            (0..n)
                .map(|i| {
                    let k = (1 - n as i64 + 2 * i as i64) as f64;
                    (0.5 + 0.5 * (PI * k / m1).cos()) as f32
                })
                .collect()
        };
        // np.fft.rfftfreq(n, d=1/fs): arange(0, n//2+1) * (1/(n*d)).
        let d = 1.0 / sample_rate;
        let val = 1.0 / (n as f64 * d);
        let freqs = (0..n / 2 + 1).map(|k| k as f64 * val).collect();
        let fft = RealFftPlanner::<f64>::new().plan_fft_forward(n);
        SpectralPlan { hanning, freqs, fft }
    }
}

thread_local! {
    static PLANS: RefCell<HashMap<(usize, u64), Arc<SpectralPlan>>> = RefCell::new(HashMap::new());
}

fn spectral_plan(n: usize, sample_rate: f64) -> Arc<SpectralPlan> {
    PLANS.with(|cell| {
        let mut map = cell.borrow_mut();
        if map.len() > 32 {
            map.clear(); // mirrors lru_cache(maxsize=32) in rf_features.py
        }
        map.entry((n, sample_rate.to_bits()))
            .or_insert_with(|| Arc::new(SpectralPlan::new(n, sample_rate)))
            .clone()
    })
}

/// mean_hz, median_hz, peak_hz, spectral entropy, band power % x3.
fn spectral_1d(x: &[f32], sample_rate: f64, buf: &mut SpectralBuffers) -> [f64; 7] {
    let n = x.len();
    if n < 8 {
        return [0.0; 7];
    }
    let plan = spectral_plan(n, sample_rate);

    // xc = x - mean(x) (float32), multiplied by the float32 Hanning window.
    let m = np_mean(x);
    buf.input.clear();
    buf.input
        .extend(x.iter().zip(&plan.hanning).map(|(&v, &w)| ((v - m) * w) as f64));
    buf.spectrum.resize(n / 2 + 1, Complex::new(0.0, 0.0));
    buf.scratch.resize(plan.fft.get_scratch_len(), Complex::new(0.0, 0.0));
    plan.fft
        .process_with_scratch(&mut buf.input, &mut buf.spectrum, &mut buf.scratch)
        .expect("FFT buffer sizes are set from the plan");

    // Power in the 20..=220 Hz bins.
    buf.power.clear();
    buf.bins.clear();
    for (c, &f) in buf.spectrum.iter().zip(&plan.freqs) {
        if (FFT_MIN_HZ..=FFT_MAX_HZ).contains(&f) {
            buf.power.push(c.re * c.re + c.im * c.im);
            buf.bins.push(f);
        }
    }
    let sv = &buf.power;
    let fv = &buf.bins;
    if sv.is_empty() {
        return [0.0; 7];
    }

    let total: f64 = sv.iter().sum::<f64>() + 1e-9;

    let mut peak_i = 0;
    for (i, &p) in sv.iter().enumerate() {
        if p > sv[peak_i] {
            peak_i = i; // first maximum, like np.argmax
        }
    }
    let mean_hz = sv.iter().zip(fv).map(|(&p, &f)| p * f).sum::<f64>() / total;

    let half = 0.5 * total;
    let mut csum = 0.0;
    let mut median_i = 0; // np.argmax of an all-False mask is 0
    for (i, &p) in sv.iter().enumerate() {
        csum += p;
        if csum >= half {
            median_i = i;
            break;
        }
    }

    let norm = ((sv.len() as f64) + 1e-9).log2();
    let entropy = -sv
        .iter()
        .map(|&p| {
            let q = p / total;
            q * (q + 1e-12).log2()
        })
        .sum::<f64>()
        / norm;

    let mut bands = [0.0f64; 3];
    for (b, &(lo, hi)) in BANDS.iter().enumerate() {
        let mut any = false;
        let mut s = 0.0;
        for (&p, &f) in sv.iter().zip(fv) {
            if f >= lo && f < hi {
                any = true;
                s += p;
            }
        }
        bands[b] = if any { s / total * 100.0 } else { 0.0 };
    }

    [mean_hz, fv[median_i], fv[peak_i], entropy, bands[0], bands[1], bands[2]]
}

#[derive(Default)]
struct SpectralBuffers {
    input: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    power: Vec<f64>,
    bins: Vec<f64>,
}

// ---------------------------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------------------------

/// Extract the canonical RF feature vector from a row-major `(n_samples, n_channels)` window.
///
/// `data[i * n_channels + c]` is sample `i` of channel `c`. Unlike the Python
/// function this never transposes: the caller passes (samples, channels).
pub fn extract_features(
    data: &[f32],
    n_samples: usize,
    n_channels: usize,
    sample_rate: f64,
) -> Result<Vec<f32>, FeatureError> {
    let mut out = vec![0.0f32; feature_count(n_channels)];
    extract_features_into(data, n_samples, n_channels, sample_rate, &mut out)?;
    Ok(out)
}

/// Same as [`extract_features`], writing into a caller-provided buffer of length `feature_count(n_channels)`.
pub fn extract_features_into(
    data: &[f32],
    n_samples: usize,
    n_channels: usize,
    sample_rate: f64,
    out: &mut [f32],
) -> Result<(), FeatureError> {
    if n_channels == 0 {
        return Err(FeatureError::NoChannels);
    }
    if n_samples == 0 {
        return Err(FeatureError::NoSamples);
    }
    if data.len() != n_samples * n_channels {
        return Err(FeatureError::ShapeMismatch { len: data.len(), samples: n_samples, channels: n_channels });
    }
    if !(sample_rate.is_finite() && sample_rate > 0.0) {
        return Err(FeatureError::BadSampleRate);
    }
    assert_eq!(out.len(), feature_count(n_channels), "output buffer has the wrong length");

    let n = n_samples;
    let nc = n_channels;

    // arr - np.mean(arr, axis=0, keepdims=True), float32, NumPy summation order.
    let means: Vec<f32> = if nc == 1 {
        vec![np_mean(data)]
    } else {
        let mut sums = vec![0.0f32; nc];
        for row in data.chunks_exact(nc) {
            for (s, &v) in sums.iter_mut().zip(row) {
                *s += v;
            }
        }
        sums.iter().map(|&s| s / n as f32).collect()
    };

    // Column-major copy of the centred window: one contiguous slice per channel.
    let mut centered = vec![0.0f32; n * nc];
    for (i, row) in data.chunks_exact(nc).enumerate() {
        for c in 0..nc {
            centered[c * n + i] = row[c] - means[c];
        }
    }

    let mut abs_x: Vec<f32> = Vec::with_capacity(n);
    let mut tmp: Vec<f32> = Vec::with_capacity(n);
    let mut spec = SpectralBuffers::default();
    let mut rms_vals = vec![0.0f32; nc];

    for c in 0..nc {
        let x = &centered[c * n..(c + 1) * n];

        abs_x.clear();
        abs_x.extend(x.iter().map(|v| v.abs()));
        let iemg = pairwise_sum(&abs_x);
        let mav = iemg / n as f32;

        tmp.clear();
        tmp.extend(x.iter().map(|&v| v * v));
        let rms = (pairwise_sum(&tmp) / n as f32).sqrt();

        let var = np_var(x, &mut tmp);

        let wl = if n > 1 {
            tmp.clear();
            tmp.extend(x.windows(2).map(|w| (w[1] - w[0]).abs()));
            pairwise_sum(&tmp)
        } else {
            0.0
        };

        let (mut zc, mut wamp, mut ssc) = (0u32, 0u32, 0u32);
        if n > 1 {
            for w in x.windows(2) {
                let (a, b) = (w[0], w[1]);
                if a * b < 0.0 && (a - b).abs() >= ZC_THRESH {
                    zc += 1;
                }
                if (b - a).abs() >= WAMP_THRESH {
                    wamp += 1;
                }
            }
        }
        if n > 2 {
            for w in x.windows(3) {
                let s1 = w[1] - w[0];
                let s2 = w[1] - w[2];
                if s1 * s2 > 0.0 && (s1.abs() + s2.abs()) >= SSC_THRESH {
                    ssc += 1;
                }
            }
        }

        let sp = spectral_1d(x, sample_rate, &mut spec);

        let o = &mut out[c * FEATURES_PER_CHANNEL..(c + 1) * FEATURES_PER_CHANNEL];
        o[0] = mav;
        o[1] = rms;
        o[2] = iemg;
        o[3] = var;
        o[4] = wl;
        o[5] = zc as f32;
        o[6] = ssc as f32;
        o[7] = wamp as f32;
        for (k, v) in sp.iter().enumerate() {
            o[8 + k] = *v as f32;
        }
        rms_vals[c] = rms;
    }

    // RMS ratios: rms / (np.mean(rms_vals) + 1e-9), float32.
    let mut w = FEATURES_PER_CHANNEL * nc;
    // NumPy: np.mean(float32) + 1e-9 stays float32 (Python float is a weak scalar).
    let mean_rms = np_mean(&rms_vals) + 1e-9f32;
    for &r in &rms_vals {
        out[w] = r / mean_rms;
        w += 1;
    }

    // Pairwise Pearson correlation (np.corrcoef in float64), dead channels -> 0.
    let mut col64 = vec![0.0f64; n * nc];
    let mut valid = vec![false; nc];
    let mut norms = vec![0.0f64; nc];
    for c in 0..nc {
        let x = &centered[c * n..(c + 1) * n];
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let mut ss = 0.0;
        for (i, &v) in x.iter().enumerate() {
            let d = v as f64 - mean;
            col64[c * n + i] = d;
            ss += d * d;
        }
        let std = (ss / n as f64).sqrt();
        valid[c] = std.is_finite() && std > 1e-8;
        norms[c] = ss.sqrt();
    }
    for a in 0..nc {
        for b in (a + 1)..nc {
            out[w] = if valid[a] && valid[b] {
                let xa = &col64[a * n..(a + 1) * n];
                let xb = &col64[b * n..(b + 1) * n];
                let dot: f64 = xa.iter().zip(xb).map(|(p, q)| p * q).sum();
                let r = dot / (norms[a] * norms[b]);
                if r.is_finite() { r.clamp(-1.0, 1.0) as f32 } else { 0.0 }
            } else {
                0.0
            };
            w += 1;
        }
    }
    debug_assert_eq!(w, out.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_for_eleven_channels_is_231() {
        assert_eq!(feature_count(11), 231);
        assert_eq!(feature_count(8), 156);
        assert_eq!(feature_count(1), 16);
    }

    #[test]
    fn pairwise_matches_naive_for_small_inputs() {
        let a: Vec<f32> = (0..7).map(|v| v as f32 * 0.5).collect();
        assert_eq!(pairwise_sum(&a), a.iter().sum::<f32>());
    }

    #[test]
    fn constant_window_matches_python_reference() {
        // Python: all zeros except median_hz and peak_hz, which fall on the first
        // in-band bin (20 Hz) because np.argmax of an all-zero/all-False array is 0.
        let data = vec![2048.0f32; 100 * 3];
        let f = extract_features(&data, 100, 3, 500.0).unwrap();
        assert_eq!(f.len(), feature_count(3));
        for c in 0..3 {
            for k in 0..15 {
                let expected = if k == 9 || k == 10 { 20.0 } else { 0.0 };
                assert_eq!(f[c * 15 + k], expected, "channel {c} feature {k}");
            }
        }
        assert!(f[45..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rejects_bad_shapes() {
        assert_eq!(extract_features(&[1.0; 5], 2, 3, 500.0), Err(FeatureError::ShapeMismatch { len: 5, samples: 2, channels: 3 }));
        assert_eq!(extract_features(&[], 0, 3, 500.0), Err(FeatureError::NoSamples));
        assert_eq!(extract_features(&[1.0; 3], 3, 1, 0.0), Err(FeatureError::BadSampleRate));
    }
}
