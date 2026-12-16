//! Models exported by `code/features_ml/model_export.py` (`*.bwmodel.json`) and the label/confidence/margin
//! logic of `mouse_controller.InferenceWorker`.
//!
//! Random Forest / Extra Trees are evaluated natively: each tree is walked with scikit-learn's
//! rule `x[feature] (float32, widened) <= threshold (float64) -> left`, leaf probabilities are
//! summed over trees and divided by the tree count, as `ForestClassifier.predict_proba` does.

use serde::Deserialize;
use std::path::Path;

pub const BWMODEL_FORMAT: &str = "biowave-model.v1";

#[derive(Debug, Clone, Deserialize)]
pub struct TreeJson {
    pub left: Vec<i64>,
    pub right: Vec<i64>,
    pub feature: Vec<i64>,
    pub threshold: Vec<f64>,
    pub proba: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ForestJson {
    pub kind: String,
    pub n_classes: usize,
    pub n_features: usize,
    pub trees: Vec<TreeJson>,
}

/// The metadata block of a `.bwmodel.json` file.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelMeta {
    pub format: String,
    pub class_names: Vec<String>,
    pub proba_class_index: Vec<i64>,
    #[serde(default)]
    pub model_classes: Vec<String>,
    pub has_predict_proba: bool,
    pub window_samples: usize,
    pub stride_samples: usize,
    pub input_channels: usize,
    pub sample_rate: f64,
    pub preprocessing_version: String,
    pub feature_count: usize,
    pub input_kind: String,
    pub model_type: String,
    pub model_name: String,
    #[serde(default)]
    pub model: Option<ForestJson>,
    #[serde(default)]
    pub onnx_file: Option<String>,
}

#[derive(Debug)]
pub enum ModelError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Format(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "{e}"),
            ModelError::Json(e) => write!(f, "invalid model file: {e}"),
            ModelError::Format(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ModelError {}

struct Tree {
    left: Vec<i32>,
    right: Vec<i32>,
    feature: Vec<i32>,
    threshold: Vec<f64>,
    proba: Vec<f64>, // n_nodes x n_classes, row-major
}

/// A Random Forest / Extra Trees classifier.
pub struct Forest {
    trees: Vec<Tree>,
    pub n_classes: usize,
    pub n_features: usize,
}

impl Forest {
    pub fn from_json(f: ForestJson) -> Result<Self, ModelError> {
        if f.kind != "forest" || f.trees.is_empty() || f.n_classes == 0 {
            return Err(ModelError::Format("model block is not a non-empty forest".into()));
        }
        let mut trees = Vec::with_capacity(f.trees.len());
        for (k, t) in f.trees.into_iter().enumerate() {
            let n = t.left.len();
            if [t.right.len(), t.feature.len(), t.threshold.len(), t.proba.len()].iter().any(|&m| m != n)
                || t.proba.iter().any(|row| row.len() != f.n_classes)
            {
                return Err(ModelError::Format(format!("tree {k} arrays have inconsistent lengths")));
            }
            for i in 0..n {
                let (l, r) = (t.left[i], t.right[i]);
                let leaf = l < 0 && r < 0;
                if !leaf && (l < 0 || r < 0 || l as usize >= n || r as usize >= n || t.feature[i] < 0
                    || t.feature[i] as usize >= f.n_features)
                {
                    return Err(ModelError::Format(format!("tree {k} node {i} is malformed")));
                }
            }
            trees.push(Tree {
                left: t.left.iter().map(|&v| v as i32).collect(),
                right: t.right.iter().map(|&v| v as i32).collect(),
                feature: t.feature.iter().map(|&v| v as i32).collect(),
                threshold: t.threshold,
                proba: t.proba.into_iter().flatten().collect(),
            });
        }
        Ok(Forest { trees, n_classes: f.n_classes, n_features: f.n_features })
    }

    /// Mean of the trees' leaf probabilities (ForestClassifier.predict_proba for one row).
    pub fn predict_proba(&self, x: &[f32]) -> Vec<f64> {
        assert_eq!(x.len(), self.n_features, "feature count mismatch");
        let k = self.n_classes;
        let mut out = vec![0.0f64; k];
        for t in &self.trees {
            let mut node = 0usize;
            while t.left[node] >= 0 {
                let f = t.feature[node] as usize;
                node = if (x[f] as f64) <= t.threshold[node] { t.left[node] as usize } else { t.right[node] as usize };
            }
            for (o, p) in out.iter_mut().zip(&t.proba[node * k..(node + 1) * k]) {
                *o += p;
            }
        }
        let n = self.trees.len() as f64;
        out.iter_mut().for_each(|v| *v /= n);
        out
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }
}

/// One classification: label, confidence (None without probabilities), top-1 minus top-2 margin.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub label: String,
    pub confidence: Option<f64>,
    pub margin: Option<f64>,
}

fn argmax_f64(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// `InferenceWorker.run` after `predict_proba`: map probability columns to class names.
pub fn interpret_proba(meta: &ModelMeta, proba: &[f64]) -> Prediction {
    let classes = &meta.class_names;
    let mut sorted = proba.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let margin = match sorted.len() {
        0 => None,
        1 => Some(sorted[0]),
        n => Some(sorted[n - 1] - sorted[n - 2]),
    };
    let raw_best = argmax_f64(proba);
    if meta.proba_class_index.len() == proba.len() && !classes.is_empty() {
        let mut conf = vec![0.0f32; classes.len()];
        for (i, &idx) in meta.proba_class_index.iter().enumerate() {
            if idx >= 0 && (idx as usize) < conf.len() {
                conf[idx as usize] = proba[i] as f32;
            }
        }
        let mut best = 0;
        for (i, &c) in conf.iter().enumerate() {
            if c > conf[best] {
                best = i;
            }
        }
        let max_conf = conf[best];
        let pred_idx = if max_conf > 0.0 { best } else { raw_best };
        let label = if pred_idx < classes.len() {
            classes[pred_idx].clone()
        } else {
            meta.model_classes.get(raw_best).cloned().unwrap_or_else(|| raw_best.to_string())
        };
        let confidence = if max_conf > 0.0 { max_conf as f64 } else { proba.get(raw_best).copied().unwrap_or(0.0) };
        Prediction { label, confidence: Some(confidence), margin }
    } else {
        let label = classes.get(raw_best).cloned().unwrap_or_else(|| raw_best.to_string());
        Prediction { label, confidence: proba.get(raw_best).copied(), margin }
    }
}

/// A loaded `.bwmodel.json`.
pub struct LoadedModel {
    pub meta: ModelMeta,
    pub forest: Option<Forest>,
}

impl LoadedModel {
    pub fn load(path: &Path) -> Result<Self, ModelError> {
        let text = std::fs::read_to_string(path).map_err(ModelError::Io)?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, ModelError> {
        let mut meta: ModelMeta = serde_json::from_str(text).map_err(ModelError::Json)?;
        if meta.format != BWMODEL_FORMAT {
            return Err(ModelError::Format(format!("unsupported model format '{}'", meta.format)));
        }
        let forest = match meta.model.take() {
            Some(f) => Some(Forest::from_json(f)?),
            None => None,
        };
        if let Some(f) = &forest
            && meta.feature_count != 0
            && f.n_features != meta.feature_count
        {
            return Err(ModelError::Format("forest feature count disagrees with metadata".into()));
        }
        Ok(LoadedModel { meta, forest })
    }

    /// Classify one feature vector with the native forest.
    pub fn predict(&self, features: &[f32]) -> Option<Prediction> {
        let forest = self.forest.as_ref()?;
        Some(interpret_proba(&self.meta, &forest.predict_proba(features)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: &str = r#"{"format":"biowave-model.v1","class_names":["REST","UP"],"proba_class_index":[0,1],
      "model_classes":["0","1"],"has_predict_proba":true,"window_samples":100,"stride_samples":25,"input_channels":1,
      "sample_rate":500,"preprocessing_version":"v2","feature_count":2,"input_kind":"features","model_type":"rf",
      "model_name":"RF","model":{"kind":"forest","n_classes":2,"n_features":2,"trees":[
        {"left":[1,-1,-1],"right":[2,-1,-1],"feature":[0,-2,-2],"threshold":[0.5,-2,-2],"proba":[[0.5,0.5],[1,0],[0,1]]},
        {"left":[1,-1,-1],"right":[2,-1,-1],"feature":[1,-2,-2],"threshold":[0.0,-2,-2],"proba":[[0.5,0.5],[0.75,0.25],[0.25,0.75]]}]}}"#;

    #[test]
    fn forest_and_interpretation() {
        let m = LoadedModel::from_json_str(TINY).unwrap();
        let f = m.forest.as_ref().unwrap();
        assert_eq!(f.predict_proba(&[0.5, 0.0]), vec![0.875, 0.125]); // <= goes left
        assert_eq!(f.predict_proba(&[0.6, 1.0]), vec![0.125, 0.875]);
        let p = m.predict(&[0.6, 1.0]).unwrap();
        assert_eq!(p.label, "UP");
        assert_eq!(p.confidence, Some(0.875f32 as f64));
        assert_eq!(p.margin, Some(0.75));
    }

    #[test]
    fn rejects_malformed() {
        let bad = TINY.replace(r#""left":[1,-1,-1],"right":[2,-1,-1],"feature":[0"#, r#""left":[7,-1,-1],"right":[2,-1,-1],"feature":[0"#);
        assert!(LoadedModel::from_json_str(&bad).is_err());
        assert!(LoadedModel::from_json_str(&TINY.replace("biowave-model.v1", "x")).is_err());
    }
}
