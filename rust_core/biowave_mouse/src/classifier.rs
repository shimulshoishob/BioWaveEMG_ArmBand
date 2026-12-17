//! Window -> (label, confidence, margin), as mouse_controller.InferenceWorker.

use biowave_core::features_231::{extract_features, feature_count};
use biowave_core::model::{LoadedModel, ModelMeta, Prediction, interpret_proba};
use std::path::Path;

pub struct Classifier {
    model: LoadedModel,
    #[cfg(feature = "onnx")]
    onnx: Option<onnx::OnnxModel>,
    pub model_channels: usize,
}

/// input_channels from the metadata, else derived from the feature count (15c + c + c(c-1)/2).
fn channels_from_meta(meta: &ModelMeta) -> Option<usize> {
    if meta.input_channels > 0 {
        return Some(meta.input_channels);
    }
    (1..=64).find(|&c| feature_count(c) == meta.feature_count)
}

impl Classifier {
    pub fn load(path: &Path) -> Result<Self, String> {
        let model = LoadedModel::load(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let model_channels = channels_from_meta(&model.meta).ok_or("model metadata has no input channel count")?;
        if model.meta.input_kind == "features" && model.meta.feature_count != 0 && model.meta.feature_count != feature_count(model_channels) {
            return Err(format!(
                "model expects {} features but {} channels give {}",
                model.meta.feature_count,
                model_channels,
                feature_count(model_channels)
            ));
        }
        if !model.meta.has_predict_proba {
            return Err("model has no predict_proba: without a confidence the gate would never allow an action".into());
        }
        #[cfg(feature = "onnx")]
        let onnx = if model.forest.is_none() {
            let file = model.meta.onnx_file.clone().ok_or("model has neither a native forest nor an ONNX file")?;
            let onnx_path = path.parent().unwrap_or(Path::new(".")).join(file);
            Some(onnx::OnnxModel::load(&onnx_path, model.meta.input_kind == "window")?)
        } else {
            None
        };
        #[cfg(not(feature = "onnx"))]
        if model.forest.is_none() {
            return Err(format!(
                "'{}' has no native forest (model type {}). Rebuild biowave_mouse with `--features onnx` to run its ONNX file.",
                path.display(),
                model.meta.model_type
            ));
        }
        Ok(Classifier {
            model,
            #[cfg(feature = "onnx")]
            onnx,
            model_channels,
        })
    }

    pub fn meta(&self) -> &ModelMeta {
        &self.model.meta
    }

    pub fn backend(&self) -> &'static str {
        if self.model.forest.is_some() { "native forest" } else { "onnx" }
    }

    /// `window`: row-major `(rows, model_channels)`.
    pub fn classify(&mut self, window: &[f32], rows: usize) -> Result<Prediction, String> {
        let sr = self.model.meta.sample_rate;
        if let Some(forest) = self.model.forest.as_ref() {
            let feats = extract_features(window, rows, self.model_channels, sr).map_err(|e| format!("{e:?}"))?;
            return Ok(interpret_proba(&self.model.meta, &forest.predict_proba(&feats)));
        }
        #[cfg(feature = "onnx")]
        if let Some(o) = self.onnx.as_mut() {
            let proba = if o.raw_window {
                o.run(window, &[1, rows as i64, self.model_channels as i64])?
            } else {
                let feats = extract_features(window, rows, self.model_channels, sr).map_err(|e| format!("{e:?}"))?;
                let n = feats.len() as i64;
                o.run(&feats, &[1, n])?
            };
            return Ok(interpret_proba(&self.model.meta, &proba));
        }
        Err("no backend for this model".into())
    }
}

#[cfg(feature = "onnx")]
mod onnx {
    use ort::session::Session;
    use ort::value::Tensor;
    use std::path::Path;

    pub struct OnnxModel {
        session: Session,
        _env: ort::environment::Environment,
        pub raw_window: bool,
    }

    impl OnnxModel {
        pub fn load(path: &Path, raw_window: bool) -> Result<Self, String> {
            let env = ort::environment::init().build().map_err(|e| format!("ONNX Runtime: {e}"))?;
            let session = Session::builder(&env)
                .and_then(|mut b| b.commit_from_file(path))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(OnnxModel { session, _env: env, raw_window })
        }

        /// Runs the model and returns the class probabilities of the single input row.
        pub fn run(&mut self, input: &[f32], shape: &[i64]) -> Result<Vec<f64>, String> {
            let tensor = Tensor::from_array((shape.to_vec(), input.to_vec())).map_err(|e| e.to_string())?;
            let input_name = self.session.inputs()[0].name().to_string();
            let outputs = self.session.run(ort::inputs![input_name => tensor]).map_err(|e| e.to_string())?;
            // skl2onnx (zipmap=False): [label, probabilities]; torch export: [probabilities].
            let idx = if outputs.len() > 1 { 1 } else { 0 };
            let (_, data) = outputs[idx].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            Ok(data.iter().map(|&v| v as f64).collect())
        }
    }
}
