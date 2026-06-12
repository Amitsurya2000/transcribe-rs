//! AI4Bharat IndicConformer — NeMo EncDecCTCModelBPE for Indian languages.
//!
//! 8 Indic languages (as, bn, brx, gu, hi, kn, ks, mr). Single ONNX encoder
//! with a CTC head. Pipeline: 80-mel features (NeMo, per-feature normalized)
//! -> encoder -> CTC greedy decode -> SentencePiece detokenize.
//!
//! Model dir: model.int8.onnx (or model.onnx) + tokens.txt (vocab, <blk> blank).

use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

use super::session;
use super::Quantization;
use crate::decode::tokens::load_vocab;
use crate::decode::{ctc_greedy_decode, sentencepiece_to_text};
use crate::features::{compute_mel, MelConfig, WindowType};
use crate::{ModelCapabilities, SpeechModel, TranscribeError, TranscribeOptions, TranscriptionResult};

const CAPABILITIES: ModelCapabilities = ModelCapabilities {
    name: "IndicConformer",
    engine_id: "indic_conformer",
    sample_rate: 16000,
    languages: &["hi", "bn", "gu", "kn", "mr", "as", "brx", "ks"],
    supports_timestamps: false,
    supports_translation: false,
    supports_streaming: false,
};

#[derive(Debug, Clone, Default)]
pub struct IndicConformerParams {
    pub language: Option<String>,
}

pub struct IndicConformerModel {
    session: Session,
    mel_config: MelConfig,
    vocab: Vec<String>,
    blank_idx: i64,
}

impl IndicConformerModel {
    pub fn load(model_dir: &Path, quantization: &Quantization) -> Result<Self, TranscribeError> {
        let model_path = session::resolve_model_path(model_dir, "model", quantization);
        if !model_path.exists() {
            return Err(TranscribeError::ModelNotFound(model_path));
        }
        // tokens.txt (sherpa format) preferred; fall back to vocab.txt
        let tokens = model_dir.join("tokens.txt");
        let vocab_path = if tokens.exists() {
            tokens
        } else {
            model_dir.join("vocab.txt")
        };

        let session = session::create_session(&model_path)?;
        let (vocab, blank_idx) = load_vocab(&vocab_path)?;
        let blank_idx = blank_idx.unwrap_or((vocab.len() as i32) - 1) as i64;
        log::info!(
            "IndicConformer: vocab {} tokens, blank_idx={}",
            vocab.len(),
            blank_idx
        );

        // NeMo FilterbankFeatures: 80 mel, win 400 (n_fft auto-rounds to 512),
        // hop 160, preemphasis 0.97. Per-feature normalization done in infer().
        let mel_config = MelConfig {
            sample_rate: 16000,
            num_mels: 80,
            n_fft: 400,
            hop_length: 160,
            window: WindowType::Hann,
            f_min: 0.0,
            f_max: Some(8000.0),
            pre_emphasis: Some(0.97),
            snip_edges: false,
            normalize_samples: true,
        };

        Ok(Self {
            session,
            mel_config,
            vocab,
            blank_idx,
        })
    }

    pub fn transcribe_with(
        &mut self,
        samples: &[f32],
        _params: &IndicConformerParams,
    ) -> Result<TranscriptionResult, TranscribeError> {
        self.infer(samples)
    }

    fn infer(&mut self, samples: &[f32]) -> Result<TranscriptionResult, TranscribeError> {
        if samples.len() < self.mel_config.n_fft {
            return Ok(TranscriptionResult {
                text: String::new(),
                segments: None,
            });
        }

        // 1. 80-mel features [T, 80]
        let mut mel = compute_mel(samples, &self.mel_config);
        // 2. NeMo per-feature normalization (per mel-bin, over time, this utterance)
        per_feature_normalize(&mut mel);
        let time_steps = mel.shape()[0];

        // 3. processed_signal [1, 80, T], processed_signal_length [1]
        let features = mel
            .t()
            .as_standard_layout()
            .to_owned()
            .insert_axis(ndarray::Axis(0))
            .into_dyn();
        let lengths = ndarray::arr1(&[time_steps as i64]).into_dyn();

        let t_f = TensorRef::from_array_view(features.view())?;
        let t_l = TensorRef::from_array_view(lengths.view())?;
        let outputs = self.session.run(inputs! {
            "processed_signal" => t_f,
            "processed_signal_length" => t_l,
        })?;

        // 4. log_probs [1, T', vocab]
        let log_probs = outputs[0]
            .try_extract_array::<f32>()?
            .to_owned()
            .into_dimensionality::<ndarray::Ix3>()?;
        let num_frames = log_probs.shape()[1] as i64;

        // 5. CTC greedy decode
        let results = ctc_greedy_decode(&log_probs.view(), &[num_frames], self.blank_idx);

        // 6. tokens -> text
        let tokens: Vec<&str> = results[0]
            .tokens
            .iter()
            .filter_map(|&id| {
                let idx = id as usize;
                if idx < self.vocab.len() {
                    let t = self.vocab[idx].as_str();
                    if t == "<unk>" {
                        None
                    } else {
                        Some(t)
                    }
                } else {
                    None
                }
            })
            .collect();

        let text = sentencepiece_to_text(&tokens);
        Ok(TranscriptionResult {
            text,
            segments: None,
        })
    }
}

impl SpeechModel for IndicConformerModel {
    fn capabilities(&self) -> ModelCapabilities {
        CAPABILITIES
    }
    fn transcribe_raw(
        &mut self,
        samples: &[f32],
        _options: &TranscribeOptions,
    ) -> Result<TranscriptionResult, TranscribeError> {
        self.infer(samples)
    }
}

/// NeMo "per_feature" normalization: for each mel bin, subtract its mean and
/// divide by its std computed over the time axis of this utterance.
fn per_feature_normalize(m: &mut ndarray::Array2<f32>) {
    let t = m.shape()[0];
    let d = m.shape()[1];
    if t == 0 {
        return;
    }
    for j in 0..d {
        let mut mean = 0.0f32;
        for i in 0..t {
            mean += m[[i, j]];
        }
        mean /= t as f32;
        let mut var = 0.0f32;
        for i in 0..t {
            let dv = m[[i, j]] - mean;
            var += dv * dv;
        }
        let std = (var / t as f32 + 1e-5).sqrt();
        for i in 0..t {
            m[[i, j]] = (m[[i, j]] - mean) / std;
        }
    }
}