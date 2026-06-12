//! Nemotron 3.5 streaming ASR (NVIDIA) — cache-aware RNN-T transducer.
//!
//! Architecture: 128-mel features -> streaming Conformer encoder (with channel
//! and time caches + lang_id) -> LSTM prediction decoder -> joint network ->
//! greedy RNN-T decoding. Multilingual (40 locales incl. Hindi).
//!
//! Files in model dir: encoder.onnx(+.data), decoder.onnx(+.data),
//! joint.onnx(+.data), vocab.txt (13088 tokens, blank=13087).

use ndarray::{Array1, Array2, Array3, Array4, ArrayD};
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;
use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::PI;
use std::path::Path;

use super::session;
use super::Quantization;
use crate::{
    ModelCapabilities, SpeechModel, TranscribeError, TranscribeOptions, TranscriptionResult,
};

// ---- model constants (from genai_config.json) ----
const N_MELS: usize = 128;
const WIN_LENGTH: usize = 400; // hann window length (FFT auto-rounds to 512)
const HOP_LENGTH: usize = 160;
const SAMPLE_RATE: f32 = 16000.0;
const F_MIN: f32 = 0.0;
const F_MAX: f32 = 8000.0;
const PRE_EMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 1e-10;

const ENC_LAYERS: usize = 24;
const ENC_HIDDEN: usize = 1024;
const CACHE_LAST_CHANNEL_CTX: usize = 56;
const CACHE_LAST_TIME_CTX: usize = 8;
const CHUNK_FRAMES: usize = 65; // encoder audio_signal time dim
const PRE_ENCODE_CACHE: usize = 9; // frames carried between chunks

const DEC_LAYERS: usize = 2;
const DEC_HIDDEN: usize = 640;

const VOCAB_SIZE: usize = 13088;
const BLANK_ID: i64 = 13087;
const MAX_SYMBOLS_PER_STEP: usize = 10;

/// lang_id = 0 is multilingual auto-detect (the model emits the detected
/// language tag itself). This covers all 40 locales including Hindi.
pub const LANG_AUTO: i64 = 0;

#[derive(Debug, Clone)]
pub struct NemotronParams {
    /// Language id fed to the encoder. 0 = auto-detect (recommended).
    pub lang_id: i64,
}
impl Default for NemotronParams {
    fn default() -> Self {
        Self { lang_id: LANG_AUTO }
    }
}

const CAPABILITIES: ModelCapabilities = ModelCapabilities {
    name: "Nemotron 3.5 ASR",
    engine_id: "nemotron",
    sample_rate: 16000,
    languages: &["en", "hi", "es", "fr", "de", "ar", "ja", "ko", "ru", "it", "pt", "nl", "tr", "vi", "uk"],
    supports_timestamps: false,
    supports_translation: false,
    supports_streaming: true,
};

pub struct NemotronModel {
    encoder: Session,
    decoder: Session,
    joint: Session,
    vocab: Vec<String>,
    mel_banks: Array2<f32>, // [n_mels, n_fft_bins]
    window: Vec<f32>,
    lang_id: i64,
}

impl NemotronModel {
    pub fn load(model_dir: &Path, _quant: &Quantization) -> Result<Self, TranscribeError> {
        // External-data ONNX (.onnx + .onnx.data) load automatically via path.
        let encoder = session::create_session(&model_dir.join("encoder.onnx"))?;
        let decoder = session::create_session(&model_dir.join("decoder.onnx"))?;
        let joint = session::create_session(&model_dir.join("joint.onnx"))?;

        let vocab = load_plain_vocab(&model_dir.join("vocab.txt"))?;
        log::info!("Nemotron: loaded vocab {} tokens", vocab.len());

        let fft_size = WIN_LENGTH.next_power_of_two(); // 512
        let mel_banks = mel_filterbank_slaney(N_MELS, fft_size, SAMPLE_RATE, F_MIN, F_MAX);
        let window = hann(WIN_LENGTH);

        Ok(Self {
            encoder,
            decoder,
            joint,
            vocab,
            mel_banks,
            window,
            lang_id: LANG_AUTO,
        })
    }

    pub fn set_language(&mut self, lang_id: i64) {
        self.lang_id = lang_id;
    }

    pub fn transcribe_with(
        &mut self,
        samples: &[f32],
        params: &NemotronParams,
    ) -> Result<TranscriptionResult, TranscribeError> {
        self.lang_id = params.lang_id;
        self.infer(samples)
    }

    fn infer(&mut self, samples: &[f32]) -> Result<TranscriptionResult, TranscribeError> {
        // 1) features: [num_frames, 128]
        let feats = self.compute_features(samples);
        let num_frames = feats.shape()[0];
        if num_frames == 0 {
            return Ok(TranscriptionResult { text: String::new(), segments: None });
        }

        // 2) streaming encode -> collect all encoder frames [T, 1024]
        let enc = self.streaming_encode(&feats)?;

        // 3) greedy RNN-T decode
        let token_ids = self.rnnt_decode(&enc)?;

        // 4) detokenize
        let text = self.detokenize(&token_ids);
        Ok(TranscriptionResult { text, segments: None })
    }

    // ---------- features ----------
    fn compute_features(&self, samples: &[f32]) -> Array2<f32> {
        let fft_size = WIN_LENGTH.next_power_of_two();
        let num_fft_bins = fft_size / 2 + 1;
        // center=true: reflect-pad fft_size/2 on both ends
        let pad = fft_size / 2;
        let mut sig = Vec::with_capacity(samples.len() + 2 * pad);
        for i in 0..pad {
            sig.push(*samples.get(pad - i).unwrap_or(&0.0));
        }
        sig.extend_from_slice(samples);
        for i in 0..pad {
            let idx = samples.len().saturating_sub(2 + i);
            sig.push(*samples.get(idx).unwrap_or(&0.0));
        }

        if sig.len() < WIN_LENGTH {
            return Array2::zeros((0, N_MELS));
        }
        let num_frames = 1 + (sig.len() - WIN_LENGTH) / HOP_LENGTH;

        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(fft_size);
        let mut features = Array2::zeros((num_frames, N_MELS));

        for i in 0..num_frames {
            let start = i * HOP_LENGTH;
            let mut frame = vec![0.0f32; WIN_LENGTH];
            let copy = WIN_LENGTH.min(sig.len().saturating_sub(start));
            frame[..copy].copy_from_slice(&sig[start..start + copy]);

            // per-frame pre-emphasis
            for j in (1..WIN_LENGTH).rev() {
                frame[j] -= PRE_EMPHASIS * frame[j - 1];
            }
            frame[0] *= 1.0 - PRE_EMPHASIS;
            // window
            for j in 0..WIN_LENGTH {
                frame[j] *= self.window[j];
            }
            // fft
            let mut buf: Vec<Complex<f32>> =
                frame.iter().map(|&x| Complex::new(x, 0.0)).collect();
            buf.resize(fft_size, Complex::new(0.0, 0.0));
            fft.process(&mut buf);
            let power: Vec<f32> = buf[..num_fft_bins].iter().map(|c| c.norm_sqr()).collect();

            for m in 0..N_MELS {
                let e: f32 = self
                    .mel_banks
                    .row(m)
                    .iter()
                    .zip(power.iter())
                    .map(|(&w, &p)| w * p)
                    .sum();
                features[[i, m]] = (e + LOG_GUARD).ln();
            }
        }
        features
    }

    // ---------- streaming encoder ----------
    fn streaming_encode(&mut self, feats: &Array2<f32>) -> Result<Array2<f32>, TranscribeError> {
        let total = feats.shape()[0];
        // init caches to zero
        let mut cache_ch =
            Array4::<f32>::zeros((1, ENC_LAYERS, CACHE_LAST_CHANNEL_CTX, ENC_HIDDEN));
        let mut cache_ti =
            Array4::<f32>::zeros((1, ENC_LAYERS, ENC_HIDDEN, CACHE_LAST_TIME_CTX));
        let mut cache_ch_len = Array1::<i64>::zeros(1);

        let new_per_chunk = CHUNK_FRAMES - PRE_ENCODE_CACHE; // 56 new frames per step
        let mut all_out: Vec<f32> = Vec::new();
        let mut out_frames = 0usize;

        let mut pos = 0usize;
        while pos < total {
            // build a 65-frame chunk: 9 carryover (zeros for first) + up to 56 new
            let mut chunk = Array3::<f32>::zeros((1, CHUNK_FRAMES, N_MELS));
            let start = pos.saturating_sub(PRE_ENCODE_CACHE);
            for t in 0..CHUNK_FRAMES {
                let src = start + t;
                if src < total {
                    for m in 0..N_MELS {
                        chunk[[0, t, m]] = feats[[src, m]];
                    }
                }
            }
            let length = Array1::from_vec(vec![CHUNK_FRAMES as i64]);
            let lang = Array1::from_vec(vec![self.lang_id]);

            let t_chunk = TensorRef::from_array_view(chunk.view())?;
            let t_len = TensorRef::from_array_view(length.view())?;
            let t_cch = TensorRef::from_array_view(cache_ch.view())?;
            let t_cti = TensorRef::from_array_view(cache_ti.view())?;
            let t_cchlen = TensorRef::from_array_view(cache_ch_len.view())?;
            let t_lang = TensorRef::from_array_view(lang.view())?;
            let outputs = self.encoder.run(inputs![
                "audio_signal" => t_chunk,
                "length" => t_len,
                "cache_last_channel" => t_cch,
                "cache_last_time" => t_cti,
                "cache_last_channel_len" => t_cchlen,
                "lang_id" => t_lang,
            ])?;

            let enc_out = outputs
                .get("outputs")
                .ok_or_else(|| TranscribeError::Inference("enc: no outputs".into()))?
                .try_extract_array()?
                .to_owned(); // [1, 7, 1024]
            let enc_len = outputs
                .get("encoded_lengths")
                .ok_or_else(|| TranscribeError::Inference("enc: no encoded_lengths".into()))?
                .try_extract_array::<i64>()?
                .to_owned();
            let n_valid = enc_len.iter().next().copied().unwrap_or(0).max(0) as usize;

            let shape = enc_out.shape().to_vec();
            let tdim = shape[1];
            let take = n_valid.min(tdim);
            for t in 0..take {
                for h in 0..ENC_HIDDEN {
                    all_out.push(enc_out[[0, t, h]]);
                }
                out_frames += 1;
            }

            // carry cache forward
            cache_ch = outputs
                .get("cache_last_channel_next")
                .ok_or_else(|| TranscribeError::Inference("enc: no cache_ch_next".into()))?
                .try_extract_array()?
                .to_owned()
                .into_dimensionality()
                .map_err(|e| TranscribeError::Inference(format!("cache_ch dim: {e}")))?;
            cache_ti = outputs
                .get("cache_last_time_next")
                .ok_or_else(|| TranscribeError::Inference("enc: no cache_ti_next".into()))?
                .try_extract_array()?
                .to_owned()
                .into_dimensionality()
                .map_err(|e| TranscribeError::Inference(format!("cache_ti dim: {e}")))?;
            cache_ch_len = outputs
                .get("cache_last_channel_len_next")
                .ok_or_else(|| TranscribeError::Inference("enc: no cache_chlen_next".into()))?
                .try_extract_array::<i64>()?
                .to_owned()
                .into_dimensionality()
                .map_err(|e| TranscribeError::Inference(format!("cache_chlen dim: {e}")))?;

            pos += new_per_chunk;
        }

        let arr = Array2::from_shape_vec((out_frames, ENC_HIDDEN), all_out)
            .map_err(|e| TranscribeError::Inference(format!("enc reshape: {e}")))?;
        Ok(arr)
    }

    // ---------- RNN-T greedy decode ----------
    fn rnnt_decode(&mut self, enc: &Array2<f32>) -> Result<Vec<i64>, TranscribeError> {
        let t_total = enc.shape()[0];
        let mut h = Array3::<f32>::zeros((DEC_LAYERS, 1, DEC_HIDDEN));
        let mut c = Array3::<f32>::zeros((DEC_LAYERS, 1, DEC_HIDDEN));
        // initial decoder output for blank
        let (mut dec_out, hn, cn) = self.run_decoder(BLANK_ID, &h, &c)?;
        h = hn;
        c = cn;

        let mut tokens: Vec<i64> = Vec::new();
        let mut t = 0usize;
        while t < t_total {
            // encoder frame [1024]
            let enc_frame = enc.slice(ndarray::s![t, ..]).to_owned();
            let mut emitted = 0;
            loop {
                let logits = self.run_joint(&enc_frame, &dec_out)?; // [vocab]
                let best = argmax(&logits);
                if best == BLANK_ID || emitted >= MAX_SYMBOLS_PER_STEP {
                    break;
                }
                tokens.push(best);
                let (d, nh, nc) = self.run_decoder(best, &h, &c)?;
                dec_out = d;
                h = nh;
                c = nc;
                emitted += 1;
            }
            t += 1;
        }
        Ok(tokens)
    }

    fn run_decoder(
        &mut self,
        token: i64,
        h: &Array3<f32>,
        c: &Array3<f32>,
    ) -> Result<(Array2<f32>, Array3<f32>, Array3<f32>), TranscribeError> {
        let targets = Array2::from_shape_vec((1, 1), vec![token])?;
        let t_t = TensorRef::from_array_view(targets.view())?;
        let t_h = TensorRef::from_array_view(h.view())?;
        let t_c = TensorRef::from_array_view(c.view())?;
        let out = self.decoder.run(inputs![
            "targets" => t_t,
            "h_in" => t_h,
            "c_in" => t_c,
        ])?;
        // decoder_output [batch,640,target_len] -> take [640]
        let d = out
            .get("decoder_output")
            .ok_or_else(|| TranscribeError::Inference("dec: no decoder_output".into()))?
            .try_extract_array()?
            .to_owned();
        let dshape = d.shape().to_vec();
        // [1, 640, 1] -> [1, 640]
        let mut dec_vec = vec![0.0f32; DEC_HIDDEN];
        for k in 0..DEC_HIDDEN.min(dshape[1]) {
            dec_vec[k] = d[[0, k, 0]];
        }
        let dec_out = Array2::from_shape_vec((1, DEC_HIDDEN), dec_vec)?;
        let hn: Array3<f32> = out
            .get("h_out")
            .ok_or_else(|| TranscribeError::Inference("dec: no h_out".into()))?
            .try_extract_array()?
            .to_owned()
            .into_dimensionality()
            .map_err(|e| TranscribeError::Inference(format!("h_out dim: {e}")))?;
        let cn: Array3<f32> = out
            .get("c_out")
            .ok_or_else(|| TranscribeError::Inference("dec: no c_out".into()))?
            .try_extract_array()?
            .to_owned()
            .into_dimensionality()
            .map_err(|e| TranscribeError::Inference(format!("c_out dim: {e}")))?;
        Ok((dec_out, hn, cn))
    }

    fn run_joint(
        &mut self,
        enc_frame: &Array1<f32>,
        dec_out: &Array2<f32>,
    ) -> Result<Vec<f32>, TranscribeError> {
        // encoder_output [batch, time, 1024], decoder_output [batch, target_len, 640]
        let enc_in = enc_frame
            .to_owned()
            .into_shape_with_order((1, 1, ENC_HIDDEN))
            .map_err(|e| TranscribeError::Inference(format!("enc_in: {e}")))?;
        let dec_in = dec_out
            .to_owned()
            .into_shape_with_order((1, 1, DEC_HIDDEN))
            .map_err(|e| TranscribeError::Inference(format!("dec_in: {e}")))?;
        let t_e = TensorRef::from_array_view(enc_in.view())?;
        let t_d = TensorRef::from_array_view(dec_in.view())?;
        let out = self.joint.run(inputs![
            "encoder_output" => t_e,
            "decoder_output" => t_d,
        ])?;
        let logits: ArrayD<f32> = out
            .get("joint_output")
            .ok_or_else(|| TranscribeError::Inference("joint: no output".into()))?
            .try_extract_array()?
            .to_owned();
        let v: Vec<f32> = logits.iter().take(VOCAB_SIZE).copied().collect();
        Ok(v)
    }

    fn detokenize(&self, ids: &[i64]) -> String {
        let mut s = String::new();
        for &id in ids {
            let idx = id as usize;
            if idx >= self.vocab.len() {
                continue;
            }
            let tok = &self.vocab[idx];
            // skip special tokens like <en-US>, <hi-IN>, <unk>, <blank>
            if tok.starts_with('<') && tok.ends_with('>') {
                continue;
            }
            if let Some(rest) = tok.strip_prefix('\u{2581}') {
                s.push(' ');
                s.push_str(rest);
            } else {
                s.push_str(tok);
            }
        }
        // collapse repeated spaces left by removed tags
        let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
        collapsed.trim().to_string()
    }
}

impl SpeechModel for NemotronModel {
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

// ---------- helpers ----------
fn argmax(v: &[f32]) -> i64 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best as i64
}

fn load_plain_vocab(path: &Path) -> Result<Vec<String>, TranscribeError> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| TranscribeError::Inference(format!("vocab read: {e}")))?;
    Ok(content.lines().map(|l| l.to_string()).collect())
}

fn hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n as f32).cos()))
        .collect()
}

fn hz_to_mel_slaney(hz: f32) -> f32 {
    // librosa slaney: linear below 1000Hz, log above
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if hz < min_log_hz {
        hz / f_sp
    } else {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    }
}
fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if mel < min_log_mel {
        f_sp * mel
    } else {
        min_log_hz * ((mel - min_log_mel) * logstep).exp()
    }
}

/// Slaney-normalized mel filterbank (librosa default, matches NeMo).
fn mel_filterbank_slaney(
    num_mels: usize,
    fft_size: usize,
    sr: f32,
    f_min: f32,
    f_max: f32,
) -> Array2<f32> {
    let num_bins = fft_size / 2 + 1;
    let fft_freqs: Vec<f32> = (0..num_bins)
        .map(|k| k as f32 * sr / fft_size as f32)
        .collect();
    let m_min = hz_to_mel_slaney(f_min);
    let m_max = hz_to_mel_slaney(f_max);
    let mel_pts: Vec<f32> = (0..num_mels + 2)
        .map(|i| m_min + (m_max - m_min) * i as f32 / (num_mels + 1) as f32)
        .collect();
    let hz_pts: Vec<f32> = mel_pts.iter().map(|&m| mel_to_hz_slaney(m)).collect();

    let mut banks = Array2::zeros((num_mels, num_bins));
    for m in 0..num_mels {
        let left = hz_pts[m];
        let center = hz_pts[m + 1];
        let right = hz_pts[m + 2];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - left) / (center - left);
            let upper = (right - f) / (right - center);
            let w = lower.min(upper).max(0.0);
            banks[[m, k]] = w;
        }
        // slaney area normalization
        let enorm = 2.0 / (right - left);
        for k in 0..num_bins {
            banks[[m, k]] *= enorm;
        }
    }
    banks
}
