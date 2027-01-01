use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ort::session::Session;
use serde::Deserialize;

use crate::audio::{build_pitch_features, HOP_LENGTH, N_MELS, SAMPLE_RATE};
use crate::runtime_utils::{apply_f0_deviation, sample_ot_cfm};

#[derive(Debug, Deserialize)]
pub struct ModelMeta {
    pub phone_ids: HashMap<String, i64>,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,
    #[serde(default)]
    pub acoustic_type: String,
    pub mel_mean: Vec<f32>,
    pub mel_std: Vec<f32>,
    #[serde(default)]
    pub f0_phone_ids: Option<HashMap<String, i64>>,
    #[serde(default)]
    pub f0_type: Option<String>,
    #[serde(default)]
    pub f0_dev_mean: Option<f32>,
    #[serde(default)]
    pub f0_dev_std: Option<f32>,
}

fn default_sample_rate() -> usize {
    SAMPLE_RATE
}
fn default_hop_length() -> usize {
    HOP_LENGTH
}
fn default_n_mels() -> usize {
    N_MELS
}

pub fn default_dll_path() -> String {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        if !p.is_empty() {
            return p;
        }
    }
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let runtime_name = format!("{}onnxruntime{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(d) = &exe_dir {
        candidates.push(d.join(&runtime_name));
        candidates.push(d.join("..").join(&runtime_name));
        candidates.push(d.join("..").join("..").join(&runtime_name));
        candidates.push(d.join("..").join("..").join("..").join(&runtime_name));
    }
    candidates.push(PathBuf::from(&runtime_name));
    candidates.push(PathBuf::from("..").join(&runtime_name));
    candidates.push(PathBuf::from("src").join(&runtime_name));
    candidates.push(PathBuf::from("src").join("Rust_hifire").join(&runtime_name));

    for c in candidates {
        if c.exists() {
            return c.to_string_lossy().into_owned();
        }
    }
    runtime_name
}

pub fn build_session<P: AsRef<Path>>(model_path: P) -> Result<Session, String> {
    let mut builder = Session::builder().map_err(|e| e.to_string())?;

    if let Ok(n) = std::thread::available_parallelism() {
        let threads = (n.get() / 2).clamp(2, 8);
        builder = builder
            .with_intra_threads(threads)
            .map_err(|e| format!("failed to set intra threads: {e}"))?;
    }

    #[cfg(target_os = "windows")]
    {
        use ort::ep::DirectML;
        match builder.clone().with_execution_providers([DirectML::default().build()]) {
            Ok(b) => {
                builder = b;
            }
            Err(_) => {
                // fallback CPU
            }
        }
    }

    builder.commit_from_file(model_path).map_err(|e| e.to_string())
}

pub struct OnnxNeuralRenderer {
    pub meta: ModelMeta,
    pub acoustic_encoder: Arc<Mutex<Session>>,
    pub acoustic_denoiser: Arc<Mutex<Session>>,
    pub f0_encoder: Option<Arc<Mutex<Session>>>,
    pub f0_denoiser: Option<Arc<Mutex<Session>>>,
    pub vocoder: Arc<Mutex<Session>>,
    pub vocoder_kind: String,
    pub flow_steps: usize,
    pub flow_temperature: f32,
    pub flow_t_start: f32,
    pub f0_steps: usize,
    pub f0_temperature: f32,
    pub f0_t_start: f32,
    pub sample_rate: usize,
    pub hop_length: usize,
    pub n_mels: usize,
}

impl OnnxNeuralRenderer {
    pub fn load<P: AsRef<Path>, Q: AsRef<Path>>(onnx_dir: P, vocoder_path: Q) -> Result<Self, String> {
        let dll = default_dll_path();
        unsafe {
            std::env::set_var("ORT_DYLIB_PATH", &dll);
        }

        let dir = onnx_dir.as_ref();
        let meta_path = dir.join("model_meta.json");
        if !meta_path.exists() {
            return Err(format!("model_meta.json not found in {}", dir.display()));
        }

        let mut file = File::open(&meta_path).map_err(|e| e.to_string())?;
        let mut content = String::new();
        file.read_to_string(&mut content).map_err(|e| e.to_string())?;
        let meta: ModelMeta = serde_json::from_str(&content).map_err(|e| e.to_string())?;

        let pick = |stem: &str| -> PathBuf {
            let int8_p = dir.join(format!("{}.int8.onnx", stem));
            let fp32_p = dir.join(format!("{}.onnx", stem));
            if int8_p.exists() {
                int8_p
            } else {
                fp32_p
            }
        };

        let ac_enc_p = pick("acoustic_encoder");
        let ac_den_p = pick("acoustic_denoiser");
        let ac_enc = Arc::new(Mutex::new(build_session(&ac_enc_p)?));
        let ac_den = Arc::new(Mutex::new(build_session(&ac_den_p)?));

        let mut f0_enc = None;
        let mut f0_den = None;
        let f0_enc_p = pick("f0_encoder");
        let f0_den_p = pick("f0_denoiser");
        if f0_enc_p.exists() && f0_den_p.exists() {
            if let (Ok(enc), Ok(den)) = (build_session(&f0_enc_p), build_session(&f0_den_p)) {
                f0_enc = Some(Arc::new(Mutex::new(enc)));
                f0_den = Some(Arc::new(Mutex::new(den)));
            }
        }

        let vocoder_kind = std::env::var("E2S_VOCODER").unwrap_or_else(|_| "hifigan".into()).to_lowercase();
        let use_istft = matches!(vocoder_kind.as_str(), "istft" | "vocos");
        let selected_path = if use_istft { dir.join("vocoder_istft.onnx") } else { vocoder_path.as_ref().to_path_buf() };
        let vocoder = Arc::new(Mutex::new(build_session(&selected_path)?));
        let vocoder_kind = if use_istft { "istft" } else { "hifigan" }.to_string();

        let flow_steps = std::env::var("E2S_FLOW_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let flow_temp = std::env::var("E2S_FLOW_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.45);
        let flow_t0 = std::env::var("E2S_FLOW_T_START").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6);

        let f0_steps = std::env::var("E2S_F0_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let f0_temp = std::env::var("E2S_F0_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.55);
        let f0_t0 = std::env::var("E2S_F0_T_START").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);

        Ok(Self {
            sample_rate: meta.sample_rate,
            hop_length: meta.hop_length,
            n_mels: meta.n_mels,
            meta,
            acoustic_encoder: ac_enc,
            acoustic_denoiser: ac_den,
            f0_encoder: f0_enc,
            f0_denoiser: f0_den,
            vocoder,
            vocoder_kind,
            flow_steps,
            flow_temperature: flow_temp,
            flow_t_start: flow_t0,
            f0_steps,
            f0_temperature: f0_temp,
            f0_t_start: f0_t0,
        })
    }

    pub fn get_phone_id(&self, phone: &str) -> i64 {
        let token = if crate::phones::is_silence(phone) {
            "<sil>"
        } else {
            phone
        };
        self.meta.phone_ids.get(token).copied().unwrap_or(0)
    }

    pub fn get_f0_phone_id(&self, phone: &str) -> i64 {
        let token = if crate::phones::is_silence(phone) {
            "<sil>"
        } else {
            phone
        };
        if let Some(map) = &self.meta.f0_phone_ids {
            map.get(token).copied().unwrap_or(0)
        } else {
            self.get_phone_id(phone)
        }
    }

    pub fn render_phrase(
        &self,
        midi: &[f32],
        phonemes: &[String],
        voiced: &[f32],
        phone_positions: &[[f32; 2]],
        predict_pitch: bool,
        breath: &[f32],
        tension: &[f32],
        gender: &[f32],
        vibrato_cents: &[f32],
    ) -> Result<Vec<f32>, String> {
        let seq_len = midi.len();
        if seq_len == 0 {
            return Ok(Vec::new());
        }

        let mut midi_curve = midi.to_vec();

        // 1. Optional F0 prediction
        if predict_pitch && self.f0_encoder.is_some() && self.f0_denoiser.is_some() {
            let enc_mutex = self.f0_encoder.as_ref().unwrap();
            let den_mutex = self.f0_denoiser.as_ref().unwrap();

            let mut f0_phone_ids = Vec::with_capacity(seq_len);
            for p in phonemes {
                f0_phone_ids.push(self.get_f0_phone_id(p));
            }

            let mut f0_feats = Vec::with_capacity(seq_len * 3);
            for i in 0..seq_len {
                f0_feats.push(voiced[i]);
                f0_feats.push(phone_positions[i][0]);
                f0_feats.push(phone_positions[i][1]);
            }

            let (f0_cond, f0_coarse, cond_dim) = {
                let mut enc = enc_mutex.lock().map_err(|_| "f0 encoder lock error")?;
                let mut inputs: HashMap<&str, ort::value::DynTensor> = HashMap::new();
                inputs.insert(
                    "phone_ids",
                    ort::value::Tensor::from_array((vec![1i64, seq_len as i64], f0_phone_ids))
                        .map_err(|e| e.to_string())?
                        .upcast(),
                );
                inputs.insert(
                    "features",
                    ort::value::Tensor::from_array((vec![1i64, seq_len as i64, 3i64], f0_feats))
                        .map_err(|e| e.to_string())?
                        .upcast(),
                );
                let outputs = enc.run(inputs).map_err(|e| e.to_string())?;
                let (cond_shape, cond_data) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
                let (_coarse_shape, coarse_data) = outputs[1].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
                let c_dim = cond_shape.last().copied().unwrap_or(64) as usize;
                (cond_data.to_vec(), coarse_data.to_vec(), c_dim)
            };

            // Denoiser condition = concat(cond, coarse_norm)
            let den_cond_dim = cond_dim + 1;
            let mut den_cond = Vec::with_capacity(seq_len * den_cond_dim);
            for t in 0..seq_len {
                den_cond.extend_from_slice(&f0_cond[t * cond_dim..(t + 1) * cond_dim]);
                den_cond.push(f0_coarse[t]);
            }

            let x1 = sample_ot_cfm(
                |x_t, t_val, cond_slice, vel_out| {
                    if let Ok(mut den) = den_mutex.lock() {
                        let mut inputs: HashMap<&str, ort::value::DynTensor> = HashMap::new();
                        if let (Ok(t_x), Ok(t_t), Ok(t_c)) = (
                            ort::value::Tensor::from_array((vec![1i64, seq_len as i64, 1i64], x_t.to_vec())),
                            ort::value::Tensor::from_array((vec![1i64], vec![t_val])),
                            ort::value::Tensor::from_array((
                                vec![1i64, seq_len as i64, den_cond_dim as i64],
                                cond_slice.to_vec(),
                            )),
                        ) {
                            inputs.insert("x_t", t_x.upcast());
                            inputs.insert("t", t_t.upcast());
                            inputs.insert("cond", t_c.upcast());
                            if let Ok(outputs) = den.run(inputs) {
                                if let Ok((_, v_data)) = outputs[0].try_extract_tensor::<f32>() {
                                    vel_out.copy_from_slice(v_data);
                                }
                            }
                        }
                    }
                },
                &den_cond,
                seq_len,
                den_cond_dim,
                1,
                self.f0_steps,
                self.f0_temperature,
                None,
                Some(&f0_coarse),
                self.f0_t_start,
                7,
            );

            let mean = self.meta.f0_dev_mean.unwrap_or(0.0);
            let std = self.meta.f0_dev_std.unwrap_or(0.06);
            let mut pred_dev = vec![0.0f32; seq_len];
            for i in 0..seq_len {
                pred_dev[i] = x1[i] * std + mean;
            }

            apply_f0_deviation(&mut midi_curve, &pred_dev, voiced, 0.35, 35.0);
        }
        for i in 0..seq_len {
            if voiced[i] > 0.0 {
                midi_curve[i] += vibrato_cents.get(i).copied().unwrap_or(0.0) / 100.0;
            }
        }

        // 2. Build acoustic features
        let pitch_feats = build_pitch_features(&midi_curve, voiced);
        let mut full_features = Vec::with_capacity(seq_len * 4);
        for i in 0..seq_len {
            full_features.push(pitch_feats[i][0]);
            full_features.push(pitch_feats[i][1]);
            full_features.push(phone_positions[i][0]);
            full_features.push(phone_positions[i][1]);
        }

        let mut phone_ids = Vec::with_capacity(seq_len);
        for p in phonemes {
            phone_ids.push(self.get_phone_id(p));
        }

        // 3. Acoustic Encoder
        let (ac_cond, ac_coarse, cond_dim) = {
            let mut enc = self.acoustic_encoder.lock().map_err(|_| "acoustic encoder lock error")?;
            let mut inputs: HashMap<&str, ort::value::DynTensor> = HashMap::new();
            inputs.insert(
                "phone_ids",
                ort::value::Tensor::from_array((vec![1i64, seq_len as i64], phone_ids))
                    .map_err(|e| e.to_string())?
                    .upcast(),
            );
            inputs.insert(
                "features",
                ort::value::Tensor::from_array((vec![1i64, seq_len as i64, 4i64], full_features))
                    .map_err(|e| e.to_string())?
                    .upcast(),
            );
            let outputs = enc.run(inputs).map_err(|e| e.to_string())?;
            let (cond_shape, cond_data) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let (_coarse_shape, coarse_data) = outputs[1].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let c_dim = cond_shape.last().copied().unwrap_or(128) as usize;
            (cond_data.to_vec(), coarse_data.to_vec(), c_dim)
        };

        // Denoiser condition = concat(cond, coarse_norm)
        let den_cond_dim = cond_dim + self.n_mels;
        let mut den_cond = Vec::with_capacity(seq_len * den_cond_dim);
        for t in 0..seq_len {
            den_cond.extend_from_slice(&ac_cond[t * cond_dim..(t + 1) * cond_dim]);
            den_cond.extend_from_slice(&ac_coarse[t * self.n_mels..(t + 1) * self.n_mels]);
        }

        let x1 = sample_ot_cfm(
            |x_t, t_val, cond_slice, vel_out| {
                if let Ok(mut den) = self.acoustic_denoiser.lock() {
                    let mut inputs: HashMap<&str, ort::value::DynTensor> = HashMap::new();
                    if let (Ok(t_x), Ok(t_t), Ok(t_c)) = (
                        ort::value::Tensor::from_array((vec![1i64, seq_len as i64, self.n_mels as i64], x_t.to_vec())),
                        ort::value::Tensor::from_array((vec![1i64], vec![t_val])),
                        ort::value::Tensor::from_array((
                            vec![1i64, seq_len as i64, den_cond_dim as i64],
                            cond_slice.to_vec(),
                        )),
                    ) {
                        inputs.insert("x_t", t_x.upcast());
                        inputs.insert("t", t_t.upcast());
                        inputs.insert("cond", t_c.upcast());
                        if let Ok(outputs) = den.run(inputs) {
                            if let Ok((_, v_data)) = outputs[0].try_extract_tensor::<f32>() {
                                vel_out.copy_from_slice(v_data);
                            }
                        }
                    }
                }
            },
            &den_cond,
            seq_len,
            den_cond_dim,
            self.n_mels,
            self.flow_steps,
            self.flow_temperature,
            None,
            Some(&ac_coarse),
            self.flow_t_start,
            5,
        );

        // Un-normalize mel: log_mel = x1 * mel_std + mel_mean
        let mut log_mel = vec![0.0f32; seq_len * self.n_mels];
        for t in 0..seq_len {
            for m in 0..self.n_mels {
                let idx = t * self.n_mels + m;
                log_mel[idx] = x1[idx] * self.meta.mel_std[m] + self.meta.mel_mean[m];
            }
        }

        // UTAU-style BRE/TEN/GEN expressions are applied to the generated mel envelope.
        // The acoustic model has no trained expression inputs, so these are mild inference-time
        // spectral controls: BRE adds upper-band air, TEN changes spectral tilt, GEN shifts formants.
        if self.n_mels > 1 {
            let source = log_mel.clone();
            for t in 0..seq_len {
                let bre = breath.get(t).copied().unwrap_or(0.0).clamp(0.0, 100.0) / 100.0;
                let ten = tension.get(t).copied().unwrap_or(0.0).clamp(-100.0, 100.0) / 100.0;
                let gender_norm = gender.get(t).copied().unwrap_or(0.0).clamp(-100.0, 100.0) / 100.0;
                let shift_bins = gender_norm * 3.0;
                for m in 0..self.n_mels {
                    let source_m = (m as f32 + shift_bins).clamp(0.0, (self.n_mels - 1) as f32);
                    let lo = source_m.floor() as usize;
                    let hi = (lo + 1).min(self.n_mels - 1);
                    let frac = source_m - lo as f32;
                    let base = source[t * self.n_mels + lo] * (1.0 - frac)
                        + source[t * self.n_mels + hi] * frac;
                    let band = m as f32 / (self.n_mels - 1) as f32;
                    let high = ((band - 0.48) / 0.52).clamp(0.0, 1.0);
                    let tilt = ten * (band - 0.5) * 0.28;
                    let air = bre * high * 0.18;
                    log_mel[t * self.n_mels + m] = base + tilt + air;
                }
            }
        }

        // 4. Vocoder synthesis
        let mut f0_curve = vec![0.0f32; seq_len];
        for i in 0..seq_len {
            if voiced[i] > 0.0 {
                f0_curve[i] = 440.0 * 2.0f32.powf((midi_curve[i] - 69.0) / 12.0);
            }
        }

        if self.vocoder_kind == "istft" {
            let mut session = self.vocoder.lock().map_err(|_| "vocoder lock error")?;
            return crate::vocoder_istft::synthesize(&mut session, &log_mel, &f0_curve, self.n_mels);
        }
        let mut vocoder_session = self.vocoder.lock().map_err(|_| "vocoder lock error")?;
        let mut voc_inputs: HashMap<&str, ort::value::DynTensor> = HashMap::new();
        voc_inputs.insert(
            "mel",
            ort::value::Tensor::from_array((vec![1i64, seq_len as i64, self.n_mels as i64], log_mel))
                .map_err(|e| e.to_string())?
                .upcast(),
        );
        voc_inputs.insert(
            "f0",
            ort::value::Tensor::from_array((vec![1i64, seq_len as i64], f0_curve))
                .map_err(|e| e.to_string())?
                .upcast(),
        );

        let voc_outputs = vocoder_session.run(voc_inputs).map_err(|e| e.to_string())?;
        let (_shape, wav_data) = voc_outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;

        Ok(wav_data.to_vec())
    }
}
