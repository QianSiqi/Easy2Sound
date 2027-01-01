// mel 频谱分析：与 util/wav2mel_numpy.py 对齐
// - STFT：torch 风格（reflect pad + hann sym 窗 + 无归一化 rfft）
// - mel 滤波器组：复刻 librosa.filters.mel（slaney 刻度, norm='slaney'）
// - key_shift：变 n_fft/win 长度后截断/补零 + 幅度缩放
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

pub struct MelAnalysis {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub win_size: usize,
    pub hop_length: usize,
    pub f_min: f32,
    pub f_max: f32,
    pub n_mels: usize,
    pub(crate) mel_basis: Vec<Vec<f32>>, // [n_mels][n_fft/2+1]
    pub(crate) mel_centers_hz: Vec<f32>, // [n_mels] 各 mel 频带中心频率 (Hz)
}

// ---- librosa slaney 刻度（librosa 0.11 mel_frequencies：
//      mel 域等距 linspace(hz_to_mel(fmin), hz_to_mel(fmax)) 再转回 Hz；
//      对数区 logstep = ln(6.4)/27 —— Slaney 原版常数，不是 ln(2)/27） ----
fn hz_to_mel_slaney(f: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp; // f_min = 0
    let logstep = (6.4f32).ln() / 27.0;
    let mels = f / f_sp;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        mels
    }
}

fn mel_to_hz_slaney(m: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    let freqs = f_sp * m;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        freqs
    }
}

fn mel_frequencies(n: usize, fmin: f32, fmax: f32) -> Vec<f32> {
    let min_mel = hz_to_mel_slaney(fmin);
    let max_mel = hz_to_mel_slaney(fmax);
    (0..n)
        .map(|i| {
            let m = min_mel + (max_mel - min_mel) * i as f32 / (n - 1) as f32;
            mel_to_hz_slaney(m)
        })
        .collect()
}

fn build_mel_basis(sr: usize, n_fft: usize, n_mels: usize, fmin: f32, fmax: f32) -> Vec<Vec<f32>> {
    let n_freqs = n_fft / 2 + 1;
    // librosa fft_frequencies
    let fft_freqs: Vec<f32> = (0..n_freqs).map(|i| i as f32 * sr as f32 / n_fft as f32).collect();
    let hz_points = mel_frequencies(n_mels + 2, fmin, fmax);

    // 三角滤波器（librosa: max(0, min(lower, upper))）
    let mut fb = vec![vec![0f32; n_freqs]; n_mels];
    let fdiff: Vec<f32> = hz_points.windows(2).map(|w| w[1] - w[0]).collect();
    for i in 0..n_mels {
        for (j, &f) in fft_freqs.iter().enumerate() {
            let lower = -(hz_points[i] - f) / fdiff[i];
            let upper = (hz_points[i + 2] - f) / fdiff[i + 1];
            fb[i][j] = lower.min(upper).max(0.0);
        }
        // norm='slaney'：权重 × 2/(right-left) 使滤波器面积为 1
        let area = 2.0 / (hz_points[i + 2] - hz_points[i]);
        for v in fb[i].iter_mut() {
            *v *= area;
        }
    }
    fb
}

/// numpy/torch mode='reflect' 索引（边缘元素不重复，支持越界回折）
pub(crate) fn reflect_idx(pos: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * len - 2) as isize;
    let r = pos.rem_euclid(period);
    if r < len as isize {
        r as usize
    } else {
        (period - r) as usize
    }
}

/// 二阶 Butterworth 高通滤波器（消除 65Hz 以下低频嗡嗡声/喷麦轰鸣）
pub fn highpass_2nd_order(wave: &mut [f32], sr: usize, cutoff_hz: f32) {
    if cutoff_hz <= 0.0 || sr == 0 || wave.len() < 4 {
        return;
    }
    let fc = cutoff_hz as f64;
    let fs = sr as f64;
    if fc >= fs * 0.45 {
        return;
    }
    let w0 = 2.0 * std::f64::consts::PI * fc / fs;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5) / a0;
    let b1 = (-(1.0 + cos_w0)) / a0;
    let b2 = ((1.0 + cos_w0) * 0.5) / a0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let mut x1 = 0.0f64;
    let mut x2 = 0.0f64;
    let mut y1 = 0.0f64;
    let mut y2 = 0.0f64;
    for s in wave.iter_mut() {
        let x0 = *s as f64;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        *s = y0 as f32;
    }
}

impl MelAnalysis {
    pub fn new(sample_rate: usize, n_fft: usize, win_size: usize, hop_length: usize,
               f_min: f32, f_max: f32, n_mels: usize) -> Self {
        let mel_basis = build_mel_basis(sample_rate, n_fft, n_mels, f_min, f_max);
        let hz_points = mel_frequencies(n_mels + 2, f_min, f_max);
        let mel_centers_hz = hz_points[1..=n_mels].to_vec();
        MelAnalysis { sample_rate, n_fft, win_size, hop_length, f_min, f_max, n_mels, mel_basis, mel_centers_hz }
    }

    /// 从完整采样文件估计稳态底噪幅度谱（需至少 4 个 20ms 静音底噪块，避免误伤无静音的预裁剪干声）
    pub fn estimate_noise_spectrum(&self, full_wave: &[f32]) -> Option<Vec<f32>> {
        if full_wave.len() < self.win_size || self.win_size < 2 {
            return None;
        }
        let chunk = (self.sample_rate / 50).max(256); // 20 ms
        let n_chunks = full_wave.len() / chunk;
        if n_chunks < 4 {
            return None;
        }
        let mut chunk_rms: Vec<(f32, usize)> = Vec::with_capacity(n_chunks);
        let mut peak_rms = 0.0f32;
        for c in 0..n_chunks {
            let start = c * chunk;
            let seg = &full_wave[start..start + chunk];
            let sum_sq: f32 = seg.iter().map(|&v| v * v).sum();
            let rms = (sum_sq / chunk as f32).sqrt();
            if rms > peak_rms {
                peak_rms = rms;
            }
            chunk_rms.push((rms, start));
        }
        if peak_rms < 1e-5 {
            return None;
        }
        let hi_thr = peak_rms * 0.025; // -32 dB below peak
        let mut quiet: Vec<(f32, usize)> = chunk_rms
            .into_iter()
            .filter(|&(rms, _)| rms < hi_thr && rms > 1e-7)
            .collect();
        if quiet.len() < 4 {
            return None;
        }
        quiet.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        quiet.truncate(16);

        let n_win = self.win_size;
        let size = self.n_fft / 2 + 1;
        let max_start = full_wave.len() - n_win;
        let window: Vec<f32> = (0..n_win)
            .map(|k| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * k as f32 / n_win as f32).cos()))
            .collect();
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_win);
        let mut buf: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); n_win];
        let mut noise = vec![0.0f32; size];
        let copy_bins = size.min(n_win / 2 + 1);

        for &(_, chunk_start) in &quiet {
            let center = chunk_start + chunk / 2;
            let win_start = center.saturating_sub(n_win / 2).min(max_start);
            for k in 0..n_win {
                buf[k] = Complex::new(full_wave[win_start + k] * window[k], 0.0);
            }
            fft.process(&mut buf);
            for k in 0..copy_bins {
                noise[k] += buf[k].norm();
            }
        }
        let inv = 1.0 / quiet.len() as f32;
        for v in noise.iter_mut() {
            *v *= inv;
        }
        Some(noise)
    }

    /// y: [T]，key_shift 半音，speed 帧率缩放 → mel [n_mels][n_frames]
    #[allow(dead_code)]
    pub fn call(&self, y: &[f32], key_shift: f32, speed: f32) -> Vec<Vec<f32>> {
        self.call_clean(y, key_shift, speed, None, 0.0, 0)
    }

    /// 带稳态底噪 Wiener 抑制与可选 H flag 高频柔和滚降的 mel 分析
    pub fn call_clean(
        &self,
        y: &[f32],
        key_shift: f32,
        speed: f32,
        noise_spec: Option<&[f32]>,
        denoise_strength: f32,
        h_flag: i32,
    ) -> Vec<Vec<f32>> {
        if y.is_empty() {
            return vec![vec![0f32; 1]; self.n_mels];
        }
        let factor = 2f32.powf(key_shift / 12.0);
        let win_size_new = ((self.win_size as f32 * factor).round() as usize).max(64);
        let hop = ((self.hop_length as f32 * speed).round() as usize).max(1);

        // 与 PyTorch torch.hann_window(win_size_new) 默认值一致（periodic=True / sym=False）
        let n_win = win_size_new;
        let window: Vec<f32> = (0..n_win)
            .map(|k| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * k as f32 / n_win as f32).cos()))
            .collect();

        // reflect padding（修正左边界重复 y[0] 的 bug，并支持短信号安全回折）
        let pad_left = win_size_new.saturating_sub(hop) / 2;
        let pad_right = win_size_new.saturating_sub(hop).saturating_add(1) / 2;
        let mut x = Vec::with_capacity(y.len() + pad_left + pad_right);
        for i in (1..=pad_left).rev() {
            x.push(y[reflect_idx(-(i as isize), y.len())]);
        }
        x.extend_from_slice(y);
        for i in 1..=pad_right {
            x.push(y[reflect_idx((y.len() - 1 + i) as isize, y.len())]);
        }

        let n_frames = if x.len() >= n_win { 1 + (x.len() - n_win) / hop } else { 1 };
        let mut spec = vec![vec![0f32; n_frames]; n_win / 2 + 1];

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_win);
        let mut buf: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); n_win];

        for f in 0..n_frames {
            let start = f * hop;
            for k in 0..n_win {
                let sample = x.get(start + k).copied().unwrap_or(0.0);
                buf[k] = Complex::new(sample * window[k], 0.0);
            }
            fft.process(&mut buf);
            for k in 0..(n_win / 2 + 1) {
                spec[k][f] = buf[k].norm();
            }
        }

        // key_shift 补偿：截断或补零到标准 n_fft//2+1
        let size = self.n_fft / 2 + 1;
        let scale = self.win_size as f32 / win_size_new as f32;
        let mut spec_out = spec;
        if key_shift != 0.0 {
            if spec_out.len() < size {
                spec_out.resize(size, vec![0f32; n_frames]);
            }
            spec_out.truncate(size);
            for row in spec_out.iter_mut() {
                for v in row.iter_mut() {
                    *v *= scale;
                }
            }
        }

        // 稳态底噪 STFT 平滑 Wiener 抑制（2D 频/时域平滑消除 musical noise “微弱电流声”，并柔化间隙门限）
        if denoise_strength > 0.0 {
            if let Some(noise) = noise_spec {
                if noise.len() == size && n_frames > 0 {
                    let mut frame_e = vec![0.0f32; n_frames];
                    for row in spec_out.iter().take(size) {
                        for (f, &v) in row.iter().enumerate() {
                            frame_e[f] += v * v;
                        }
                    }
                    let mut peak_e = 0.0f32;
                    for e in frame_e.iter_mut() {
                        *e = e.sqrt();
                        if *e > peak_e {
                            peak_e = *e;
                        }
                    }
                    // Smooth soft-knee gap gate (avoids abrupt -12 dB frame pops)
                    let gap_thr = peak_e * 0.0056; // -45 dB
                    let mut gap_g = vec![1.0f32; n_frames];
                    if peak_e > 1e-6 && gap_thr > 1e-9 {
                        for f in 0..n_frames {
                            let ratio = frame_e[f] / gap_thr;
                            let t = ((ratio - 0.5) / 1.3).clamp(0.0, 1.0);
                            let s = t * t * (3.0 - 2.0 * t);
                            gap_g[f] = 0.30 + 0.70 * s;
                        }
                        let mut g_tmp = vec![1.0f32; n_frames];
                        for _ in 0..2 {
                            for f in 0..n_frames {
                                let fl = f.saturating_sub(1);
                                let fr = (f + 1).min(n_frames - 1);
                                g_tmp[f] = 0.25 * gap_g[fl] + 0.50 * gap_g[f] + 0.25 * gap_g[fr];
                            }
                            gap_g.copy_from_slice(&g_tmp);
                        }
                    }

                    // Raw regularized Wiener gain per (bin, frame) with smooth HF ramp
                    let mut gain = vec![1.0f32; size * n_frames];
                    for k in 0..size {
                        let freq_hz = k as f32 * self.sample_rate as f32 / self.n_fft as f32;
                        let hf_t = ((freq_hz - 2500.0) / 2000.0).clamp(0.0, 1.0);
                        let alpha = denoise_strength * (1.0 + 0.15 * hf_t);
                        let n2 = (noise[k] * alpha) * (noise[k] * alpha);
                        let row_off = k * n_frames;
                        if n2 <= 1e-18 {
                            continue;
                        }
                        for f in 0..n_frames {
                            let s = spec_out[k][f];
                            let sig2 = s * s;
                            // Tikhonov term 0.20*n2 avoids cliff collapse near SNR=0 dB
                            gain[row_off + f] =
                                ((sig2 - n2) / (sig2 + 0.20 * n2 + 1e-12)).clamp(0.10, 1.0);
                        }
                    }

                    // 2D zero-phase smoothing: kills isolated bin twinkling (musical noise / buzzing)
                    let mut tmp = vec![1.0f32; size * n_frames];
                    // Frequency pass: 3-tap [0.25, 0.50, 0.25]
                    for k in 0..size {
                        let kl = k.saturating_sub(1) * n_frames;
                        let kc = k * n_frames;
                        let kr = (k + 1).min(size - 1) * n_frames;
                        for f in 0..n_frames {
                            tmp[kc + f] = 0.25 * gain[kl + f] + 0.50 * gain[kc + f] + 0.25 * gain[kr + f];
                        }
                    }
                    // Time pass: 5-tap [0.12, 0.22, 0.32, 0.22, 0.12]
                    for k in 0..size {
                        let row_off = k * n_frames;
                        for f in 0..n_frames {
                            let fm2 = f.saturating_sub(2);
                            let fm1 = f.saturating_sub(1);
                            let fp1 = (f + 1).min(n_frames - 1);
                            let fp2 = (f + 2).min(n_frames - 1);
                            let g = 0.12 * tmp[row_off + fm2]
                                + 0.22 * tmp[row_off + fm1]
                                + 0.32 * tmp[row_off + f]
                                + 0.22 * tmp[row_off + fp1]
                                + 0.12 * tmp[row_off + fp2];
                            spec_out[k][f] *= (g * gap_g[f]).clamp(0.06, 1.0);
                        }
                    }
                }
            }
        }

        // H flag：5kHz 以上高频柔和滚降（抑制嘶声/毛刺）
        if h_flag > 0 {
            let h = (h_flag.clamp(0, 100) as f32) / 100.0;
            for k in 0..size {
                let freq_hz = k as f32 * self.sample_rate as f32 / self.n_fft as f32;
                if freq_hz > 5000.0 {
                    let g = 1.0 - 0.65 * h * ((freq_hz - 5000.0) / 11000.0).clamp(0.0, 1.0);
                    for v in spec_out[k].iter_mut() {
                        *v *= g;
                    }
                }
            }
        }

        // mel 滤波: [n_mels][n_freqs] @ [n_freqs][n_frames]
        let mut mel_spec = vec![vec![0f32; n_frames]; self.n_mels];
        for m in 0..self.n_mels {
            for k in 0..size {
                let w = self.mel_basis[m][k];
                if w == 0.0 { continue; }
                for f in 0..n_frames {
                    mel_spec[m][f] += w * spec_out[k][f];
                }
            }
        }
        mel_spec
    }

    /// in-place: log(clip(x, 1e-9, inf))
    pub fn dynamic_range_compression(&self, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = (*v).max(1e-9).ln();
        }
    }
}
