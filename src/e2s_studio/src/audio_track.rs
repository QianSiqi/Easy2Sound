// Pure-Rust multi-format accompaniment audio decoder & anti-aliased resampler
// Supports WAV / MP3 / FLAC / OGG / M4A / AAC via rodio(symphonia-all)
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rodio::{Decoder, Source};

const MAX_AUDIO_SECONDS: f64 = 20.0 * 60.0;
const PEAK_BINS: usize = 1024;

pub struct DecodedAudio {
    pub path: PathBuf,
    /// Interleaved stereo PCM [L0, R0, L1, R1, ...] resampled to `sr`.
    pub pcm_stereo: Arc<Vec<f32>>,
    pub sr: u32,
    pub duration_ms: f32,
    /// Downsampled envelope peaks (0.0..=1.0) for fast arrangement lane waveform rendering.
    pub peaks: Vec<f32>,
}

pub fn is_supported_audio_ext(ext: &str) -> bool {
    matches!(ext, "wav" | "mp3" | "flac" | "ogg" | "m4a" | "aac")
}

/// 12-tap Blackman windowed-sinc resampler for clean anti-aliased stereo SRC
fn resample_mono_sinc(x: &[f32], fs_in: u32, fs_out: u32) -> Vec<f32> {
    if x.is_empty() || fs_in == 0 || fs_out == 0 {
        return Vec::new();
    }
    if fs_in == fs_out {
        return x.to_vec();
    }
    let ratio = fs_out as f64 / fs_in as f64;
    let cutoff = ratio.min(1.0);
    let half_taps = 6usize;
    let radius = half_taps as f64 / cutoff;
    let n_out = ((x.len() as f64 * ratio).round() as usize).max(1);
    let mut out = Vec::with_capacity(n_out);
    let pi = std::f64::consts::PI;
    let span = radius.ceil() as isize;
    let len_i = x.len() as isize;

    for i in 0..n_out {
        let pos = i as f64 / ratio;
        let center = pos.floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        let k0 = (center - span).max(0);
        let k1 = (center + span).min(len_i - 1);
        for k in k0..=k1 {
            let d = pos - k as f64;
            let u = d / radius;
            if u.abs() >= 1.0 {
                continue;
            }
            let arg = d * cutoff;
            let sinc = if arg.abs() < 1e-8 {
                1.0
            } else {
                (pi * arg).sin() / (pi * arg)
            };
            let t = 0.5 * (u + 1.0);
            let win = 0.42 - 0.5 * (2.0 * pi * t).cos() + 0.08 * (4.0 * pi * t).cos();
            let w = sinc * win;
            acc += x[k as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 { (acc / wsum) as f32 } else { 0.0 });
    }
    out
}

pub fn decode_audio_to_stereo(path: &Path, target_sr: u32) -> Result<DecodedAudio, String> {
    if !path.is_file() {
        return Err(format!("音频文件不存在: {}", path.display()));
    }
    let file = File::open(path).map_err(|e| format!("打开音频失败: {e}"))?;
    let decoder = Decoder::new(BufReader::new(file))
        .map_err(|e| format!("解码音频失败 ({}): {e}", path.display()))?;
    let src_sr = decoder.sample_rate().max(1);
    let src_ch = decoder.channels().max(1) as usize;
    let max_samples = (src_sr as f64 * MAX_AUDIO_SECONDS) as usize * src_ch;

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut ch_idx = 0usize;
    let mut sample_count = 0usize;

    for s_i16 in decoder {
        if sample_count >= max_samples {
            break;
        }
        let v = s_i16 as f32 / 32768.0;
        if src_ch == 1 {
            left.push(v);
            right.push(v);
        } else if ch_idx == 0 {
            left.push(v);
        } else if ch_idx == 1 {
            right.push(v);
        }
        ch_idx += 1;
        if ch_idx >= src_ch {
            ch_idx = 0;
        }
        sample_count += 1;
    }

    let frames_in = left.len().min(right.len());
    if frames_in == 0 {
        return Err("音频文件为空".into());
    }
    left.truncate(frames_in);
    right.truncate(frames_in);

    let (l_out, r_out) = if src_sr == target_sr {
        (left, right)
    } else {
        (
            resample_mono_sinc(&left, src_sr, target_sr),
            resample_mono_sinc(&right, src_sr, target_sr),
        )
    };
    let n_frames = l_out.len().min(r_out.len());
    let mut stereo = Vec::with_capacity(n_frames * 2);
    for i in 0..n_frames {
        stereo.push(l_out[i]);
        stereo.push(r_out[i]);
    }

    let bins = PEAK_BINS.min(n_frames).max(1);
    let mut peaks = vec![0.0f32; bins];
    for b in 0..bins {
        let f0 = b * n_frames / bins;
        let f1 = ((b + 1) * n_frames / bins).min(n_frames).max(f0 + 1);
        let mut pk = 0.0f32;
        for f in f0..f1 {
            let m = stereo[f * 2].abs().max(stereo[f * 2 + 1].abs());
            if m > pk {
                pk = m;
            }
        }
        peaks[b] = pk;
    }

    let duration_ms = n_frames as f32 * 1000.0 / target_sr.max(1) as f32;
    Ok(DecodedAudio {
        path: path.to_path_buf(),
        pcm_stereo: Arc::new(stereo),
        sr: target_sr,
        duration_ms,
        peaks,
    })
}
