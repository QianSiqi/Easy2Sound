// wav 读取：hound 读取 + 简单线性重采样到 sample_rate
// （与 python 版 read_wav 对齐；44.1k 输入不重采样）
use std::path::Path;

pub fn read_wav(path: &Path, sample_rate: usize) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    let n_channels = spec.channels as usize;
    let fs = spec.sample_rate as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => {
            reader.samples::<f32>().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
        }
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            match bits {
                16 => reader.samples::<i16>().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
                    .into_iter().map(|s| s as f32 / 32768.0).collect(),
                24 => reader.samples::<i32>().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
                    .into_iter().map(|s| (s as f32) / 8388608.0).collect(),
                32 => reader.samples::<i32>().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?
                    .into_iter().map(|s| s as f32 / 2147483648.0).collect(),
                b => return Err(format!("unsupported bits_per_sample: {b}")),
            }
        }
    };

    // 多声道取平均
    let mono: Vec<f32> = if n_channels > 1 {
        samples.chunks_exact(n_channels).map(|c| c.iter().sum::<f32>() / n_channels as f32).collect()
    } else {
        samples
    };

    if fs == sample_rate {
        Ok(mono)
    } else {
        Ok(resample_windowed_sinc(&mono, fs, sample_rate))
    }
}

/// 16-tap Blackman 窗 sinc 重采样（带低通抗混叠，仅在非 44.1kHz 输入时触发）
fn resample_windowed_sinc(x: &[f32], fs_in: usize, fs_out: usize) -> Vec<f32> {
    if x.is_empty() || fs_in == 0 || fs_out == 0 {
        return Vec::new();
    }
    let ratio = fs_out as f64 / fs_in as f64;
    let cutoff = ratio.min(1.0); // 下采样时限制截止频率防止混叠
    let half_taps = 16usize;
    let radius = half_taps as f64 / cutoff;
    let n_out = ((x.len() as f64 * ratio).round() as usize).max(1);
    let mut out = Vec::with_capacity(n_out);
    let pi = std::f64::consts::PI;

    for i in 0..n_out {
        let pos = i as f64 / ratio;
        let center = pos.floor() as isize;
        let span = radius.ceil() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (center - span)..=(center + span) {
            if k < 0 || k >= x.len() as isize {
                continue;
            }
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
            // Blackman 窗（u in [-1, 1] -> t in [0, 1]）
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
