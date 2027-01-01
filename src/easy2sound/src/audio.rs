use hound::{WavSpec, WavWriter};
use std::path::Path;

pub const SAMPLE_RATE: usize = 44100;
pub const HOP_LENGTH: usize = 512;
pub const N_MELS: usize = 128;
pub const N_FFT: usize = 2048;

pub fn build_pitch_features(midi: &[f32], voiced: &[f32]) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(midi.len());
    for i in 0..midi.len() {
        let v = voiced.get(i).copied().unwrap_or(1.0);
        let is_v = v > 0.0;
        let log_f0 = if is_v {
            let hz = 440.0 * 2.0f32.powf((midi[i] - 69.0) / 12.0);
            hz.max(1e-5).ln()
        } else {
            0.0
        };
        out.push([log_f0, if is_v { 1.0 } else { 0.0 }]);
    }
    out
}

pub fn save_wav_16<P: AsRef<Path>>(path: P, samples: &[f32], sample_rate: u32) -> Result<(), hound::Error> {
    if let Some(parent) = path.as_ref().parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let sample = (clamped * 32767.0).round() as i16;
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn save_wav_stereo_16<P: AsRef<Path>>(path: P, samples: &[[f32; 2]], sample_rate: u32) -> Result<(), hound::Error> {
    if let Some(parent) = path.as_ref().parent() { let _ = std::fs::create_dir_all(parent); }
    let spec = WavSpec { channels: 2, sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut writer = WavWriter::create(path, spec)?;
    for frame in samples { for &s in frame { writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)?; } }
    writer.finalize()?;
    Ok(())
}

pub fn load_wav_mono<P: AsRef<Path>>(path: P) -> Result<(Vec<f32>, u32), hound::Error> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let mut raw_samples = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample - 1)) as f32;
            for sample in reader.samples::<i32>() {
                raw_samples.push(sample? as f32 / max_val);
            }
        }
        hound::SampleFormat::Float => {
            for sample in reader.samples::<f32>() {
                raw_samples.push(sample?);
            }
        }
    }
    if channels == 1 {
        Ok((raw_samples, spec.sample_rate))
    } else {
        let n_frames = raw_samples.len() / channels;
        let mut mono = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let mut sum = 0.0;
            for c in 0..channels {
                sum += raw_samples[f * channels + c];
            }
            mono.push(sum / channels as f32);
        }
        Ok((mono, spec.sample_rate))
    }
}
