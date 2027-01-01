use std::path::Path;
use crate::audio::{load_wav_mono, save_wav_16};

pub fn concatenate_wavs<P: AsRef<Path>>(
    wav_files: &[P],
    crossfades_ms: &[f32],
    out_file: P,
) -> Result<(), String> {
    if wav_files.is_empty() {
        return Err("No input files provided".to_string());
    }

    let mut loaded: Vec<Vec<f32>> = Vec::new();
    let mut sr_out = 44100u32;
    for p in wav_files {
        let (samples, sr) = load_wav_mono(p).map_err(|e| format!("Failed to load {}: {e}", p.as_ref().display()))?;
        sr_out = sr;
        loaded.push(samples);
    }

    let mut out: Vec<f32> = Vec::new();

    for (i, clip) in loaded.iter().enumerate() {
        if i == 0 {
            out.extend_from_slice(clip);
            continue;
        }

        let cf_ms = crossfades_ms.get(i - 1).copied().unwrap_or(50.0);
        let cf_samples = ((cf_ms / 1000.0) * sr_out as f32).round() as usize;
        let cf_len = cf_samples.min(out.len()).min(clip.len());

        if cf_len == 0 {
            out.extend_from_slice(clip);
            continue;
        }

        let out_overlap_start = out.len() - cf_len;
        for j in 0..cf_len {
            let t = j as f32 / cf_len as f32;
            let fade_out = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            let fade_in = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
            out[out_overlap_start + j] = out[out_overlap_start + j] * fade_out + clip[j] * fade_in;
        }

        out.extend_from_slice(&clip[cf_len..]);
    }

    save_wav_16(out_file, &out, sr_out).map_err(|e| format!("Failed to save output: {e}"))?;
    Ok(())
}
