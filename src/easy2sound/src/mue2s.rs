use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::audio::{load_wav_mono, save_wav_16};

#[derive(Debug, Clone)]
pub struct Mue2sTrack {
    pub name: String,
    pub file: PathBuf,
    pub volume: f32,
    pub segment_cuts: Vec<i64>,
}

pub fn parse_mue2s<P: AsRef<Path>>(path: P) -> std::io::Result<Vec<Mue2sTrack>> {
    let file = File::open(path.as_ref())?;
    let reader = BufReader::new(file);
    let mut tracks = Vec::new();
    let mut current_name: Option<String> = None;
    let mut current_file: Option<PathBuf> = None;
    let mut current_vol: Option<f32> = None;
    let mut current_cuts: Vec<i64> = Vec::new();
    let parent = path.as_ref().parent().unwrap_or(Path::new("."));

    let mut flush = |name: &mut Option<String>, file: &mut Option<PathBuf>, volume: &mut Option<f32>, cuts: &mut Vec<i64>| {
        if let (Some(file), Some(volume)) = (file.take(), volume.take()) {
            let name = name.take().filter(|s| !s.is_empty())
                .unwrap_or_else(|| file.file_stem().unwrap_or_default().to_string_lossy().into_owned());
            tracks.push(Mue2sTrack { name, file, volume, segment_cuts: std::mem::take(cuts) });
        } else {
            *name = None;
            *file = None;
            *volume = None;
            cuts.clear();
        }
    };

    for line_res in reader.lines() {
        let mut line = line_res?;
        if line.starts_with('\u{feff}') { line.remove(0); }
        let line = line.trim();
        if line.is_empty() { continue; }
        if line.ends_with(':') {
            flush(&mut current_name, &mut current_file, &mut current_vol, &mut current_cuts);
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let (k, v) = (k.trim(), v.trim());
            match k {
                "name" => current_name = Some(v.to_string()),
                "file" => {
                    let p = PathBuf::from(v);
                    current_file = Some(if p.is_absolute() { p } else { parent.join(p) });
                }
                "volume" => current_vol = v.parse().ok(),
                "segment_cuts" => current_cuts = v.split(',').filter_map(|s| s.trim().parse().ok()).collect(),
                _ => {}
            }
        }
    }
    flush(&mut current_name, &mut current_file, &mut current_vol, &mut current_cuts);
    Ok(tracks)
}
pub fn mixdown_tracks<P: AsRef<Path>, Q: AsRef<Path>>(
    wav_paths: &[(P, f32)],
    out_path: Q,
) -> Result<(), String> {
    if wav_paths.is_empty() {
        return Err("No tracks to mixdown".to_string());
    }

    let mut loaded: Vec<(Vec<f32>, f32)> = Vec::new();
    let mut max_len = 0;
    let mut target_sr = 44100u32;

    for (p, vol) in wav_paths {
        let (samples, sr) = load_wav_mono(p).map_err(|e| format!("Failed to read {}: {e}", p.as_ref().display()))?;
        target_sr = sr;
        if samples.len() > max_len {
            max_len = samples.len();
        }
        loaded.push((samples, *vol));
    }

    let mut mixed = vec![0.0f32; max_len];
    for (samples, vol) in loaded {
        for (i, &s) in samples.iter().enumerate() {
            mixed[i] += s * vol;
        }
    }

    let mut peak = 0.0f32;
    for &s in &mixed {
        if s.abs() > peak {
            peak = s.abs();
        }
    }
    if peak > 0.95 {
        let scale = 0.95 / peak;
        for s in &mut mixed {
            *s *= scale;
        }
    }

    save_wav_16(out_path, &mixed, target_sr).map_err(|e| format!("Failed to save mixed wav: {e}"))?;
    Ok(())
}
