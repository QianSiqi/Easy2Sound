use std::collections::HashMap;
use std::path::Path;

use crate::e2s::{E2sProject, Note, midi_to_note_name};

fn interpolate_control_points(points: &[(f32, f32)], tick: f32) -> f32 {
    if points.is_empty() {
        return 0.0;
    }
    if tick <= points[0].0 {
        return points[0].1;
    }
    if tick >= points[points.len() - 1].0 {
        return points[points.len() - 1].1;
    }
    for i in 0..(points.len() - 1) {
        let (t0, c0) = points[i];
        let (t1, c1) = points[i + 1];
        if t0 <= tick && tick <= t1 {
            if (t1 - t0).abs() < 1e-5 {
                return c0;
            }
            let ratio = (tick - t0) / (t1 - t0);
            return c0 + (c1 - c0) * ratio;
        }
    }
    points[points.len() - 1].1
}

pub fn ust_pitch_to_samples(note_map: &HashMap<String, String>, total_ticks: i32) -> Vec<i32> {
    let pbs = note_map.get("PBS").map(|s| s.as_str()).unwrap_or("");
    let pbw = note_map.get("PBW").map(|s| s.as_str()).unwrap_or("");
    let pby = note_map.get("PBY").map(|s| s.as_str()).unwrap_or("");
    let pitch_bend = note_map.get("PitchBend").map(|s| s.as_str()).unwrap_or("");

    if pbs.is_empty() && pbw.is_empty() && pby.is_empty() && pitch_bend.is_empty() {
        return Vec::new();
    }

    if !pitch_bend.is_empty() && pbw.is_empty() {
        return pitch_bend
            .split(',')
            .filter_map(|x| x.trim().parse::<f32>().ok().map(|v| v.round() as i32))
            .collect();
    }

    let mut start_cents = 0.0f32;
    let mut start_ticks = 0.0f32;
    if !pbs.is_empty() {
        let parts: Vec<&str> = pbs.split(';').collect();
        start_cents = parts[0].trim().parse().unwrap_or(0.0);
        if parts.len() > 1 {
            start_ticks = parts[1].trim().parse().unwrap_or(0.0);
        }
    }

    let widths: Vec<f32> = pbw.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let heights: Vec<f32> = pby.split(',').filter_map(|x| x.trim().parse().ok()).collect();

    let n = widths.len().max(heights.len());
    let mut control_points = vec![(start_ticks, start_cents)];
    let mut tick_cursor = start_ticks;

    for i in 0..n {
        let w = widths.get(i).copied().unwrap_or(0.0);
        let h = heights.get(i).copied().unwrap_or(0.0);
        tick_cursor += w;
        control_points.push((tick_cursor, h));
    }

    let ticks_per_sample = 5usize;
    let total_samples = ((total_ticks as usize) / ticks_per_sample).max(1);
    let mut samples = Vec::with_capacity(total_samples + 1);

    for s in 0..=total_samples {
        let tick = (s * ticks_per_sample) as f32;
        let cents = interpolate_control_points(&control_points, tick);
        samples.push(cents.round() as i32);
    }

    samples
}

pub fn parse_ust_to_e2s<P: AsRef<Path>>(ust_path: P) -> std::io::Result<E2sProject> {
    let raw_bytes = std::fs::read(ust_path)?;
    // Try UTF-8 first, fallback to Shift-JIS
    let text = match String::from_utf8(raw_bytes.clone()) {
        Ok(s) => s,
        Err(_) => {
            let (decoded, _, _) = encoding_rs::SHIFT_JIS.decode(&raw_bytes);
            decoded.into_owned()
        }
    };

    let mut settings = HashMap::new();
    let mut notes_raw: Vec<HashMap<String, String>> = Vec::new();
    let mut current_note: Option<HashMap<String, String>> = None;
    let mut in_setting = false;

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let sec = line[1..line.len() - 1].trim_start_matches('#');
            if sec == "SETTING" {
                in_setting = true;
            } else if sec.chars().all(|c| c.is_ascii_digit()) {
                in_setting = false;
                if let Some(n) = current_note.take() {
                    notes_raw.push(n);
                }
                current_note = Some(HashMap::new());
            } else {
                in_setting = false;
                if let Some(n) = current_note.take() {
                    notes_raw.push(n);
                }
            }
            continue;
        }

        if let Some((k, v)) = line.split_once('=') {
            let k = k.trim();
            let v = v.trim();
            if in_setting {
                settings.insert(k.to_string(), v.to_string());
            } else if let Some(ref mut n) = current_note {
                n.insert(k.to_string(), v.to_string());
            }
        }
    }
    if let Some(n) = current_note.take() {
        notes_raw.push(n);
    }

    let tempo_f32 = settings
        .get("Tempo")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(120.0);
    let singer_str = settings
        .get("VoiceDir")
        .map(|v| v.replace("%VOICE%", "").trim().trim_end_matches('\\').to_string())
        .unwrap_or_else(|| "teto_roma".to_string());

    let mut project = E2sProject {
        resampler: "ai_default".to_string(),
        wavtool: format!("wavtool{}", std::env::consts::EXE_SUFFIX),
        singer: if singer_str.is_empty() { "teto_roma".to_string() } else { singer_str },
        phonemer: String::new(),
        tempo: tempo_f32,
        notes: Vec::new(),
        tracks: Vec::new(),
    };

    for n_map in notes_raw {
        let mut note = Note::default();
        let lyric_raw = n_map.get("Lyric").map(|s| s.as_str()).unwrap_or("");
        let lyric_clean = match lyric_raw.to_uppercase().as_str() {
            "R" | "PAU" | "SIL" | "REST" => "sil".to_string(),
            _ => lyric_raw.to_string(),
        };
        note.lyric = lyric_clean.clone();
        note.phoneme = lyric_clean;

        let note_num: i32 = n_map.get("NoteNum").and_then(|v| v.parse().ok()).unwrap_or(60);
        note.note_num = Some(note_num);
        note.pitch = midi_to_note_name(note_num);

        let length: i32 = n_map.get("Length").and_then(|v| v.parse().ok()).unwrap_or(480);
        note.length = length;

        if let Some(tempo_val) = n_map.get("Tempo").and_then(|v| v.parse::<f32>().ok()) {
            note.tempo = Some(tempo_val);
        }

        note.velocity = n_map.get("Velocity").and_then(|v| v.parse().ok()).unwrap_or(100);
        note.flags = n_map.get("Flags").cloned().unwrap_or_default();
        note.volume = n_map.get("Intensity").and_then(|v| v.parse().ok()).unwrap_or(100.0);
        note.modulation = n_map.get("Modulation").and_then(|v| v.parse().ok()).unwrap_or(0.0);

        if let Some(vbr) = n_map.get("VBR") {
            let vbr_parts: Vec<&str> = vbr.split(',').collect();
            if vbr_parts.len() >= 4 {
                if let (Ok(p0), Ok(p1), Ok(p2), Ok(p3)) = (
                    vbr_parts[0].trim().parse::<f32>(),
                    vbr_parts[1].trim().parse::<f32>(),
                    vbr_parts[2].trim().parse::<f32>(),
                    vbr_parts[3].trim().parse::<f32>(),
                ) {
                    note.vib_start = ((p0 / 100.0) * length as f32).round().to_string();
                    note.vib_end = ((p1 / 100.0) * length as f32).round().to_string();
                    note.vib_hard = p2.round().to_string();
                    note.vib_hz = p3.round().to_string();
                    let start_pct = p0.clamp(0.0, 100.0);
                    let end_pct = p1.clamp(start_pct, 100.0);
                    let frequency_hz = (p3 / 10.0).clamp(1.0, 15.0);
                    note.vibrato = format!("{start_pct:.2},{end_pct:.2},{frequency_hz:.3},{p2:.2},15,15,0");
                }
            }
        }

        let pitch_samples = ust_pitch_to_samples(&n_map, length);
        if !pitch_samples.is_empty() {
            let ticks_per_sample = 5;
            let step = 48;
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            let mut tick = 0;
            while tick <= length {
                let sample_idx = (tick / ticks_per_sample).min((pitch_samples.len() - 1) as i32) as usize;
                xs.push(tick.to_string());
                ys.push(pitch_samples[sample_idx].to_string());
                tick += step;
            }
            if let Some(last) = xs.last() {
                if last != &length.to_string() {
                    let sample_idx = (length / ticks_per_sample).min((pitch_samples.len() - 1) as i32) as usize;
                    xs.push(length.to_string());
                    ys.push(pitch_samples[sample_idx].to_string());
                }
            }
            note.pt_x = xs.join(",");
            note.pt_y = ys.join(",");
        }

        project.notes.push(note);
    }

    Ok(project)
}
