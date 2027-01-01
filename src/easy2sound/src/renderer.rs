use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use sha2::{Digest, Sha256};

use crate::e2s::{
    decode_pitch_string, interp_points, note_name_to_midi, resample_cents, ticks_to_ms, Note,
};
use crate::neural::OnnxNeuralRenderer;
use crate::phones::{
    allocate_phone_frames, is_silence, is_unvoiced, load_phone_durations_from_dir, phone_class,
    split_phoneme,
};

fn parse_vibrato_params(note: &Note) -> (f32, f32, f32, f32, f32, f32, f32) {
    let values: Vec<f32> = note.vibrato.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    if values.len() >= 7 {
        return (
            values[0].clamp(0.0, 100.0), values[1].clamp(0.0, 100.0),
            values[2].clamp(1.0, 15.0), values[3].clamp(0.0, 200.0),
            values[4].clamp(0.0, 100.0), values[5].clamp(0.0, 100.0),
            values[6].clamp(0.0, 100.0),
        );
    }
    if values.len() >= 3 {
        let length = values[0].clamp(0.0, 100.0);
        let period = values[1].clamp(5.0, 500.0);
        return (
            100.0 - length, 100.0, 1000.0 / period, values[2].clamp(0.0, 200.0),
            values.get(3).copied().unwrap_or(15.0).clamp(0.0, 100.0),
            values.get(4).copied().unwrap_or(15.0).clamp(0.0, 100.0),
            values.get(5).copied().unwrap_or(0.0).clamp(0.0, 100.0),
        );
    }
    if let (Ok(start), Ok(end), Ok(raw_hz), Ok(depth)) = (
        note.vib_start.parse::<f32>(), note.vib_end.parse::<f32>(),
        note.vib_hz.parse::<f32>(), note.vib_hard.parse::<f32>(),
    ) {
        let start_pct = (start / note.length.max(1) as f32 * 100.0).clamp(0.0, 100.0);
        let end_pct = (end / note.length.max(1) as f32 * 100.0).clamp(start_pct, 100.0);
        return (start_pct, end_pct, if raw_hz > 0.0 { (raw_hz / 10.0).clamp(1.0, 15.0) } else { 1000.0 / 175.0 }, depth.clamp(0.0, 200.0), 15.0, 15.0, 0.0);
    }
    (100.0, 100.0, 1000.0 / 175.0, 0.0, 15.0, 15.0, 0.0)
}

pub struct Renderer {
    pub neural: OnnxNeuralRenderer,
    pub phone_durations_ms: HashMap<String, f32>,
    pub phone_onset_ratios: HashMap<(String, String), f32>,
    pub cache_dir: Option<PathBuf>,
}

impl Renderer {
    pub fn new<P: AsRef<Path>>(
        singer_dir: P,
        vocoder_path: P,
        cache_enabled: bool,
    ) -> Result<Self, String> {
        let singer_p = singer_dir.as_ref();
        let onnx_dir = if singer_p.join("onnx").join("model_meta.json").exists() {
            singer_p.join("onnx")
        } else if singer_p.join("model_meta.json").exists() {
            singer_p.to_path_buf()
        } else {
            singer_p.join("onnx")
        };

        let neural = OnnxNeuralRenderer::load(&onnx_dir, vocoder_path.as_ref())?;

        let tg_candidates = [
            singer_p.join("TextGrid"),
            singer_p.parent().unwrap_or(singer_p).join("teto_roma").join("TextGrid"),
            PathBuf::from("src").join("teto_roma").join("TextGrid"),
            PathBuf::from("teto_roma").join("TextGrid"),
        ];

        let mut phone_durations = HashMap::new();
        let mut phone_onsets = HashMap::new();
        for cand in &tg_candidates {
            if cand.is_dir() {
                let (durs, onsets) = load_phone_durations_from_dir(cand);
                phone_durations = durs;
                phone_onsets = onsets;
                break;
            }
        }

        let cache_dir = if cache_enabled {
            let p = singer_p.join("phrase_cache");
            let _ = std::fs::create_dir_all(&p);
            Some(p)
        } else {
            None
        };

        Ok(Self {
            neural,
            phone_durations_ms: phone_durations,
            phone_onset_ratios: phone_onsets,
            cache_dir,
        })
    }

    pub fn render_notes(&self, notes: &[Note], bpm: f32) -> Result<Vec<f32>, String> {
        if notes.is_empty() {
            return Ok(Vec::new());
        }

        let sr = self.neural.sample_rate as f32;
        let hop = self.neural.hop_length;
        let frame_ms = (hop as f32 / sr) * 1000.0;

        // Calculate timing
        let mut start_ms_list = Vec::with_capacity(notes.len());
        let mut length_ms_list = Vec::with_capacity(notes.len());
        let mut cur_ms = 0.0f32;

        for note in notes {
            let note_bpm = note.tempo.unwrap_or(bpm);
            let dur_ms = ticks_to_ms(note.length as f32, note_bpm);
            start_ms_list.push(cur_ms);
            length_ms_list.push(dur_ms);
            cur_ms += dur_ms;
        }

        let total_ms = cur_ms;
        let frame_count = ((total_ms / frame_ms).ceil() as usize).max(1);

        let mut midi = vec![0.0f32; frame_count];
        let mut note_gain = vec![1.0f32; frame_count];
        let mut breath_curve = vec![0.0f32; frame_count];
        let mut tension_curve = vec![0.0f32; frame_count];
        let mut gender_curve = vec![0.0f32; frame_count];
        let mut vibrato_curve = vec![0.0f32; frame_count];
        let mut voiced = vec![0.0f32; frame_count];
        let mut phonemes = vec!["<sil>".to_string(); frame_count];
        let mut phone_positions = vec![[0.0f32, 0.0f32]; frame_count];

        let mut vocab_set: HashSet<String> = HashSet::new();
        for k in self.neural.meta.phone_ids.keys() {
            vocab_set.insert(k.clone());
        }

        let mut has_manual_pitch = false;
        let mut previous_vowels: Vec<String> = Vec::new();
        let mut sustain_vowel_index = 0usize;

        for (i, note) in notes.iter().enumerate() {
            let p_raw = if !note.phoneme.is_empty() {
                &note.phoneme
            } else {
                &note.lyric
            };
            let raw_trimmed = p_raw.trim();
            let is_sustain = matches!(raw_trimmed, "-" | "+" | "ー" | "—" | "~" | "～");
            let p_trimmed = if is_sustain {
                let vowel = previous_vowels.get(sustain_vowel_index)
                    .or_else(|| previous_vowels.last())
                    .map(String::as_str).unwrap_or("<sil>");
                sustain_vowel_index = sustain_vowel_index.saturating_add(1);
                vowel
            } else {
                raw_trimmed
            };
            let start_ms = start_ms_list[i];
            let dur_ms = length_ms_list[i];

            let start_frame = ((start_ms / frame_ms).round() as usize).min(frame_count);
            let end_frame = (((start_ms + dur_ms) / frame_ms).round() as usize)
                .max(start_frame + 1)
                .min(frame_count);
            let note_frames = end_frame.saturating_sub(start_frame);
            if note_frames == 0 {
                continue;
            }
            let volume_gain = (note.volume / 100.0).clamp(0.0, 2.0);
            for frame in start_frame..end_frame {
                note_gain[frame] = volume_gain;
                breath_curve[frame] = note.breath.clamp(0.0, 100.0);
                tension_curve[frame] = note.tension.clamp(-100.0, 100.0);
                gender_curve[frame] = note.gender.clamp(-100.0, 100.0);
            }
            let (vib_start_pct, vib_end_pct, vib_frequency_hz, vib_depth, vib_fade_in, vib_fade_out, vib_shift) =
                parse_vibrato_params(note);
            if vib_end_pct > vib_start_pct && vib_frequency_hz > 0.0 && vib_depth > 0.0 {
                let vib_start = start_frame + (note_frames as f32 * vib_start_pct / 100.0).round() as usize;
                let vib_end = (start_frame + (note_frames as f32 * vib_end_pct / 100.0).round() as usize).clamp(vib_start + 1, end_frame);
                let vib_frames = vib_end.saturating_sub(vib_start).max(1);
                let fade_in_frames = (vib_frames as f32 * vib_fade_in / 100.0).round() as usize;
                let fade_out_frames = (vib_frames as f32 * vib_fade_out / 100.0).round() as usize;
                for frame in vib_start..vib_end {
                    let local = frame - vib_start;
                    let mut envelope = 1.0f32;
                    if fade_in_frames > 0 { envelope = envelope.min(local as f32 / fade_in_frames as f32); }
                    let remain = vib_end - 1 - frame;
                    if fade_out_frames > 0 { envelope = envelope.min(remain as f32 / fade_out_frames as f32); }
                    envelope = envelope.clamp(0.0, 1.0);
                    let elapsed_ms = local as f32 * frame_ms;
                    let phase = std::f32::consts::TAU * (elapsed_ms * vib_frequency_hz / 1000.0 + vib_shift / 100.0);
                    vibrato_curve[frame] += vib_depth * envelope * phase.sin();
                }
            }

            if is_silence(p_trimmed) || is_silence(&p_trimmed.to_lowercase()) {
                if !is_sustain { previous_vowels.clear(); sustain_vowel_index = 0; }
                continue;
            }
            let parts = split_phoneme(p_trimmed, &vocab_set);
            let explicitly_separated = p_trimmed.contains(',') || p_trimmed.contains(' ');
            let all_explicit_parts_supported = !explicitly_separated || p_trimmed
                .split(|c| c == ',' || c == ' ')
                .filter(|part| !part.trim().is_empty())
                .all(|part| vocab_set.contains(part) || vocab_set.contains(&part.to_lowercase()));
            if parts.is_empty() || parts.iter().all(|part| is_silence(part)) || !all_explicit_parts_supported {
                // Unknown phones are rendered as silence. Keep the note's timeline and
                // controls intact so a partial phoneme inventory cannot abort a phrase.
                if !is_sustain { previous_vowels.clear(); sustain_vowel_index = 0; }
                continue;
            }
            if !is_sustain {
                previous_vowels = parts.iter()
                    .filter(|part| matches!(phone_class(part), "vowel" | "syllabic_nasal"))
                    .cloned()
                    .collect();
                if previous_vowels.is_empty() {
                    if let Some(vowel) = parts.iter().rev().find_map(|part| {
                        let tail = part.chars().last()?;
                        if matches!(tail, 'a' | 'i' | 'u' | 'e' | 'o' | 'A' | 'I' | 'U' | 'E' | 'O'
                            | 'あ' | 'い' | 'う' | 'え' | 'お' | 'ん') {
                            Some(tail.to_string())
                        } else { None }
                    }) { previous_vowels.push(vowel); }
                }
                sustain_vowel_index = 0;
            }

            // Check manual pitch
            let mut cents = None;
            if !note.pt_x.is_empty() && !note.pt_y.is_empty() {
                let xs: Vec<f32> = note.pt_x.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                let ys: Vec<f32> = note.pt_y.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                if !xs.is_empty() && xs.len() == ys.len() {
                    cents = interp_points(&xs, &ys);
                    has_manual_pitch = true;
                }
            }
            if cents.is_none() && !note.pitch_string.is_empty() {
                cents = decode_pitch_string(&note.pitch_string);
                if cents.is_some() {
                    has_manual_pitch = true;
                }
            }

            let cents_resampled = resample_cents(&cents.unwrap_or_default(), note_frames);
            let base_midi = note.note_num.unwrap_or_else(|| note_name_to_midi(&note.pitch)) as f32;

            for f in 0..note_frames {
                midi[start_frame + f] = base_midi + cents_resampled[f] / 100.0;
                voiced[start_frame + f] = 1.0;
            }

            // Higher UTAU velocity shortens consonant allocation; 100 keeps the trained timing.
            let velocity = note.velocity.clamp(25, 400) as f32;
            let velocity_scaled_durations;
            let duration_map = if (velocity - 100.0).abs() > 0.01 {
                let scale = (100.0 / velocity).clamp(0.25, 4.0);
                velocity_scaled_durations = self.phone_durations_ms.iter()
                    .map(|(phone, ms)| (phone.clone(), ms * scale))
                    .collect::<HashMap<_, _>>();
                &velocity_scaled_durations
            } else {
                &self.phone_durations_ms
            };
            let counts = allocate_phone_frames(
                &parts,
                note_frames,
                duration_map,
                frame_ms,
                Some(&self.phone_onset_ratios),
            );

            let mut cursor = start_frame;
            for (p_idx, part) in parts.iter().enumerate() {
                let count = counts[p_idx];
                let next_cursor = (cursor + count).min(end_frame);
                for f in cursor..next_cursor {
                    phonemes[f] = part.clone();
                    if is_unvoiced(part) {
                        voiced[f] = 0.0;
                    }
                }
                cursor = next_cursor;
            }
            if cursor < end_frame {
                let last_part = parts.last().unwrap();
                for f in cursor..end_frame {
                    phonemes[f] = last_part.clone();
                }
            }
        }

        // Relative positions over contiguous runs of the same phoneme
        let mut run_start = 0;
        while run_start < frame_count {
            let phone = &phonemes[run_start];
            let mut run_end = run_start + 1;
            while run_end < frame_count && &phonemes[run_end] == phone {
                run_end += 1;
            }
            let run_len = run_end - run_start;
            if !is_silence(phone) && run_len > 0 {
                if run_len == 1 {
                    phone_positions[run_start] = [0.0, 1.0];
                } else {
                    for step in 0..run_len {
                        let rel = step as f32 / (run_len - 1) as f32;
                        phone_positions[run_start + step] = [rel, 1.0 - rel];
                    }
                }
            }
            run_start = run_end;
        }

        // Legato portamento pitch smoothing if no manual pitch
        if !has_manual_pitch {
            let mut boundaries = Vec::new();
            for i in 1..frame_count {
                if midi[i] > 0.0 && midi[i - 1] > 0.0 && (midi[i] - midi[i - 1]).abs() > 0.05 {
                    boundaries.push(i);
                }
            }

            let orig_midi = midi.clone();
            for (b_idx, &i) in boundaries.iter().enumerate() {
                let prev_b = if b_idx > 0 { boundaries[b_idx - 1] } else { 0 };
                let next_b = if b_idx + 1 < boundaries.len() {
                    boundaries[b_idx + 1]
                } else {
                    frame_count
                };

                let note1_len = i - prev_b;
                let note2_len = next_b - i;
                let min_note_len = note1_len.min(note2_len);

                let smooth_window = if min_note_len <= 3 {
                    1
                } else {
                    (min_note_len / 2).clamp(2, 5)
                };

                let left = i.saturating_sub(smooth_window);
                let right = (i + smooth_window).min(frame_count - 1);
                let span = right - left;
                if span > 1 {
                    let v_left = orig_midi[left];
                    let v_right = orig_midi[right];
                    for idx in (left + 1)..right {
                        let t = (idx - left) as f32 / span as f32;
                        let blend = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
                        midi[idx] = v_left * (1.0 - blend) + v_right * blend;
                    }
                }
            }
        }

        let predict_pitch = !has_manual_pitch;

        // Phrase segmentation
        let min_gap_frames = 6;
        let mut phrases: Vec<(usize, usize)> = Vec::new();
        let mut idx = 0;
        while idx < frame_count {
            if is_silence(&phonemes[idx]) {
                idx += 1;
                continue;
            }
            let start = idx;
            while idx < frame_count {
                if is_silence(&phonemes[idx]) {
                    let mut gap = 0;
                    while idx + gap < frame_count && is_silence(&phonemes[idx + gap]) {
                        gap += 1;
                    }
                    if idx + gap < frame_count && gap < min_gap_frames {
                        idx += gap;
                        continue;
                    }
                    break;
                }
                idx += 1;
            }
            phrases.push((start, idx));
        }

        let total_samples = frame_count * hop;
        if phrases.is_empty() {
            return Ok(vec![0.0f32; total_samples]);
        }

        let mut out_wav = vec![0.0f32; total_samples];
        let pad_frames = 4;
        let fade_samples = (hop / 2).min(256);

        for (p_start, p_end) in phrases {
            let s = p_start.saturating_sub(pad_frames);
            let e = (p_end + pad_frames).min(frame_count);

            let phrase_midi = &midi[s..e];
            let phrase_phones = &phonemes[s..e];
            let phrase_voiced = &voiced[s..e];
            let phrase_pos = &phone_positions[s..e];

            // Caching
            let mut cache_file: Option<PathBuf> = None;
            let mut cached_wav: Option<Vec<f32>> = None;
            if let Some(ref cdir) = self.cache_dir {
                let mut hasher = Sha256::new();
                hasher.update(b"Easy2Sound_v3_istft");
                hasher.update(self.neural.vocoder_kind.as_bytes());
                hasher.update(&[predict_pitch as u8]);
                hasher.update((self.neural.flow_steps as u32).to_le_bytes());
                hasher.update(self.neural.flow_temperature.to_le_bytes());
                hasher.update(self.neural.flow_t_start.to_le_bytes());
                for &m in phrase_midi {
                    hasher.update((m * 1000.0).round().to_le_bytes());
                }
                for &v in phrase_voiced {
                    hasher.update((v * 100.0).round().to_le_bytes());
                }
                for pos in phrase_pos {
                    hasher.update((pos[0] * 1000.0).round().to_le_bytes());
                }
                for frame in s..e {
                    hasher.update((breath_curve[frame] * 100.0).round().to_le_bytes());
                    hasher.update((tension_curve[frame] * 100.0).round().to_le_bytes());
                    hasher.update((gender_curve[frame] * 100.0).round().to_le_bytes());
                    hasher.update((vibrato_curve[frame] * 100.0).round().to_le_bytes());
                }
                for p in phrase_phones {
                    hasher.update(p.as_bytes());
                    hasher.update(b"|");
                }
                let sig = format!("{:x}", hasher.finalize());
                let cf = cdir.join(format!("{}.raw", &sig[..24]));
                if cf.exists() {
                    if let Ok(mut f) = File::open(&cf) {
                        let mut buf = Vec::new();
                        if f.read_to_end(&mut buf).is_ok() && buf.len() % 4 == 0 {
                            let mut data = Vec::with_capacity(buf.len() / 4);
                            for chunk in buf.chunks_exact(4) {
                                data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                            }
                            if data.iter().any(|sample| sample.abs() > 1e-8) {
                                cached_wav = Some(data);
                            }
                        }
                    }
                }
                cache_file = Some(cf);
            }

            let mut seg_wav = match cached_wav {
                Some(w) => w,
                None => {
                    let w = self.neural.render_phrase(
                        phrase_midi,
                        phrase_phones,
                        phrase_voiced,
                        phrase_pos,
                        predict_pitch,
                        &breath_curve[s..e],
                        &tension_curve[s..e],
                        &gender_curve[s..e],
                        &vibrato_curve[s..e],
                    )?;
                    if let Some(ref cf) = cache_file {
                        if w.iter().any(|sample| sample.abs() > 1e-8) {
                            let mut bytes = Vec::with_capacity(w.len() * 4);
                            for &val in &w {
                                bytes.extend_from_slice(&val.to_le_bytes());
                            }
                            let _ = std::fs::write(cf, bytes);
                        }
                    }
                    w
                }
            };

            let expected_len = (e - s) * hop;
            if seg_wav.len() > expected_len {
                seg_wav.truncate(expected_len);
            } else if seg_wav.len() < expected_len {
                seg_wav.resize(expected_len, 0.0);
            }

            if fade_samples > 0 && seg_wav.len() > fade_samples * 2 {
                for f in 0..fade_samples {
                    let factor = f as f32 / fade_samples as f32;
                    seg_wav[f] *= factor;
                    let last_idx = seg_wav.len() - 1 - f;
                    seg_wav[last_idx] *= factor;
                }
            }

            let dst_start = s * hop;
            let dst_end = (dst_start + seg_wav.len()).min(total_samples);
            let copy_len = dst_end - dst_start;
            for k in 0..copy_len {
                out_wav[dst_start + k] += seg_wav[k];
            }
        }

        // Peak normalize to 0.95
        let mut peak = 0.0f32;
        for &s in &out_wav {
            if s.abs() > peak {
                peak = s.abs();
            }
        }
        if peak > 0.0 {
            let scale = 0.95 / peak;
            for s in &mut out_wav {
                *s *= scale;
            }
        }
        for (sample_idx, sample) in out_wav.iter_mut().enumerate() {
            let frame = (sample_idx / hop).min(frame_count.saturating_sub(1));
            if is_silence(&phonemes[frame]) {
                // Phrase context padding can synthesize a small tail across a
                // silence boundary. Keep explicit `sil` frames truly silent.
                *sample = 0.0;
            } else {
                *sample *= note_gain[frame];
            }
        }

        Ok(out_wav)
    }
}
