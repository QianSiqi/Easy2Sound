// Standard MIDI File (SMF Format 0 & 1) importer — pure Rust, zero external crate dependencies.
// Supports running status, multi-track, tempo/time-sig meta events, Shift-JIS/UTF-8 track names & lyrics.
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::project::{Note, Project, Track, TRACK_PALETTE};
use crate::voicebank::decode_text_bytes;

fn read_u16_be(data: &[u8], pos: &mut usize) -> Result<u16, String> {
    if *pos + 2 > data.len() {
        return Err("MIDI file truncated (u16)".into());
    }
    let v = u16::from_be_bytes([data[*pos], data[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32_be(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > data.len() {
        return Err("MIDI file truncated (u32)".into());
    }
    let v = u32::from_be_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_vlq(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    for _ in 0..4 {
        if *pos >= data.len() {
            return Err("MIDI file truncated (VLQ)".into());
        }
        let b = data[*pos];
        *pos += 1;
        val = (val << 7) | (b & 0x7F) as u32;
        if b & 0x80 == 0 {
            return Ok(val);
        }
    }
    Err("Invalid MIDI variable-length quantity".into())
}

fn read_bytes<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], String> {
    let end = pos
        .checked_add(len)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| "MIDI file truncated (chunk bytes)".to_string())?;
    let slice = &data[*pos..end];
    *pos = end;
    Ok(slice)
}

struct RawNote {
    start_tick: u64,
    end_tick: u64,
    tone: i32,
}

pub fn import_midi(path: &Path) -> Result<Project, String> {
    let data = std::fs::read(path).map_err(|e| format!("读取 MIDI 失败: {e}"))?;
    let mut pos = 0usize;

    let id = read_bytes(&data, &mut pos, 4)?;
    if id != b"MThd" {
        return Err("不是有效的标准 MIDI 文件（缺少 MThd 头）".into());
    }
    let header_len = read_u32_be(&data, &mut pos)? as usize;
    if header_len < 6 {
        return Err("无效的 MIDI 文件头长度".into());
    }
    let _format = read_u16_be(&data, &mut pos)?;
    let n_tracks = read_u16_be(&data, &mut pos)? as usize;
    let division = read_u16_be(&data, &mut pos)?;
    if header_len > 6 {
        let _ = read_bytes(&data, &mut pos, header_len - 6)?;
    }
    if division & 0x8000 != 0 {
        return Err("暂不支持 SMPTE 时间码格式的 MIDI 文件".into());
    }
    let ppq = (division as i64).max(1);
    let target_res = 480i64;
    let scale_tick = |t: u64| -> i64 { ((t as f64 * target_res as f64 / ppq as f64).round() as i64).max(0) };

    let mut bpm: Option<f32> = None;
    let mut beats_per_bar = 4u32;
    let mut beat_unit = 4u32;
    let mut tracks: Vec<Track> = Vec::new();
    let mut next_note_id = 1u64;

    for t_idx in 0..n_tracks {
        if pos + 8 > data.len() {
            break;
        }
        let chunk_id = read_bytes(&data, &mut pos, 4)?;
        let chunk_len = read_u32_be(&data, &mut pos)? as usize;
        let chunk_end = pos.saturating_add(chunk_len).min(data.len());
        if chunk_id != b"MTrk" {
            pos = chunk_end;
            continue;
        }

        let mut tick = 0u64;
        let mut running_status: Option<u8> = None;
        let mut track_name: Option<String> = None;
        let mut active: HashMap<(u8, u8), Vec<u64>> = HashMap::new();
        let mut raw_notes: Vec<RawNote> = Vec::new();
        let mut lyrics: Vec<(u64, String)> = Vec::new();
        let mut texts: Vec<(u64, String)> = Vec::new();

        while pos < chunk_end {
            let Ok(delta) = read_vlq(&data[..chunk_end], &mut pos) else {
                break;
            };
            tick = tick.saturating_add(delta as u64);
            if pos >= chunk_end {
                break;
            }

            let next_b = data[pos];
            let status = if next_b & 0x80 != 0 {
                pos += 1;
                if next_b < 0xF0 {
                    running_status = Some(next_b);
                } else {
                    running_status = None;
                }
                next_b
            } else if let Some(rs) = running_status {
                rs
            } else {
                break;
            };

            match status {
                0xFF => {
                    if pos >= chunk_end {
                        break;
                    }
                    let meta_type = data[pos];
                    pos += 1;
                    let Ok(mlen) = read_vlq(&data[..chunk_end], &mut pos) else {
                        break;
                    };
                    let Ok(payload) = read_bytes(&data[..chunk_end], &mut pos, mlen as usize) else {
                        break;
                    };
                    match meta_type {
                        0x03 if track_name.is_none() => {
                            let s = decode_text_bytes(payload).trim().to_string();
                            if !s.is_empty() {
                                track_name = Some(s);
                            }
                        }
                        0x05 => {
                            let s = decode_text_bytes(payload).trim().to_string();
                            if !s.is_empty() {
                                lyrics.push((tick, s));
                            }
                        }
                        0x01 => {
                            let s = decode_text_bytes(payload).trim().to_string();
                            if !s.is_empty() && !s.starts_with('@') && s.chars().count() <= 12 {
                                texts.push((tick, s));
                            }
                        }
                        0x51 if bpm.is_none() && payload.len() >= 3 => {
                            let mpqn = ((payload[0] as u32) << 16)
                                | ((payload[1] as u32) << 8)
                                | (payload[2] as u32);
                            if mpqn > 0 {
                                bpm = Some((60_000_000.0 / mpqn as f32).clamp(20.0, 400.0));
                            }
                        }
                        0x58 if payload.len() >= 2 && tick == 0 => {
                            beats_per_bar = (payload[0] as u32).clamp(1, 32);
                            beat_unit = (1u32 << payload[1].min(5)).clamp(1, 32);
                        }
                        0x2F => {
                            break;
                        }
                        _ => {}
                    }
                }
                0xF0 | 0xF7 => {
                    let Ok(slen) = read_vlq(&data[..chunk_end], &mut pos) else {
                        break;
                    };
                    if read_bytes(&data[..chunk_end], &mut pos, slen as usize).is_err() {
                        break;
                    }
                }
                0x80..=0xEF => {
                    let msg_type = status & 0xF0;
                    let ch = status & 0x0F;
                    let data_len = if matches!(msg_type, 0xC0 | 0xD0) { 1 } else { 2 };
                    let Ok(bytes) = read_bytes(&data[..chunk_end], &mut pos, data_len) else {
                        break;
                    };
                    match msg_type {
                        0x90 if bytes[1] > 0 => {
                            active.entry((ch, bytes[0])).or_default().push(tick);
                        }
                        0x80 | 0x90 => {
                            if let Some(stack) = active.get_mut(&(ch, bytes[0])) {
                                if let Some(start_tick) = stack.pop() {
                                    if tick > start_tick {
                                        raw_notes.push(RawNote {
                                            start_tick,
                                            end_tick: tick,
                                            tone: (bytes[0] as i32).clamp(24, 108),
                                        });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        pos = chunk_end;
        if raw_notes.is_empty() {
            continue;
        }
        raw_notes.sort_by_key(|n| (n.start_tick, n.tone));

        // Attach lyrics (prefer Meta 0x05, fallback to short Meta 0x01 text events)
        let lyric_src = if !lyrics.is_empty() { &lyrics } else { &texts };
        let tol = ((ppq as f64) * 0.08).round().max(12.0) as u64;
        let mut l_cursor = 0usize;
        let mut notes = Vec::with_capacity(raw_notes.len());
        for rn in raw_notes {
            while l_cursor < lyric_src.len() && lyric_src[l_cursor].0 + tol < rn.start_tick {
                l_cursor += 1;
            }
            let mut matched_lyric: Option<String> = None;
            let k = l_cursor;
            if k < lyric_src.len() && lyric_src[k].0 <= rn.start_tick + tol {
                matched_lyric = Some(lyric_src[k].1.clone());
                l_cursor = k + 1;
            }
            let lyric = matched_lyric.unwrap_or_else(|| "あ".into());
            let pos_tick = scale_tick(rn.start_tick);
            let dur_tick = scale_tick(rn.end_tick.saturating_sub(rn.start_tick)).max(15);
            notes.push(Note::new_default(next_note_id, pos_tick, dur_tick, rn.tone, lyric));
            next_note_id = next_note_id.saturating_add(1);
        }

        let color_idx = tracks.len() % TRACK_PALETTE.len();
        tracks.push(Track {
            name: track_name.unwrap_or_else(|| format!("MIDI {}", t_idx + 1)),
            singer_name: String::new(),
            phonemer_path: String::new(),
            color_override: String::new(),
            volume_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            color_idx,
            flags: String::new(),
            notes,
            pitch_curve: BTreeMap::new(),
            dyn_curve: BTreeMap::new(),
            bre_curve: BTreeMap::new(),
            ten_curve: BTreeMap::new(),
            gen_curve: BTreeMap::new(),
            segment_cuts: Vec::new(),
        });
    }

    if tracks.is_empty() {
        return Err("MIDI 文件中未找到任何音符轨道".into());
    }

    let proj_name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Imported MIDI".into());

    Ok(Project {
        name: proj_name,
        bpm: bpm.unwrap_or(120.0),
        tempo_map: Vec::new(),
        beats_per_bar,
        beat_unit,
        resolution: target_res,
        tracks,
        audio_tracks: Vec::new(),
        active_track: 0,
        next_note_id,
    })
}
