use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Note {
    pub pitch: String,
    pub note_num: Option<i32>,
    pub length: i32,
    pub tempo: Option<f32>,
    pub lyric: String,
    pub phoneme: String,
    pub pt_x: String,
    pub pt_y: String,
    pub pitch_string: String,
    pub vib_start: String,
    pub vib_end: String,
    pub vib_hz: String,
    pub vib_hard: String,
    pub velocity: i32,
    pub flags: String, // legacy input only; writer emits individual expressions instead
    pub volume: f32, // DYN / note volume
    pub breath: f32, // BRE / UTAU B flag
    pub tension: f32, // TEN / moresampler Mt flag
    pub gender: f32, // GEN / UTAU g flag
    pub vibrato: String, // VIB v2: start%, end%, frequency_hz, depth_cents, fade_in%, fade_out%, shift%
    pub modulation: f32,
    pub extra: HashMap<String, String>,
}

impl Default for Note {
    fn default() -> Self {
        Self {
            pitch: "C4".to_string(),
            note_num: None,
            length: 480,
            tempo: None,
            lyric: String::new(),
            phoneme: String::new(),
            pt_x: String::new(),
            pt_y: String::new(),
            pitch_string: String::new(),
            vib_start: String::new(),
            vib_end: String::new(),
            vib_hz: String::new(),
            vib_hard: String::new(),
            velocity: 100,
            flags: String::new(),
            volume: 100.0,
            breath: 0.0,
            tension: 0.0,
            gender: 0.0,
            vibrato: String::new(),
            modulation: 0.0,
            extra: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct E2sProject {
    pub resampler: String,
    pub wavtool: String,
    pub singer: String,
    pub phonemer: String,
    pub tempo: f32,
    pub notes: Vec<Note>,
    pub tracks: Vec<E2sTrack>,
}

#[derive(Debug, Clone)]
pub struct E2sTrack {
    pub name: String,
    pub singer: String,
    pub phonemer: String,
    pub file: Option<std::path::PathBuf>,
    pub volume: f32,
    pub pan: f32,
    pub offset_ms: f32,
    pub mute: bool,
    pub solo: bool,
    pub segment_cuts: Vec<i64>,
    pub notes: Vec<Note>,
}

impl Default for E2sTrack {
    fn default() -> Self {
        Self {
            name: String::new(),
            singer: String::new(),
            phonemer: String::new(),
            file: None,
            volume: 1.0,
            pan: 0.0,
            offset_ms: 0.0,
            mute: false,
            solo: false,
            segment_cuts: Vec::new(),
            notes: Vec::new(),
        }
    }
}

impl Default for E2sProject {
    fn default() -> Self {
        Self {
            resampler: "ai_default".to_string(),
            wavtool: String::new(),
            singer: "teto_roma".to_string(),
            phonemer: String::new(),
            tempo: 120.0,
            notes: Vec::new(),
            tracks: Vec::new(),
        }
    }
}

pub fn ticks_to_ms(ticks: f32, bpm: f32) -> f32 {
    if bpm <= 0.0 {
        return 0.0;
    }
    125.0 * ticks / bpm
}

const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

pub fn note_name_to_midi(name: &str) -> i32 {
    let s = name.trim();
    if s.is_empty() {
        return 60;
    }
    let mut chars = s.chars().peekable();
    let base_char = match chars.next() {
        Some(c) => c.to_ascii_uppercase(),
        None => return 60,
    };
    let base = match base_char {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return 60,
    };
    let mut semitone_offset = 0;
    while let Some(&c) = chars.peek() {
        if c == '#' {
            semitone_offset += 1;
            chars.next();
        } else if c == 'b' || c == 'B' {
            semitone_offset -= 1;
            chars.next();
        } else {
            break;
        }
    }
    let oct_str: String = chars.collect();
    let octave: i32 = oct_str.parse().unwrap_or(4);
    let midi = base + semitone_offset + (octave + 1) * 12;
    midi.clamp(0, 127)
}

pub fn midi_to_note_name(midi: i32) -> String {
    let clamped = midi.clamp(0, 127);
    let octave = (clamped / 12) - 1;
    let note = NOTE_NAMES[(clamped % 12) as usize];
    format!("{}{}", note, octave)
}

pub fn to_uint6(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a' + 26) as u32),
        b'0'..=b'9' => Some((c - b'0' + 52) as u32),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub fn to_int12(b64: &[u8]) -> Option<i32> {
    if b64.len() < 2 {
        return None;
    }
    let u1 = to_uint6(b64[0])?;
    let u2 = to_uint6(b64[1])?;
    let uint12 = (u1 << 6) | u2;
    if ((uint12 >> 11) & 1) == 1 {
        Some((uint12 as i32) - 4096)
    } else {
        Some(uint12 as i32)
    }
}

pub fn from_int12(mut val: i32) -> String {
    if val < 0 {
        val += 4096;
    }
    let hi = ((val >> 6) & 0x3F) as usize;
    let lo = (val & 0x3F) as usize;
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(2);
    s.push(TABLE[hi] as char);
    s.push(TABLE[lo] as char);
    s
}

pub fn decode_pitch_string(pitch_string: &str) -> Option<Vec<f32>> {
    let s = pitch_string.trim();
    if s.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 >= bytes.len() {
            break;
        }
        let val = match to_int12(&bytes[i..i + 2]) {
            Some(v) => v as f32,
            None => break,
        };
        i += 2;
        let mut rep = 1;
        if i < bytes.len() && bytes[i] == b'#' {
            if let Some(close_pos) = bytes[i + 1..].iter().position(|&b| b == b'#') {
                let close = i + 1 + close_pos;
                if let Ok(num_str) = std::str::from_utf8(&bytes[i + 1..close]) {
                    if let Ok(count) = num_str.parse::<usize>() {
                        rep = count + 1;
                    }
                }
                i = close + 1;
            }
        }
        for _ in 0..rep.max(1) {
            out.push(val);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

pub fn encode_pitch_curve(cents: &[i32]) -> String {
    if cents.is_empty() {
        return "AA".to_string();
    }
    let mut parts = String::new();
    let mut i = 0;
    while i < cents.len() {
        let val = cents[i];
        let mut run_len = 1;
        while i + run_len < cents.len() && cents[i + run_len] == val {
            run_len += 1;
        }
        let encoded = from_int12(val);
        if run_len >= 2 {
            parts.push_str(&format!("{}#{}#", encoded, run_len - 1));
        } else {
            parts.push_str(&encoded);
        }
        i += run_len;
    }
    parts
}

pub fn interp_points(xs: &[f32], ys: &[f32]) -> Option<Vec<f32>> {
    if xs.is_empty() || xs.len() != ys.len() {
        return None;
    }
    if xs.len() == 1 {
        return Some(vec![ys[0]]);
    }
    let last_x = xs[xs.len() - 1];
    let seg_len = if last_x > 0.0 { (last_x as usize).max(2) } else { 2 };
    let mut ys_out = Vec::with_capacity(seg_len);

    for i in 0..seg_len {
        let t = i as f32 * last_x / (seg_len - 1) as f32;
        if t <= xs[0] {
            ys_out.push(ys[0]);
            continue;
        }
        if t >= last_x {
            ys_out.push(ys[ys.len() - 1]);
            continue;
        }
        for j in 0..(xs.len() - 1) {
            if xs[j] <= t && t <= xs[j + 1] {
                let dx = xs[j + 1] - xs[j];
                if dx > 0.0 {
                    let r = (t - xs[j]) / dx;
                    ys_out.push(ys[j] + r * (ys[j + 1] - ys[j]));
                } else {
                    ys_out.push(ys[j]);
                }
                break;
            }
        }
    }
    Some(ys_out)
}

pub fn resample_cents(curve: &[f32], n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if curve.is_empty() {
        return vec![0.0; n];
    }
    if curve.len() == 1 || n == 1 {
        return vec![curve[0]; n];
    }
    let mut out = Vec::with_capacity(n);
    let m = curve.len() - 1;
    for i in 0..n {
        let t = i as f32 * m as f32 / (n - 1) as f32;
        if t <= 0.0 {
            out.push(curve[0]);
        } else if t >= m as f32 {
            out.push(curve[m]);
        } else {
            let left = t.floor() as usize;
            let right = (left + 1).min(m);
            let r = t - left as f32;
            out.push(curve[left] * (1.0 - r) + curve[right] * r);
        }
    }
    out
}

pub fn generate_pitch_string(
    length_ticks: i32,
    tempo: f32,
    pt_x: &str,
    pt_y: &str,
    vib_start: &str,
    vib_end: &str,
    vib_hz: &str,
    vib_hard: &str,
) -> String {
    let n_points = (length_ticks / 5).max(2) as usize;
    let mut cents = vec![0i32; n_points];

    if !pt_x.is_empty() && !pt_y.is_empty() {
        let xs: Vec<f32> = pt_x.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let ys: Vec<f32> = pt_y.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        if !xs.is_empty() && xs.len() == ys.len() {
            for i in 0..n_points {
                let t = (i * 5) as f32;
                if t <= xs[0] {
                    cents[i] = ys[0].round() as i32;
                } else if t >= xs[xs.len() - 1] {
                    cents[i] = ys[ys.len() - 1].round() as i32;
                } else {
                    for j in 0..(xs.len() - 1) {
                        if xs[j] <= t && t <= xs[j + 1] {
                            let dx = xs[j + 1] - xs[j];
                            if dx > 0.0 {
                                let r = (t - xs[j]) / dx;
                                cents[i] = (ys[j] + r * (ys[j + 1] - ys[j])).round() as i32;
                            } else {
                                cents[i] = ys[j].round() as i32;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    if !vib_start.is_empty() && !vib_end.is_empty() && !vib_hz.is_empty() && !vib_hard.is_empty() {
        if let (Ok(v_start), Ok(v_end), Ok(raw_hz), Ok(v_depth)) = (
            vib_start.parse::<i32>(),
            vib_end.parse::<i32>(),
            vib_hz.parse::<f32>(),
            vib_hard.parse::<f32>(),
        ) {
            let v_hz = raw_hz / 10.0;
            if v_hz > 0.0 && v_depth > 0.0 && v_end > v_start && tempo > 0.0 {
                let period_ticks = (tempo * 480.0) / (60.0 * v_hz);
                for i in 0..n_points {
                    let t = (i * 5) as i32;
                    if t >= v_start && t <= v_end {
                        let phase = 2.0 * std::f32::consts::PI * (t - v_start) as f32 / period_ticks;
                        let vib_val = v_depth * phase.sin();
                        cents[i] += vib_val.round() as i32;
                    }
                }
            }
        }
    }

    for c in &mut cents {
        *c = (*c).clamp(-2048, 2047);
    }
    encode_pitch_curve(&cents)
}

fn legacy_flag_value(flags: &str, keys: &[&str]) -> Option<f32> {
    for key in keys {
        let mut from = 0usize;
        while let Some(rel) = flags[from..].find(key) {
            let start = from + rel + key.len();
            let tail = &flags[start..];
            let len = tail.char_indices().take_while(|(i, c)| {
                c.is_ascii_digit() || *c == '.' || ((*i == 0) && (*c == '+' || *c == '-'))
            }).map(|(i, c)| i + c.len_utf8()).last().unwrap_or(0);
            if len > 0 {
                if let Ok(value) = tail[..len].parse::<f32>() { return Some(value); }
            }
            from = start;
            if from >= flags.len() { break; }
        }
    }
    None
}

fn signed_curve(values: &str) -> String {
    values.split(',').map(|item| match item.trim().parse::<f32>() {
        Ok(value) if value >= 0.0 => format!("+{}", value),
        Ok(value) => value.to_string(),
        Err(_) => item.trim().to_string(),
    }).collect::<Vec<_>>().join(",")
}

pub fn parse_e2s_file<P: AsRef<Path>>(path: P) -> std::io::Result<E2sProject> {
    let file = File::open(path.as_ref())?;
    let reader = BufReader::new(file);
    let mut project = E2sProject::default();
    let mut current_map: Option<HashMap<String, String>> = None;
    let mut current_track_meta: Option<HashMap<String, String>> = None;
    let mut current_track_notes = Vec::new();
    let mut track_blocks: Vec<(HashMap<String, String>, Vec<HashMap<String, String>>)> = Vec::new();
    let mut legacy_note_maps = Vec::new();
    let parent = path.as_ref().parent().unwrap_or(Path::new("."));

    for line_result in reader.lines() {
        let mut line = line_result?;
        if line.starts_with('\u{feff}') {
            line.remove(0);
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        if line.ends_with(':') {
            if let Some(m) = current_map.take() {
                if current_track_meta.is_some() {
                    current_track_notes.push(m);
                } else {
                    legacy_note_maps.push(m);
                }
            }
            if line.to_ascii_lowercase().starts_with("[track") {
                if let Some(meta) = current_track_meta.take() {
                    track_blocks.push((meta, std::mem::take(&mut current_track_notes)));
                }
                current_track_meta = Some(HashMap::new());
            } else {
                current_map = Some(HashMap::new());
            }
            continue;
        }

        if let Some((k, v)) = line.split_once('=') {
            if let Some(ref mut m) = current_map {
                m.insert(k.trim().to_string(), v.trim().to_string());
            } else if let Some(ref mut meta) = current_track_meta {
                meta.insert(k.trim().to_string(), v.trim().to_string());
            } else {
                let value = v.trim();
                match k.trim() {
                    "resampler" => project.resampler = value.to_string(),
                    "wavtool" => project.wavtool = value.to_string(),
                    "singer" => project.singer = value.to_string(),
                    "phonemer" => project.phonemer = value.to_string(),
                    "tempo" => project.tempo = value.parse().unwrap_or(project.tempo),
                    _ => {}
                }
            }
        }
    }
    if let Some(m) = current_map.take() {
        if current_track_meta.is_some() {
            current_track_notes.push(m);
        } else {
            legacy_note_maps.push(m);
        }
    }
    if let Some(meta) = current_track_meta.take() {
        track_blocks.push((meta, current_track_notes));
    }

    for (meta, note_maps) in track_blocks {
        let mut track = E2sTrack::default();
        track.name = meta.get("name").cloned().unwrap_or_default();
        track.singer = meta.get("singer").cloned().unwrap_or_else(|| project.singer.clone());
        track.phonemer = meta.get("phonemer").cloned().unwrap_or_default();
        track.volume = meta.get("volume").and_then(|v| v.parse().ok()).unwrap_or(1.0);
        track.pan = meta.get("pan").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0).clamp(-1.0, 1.0);
        track.offset_ms = meta.get("offset_ms").and_then(|v| v.parse().ok()).unwrap_or(0.0);
        track.mute = meta.get("mute").is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
        track.solo = meta.get("solo").is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
        track.segment_cuts = meta.get("segment_cuts")
            .map(|v| v.split(',').filter_map(|item| item.trim().parse().ok()).collect())
            .unwrap_or_default();
        if let Some(file) = meta.get("file") {
            let path = std::path::PathBuf::from(file);
            track.file = Some(if path.is_absolute() { path } else { parent.join(path) });
        }
        track.notes = note_maps.into_iter().map(parse_note_map).collect();
        project.tracks.push(track);
    }
    project.notes = if project.tracks.is_empty() {
        legacy_note_maps.into_iter().map(parse_note_map).collect()
    } else {
        project.tracks.iter().find(|track| track.file.is_none())
            .map(|track| track.notes.clone()).unwrap_or_default()
    };

    Ok(project)
}

fn parse_note_map(m: HashMap<String, String>) -> Note {
    let mut note = Note::default();
    if let Some(v) = m.get("pitch") { note.pitch = v.clone(); }
    if let Some(v) = m.get("NoteNum").or_else(|| m.get("note_num")) { note.note_num = v.parse().ok(); }
    if let Some(v) = m.get("length") { note.length = v.parse().unwrap_or(480); }
    if let Some(v) = m.get("tempo") { note.tempo = v.parse().ok(); }
    if let Some(v) = m.get("lyric") { note.lyric = v.clone(); }
    if let Some(v) = m.get("phoneme") { note.phoneme = v.clone(); }
    if note.phoneme.is_empty() { note.phoneme = note.lyric.clone(); }
    if let Some(v) = m.get("pt_x") { note.pt_x = v.clone(); }
    if let Some(v) = m.get("pt_y") { note.pt_y = v.clone(); }
    if let Some(v) = m.get("pitch_string") { note.pitch_string = v.clone(); }
    if let Some(v) = m.get("vib_start") { note.vib_start = v.clone(); }
    if let Some(v) = m.get("vib_end") { note.vib_end = v.clone(); }
    if let Some(v) = m.get("vib_hz") { note.vib_hz = v.clone(); }
    if let Some(v) = m.get("vib_hard") { note.vib_hard = v.clone(); }
    if let Some(v) = m.get("VEL").or_else(|| m.get("velocity")) { note.velocity = v.parse().unwrap_or(100); }
    if let Some(v) = m.get("flags") { note.flags = v.clone(); }
    if let Some(v) = m.get("DYN").or_else(|| m.get("volume")) { note.volume = v.parse().unwrap_or(100.0); }
    note.breath = m.get("BRE").or_else(|| m.get("breath"))
        .and_then(|v| v.parse().ok()).or_else(|| legacy_flag_value(&note.flags, &["B", "b"]))
        .unwrap_or(0.0).clamp(0.0, 100.0);
    note.tension = m.get("TEN").or_else(|| m.get("tension"))
        .and_then(|v| v.parse().ok()).or_else(|| legacy_flag_value(&note.flags, &["Mt"]))
        .unwrap_or(0.0).clamp(-100.0, 100.0);
    note.gender = m.get("GEN").or_else(|| m.get("gender"))
        .and_then(|v| v.parse().ok()).or_else(|| legacy_flag_value(&note.flags, &["g"]))
        .unwrap_or(0.0).clamp(-100.0, 100.0);
    if let Some(v) = m.get("VIB").or_else(|| m.get("VBR")).or_else(|| m.get("vibrato")) {
        note.vibrato = v.clone();
    }
    if let Some(v) = m.get("modulation") { note.modulation = v.parse().unwrap_or(0.0); }
    note.extra = m;
    note
}

pub fn write_e2s_file<P: AsRef<Path>>(path: P, project: &E2sProject) -> std::io::Result<()> {
    let mut file = File::create(path)?;
    writeln!(file, "resampler={}", project.resampler)?;
    writeln!(file, "wavtool={}", project.wavtool)?;
    writeln!(file, "singer={}", project.singer)?;
    if !project.phonemer.is_empty() {
        writeln!(file, "phonemer={}", project.phonemer)?;
    }
    writeln!(file, "tempo={}", project.tempo)?;

    if !project.tracks.is_empty() {
        for (track_idx, track) in project.tracks.iter().enumerate() {
            writeln!(file, "\n[track:{track_idx:04}]:")?;
            writeln!(file, "name={}", track.name)?;
            writeln!(file, "volume={:.6}", track.volume)?;
            writeln!(file, "pan={:+.4}", track.pan.clamp(-1.0, 1.0))?;
            writeln!(file, "mute={}", track.mute)?;
            writeln!(file, "solo={}", track.solo)?;
            if !track.segment_cuts.is_empty() {
                let cuts = track.segment_cuts.iter().map(i64::to_string).collect::<Vec<_>>().join(",");
                writeln!(file, "segment_cuts={cuts}")?;
            }
            if let Some(audio_file) = &track.file {
                writeln!(file, "type=audio")?;
                writeln!(file, "file={}", audio_file.display())?;
                writeln!(file, "offset_ms={:.3}", track.offset_ms)?;
                continue;
            }
            writeln!(file, "type=voice")?;
            writeln!(file, "singer={}", if track.singer.is_empty() { &project.singer } else { &track.singer })?;
            if !track.phonemer.trim().is_empty() { writeln!(file, "phonemer={}", track.phonemer)?; }
            for (note_idx, note) in track.notes.iter().enumerate() {
                write_note(&mut file, note_idx, note)?;
            }
        }
        return Ok(());
    }

    for (i, note) in project.notes.iter().enumerate() {
        write_note(&mut file, i, note)?;
    }
    Ok(())
}

fn write_note(file: &mut File, i: usize, note: &Note) -> std::io::Result<()> {
    writeln!(file, "\n[#{:04}]:", i)?;
    let num = note.note_num.unwrap_or_else(|| note_name_to_midi(&note.pitch));
    writeln!(file, "pitch={}", note.pitch)?;
    writeln!(file, "NoteNum={}", num)?;
    writeln!(file, "length={}", note.length)?;
    if let Some(t) = note.tempo { writeln!(file, "tempo={}", t)?; }
    if !note.lyric.is_empty() { writeln!(file, "lyric={}", note.lyric)?; }
    if !note.phoneme.is_empty() { writeln!(file, "phoneme={}", note.phoneme)?; }
    if !note.pt_x.is_empty() { writeln!(file, "pt_x={}", note.pt_x)?; }
    if !note.pt_y.is_empty() { writeln!(file, "pt_y={}", signed_curve(&note.pt_y))?; }
    if !note.pitch_string.is_empty() { writeln!(file, "pitch_string={}", note.pitch_string)?; }
    if !note.vib_start.is_empty() { writeln!(file, "vib_start={}", note.vib_start)?; }
    if !note.vib_end.is_empty() { writeln!(file, "vib_end={}", note.vib_end)?; }
    if !note.vib_hz.is_empty() { writeln!(file, "vib_hz={}", note.vib_hz)?; }
    if !note.vib_hard.is_empty() { writeln!(file, "vib_hard={}", note.vib_hard)?; }
    writeln!(file, "DYN={:.1}", note.volume)?;
    writeln!(file, "BRE={:.1}", note.breath)?;
    writeln!(file, "TEN={:+.1}", note.tension)?;
    writeln!(file, "GEN={:+.1}", note.gender)?;
    writeln!(file, "VEL={}", note.velocity)?;
    if !note.vibrato.is_empty() { writeln!(file, "VIB={}", note.vibrato)?; }
    Ok(())
}
