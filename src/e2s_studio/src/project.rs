// 工程数据模型、多轨与表情参数、.e2sproj JSON 读写与 OpenUtau .ustx 只读导入
use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use yaml_rust2::Yaml;

pub const PITCH_GRID_TICKS: i64 = 5;

const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

pub const TRACK_PALETTE: [[u8; 3]; 6] = [
    [88, 130, 168],  // Steel Blue
    [92, 148, 124],  // Sage
    [176, 108, 92],  // Terracotta
    [178, 142, 82],  // Ochre
    [126, 112, 164], // Slate Violet
    [78, 140, 148],  // Dusty Teal
];

pub fn track_accent_color(color_idx: usize) -> [u8; 3] {
    TRACK_PALETTE[color_idx % TRACK_PALETTE.len()]
}

fn default_true() -> bool {
    true
}

fn default_100() -> f32 {
    100.0
}

fn default_audio_db() -> f32 {
    -3.0
}

fn default_audio_color() -> usize {
    5
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AudioTrack {
    pub id: u64,
    pub name: String,
    pub file_path: String,
    #[serde(default)]
    pub offset_ms: f32,
    #[serde(default = "default_audio_db")]
    pub volume_db: f32,
    #[serde(default)]
    pub pan: f32,
    #[serde(default)]
    pub mute: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default = "default_audio_color")]
    pub color_idx: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct PitchPoint {
    /// 相对于音符起点的毫秒偏移
    pub x_ms: f32,
    /// 相对音符音高的偏移（cents，100 = 1 半音）
    pub y_cents: f32,
    /// 曲线形状："io" | "i" | "o" | "l"
    pub shape: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Vibrato {
    pub length_pct: f32,
    pub period_ms: f32,
    pub depth_cents: f32,
    pub fade_in_pct: f32,
    pub fade_out_pct: f32,
    pub shift_pct: f32,
}

impl Default for Vibrato {
    fn default() -> Self {
        Self {
            length_pct: 0.0,
            period_ms: 175.0,
            depth_cents: 25.0,
            fade_in_pct: 15.0,
            fade_out_pct: 15.0,
            shift_pct: 0.0,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Note {
    pub id: u64,
    pub pos_tick: i64,
    pub dur_tick: i64,
    pub tone: i32,
    pub lyric: String,
    pub velocity: f32,
    #[serde(default = "default_100")]
    pub dynamics: f32,
    #[serde(default = "default_100")]
    pub breath_hb: f32,
    #[serde(default)]
    pub tension_ht: f32,
    #[serde(default)]
    pub gender_g: f32,
    pub flags: String,
    pub pitch_points: Vec<PitchPoint>,
    #[serde(default = "default_true")]
    pub snap_first: bool,
    pub vibrato: Vibrato,
}

impl Note {
    pub fn default_pitch_points() -> Vec<PitchPoint> {
        vec![
            PitchPoint { x_ms: -40.0, y_cents: 0.0, shape: "io".into() },
            PitchPoint { x_ms: 40.0, y_cents: 0.0, shape: "io".into() },
        ]
    }

    pub fn new_default(id: u64, pos_tick: i64, dur_tick: i64, tone: i32, lyric: String) -> Self {
        Self {
            id,
            pos_tick,
            dur_tick,
            tone,
            lyric,
            velocity: 100.0,
            dynamics: 100.0,
            breath_hb: 100.0,
            tension_ht: 0.0,
            gender_g: 0.0,
            flags: String::new(),
            pitch_points: Self::default_pitch_points(),
            snap_first: true,
            vibrato: Vibrato::default(),
        }
    }

    /// 合并音轨/音符手动 flags 与结构化表情参数（全默认时不生成 Hb/Ht，避免无谓触发 HN-SEP）
    pub fn effective_flags(&self, track_flags: &str) -> String {
        let mut out = format!("{}{}", track_flags.trim(), self.flags.trim());
        let g = self.gender_g.round() as i32;
        if g != 0 && !out.contains('g') {
            out.push_str(&format!("g{g}"));
        }
        let hb = self.breath_hb.round() as i32;
        if hb != 100 && !out.contains("Hb") {
            out.push_str(&format!("Hb{hb}"));
        }
        let ht = self.tension_ht.round() as i32;
        if ht != 0 && !out.contains("Ht") {
            out.push_str(&format!("Ht{ht}"));
        }
        out
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Track {
    pub name: String,
    pub singer_name: String,
    pub color_override: String,
    pub volume_db: f32,
    #[serde(default)]
    pub pan: f32,
    pub mute: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub color_idx: usize,
    pub flags: String,
    pub notes: Vec<Note>,
    #[serde(default)]
    pub pitch_curve: BTreeMap<i64, f32>,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            name: "音轨 1".into(),
            singer_name: String::new(),
            color_override: String::new(),
            volume_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            color_idx: 0,
            flags: String::new(),
            notes: Vec::new(),
            pitch_curve: BTreeMap::new(),
        }
    }
}

impl Track {
    /// 线性插值评估指定 tick 处的自由音高偏移（cents，超出绘制范围返回 0.0）
    pub fn eval_pitch_dev_cents(&self, tick: f32) -> f32 {
        if self.pitch_curve.is_empty() {
            return 0.0;
        }
        let t_floor = tick.floor() as i64;
        let t_ceil = tick.ceil() as i64;
        let prev = self.pitch_curve.range(..=t_floor).next_back();
        let next = self.pitch_curve.range(t_ceil..).next();
        match (prev, next) {
            (Some((&t0, &y0)), Some((&t1, &y1))) => {
                if t0 == t1 {
                    y0
                } else {
                    y0 + (y1 - y0) * ((tick - t0 as f32) / (t1 - t0) as f32)
                }
            }
            _ => 0.0,
        }
    }

    /// 在 5-tick 网格上写入一段自由音高偏移折线，并在边界补 0 锚点避免突变断崖
    pub fn draw_pitch_dev_stroke(&mut self, tick0: i64, cents0: f32, tick1: i64, cents1: f32) {
        let g = PITCH_GRID_TICKS as f32;
        let t0 = ((tick0 as f32 / g).round() as i64 * PITCH_GRID_TICKS).max(0);
        let t1 = ((tick1 as f32 / g).round() as i64 * PITCH_GRID_TICKS).max(0);
        let (ta, ca, tb, cb) = if t0 <= t1 {
            (t0, cents0, t1, cents1)
        } else {
            (t1, cents1, t0, cents0)
        };
        if ta >= PITCH_GRID_TICKS {
            self.pitch_curve.entry(ta - PITCH_GRID_TICKS).or_insert(0.0);
        }
        self.pitch_curve.entry(tb + PITCH_GRID_TICKS).or_insert(0.0);
        let mut t = ta;
        while t <= tb {
            let c = if tb == ta {
                cb
            } else {
                ca + (cb - ca) * ((t - ta) as f32 / (tb - ta) as f32)
            };
            self.pitch_curve.insert(t, c.clamp(-1200.0, 1200.0));
            t += PITCH_GRID_TICKS;
        }
    }

    /// 擦除指定 tick 区间内的自由音高偏移，并在保留邻侧存在非零点时补 0 锚点
    pub fn erase_pitch_range(&mut self, tick0: i64, tick1: i64) {
        if self.pitch_curve.is_empty() {
            return;
        }
        let g = PITCH_GRID_TICKS as f32;
        let ta = ((tick0.min(tick1) as f32 / g).floor() as i64 * PITCH_GRID_TICKS).max(0);
        let tb = ((tick0.max(tick1) as f32 / g).ceil() as i64 * PITCH_GRID_TICKS).max(ta);

        let has_left = self.pitch_curve.range(..ta).any(|(_, &y)| y.abs() > 1e-3);
        let has_right = self
            .pitch_curve
            .range((std::ops::Bound::Excluded(tb), std::ops::Bound::Unbounded))
            .any(|(_, &y)| y.abs() > 1e-3);

        let to_remove: Vec<i64> = self.pitch_curve.range(ta..=tb).map(|(&k, _)| k).collect();
        for k in to_remove {
            self.pitch_curve.remove(&k);
        }
        if has_left {
            self.pitch_curve.insert(ta, 0.0);
        }
        if has_right {
            self.pitch_curve.insert(tb, 0.0);
        }
        self.prune_zero_pitch_curve();
    }

    /// 对指定 tick 区间内的自由音高偏移执行 2 遍 3-tap 高斯平滑（端点与 0 锚点保持不动）
    pub fn smooth_pitch_range(&mut self, tick0: i64, tick1: i64) {
        if self.pitch_curve.is_empty() {
            return;
        }
        let keys: Vec<i64> = self.pitch_curve.range(tick0.min(tick1)..=tick0.max(tick1)).map(|(&k, _)| k).collect();
        if keys.len() < 3 {
            return;
        }
        let first = *keys.first().unwrap();
        let last = *keys.last().unwrap();
        let mut samples: Vec<(i64, f32, bool)> = Vec::new();
        let mut t = first;
        while t <= last {
            let y = self.eval_pitch_dev_cents(t as f32);
            let is_zero_anchor = y.abs() <= 1e-3;
            samples.push((t, y, is_zero_anchor));
            t += PITCH_GRID_TICKS;
        }
        if samples.len() < 3 {
            return;
        }
        let n = samples.len();
        for _ in 0..2 {
            let prev: Vec<f32> = samples.iter().map(|s| s.1).collect();
            for i in 1..(n - 1) {
                if samples[i].2 {
                    continue;
                }
                samples[i].1 = (0.25 * prev[i - 1] + 0.5 * prev[i] + 0.25 * prev[i + 1]).clamp(-1200.0, 1200.0);
            }
        }
        for (k, v, _) in samples {
            self.pitch_curve.insert(k, v);
        }
        self.prune_zero_pitch_curve();
    }

    /// 移除多余的连续 0 锚点（仅保留紧邻非零点的 0 边界；若全部为零则清空映射）
    pub fn prune_zero_pitch_curve(&mut self) {
        if self.pitch_curve.is_empty() {
            return;
        }
        let entries: Vec<(i64, f32)> = self.pitch_curve.iter().map(|(&k, &v)| (k, v)).collect();
        let any_nonzero = entries.iter().any(|(_, v)| v.abs() > 1e-3);
        if !any_nonzero {
            self.pitch_curve.clear();
            return;
        }
        let n = entries.len();
        let mut keep = BTreeMap::new();
        for i in 0..n {
            let (k, v) = entries[i];
            if v.abs() > 1e-3 {
                keep.insert(k, v);
            } else {
                let left_nz = i > 0 && entries[i - 1].1.abs() > 1e-3;
                let right_nz = i + 1 < n && entries[i + 1].1.abs() > 1e-3;
                if left_nz || right_nz {
                    keep.insert(k, 0.0);
                }
            }
        }
        self.pitch_curve = keep;
    }

    pub fn has_pitch_dev_in_range(&self, t0: i64, t1: i64) -> bool {
        self.pitch_curve
            .range(t0.min(t1)..=t0.max(t1))
            .any(|(_, &y)| y.abs() > 0.5)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Project {
    pub name: String,
    pub bpm: f32,
    pub beats_per_bar: u32,
    pub beat_unit: u32,
    pub resolution: i64,
    pub tracks: Vec<Track>,
    #[serde(default)]
    pub audio_tracks: Vec<AudioTrack>,
    pub active_track: usize,
    pub next_note_id: u64,
}

impl Project {
    pub fn empty() -> Self {
        Self {
            name: "未命名工程".into(),
            bpm: 120.0,
            beats_per_bar: 4,
            beat_unit: 4,
            resolution: 480,
            tracks: vec![Track::default()],
            audio_tracks: Vec::new(),
            active_track: 0,
            next_note_id: 1,
        }
    }

    pub fn demo_melody() -> Self {
        let phrase: &[(&str, i32, i64, i64, f32, f32)] = &[
            ("お", 62, 480, 480, 0.0, 96.0),
            ("ぼ", 64, 960, 480, 0.0, 100.0),
            ("ろ", 67, 1440, 480, 0.0, 106.0),
            ("に", 69, 1920, 720, 30.0, 112.0),
            ("か", 67, 2640, 240, 0.0, 102.0),
            ("す", 66, 2880, 480, 0.0, 98.0),
            ("む", 64, 3360, 480, 0.0, 95.0),
            ("そ", 62, 3840, 720, 25.0, 102.0),
            ("ら", 64, 4800, 480, 0.0, 100.0),
            ("の", 67, 5280, 480, 0.0, 106.0),
            ("あ", 71, 5760, 480, 0.0, 112.0),
            ("か", 72, 6240, 720, 32.0, 116.0),
            ("り", 69, 6960, 960, 38.0, 104.0),
        ];

        let mut notes = Vec::with_capacity(phrase.len());
        let mut prev_tone = phrase[0].1;
        for (idx, &(lyric, tone, pos, dur, vib_depth, dyn_v)) in phrase.iter().enumerate() {
            let start_c = if idx == 0 {
                0.0
            } else {
                ((prev_tone - tone) as f32 * 100.0).clamp(-1200.0, 1200.0)
            };
            let vib = if vib_depth > 0.0 {
                Vibrato {
                    length_pct: 62.0,
                    period_ms: 175.0,
                    depth_cents: vib_depth,
                    fade_in_pct: 20.0,
                    fade_out_pct: 15.0,
                    shift_pct: 0.0,
                }
            } else {
                Vibrato::default()
            };
            notes.push(Note {
                id: (idx + 1) as u64,
                pos_tick: pos,
                dur_tick: dur,
                tone,
                lyric: lyric.to_string(),
                velocity: 100.0,
                dynamics: dyn_v,
                breath_hb: 100.0,
                tension_ht: 0.0,
                gender_g: 0.0,
                flags: String::new(),
                pitch_points: vec![
                    PitchPoint { x_ms: -40.0, y_cents: start_c, shape: "io".into() },
                    PitchPoint { x_ms: 40.0, y_cents: 0.0, shape: "io".into() },
                ],
                snap_first: true,
                vibrato: vib,
            });
            prev_tone = tone;
        }

        let next_note_id = notes.len() as u64 + 1;
        Self {
            name: "示例乐句 - 胧月".into(),
            bpm: 110.0,
            beats_per_bar: 4,
            beat_unit: 4,
            resolution: 480,
            tracks: vec![Track {
                name: "主唱轨道".into(),
                singer_name: String::new(),
                color_override: String::new(),
                volume_db: 0.0,
                pan: 0.0,
                mute: false,
                solo: false,
                color_idx: 0,
                flags: String::new(),
                notes,
                pitch_curve: BTreeMap::new(),
            }],
            audio_tracks: Vec::new(),
            active_track: 0,
            next_note_id,
        }
    }

    pub fn active_track(&self) -> &Track {
        let idx = self.active_track.min(self.tracks.len().saturating_sub(1));
        &self.tracks[idx]
    }

    pub fn active_track_mut(&mut self) -> &mut Track {
        if self.tracks.is_empty() {
            self.tracks.push(Track::default());
        }
        let idx = self.active_track.min(self.tracks.len() - 1);
        self.active_track = idx;
        &mut self.tracks[idx]
    }

    pub fn add_track(&mut self, singer_name: String) -> usize {
        let idx = self.tracks.len();
        let next_color = (self.tracks.last().map(|t| t.color_idx + 1).unwrap_or(0)) % TRACK_PALETTE.len();
        self.tracks.push(Track {
            name: format!("音轨 {}", idx + 1),
            singer_name,
            color_override: String::new(),
            volume_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            color_idx: next_color,
            flags: String::new(),
            notes: Vec::new(),
            pitch_curve: BTreeMap::new(),
        });
        self.active_track = idx;
        idx
    }

    pub fn remove_track(&mut self, idx: usize) {
        if self.tracks.len() <= 1 || idx >= self.tracks.len() {
            return;
        }
        self.tracks.remove(idx);
        if self.active_track >= self.tracks.len() {
            self.active_track = self.tracks.len() - 1;
        }
    }

    pub fn add_audio_track(&mut self, file_path: &Path) -> usize {
        let id = self.alloc_note_id();
        let name = file_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("BGM {}", self.audio_tracks.len() + 1));
        let color_idx = (5 + self.audio_tracks.len()) % TRACK_PALETTE.len();
        self.audio_tracks.push(AudioTrack {
            id,
            name,
            file_path: file_path.to_string_lossy().into_owned(),
            offset_ms: 0.0,
            volume_db: default_audio_db(),
            pan: 0.0,
            mute: false,
            solo: false,
            color_idx,
        });
        self.audio_tracks.len() - 1
    }

    pub fn remove_audio_track(&mut self, idx: usize) {
        if idx < self.audio_tracks.len() {
            self.audio_tracks.remove(idx);
        }
    }

    pub fn alloc_note_id(&mut self) -> u64 {
        let id = self.next_note_id;
        self.next_note_id = self.next_note_id.saturating_add(1);
        id
    }

    pub fn sort_active_notes(&mut self) {
        self.active_track_mut()
            .notes
            .sort_by_key(|n| (n.pos_tick, n.id));
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self).map_err(|e| format!("序列化工程失败: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("保存工程失败: {e}"))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("读取工程失败: {e}"))?;
        let mut proj: Project =
            serde_json::from_str(&text).map_err(|e| format!("解析 .e2sproj 失败: {e}"))?;
        if proj.tracks.is_empty() {
            proj.tracks.push(Track::default());
        }
        proj.active_track = proj.active_track.min(proj.tracks.len() - 1);
        let max_note_id = proj
            .tracks
            .iter()
            .flat_map(|t| t.notes.iter().map(|n| n.id))
            .max()
            .unwrap_or(0);
        let max_audio_id = proj.audio_tracks.iter().map(|a| a.id).max().unwrap_or(0);
        let max_id = max_note_id.max(max_audio_id);
        if proj.next_note_id <= max_id {
            proj.next_note_id = max_id + 1;
        }
        Ok(proj)
    }

    /// 只读导入 OpenUtau .ustx 工程文件（不修改源文件）
    pub fn import_ustx(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("读取 .ustx 失败: {e}"))?;
        let docs =
            yaml_rust2::YamlLoader::load_from_str(&text).map_err(|e| format!("解析 YAML 失败: {e}"))?;
        let root = docs
            .first()
            .and_then(|d| d.as_hash())
            .ok_or("无效的 .ustx 根节点")?;

        let name = y_str(root, "name").unwrap_or_else(|| {
            path.file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Imported USTX".into())
        });
        let resolution = y_i64(root, "resolution").unwrap_or(480).max(1);
        let mut bpm = y_f32(root, "bpm").unwrap_or(120.0);
        if let Some(tempos) = y_get(root, "tempos").and_then(|v| v.as_vec()) {
            if let Some(first) = tempos.first().and_then(|v| v.as_hash()) {
                if let Some(b) = y_f32(first, "bpm") {
                    bpm = b;
                }
            }
        }
        bpm = bpm.clamp(20.0, 400.0);

        let mut beats_per_bar = 4u32;
        let mut beat_unit = 4u32;
        if let Some(ts_list) = y_get(root, "time_signatures").and_then(|v| v.as_vec()) {
            if let Some(first) = ts_list.first().and_then(|v| v.as_hash()) {
                if let Some(v) = y_i64(first, "beat_per_bar") {
                    beats_per_bar = v.clamp(1, 32) as u32;
                }
                if let Some(v) = y_i64(first, "beat_unit") {
                    beat_unit = v.clamp(1, 32) as u32;
                }
            }
        }

        let mut tracks = Vec::new();
        if let Some(y_tracks) = y_get(root, "tracks").and_then(|v| v.as_vec()) {
            for (idx, yt) in y_tracks.iter().enumerate() {
                if let Some(th) = yt.as_hash() {
                    tracks.push(Track {
                        name: y_str(th, "track_name").unwrap_or_else(|| format!("音轨 {}", idx + 1)),
                        singer_name: y_str(th, "singer").unwrap_or_default(),
                        color_override: String::new(),
                        volume_db: 0.0, // 导入单轨试听统一从 0dB 起步，避免原工程 +7.3dB 推子过载
                        pan: (y_f32(th, "pan").unwrap_or(0.0) / 100.0).clamp(-1.0, 1.0),
                        mute: y_bool(th, "mute").unwrap_or(false),
                        solo: y_bool(th, "solo").unwrap_or(false),
                        color_idx: idx % TRACK_PALETTE.len(),
                        flags: String::new(),
                        notes: Vec::new(),
                        pitch_curve: BTreeMap::new(),
                    });
                }
            }
        }
        if tracks.is_empty() {
            tracks.push(Track::default());
        }

        let mut next_id = 1u64;
        if let Some(parts) = y_get(root, "voice_parts").and_then(|v| v.as_vec()) {
            for part in parts {
                let Some(ph) = part.as_hash() else { continue };
                let track_no = y_i64(ph, "track_no").unwrap_or(0).max(0) as usize;
                let part_pos = y_i64(ph, "position").unwrap_or(0);
                while tracks.len() <= track_no {
                    let c = tracks.len() % TRACK_PALETTE.len();
                    tracks.push(Track {
                        name: format!("音轨 {}", tracks.len() + 1),
                        color_idx: c,
                        ..Track::default()
                    });
                }
                let Some(y_notes) = y_get(ph, "notes").and_then(|v| v.as_vec()) else {
                    continue;
                };
                for yn in y_notes {
                    let Some(nh) = yn.as_hash() else { continue };
                    let pos_tick = part_pos + y_i64(nh, "position").unwrap_or(0);
                    let dur_tick = y_i64(nh, "duration").unwrap_or(240).max(15);
                    let tone = y_i64(nh, "tone").unwrap_or(60).clamp(24, 108) as i32;
                    let lyric = y_str(nh, "lyric").unwrap_or_else(|| "あ".into());

                    let mut pitch_points = Vec::new();
                    let mut snap_first = true;
                    if let Some(p_hash) = y_get(nh, "pitch").and_then(|v| v.as_hash()) {
                        if let Some(sf) = y_bool(p_hash, "snap_first") {
                            snap_first = sf;
                        }
                        if let Some(data) = y_get(p_hash, "data").and_then(|v| v.as_vec()) {
                            for pt in data {
                                if let Some(pth) = pt.as_hash() {
                                    let x_ms = y_f32(pth, "x").unwrap_or(0.0);
                                    let y_cents = y_f32(pth, "y").unwrap_or(0.0) * 10.0;
                                    let shape = y_str(pth, "shape").unwrap_or_else(|| "io".into());
                                    pitch_points.push(PitchPoint { x_ms, y_cents, shape });
                                }
                            }
                        }
                    }
                    if pitch_points.is_empty() {
                        pitch_points = Note::default_pitch_points();
                    }

                    let mut vib = Vibrato::default();
                    if let Some(vh) = y_get(nh, "vibrato").and_then(|v| v.as_hash()) {
                        vib.length_pct = y_f32(vh, "length").unwrap_or(0.0).clamp(0.0, 100.0);
                        vib.period_ms = y_f32(vh, "period").unwrap_or(175.0).clamp(40.0, 800.0);
                        vib.depth_cents = y_f32(vh, "depth").unwrap_or(25.0).clamp(0.0, 200.0);
                        vib.fade_in_pct = y_f32(vh, "in").unwrap_or(15.0).clamp(0.0, 100.0);
                        vib.fade_out_pct = y_f32(vh, "out").unwrap_or(15.0).clamp(0.0, 100.0);
                        vib.shift_pct = y_f32(vh, "shift").unwrap_or(0.0).clamp(0.0, 100.0);
                    }

                    let mut velocity = 100.0f32;
                    let mut dynamics = 100.0f32;
                    let mut breath_hb = 100.0f32;
                    let mut gender_g = 0.0f32;
                    if let Some(exps) = y_get(nh, "phoneme_expressions").and_then(|v| v.as_vec()) {
                        for e in exps {
                            if let Some(eh) = e.as_hash() {
                                let abbr = y_str(eh, "abbr").unwrap_or_default();
                                if let Some(val) = y_f32(eh, "value") {
                                    match abbr.as_str() {
                                        "vel" => velocity = val.clamp(0.0, 200.0),
                                        "vol" => dynamics = val.clamp(0.0, 200.0),
                                        "gen" => gender_g = val.clamp(-300.0, 300.0),
                                        "bre" => breath_hb = (100.0 + val).clamp(0.0, 250.0),
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }

                    tracks[track_no].notes.push(Note {
                        id: next_id,
                        pos_tick,
                        dur_tick,
                        tone,
                        lyric,
                        velocity,
                        dynamics,
                        breath_hb,
                        tension_ht: 0.0,
                        gender_g,
                        flags: String::new(),
                        pitch_points,
                        snap_first,
                        vibrato: vib,
                    });
                    next_id += 1;
                }
                if let Some(curves) = y_get(ph, "curves").and_then(|v| v.as_vec()) {
                    for curve in curves {
                        let Some(ch) = curve.as_hash() else { continue };
                        if y_str(ch, "abbr").as_deref() != Some("pitd") {
                            continue;
                        }
                        let xs: Vec<i64> = y_get(ch, "xs")
                            .and_then(|v| v.as_vec())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
                                    .collect()
                            })
                            .unwrap_or_default();
                        let ys: Vec<f32> = y_get(ch, "ys")
                            .and_then(|v| v.as_vec())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_f64().or_else(|| v.as_i64().map(|i| i as f64)).map(|f| f as f32))
                                    .collect()
                            })
                            .unwrap_or_default();
                        for (x, y) in xs.into_iter().zip(ys.into_iter()) {
                            let abs_t = (part_pos + x).max(0);
                            tracks[track_no].pitch_curve.insert(abs_t, y.clamp(-1200.0, 1200.0));
                        }
                    }
                    tracks[track_no].prune_zero_pitch_curve();
                }
            }
        }

        for t in &mut tracks {
            t.notes.sort_by_key(|n| (n.pos_tick, n.id));
        }

        let active_track = tracks
            .iter()
            .position(|t| !t.notes.is_empty())
            .unwrap_or(0);

        Ok(Project {
            name,
            bpm,
            beats_per_bar,
            beat_unit,
            resolution,
            tracks,
            audio_tracks: Vec::new(),
            active_track,
            next_note_id: next_id,
        })
    }
}

pub fn tick_to_ms(tick: i64, bpm: f32, resolution: i64) -> f32 {
    if bpm <= 0.0 || resolution <= 0 {
        return 0.0;
    }
    tick as f32 * 60000.0 / (bpm * resolution as f32)
}

pub fn ms_to_tick(ms: f32, bpm: f32, resolution: i64) -> i64 {
    if bpm <= 0.0 || resolution <= 0 {
        return 0;
    }
    (ms * bpm * resolution as f32 / 60000.0).round() as i64
}

pub fn midi_to_name(midi: i32) -> String {
    let idx = midi.rem_euclid(12) as usize;
    let octave = midi.div_euclid(12) - 1;
    format!("{}{octave}", NOTE_NAMES[idx])
}

fn y_get<'a>(map: &'a yaml_rust2::yaml::Hash, key: &str) -> Option<&'a Yaml> {
    map.get(&Yaml::String(key.to_string()))
}

fn y_str(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<String> {
    y_get(map, key).and_then(|v| match v {
        Yaml::String(s) => Some(s.clone()),
        Yaml::Integer(i) => Some(i.to_string()),
        Yaml::Real(r) => Some(r.clone()),
        _ => None,
    })
}

fn y_i64(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<i64> {
    y_get(map, key).and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
}

fn y_f32(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<f32> {
    y_get(map, key).and_then(|v| {
        v.as_f64()
            .or_else(|| v.as_i64().map(|i| i as f64))
            .map(|f| f as f32)
    })
}

fn y_bool(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<bool> {
    y_get(map, key).and_then(|v| v.as_bool())
}
