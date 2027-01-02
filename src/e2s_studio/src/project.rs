// Studio 编辑数据模型与 E2S / MUE2S 导入
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};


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

fn default_audio_db() -> f32 {
    -3.0
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioTrack {
    pub id: u64,
    pub name: String,
    pub file_path: String,
    pub offset_ms: f32,
    pub volume_db: f32,
    pub pan: f32,
    pub mute: bool,
    pub solo: bool,
    pub color_idx: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PitchPoint {
    /// 相对于音符起点的毫秒偏移
    pub x_ms: f32,
    /// 相对音符音高的偏移（cents，100 = 1 半音）
    pub y_cents: f32,
    /// 曲线形状："io" | "i" | "o" | "l"
    pub shape: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Vibrato {
    pub start_pct: f32,
    pub end_pct: f32,
    pub frequency_hz: f32,
    /// Compatibility fields kept in sync with the explicit range and frequency.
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
            start_pct: 100.0,
            end_pct: 100.0,
            frequency_hz: 5.7,
            length_pct: 0.0,
            period_ms: 175.0,
            depth_cents: 25.0,
            fade_in_pct: 15.0,
            fade_out_pct: 15.0,
            shift_pct: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    pub id: u64,
    pub pos_tick: i64,
    pub dur_tick: i64,
    pub tone: i32,
    pub lyric: String,
    pub phoneme: String,
    pub velocity: f32,
    pub dynamics: f32,
    pub breath_hb: f32,
    pub tension_ht: f32,
    pub gender_g: f32,
    pub flags: String,
    pub preutter_override_ms: Option<f32>,
    pub overlap_override_ms: Option<f32>,
    pub stp_override_ms: Option<f32>,
    pub pitch_points: Vec<PitchPoint>,
    pub snap_first: bool,
    pub vibrato: Vibrato,
}

pub fn is_sil_note(note: &Note) -> bool {
    let is_sil = |text: &str| matches!(text.trim().to_ascii_lowercase().as_str(), "sil" | "<sil>");
    // Only an explicit silence lyric is a rest note. A failed/missing phoneme can
    // resolve to "sil" while the lyric still represents a playable note; hiding
    // that note here makes the editor disagree with the score and playback.
    is_sil(&note.lyric)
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
            phoneme: String::new(),
            velocity: 100.0,
            dynamics: 100.0,
            breath_hb: 100.0,
            tension_ht: 0.0,
            gender_g: 0.0,
            flags: String::new(),
            preutter_override_ms: None,
            overlap_override_ms: None,
            stp_override_ms: None,
            pitch_points: Self::default_pitch_points(),
            snap_first: true,
            vibrato: Vibrato::default(),
        }
    }

    /// 合并音轨/音符手动 flags 与结构化表情参数（全默认时不生成 Hb/Ht，避免无谓触发 HN-SEP）
    pub fn effective_flags(&self, track_flags: &str) -> String {
        self.effective_flags_with_expr(track_flags, None, None, None)
    }

    /// 合并 flags，支持连续参数曲线采样值覆盖（BRE=0..100 偏移、TEN=-100..100、GEN=-300..300）
    pub fn effective_flags_with_expr(
        &self,
        track_flags: &str,
        bre_ov: Option<f32>,
        ten_ov: Option<f32>,
        gen_ov: Option<f32>,
    ) -> String {
        let mut out = format!("{}{}", track_flags.trim(), self.flags.trim());
        let g = gen_ov.unwrap_or(self.gender_g).round() as i32;
        if g != 0 && !out.contains('g') {
            out.push_str(&format!("g{g}"));
        }
        let hb = bre_ov.map(|v| 100.0 + v).unwrap_or(self.breath_hb).round() as i32;
        if hb != 100 && !out.contains("Hb") {
            out.push_str(&format!("Hb{hb}"));
        }
        let ht = ten_ov.unwrap_or(self.tension_ht).round() as i32;
        if ht != 0 && !out.contains("Ht") {
            out.push_str(&format!("Ht{ht}"));
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub name: String,
    pub singer_name: String,
    pub phonemer_path: String,
    pub color_override: String,
    pub volume_db: f32,
    pub pan: f32,
    pub mute: bool,
    pub solo: bool,
    pub color_idx: usize,
    pub flags: String,
    pub notes: Vec<Note>,
    pub pitch_curve: BTreeMap<i64, f32>,
    pub dyn_curve: BTreeMap<i64, f32>,
    pub bre_curve: BTreeMap<i64, f32>,
    pub ten_curve: BTreeMap<i64, f32>,
    pub gen_curve: BTreeMap<i64, f32>,
    pub segment_cuts: Vec<i64>,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            name: "音轨 1".into(),
            singer_name: String::new(),
            phonemer_path: String::new(),
            color_override: String::new(),
            volume_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            color_idx: 0,
            flags: String::new(),
            notes: Vec::new(),
            pitch_curve: BTreeMap::new(),
            dyn_curve: BTreeMap::new(),
            bre_curve: BTreeMap::new(),
            ten_curve: BTreeMap::new(),
            gen_curve: BTreeMap::new(),
            segment_cuts: Vec::new(),
        }
    }
}

impl Track {
    /// Linearly sample a sparse 5-tick parameter curve; returns `None` outside drawn spans.
    pub fn eval_curve_opt(curve: &BTreeMap<i64, f32>, tick: f32) -> Option<f32> {
        if curve.is_empty() {
            return None;
        }
        let t_floor = tick.floor() as i64;
        let t_ceil = tick.ceil() as i64;
        let prev = curve.range(..=t_floor).next_back();
        let next = curve.range(t_ceil..).next();
        match (prev, next) {
            (Some((&t0, &y0)), Some((&t1, &y1))) => {
                if t0 == t1 {
                    Some(y0)
                } else {
                    Some(y0 + (y1 - y0) * ((tick - t0 as f32) / (t1 - t0) as f32))
                }
            }
            _ => None,
        }
    }

    pub fn draw_curve_stroke(
        curve: &mut BTreeMap<i64, f32>,
        tick0: i64,
        v0: f32,
        tick1: i64,
        v1: f32,
        lo: f32,
        hi: f32,
    ) {
        let g = PITCH_GRID_TICKS as f32;
        let t0 = ((tick0 as f32 / g).round() as i64 * PITCH_GRID_TICKS).max(0);
        let t1 = ((tick1 as f32 / g).round() as i64 * PITCH_GRID_TICKS).max(0);
        let (ta, va, tb, vb) = if t0 <= t1 { (t0, v0, t1, v1) } else { (t1, v1, t0, v0) };
        let mut t = ta;
        while t <= tb {
            let v = if tb == ta {
                vb
            } else {
                va + (vb - va) * ((t - ta) as f32 / (tb - ta) as f32)
            };
            curve.insert(t, v.clamp(lo, hi));
            t += PITCH_GRID_TICKS;
        }
    }

    pub fn erase_curve_range(curve: &mut BTreeMap<i64, f32>, tick0: i64, tick1: i64) {
        if curve.is_empty() {
            return;
        }
        let g = PITCH_GRID_TICKS as f32;
        let ta = ((tick0.min(tick1) as f32 / g).floor() as i64 * PITCH_GRID_TICKS).max(0);
        let tb = ((tick0.max(tick1) as f32 / g).ceil() as i64 * PITCH_GRID_TICKS).max(ta);
        let keys: Vec<i64> = curve.range(ta..=tb).map(|(&k, _)| k).collect();
        for k in keys {
            curve.remove(&k);
        }
    }

    pub fn sample_curve_mean(curve: &BTreeMap<i64, f32>, t0: i64, t1: i64) -> Option<f32> {
        if curve.is_empty() || t1 <= t0 {
            return None;
        }
        let samples = 12usize;
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for i in 0..=samples {
            let u = i as f32 / samples as f32;
            let t = t0 as f32 + (t1 - t0) as f32 * u;
            if let Some(v) = Self::eval_curve_opt(curve, t) {
                sum += v;
                count += 1;
            }
        }
        if count > 0 { Some(sum / count as f32) } else { None }
    }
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

#[derive(Clone, Debug, PartialEq)]
pub struct Project {
    pub name: String,
    pub bpm: f32,
    pub tempo_map: Vec<TempoEvent>,
    pub beats_per_bar: u32,
    pub beat_unit: u32,
    pub resolution: i64,
    pub tracks: Vec<Track>,
    pub audio_tracks: Vec<AudioTrack>,
    pub active_track: usize,
    pub next_note_id: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TempoEvent {
    pub tick: i64,
    pub bpm: f32,
}

impl Project {
    pub fn empty() -> Self {
        Self {
            name: "未命名工程".into(),
            bpm: 120.0,
            tempo_map: Vec::new(),
            beats_per_bar: 4,
            beat_unit: 4,
            resolution: 480,
            tracks: vec![Track::default()],
            audio_tracks: Vec::new(),
            active_track: 0,
            next_note_id: 1,
        }
    }

    pub fn bpm_at_tick(&self, tick: i64) -> f32 {
        self.tempo_map.iter().take_while(|event| event.tick <= tick)
            .last().map(|event| event.bpm).unwrap_or(self.bpm)
            .clamp(30.0, 300.0)
    }

    pub fn set_tempo_at_tick(&mut self, tick: i64, bpm: f32) {
        let bpm = bpm.clamp(30.0, 300.0);
        if tick <= 0 {
            self.bpm = bpm;
            self.tempo_map.retain(|event| event.tick > 0);
            return;
        }
        if let Some(event) = self.tempo_map.iter_mut().find(|event| event.tick == tick) {
            event.bpm = bpm;
        } else {
            self.tempo_map.push(TempoEvent { tick, bpm });
            self.tempo_map.sort_by_key(|event| event.tick);
        }
    }

    /// Piecewise-linear tick -> milliseconds using `self.bpm` and `self.tempo_map`.
    /// Any BPM change at tick T affects every position after T across all tracks.
    pub fn tick_to_ms(&self, tick: i64) -> f32 {
        let res = self.resolution.max(1) as f64;
        let base_bpm = self.bpm.clamp(20.0, 400.0) as f64;
        if tick <= 0 {
            return (tick as f64 * 60_000.0 / (base_bpm * res)) as f32;
        }
        let mut cur_tick = 0i64;
        let mut cur_bpm = base_bpm;
        let mut ms = 0.0f64;
        for ev in &self.tempo_map {
            if ev.tick <= cur_tick {
                if ev.tick <= 0 {
                    cur_bpm = ev.bpm.clamp(20.0, 400.0) as f64;
                }
                continue;
            }
            if ev.tick >= tick {
                break;
            }
            ms += (ev.tick - cur_tick) as f64 * 60_000.0 / (cur_bpm * res);
            cur_tick = ev.tick;
            cur_bpm = ev.bpm.clamp(20.0, 400.0) as f64;
        }
        ms += (tick - cur_tick) as f64 * 60_000.0 / (cur_bpm * res);
        ms as f32
    }

    /// Exact inverse of `tick_to_ms` under piecewise-linear `self.tempo_map`.
    pub fn ms_to_tick(&self, ms: f32) -> i64 {
        let res = self.resolution.max(1) as f64;
        let base_bpm = self.bpm.clamp(20.0, 400.0) as f64;
        let target_ms = ms as f64;
        if !target_ms.is_finite() || target_ms <= 0.0 {
            return (target_ms.clamp(-1e9, 0.0) * base_bpm * res / 60_000.0).round() as i64;
        }
        let mut cur_tick = 0i64;
        let mut cur_bpm = base_bpm;
        let mut cur_ms = 0.0f64;
        for ev in &self.tempo_map {
            if ev.tick <= cur_tick {
                if ev.tick <= 0 {
                    cur_bpm = ev.bpm.clamp(20.0, 400.0) as f64;
                }
                continue;
            }
            let seg_ms = (ev.tick - cur_tick) as f64 * 60_000.0 / (cur_bpm * res);
            if cur_ms + seg_ms >= target_ms {
                let rem_ms = target_ms - cur_ms;
                return cur_tick + (rem_ms * cur_bpm * res / 60_000.0).round() as i64;
            }
            cur_ms += seg_ms;
            cur_tick = ev.tick;
            cur_bpm = ev.bpm.clamp(20.0, 400.0) as f64;
        }
        let rem_ms = target_ms - cur_ms;
        cur_tick + (rem_ms * cur_bpm * res / 60_000.0).round() as i64
    }

    pub fn remove_tempo_at_tick(&mut self, tick: i64) -> bool {
        let old_len = self.tempo_map.len();
        self.tempo_map.retain(|event| event.tick != tick);
        old_len != self.tempo_map.len()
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
                    start_pct: 38.0,
                    end_pct: 100.0,
                    frequency_hz: 1000.0 / 175.0,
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
                phoneme: String::new(),
                velocity: 100.0,
                dynamics: dyn_v,
                breath_hb: 100.0,
                tension_ht: 0.0,
                gender_g: 0.0,
                flags: String::new(),
                preutter_override_ms: None,
                overlap_override_ms: None,
                stp_override_ms: None,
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
            tempo_map: Vec::new(),
            beats_per_bar: 4,
            beat_unit: 4,
            resolution: 480,
            tracks: vec![Track {
                name: "主唱轨道".into(),
                singer_name: String::new(),
                phonemer_path: String::new(),
                color_override: String::new(),
                volume_db: 0.0,
                pan: 0.0,
                mute: false,
                solo: false,
                color_idx: 0,
                flags: String::new(),
                notes,
                pitch_curve: BTreeMap::new(),
                dyn_curve: BTreeMap::new(),
                bre_curve: BTreeMap::new(),
                ten_curve: BTreeMap::new(),
                gen_curve: BTreeMap::new(),
                segment_cuts: Vec::new(),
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
            phonemer_path: String::new(),
            color_override: String::new(),
            volume_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            color_idx: next_color,
            flags: String::new(),
            notes: Vec::new(),
            pitch_curve: BTreeMap::new(),
            dyn_curve: BTreeMap::new(),
            bre_curve: BTreeMap::new(),
            ten_curve: BTreeMap::new(),
            gen_curve: BTreeMap::new(),
            segment_cuts: Vec::new(),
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

    /// Import a native Easy2Sound .e2s song into the Studio piano roll.
    pub fn import_e2s(path: &Path) -> Result<Self, String> {
        let source = easy2sound::e2s::parse_e2s_file(path)
            .map_err(|e| format!("读取 .e2s 失败: {e}"))?;
        if !source.tracks.is_empty() {
            let mut project = Self::empty();
            project.name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "Imported E2S".into());
            project.bpm = source.tempo.max(20.0);
            let mut tracks = Vec::new();
            let mut tempo_events = Vec::new();
            let mut current_tempo = project.bpm;
            let resolution = project.resolution;
            for source_track in source.tracks {
                if let Some(file) = source_track.file {
                    let audio_idx = project.add_audio_track(&file);
                    let audio = &mut project.audio_tracks[audio_idx];
                    if !source_track.name.is_empty() { audio.name = source_track.name; }
                    audio.volume_db = if source_track.volume > 0.0 { 20.0 * source_track.volume.log10() } else { -90.0 };
                    audio.pan = source_track.pan;
                    audio.offset_ms = source_track.offset_ms;
                    audio.mute = source_track.mute;
                    audio.solo = source_track.solo;
                    continue;
                }
                let mut track = Track::default();
                track.name = if source_track.name.is_empty() { format!("音轨 {}", tracks.len() + 1) } else { source_track.name };
                track.singer_name = if source_track.singer.is_empty() { source.singer.clone() } else { source_track.singer };
                if !source_track.phonemer.trim().is_empty() {
                    let configured = PathBuf::from(&source_track.phonemer);
                    let configured = if configured.is_absolute() { configured } else { path.parent().unwrap_or(Path::new(".")).join(configured) };
                    track.phonemer_path = configured.to_string_lossy().into_owned();
                }
                track.volume_db = if source_track.volume > 0.0 { 20.0 * source_track.volume.log10() } else { -90.0 };
                track.pan = source_track.pan;
                track.mute = source_track.mute;
                track.solo = source_track.solo;
                track.segment_cuts = source_track.segment_cuts;
                let mut tick = 0i64;
                for raw in source_track.notes {
                    if let Some(bpm) = raw.tempo {
                        if (bpm - current_tempo).abs() > 0.01 {
                            if tick > 0 { tempo_events.push(TempoEvent { tick, bpm: bpm.clamp(30.0, 300.0) }); }
                            else { project.bpm = bpm.clamp(30.0, 300.0); }
                            current_tempo = bpm;
                        }
                    }
                    let dur = (raw.length.max(1) as i64 * resolution / 480).max(1);
                    let lyric = if raw.lyric.trim().is_empty() { raw.phoneme.clone() } else { raw.lyric.clone() };
                    let mut note = Note::new_default(
                        project.next_note_id,
                        tick,
                        dur,
                        raw.note_num.unwrap_or_else(|| easy2sound::e2s::note_name_to_midi(&raw.pitch)),
                        lyric,
                    );
                    project.next_note_id += 1;
                    note.phoneme = if raw.extra.contains_key("phoneme") { raw.phoneme.clone() } else { String::new() };
                    note.dynamics = raw.volume.clamp(0.0, 200.0);
                    note.velocity = raw.velocity.clamp(0, 400) as f32;
                    note.breath_hb = 100.0 + raw.breath.clamp(0.0, 100.0);
                    note.tension_ht = raw.tension.clamp(-100.0, 100.0);
                    note.gender_g = raw.gender.clamp(-100.0, 100.0);
                    note.vibrato = parse_e2s_vibrato(&raw.vibrato, &raw);
                    note.pitch_points = parse_e2s_pitch_points(&raw, source.tempo);
                    track.notes.push(note);
                    tick += dur;
                }
                tracks.push(track);
            }
            project.tempo_map = tempo_events;
            project.tracks = if tracks.is_empty() { vec![Track::default()] } else { tracks };
            project.active_track = 0;
            return Ok(project);
        }
        let mut project = Self::empty();
        project.name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "Imported E2S".into());
        project.bpm = source.tempo.max(20.0);
        let resolution = project.resolution;
        let track = project.active_track_mut();
        track.name = source.singer.clone();
        track.singer_name = source.singer;
        let mut tick = 0i64;
        let mut current_tempo = source.tempo.max(20.0);
        let mut base_tempo = current_tempo;
        let mut tempo_events = Vec::new();
        for (idx, n) in source.notes.iter().enumerate() {
            if let Some(bpm) = n.tempo {
                if (bpm - current_tempo).abs() > 0.01 {
                    if tick <= 0 {
                        base_tempo = bpm.clamp(30.0, 300.0);
                    } else {
                        tempo_events.push(TempoEvent { tick, bpm: bpm.clamp(30.0, 300.0) });
                    }
                    current_tempo = bpm;
                }
            }
            let dur = (n.length.max(1) as i64 * resolution / 480).max(1);
            let lyric = if n.lyric.trim().is_empty() { n.phoneme.clone() } else { n.lyric.clone() };
            let mut note = Note::new_default(
                idx as u64 + 1, tick, dur,
                n.note_num.unwrap_or_else(|| easy2sound::e2s::note_name_to_midi(&n.pitch)),
                lyric,
            );
            note.phoneme = if n.extra.contains_key("phoneme") { n.phoneme.clone() } else { String::new() };
            note.dynamics = n.volume.clamp(0.0, 200.0);
            note.velocity = n.velocity.clamp(0, 200) as f32;
            note.breath_hb = 100.0 + n.breath.clamp(0.0, 100.0);
            note.tension_ht = n.tension.clamp(-100.0, 100.0);
            note.gender_g = n.gender.clamp(-100.0, 100.0);
            note.vibrato = parse_e2s_vibrato(&n.vibrato, n);
            note.pitch_points = parse_e2s_pitch_points(n, source.tempo);
            track.notes.push(note);
            tick += dur;
        }
        project.bpm = base_tempo;
        project.tempo_map = tempo_events;
        project.next_note_id = project.active_track().notes.len() as u64 + 1;
        Ok(project)
    }

    /// Import a MUE2S multi-track container and its referenced E2S score files.
    pub fn import_mue2s(path: &Path) -> Result<Self, String> {
        let sources = easy2sound::mue2s::parse_mue2s(path).map_err(|e| format!("读取 .mue2s 失败: {e}"))?;
        if sources.is_empty() { return Err(".mue2s 中没有音轨".into()); }
        let mut project = Self::empty();
        project.name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "Imported MUE2S".into());
        let mut tracks = Vec::with_capacity(sources.len());
        for source in sources {
            let ext = source.file.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg" | "m4a" | "aac" | "aiff") {
                let index = project.add_audio_track(&source.file);
                project.audio_tracks[index].name = source.name;
                project.audio_tracks[index].volume_db = if source.volume > 0.0 { 20.0 * source.volume.log10() } else { -90.0 };
                continue;
            }
            let score = easy2sound::e2s::parse_e2s_file(&source.file)
                .map_err(|e| format!("读取音轨 {} 失败: {e}", source.file.display()))?;            if tracks.is_empty() { project.bpm = score.tempo.max(20.0); }
            let is_first_vocal_track = tracks.is_empty();
            let mut track = Track::default();
            track.name = source.name;
            track.segment_cuts = source.segment_cuts;
            track.singer_name = score.singer;
            track.volume_db = if source.volume > 0.0 { 20.0 * source.volume.log10() } else { -90.0 };
            let mut tick = 0i64;
            for n in score.notes {
                if is_first_vocal_track {
                    if let Some(bpm) = n.tempo {
                        if (bpm - project.bpm_at_tick(tick)).abs() > 0.01 {
                            project.set_tempo_at_tick(tick, bpm);
                        }
                    }
                }
                let dur = (n.length.max(1) as i64 * project.resolution / 480).max(1);
                let lyric = if n.lyric.trim().is_empty() { n.phoneme.clone() } else { n.lyric.clone() };
                let mut note = Note::new_default(
                    project.next_note_id, tick, dur,
                    n.note_num.unwrap_or_else(|| easy2sound::e2s::note_name_to_midi(&n.pitch)),
                    lyric,
                );
                note.phoneme = if n.extra.contains_key("phoneme") { n.phoneme.clone() } else { String::new() };
                note.dynamics = n.volume.clamp(0.0, 200.0);
                note.velocity = n.velocity.clamp(0, 200) as f32;
                note.breath_hb = 100.0 + n.breath.clamp(0.0, 100.0);
                note.tension_ht = n.tension.clamp(-100.0, 100.0);
                note.gender_g = n.gender.clamp(-100.0, 100.0);
                note.vibrato = parse_e2s_vibrato(&n.vibrato, &n);
                note.pitch_points = parse_e2s_pitch_points(&n, score.tempo);
                track.notes.push(note);
                project.next_note_id += 1;
                tick += dur;
            }
            tracks.push(track);
        }
        project.tracks = tracks;
        Ok(project)
    }

    /// Save all voice and audio tracks in one native multi-track .e2s file.
    pub fn save_e2s(&self, path: &Path) -> Result<(), String> {
        let mut output = easy2sound::e2s::E2sProject::default();
        output.singer = self.tracks.first().map(|track| track.singer_name.clone()).unwrap_or_default();
        output.tempo = self.bpm;
        for track in &self.tracks {
            let mut saved_track = easy2sound::e2s::E2sTrack {
                name: track.name.clone(),
                singer: track.singer_name.clone(),
                phonemer: track.phonemer_path.clone(),
                volume: 10.0f32.powf(track.volume_db / 20.0),
                pan: track.pan,
                mute: track.mute,
                solo: track.solo,
                segment_cuts: track.segment_cuts.clone(),
                ..Default::default()
            };
            let mut ordered = track.notes.iter().collect::<Vec<_>>();
            ordered.sort_by_key(|n| (n.pos_tick, n.id));
            let mut cursor_tick = 0i64;
            let mut previous_tempo = self.bpm;
            for note in ordered {
                let start_tick = note.pos_tick.max(0);
                let note_tempo = self.bpm_at_tick(start_tick);
                let tempo_override = if (note_tempo - previous_tempo).abs() > 0.01 {
                    previous_tempo = note_tempo;
                    Some(note_tempo)
                } else {
                    None
                };
                let gap = start_tick.saturating_sub(cursor_tick);
                if gap > 0 {
                    saved_track.notes.push(easy2sound::e2s::Note {
                        lyric: "sil".into(),
                        length: gap.min(i32::MAX as i64) as i32,
                        ..Default::default()
                    });
                }

                let dur = note.dur_tick.max(1).min(i32::MAX as i64) as i32;
                let mut xs = Vec::new();
                let mut ys = Vec::new();
                for point in &note.pitch_points {
                    let tick = point.x_ms * self.bpm.max(1.0) / 60_000.0 * self.resolution as f32;
                    xs.push(tick);
                    ys.push(point.y_cents);
                }
                let note_end_tick = start_tick.saturating_add(dur as i64);
                for (&tick, &cents) in track.pitch_curve.range(start_tick..=note_end_tick) {
                    let x_ms = (tick - start_tick) as f32 * 60_000.0 / (self.bpm.max(1.0) * self.resolution as f32);
                    xs.push(x_ms * self.bpm.max(1.0) / 60_000.0 * self.resolution as f32);
                    ys.push(cents);
                }
                let mut points = xs.into_iter().zip(ys).collect::<Vec<_>>();
                points.sort_by(|a, b| a.0.total_cmp(&b.0));

                let mut saved = easy2sound::e2s::Note {
                    pitch: midi_to_name(note.tone),
                    note_num: Some(note.tone),
                    length: dur,
                    lyric: note.lyric.clone(),
                    tempo: tempo_override,
                    phoneme: note.phoneme.clone(),
                    velocity: note.velocity.round().clamp(0.0, 400.0) as i32,
                    volume: note.dynamics,
                    breath: (note.breath_hb - 100.0).clamp(0.0, 100.0),
                    tension: note.tension_ht,
                    gender: note.gender_g,
                    vibrato: if note.vibrato.end_pct > note.vibrato.start_pct {
                        format!("{:.2},{:.2},{:.3},{:.2},{:.2},{:.2},{:.2}", note.vibrato.start_pct, note.vibrato.end_pct, note.vibrato.frequency_hz, note.vibrato.depth_cents, note.vibrato.fade_in_pct, note.vibrato.fade_out_pct, note.vibrato.shift_pct)
                    } else { String::new() },
                    ..Default::default()
                };
                if !points.is_empty() {
                    saved.pt_x = points.iter().map(|(x, _)| format!("{x:.2}")).collect::<Vec<_>>().join(",");
                    saved.pt_y = points.iter().map(|(_, y)| format!("{y:.2}")).collect::<Vec<_>>().join(",");
                }
                saved_track.notes.push(saved);
                cursor_tick = cursor_tick.max(start_tick.saturating_add(dur as i64));
            }
            output.tracks.push(saved_track);
        }
        for track in &self.audio_tracks {
            output.tracks.push(easy2sound::e2s::E2sTrack {
                name: track.name.clone(),
                file: Some(PathBuf::from(&track.file_path)),
                volume: 10.0f32.powf(track.volume_db / 20.0),
                pan: track.pan,
                offset_ms: track.offset_ms,
                mute: track.mute,
                solo: track.solo,
                ..Default::default()
            });
        }
        easy2sound::e2s::write_e2s_file(path, &output).map_err(|e| format!("保存工程失败: {e}"))
    }

    /// Compatibility alias for callers that used the former MUE2S save method.
    pub fn save_mue2s(&self, path: &Path) -> Result<(), String> {
        self.save_e2s(path)
    }

}

fn parse_e2s_vibrato(raw: &str, note: &easy2sound::e2s::Note) -> Vibrato {
    let values: Vec<f32> = raw.split(',').filter_map(|part| part.trim().parse().ok()).collect();
    if values.len() >= 7 {
        let start = values[0].clamp(0.0, 100.0);
        let end = values[1].clamp(start, 100.0);
        let frequency = values[2].clamp(1.0, 15.0);
        return Vibrato {
            start_pct: start,
            end_pct: end,
            frequency_hz: frequency,
            length_pct: end - start,
            period_ms: 1000.0 / frequency,
            depth_cents: values[3].clamp(0.0, 200.0),
            fade_in_pct: values[4].clamp(0.0, 100.0),
            fade_out_pct: values[5].clamp(0.0, 100.0),
            shift_pct: values[6].clamp(0.0, 100.0),
        };
    }
    if values.len() >= 3 {
        let length = values[0].clamp(0.0, 100.0);
        let period = values[1].clamp(5.0, 500.0);
        return Vibrato {
            start_pct: 100.0 - length,
            end_pct: 100.0,
            frequency_hz: 1000.0 / period,
            length_pct: length,
            period_ms: period,
            depth_cents: values[2].clamp(0.0, 200.0),
            fade_in_pct: values.get(3).copied().unwrap_or(15.0).clamp(0.0, 100.0),
            fade_out_pct: values.get(4).copied().unwrap_or(15.0).clamp(0.0, 100.0),
            shift_pct: values.get(5).copied().unwrap_or(0.0).clamp(0.0, 100.0),
        };
    }
    if let (Ok(start), Ok(end), Ok(raw_hz), Ok(depth)) = (
        note.vib_start.parse::<f32>(), note.vib_end.parse::<f32>(),
        note.vib_hz.parse::<f32>(), note.vib_hard.parse::<f32>(),
    ) {
        let start_pct = (start / note.length.max(1) as f32 * 100.0).clamp(0.0, 100.0);
        let end_pct = (end / note.length.max(1) as f32 * 100.0).clamp(start_pct, 100.0);
        let frequency_hz = if raw_hz > 0.0 { (raw_hz / 10.0).clamp(1.0, 15.0) } else { 1000.0 / 175.0 };
        return Vibrato {
            start_pct,
            end_pct,
            frequency_hz,
            length_pct: end_pct - start_pct,
            period_ms: 1000.0 / frequency_hz,
            depth_cents: depth.clamp(0.0, 200.0),
            ..Vibrato::default()
        };
    }
    Vibrato::default()
}

fn parse_e2s_pitch_points(note: &easy2sound::e2s::Note, bpm: f32) -> Vec<PitchPoint> {
    let xs: Vec<f32> = note.pt_x.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    let ys: Vec<f32> = note.pt_y.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    if !xs.is_empty() && xs.len() == ys.len() {
        return xs.into_iter().zip(ys).map(|(tick, y)| PitchPoint {
            x_ms: easy2sound::e2s::ticks_to_ms(tick, bpm),
            y_cents: y,
            shape: "io".into(),
        }).collect();
    }
    if let Some(cents) = easy2sound::e2s::decode_pitch_string(&note.pitch_string) {
        return cents.into_iter().enumerate().step_by(4).map(|(idx, y)| PitchPoint {
            x_ms: easy2sound::e2s::ticks_to_ms((idx * 5) as f32, bpm),
            y_cents: y,
            shape: "io".into(),
        }).collect();
    }
    Note::default_pitch_points()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tempo_map_piecewise_roundtrip() {
        let mut p = Project::empty();
        p.bpm = 120.0;
        p.resolution = 480;
        // 4 beats (1920 ticks) at 120 BPM = 2000ms
        p.set_tempo_at_tick(1920, 60.0);
        assert!((p.tick_to_ms(1920) - 2000.0).abs() < 0.1);
        // Next 2 beats (960 ticks) at 60 BPM = +2000ms -> 4000ms total
        assert!((p.tick_to_ms(2880) - 4000.0).abs() < 0.1);
        assert_eq!(p.ms_to_tick(2000.0), 1920);
        assert_eq!(p.ms_to_tick(4000.0), 2880);
        // Changing base BPM at tick 0 preserves later markers.
        p.set_tempo_at_tick(0, 240.0);
        assert_eq!(p.tempo_map.len(), 1);
        assert!((p.tick_to_ms(1920) - 1000.0).abs() < 0.1);
        assert!((p.tick_to_ms(2880) - 3000.0).abs() < 0.1);
    }

    #[test]
    fn param_curve_eval_and_erase() {
        let mut c = BTreeMap::new();
        Track::draw_curve_stroke(&mut c, 0, 50.0, 100, 150.0, 0.0, 200.0);
        assert!((Track::eval_curve_opt(&c, 50.0).unwrap() - 100.0).abs() < 0.01);
        assert!((Track::sample_curve_mean(&c, 0, 100).unwrap() - 100.0).abs() < 0.01);
        assert!(Track::eval_curve_opt(&c, 200.0).is_none());
        Track::erase_curve_range(&mut c, 0, 100);
        assert!(c.is_empty());
    }
}
