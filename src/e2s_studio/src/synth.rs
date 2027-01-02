// 精确 UTAU ClassicRenderer/Wavtool 几何渲染规划、stp 裁剪、表情参数 Flags、多轨立体声混音与后台 GPU 合成线程
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use e2s_engine::resampler::RenderArgs;
use e2s_engine::Engine;

use crate::phonemizer::resolve_track_notes;
use crate::project::{tick_to_ms, Note, Project, Track};
use crate::voicebank::{OtoEntry, Voicebank};

const MAX_NOTE_CACHE: usize = 600;

#[derive(Clone, Debug)]
pub struct NoteRenderPlan {
    pub cache_key: u64,
    pub note_id: u64,
    pub alias: String,
    pub oto: OtoEntry,
    pub pitch: i32,
    pub velocity: f32,
    pub note_gain: f32,
    pub prev_note_gain: f32,
    pub dyn_env: Option<Vec<(f32, f32)>>,
    pub connected_prev: bool,
    pub xfade_pitch_midi: f32,
    pub flags: String,
    pub note_start_ms: f32,
    pub note_dur_ms: f32,
    pub raw_preutter_ms: f32,
    pub effective_preutter_ms: f32,
    pub stp_ms: f32,
    pub clip_start_ms: f32,
    pub clip_end_ms: f32,
    pub clip_dur_ms: f32,
    pub fade_in_ms: f32,
    pub fade_out_ms: f32,
    pub fade_in_connected: bool,
    pub fade_out_connected: bool,
    pub total_render_ms: f32,
    pub pitchbend: Vec<i32>,
    pub tempo: f32,
}

#[derive(Clone)]
pub struct RenderedNoteClip {
    pub pcm: Arc<Vec<f32>>,
    pub stp_ms: f32,
    pub clip_start_ms: f32,
    pub clip_dur_ms: f32,
    pub fade_in_ms: f32,
    pub fade_out_ms: f32,
    pub note_gain: f32,
    pub prev_note_gain: f32,
    pub dyn_env: Option<Vec<(f32, f32)>>,
    pub gain_ramp_ms: f32,
    pub phase_shift_samp: isize,
    pub fade_in_corr: f32,
    pub fade_out_corr: f32,
    pub fade_in_connected: bool,
    pub fade_out_connected: bool,
}

pub const AUDIO_TRACK_KEY_BIT: u64 = 1 << 63;

pub struct TrackSynthPlan {
    pub track_key: u64,
    pub plans: Vec<NoteRenderPlan>,
    pub gain: f32,
    pub pan: f32,
}

#[derive(Clone)]
pub struct AudioTrackMixItem {
    pub track_key: u64,
    pub pcm_stereo: Arc<Vec<f32>>,
    pub offset_ms: f32,
    pub gain: f32,
    pub pan: f32,
}

/// 根据音符控制点、snap_first 与颤音生成单点音高偏移（cents）
pub fn eval_pitch_offset_cents(
    note: &Note,
    prev_tone: Option<i32>,
    t_note_ms: f32,
    note_dur_ms: f32,
) -> f32 {
    let mut cents = 0.0f32;
    let pts = &note.pitch_points;
    if !pts.is_empty() {
        let first_y = if note.snap_first && pts[0].x_ms < 0.0 && pts[0].y_cents.abs() < 1e-3 {
            if let Some(pt) = prev_tone {
                ((pt - note.tone) as f32 * 100.0).clamp(-1200.0, 1200.0)
            } else {
                pts[0].y_cents
            }
        } else {
            pts[0].y_cents
        };

        if t_note_ms <= pts[0].x_ms {
            cents = first_y;
        } else if t_note_ms >= pts[pts.len() - 1].x_ms {
            cents = pts[pts.len() - 1].y_cents;
        } else {
            for (idx, w) in pts.windows(2).enumerate() {
                let a = &w[0];
                let b = &w[1];
                let ay = if idx == 0 { first_y } else { a.y_cents };
                if t_note_ms >= a.x_ms && t_note_ms <= b.x_ms {
                    let span = (b.x_ms - a.x_ms).max(1e-4);
                    let u = ((t_note_ms - a.x_ms) / span).clamp(0.0, 1.0);
                    let shaped = match a.shape.as_str() {
                        "l" => u,
                        "i" => 1.0 - (u * std::f32::consts::FRAC_PI_2).cos(),
                        "o" => (u * std::f32::consts::FRAC_PI_2).sin(),
                        _ => 0.5 * (1.0 - (std::f32::consts::PI * u).cos()),
                    };
                    cents = ay + (b.y_cents - ay) * shaped;
                    break;
                }
            }
        }
    }

    let v = &note.vibrato;
    if v.end_pct > v.start_pct && v.depth_cents.abs() > 0.5 && v.frequency_hz > 0.0 && note_dur_ms > 40.0 {
        let vib_start = note_dur_ms * (v.start_pct / 100.0).clamp(0.0, 1.0);
        let vib_end = note_dur_ms * (v.end_pct / 100.0).clamp(0.0, 1.0);
        let vib_dur = (vib_end - vib_start).max(0.0);
        if vib_dur > 0.0 && t_note_ms >= vib_start && t_note_ms <= vib_end {
            let local = t_note_ms - vib_start;
            let fade_in_ms = (vib_dur * (v.fade_in_pct / 100.0)).max(1.0);
            let fade_out_ms = (vib_dur * (v.fade_out_pct / 100.0)).max(1.0);
            let env_in = (local / fade_in_ms).clamp(0.0, 1.0);
            let env_out = ((vib_dur - local) / fade_out_ms).clamp(0.0, 1.0);
            let env = env_in.min(env_out);
            let phase = 2.0 * std::f32::consts::PI * (local * v.frequency_hz / 1000.0 + v.shift_pct / 100.0);
            cents += v.depth_cents * env * phase.sin();
        }
    }

    cents.clamp(-2048.0, 2047.0)
}

/// 叠加音轨级自由音高偏移曲线（`track.pitch_curve`）后的总音高偏移（cents）
pub fn eval_total_pitch_offset_cents(
    track: &Track,
    note: &Note,
    prev_tone: Option<i32>,
    t_note_ms: f32,
    note_dur_ms: f32,
    bpm: f32,
    resolution: i64,
) -> f32 {
    let base = eval_pitch_offset_cents(note, prev_tone, t_note_ms, note_dur_ms);
    let abs_tick = note.pos_tick as f32 + t_note_ms * bpm * resolution as f32 / 60000.0;
    let dev = track.eval_pitch_dev_cents(abs_tick);
    (base + dev).clamp(-2048.0, 2047.0)
}

fn is_rest_note(note: &Note) -> bool {
    crate::project::is_sil_note(note) || matches!(note.lyric.trim(), "" | "R" | "r" | "・")
}

/// 连续音高曲线评估（相邻连接音符间平滑过渡，边界处数学连续零断层）
pub fn eval_connected_base_pitch_cents(
    notes: &[Note],
    note_idx: usize,
    t_note_ms: f32,
    bpm: f32,
    resolution: i64,
) -> f32 {
    let Some(note) = notes.get(note_idx) else {
        return 0.0;
    };
    let prev_tone = if note_idx > 0 {
        let pn = &notes[note_idx - 1];
        if !is_rest_note(pn) {
            let gap_ms = tick_to_ms(note.pos_tick - (pn.pos_tick + pn.dur_tick), bpm, resolution);
            if gap_ms <= 150.0 { Some(pn.tone) } else { None }
        } else {
            None
        }
    } else {
        None
    };
    let note_dur_ms = tick_to_ms(note.dur_tick, bpm, resolution).max(20.0);
    let base = eval_pitch_offset_cents(note, prev_tone, t_note_ms, note_dur_ms);

    if let Some(next_note) = notes.get(note_idx + 1) {
        if !is_rest_note(next_note) {
            let gap_next_ms = tick_to_ms(
                next_note.pos_tick - (note.pos_tick + note.dur_tick),
                bpm,
                resolution,
            );
            if gap_next_ms <= 150.0 {
                let first_x = next_note.pitch_points.first().map(|p| p.x_ms).unwrap_or(0.0);
                let next_rel_ms = t_note_ms - tick_to_ms(next_note.pos_tick - note.pos_tick, bpm, resolution);
                if first_x < -0.5 && next_rel_ms > first_x {
                    let next_dur_ms = tick_to_ms(next_note.dur_tick, bpm, resolution).max(20.0);
                    let next_in_curr = (next_note.tone - note.tone) as f32 * 100.0
                        + eval_pitch_offset_cents(next_note, Some(note.tone), next_rel_ms, next_dur_ms);
                    let next_start_in_curr = (next_note.tone - note.tone) as f32 * 100.0
                        + eval_pitch_offset_cents(next_note, Some(note.tone), first_x, next_dur_ms);
                    let u = ((next_rel_ms - first_x) / (-first_x).max(1.0)).clamp(0.0, 1.0);
                    if next_start_in_curr.abs() <= 5.0 {
                        return (next_in_curr + base * (1.0 - u)).clamp(-2048.0, 2047.0);
                    } else {
                        return (base * (1.0 - u) + next_in_curr * u).clamp(-2048.0, 2047.0);
                    }
                }
            }
        }
    }

    base
}

/// 连续基础音高 + 音轨级自由音高偏移（`track.pitch_curve`）
pub fn eval_connected_total_pitch_cents(
    track: &Track,
    note_idx: usize,
    t_note_ms: f32,
    bpm: f32,
    resolution: i64,
) -> f32 {
    let Some(note) = track.notes.get(note_idx) else {
        return 0.0;
    };
    let base = eval_connected_base_pitch_cents(&track.notes, note_idx, t_note_ms, bpm, resolution);
    let abs_tick = note.pos_tick as f32 + t_note_ms * bpm * resolution as f32 / 60000.0;
    let dev = track.eval_pitch_dev_cents(abs_tick);
    (base + dev).clamp(-2048.0, 2047.0)
}

/// 查询指定 tick 对应的基础绝对音高（cents，含连续衔接与颤音，不含自由音高偏移）
pub fn base_abs_pitch_cents_at_tick(
    track: &Track,
    tick: i64,
    bpm: f32,
    resolution: i64,
) -> Option<f32> {
    if track.notes.is_empty() {
        return None;
    }
    let idx = track
        .notes
        .iter()
        .position(|n| n.pos_tick <= tick && tick <= n.pos_tick + n.dur_tick)
        .or_else(|| {
            track
                .notes
                .iter()
                .position(|n| n.pos_tick > tick && tick_to_ms(n.pos_tick - tick, bpm, resolution) <= 180.0)
        })
        .or_else(|| {
            track
                .notes
                .iter()
                .rposition(|n| tick > n.pos_tick + n.dur_tick && tick_to_ms(tick - (n.pos_tick + n.dur_tick), bpm, resolution) <= 80.0)
        })?;
    let note = &track.notes[idx];
    let t_note_ms = tick_to_ms(tick - note.pos_tick, bpm, resolution);
    Some(note.tone as f32 * 100.0 + eval_connected_base_pitch_cents(&track.notes, idx, t_note_ms, bpm, resolution))
}

/// 评估音轨在任意全局时刻 t_global_ms 处的绝对音高（cents，确保交叉淡化重叠期内前后两音符 F0 完全一致）
pub fn eval_track_abs_pitch_cents_at_ms(
    track: &Track,
    t_global_ms: f32,
    bpm: f32,
    resolution: i64,
    fallback_note_idx: usize,
) -> f32 {
    let notes = &track.notes;
    if notes.is_empty() {
        return 0.0;
    }

    let mut owner_idx = fallback_note_idx.min(notes.len() - 1);
    let mut found = false;
    let mut prev_active: Option<usize> = None;

    for (idx, n) in notes.iter().enumerate() {
        if is_rest_note(n) {
            continue;
        }
        let s = tick_to_ms(n.pos_tick, bpm, resolution);
        let e = s + tick_to_ms(n.dur_tick, bpm, resolution);
        if t_global_ms >= s && t_global_ms <= e {
            owner_idx = idx;
            found = true;
            break;
        }
        if t_global_ms < s {
            if let Some(p_idx) = prev_active {
                let p_end = tick_to_ms(notes[p_idx].pos_tick + notes[p_idx].dur_tick, bpm, resolution);
                if (s - p_end) <= 150.0 {
                    owner_idx = idx;
                    found = true;
                    break;
                }
                // 存在休止间隙（>150ms）：若正在渲染上一音符尾音，严禁跳转到下一音符音高！
                if fallback_note_idx == p_idx {
                    owner_idx = p_idx;
                    found = true;
                    break;
                }
            }
            // 仅在渲染下一音符自身先行段时允许吸附其前导滑音
            if fallback_note_idx == idx && (s - t_global_ms) <= 260.0 {
                owner_idx = idx;
                found = true;
            }
            break;
        }
        prev_active = Some(idx);
    }

    if !found {
        owner_idx = fallback_note_idx.min(notes.len() - 1);
    }
    let owner = &notes[owner_idx];
    let owner_start_ms = tick_to_ms(owner.pos_tick, bpm, resolution);
    let t_owner_ms = t_global_ms - owner_start_ms;
    owner.tone as f32 * 100.0
        + eval_connected_total_pitch_cents(track, owner_idx, t_owner_ms, bpm, resolution)
}

/// 生成与 resampler offset 严格对齐的 UTAU pitchbend 序列（采样全局统一 F0，交叉淡化零拍频失谐）
pub fn build_pitchbend_cents(
    track: &Track,
    note_idx: usize,
    bpm: f32,
    resolution: i64,
    total_render_ms: f32,
    raw_preutter_ms: f32,
) -> Vec<i32> {
    let step_ms = (60000.0 / (bpm.max(20.0) * 96.0)).max(1.0);
    let n = ((total_render_ms / step_ms).ceil() as usize + 1).max(2);
    let note = &track.notes[note_idx];
    let note_start_ms = tick_to_ms(note.pos_tick, bpm, resolution);
    let base_abs = note.tone as f32 * 100.0;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t_render_ms = i as f32 * step_ms;
        let t_global_ms = note_start_ms - raw_preutter_ms + t_render_ms;
        let abs_c = eval_track_abs_pitch_cents_at_ms(track, t_global_ms, bpm, resolution, note_idx);
        out.push((abs_c - base_abs).round().clamp(-2048.0, 2047.0) as i32);
    }
    out
}

fn hash_note_plan(
    dsp_sig: u64,
    oto: &OtoEntry,
    pitch: i32,
    velocity: f32,
    flags: &str,
    total_ms: i32,
    tempo: f32,
    pitchbend: &[i32],
) -> u64 {
    let mut h = DefaultHasher::new();
    dsp_sig.hash(&mut h);
    oto.wav_path.hash(&mut h);
    oto.offset.to_bits().hash(&mut h);
    oto.consonant.to_bits().hash(&mut h);
    oto.cutoff.to_bits().hash(&mut h);
    pitch.hash(&mut h);
    velocity.to_bits().hash(&mut h);
    flags.hash(&mut h);
    total_ms.hash(&mut h);
    tempo.to_bits().hash(&mut h);
    pitchbend.hash(&mut h);
    h.finish()
}

pub fn split_color_spec(color_spec: &str) -> (&str, &str) {
    if let Some((p, s)) = color_spec.split_once('\t') {
        (p, s)
    } else {
        ("", color_spec)
    }
}

pub fn build_track_render_plans(
    project: &Project,
    track_idx: usize,
    vb: &Voicebank,
    dsp_sig: u64,
    only_note_ids: Option<&[u64]>,
) -> Vec<NoteRenderPlan> {
    let Some(track) = project.tracks.get(track_idx) else {
        return Vec::new();
    };
    let (cp, cs) = split_color_spec(&track.color_override);
    let resolved = resolve_track_notes(&track.notes, vb, project.bpm, project.resolution, cp, cs);

    let active_indices: Vec<usize> = resolved
        .iter()
        .enumerate()
        .filter(|(_, rn)| !rn.is_rest && rn.oto.is_some())
        .map(|(i, _)| i)
        .collect();
    let m = active_indices.len();
    if m == 0 {
        return Vec::new();
    }

    let mut note_start = vec![0.0f32; m];
    let mut note_dur = vec![0.0f32; m];
    let mut raw_pre = vec![0.0f32; m];
    let mut raw_ovr = vec![0.0f32; m];
    let mut eff_pre = vec![0.0f32; m];
    let mut eff_ovr = vec![0.0f32; m];
    let mut stp_ms = vec![0.0f32; m];

    for k in 0..m {
        let i = active_indices[k];
        let note = &track.notes[i];
        let oto = resolved[i].oto.as_ref().unwrap();
        let n_start = project.tick_to_ms(note.pos_tick).max(0.0);
        let n_end = project.tick_to_ms(note.pos_tick + note.dur_tick);
        note_start[k] = n_start;
        note_dur[k] = (n_end - n_start).max(40.0);
        let vel_scale = 2.0f32.powf(1.0 - note.velocity.clamp(0.0, 200.0) / 100.0);
        raw_pre[k] = note
            .preutter_override_ms
            .map(|v| v.max(0.0))
            .unwrap_or_else(|| oto.preutterance.max(0.0) * vel_scale);
        raw_ovr[k] = note
            .overlap_override_ms
            .map(|v| v.max(0.0))
            .unwrap_or_else(|| oto.overlap.max(0.0) * vel_scale);
    }

    for k in 0..m {
        if k == 0 {
            eff_pre[0] = raw_pre[0].min(note_start[0]);
            let factor = if raw_pre[0] > 1e-3 {
                eff_pre[0] / raw_pre[0]
            } else {
                1.0
            };
            eff_ovr[0] = (raw_ovr[0] * factor).clamp(0.0, eff_pre[0] * 0.85);
        } else {
            let prev_end = note_start[k - 1] + note_dur[k - 1];
            let gap = note_start[k] - prev_end;
            if gap < 60.0 {
                // 标准 UTAU/OpenUtau 连续音 (pre - ovr) 缩放规则：最大限度保留短音符前的 VCV 辅音过渡
                let prev_span = (note_start[k] - note_start[k - 1]).max(20.0);
                let max_net = (prev_span * 0.52).max(15.0);
                let net_adv = (raw_pre[k] - raw_ovr[k]).max(0.0);
                let scale_net = if net_adv > max_net { max_net / net_adv } else { 1.0 };
                let scale_abs = if raw_pre[k] > prev_span * 0.85 {
                    (prev_span * 0.85) / raw_pre[k]
                } else {
                    1.0
                };
                let scale_zero = if raw_pre[k] > note_start[k] && raw_pre[k] > 1e-3 {
                    note_start[k] / raw_pre[k]
                } else {
                    1.0
                };
                let factor = scale_net.min(scale_abs).min(scale_zero);
                eff_pre[k] = (raw_pre[k] * factor).max(0.0);
                eff_ovr[k] = (raw_ovr[k] * factor).clamp(0.0, eff_pre[k] * 0.85);
            } else {
                let max_pre = (gap + 20.0).min(note_start[k]);
                eff_pre[k] = raw_pre[k].min(max_pre);
                let factor = if raw_pre[k] > 1e-3 {
                    eff_pre[k] / raw_pre[k]
                } else {
                    1.0
                };
                eff_ovr[k] = (raw_ovr[k] * factor).clamp(0.0, eff_pre[k] * 0.85);
            }
        }
        stp_ms[k] = track.notes[active_indices[k]]
            .stp_override_ms
            .map(|v| v.max(0.0))
            .unwrap_or_else(|| (raw_pre[k] - eff_pre[k]).max(0.0));
    }

    let mut clip_start = vec![0.0f32; m];
    let mut clip_end = vec![0.0f32; m];
    let mut fade_in = vec![0.0f32; m];
    let mut fade_out = vec![0.0f32; m];
    let mut connected_prev = vec![false; m];
    let mut connected_next = vec![false; m];

    for k in 0..m {
        clip_start[k] = (note_start[k] - eff_pre[k]).max(0.0);
    }
    for k in 0..m {
        let conn_next = k + 1 < m && clip_start[k + 1] < note_start[k] + note_dur[k] + 20.0;
        connected_next[k] = conn_next;
        if conn_next {
            let next_lyric = track.notes[active_indices[k + 1]].lyric.trim();
            let next_is_melisma = matches!(next_lyric, "-" | "+" | "ー" | "—" | "~" | "～");
            let max_xf = (note_dur[k] * 0.55).max(12.0);
            let raw_xf = if next_is_melisma {
                (eff_ovr[k + 1] * 1.25).min(eff_pre[k + 1] * 0.80)
            } else {
                eff_ovr[k + 1]
            };
            let xf_next = raw_xf.clamp(12.0, max_xf);
            clip_end[k] = (clip_start[k + 1] + xf_next).max(clip_start[k] + 30.0);
            fade_out[k] = (clip_end[k] - clip_start[k + 1]).max(10.0);
            connected_prev[k + 1] = true;
        } else {
            // 乐句尾音自然释放（60~95ms 柔和收尾，绝不截断在 25ms）
            let avail_tail = if k + 1 < m {
                (clip_start[k + 1] - (note_start[k] + note_dur[k])).max(20.0)
            } else {
                85.0
            };
            let tail_ext = avail_tail.min(55.0);
            clip_end[k] = note_start[k] + note_dur[k] + tail_ext;
            let rel_max = (note_dur[k] * 0.45 + tail_ext).max(52.0);
            fade_out[k] = (tail_ext + 32.0).clamp(52.0, rel_max).min(95.0);
        }
        fade_in[k] = if k > 0 && connected_prev[k] {
            fade_out[k - 1]
        } else {
            eff_ovr[k].clamp(8.0, 28.0)
        };
    }

    let mut plans = Vec::with_capacity(m);
    for k in 0..m {
        let i = active_indices[k];
        let note = &track.notes[i];
        if let Some(filter) = only_note_ids {
            if !filter.contains(&note.id) {
                continue;
            }
        }
        let oto = resolved[i].oto.clone().unwrap();
        let clip_dur_ms = (clip_end[k] - clip_start[k]).max(25.0);
        // 额外留出 50ms 尾余量，保证相位微调向后偏移 ~5ms 时不越界截断
        let total_render_ms = (stp_ms[k] + clip_dur_ms + 50.0).ceil();

        let note_bpm = project.bpm_at_tick(note.pos_tick);
        let pb = build_pitchbend_cents(track, i, note_bpm, project.resolution, total_render_ms, raw_pre[k]);
        let t0 = note.pos_tick;
        let t1 = note.pos_tick + note.dur_tick;
        let bre_ov = Track::sample_curve_mean(&track.bre_curve, t0, t1);
        let ten_ov = Track::sample_curve_mean(&track.ten_curve, t0, t1);
        let gen_ov = Track::sample_curve_mean(&track.gen_curve, t0, t1);
        let flags = note.effective_flags_with_expr(&track.flags, bre_ov, ten_ov, gen_ov);
        let note_gain = (note.dynamics / 100.0).clamp(0.05, 2.0);
        let dyn_env = if !track.dyn_curve.is_empty() {
            let steps = 20usize;
            let mut hit = false;
            let mut env = Vec::with_capacity(steps + 1);
            for s in 0..=steps {
                let u = s as f32 / steps as f32;
                let ms = clip_start[k] + clip_dur_ms * u;
                let tick = project.ms_to_tick(ms) as f32;
                let g = if let Some(v) = Track::eval_curve_opt(&track.dyn_curve, tick) {
                    hit = true;
                    (v / 100.0).clamp(0.0, 2.5)
                } else {
                    note_gain
                };
                env.push((clip_dur_ms * u, g));
            }
            if hit { Some(env) } else { None }
        } else {
            None
        };
        let prev_note_gain = if k > 0 && connected_prev[k] {
            (track.notes[active_indices[k - 1]].dynamics / 100.0).clamp(0.05, 2.0)
        } else {
            note_gain
        };
        let local_note_start_ms = tick_to_ms(note.pos_tick, note_bpm, project.resolution);
        let local_clip_start_ms = local_note_start_ms + (clip_start[k] - note_start[k]);
        let xfade_pitch_midi = (eval_track_abs_pitch_cents_at_ms(
            track,
            local_clip_start_ms,
            note_bpm,
            project.resolution,
            i,
        ) / 100.0)
            .clamp(36.0, 96.0);
        let key = hash_note_plan(
            dsp_sig,
            &oto,
            note.tone,
            note.velocity,
            &flags,
            total_render_ms.round() as i32,
            note_bpm,
            &pb,
        );

        plans.push(NoteRenderPlan {
            cache_key: key,
            note_id: note.id,
            alias: resolved[i].alias.clone(),
            oto,
            pitch: note.tone,
            velocity: note.velocity,
            note_gain,
            prev_note_gain,
            dyn_env,
            connected_prev: connected_prev[k],
            xfade_pitch_midi,
            flags,
            note_start_ms: note_start[k],
            note_dur_ms: note_dur[k],
            raw_preutter_ms: raw_pre[k],
            effective_preutter_ms: eff_pre[k],
            stp_ms: stp_ms[k],
            clip_start_ms: clip_start[k],
            clip_end_ms: clip_end[k],
            clip_dur_ms,
            fade_in_ms: fade_in[k],
            fade_out_ms: fade_out[k],
            fade_in_connected: connected_prev[k],
            fade_out_connected: connected_next[k],
            total_render_ms,
            pitchbend: pb,
            tempo: project.bpm,
        });
    }

    plans
}

fn plan_to_render_args(plan: &NoteRenderPlan) -> RenderArgs {
    RenderArgs {
        in_file: plan.oto.wav_path.clone(),
        out_file: PathBuf::from("memory.wav"),
        pitch: plan.pitch,
        velocity: plan.velocity,
        flags: plan.flags.clone(),
        offset: plan.oto.offset,
        length: plan.total_render_ms.round().max(20.0) as i32,
        consonant: plan.oto.consonant,
        cutoff: plan.oto.cutoff,
        volume: 100.0,
        modulation: 0.0,
        tempo: plan.tempo,
        pitchbend: plan.pitchbend.clone(),
    }
}

/// 相关性自适应等响度淡入淡出增益（c=1 相位完全一致时线性相加，c=0 不相关时等功率相加，消除交叉淡化空洞凹陷）
#[inline]
fn adaptive_xfade_gain(u: f32, corr: f32) -> f32 {
    let w_in = 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
    let w_out = 1.0 - w_in;
    let c = corr.clamp(0.0, 1.0);
    let norm = (w_in * w_in + w_out * w_out + 2.0 * c * w_in * w_out).sqrt().max(1e-4);
    w_in / norm
}

/// Convergence 风格 1 周期内微观相位对齐：消除独立 HiFi-GAN 渲染相位差引起的空洞与梳状滤波
pub fn align_clip_pair_phase(
    prev: &RenderedNoteClip,
    curr: &RenderedNoteClip,
    sr: usize,
    xfade_pitch_midi: f32,
) -> (isize, f32) {
    let ov_n = (curr.fade_in_ms * sr as f32 / 1000.0).round() as usize;
    if ov_n < 32 || sr == 0 || prev.pcm.is_empty() || curr.pcm.is_empty() {
        return (0, 0.0);
    }
    let hz = e2s_engine::pitch::midi_to_hz(xfade_pitch_midi).clamp(100.0, 900.0);
    let period = ((sr as f32 / hz).round() as isize).clamp(48, 440);

    let prev_trim = ((prev.stp_ms * sr as f32 / 1000.0).round() as isize + prev.phase_shift_samp)
        .clamp(0, prev.pcm.len() as isize) as usize;
    let prev_len = (prev.clip_dur_ms * sr as f32 / 1000.0).round() as usize;
    let prev_end = (prev_trim + prev_len).min(prev.pcm.len());
    let prev_ov_start = prev_end.saturating_sub(ov_n);
    let a = &prev.pcm[prev_ov_start..prev_end];
    let win_len = a.len();
    if win_len < 32 {
        return (0, 0.0);
    }

    let base_trim = (curr.stp_ms * sr as f32 / 1000.0).round() as isize;
    let curr_len = (curr.clip_dur_ms * sr as f32 / 1000.0).round() as usize;
    if curr_len < win_len {
        return (0, 0.0);
    }

    // 仅比较重叠窗中间 80%（最多 2400 样本）
    let margin = (win_len / 10).min(120);
    let c0 = margin;
    let c1 = win_len.saturating_sub(margin).min(c0 + 2400);
    if c1 <= c0 + 16 {
        return (0, 0.0);
    }

    let mut ea = 0.0f64;
    for &x in &a[c0..c1] {
        ea += (x as f64) * (x as f64);
    }
    if ea < 1e-6 {
        return (0, 0.0);
    }

    let max_pos_by_buf = (curr.pcm.len() as isize) - base_trim - (c1 as isize);
    let min_lag = -(base_trim.min(period / 2));
    let max_lag = (period - (-min_lag)).max(period / 2).min(max_pos_by_buf);
    if max_lag < min_lag {
        return (0, 0.0);
    }

    let eval_corr = |lag: isize| -> f32 {
        let start_b = base_trim + lag;
        if start_b < 0 {
            return -1.0;
        }
        let sb = start_b as usize;
        if sb + c1 > curr.pcm.len() {
            return -1.0;
        }
        let b = &curr.pcm[sb + c0..sb + c1];
        let mut dot = 0.0f64;
        let mut eb = 0.0f64;
        for (&x, &y) in a[c0..c1].iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            eb += (y as f64) * (y as f64);
        }
        if eb < 1e-6 {
            return 0.0;
        }
        (dot / (ea * eb).sqrt()) as f32
    };

    // 粗搜（步长 2）+ 精搜（±2 样本）
    let mut best_lag = 0isize.clamp(min_lag, max_lag);
    let mut best_corr = eval_corr(best_lag);
    let mut lag = min_lag;
    while lag <= max_lag {
        let c = eval_corr(lag);
        if c > best_corr {
            best_corr = c;
            best_lag = lag;
        }
        lag += 2;
    }
    let fine_lo = (best_lag - 2).max(min_lag);
    let fine_hi = (best_lag + 2).min(max_lag);
    for l in fine_lo..=fine_hi {
        let c = eval_corr(l);
        if c > best_corr {
            best_corr = c;
            best_lag = l;
        }
    }

    (best_lag, best_corr.clamp(0.0, 1.0))
}

pub fn apply_track_phase_alignment(
    clips: &mut [RenderedNoteClip],
    plans: &[NoteRenderPlan],
    sr: usize,
) {
    let n = clips.len().min(plans.len());
    for k in 1..n {
        if plans[k].connected_prev {
            let (lag, corr) = align_clip_pair_phase(&clips[k - 1], &clips[k], sr, plans[k].xfade_pitch_midi);
            clips[k].phase_shift_samp = lag;
            clips[k].fade_in_corr = corr;
            clips[k - 1].fade_out_corr = corr;
        }
    }
}

fn make_rendered_clip(pcm_arc: Arc<Vec<f32>>, plan: &NoteRenderPlan) -> RenderedNoteClip {
    RenderedNoteClip {
        pcm: pcm_arc,
        stp_ms: plan.stp_ms,
        clip_start_ms: plan.clip_start_ms,
        clip_dur_ms: plan.clip_dur_ms,
        fade_in_ms: plan.fade_in_ms,
        fade_out_ms: plan.fade_out_ms,
        note_gain: plan.note_gain,
        prev_note_gain: plan.prev_note_gain,
        dyn_env: plan.dyn_env.clone(),
        gain_ramp_ms: if plan.connected_prev { plan.effective_preutter_ms } else { 0.0 },
        phase_shift_samp: 0,
        fade_in_corr: 0.0,
        fade_out_corr: 0.0,
        fade_in_connected: plan.fade_in_connected,
        fade_out_connected: plan.fade_out_connected,
    }
}

#[inline]
fn eval_dyn_env(env: &[(f32, f32)], t_ms: f32, fallback: f32) -> f32 {
    if env.is_empty() {
        return fallback;
    }
    if t_ms <= env[0].0 {
        return env[0].1;
    }
    let last = env[env.len() - 1];
    if t_ms >= last.0 {
        return last.1;
    }
    for w in env.windows(2) {
        if t_ms >= w[0].0 && t_ms <= w[1].0 {
            let span = (w[1].0 - w[0].0).max(1e-4);
            let u = ((t_ms - w[0].0) / span).clamp(0.0, 1.0);
            return w[0].1 + (w[1].1 - w[0].1) * u;
        }
    }
    fallback
}

/// 独奏句首/句尾自然淡入淡出曲线（无重叠时使用平滑释放，避免等功率增益抬高造成突兀收尾）
#[inline]
fn solo_release_gain(u: f32) -> f32 {
    let s = 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
    s * s.sqrt()
}

/// 精确 stp 裁剪 + 微观相位对齐 + 平滑 DYN + 自适应等响度交叉淡化混音
pub fn mix_rendered_notes(
    items: &[RenderedNoteClip],
    sr: usize,
    track_gain: f32,
    range_start_ms: f32,
) -> Vec<f32> {
    if items.is_empty() || sr == 0 {
        return Vec::new();
    }
    let mut max_end_samp = 0usize;
    for item in items {
        let place_ms = (item.clip_start_ms - range_start_ms).max(0.0);
        let s0 = (place_ms * sr as f32 / 1000.0).round() as usize;
        let len_samp = (item.clip_dur_ms * sr as f32 / 1000.0).round() as usize;
        max_end_samp = max_end_samp.max(s0 + len_samp);
    }
    let mut mix = vec![0.0f32; max_end_samp + (sr / 20)];
    let pi = std::f32::consts::PI;

    for item in items {
        let raw_n = item.pcm.len();
        if raw_n == 0 {
            continue;
        }
        let s_trim = ((item.stp_ms * sr as f32 / 1000.0).round() as isize + item.phase_shift_samp)
            .clamp(0, raw_n as isize) as usize;
        let target_len = (item.clip_dur_ms * sr as f32 / 1000.0).round() as usize;
        let s_end = (s_trim + target_len).min(raw_n);
        let sliced = &item.pcm[s_trim..s_end];
        let n = sliced.len();
        if n == 0 {
            continue;
        }

        let place_ms = (item.clip_start_ms - range_start_ms).max(0.0);
        let s0 = (place_ms * sr as f32 / 1000.0).round() as usize;
        let fade_in = ((item.fade_in_ms * sr as f32 / 1000.0).round() as usize).min(n);
        let fade_out = ((item.fade_out_ms * sr as f32 / 1000.0).round() as usize).min(n);
        let ramp_n = (item.gain_ramp_ms * sr as f32 / 1000.0).round() as usize;

        for (i, &sample) in sliced.iter().enumerate() {
            let mut g = if let Some(env) = &item.dyn_env {
                eval_dyn_env(env, i as f32 * 1000.0 / sr as f32, item.note_gain)
            } else if ramp_n > 0 && i < ramp_n {
                let ru = (i as f32 + 0.5) / ramp_n as f32;
                let s = 0.5 * (1.0 - (pi * ru).cos());
                item.prev_note_gain + (item.note_gain - item.prev_note_gain) * s
            } else {
                item.note_gain
            };
            if fade_in > 0 && i < fade_in {
                let u = (i as f32 + 0.5) / fade_in as f32;
                g *= if item.fade_in_connected {
                    adaptive_xfade_gain(u, item.fade_in_corr)
                } else {
                    0.5 * (1.0 - (pi * u).cos())
                };
            }
            let rem = n - 1 - i;
            if fade_out > 0 && rem < fade_out {
                let u = (rem as f32 + 0.5) / fade_out as f32;
                g *= if item.fade_out_connected {
                    adaptive_xfade_gain(u, item.fade_out_corr)
                } else {
                    solo_release_gain(u)
                };
            }
            if s0 + i < mix.len() {
                mix[s0 + i] += sample * g;
            }
        }
    }

    for v in &mut mix {
        *v *= track_gain;
    }

    let peak = mix.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    if peak > 0.92 {
        let k = 0.92 / peak;
        for v in &mut mix {
            *v *= k;
        }
    }
    mix
}

/// 多轨等功率声像立体声混音（输出交错 [L0, R0, L1, R1, ...]，pan=0 时左右等幅 1.0）
pub fn mix_tracks_stereo(
    tracks: &[(Vec<RenderedNoteClip>, f32, f32)],
    sr: usize,
    range_start_ms: f32,
) -> Vec<f32> {
    if tracks.is_empty() || sr == 0 {
        return Vec::new();
    }
    let mut monos = Vec::with_capacity(tracks.len());
    let mut max_len = 0usize;
    for (clips, gain, pan) in tracks {
        if clips.is_empty() {
            continue;
        }
        let m = mix_rendered_notes(clips, sr, *gain, range_start_ms);
        max_len = max_len.max(m.len());
        monos.push((m, *pan));
    }
    if max_len == 0 {
        return Vec::new();
    }
    let mut stereo = vec![0.0f32; max_len * 2];
    for (mono, pan) in monos {
        let angle = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
        let gl = angle.cos() * std::f32::consts::SQRT_2;
        let gr = angle.sin() * std::f32::consts::SQRT_2;
        for (i, &s) in mono.iter().enumerate() {
            stereo[i * 2] += s * gl;
            stereo[i * 2 + 1] += s * gr;
        }
    }
    let peak = stereo.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    if peak > 0.92 {
        let k = 0.92 / peak;
        for v in &mut stereo {
            *v *= k;
        }
    }
    stereo
}

/// 无状态软限幅（< 0.88 保持 100% 线性无失真，> 0.88 平滑 tanh 趋近 0.96），确保分片拼接零接缝误差
pub fn soft_ceiling_inplace(samples: &mut [f32]) {
    const THRESH: f32 = 0.88;
    const HEADROOM: f32 = 0.08;
    for v in samples {
        let x = *v;
        let a = x.abs();
        if a > THRESH {
            let sign = if x >= 0.0 { 1.0 } else { -1.0 };
            let over = (a - THRESH) / HEADROOM;
            *v = sign * (THRESH + HEADROOM * over.tanh());
        }
    }
}

/// 精确全局帧对齐的多轨等功率立体声切片混音（任意切片边界无缝拼接）
pub fn mix_tracks_stereo_slice(
    tracks: &[(Vec<RenderedNoteClip>, f32, f32)],
    sr: usize,
    slice_start_ms: f32,
    slice_end_ms: f32,
) -> Vec<f32> {
    mix_tracks_stereo_slice_with_audio(tracks, &[], sr, slice_start_ms, slice_end_ms)
}

/// 精确全局帧对齐的人声 + 伴奏立体声切片混音（任意切片边界无缝拼接）
pub fn mix_tracks_stereo_slice_with_audio(
    tracks: &[(Vec<RenderedNoteClip>, f32, f32)],
    audio_tracks: &[AudioTrackMixItem],
    sr: usize,
    slice_start_ms: f32,
    slice_end_ms: f32,
) -> Vec<f32> {
    if sr == 0 || slice_end_ms <= slice_start_ms {
        return Vec::new();
    }
    let f_start = (slice_start_ms * sr as f32 / 1000.0).round().max(0.0) as usize;
    let f_end = (slice_end_ms * sr as f32 / 1000.0).round().max(f_start as f32) as usize;
    let slice_len = f_end.saturating_sub(f_start);
    if slice_len == 0 {
        return Vec::new();
    }

    let mut stereo = vec![0.0f32; slice_len * 2];
    let pi = std::f32::consts::PI;

    for (clips, track_gain, pan) in tracks {
        if clips.is_empty() {
            continue;
        }
        let angle = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
        let gl = angle.cos() * std::f32::consts::SQRT_2;
        let gr = angle.sin() * std::f32::consts::SQRT_2;
        let gain_l = track_gain * gl;
        let gain_r = track_gain * gr;

        for item in clips {
            let raw_n = item.pcm.len();
            if raw_n == 0 {
                continue;
            }
            let s_trim = ((item.stp_ms * sr as f32 / 1000.0).round() as isize + item.phase_shift_samp)
                .clamp(0, raw_n as isize) as usize;
            let target_len = (item.clip_dur_ms * sr as f32 / 1000.0).round() as usize;
            let s_end = (s_trim + target_len).min(raw_n);
            let clip_n = s_end.saturating_sub(s_trim);
            if clip_n == 0 {
                continue;
            }

            let clip_f0 = (item.clip_start_ms * sr as f32 / 1000.0).round().max(0.0) as usize;
            let clip_f1 = clip_f0 + clip_n;
            let ov0 = f_start.max(clip_f0);
            let ov1 = f_end.min(clip_f1);
            if ov0 >= ov1 {
                continue;
            }

            let fade_in = ((item.fade_in_ms * sr as f32 / 1000.0).round() as usize).min(clip_n);
            let fade_out = ((item.fade_out_ms * sr as f32 / 1000.0).round() as usize).min(clip_n);
            let ramp_n = (item.gain_ramp_ms * sr as f32 / 1000.0).round() as usize;
            let pcm = &item.pcm;

            for gf in ov0..ov1 {
                let i = gf - clip_f0;
                let mut g = if let Some(env) = &item.dyn_env {
                    eval_dyn_env(env, i as f32 * 1000.0 / sr as f32, item.note_gain)
                } else if ramp_n > 0 && i < ramp_n {
                    let ru = (i as f32 + 0.5) / ramp_n as f32;
                    let s = 0.5 * (1.0 - (pi * ru).cos());
                    item.prev_note_gain + (item.note_gain - item.prev_note_gain) * s
                } else {
                    item.note_gain
                };
                if fade_in > 0 && i < fade_in {
                    let u = (i as f32 + 0.5) / fade_in as f32;
                    g *= if item.fade_in_connected {
                        adaptive_xfade_gain(u, item.fade_in_corr)
                    } else {
                        0.5 * (1.0 - (pi * u).cos())
                    };
                }
                let rem = clip_n - 1 - i;
                if fade_out > 0 && rem < fade_out {
                    let u = (rem as f32 + 0.5) / fade_out as f32;
                    g *= if item.fade_out_connected {
                        adaptive_xfade_gain(u, item.fade_out_corr)
                    } else {
                        solo_release_gain(u)
                    };
                }
                let val = pcm[s_trim + i] * g;
                let out_idx = (gf - f_start) * 2;
                stereo[out_idx] += val * gain_l;
                stereo[out_idx + 1] += val * gain_r;
            }
        }
    }

    // Mix stereo accompaniment / BGM audio tracks using constant-level balance panning
    for item in audio_tracks {
        let total_frames = item.pcm_stereo.len() / 2;
        if total_frames == 0 || item.gain <= 0.0001 {
            continue;
        }
        let clip_f0 = (item.offset_ms.max(0.0) * sr as f32 / 1000.0).round() as usize;
        let clip_f1 = clip_f0.saturating_add(total_frames);
        let ov0 = f_start.max(clip_f0);
        let ov1 = f_end.min(clip_f1);
        if ov0 >= ov1 {
            continue;
        }
        let bal_l = if item.pan <= 0.0 { 1.0 } else { (1.0 - item.pan).clamp(0.0, 1.0) } * item.gain;
        let bal_r = if item.pan >= 0.0 { 1.0 } else { (1.0 + item.pan).clamp(0.0, 1.0) } * item.gain;
        let src = &item.pcm_stereo;
        for gf in ov0..ov1 {
            let sf = gf - clip_f0;
            let oi = (gf - f_start) * 2;
            stereo[oi] += src[sf * 2] * bal_l;
            stereo[oi + 1] += src[sf * 2 + 1] * bal_r;
        }
    }

    soft_ceiling_inplace(&mut stereo);
    stereo
}

pub fn save_wav_stereo(path: &Path, interleaved: &[f32], sr: usize) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: sr as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(|e| format!("创建 WAV 失败: {e}"))?;
    for &s in interleaved {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_sample(v).map_err(|e| format!("写入 WAV 失败: {e}"))?;
    }
    writer.finalize().map_err(|e| format!("完成 WAV 失败: {e}"))
}

/// 同步渲染单轨（保留供现有集成测试使用）
pub fn render_track_sync(
    engine: &Engine,
    project: &Project,
    track_idx: usize,
    vb: &Voicebank,
) -> Result<Vec<f32>, String> {
    let cfg = engine.config();
    let plans = build_track_render_plans(project, track_idx, vb, cfg.dsp_signature(), None);
    if plans.is_empty() {
        return Err("没有可渲染的音符（请检查歌词是否匹配声库）".into());
    }
    let mut clips = Vec::with_capacity(plans.len());
    for plan in &plans {
        let args = plan_to_render_args(plan);
        let pcm = engine.render_pcm(&args)?;
        clips.push(make_rendered_clip(Arc::new(pcm), plan));
    }
    apply_track_phase_alignment(&mut clips, &plans, cfg.sample_rate);
    let gain = 10.0f32.powf(project.tracks[track_idx].volume_db / 20.0);
    Ok(mix_rendered_notes(&clips, cfg.sample_rate, gain, 0.0))
}

/// 同步渲染多轨立体声工程（供集成测试验证 M/S 与声像）
pub fn render_project_stereo_sync(
    engine: &Engine,
    project: &Project,
    vbs: &HashMap<usize, &Voicebank>,
) -> Result<Vec<f32>, String> {
    let cfg = engine.config();
    let any_solo = project.tracks.iter().any(|t| t.solo);
    let mut mixed_tracks = Vec::new();
    for (idx, track) in project.tracks.iter().enumerate() {
        if any_solo && !track.solo {
            continue;
        }
        if !any_solo && track.mute {
            continue;
        }
        let Some(&vb) = vbs.get(&idx) else { continue };
        let plans = build_track_render_plans(project, idx, vb, cfg.dsp_signature(), None);
        if plans.is_empty() {
            continue;
        }
        let mut clips = Vec::with_capacity(plans.len());
        for plan in &plans {
            let args = plan_to_render_args(plan);
            let pcm = engine.render_pcm(&args)?;
            clips.push(make_rendered_clip(Arc::new(pcm), plan));
        }
        apply_track_phase_alignment(&mut clips, &plans, cfg.sample_rate);
        let gain = 10.0f32.powf(track.volume_db / 20.0);
        mixed_tracks.push((clips, gain, track.pan));
    }
    if mixed_tracks.is_empty() {
        return Err("没有可混音的有效音轨".into());
    }
    Ok(mix_tracks_stereo(&mixed_tracks, cfg.sample_rate, 0.0))
}

pub struct SynthRequest {
    pub job_id: u64,
    pub tracks: Vec<TrackSynthPlan>,
    pub audio_tracks: Vec<AudioTrackMixItem>,
    pub sr: usize,
    pub range_start_ms: f32,
    pub playhead_ms: f32,
    pub chunk_ms: f32,
    pub export_wav_path: Option<PathBuf>,
    pub auto_play: bool,
    pub cancel: Arc<AtomicBool>,
}

pub enum SynthCmd {
    Render(SynthRequest),
    ClearCache,
    Shutdown,
}

pub enum SynthEvent {
    JobStarted {
        job_id: u64,
        sr: usize,
        channels: u16,
        range_start_ms: f32,
        total_dur_ms: f32,
        chunk_ms: f32,
        num_chunks: usize,
        total_notes: usize,
        start_chunk: usize,
        auto_play: bool,
    },
    Progress { job_id: u64, done: usize, total: usize },
    ChunkReady {
        job_id: u64,
        chunk_idx: usize,
        chunk_start_ms: f32,
        chunk_end_ms: f32,
        req_playhead_ms: f32,
        pcm: Vec<f32>,
        stems: Vec<(u64, bool, Vec<f32>)>,
        sr: usize,
        channels: u16,
        is_stream_chunk: bool,
        is_first_stream: bool,
        auto_play: bool,
    },
    AllDone {
        job_id: u64,
        render_ms: f32,
        cache_hits: usize,
        freshly_rendered: usize,
        cache_size: usize,
        export_result: Option<Result<PathBuf, String>>,
        cancelled: bool,
    },
    Error { job_id: u64, msg: String },
    CacheCleared,
}

pub struct SynthWorker {
    tx: Sender<SynthCmd>,
    pub rx: Receiver<SynthEvent>,
    handle: Option<JoinHandle<()>>,
}

impl SynthWorker {
    pub fn start(engine: Arc<Engine>, ctx: eframe::egui::Context) -> Self {
        let (tx, cmd_rx) = mpsc::channel();
        let (ev_tx, rx) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name("e2s-synth-worker".into())
            .spawn(move || {
                let mut cache: HashMap<u64, Arc<Vec<f32>>> = HashMap::new();
                let mut order: VecDeque<u64> = VecDeque::new();

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        SynthCmd::ClearCache => {
                            cache.clear();
                            order.clear();
                            let _ = ev_tx.send(SynthEvent::CacheCleared);
                            ctx.request_repaint();
                        }
                        SynthCmd::Shutdown => break,
                        SynthCmd::Render(req) => {
                            let t0 = Instant::now();
                            let total: usize = req.tracks.iter().map(|t| t.plans.len()).sum();
                            if total == 0 && req.audio_tracks.is_empty() {
                                let _ = ev_tx.send(SynthEvent::Error {
                                    job_id: req.job_id,
                                    msg: "当前没有可渲染的音符或伴奏音频".into(),
                                });
                                ctx.request_repaint();
                                continue;
                            }

                            // 精确计算工程时间范围与分片序列（播放头优先，覆盖人声与伴奏轨）
                            let mut range_end_ms = req.range_start_ms;
                            for tp in &req.tracks {
                                for p in &tp.plans {
                                    range_end_ms = range_end_ms.max(p.clip_end_ms);
                                }
                            }
                            for at in &req.audio_tracks {
                                let dur_ms = (at.pcm_stereo.len() / 2) as f32 * 1000.0 / req.sr.max(1) as f32;
                                range_end_ms = range_end_ms.max(at.offset_ms.max(0.0) + dur_ms);
                            }
                            range_end_ms += 50.0;
                            let total_dur_ms = (range_end_ms - req.range_start_ms).max(40.0);
                            let chunk_ms = req.chunk_ms.max(500.0);
                            let num_chunks = (total_dur_ms / chunk_ms).ceil().max(1.0) as usize;
                            let is_export = req.export_wav_path.is_some();
                            let start_chunk = if is_export || !req.auto_play {
                                0
                            } else {
                                (((req.playhead_ms - req.range_start_ms).max(0.0) / chunk_ms).floor() as usize)
                                    .min(num_chunks - 1)
                            };

                            let mut chunk_order = Vec::with_capacity(num_chunks);
                            if is_export || !req.auto_play {
                                for c in 0..num_chunks {
                                    chunk_order.push(c);
                                }
                            } else {
                                for c in start_chunk..num_chunks {
                                    chunk_order.push(c);
                                }
                                for c in 0..start_chunk {
                                    chunk_order.push(c);
                                }
                            }

                            let _ = ev_tx.send(SynthEvent::JobStarted {
                                job_id: req.job_id,
                                sr: req.sr,
                                channels: 2,
                                range_start_ms: req.range_start_ms,
                                total_dur_ms,
                                chunk_ms,
                                num_chunks,
                                total_notes: total,
                                start_chunk,
                                auto_play: req.auto_play,
                            });
                            ctx.request_repaint();

                            let mut hits = 0usize;
                            let mut fresh = 0usize;
                            let mut done = 0usize;
                            let mut failed: Option<String> = None;
                            let mut cancelled = false;
                            let mut job_clips: HashMap<(usize, usize), RenderedNoteClip> = HashMap::new();
                            let mut export_pcm: Vec<f32> = if is_export {
                                Vec::with_capacity((total_dur_ms * req.sr as f32 / 1000.0) as usize * 2)
                            } else {
                                Vec::new()
                            };

                            'chunk_loop: for chunk_idx in chunk_order {
                                if req.cancel.load(Ordering::Relaxed) {
                                    cancelled = true;
                                    break 'chunk_loop;
                                }

                                let c_start = req.range_start_ms + chunk_idx as f32 * chunk_ms;
                                let c_end = (c_start + chunk_ms).min(req.range_start_ms + total_dur_ms);

                                // 先按需渲染本切片相交的未缓存音符
                                for (ti, tplan) in req.tracks.iter().enumerate() {
                                    for (pi, plan) in tplan.plans.iter().enumerate() {
                                        if plan.clip_end_ms <= c_start || plan.clip_start_ms >= c_end {
                                            continue;
                                        }
                                        if job_clips.contains_key(&(ti, pi)) {
                                            continue;
                                        }
                                        if req.cancel.load(Ordering::Relaxed) {
                                            cancelled = true;
                                            break 'chunk_loop;
                                        }
                                        let pcm_arc = if let Some(cached) = cache.get(&plan.cache_key) {
                                            hits += 1;
                                            Arc::clone(cached)
                                        } else {
                                            let args = plan_to_render_args(plan);
                                            match engine.render_pcm(&args) {
                                                Ok(raw) => {
                                                    fresh += 1;
                                                    let arc = Arc::new(raw);
                                                    if cache.len() >= MAX_NOTE_CACHE {
                                                        if let Some(old_k) = order.pop_front() {
                                                            cache.remove(&old_k);
                                                        }
                                                    }
                                                    order.push_back(plan.cache_key);
                                                    cache.insert(plan.cache_key, Arc::clone(&arc));
                                                    arc
                                                }
                                                Err(e) => {
                                                    failed = Some(format!("音符 '{}' 渲染失败: {e}", plan.alias));
                                                    break 'chunk_loop;
                                                }
                                            }
                                        };
                                        job_clips.insert((ti, pi), make_rendered_clip(pcm_arc, plan));
                                        // 与前一音符做 1 周期内微观相位对齐与相关性自适应淡入淡出
                                        if plan.connected_prev && pi > 0 {
                                            if let Some(prev_clip) = job_clips.get(&(ti, pi - 1)) {
                                                let curr_clip = job_clips.get(&(ti, pi)).unwrap();
                                                let (lag, corr) = align_clip_pair_phase(
                                                    prev_clip,
                                                    curr_clip,
                                                    req.sr,
                                                    plan.xfade_pitch_midi,
                                                );
                                                if let Some(p_mut) = job_clips.get_mut(&(ti, pi - 1)) {
                                                    p_mut.fade_out_corr = corr;
                                                }
                                                if let Some(c_mut) = job_clips.get_mut(&(ti, pi)) {
                                                    c_mut.phase_shift_samp = lag;
                                                    c_mut.fade_in_corr = corr;
                                                }
                                            }
                                        }
                                        if pi + 1 < tplan.plans.len() && tplan.plans[pi + 1].connected_prev {
                                            if let Some(next_clip) = job_clips.get(&(ti, pi + 1)) {
                                                let curr_clip = job_clips.get(&(ti, pi)).unwrap();
                                                let (lag, corr) = align_clip_pair_phase(
                                                    curr_clip,
                                                    next_clip,
                                                    req.sr,
                                                    tplan.plans[pi + 1].xfade_pitch_midi,
                                                );
                                                if let Some(c_mut) = job_clips.get_mut(&(ti, pi)) {
                                                    c_mut.fade_out_corr = corr;
                                                }
                                                if let Some(n_mut) = job_clips.get_mut(&(ti, pi + 1)) {
                                                    n_mut.phase_shift_samp = lag;
                                                    n_mut.fade_in_corr = corr;
                                                }
                                            }
                                        }
                                        done += 1;
                                        let _ = ev_tx.send(SynthEvent::Progress {
                                            job_id: req.job_id,
                                            done,
                                            total,
                                        });
                                        ctx.request_repaint();
                                    }
                                }

                                // 汇总本分片相交的轨道片段并做全局帧对齐立体声混音
                                let mut chunk_tracks: Vec<(Vec<RenderedNoteClip>, f32, f32)> =
                                    Vec::with_capacity(req.tracks.len());
                                for (ti, tplan) in req.tracks.iter().enumerate() {
                                    let mut clips = Vec::new();
                                    for (pi, plan) in tplan.plans.iter().enumerate() {
                                        if plan.clip_end_ms <= c_start || plan.clip_start_ms >= c_end {
                                            continue;
                                        }
                                        if let Some(rc) = job_clips.get(&(ti, pi)) {
                                            clips.push(RenderedNoteClip {
                                                pcm: Arc::clone(&rc.pcm),
                                                stp_ms: rc.stp_ms,
                                                clip_start_ms: rc.clip_start_ms,
                                                clip_dur_ms: rc.clip_dur_ms,
                                                fade_in_ms: rc.fade_in_ms,
                                                fade_out_ms: rc.fade_out_ms,
                                                note_gain: rc.note_gain,
                                                prev_note_gain: rc.prev_note_gain,
                                                dyn_env: rc.dyn_env.clone(),
                                                gain_ramp_ms: rc.gain_ramp_ms,
                                                phase_shift_samp: rc.phase_shift_samp,
                                                fade_in_corr: rc.fade_in_corr,
                                                fade_out_corr: rc.fade_out_corr,
                                                fade_in_connected: rc.fade_in_connected,
                                                fade_out_connected: rc.fade_out_connected,
                                            });
                                        }
                                    }
                                    chunk_tracks.push((clips, tplan.gain, tplan.pan));
                                }

                                let chunk_pcm = mix_tracks_stereo_slice_with_audio(
                                    &chunk_tracks,
                                    &req.audio_tracks,
                                    req.sr,
                                    c_start,
                                    c_end,
                                );
                                let stems = if req.auto_play && !is_export {
                                    let mut stems = Vec::with_capacity(chunk_tracks.len() + req.audio_tracks.len());
                                    for (ti, (clips, _, _)) in chunk_tracks.iter().enumerate() {
                                        let stem = mix_tracks_stereo_slice(
                                            &[(clips.clone(), 1.0, 0.0)],
                                            req.sr,
                                            c_start,
                                            c_end,
                                        );
                                        if !stem.is_empty() {
                                            stems.push((req.tracks[ti].track_key, false, stem));
                                        }
                                    }
                                    for item in &req.audio_tracks {
                                        let mut dry = item.clone();
                                        dry.gain = 1.0;
                                        dry.pan = 0.0;
                                        let stem = mix_tracks_stereo_slice_with_audio(
                                            &[],
                                            &[dry],
                                            req.sr,
                                            c_start,
                                            c_end,
                                        );
                                        if !stem.is_empty() {
                                            stems.push((item.track_key, true, stem));
                                        }
                                    }
                                    stems
                                } else {
                                    Vec::new()
                                };
                                if is_export {
                                    export_pcm.extend_from_slice(&chunk_pcm);
                                }

                                let is_stream_chunk = req.auto_play && !is_export && chunk_idx >= start_chunk;
                                let is_first_stream = is_stream_chunk && chunk_idx == start_chunk;

                                let _ = ev_tx.send(SynthEvent::ChunkReady {
                                    job_id: req.job_id,
                                    chunk_idx,
                                    chunk_start_ms: c_start,
                                    chunk_end_ms: c_end,
                                    req_playhead_ms: req.playhead_ms,
                                    pcm: chunk_pcm,
                                    stems,
                                    sr: req.sr,
                                    channels: 2,
                                    is_stream_chunk,
                                    is_first_stream,
                                    auto_play: req.auto_play,
                                });
                                ctx.request_repaint();
                            }

                            if let Some(msg) = failed {
                                let _ = ev_tx.send(SynthEvent::Error { job_id: req.job_id, msg });
                                ctx.request_repaint();
                                continue;
                            }

                            let export_result = if cancelled {
                                None
                            } else {
                                req.export_wav_path.map(|path| {
                                    save_wav_stereo(&path, &export_pcm, req.sr).map(|_| path)
                                })
                            };

                            let _ = ev_tx.send(SynthEvent::AllDone {
                                job_id: req.job_id,
                                render_ms: t0.elapsed().as_secs_f32() * 1000.0,
                                cache_hits: hits,
                                freshly_rendered: fresh,
                                cache_size: cache.len(),
                                export_result,
                                cancelled,
                            });
                            ctx.request_repaint();
                        }
                    }
                }
            })
            .ok();

        Self { tx, rx, handle }
    }

    pub fn submit(&self, req: SynthRequest) {
        let _ = self.tx.send(SynthCmd::Render(req));
    }

    pub fn clear_cache(&self) {
        let _ = self.tx.send(SynthCmd::ClearCache);
    }
}

impl Drop for SynthWorker {
    fn drop(&mut self) {
        let _ = self.tx.send(SynthCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
