// Research-backed Vocal Auto-Pitch Generator (Saitou et al. / Fujisaki laryngeal F0 model)
// Models real human singing F0 contours continuously across whole phrases:
//   1. Preparation (counter-dip before a leap, anticipating laryngeal tension)
//   2. Overshoot (critically-damped asymmetric impulse `u*exp(1-u)` past target — highest perceptual realism)
//   3. Shakuri / Scoop (organic S-curve attack from below on phrase openings)
//   4. Delayed progressive vibrato (5.4–6.2 Hz, gradual fade-in starting ~30% into sustained notes)
//   5. Fine fluctuation (slow phrasing drift + subtle physiological micro-modulation)
//   6. Phrase-end release fall-off
// All written to the continuous 5-tick track.pitch_curve so connected note boundaries stay mathematically 0.000c.
use std::collections::HashSet;

use crate::project::{tick_to_ms, Note, PitchPoint, Track, Vibrato, PITCH_GRID_TICKS};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AutoPitchStyle {
    Pop,
    Expressive,
    Ballad,
    Tight,
}

impl AutoPitchStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Pop => "Pop",
            Self::Expressive => "Expressive",
            Self::Ballad => "Ballad",
            Self::Tight => "Tight",
        }
    }
}

struct StyleParams {
    portamento_base_ms: f32,
    portamento_per_semi_ms: f32,
    portamento_max_ms: f32,
    scoop_cents: f32,
    scoop_ms: f32,
    prep_cents_per_semi: f32,
    prep_max_cents: f32,
    prep_ms: f32,
    overshoot_per_semi: f32,
    overshoot_max_cents: f32,
    overshoot_peak_ms: f32,
    step_catch_cents: f32,
    repeat_dip_cents: f32,
    arch_cents: f32,
    fine_fluct_cents: f32,
    release_cents: f32,
    release_ms: f32,
    vib_min_dur_ms: f32,
    vib_depth_base: f32,
    vib_len_pct: f32,
    vib_period_base: f32,
}

impl AutoPitchStyle {
    fn params(self) -> StyleParams {
        match self {
            // Bold modern J-Pop / SynthV AI Sing Mode feel
            Self::Pop => StyleParams {
                portamento_base_ms: 46.0,
                portamento_per_semi_ms: 8.0,
                portamento_max_ms: 112.0,
                scoop_cents: 175.0,
                scoop_ms: 135.0,
                prep_cents_per_semi: 7.5,
                prep_max_cents: 32.0,
                prep_ms: 62.0,
                overshoot_per_semi: 14.0,
                overshoot_max_cents: 85.0,
                overshoot_peak_ms: 82.0,
                step_catch_cents: 24.0,
                repeat_dip_cents: 58.0,
                arch_cents: 20.0,
                fine_fluct_cents: 9.0,
                release_cents: 115.0,
                release_ms: 155.0,
                vib_min_dur_ms: 350.0,
                vib_depth_base: 44.0,
                vib_len_pct: 64.0,
                vib_period_base: 172.0, // ~5.8 Hz
            },
            // Dramatic anime / rock emotional vocal
            Self::Expressive => StyleParams {
                portamento_base_ms: 56.0,
                portamento_per_semi_ms: 10.0,
                portamento_max_ms: 138.0,
                scoop_cents: 230.0,
                scoop_ms: 168.0,
                prep_cents_per_semi: 10.0,
                prep_max_cents: 45.0,
                prep_ms: 76.0,
                overshoot_per_semi: 18.0,
                overshoot_max_cents: 110.0,
                overshoot_peak_ms: 96.0,
                step_catch_cents: 32.0,
                repeat_dip_cents: 76.0,
                arch_cents: 28.0,
                fine_fluct_cents: 13.0,
                release_cents: 155.0,
                release_ms: 195.0,
                vib_min_dur_ms: 310.0,
                vib_depth_base: 58.0,
                vib_len_pct: 70.0,
                vib_period_base: 167.0, // ~6.0 Hz
            },
            // Warm soaring legato ballad
            Self::Ballad => StyleParams {
                portamento_base_ms: 68.0,
                portamento_per_semi_ms: 11.0,
                portamento_max_ms: 156.0,
                scoop_cents: 150.0,
                scoop_ms: 175.0,
                prep_cents_per_semi: 5.5,
                prep_max_cents: 24.0,
                prep_ms: 72.0,
                overshoot_per_semi: 9.5,
                overshoot_max_cents: 52.0,
                overshoot_peak_ms: 108.0,
                step_catch_cents: 18.0,
                repeat_dip_cents: 38.0,
                arch_cents: 26.0,
                fine_fluct_cents: 10.0,
                release_cents: 105.0,
                release_ms: 190.0,
                vib_min_dur_ms: 320.0,
                vib_depth_base: 54.0,
                vib_len_pct: 72.0,
                vib_period_base: 186.0, // ~5.4 Hz
            },
            // Crisp rhythmic pop / idol vocal
            Self::Tight => StyleParams {
                portamento_base_ms: 30.0,
                portamento_per_semi_ms: 5.0,
                portamento_max_ms: 68.0,
                scoop_cents: 95.0,
                scoop_ms: 82.0,
                prep_cents_per_semi: 4.5,
                prep_max_cents: 18.0,
                prep_ms: 42.0,
                overshoot_per_semi: 7.5,
                overshoot_max_cents: 38.0,
                overshoot_peak_ms: 58.0,
                step_catch_cents: 14.0,
                repeat_dip_cents: 36.0,
                arch_cents: 10.0,
                fine_fluct_cents: 5.5,
                release_cents: 70.0,
                release_ms: 95.0,
                vib_min_dur_ms: 430.0,
                vib_depth_base: 30.0,
                vib_len_pct: 52.0,
                vib_period_base: 162.0, // ~6.2 Hz
            },
        }
    }
}

fn is_rest(lyric: &str) -> bool {
    let t = lyric.trim();
    t.is_empty() || t == "R" || t == "r" || t == "・"
}

fn is_sustain(lyric: &str) -> bool {
    matches!(lyric.trim(), "-" | "+" | "ー" | "—" | "~" | "～")
}

/// Critically damped impulse response peaking at `1.0` when `t == tau`.
#[inline]
fn damped_overshoot_env(t_ms: f32, tau_ms: f32) -> f32 {
    if t_ms <= 0.0 || tau_ms <= 1e-3 {
        return 0.0;
    }
    let u = t_ms / tau_ms;
    if u > 7.5 {
        return 0.0;
    }
    u * (1.0 - u).exp()
}

/// Generate natural Saitou/Fujisaki-inspired vocal auto-pitch contours & delayed progressive vibrato.
/// `intensity` scales excursions (default 1.0, e.g. 0.7 / 1.0 / 1.4).
pub fn generate_auto_pitch(
    track: &mut Track,
    bpm: f32,
    resolution: i64,
    style: AutoPitchStyle,
    intensity: f32,
    only_note_ids: Option<&HashSet<u64>>,
) -> usize {
    let n = track.notes.len();
    if n == 0 {
        return 0;
    }
    let sp = style.params();
    let k = intensity.clamp(0.25, 2.0);
    let bpm = bpm.max(20.0);

    match only_note_ids {
        None => track.pitch_curve.clear(),
        Some(sel) => {
            let spans: Vec<(i64, i64)> = track
                .notes
                .iter()
                .filter(|note| sel.contains(&note.id))
                .map(|note| (note.pos_tick - 20, note.pos_tick + note.dur_tick + 20))
                .collect();
            for (t0, t1) in spans {
                track.erase_pitch_range(t0, t1);
            }
        }
    }

    let mut conn_prev = vec![false; n];
    let mut conn_next = vec![false; n];
    let mut prev_tone = vec![None::<i32>; n];
    let mut next_tone = vec![None::<i32>; n];
    for i in 0..n {
        if is_rest(&track.notes[i].lyric) {
            continue;
        }
        if i > 0 && !is_rest(&track.notes[i - 1].lyric) {
            let gap = tick_to_ms(
                track.notes[i].pos_tick - (track.notes[i - 1].pos_tick + track.notes[i - 1].dur_tick),
                bpm,
                resolution,
            );
            if gap <= 150.0 {
                conn_prev[i] = true;
                prev_tone[i] = Some(track.notes[i - 1].tone);
            }
        }
        if i + 1 < n && !is_rest(&track.notes[i + 1].lyric) {
            let gap = tick_to_ms(
                track.notes[i + 1].pos_tick - (track.notes[i].pos_tick + track.notes[i].dur_tick),
                bpm,
                resolution,
            );
            if gap <= 150.0 {
                conn_next[i] = true;
                next_tone[i] = Some(track.notes[i + 1].tone);
            }
        }
    }

    let mut tuned = 0usize;
    let mut dev_acc: std::collections::BTreeMap<i64, f32> = std::collections::BTreeMap::new();

    // Helper: add contribution into unified phrase-level deviation map (zero pinching at boundaries!)
    let add_dev = |map: &mut std::collections::BTreeMap<i64, f32>, tick: i64, val: f32| {
        if tick >= 0 && val.is_finite() && val.abs() > 0.05 {
            let entry = map.entry(tick).or_insert(0.0);
            *entry = (*entry + val).clamp(-1200.0, 1200.0);
        }
    };

    for i in 0..n {
        if is_rest(&track.notes[i].lyric) {
            continue;
        }
        if let Some(sel) = only_note_ids {
            if !sel.contains(&track.notes[i].id) {
                continue;
            }
        }

        let pos_tick = track.notes[i].pos_tick;
        let dur_tick = track.notes[i].dur_tick;
        let tone = track.notes[i].tone;
        let dur_ms = tick_to_ms(dur_tick, bpm, resolution).max(30.0);
        let melisma = is_sustain(&track.notes[i].lyric);
        let c_prev = conn_prev[i];
        let c_next = conn_next[i];
        let delta_prev = prev_tone[i].map(|pt| tone - pt).unwrap_or(0);
        let abs_prev = delta_prev.abs();
        let delta_next = next_tone[i].map(|nt| nt - tone).unwrap_or(0);
        let abs_next = delta_next.abs();

        // 1. Asymmetric laryngeal portamento (slightly faster launch, gentler settle)
        let hw_raw = if c_prev {
            let mult = if melisma { 1.32 } else { 1.0 };
            ((sp.portamento_base_ms + abs_prev as f32 * sp.portamento_per_semi_ms) * mult)
                .clamp(20.0, sp.portamento_max_ms * mult)
        } else {
            34.0
        };
        let hw_ms = hw_raw.min((dur_ms * 0.44).max(14.0));
        let start_y = if c_prev {
            prev_tone[i]
                .map(|pt| ((pt - tone) as f32 * 100.0).clamp(-1200.0, 1200.0))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        track.notes[i].pitch_points = vec![
            PitchPoint { x_ms: -hw_ms * 0.85, y_cents: start_y, shape: "io".into() },
            PitchPoint { x_ms: hw_ms * 1.10, y_cents: 0.0, shape: "io".into() },
        ];
        track.notes[i].snap_first = true;

        // 2. Delayed progressive vibrato (natural human onset after ~32% of held note)
        if dur_ms >= sp.vib_min_dur_ms {
            let dur_factor = ((dur_ms - sp.vib_min_dur_ms) / 480.0).clamp(0.0, 1.0);
            let jitter = ((i as f32 * 1.91).sin() * 0.14) + 1.0;
            let period_ms = (sp.vib_period_base - (tone - 60).clamp(-12, 24) as f32 * 1.0)
                .clamp(148.0, 210.0);
            let depth = (sp.vib_depth_base * k * (0.78 + 0.48 * dur_factor) * jitter)
                .clamp(14.0, 92.0);
            // Shorter vib length on mid-phrase notes, longer soaring tail on phrase-end notes
            let end_bonus = if !c_next { 1.08 } else { 0.90 };
            let len_pct = (sp.vib_len_pct * (0.86 + 0.22 * dur_factor) * end_bonus).clamp(36.0, 76.0);
            track.notes[i].vibrato = Vibrato {
                start_pct: 100.0 - len_pct,
                end_pct: 100.0,
                frequency_hz: 1000.0 / period_ms,
                length_pct: len_pct,
                period_ms,
                depth_cents: depth,
                fade_in_pct: 36.0, // slow natural onset
                fade_out_pct: if c_next { 26.0 } else { 18.0 },
                shift_pct: 0.0,
            };
        } else {
            track.notes[i].vibrato.start_pct = 100.0;
            track.notes[i].vibrato.end_pct = 100.0;
            track.notes[i].vibrato.length_pct = 0.0;
        }

        // 3. Phrase-continuous Saitou/Fujisaki contour components
        let t_start = ((pos_tick as f32 / PITCH_GRID_TICKS as f32).ceil() as i64 * PITCH_GRID_TICKS).max(0);
        let t_end = (((pos_tick + dur_tick) as f32 / PITCH_GRID_TICKS as f32).floor() as i64 * PITCH_GRID_TICKS).max(t_start);

        let mut t = t_start;
        while t <= t_end {
            let local_ms = tick_to_ms(t - pos_tick, bpm, resolution);
            let rem_ms = dur_ms - local_ms;
            let mut dev = 0.0_f32;

            // (a) Phrase-opening shakuri / scoop (organic S-curve attack from below)
            if !c_prev {
                let sc_len = sp.scoop_ms.min(dur_ms * 0.58).max(32.0);
                if local_ms < sc_len {
                    let u = (local_ms / sc_len).clamp(0.0, 1.0);
                    // S-curve ease-out-in feel matching real cricothyroid pitch rise
                    let e = (1.0 - (u * std::f32::consts::FRAC_PI_2).sin()).powf(1.45);
                    dev -= sp.scoop_cents * k * e;
                }
            }

            // (b) Critically-damped asymmetric overshoot (Saitou's #1 perceptual singing cue!)
            // Upward leaps overshoot slightly stronger than downward undershoots.
            if c_prev && abs_prev >= 2 {
                let dir = if delta_prev > 0 { 1.0_f32 } else { -0.82_f32 };
                let amp = (abs_prev as f32 * sp.overshoot_per_semi * k)
                    .clamp(16.0 * k, sp.overshoot_max_cents * k);
                let onset_shift = (hw_ms * 0.18).min(24.0);
                let tau = sp.overshoot_peak_ms.min((dur_ms * 0.28).max(34.0)).max(28.0);
                let env = damped_overshoot_env(local_ms - onset_shift, tau);
                dev += dir * amp * env;
            }

            // (c) Preparation (counter-direction dip right BEFORE leaving into the next leap!)
            if c_next && abs_next >= 2 && !melisma {
                let prep_len = sp.prep_ms.min(dur_ms * 0.36).max(26.0);
                if rem_ms < prep_len {
                    let u = (1.0 - rem_ms / prep_len).clamp(0.0, 1.0);
                    // Goes OPPOSITE to the upcoming leap direction, peaks around u=0.65, returns toward 0
                    let dir = if delta_next > 0 { -1.0_f32 } else { 1.0_f32 };
                    let amp = (abs_next as f32 * sp.prep_cents_per_semi * k)
                        .clamp(10.0 * k, sp.prep_max_cents * k);
                    let wave = (std::f32::consts::PI * u.powf(1.15)).sin();
                    dev += dir * amp * wave;
                }
            }

            // (d) Stepwise vocal catch (|Δ| == 1 semitone)
            if c_prev && abs_prev == 1 && !melisma {
                let dip_len = 66.0_f32.min(dur_ms * 0.40).max(22.0);
                if local_ms < dip_len {
                    let u = (local_ms / dip_len).clamp(0.0, 1.0);
                    let dir = if delta_prev > 0 { -1.0_f32 } else { 1.0_f32 };
                    dev += dir * sp.step_catch_cents * k * (std::f32::consts::PI * u).sin();
                }
            }

            // (e) Repeated-note articulation dip (|Δ| == 0)
            if c_prev && abs_prev == 0 && !melisma {
                let dip_len = 64.0_f32.min(dur_ms * 0.40).max(22.0);
                if local_ms < dip_len {
                    let u = (local_ms / dip_len).clamp(0.0, 1.0);
                    dev -= sp.repeat_dip_cents * k * (std::f32::consts::PI * u).sin();
                }
            }

            // (f) Gentle vocal arch (breath-pressure crown on held notes)
            if dur_ms >= 280.0 {
                let u = (local_ms / dur_ms).clamp(0.0, 1.0);
                let arch_env = (std::f32::consts::PI * u).sin();
                dev += sp.arch_cents * k * arch_env * (1.0 - u * 0.30);
            }

            // (g) Saitou's fine fluctuation (slow neuromuscular drift + subtle ~9Hz micro-texture)
            if dur_ms >= 360.0 {
                let u = (local_ms / dur_ms).clamp(0.0, 1.0);
                let env = (std::f32::consts::PI * u).sin();
                let seed = i as f32 * 0.73;
                let slow = (2.0 * std::f32::consts::PI * (local_ms / 460.0 + seed)).sin();
                let micro = (2.0 * std::f32::consts::PI * (local_ms / 112.0 + seed * 2.1)).sin();
                dev += sp.fine_fluct_cents * k * env * (0.72 * slow + 0.28 * micro);
            }

            // (h) Phrase-end natural release fall-off
            if !c_next {
                let rel_len = sp.release_ms.min(dur_ms * 0.46).max(38.0);
                if rem_ms < rel_len {
                    let u = (1.0 - rem_ms / rel_len).clamp(0.0, 1.0);
                    dev -= sp.release_cents * k * u.powf(2.1);
                }
            }

            add_dev(&mut dev_acc, t, dev);
            t += PITCH_GRID_TICKS;
        }

        // Clean zero anchor just before phrase opening
        if !c_prev && t_start >= PITCH_GRID_TICKS {
            dev_acc.entry(t_start - PITCH_GRID_TICKS).or_insert(0.0);
        }

        tuned += 1;
    }

    for (k, v) in dev_acc {
        track.pitch_curve.insert(k, v.clamp(-1200.0, 1200.0));
    }

    // Light 1-pass 3-tap smoothing over the phrase curve for silky organic curvature
    if let (Some((&first_k, _)), Some((&last_k, _))) = (
        track.pitch_curve.first_key_value(),
        track.pitch_curve.last_key_value(),
    ) {
        if last_k > first_k + PITCH_GRID_TICKS {
            let entries: Vec<(i64, f32)> = track.pitch_curve.iter().map(|(&k, &v)| (k, v)).collect();
            for i in 1..(entries.len().saturating_sub(1)) {
                let (k0, v0) = entries[i - 1];
                let (k1, v1) = entries[i];
                let (k2, v2) = entries[i + 1];
                if k1 - k0 == PITCH_GRID_TICKS && k2 - k1 == PITCH_GRID_TICKS && v1.abs() > 0.5 {
                    let sm = (0.20 * v0 + 0.60 * v1 + 0.20 * v2).clamp(-1200.0, 1200.0);
                    track.pitch_curve.insert(k1, sm);
                }
            }
        }
    }

    track.prune_zero_pitch_curve();
    tuned
}

/// Reset pitch points, vibrato, and freehand pitch curve to flat state.
pub fn reset_track_pitch(track: &mut Track, only_note_ids: Option<&HashSet<u64>>) {
    match only_note_ids {
        None => {
            track.pitch_curve.clear();
            for n in &mut track.notes {
                n.pitch_points = Note::default_pitch_points();
                n.snap_first = true;
                n.vibrato.start_pct = 100.0;
                n.vibrato.end_pct = 100.0;
                n.vibrato.length_pct = 0.0;
            }
        }
        Some(sel) => {
            let spans: Vec<(i64, i64)> = track
                .notes
                .iter()
                .filter(|n| sel.contains(&n.id))
                .map(|n| (n.pos_tick - 20, n.pos_tick + n.dur_tick + 20))
                .collect();
            for (t0, t1) in spans {
                track.erase_pitch_range(t0, t1);
            }
            for n in &mut track.notes {
                if sel.contains(&n.id) {
                    n.pitch_points = Note::default_pitch_points();
                    n.snap_first = true;
                    n.vibrato.start_pct = 100.0;
                    n.vibrato.end_pct = 100.0;
                    n.vibrato.length_pct = 0.0;
                }
            }
        }
    }
}
