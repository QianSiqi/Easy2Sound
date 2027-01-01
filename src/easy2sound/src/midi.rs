use std::path::Path;
use midly::{MidiMessage, Smf, TrackEventKind};

use crate::e2s::{E2sProject, Note, midi_to_note_name};

#[derive(Debug, Clone)]
pub struct RawMidiNote {
    pub start_tick: u64,
    pub end_tick: u64,
    pub pitch: u8,
    pub velocity: u8,
    pub lyric: String,
}

pub fn parse_midi_to_e2s<P: AsRef<Path>>(
    midi_path: P,
    override_lyrics: Option<&[String]>,
) -> Result<E2sProject, String> {
    let data = std::fs::read(midi_path.as_ref()).map_err(|e| e.to_string())?;
    let smf = Smf::parse(&data).map_err(|e| e.to_string())?;

    let ppq = match smf.header.timing {
        midly::Timing::Metrical(ticks) => ticks.as_int() as f64,
        midly::Timing::Timecode(fps, sub) => (fps.as_f32() * sub as f32) as f64,
    };

    let scale_ticks = |t: u64| -> i32 {
        ((t as f64) * 480.0 / ppq).round() as i32
    };

    let mut bpm = 120.0f32;
    let mut raw_notes: Vec<RawMidiNote> = Vec::new();
    let mut lyric_events: Vec<(u64, String)> = Vec::new();

    for track in &smf.tracks {
        let mut cur_tick: u64 = 0;
        let mut active_notes: Vec<(u8, u64, u8)> = Vec::new();

        for event in track {
            cur_tick += event.delta.as_int() as u64;
            match event.kind {
                TrackEventKind::Meta(midly::MetaMessage::Tempo(t)) => {
                    let us = t.as_int() as f32;
                    if us > 0.0 {
                        bpm = 60_000_000.0 / us;
                    }
                }
                TrackEventKind::Meta(midly::MetaMessage::Lyric(text))
                | TrackEventKind::Meta(midly::MetaMessage::Text(text)) => {
                    if let Ok(s) = std::str::from_utf8(text) {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            lyric_events.push((cur_tick, trimmed.to_string()));
                        }
                    }
                }
                TrackEventKind::Midi { message, .. } => match message {
                    MidiMessage::NoteOn { key, vel } => {
                        let k = key.as_int();
                        let v = vel.as_int();
                        if v > 0 {
                            active_notes.push((k, cur_tick, v));
                        } else if let Some(pos) = active_notes.iter().position(|&(ak, _, _)| ak == k) {
                            let (_, start, v_start) = active_notes.remove(pos);
                            raw_notes.push(RawMidiNote {
                                start_tick: start,
                                end_tick: cur_tick,
                                pitch: k,
                                velocity: v_start,
                                lyric: String::new(),
                            });
                        }
                    }
                    MidiMessage::NoteOff { key, .. } => {
                        let k = key.as_int();
                        if let Some(pos) = active_notes.iter().position(|&(ak, _, _)| ak == k) {
                            let (_, start, v_start) = active_notes.remove(pos);
                            raw_notes.push(RawMidiNote {
                                start_tick: start,
                                end_tick: cur_tick,
                                pitch: k,
                                velocity: v_start,
                                lyric: String::new(),
                            });
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    raw_notes.sort_by_key(|n| n.start_tick);

    if let Some(lyr) = override_lyrics {
        for (i, note) in raw_notes.iter_mut().enumerate() {
            if i < lyr.len() {
                note.lyric = lyr[i].clone();
            }
        }
    } else if !lyric_events.is_empty() {
        for note in &mut raw_notes {
            if let Some((_, text)) = lyric_events
                .iter()
                .min_by_key(|(t, _)| (*t as i64 - note.start_tick as i64).abs())
            {
                note.lyric = text.clone();
            }
        }
    }

    let mut project = E2sProject {
        resampler: "ai_default".to_string(),
        wavtool: format!("wavtool{}", std::env::consts::EXE_SUFFIX),
        singer: "teto_roma".to_string(),
        phonemer: String::new(),
        tempo: bpm,
        notes: Vec::new(),
        tracks: Vec::new(),
    };

    let mut last_end_tick = 0i32;
    for rn in raw_notes {
        let s_tick = scale_ticks(rn.start_tick);
        let e_tick = scale_ticks(rn.end_tick);
        let dur = (e_tick - s_tick).max(1);

        if s_tick > last_end_tick {
            let gap = s_tick - last_end_tick;
            if gap > 10 {
                project.notes.push(Note {
                    pitch: "C4".to_string(),
                    note_num: Some(60),
                    length: gap,
                    tempo: None,
                    lyric: "sil".to_string(),
                    phoneme: "sil".to_string(),
                    ..Default::default()
                });
            }
        }

        let lyric = if rn.lyric.is_empty() {
            midi_to_note_name(rn.pitch as i32)
        } else {
            rn.lyric
        };

        project.notes.push(Note {
            pitch: midi_to_note_name(rn.pitch as i32),
            note_num: Some(rn.pitch as i32),
            length: dur,
            tempo: None,
            lyric: lyric.clone(),
            phoneme: lyric,
            velocity: rn.velocity as i32,
            ..Default::default()
        });

        last_end_tick = e_tick;
    }

    Ok(project)
}
