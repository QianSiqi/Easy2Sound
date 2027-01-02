// Easy2Sound Studio — Matte Charcoal-Graphite Pro DAW UI
// Layout: Native Top Menu Bar -> Slim Icon Transport -> Central Stack (Tracks / Piano Roll / Param Lane)
//         -> Flat Right Inspector (DSP | Note | Sys) -> Bottom Waveform Strip
use std::collections::{HashMap, HashSet};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;
use serde::Deserialize;

use e2s_engine::config::Config;
use e2s_engine::{log as engine_log, Engine, HttpBridge};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Key, Margin, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, TextStyle, Vec2,
};

use crate::audio::AudioPlayer;
use crate::audio_track::{decode_audio_to_stereo, is_supported_audio_ext, DecodedAudio};
use crate::autopitch::{generate_auto_pitch, reset_track_pitch, AutoPitchStyle};
use crate::i18n::{load_prefs, save_prefs, tr, Lang, UiPrefs};
use crate::install::{self, TextEncoding};
use crate::midi::import_midi;
use crate::paramlane::ParamLaneState;
use crate::phonemizer::resolve_track_notes;
use crate::pianoroll::{compute_follow_scroll_x, FollowMode, PianoRollState, ToolMode};
use crate::project::{is_sil_note, midi_to_name, track_accent_color, Note, PitchPoint, Project};
use crate::synth::{
    build_track_render_plans, split_color_spec, AudioTrackMixItem, SynthEvent, SynthRequest,
    SynthWorker, TrackSynthPlan,
};
use crate::synth::AUDIO_TRACK_KEY_BIT;
use crate::tracks_panel::{ArrTool, ArrangementState};
use crate::update::{self, AppRelease};
use crate::theme::*;
use crate::voicebank::{default_voicebank_dirs, read_voicebank_yaml, scan_voicebanks, Voicebank, VoicebankSummary};

const ACCENT_AMBER: Color32 = Color32::from_rgb(214, 152, 74); // analog ochre (pitch curve)
const ACCENT_SAGE: Color32 = Color32::from_rgb(96, 154, 122);
const ACCENT_RED: Color32 = Color32::from_rgb(184, 90, 90);

#[derive(Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    Dsp,
    Note,
    Sys,
    Voices,
}

enum EngineLoadMsg {
    Ready(Arc<Engine>),
    Failed(String),
}

fn spawn_engine_load(vocoder_path: Option<PathBuf>, ctx: &egui::Context) -> Receiver<EngineLoadMsg> {
    let (tx, rx) = mpsc::channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let result = Engine::init_with_vocoder(None, vocoder_path.as_deref());
        let _ = tx.send(match result {
            Ok(engine) => EngineLoadMsg::Ready(engine),
            Err(error) => EngineLoadMsg::Failed(error),
        });
        ctx.request_repaint();
    });
    rx
}


struct NeuralPhrase {
    start_ms: f32,
    end_ms: f32,
    notes: Vec<easy2sound::e2s::Note>,
}

enum NeuralTrackEvent {
    Started { job_id: u64, sample_rate: usize, total_ms: f32, phrase_count: usize, auto_play: bool },
    RenderingPhrase { job_id: u64, index: usize, total: usize },
    PhonemesResolved { job_id: u64, updates: Vec<(usize, u64, String)> },
    PhraseReady { job_id: u64, index: usize, start_ms: f32, end_ms: f32, pcm: Vec<f32> },
    ProjectReady { job_id: u64, sample_rate: usize, total_ms: f32, pcm_stereo: Vec<f32>, auto_play: bool },
    Exported { job_id: u64, result: Result<PathBuf, String> },
    Done { job_id: u64, cancelled: bool },
    Failed { job_id: u64, message: String },
}

#[derive(Clone, Deserialize)]
struct PluginEntry {
    name: String,
    executable: PathBuf,
    #[serde(default)]
    args: Vec<String>,
}

#[derive(Deserialize, Default)]
struct PluginConfigFile {
    #[serde(default)]
    plugins: Vec<PluginEntry>,
}

struct PluginFinished {
    name: String,
    track_idx: usize,
    note_ids: Vec<u64>,
    result: Result<Vec<Note>, String>,
}

enum VoicebankInstallEvent {
    Progress(u64, u64, String),
    Finished(Result<PathBuf, String>),
}

pub struct StudioApp {
    project: Project,
    saved_project: Option<Project>,
    project_path: Option<PathBuf>,
    show_exit_prompt: bool,
    allow_close_without_save: bool,
    undo_stack: Vec<Project>,
    redo_stack: Vec<Project>,

    voicebank_dirs: Vec<PathBuf>,
    voicebanks: Vec<VoicebankSummary>,
    loaded_vbs: HashMap<PathBuf, Arc<Voicebank>>,

    engine: Option<Arc<Engine>>,
    engine_rx: Option<Receiver<EngineLoadMsg>>,
    engine_error: Option<String>,
    http_bridge: Option<HttpBridge>,
    bridge_msg: String,

    dsp_cfg: Config,
    synth: Option<SynthWorker>,
    audio: AudioPlayer,
    master_volume: f32,

    arrangement: ArrangementState,
    piano: PianoRollState,
    param_lane: ParamLaneState,
    open_cards: [bool; 4],
    card_order: Vec<InspectorTab>,
    show_arrangement: bool,
    show_param_lane: bool,

    auto_pitch_style: AutoPitchStyle,
    auto_pitch_intensity: f32,
    lang: Lang,
    theme_light: bool,
    accent_rgb: [u8; 3],

    show_portrait: bool,
    custom_portrait_path: Option<PathBuf>,
    portrait_opacity: f32,
    portrait_scale: f32,
    portrait_tex: Option<egui::TextureHandle>,
    portrait_loaded_path: Option<PathBuf>,
    portrait_loading_path: Option<PathBuf>,
    portrait_rx: Option<Receiver<(PathBuf, Option<(Vec<u8>, [usize; 2])>)>>,
    avatar_textures: HashMap<PathBuf, egui::TextureHandle>,
    avatar_loading: HashSet<PathBuf>,
    avatar_failed: HashSet<PathBuf>,
    avatar_tx: Sender<(PathBuf, Option<(Vec<u8>, [usize; 2])>)>,
    avatar_rx: Receiver<(PathBuf, Option<(Vec<u8>, [usize; 2])>)>,

    loaded_audio: HashMap<PathBuf, Arc<DecodedAudio>>,
    loading_audio: HashSet<PathBuf>,
    audio_decode_tx: Sender<(PathBuf, Result<DecodedAudio, String>)>,
    audio_decode_rx: Receiver<(PathBuf, Result<DecodedAudio, String>)>,
    acoustic_model_dir: Option<PathBuf>,
    acoustic_models: Vec<(String, PathBuf)>,
    vocoder_path: Option<PathBuf>,
    vocoder_offer: bool,
    vocoder_source: usize,
    vocoder_download_rx: Option<Receiver<Result<PathBuf, String>>>,
    vocoder_download_manual: bool,
    vocoder_update_rx: Option<Receiver<Result<Option<install::VocoderRelease>, String>>>,
    vocoder_update: Option<install::VocoderRelease>,
    vocoder_manual_open: bool,
    vocoder_versions_rx: Option<Receiver<Result<Vec<install::VocoderRelease>, String>>>,
    vocoder_versions: Vec<install::VocoderRelease>,
    vocoder_versions_error: Option<String>,
    vocoder_selected_version: usize,
    vocoder_download_dir: PathBuf,
    app_update_check_rx: Option<Receiver<Result<Option<AppRelease>, String>>>,
    app_update: Option<AppRelease>,
    app_update_download_rx: Option<Receiver<Result<PathBuf, String>>>,
    app_update_source: usize,
    skip_app_updates: bool,
    voicebank_archive: Option<PathBuf>,
    archive_voicebank_name: String,
    archive_avatar: String,
    archive_portrait: String,
    archive_images: Vec<String>,
    voicebank_install_rx: Option<Receiver<VoicebankInstallEvent>>,
    voicebank_install_progress: Option<(u64, u64, String)>,
    archive_name_encoding: TextEncoding,
    archive_content_encoding: TextEncoding,
    phonemer_path: Option<PathBuf>,
    phonemers: Vec<PathBuf>,
    neural_rx: Option<Receiver<Result<(Vec<f32>, usize, PathBuf, u16), String>>>,
    neural_rendering: bool,
    neural_track_rx: Option<Receiver<NeuralTrackEvent>>,
    neural_track_rendering: bool,
    neural_track_cancel: Option<Arc<AtomicBool>>,
    neural_track_job: u64,
    neural_track_auto_play: bool,
    neural_stream_started: bool,
    neural_stream_cursor_ms: f32,
    neural_stream_total_ms: f32,
    neural_track_progress: (usize, usize),
    auto_render_snapshot: Option<Project>,
    auto_render_pending_since: Option<Instant>,
    plugins: Vec<PluginEntry>,
    plugin_rx: Option<Receiver<PluginFinished>>,
    plugin_running: bool,

    playhead_ms: f32,
    follow_mode: FollowMode,
    follow_paused_by_user: bool,

    last_pcm: Vec<f32>,
    last_channels: u16,
    last_sr: usize,
    last_pcm_start_ms: f32,
    total_song_ms: f32,
    wave_peaks: Vec<f32>,

    current_cancel: Arc<AtomicBool>,
    chunk_states: Vec<u8>,
    chunk_ms: f32,
    stream_job_id: Option<u64>,

    job_counter: u64,
    rendering: bool,
    render_done: usize,
    render_total: usize,
    last_render_stats: String,
    cache_size: usize,
    status_msg: String,
}

/// Flat hairline section divider header used in the right Inspector (zero card boxes).
fn section_hdr(ui: &mut egui::Ui, title: &str) {
    ui.add_space(6.0);
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 18.0), Sense::hover());
    let p = ui.painter();
    p.text(
        Pos2::new(rect.left(), rect.center().y - 1.0),
        Align2::LEFT_CENTER,
        title,
        FontId::proportional(10.0),
        theme_text_muted(),
    );
    p.line_segment(
        [
            Pos2::new(rect.left(), rect.bottom() - 1.0),
            Pos2::new(rect.right(), rect.bottom() - 1.0),
        ],
        Stroke::new(1.0_f32, theme_border()),
    );
    ui.add_space(4.0);
}

/// Flat compact single-row inline slider: [Label 62px] [Slider flex] [Value 46px mono].
/// Double-click label or slider resets to `default_val`.
fn inline_slider_row(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f32,
    range: RangeInclusive<f32>,
    value_text: String,
    default_val: f32,
) -> bool {
    let modified = (*val - default_val).abs() > 1e-3;
    let mut changed = false;
    let total_w = ui.available_width().max(120.0);
    let lbl_w = 58.0_f32;
    let val_w = 48.0_f32;
    let gap = 6.0_f32;
    let slider_w = (total_w - lbl_w - val_w - gap * 2.0).max(40.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        let (lr, lresp) = ui.allocate_exact_size(Vec2::new(lbl_w, 18.0), Sense::click());
        ui.painter().text(
            Pos2::new(lr.left(), lr.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.0),
            if modified { theme_text_primary() } else { theme_text_secondary() },
        );
        if lresp.on_hover_text("Double-click to reset").double_clicked() {
            *val = default_val;
            changed = true;
        }

        let old_w = ui.spacing().slider_width;
        ui.spacing_mut().slider_width = slider_w;
        let sr = ui
            .add(egui::Slider::new(val, range).show_value(false))
            .on_hover_text("Double-click to reset");
        ui.spacing_mut().slider_width = old_w;
        if sr.double_clicked() {
            *val = default_val;
            changed = true;
        } else if sr.changed() {
            changed = true;
        }

        let (vr, vresp) = ui.allocate_exact_size(Vec2::new(val_w, 18.0), Sense::click());
        ui.painter().text(
            Pos2::new(vr.right(), vr.center().y),
            Align2::RIGHT_CENTER,
            value_text,
            FontId::monospace(10.5),
            if modified { theme_accent() } else { theme_text_secondary() },
        );
        if vresp.on_hover_text("Double-click to reset").double_clicked() {
            *val = default_val;
            changed = true;
        }
    });
    ui.add_space(1.0);
    changed
}

fn wave_icon_btn(ui: &mut egui::Ui, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 28.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let (bg, border, fg) = if active {
        (theme_accent_active_bg(), theme_accent(), theme_text_primary())
    } else if hovered {
        (theme_bg_ctrl_hover(), theme_border_strong(), theme_text_secondary())
    } else {
        (Color32::TRANSPARENT, theme_border(), theme_text_muted())
    };
    p.rect_filled(rect, CornerRadius::same(3), bg);
    p.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    let c = rect.center();
    let bars = [0.28_f32, 0.72, 1.0, 0.56, 0.82, 0.34];
    for (i, &amp) in bars.iter().enumerate() {
        let x = c.x - 8.2 + i as f32 * 3.3;
        let h = amp * 7.4;
        p.line_segment([Pos2::new(x, c.y - h), Pos2::new(x, c.y + h)], Stroke::new(1.8_f32, fg));
    }
    resp
}

fn rail_tab_icon_btn(ui: &mut egui::Ui, tab: InspectorTab, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(36.0, 36.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let bg = if active {
        theme_accent_active_bg()
    } else if hovered {
        theme_bg_ctrl_hover()
    } else {
        Color32::TRANSPARENT
    };
    p.rect_filled(rect, CornerRadius::same(4), bg);
    if active {
        p.rect_filled(
            Rect::from_min_max(
                Pos2::new(rect.right() + 2.0, rect.top() + 6.0),
                Pos2::new(rect.right() + 4.5, rect.bottom() - 6.0),
            ),
            0.0,
            theme_accent(),
        );
    }
    let fg = if active {
        theme_text_primary()
    } else if hovered {
        Color32::from_rgb(205, 210, 218)
    } else {
        theme_text_secondary()
    };
    let c = rect.center();
    let st = Stroke::new(1.7_f32, fg);
    match tab {
        InspectorTab::Dsp => {
            // 3 vertical EQ faders
            for (dx, ky) in [(-7.0_f32, -3.2_f32), (0.0, 3.8), (7.0, -1.2)] {
                p.line_segment([Pos2::new(c.x + dx, c.y - 7.8), Pos2::new(c.x + dx, c.y + 7.8)], st);
                p.circle_filled(Pos2::new(c.x + dx, c.y + ky), 2.6, fg);
            }
        }
        InspectorTab::Note => {
            // Crisp eighth note
            p.circle_filled(Pos2::new(c.x - 2.8, c.y + 5.2), 3.6, fg);
            p.line_segment([Pos2::new(c.x + 0.4, c.y + 5.2), Pos2::new(c.x + 0.4, c.y - 7.6)], Stroke::new(1.8_f32, fg));
            p.line_segment([Pos2::new(c.x + 0.4, c.y - 7.6), Pos2::new(c.x + 6.8, c.y - 4.4)], Stroke::new(2.3_f32, fg));
        }
        InspectorTab::Sys => {
            // Minimal chip/CPU icon
            let body = Rect::from_center_size(c, Vec2::splat(12.0));
            p.rect_stroke(body, CornerRadius::same(2), st, StrokeKind::Inside);
            p.rect_filled(Rect::from_center_size(c, Vec2::splat(4.6)), CornerRadius::same(1), fg);
            for d in [-3.4_f32, 3.4] {
                p.line_segment([Pos2::new(c.x + d, body.top() - 3.2), Pos2::new(c.x + d, body.top())], st);
                p.line_segment([Pos2::new(c.x + d, body.bottom()), Pos2::new(c.x + d, body.bottom() + 3.2)], st);
                p.line_segment([Pos2::new(body.left() - 3.2, c.y + d), Pos2::new(body.left(), c.y + d)], st);
                p.line_segment([Pos2::new(body.right(), c.y + d), Pos2::new(body.right() + 3.2, c.y + d)], st);
            }
        }
        InspectorTab::Voices => {
            // Clean avatar/bust icon for voicebank library
            p.circle_stroke(Pos2::new(c.x, c.y - 3.4), 4.0, st);
            let mut arc_pts = Vec::with_capacity(9);
            for i in 0..=8 {
                let ang = std::f32::consts::PI * (i as f32 / 8.0);
                arc_pts.push(Pos2::new(c.x - ang.cos() * 7.2, c.y + 8.0 - ang.sin() * 5.2));
            }
            p.add(egui::Shape::line(arc_pts, st));
        }
    }
    resp
}

fn close_icon_btn(ui: &mut egui::Ui) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    if hovered {
        p.rect_filled(rect, CornerRadius::same(3), theme_bg_ctrl_hover());
    }
    let fg = if hovered { theme_text_primary() } else { theme_text_muted() };
    let c = rect.center();
    p.line_segment([Pos2::new(c.x - 5.0, c.y - 5.0), Pos2::new(c.x + 5.0, c.y + 5.0)], Stroke::new(1.7_f32, fg));
    p.line_segment([Pos2::new(c.x + 5.0, c.y - 5.0), Pos2::new(c.x - 5.0, c.y + 5.0)], Stroke::new(1.7_f32, fg));
    resp
}

fn transport_icon_btn(ui: &mut egui::Ui, kind: &str, active: bool, enabled: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 28.0), if enabled { Sense::click() } else { Sense::hover() });
    let hovered = enabled && resp.hovered();
    let p = ui.painter();
    let bg = if active {
        Color32::from_rgb(92, 46, 46)
    } else if hovered {
        theme_bg_ctrl_hover()
    } else {
        theme_bg_ctrl()
    };
    let border = if active {
        ACCENT_RED
    } else if hovered {
        theme_border_strong()
    } else {
        theme_border()
    };
    p.rect_filled(rect, CornerRadius::same(3), bg);
    p.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    let fg = if !enabled {
        theme_text_muted()
    } else if active {
        Color32::from_rgb(235, 195, 195)
    } else {
        theme_text_primary()
    };
    let c = rect.center();
    match kind {
        "rewind" => {
            p.line_segment([Pos2::new(c.x - 6.0, c.y - 6.0), Pos2::new(c.x - 6.0, c.y + 6.0)], Stroke::new(2.0_f32, fg));
            let tri = vec![
                Pos2::new(c.x + 6.0, c.y - 6.0),
                Pos2::new(c.x + 6.0, c.y + 6.0),
                Pos2::new(c.x - 3.2, c.y),
            ];
            p.add(egui::Shape::convex_polygon(tri, fg, Stroke::NONE));
        }
        "play" => {
            let tri = vec![
                Pos2::new(c.x - 4.8, c.y - 6.6),
                Pos2::new(c.x - 4.8, c.y + 6.6),
                Pos2::new(c.x + 6.6, c.y),
            ];
            p.add(egui::Shape::convex_polygon(tri, if enabled { ACCENT_SAGE } else { theme_text_muted() }, Stroke::NONE));
        }
        "stop" => {
            p.rect_filled(Rect::from_center_size(c, Vec2::splat(11.0)), CornerRadius::same(1), fg);
        }
        "play_sel" => {
            let tri = vec![
                Pos2::new(c.x - 6.2, c.y - 6.0),
                Pos2::new(c.x - 6.2, c.y + 6.0),
                Pos2::new(c.x + 2.8, c.y),
            ];
            p.add(egui::Shape::convex_polygon(tri, fg, Stroke::NONE));
            p.line_segment([Pos2::new(c.x + 5.6, c.y - 6.0), Pos2::new(c.x + 5.6, c.y + 6.0)], Stroke::new(2.0_f32, fg));
        }
        _ => {}
    }
    resp
}

fn tool_icon_btn(ui: &mut egui::Ui, tool: ToolMode, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 28.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let is_pitch = tool == ToolMode::PitchDraw;
    let (bg, border, fg) = if active {
        if is_pitch {
            (
                Color32::from_rgba_unmultiplied(ACCENT_AMBER.r(), ACCENT_AMBER.g(), ACCENT_AMBER.b(), 44),
                ACCENT_AMBER,
                Color32::from_rgb(245, 200, 128),
            )
        } else {
            (theme_accent_active_bg(), theme_accent(), theme_text_primary())
        }
    } else if hovered {
        (theme_bg_ctrl_hover(), theme_border_strong(), theme_text_primary())
    } else {
        (
            Color32::TRANSPARENT,
            theme_border(),
            if is_pitch { ACCENT_AMBER } else { theme_text_secondary() },
        )
    };
    p.rect_filled(rect, CornerRadius::same(3), bg);
    p.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    let c = rect.center();
    match tool {
        ToolMode::Select => {
            // Classic DAW arrow pointer
            let arrow = vec![
                Pos2::new(c.x - 5.2, c.y - 7.8),
                Pos2::new(c.x - 5.2, c.y + 6.4),
                Pos2::new(c.x - 1.5, c.y + 3.1),
                Pos2::new(c.x + 1.3, c.y + 7.8),
                Pos2::new(c.x + 3.5, c.y + 6.6),
                Pos2::new(c.x + 0.8, c.y + 2.1),
                Pos2::new(c.x + 5.6, c.y + 1.7),
            ];
            p.add(egui::Shape::convex_polygon(arrow, fg, Stroke::NONE));
        }
        ToolMode::Pencil => {
            // Crisp angled pencil icon
            let body = vec![
                Pos2::new(c.x - 3.4, c.y + 1.0),
                Pos2::new(c.x + 4.4, c.y - 6.8),
                Pos2::new(c.x + 7.2, c.y - 4.0),
                Pos2::new(c.x - 0.6, c.y + 3.8),
            ];
            p.add(egui::Shape::convex_polygon(body, fg, Stroke::NONE));
            let tip = vec![
                Pos2::new(c.x - 3.4, c.y + 1.0),
                Pos2::new(c.x - 0.6, c.y + 3.8),
                Pos2::new(c.x - 6.8, c.y + 7.0),
            ];
            p.add(egui::Shape::convex_polygon(tip, fg, Stroke::NONE));
        }
        ToolMode::PitchDraw => {
            // Smooth pitch wave curve
            let pts: Vec<Pos2> = (0..=10)
                .map(|i| {
                    let u = i as f32 / 10.0;
                    let x = c.x - 8.8 + u * 17.6;
                    let y = c.y - (u * std::f32::consts::TAU).sin() * 4.8;
                    Pos2::new(x, y)
                })
                .collect();
            p.add(egui::Shape::line(pts, Stroke::new(2.0_f32, fg)));
        }
        ToolMode::Split => {
            p.line_segment(
                [Pos2::new(c.x - 6.0, c.y + 6.0), Pos2::new(c.x + 6.0, c.y - 6.0)],
                Stroke::new(2.0_f32, fg),
            );
            p.line_segment(
                [Pos2::new(c.x - 5.0, c.y - 6.0), Pos2::new(c.x - 1.0, c.y - 2.0)],
                Stroke::new(1.5_f32, fg),
            );
            p.line_segment(
                [Pos2::new(c.x + 1.0, c.y + 2.0), Pos2::new(c.x + 5.0, c.y + 6.0)],
                Stroke::new(1.5_f32, fg),
            );
        }
    }
    resp
}

fn magnet_icon_btn(ui: &mut egui::Ui, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 28.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let (bg, border, fg) = if active {
        (theme_accent_active_bg(), theme_accent(), theme_text_primary())
    } else if hovered {
        (theme_bg_ctrl_hover(), theme_border_strong(), theme_text_secondary())
    } else {
        (Color32::TRANSPARENT, theme_border(), theme_text_muted())
    };
    p.rect_filled(rect, CornerRadius::same(3), bg);
    p.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    // U-shaped horseshoe magnet
    let c = rect.center();
    let mut pts = Vec::with_capacity(11);
    pts.push(Pos2::new(c.x - 5.2, c.y - 6.0));
    for i in 0..=8 {
        let ang = std::f32::consts::PI * (1.0 - i as f32 / 8.0);
        pts.push(Pos2::new(c.x - ang.cos() * 5.2, c.y + 1.2 + ang.sin() * 5.4));
    }
    pts.push(Pos2::new(c.x + 5.2, c.y - 6.0));
    p.add(egui::Shape::line(pts, Stroke::new(2.4_f32, fg)));
    let cap_col = if active { theme_accent() } else { fg };
    p.line_segment([Pos2::new(c.x - 5.2, c.y - 6.8), Pos2::new(c.x - 5.2, c.y - 3.6)], Stroke::new(2.6_f32, cap_col));
    p.line_segment([Pos2::new(c.x + 5.2, c.y - 6.8), Pos2::new(c.x + 5.2, c.y - 3.6)], Stroke::new(2.6_f32, cap_col));
    resp
}

/// Crisp vector icon for arrangement clip split (two clip halves + vertical cut blade).
fn arr_split_icon_btn(ui: &mut egui::Ui, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 28.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let (bg, border, fg) = if active {
        (
            Color32::from_rgba_unmultiplied(ACCENT_AMBER.r(), ACCENT_AMBER.g(), ACCENT_AMBER.b(), 44),
            ACCENT_AMBER,
            Color32::from_rgb(245, 204, 136),
        )
    } else if hovered {
        (theme_bg_ctrl_hover(), theme_border_strong(), theme_text_primary())
    } else {
        (Color32::TRANSPARENT, theme_border(), theme_text_secondary())
    };
    p.rect_filled(rect, CornerRadius::same(3), bg);
    p.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    let c = rect.center();
    let left_clip = Rect::from_min_max(Pos2::new(c.x - 9.5, c.y - 3.5), Pos2::new(c.x - 2.2, c.y + 6.0));
    let right_clip = Rect::from_min_max(Pos2::new(c.x + 2.2, c.y - 3.5), Pos2::new(c.x + 9.5, c.y + 6.0));
    let fill_a = Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), if active { 72 } else { 42 });
    p.rect_filled(left_clip, CornerRadius::same(1), fill_a);
    p.rect_stroke(left_clip, CornerRadius::same(1), Stroke::new(1.2_f32, fg), StrokeKind::Inside);
    p.rect_filled(right_clip, CornerRadius::same(1), fill_a);
    p.rect_stroke(right_clip, CornerRadius::same(1), Stroke::new(1.2_f32, fg), StrokeKind::Inside);

    // Cut blade + top notch
    let cut_col = if active { ACCENT_AMBER } else { fg };
    p.line_segment([Pos2::new(c.x, c.y - 8.5), Pos2::new(c.x, c.y + 8.5)], Stroke::new(1.6_f32, cut_col));
    let tri = vec![
        Pos2::new(c.x - 2.8, c.y - 8.8),
        Pos2::new(c.x + 2.8, c.y - 8.8),
        Pos2::new(c.x, c.y - 5.2),
    ];
    p.add(egui::Shape::convex_polygon(tri, cut_col, Stroke::NONE));
    resp
}

fn flat_choice_btn(ui: &mut egui::Ui, label: &str, active: bool, accent: Color32) -> bool {
    let txt = RichText::new(label)
        .size(11.0)
        .color(if active { theme_text_primary() } else { theme_text_secondary() });
    let btn = egui::Button::new(txt)
        .fill(if active {
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 44)
        } else {
            theme_bg_ctrl()
        })
        .stroke(Stroke::new(1.0_f32, if active { accent } else { theme_border() }))
        .corner_radius(CornerRadius::same(2));
    ui.add_sized([ui.available_width(), 22.0], btn).clicked()
}

fn format_timecode(ms: f32) -> String {
    let sec = ms.max(0.0) / 1000.0;
    let m = (sec / 60.0).floor() as u32;
    let s = sec - m as f32 * 60.0;
    format!("{m:02}:{s:04.1}")
}

fn discover_acoustic_models() -> Vec<(String, PathBuf)> {
    let mut roots = vec![install::user_data_dir().join("Singers")];
    let mut add_ancestors = |start: &Path| {
        for dir in start.ancestors() {
            roots.push(dir.join("Singers"));
            roots.push(dir.join("checkpoints"));
            roots.push(dir.join("src").join("checkpoints"));
            roots.push(dir.join("release").join("Singers"));
        }
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            add_ancestors(dir);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        add_ancestors(&cwd);
    }

    let mut models = Vec::new();
    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let dirs = if root.join("model_meta.json").is_file() || root.join("onnx").join("model_meta.json").is_file() {
            vec![root.clone()]
        } else {
            std::fs::read_dir(&root).ok().into_iter().flatten()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect()
        };
        for path in dirs {
            let has_meta = path.join("model_meta.json").is_file() || path.join("onnx").join("model_meta.json").is_file();
            if !has_meta || models.iter().any(|(_, existing)| existing == &path) {
                continue;
            }
            let fallback_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Acoustic model".into());
            let (configured_name, _, _) = read_voicebank_yaml(&path);
            let name = configured_name.unwrap_or(fallback_name);
            models.push((name, path));
        }
    }
    models
}

fn executable_dir_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.extend(parent.ancestors().map(Path::to_path_buf));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.extend(cwd.ancestors().map(Path::to_path_buf));
    }
    dirs
}

fn default_vocoder_path() -> Option<PathBuf> {
    let folder = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02";
    let user_model = install::user_data_dir().join(folder).join("model.onnx");
    if user_model.is_file() { return Some(user_model); }
    executable_dir_candidates().into_iter()
        .map(|dir| dir.join(folder).join("model.onnx"))
        .find(|path| path.is_file())
}

fn discover_phonemers() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for dir in executable_dir_candidates() {
        let phonemer_dir = dir.join("Phonemers");
        let Ok(entries) = std::fs::read_dir(phonemer_dir) else { continue; };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() && (if cfg!(windows) {
                path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
            } else {
                path.extension().is_none()
            })
                && !found.contains(&path)
            {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn default_phonemer_path() -> Option<PathBuf> {
    let phonemers = discover_phonemers();
    ["jp-ddy-ysq", "ipa-ysq", "english_dict_lookup", "ch-ddy-ysq"]
        .iter()
        .find_map(|name| {
            let filename = format!("{name}{}", std::env::consts::EXE_SUFFIX);
            phonemers.iter().find(|path| path.file_name().is_some_and(|n| n.eq_ignore_ascii_case(&filename))).cloned()
        })
}

fn executable_cache_file(prefix: &str) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("获取程序目录失败: {e}"))?;
    let exe_dir = exe.parent().ok_or_else(|| "无法确定程序目录".to_string())?;
    let cache_dir = exe_dir.join("cache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("创建缓存目录失败: {e}"))?;
    Ok(cache_dir.join(format!("{prefix}_{}.e2s", std::process::id())))
}

fn plugin_config_path() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("获取程序目录失败: {e}"))?;
    let exe_dir = exe.parent().ok_or_else(|| "无法确定程序目录".to_string())?;
    Ok(exe_dir.join("Plugins").join("plugins.json"))
}

fn load_plugins() -> Result<Vec<PluginEntry>, String> {
    let config_path = plugin_config_path()?;
    if !config_path.is_file() { return Ok(Vec::new()); }
    let raw = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("读取插件配置失败: {e}"))?;
    let mut config: PluginConfigFile = serde_json::from_str(&raw)
        .map_err(|e| format!("解析插件配置失败: {e}"))?;
    let base = config_path.parent().ok_or_else(|| "插件配置路径无效".to_string())?;
    for plugin in &mut config.plugins {
        if plugin.executable.is_relative() {
            plugin.executable = base.join(&plugin.executable);
        }
    }
    config.plugins.retain(|plugin| !plugin.name.trim().is_empty());
    Ok(config.plugins)
}

fn parse_e2s_with_phonemer(
    input: &std::path::Path,
    phonemer: Option<&std::path::Path>,
) -> Result<easy2sound::e2s::E2sProject, String> {
    let Some(phonemer) = phonemer else {
        return easy2sound::e2s::parse_e2s_file(input).map_err(|e| format!("读取 .e2s 失败: {e}"));
    };
    if !phonemer.is_file() {
        return Err(format!("phonemer 不存在: {}", phonemer.display()));
    }
    let temp = executable_cache_file("phonemer_render")?;
    let text = std::fs::read_to_string(input).map_err(|e| format!("读取待处理 .e2s 失败: {e}"))?;
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let mut note_number = 0usize;
    for line in &mut lines {
        let trimmed = line.trim();
        if trimmed.starts_with("[#") && trimmed.ends_with("]:") {
            note_number += 1;
            *line = format!("{note_number}:");
        }
    }
    let phonemer_header = format!("phonemer={}", phonemer.file_name().unwrap_or_default().to_string_lossy());
    if let Some(idx) = lines.iter().position(|line| line.trim().starts_with("phonemer=")) {
        lines[idx] = phonemer_header;
    } else {
        let insert_at = lines.iter().position(|line| line.trim().ends_with(':') && !line.contains('=')).unwrap_or(lines.len());
        lines.insert(insert_at, phonemer_header);
    }
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(lyric) = trimmed.strip_prefix("lyric=") {
            let mut end = i + 1;
            while end < lines.len() {
                let candidate = lines[end].trim();
                if candidate.ends_with(':') && !candidate.contains('=') { break; }
                end += 1;
            }
            if let Some(phone_idx) = (i + 1..end).find(|&idx| lines[idx].trim().starts_with("phoneme=")) {
                let existing = lines[phone_idx].trim()
                    .strip_prefix("phoneme=")
                    .map(str::trim)
                    .unwrap_or("");
                // Imported scores often store the lyric itself as a placeholder phoneme.
                // Leave actual manual phoneme edits intact, but let the selected phonemer
                // regenerate empty/placeholder values from the lyric.
                let existing_is_silence = matches!(
                    existing.to_ascii_lowercase().as_str(),
                    "sil" | "<sil>" | "sp" | "pau" | "ap" | "ep"
                );
                let lyric_is_silence = matches!(
                    lyric.trim().to_ascii_lowercase().as_str(),
                    "sil" | "<sil>" | "sp" | "pau" | "ap" | "ep" | "r"
                );
                if existing.is_empty() || existing == lyric.trim() || (existing_is_silence && !lyric_is_silence) {
                    lines[phone_idx] = "phoneme=".into();
                }
            } else {
                lines.insert(i + 1, "phoneme=".into());
                i += 1;
            }
        }
        i += 1;
    }
    std::fs::write(&temp, lines.join("\n")).map_err(|e| format!("写入 Phonemer 缓存失败: {e}"))?;
    let mut command = std::process::Command::new(phonemer);
    command
        .arg(&temp)
        .current_dir(phonemer.parent().unwrap_or_else(|| std::path::Path::new(".")));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let status = command
        .status()
        .map_err(|e| format!("启动 phonemer 失败: {e}"));
    let result = match status {
        Ok(s) if s.success() => {
            let mut score = easy2sound::e2s::parse_e2s_file(&temp)
                .map_err(|e| format!("读取 phonemer 输出失败: {e}"))?;
            let restore_sustain = |notes: &mut [easy2sound::e2s::Note]| {
                for note in notes {
                    if matches!(note.lyric.trim(), "-" | "+" | "ー" | "—" | "~" | "～") {
                        note.phoneme = note.lyric.trim().to_string();
                    }
                }
            };
            restore_sustain(&mut score.notes);
            for track in &mut score.tracks { restore_sustain(&mut track.notes); }
            Ok(score)
        },
        Ok(s) => Err(format!("phonemer 退出码: {s}")),
        Err(e) => Err(e),
    };
    result
}

fn parse_e2s_with_track_phonemers(
    input: &std::path::Path,
    global_phonemer: Option<&std::path::Path>,
) -> Result<easy2sound::e2s::E2sProject, String> {
    let mut project = easy2sound::e2s::parse_e2s_file(input)
        .map_err(|e| format!("读取 .e2s 失败: {e}"))?;
    if project.tracks.is_empty() {
        return parse_e2s_with_phonemer(input, global_phonemer);
    }
    for track_idx in 0..project.tracks.len() {
        if project.tracks[track_idx].file.is_some() || project.tracks[track_idx].notes.is_empty() {
            continue;
        }
        let track_phonemer = project.tracks[track_idx].phonemer.trim();
        let selected = if track_phonemer.is_empty() {
            global_phonemer.map(Path::to_path_buf)
        } else {
            let path = PathBuf::from(track_phonemer);
            Some(if path.is_absolute() { path } else { input.parent().unwrap_or(Path::new(".")).join(path) })
        };
        let Some(selected) = selected else { continue; };
        if !selected.is_file() {
            return Err(format!("轨道“{}”的 phonemer 不存在: {}", project.tracks[track_idx].name, selected.display()));
        }
        let isolated_path = executable_cache_file("track_phonemer_input")?;
        let isolated = easy2sound::e2s::E2sProject {
            resampler: project.resampler.clone(),
            wavtool: project.wavtool.clone(),
            singer: project.tracks[track_idx].singer.clone(),
            phonemer: String::new(),
            tempo: project.tempo,
            notes: Vec::new(),
            tracks: vec![project.tracks[track_idx].clone()],
        };
        easy2sound::e2s::write_e2s_file(&isolated_path, &isolated)
            .map_err(|e| format!("写入 phonemer 临时工程失败: {e}"))?;
        let resolved = parse_e2s_with_phonemer(&isolated_path, Some(&selected))?;
        if let Some(resolved_track) = resolved.tracks.into_iter().find(|track| track.file.is_none()) {
            project.tracks[track_idx].notes = resolved_track.notes;
        }
    }
    Ok(project)
}

fn collect_resolved_phonemes(
    source: &Project,
    resolved: &easy2sound::e2s::E2sProject,
) -> Vec<(usize, u64, String)> {
    let mut updates = Vec::new();
    let mut used_ids = HashSet::new();
    for (track_idx, resolved_track) in resolved.tracks.iter().enumerate() {
        if resolved_track.file.is_some() {
            continue;
        }
        let Some(track) = source.tracks.get(track_idx) else { break; };
        let mut tick = 0i64;
        for resolved_note in &resolved_track.notes {
            let midi = resolved_note.note_num
                .unwrap_or_else(|| easy2sound::e2s::note_name_to_midi(&resolved_note.pitch));
            if let Some(note) = track.notes.iter().find(|note| {
                !used_ids.contains(&note.id)
                    && note.pos_tick == tick
                    && note.tone == midi
                    && note.lyric.trim() == resolved_note.lyric.trim()
            }) {
                used_ids.insert(note.id);
                updates.push((track_idx, note.id, resolved_note.phoneme.clone()));
            }
            let dur = (resolved_note.length.max(1) as i64 * source.resolution / 480).max(1);
            tick = tick.saturating_add(dur);
        }
    }
    updates
}

fn split_e2s_notes_into_phrases(
    notes: &[easy2sound::e2s::Note],
    bpm: f32,
) -> Vec<(f32, Vec<easy2sound::e2s::Note>)> {
    let mut phrases = Vec::new();
    let mut timeline_ms = 0.0f32;
    let mut phrase_start_ms = 0.0f32;
    let mut phrase_notes = Vec::new();
    for note in notes {
        let phone = if note.phoneme.trim().is_empty() { &note.lyric } else { &note.phoneme };
        let is_silence = matches!(
            phone.trim().to_ascii_lowercase().as_str(),
            "" | "sil" | "<sil>" | "sp" | "pau" | "ap" | "ep" | "r"
        );
        if is_silence {
            if !phrase_notes.is_empty() {
                phrases.push((phrase_start_ms, std::mem::take(&mut phrase_notes)));
            }
        } else {
            if phrase_notes.is_empty() { phrase_start_ms = timeline_ms; }
            phrase_notes.push(note.clone());
        }
        let note_bpm = note.tempo.unwrap_or(bpm).max(1.0);
        timeline_ms += easy2sound::e2s::ticks_to_ms(note.length.max(1) as f32, note_bpm);
    }
    if !phrase_notes.is_empty() {
        phrases.push((phrase_start_ms, phrase_notes));
    }
    phrases
}

/// Convert UST/MIDI into a temporary native E2S beside the running executable,
/// then load that file through the regular E2S project importer.
fn import_score_via_cache(path: &Path) -> Result<Project, String> {
    let stem = path.file_stem().map(|s| s.to_string_lossy()).unwrap_or_default();
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis()).unwrap_or_default();
    let exe_dir = std::env::current_exe().map_err(|e| format!("获取程序目录失败: {e}"))?
        .parent().ok_or_else(|| "无法确定程序目录".to_string())?.to_path_buf();
    let cache_dir = exe_dir.join("cache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("创建导入缓存目录失败: {e}"))?;
    let cached_e2s = cache_dir.join(format!("import_{}_{}_{}.e2s", stem, std::process::id(), nonce));
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "ust" => {
            let converted = easy2sound::ust::parse_ust_to_e2s(path)
                .map_err(|e| format!("转换 UST 失败: {e}"))?;
            easy2sound::e2s::write_e2s_file(&cached_e2s, &converted)
                .map_err(|e| format!("写入 UST 转换缓存失败: {e}"))?;
        }
        "mid" | "midi" => {
            let converted = import_midi(path)?;
            converted.save_e2s(&cached_e2s)?;
        }
        _ => return Err(format!("不支持的音符文件格式: .{ext}")),
    }
    let mut project = Project::import_e2s(&cached_e2s)?;
    project.name = stem.into_owned();
    Ok(project)
}

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_cjk_fonts(&cc.egui_ctx);
        let prefs = load_prefs();
        let app_update_check_rx = if prefs.skip_app_updates { None } else {
            let (tx, rx) = mpsc::channel();
            let ctx = cc.egui_ctx.clone();
            std::thread::spawn(move || { let _ = tx.send(update::check()); ctx.request_repaint(); });
            Some(rx)
        };
        apply_studio_theme(&cc.egui_ctx, prefs.theme.eq_ignore_ascii_case("light"), prefs.accent_rgb);
        let acoustic_models = discover_acoustic_models();
        let preferred_model = prefs.acoustic_model_dir.as_deref().map(PathBuf::from)
            .filter(|path| path.is_dir())
            .and_then(|path| acoustic_models.iter().find(|(_, candidate)| candidate == &path).cloned())
            .or_else(|| acoustic_models.iter().find(|(name, _)| name == "teto_roma_vcv-TIFA").cloned())
            .or_else(|| acoustic_models.first().cloned());
        let default_model_dir = preferred_model.as_ref().map(|(_, path)| path.clone());
        let default_vocoder = prefs.vocoder_path.as_deref().map(PathBuf::from)
            .filter(|path| path.is_file())
            .or_else(default_vocoder_path);
        let vocoder_update_rx = default_vocoder.as_ref().map(|path| {
            let (tx, rx) = mpsc::channel();
            let path = path.clone();
            let ctx = cc.egui_ctx.clone();
            std::thread::spawn(move || {
                let _ = tx.send(install::check_vocoder_update(&path));
                ctx.request_repaint();
            });
            rx
        });
        let default_phonemer = prefs.phonemer_path.as_deref().map(PathBuf::from)
            .filter(|path| path.is_file())
            .or_else(default_phonemer_path);
        let phonemers = discover_phonemers();

        let mut project = Project::empty();
        project.active_track_mut().name = format!("{} 1", tr(prefs.lang, "Track"));
        let voicebank_dirs = default_voicebank_dirs();
        let voicebanks = scan_voicebanks(&voicebank_dirs);
        let mut loaded_vbs: HashMap<PathBuf, Arc<Voicebank>> = HashMap::new();
        let mut init_status = "No voicebank — File > Add VB Dir".to_string();
        if let Some((model_name, _)) = &preferred_model {
            project.active_track_mut().singer_name = model_name.clone();
            init_status = format!("AI voicebank: {model_name} · Init engine...");
        } else {
            let preferred_idx = voicebanks
                .iter()
                .position(|v| v.name.contains("闇音レンリ") || v.name.contains("レンリ"))
                .or_else(|| if voicebanks.is_empty() { None } else { Some(0) });
            if let Some(i) = preferred_idx {
                let sum = &voicebanks[i];
                if let Ok(vb) = Voicebank::load(&sum.root_dir) {
                    init_status = format!("Loaded {} ({} oto) · Init engine...", vb.name, vb.entries.len());
                    project.active_track_mut().singer_name = vb.name.clone();
                    loaded_vbs.insert(sum.root_dir.clone(), Arc::new(vb));
                }
            }
        }

        let rx = spawn_engine_load(default_vocoder.clone(), &cc.egui_ctx);

        let mut piano = PianoRollState::default();
        piano.center_on_notes(&project);

        let custom_portrait_path = prefs.custom_portrait_path.as_deref().map(PathBuf::from);
        let (audio_decode_tx, audio_decode_rx) = mpsc::channel();
        let (avatar_tx, avatar_rx) = mpsc::channel();
        Self {
            project,
            saved_project: None,
            project_path: None,
            show_exit_prompt: false,
            allow_close_without_save: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            voicebank_dirs,
            voicebanks,
            loaded_vbs,
            engine: None,
            engine_rx: Some(rx),
            engine_error: None,
            http_bridge: None,
            bridge_msg: "Idle (avoids conflict with standalone :8572)".into(),
            dsp_cfg: Config::default(),
            synth: None,
            audio: AudioPlayer::new(),
            master_volume: 0.90,
            arrangement: ArrangementState::default(),
            piano,
            param_lane: ParamLaneState::default(),
            open_cards: [false; 4],
            card_order: Vec::new(),
            show_arrangement: true,
            show_param_lane: true,
            auto_pitch_style: AutoPitchStyle::Pop,
            auto_pitch_intensity: 1.0,
            lang: prefs.lang,
            theme_light: prefs.theme.eq_ignore_ascii_case("light"),
            accent_rgb: prefs.accent_rgb,
            show_portrait: prefs.show_portrait,
            custom_portrait_path,
            portrait_opacity: prefs.portrait_opacity.clamp(0.05, 0.90),
            portrait_scale: prefs.portrait_scale.clamp(0.40, 1.50),
            portrait_tex: None,
            portrait_loaded_path: None,
            portrait_loading_path: None,
            portrait_rx: None,
            avatar_textures: HashMap::new(),
            avatar_loading: HashSet::new(),
            avatar_failed: HashSet::new(),
            avatar_tx,
            avatar_rx,
            loaded_audio: HashMap::new(),
            loading_audio: HashSet::new(),
            audio_decode_tx,
            audio_decode_rx,
            acoustic_model_dir: default_model_dir,
            acoustic_models,
            vocoder_path: default_vocoder.clone(),
            vocoder_offer: default_vocoder.is_none(),
            vocoder_source: 0,
            vocoder_download_rx: None,
            vocoder_download_manual: false,
            vocoder_update_rx,
            vocoder_update: None,
            vocoder_manual_open: false,
            vocoder_versions_rx: None,
            vocoder_versions: Vec::new(),
            vocoder_versions_error: None,
            vocoder_selected_version: 0,
            vocoder_download_dir: install::user_data_dir(),
            app_update_check_rx,
            app_update: None,
            app_update_download_rx: None,
            app_update_source: 0,
            skip_app_updates: prefs.skip_app_updates,
            voicebank_archive: None,
            archive_voicebank_name: String::new(),
            archive_avatar: String::new(),
            archive_portrait: String::new(),
            archive_images: Vec::new(),
            voicebank_install_rx: None,
            voicebank_install_progress: None,
            archive_name_encoding: TextEncoding::Utf8,
            archive_content_encoding: TextEncoding::Utf8,
            phonemer_path: default_phonemer,
            phonemers,
            neural_rx: None,
            neural_rendering: false,
            neural_track_rx: None,
            neural_track_rendering: false,
            neural_track_cancel: None,
            neural_track_job: 0,
            neural_track_auto_play: false,
            neural_stream_started: false,
            neural_stream_cursor_ms: 0.0,
            neural_stream_total_ms: 0.0,
            neural_track_progress: (0, 0),
            auto_render_snapshot: None,
            auto_render_pending_since: None,
            plugins: load_plugins().unwrap_or_default(),
            plugin_rx: None,
            plugin_running: false,
            playhead_ms: 0.0,
            follow_mode: FollowMode::SmoothCenter,
            follow_paused_by_user: false,
            last_pcm: Vec::new(),
            last_channels: 2,
            last_sr: 44100,
            last_pcm_start_ms: 0.0,
            total_song_ms: 0.0,
            wave_peaks: Vec::new(),
            current_cancel: Arc::new(AtomicBool::new(false)),
            chunk_states: Vec::new(),
            chunk_ms: 3500.0,
            stream_job_id: None,
            job_counter: 0,
            rendering: false,
            render_done: 0,
            render_total: 0,
            last_render_stats: String::new(),
            cache_size: 0,
            status_msg: init_status,
        }
    }

    fn ensure_vb_loaded(&mut self, vb_idx: usize) -> Option<Arc<Voicebank>> {
        let sum = self.voicebanks.get(vb_idx)?;
        if let Some(vb) = self.loaded_vbs.get(&sum.root_dir) {
            return Some(Arc::clone(vb));
        }
        match Voicebank::load(&sum.root_dir) {
            Ok(vb) => {
                let arc = Arc::new(vb);
                self.status_msg = format!(
                    "Loaded {} ({} oto, {} colors)",
                    arc.name,
                    arc.entries.len(),
                    arc.color_options.len()
                );
                self.loaded_vbs.insert(sum.root_dir.clone(), Arc::clone(&arc));
                Some(arc)
            }
            Err(e) => {
                self.status_msg = format!("VB load failed: {e}");
                None
            }
        }
    }

    fn match_vb_idx_for_name(&self, singer_name: &str) -> Option<usize> {
        if self.acoustic_models.iter().any(|(name, _)| name == singer_name) {
            return None;
        }
        if singer_name.is_empty() {
            return if self.voicebanks.is_empty() { None } else { Some(0) };
        }
        self.voicebanks
            .iter()
            .position(|v| v.name == singer_name)
            .or_else(|| {
                self.voicebanks
                    .iter()
                    .position(|v| v.name.contains(singer_name) || singer_name.contains(&v.name))
            })
            .or_else(|| if self.voicebanks.is_empty() { None } else { Some(0) })
    }

    fn get_loaded_vb_for_track(&self, track_idx: usize) -> Option<Arc<Voicebank>> {
        let singer = &self.project.tracks.get(track_idx)?.singer_name;
        let idx = self.match_vb_idx_for_name(singer)?;
        let path = &self.voicebanks[idx].root_dir;
        self.loaded_vbs.get(path).cloned()
    }

    fn ensure_track_vb(&mut self, track_idx: usize) -> Option<Arc<Voicebank>> {
        let singer = self.project.tracks.get(track_idx)?.singer_name.clone();
        let idx = self.match_vb_idx_for_name(&singer)?;
        self.ensure_vb_loaded(idx)
    }

    fn rescan_voicebanks(&mut self) {
        self.voicebanks = scan_voicebanks(&self.voicebank_dirs);
        self.status_msg = format!("Scanned {} UTAU voicebank(s)", self.voicebanks.len());
    }

    fn pick_voicebank_dir(&mut self) {
        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
            if !self.voicebank_dirs.iter().any(|d| d == &dir) {
                self.voicebank_dirs.push(dir);
            }
            self.rescan_voicebanks();
        }
    }

    fn select_utau_vb_for_active_track(&mut self, vb_idx: usize) {
        let Some((name, _)) = self.voicebanks.get(vb_idx).map(|v| (v.name.clone(), v.root_dir.clone())) else {
            return;
        };
        self.project.active_track_mut().singer_name = name;
        self.project.active_track_mut().color_override.clear();
        self.portrait_loaded_path = None;
        let _ = self.ensure_vb_loaded(vb_idx);
    }

    fn select_ai_model_for_active_track(&mut self, name: String, path: PathBuf) {
        self.acoustic_model_dir = Some(path);
        self.project.active_track_mut().singer_name = name;
        self.project.active_track_mut().color_override.clear();
        self.save_ui_prefs();
    }

    fn push_undo(&mut self) {
        self.undo_stack.push(self.project.clone());
        if self.undo_stack.len() > 60 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn undo(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.project.clone());
            self.project = prev;
            self.status_msg = "Undo".into();
        }
    }

    fn redo(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.project.clone());
            self.project = next;
            self.status_msg = "Redo".into();
        }
    }

    fn run_auto_pitch(&mut self, style: AutoPitchStyle) {
        self.auto_pitch_style = style;
        self.push_undo();
        let bpm = self.project.bpm;
        let res = self.project.resolution;
        let intensity = self.auto_pitch_intensity;
        let only_sel = if self.piano.selected.is_empty() {
            None
        } else {
            Some(self.piano.selected.clone())
        };
        let tuned = generate_auto_pitch(
            self.project.active_track_mut(),
            bpm,
            res,
            style,
            intensity,
            only_sel.as_ref(),
        );
        self.status_msg = format!(
            "Auto-Pitch {} ({:.0}%) · {tuned}n",
            style.label(),
            intensity * 100.0
        );
    }

    fn smooth_active_pitch_curve(&mut self) {
        let range = if !self.piano.selected.is_empty() {
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            for n in &self.project.active_track().notes {
                if self.piano.selected.contains(&n.id) {
                    lo = lo.min(n.pos_tick - 40);
                    hi = hi.max(n.pos_tick + n.dur_tick + 40);
                }
            }
            if lo < hi { Some((lo.max(0), hi)) } else { None }
        } else if let (Some((&f, _)), Some((&l, _))) = (
            self.project.active_track().pitch_curve.first_key_value(),
            self.project.active_track().pitch_curve.last_key_value(),
        ) {
            Some((f, l))
        } else {
            None
        };
        if let Some((t0, t1)) = range {
            self.push_undo();
            self.project.active_track_mut().smooth_pitch_range(t0, t1);
            self.status_msg = "Smoothed PIT curve".into();
        }
    }

    fn reset_active_pitch(&mut self) {
        self.push_undo();
        let only_sel = if self.piano.selected.is_empty() {
            None
        } else {
            Some(self.piano.selected.clone())
        };
        reset_track_pitch(self.project.active_track_mut(), only_sel.as_ref());
        self.status_msg = "Reset pitch flat".into();
    }

    fn clear_openutau_cache(&mut self) {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let cache_dir = PathBuf::from(profile).join("Documents").join("OpenUtau").join("Cache");
            if cache_dir.is_dir() {
                let mut removed = 0usize;
                let mut skipped = 0usize;
                if let Ok(rd) = std::fs::read_dir(&cache_dir) {
                    for entry in rd.flatten() {
                        let p = entry.path();
                        let ok = if p.is_dir() {
                            std::fs::remove_dir_all(&p).is_ok()
                        } else {
                            std::fs::remove_file(&p).is_ok()
                        };
                        if ok { removed += 1; } else { skipped += 1; }
                    }
                }
                self.status_msg = format!("OU Cache cleared: {removed} ok, {skipped} skip");
            } else {
                self.status_msg = "OU Cache dir not found".into();
            }
        }
    }

    fn toggle_http_bridge(&mut self) {
        if let Some(b) = self.http_bridge.take() {
            b.stop();
            self.bridge_msg = "Stopped".into();
        } else if let Some(eng) = &self.engine {
            match HttpBridge::start(Arc::clone(eng), "127.0.0.1:8572") {
                Ok(b) => {
                    self.bridge_msg = format!("Listening http://{}", b.addr);
                    self.http_bridge = Some(b);
                }
                Err(e) => self.bridge_msg = e,
            }
        }
    }

    fn cycle_follow_mode(&mut self) {
        if self.follow_paused_by_user && self.audio.is_playing() {
            self.follow_paused_by_user = false;
            self.apply_playhead_follow();
            self.status_msg = "Follow resumed".into();
        } else {
            self.follow_mode = self.follow_mode.next();
            self.follow_paused_by_user = false;
            if self.audio.is_playing() {
                self.apply_playhead_follow();
            }
            self.status_msg = self.follow_mode.label().into();
        }
    }

    fn apply_playhead_follow(&mut self) {
        if self.follow_mode == FollowMode::Off || self.follow_paused_by_user {
            return;
        }
        let bpb = self.project.beats_per_bar.max(1) as f32;
        let ph_beats = self.project.ms_to_tick(self.playhead_ms.max(0.0)).max(0) as f32
            / self.project.resolution.max(1) as f32;
        let ph_piano_px = ph_beats * self.piano.px_per_beat;
        self.piano.scroll_x = compute_follow_scroll_x(
            self.follow_mode,
            self.piano.scroll_x,
            ph_piano_px,
            self.piano.last_canvas_w,
        );
        let ph_arr_px = (ph_beats / bpb) * self.arrangement.px_per_bar;
        self.arrangement.scroll_x = compute_follow_scroll_x(
            self.follow_mode,
            self.arrangement.scroll_x,
            ph_arr_px,
            self.arrangement.last_lane_w,
        );
    }

    fn trigger_ai_track_render(&mut self, track_idx: usize, only_selected: bool, auto_play: bool, export_path: Option<PathBuf>, ctx: &egui::Context) {
        if self.project.tracks.get(track_idx).is_none() { return; }
        let model_dir = self.acoustic_models.iter()
            .find(|(name, _)| name == &self.project.tracks[track_idx].singer_name)
            .map(|(_, path)| path.clone())
            .or_else(|| self.acoustic_model_dir.clone().filter(|path| path.is_dir()))
            .or_else(|| self.acoustic_models.first().map(|(_, path)| path.clone()));
        let Some(model_dir) = model_dir else {
            self.status_msg = "Choose an acoustic model folder in System settings first".into();
            return;
        };
        let Some(vocoder_path) = self.vocoder_path.clone().filter(|path| path.is_file()) else {
            self.vocoder_offer = true;
            self.status_msg = "HiFi-GAN 模型缺失，请选择下载来源".into();
            return;
        };
        if self.neural_track_rendering {
            self.status_msg = "AI render is already running".into();
            return;
        }

        let mut project = self.project.clone();
        if only_selected {
            let selected: HashSet<u64> = self.piano.selected.iter().copied().collect();
            if selected.is_empty() {
                self.status_msg = "Select notes to render".into();
                return;
            }
            for (idx, track) in project.tracks.iter_mut().enumerate() {
                if idx == track_idx { track.notes.retain(|note| selected.contains(&note.id)); }
                else { track.notes.clear(); }
            }
            project.audio_tracks.clear();
        }
        let phonemer_path = self.phonemer_path.clone().or_else(default_phonemer_path);
        let (tx, rx) = mpsc::channel();
        self.neural_track_rx = Some(rx);
        self.neural_track_rendering = true;
        self.neural_track_job = self.neural_track_job.wrapping_add(1);
        let job_id = self.neural_track_job;
        self.neural_track_auto_play = auto_play;
        self.neural_stream_started = false;
        self.neural_stream_cursor_ms = 0.0;
        self.neural_stream_total_ms = 0.0;
        self.neural_track_progress = (0, 0);
        self.status_msg = if let Some(path) = &export_path {
            format!("Rendering all tracks to {}", path.display())
        } else {
            "Rendering all vocal and audio tracks…".into()
        };
        let ctx = ctx.clone();
        let spawn_result = std::thread::Builder::new().name("e2s-ai-project-render".into()).spawn(move || {
            let result = (|| -> Result<(Vec<f32>, usize, f32), String> {
                let temp = executable_cache_file("ai_project_render")?;
                project.save_e2s(&temp).map_err(|e| format!("写入临时 E2S 工程失败: {e}"))?;
                let score = parse_e2s_with_track_phonemers(&temp, phonemer_path.as_deref())?;
                let phoneme_updates = collect_resolved_phonemes(&project, &score);
                if !phoneme_updates.is_empty() {
                    let _ = tx.send(NeuralTrackEvent::PhonemesResolved { job_id, updates: phoneme_updates });
                    ctx.request_repaint();
                }
                let renderer = easy2sound::renderer::Renderer::new(&model_dir, &vocoder_path, true)?;
                let sr = renderer.neural.sample_rate;
                let any_solo = score.tracks.iter().any(|track| track.solo);
                let mut mix: Vec<[f32; 2]> = Vec::new();
                let total_phrases: usize = score.tracks.iter()
                    .filter(|track| !track.mute && (!any_solo || track.solo) && track.file.is_none())
                    .map(|track| split_e2s_notes_into_phrases(&track.notes, score.tempo).len())
                    .sum();
                let mut phrase_index = 0usize;
                for track in &score.tracks {
                    if track.mute || (any_solo && !track.solo) { continue; }
                    let pan = track.pan.clamp(-1.0, 1.0);
                    let gain = track.volume.max(0.0);
                    let left_gain = gain * ((1.0 - pan) * 0.5).sqrt();
                    let right_gain = gain * ((1.0 + pan) * 0.5).sqrt();
                    if let Some(path) = &track.file {
                        let decoded = crate::audio_track::decode_audio_to_stereo(path, sr as u32)?;
                        let offset = (track.offset_ms.max(0.0) * sr as f32 / 1000.0).round() as usize;
                        let frames = decoded.pcm_stereo.len() / 2;
                        let end = offset.saturating_add(frames);
                        if mix.len() < end { mix.resize(end, [0.0, 0.0]); }
                        for frame in 0..frames {
                            let l = decoded.pcm_stereo[frame * 2] * gain * if pan > 0.0 { (1.0 - pan).sqrt() } else { 1.0 };
                            let r = decoded.pcm_stereo[frame * 2 + 1] * gain * if pan < 0.0 { (1.0 + pan).sqrt() } else { 1.0 };
                            mix[offset + frame][0] += l;
                            mix[offset + frame][1] += r;
                        }
                    } else if !track.notes.is_empty() {
                        for (phrase_start_ms, phrase_notes) in split_e2s_notes_into_phrases(&track.notes, score.tempo) {
                            let _ = tx.send(NeuralTrackEvent::RenderingPhrase {
                                job_id,
                                index: phrase_index,
                                total: total_phrases,
                            });
                            ctx.request_repaint();
                            let pcm = renderer.render_notes(&phrase_notes, score.tempo)?;
                            let offset = ((track.offset_ms + phrase_start_ms).max(0.0) * sr as f32 / 1000.0).round() as usize;
                            let end = offset.saturating_add(pcm.len());
                            if mix.len() < end { mix.resize(end, [0.0, 0.0]); }
                            for (frame, sample) in pcm.into_iter().enumerate() {
                                mix[offset + frame][0] += sample * left_gain;
                                mix[offset + frame][1] += sample * right_gain;
                            }
                            phrase_index += 1;
                        }
                    }
                }
                if mix.is_empty() { return Err("工程中没有可渲染的人声或已解码的音频轨".into()); }
                let peak = mix.iter().flat_map(|frame| frame.iter()).fold(0.0f32, |p, sample| p.max(sample.abs()));
                if peak > 0.98 { let limiter = 0.98 / peak; for frame in &mut mix { frame[0] *= limiter; frame[1] *= limiter; } }
                let total_ms = mix.len() as f32 * 1000.0 / sr as f32;
                let interleaved = mix.into_iter().flat_map(|frame| frame.into_iter()).collect();
                Ok((interleaved, sr, total_ms))
            })();
            match result {
                Ok((pcm_stereo, sr, total_ms)) => {
                    if let Some(path) = export_path {
                        let frames: Vec<[f32; 2]> = pcm_stereo.chunks_exact(2).map(|chunk| [chunk[0], chunk[1]]).collect();
                        if let Err(error) = easy2sound::audio::save_wav_stereo_16(&path, &frames, sr as u32) {
                            let _ = tx.send(NeuralTrackEvent::Failed { job_id, message: format!("保存 WAV 失败: {error}") });
                            ctx.request_repaint();
                            return;
                        }
                        let _ = tx.send(NeuralTrackEvent::Exported { job_id, result: Ok(path) });
                    }
                    let _ = tx.send(NeuralTrackEvent::ProjectReady { job_id, sample_rate: sr, total_ms, pcm_stereo, auto_play });
                    let _ = tx.send(NeuralTrackEvent::Done { job_id, cancelled: false });
                }
                Err(message) => { let _ = tx.send(NeuralTrackEvent::Failed { job_id, message }); }
            }
            ctx.request_repaint();
        });
        if spawn_result.is_err() {
            self.neural_track_rendering = false;
            self.neural_track_rx = None;
            self.status_msg = "Could not start the AI project render worker".into();
        }
    }
    fn trigger_render(&mut self, only_selected: bool, auto_play: bool, export_path: Option<PathBuf>, ctx: &egui::Context) {
        let active_track = self.project.active_track;
        if self.project.tracks.get(active_track).is_some() && !self.acoustic_models.is_empty() {
            self.trigger_ai_track_render(active_track, only_selected, auto_play, export_path, ctx);
            return;
        }
        let Some(engine) = &self.engine else {
            self.status_msg = "Engine loading...".into();
            return;
        };
        if self.synth.is_none() {
            self.status_msg = "Synth worker unavailable".into();
            return;
        }
        let engine = Arc::clone(engine);
        engine.set_config(self.dsp_cfg.clone());
        let dsp_sig = self.dsp_cfg.dsp_signature();
        let sr = self.dsp_cfg.sample_rate;

        let mut track_plans: Vec<TrackSynthPlan> = Vec::new();
        let mut range_start_ms = 0.0f32;
        let mut total_notes = 0usize;
        let mut max_end_ms = 0.0f32;

        if only_selected && !self.piano.selected.is_empty() {
            let t_idx = self.project.active_track;
            let Some(vb) = self.ensure_track_vb(t_idx) else {
                self.status_msg = "No valid VB on active track".into();
                return;
            };
            let filter: Vec<u64> = self.piano.selected.iter().copied().collect();
            let plans = build_track_render_plans(&self.project, t_idx, &vb, dsp_sig, Some(&filter));
            if !plans.is_empty() {
                range_start_ms = plans.iter().map(|p| p.clip_start_ms).fold(f32::INFINITY, f32::min);
                max_end_ms = plans.iter().map(|p| p.clip_end_ms).fold(0.0f32, f32::max);
                total_notes = plans.len();
                let t = &self.project.tracks[t_idx];
                let gain = 10.0f32.powf(t.volume_db / 20.0);
                track_plans.push(TrackSynthPlan { track_key: t_idx as u64, plans, gain, pan: t.pan });
            }
        } else {
            let any_solo = self.project.tracks.iter().any(|t| t.solo)
                || self.project.audio_tracks.iter().any(|t| t.solo);
            for t_idx in 0..self.project.tracks.len() {
                let is_muted = self.project.tracks[t_idx].mute;
                let is_solo = self.project.tracks[t_idx].solo;
                if any_solo && !is_solo {
                    continue;
                }
                if !any_solo && is_muted {
                    continue;
                }
                if self.project.tracks[t_idx].notes.is_empty() {
                    continue;
                }
                let Some(vb) = self.ensure_track_vb(t_idx) else {
                    continue;
                };
                let plans = build_track_render_plans(&self.project, t_idx, &vb, dsp_sig, None);
                if !plans.is_empty() {
                    max_end_ms = max_end_ms.max(plans.iter().map(|p| p.clip_end_ms).fold(0.0f32, f32::max));
                    total_notes += plans.len();
                    let t = &self.project.tracks[t_idx];
                    let gain = 10.0f32.powf(t.volume_db / 20.0);
                    track_plans.push(TrackSynthPlan { track_key: t_idx as u64, plans, gain, pan: t.pan });
                }
            }
        }

        let mut audio_items: Vec<AudioTrackMixItem> = Vec::new();
        if !only_selected {
            let any_solo = self.project.tracks.iter().any(|t| t.solo)
                || self.project.audio_tracks.iter().any(|t| t.solo);
            for at in &self.project.audio_tracks {
                if any_solo && !at.solo {
                    continue;
                }
                if !any_solo && at.mute {
                    continue;
                }
                let pb = PathBuf::from(&at.file_path);
                if let Some(aud) = self.loaded_audio.get(&pb) {
                    let gain = 10.0f32.powf(at.volume_db / 20.0);
                    let end_ms = at.offset_ms.max(0.0) + aud.duration_ms;
                    max_end_ms = max_end_ms.max(end_ms);
                    audio_items.push(AudioTrackMixItem {
                        track_key: AUDIO_TRACK_KEY_BIT | at.id,
                        pcm_stereo: Arc::clone(&aud.pcm_stereo),
                        offset_ms: at.offset_ms.max(0.0),
                        gain,
                        pan: at.pan,
                    });
                }
            }
        }

        if total_notes == 0 && audio_items.is_empty() {
            self.status_msg = "Nothing to render".into();
            return;
        }

        self.current_cancel.store(true, Ordering::Relaxed);
        let cancel = Arc::new(AtomicBool::new(false));
        self.current_cancel = Arc::clone(&cancel);

        if auto_play {
            self.audio.stop();
            self.stream_job_id = None;
            self.follow_paused_by_user = false;
            if only_selected || self.playhead_ms >= max_end_ms - 80.0 || self.playhead_ms < range_start_ms {
                self.playhead_ms = range_start_ms;
            }
            self.apply_playhead_follow();
        }

        let bpb = self.project.beats_per_bar.max(1) as f32;
        let chunk_ms = (2.0 * bpb * 60000.0 / self.project.bpm.max(20.0)).clamp(2200.0, 5200.0);

        self.job_counter += 1;
        self.rendering = true;
        self.render_done = 0;
        self.render_total = total_notes;
        self.status_msg = format!(
            "Render {}t · {}n · {:.1}s/ch",
            track_plans.len(),
            total_notes,
            chunk_ms / 1000.0
        );

        if let Some(synth) = &self.synth {
            synth.submit(SynthRequest {
                job_id: self.job_counter,
                tracks: track_plans,
                audio_tracks: audio_items,
                sr,
                range_start_ms,
                playhead_ms: self.playhead_ms,
                chunk_ms,
                export_wav_path: export_path,
                auto_play,
                cancel,
            });
        }
    }

    fn run_plugin(&mut self, plugin: PluginEntry, ctx: &egui::Context) {
        if self.plugin_running {
            self.status_msg = "A plugin is already running".into();
            return;
        }
        let track_idx = self.project.active_track;
        let Some(track) = self.project.tracks.get(track_idx).cloned() else { return; };
        let selected: HashSet<u64> = self.piano.selected.iter().copied().collect();
        let mut selected_notes: Vec<_> = track.notes.iter()
            .filter(|note| selected.contains(&note.id) && !is_sil_note(note))
            .cloned()
            .collect();
        selected_notes.sort_by_key(|note| (note.pos_tick, note.id));
        if selected_notes.is_empty() {
            self.status_msg = "Select one or more notes before running a plugin".into();
            return;
        }

        let note_ids: Vec<u64> = selected_notes.iter().map(|note| note.id).collect();
        let mut plugin_track = track;
        plugin_track.notes = selected_notes;
        let mut plugin_project = self.project.clone();
        plugin_project.tracks = vec![plugin_track];
        plugin_project.active_track = 0;
        plugin_project.audio_tracks.clear();
        let cache_path = match executable_cache_file("plugin_edit") {
            Ok(path) => path,
            Err(error) => { self.status_msg = error; return; }
        };
        if let Err(error) = plugin_project.save_e2s(&cache_path) {
            self.status_msg = format!("Could not create plugin E2S cache: {error}");
            return;
        }

        let (tx, rx) = mpsc::channel();
        self.plugin_rx = Some(rx);
        self.plugin_running = true;
        let name = plugin.name.clone();
        self.status_msg = format!("Running plugin: {}", plugin.name);
        let ctx_bg = ctx.clone();
        let worker_name = name.clone();
        let spawn_result = std::thread::Builder::new().name("e2s-plugin-runner".into()).spawn(move || {
            let result = (|| -> Result<Vec<Note>, String> {
                if !plugin.executable.is_file() {
                    return Err(format!("Plugin executable not found: {}", plugin.executable.display()));
                }
                let cache_arg = cache_path.to_string_lossy().into_owned();
                let has_placeholder = plugin.args.iter().any(|arg| arg.contains("{e2s}"));
                let mut command = Command::new(&plugin.executable);
                for arg in &plugin.args {
                    command.arg(arg.replace("{e2s}", &cache_arg));
                }
                if !has_placeholder { command.arg(&cache_path); }
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    command.creation_flags(0x0800_0000);
                }
                let output = command.output()
                    .map_err(|e| format!("启动插件失败: {e}"))?;
                if !output.status.success() {
                    let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
                    return Err(if detail.is_empty() {
                        format!("插件退出码: {}", output.status)
                    } else {
                        format!("插件失败: {detail}")
                    });
                }
                let edited = Project::import_e2s(&cache_path)?;
                let notes: Vec<Note> = edited.active_track().notes.iter()
                    .filter(|note| !is_sil_note(note))
                    .cloned()
                    .collect();
                if notes.len() != note_ids.len() {
                    return Err(format!("插件改动了音符数量（{} → {}），无法安全合并", note_ids.len(), notes.len()));
                }
                Ok(notes)
            })();
            let _ = tx.send(PluginFinished { name: worker_name, track_idx, note_ids, result });
            ctx_bg.request_repaint();
        });
        if let Err(error) = spawn_result {
            self.plugin_running = false;
            self.plugin_rx = None;
            self.status_msg = format!("Could not start plugin worker: {error}");
        }
    }

    fn save_ui_prefs(&self) {
        save_prefs(&UiPrefs {
            lang: self.lang,
            show_portrait: self.show_portrait,
            custom_portrait_path: self
                .custom_portrait_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            portrait_opacity: self.portrait_opacity,
            portrait_scale: self.portrait_scale,
            acoustic_model_dir: self.acoustic_model_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
            vocoder_path: self.vocoder_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            phonemer_path: self.phonemer_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            theme: if self.theme_light { "light".into() } else { "dark".into() },
            accent_rgb: self.accent_rgb,
            skip_app_updates: self.skip_app_updates,
        });
    }

    fn start_neural_render(&mut self, input: PathBuf, output: PathBuf, ctx: &egui::Context) {
        let Some(model_dir) = self.acoustic_model_dir.clone() else {
            self.status_msg = "Choose an acoustic model folder in System settings first".into();
            return;
        };
        let Some(vocoder_path) = self.vocoder_path.clone() else {
            self.status_msg = "Choose the HiFi-GAN vocoder ONNX file in System settings first".into();
            return;
        };
        let phonemer_path = self.phonemer_path.clone().or_else(default_phonemer_path);
        if self.neural_rendering {
            self.status_msg = "Neural render is already running".into();
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.neural_rx = Some(rx);
        self.neural_rendering = true;
        self.status_msg = format!("Loading acoustic model for {}", input.display());
        let ctx = ctx.clone();
        std::thread::Builder::new().name("e2s-neural-render".into()).spawn(move || {
            let result = (|| -> Result<(Vec<f32>, usize, PathBuf, u16), String> {
                let renderer = easy2sound::renderer::Renderer::new(&model_dir, &vocoder_path, true)?;
                let is_mue = input.extension().is_some_and(|e| e.eq_ignore_ascii_case("mue2s"));
                let (pcm, channels) = if is_mue {
                    let tracks = easy2sound::mue2s::parse_mue2s(&input).map_err(|e| format!("读取 .mue2s 失败: {e}"))?;
                    if tracks.is_empty() { return Err(".mue2s 中没有音轨".into()); }
                    let mut rendered = Vec::with_capacity(tracks.len());
                    let mut max_len = 0usize;
                    for track in tracks {
                        let score = parse_e2s_with_track_phonemers(&track.file, phonemer_path.as_deref())?;
                        let samples = renderer.render_notes(&score.notes, score.tempo)?;
                        max_len = max_len.max(samples.len());
                        rendered.push((samples, track.volume, 0.0f32));
                    }
                    let mut mixed = vec![[0.0f32; 2]; max_len];
                    for (samples, volume, pan) in rendered { let l = volume * (1.0 - pan).sqrt() * 0.7071; let r = volume * (1.0 + pan).sqrt() * 0.7071; for (dst, src) in mixed.iter_mut().zip(samples) { dst[0] += src * l; dst[1] += src * r; } }
                    (mixed.into_iter().flatten().collect(), 2)
                } else {
                    let project = parse_e2s_with_track_phonemers(&input, phonemer_path.as_deref())?;
                    if project.tracks.is_empty() {
                        (renderer.render_notes(&project.notes, project.tempo)?, 1)
                    } else {
                        let any_solo = project.tracks.iter().any(|t| t.solo);
                        let mut rendered = Vec::new();
                        let mut max_len = 0usize;
                        for track in project.tracks.iter().filter(|t| !t.mute && (!any_solo || t.solo)) {
                            let samples = if let Some(file) = &track.file {
                                let path = if file.is_absolute() { file.clone() } else { input.parent().unwrap_or(std::path::Path::new(".")).join(file) };
                                let (audio, sr) = easy2sound::audio::load_wav_mono(&path).map_err(|e| format!("读取音轨 {} 失败: {e}", path.display()))?;
                                if sr != renderer.neural.sample_rate as u32 { return Err(format!("音轨采样率 {sr} 与渲染器不一致")); }
                                audio
                            } else {
                                renderer.render_notes(&track.notes, project.tempo)?
                            };
                            let start = (track.offset_ms.max(0.0) * renderer.neural.sample_rate as f32 / 1000.0) as usize;
                            max_len = max_len.max(start + samples.len());
                            rendered.push((samples, start, track.volume, track.pan));
                        }
                        let mut mixed = vec![[0.0f32; 2]; max_len];
                        for (samples, start, volume, pan) in rendered { let l = volume * (1.0 - pan.clamp(-1.0, 1.0)).sqrt() * 0.7071; let r = volume * (1.0 + pan.clamp(-1.0, 1.0)).sqrt() * 0.7071; for (i, src) in samples.into_iter().enumerate() { mixed[start + i][0] += src * l; mixed[start + i][1] += src * r; } }
                        let peak = mixed.iter().flat_map(|f| f.iter()).fold(0.0f32, |p, s| p.max(s.abs()));
                        if peak > 0.98 { let gain = 0.98 / peak; for frame in &mut mixed { frame[0] *= gain; frame[1] *= gain; } }
                        (mixed.into_iter().flatten().collect(), 2)
                    }
                };
                if channels == 2 {
                    let frames: Vec<[f32; 2]> = pcm.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
                    easy2sound::audio::save_wav_stereo_16(&output, &frames, renderer.neural.sample_rate as u32)
                } else {
                    easy2sound::audio::save_wav_16(&output, &pcm, renderer.neural.sample_rate as u32)
                }.map_err(|e| format!("保存 WAV 失败: {e}"))?;
                Ok((pcm, renderer.neural.sample_rate, output, channels))
            })();
            let _ = tx.send(result);
            ctx.request_repaint();
        }).ok();
    }

    fn pick_custom_portrait(&mut self) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("Image", &["png", "jpg", "jpeg", "webp", "bmp"])
            .pick_file()
        {
            self.custom_portrait_path = Some(p);
            self.show_portrait = true;
            self.portrait_loaded_path = None;
            self.save_ui_prefs();
        }
    }

    fn sync_portrait(&mut self, ctx: &egui::Context, active_vb: Option<&Arc<Voicebank>>, active_ai_dir: Option<&Path>) {
        let target: Option<PathBuf> = if !self.show_portrait {
            None
        } else if let Some(p) = &self.custom_portrait_path {
            if p.is_file() { Some(p.clone()) } else { None }
        } else {
            active_vb.and_then(|vb| vb.portrait_path.clone()).or_else(|| {
                active_ai_dir.and_then(|dir| read_voicebank_yaml(dir).2)
            })
        };
        let Some(path) = target else {
            self.portrait_tex = None;
            self.portrait_loaded_path = None;
            return;
        };
        if self.portrait_loaded_path.as_ref() == Some(&path)
            || self.portrait_loading_path.as_ref() == Some(&path)
        {
            return;
        }
        self.portrait_loading_path = Some(path.clone());
        let (tx, rx) = mpsc::channel();
        let p_bg = path.clone();
        let ctx_bg = ctx.clone();
        std::thread::Builder::new()
            .name("e2s-portrait-loader".into())
            .spawn(move || {
                let res = decode_portrait_rgba(&p_bg, 1280);
                let _ = tx.send((p_bg, res));
                ctx_bg.request_repaint();
            })
            .ok();
        self.portrait_rx = Some(rx);
    }

    fn queue_avatar_decode(&mut self, path: &Path, ctx: &egui::Context) {
        if self.avatar_textures.contains_key(path)
            || self.avatar_loading.contains(path)
            || self.avatar_failed.contains(path)
            || !path.is_file()
        {
            return;
        }
        let pb = path.to_path_buf();
        self.avatar_loading.insert(pb.clone());
        let tx = self.avatar_tx.clone();
        let ctx_bg = ctx.clone();
        std::thread::Builder::new()
            .name("e2s-avatar-loader".into())
            .spawn(move || {
                let res = decode_avatar_rgba(&pb, 128);
                let _ = tx.send((pb, res));
                ctx_bg.request_repaint();
            })
            .ok();
    }

    fn queue_audio_decode(&mut self, path: PathBuf, ctx: &egui::Context) {
        if self.loaded_audio.contains_key(&path) || self.loading_audio.contains(&path) {
            return;
        }
        self.loading_audio.insert(path.clone());
        let tx = self.audio_decode_tx.clone();
        let target_sr = self.dsp_cfg.sample_rate.max(8000) as u32;
        let ctx_bg = ctx.clone();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.status_msg = format!("Decoding audio: {name}...");
        std::thread::Builder::new()
            .name("e2s-audio-decode".into())
            .spawn(move || {
                let res = decode_audio_to_stereo(&path, target_sr);
                let _ = tx.send((path, res));
                ctx_bg.request_repaint();
            })
            .ok();
    }

    fn sync_audio_tracks(&mut self, ctx: &egui::Context) {
        let paths: Vec<PathBuf> = self
            .project
            .audio_tracks
            .iter()
            .map(|a| PathBuf::from(&a.file_path))
            .collect();
        for p in paths {
            if !self.loaded_audio.contains_key(&p) && !self.loading_audio.contains(&p) && p.is_file() {
                self.queue_audio_decode(p, ctx);
            }
        }
    }

    fn import_audio_file(&mut self, path: &std::path::Path, ctx: &egui::Context) {
        self.push_undo();
        self.project.add_audio_track(path);
        self.show_arrangement = true;
        self.queue_audio_decode(path.to_path_buf(), ctx);
    }

    fn import_audio_dialog(&mut self, ctx: &egui::Context) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a", "aac"])
            .pick_file()
        {
            self.import_audio_file(&p, ctx);
        }
    }

    fn resolve_project_phonemes(&self, project: &mut Project) -> Result<(), String> {
        let Some(phonemer) = self.phonemer_path.clone().or_else(default_phonemer_path) else {
            return Ok(());
        };
        if project.tracks.is_empty() {
            return Ok(());
        }
        let cache_path = executable_cache_file("phonemer_import")?;
        project.save_e2s(&cache_path)?;
        let resolved = parse_e2s_with_phonemer(&cache_path, Some(&phonemer))?;
        for (track_idx, note_id, phoneme) in collect_resolved_phonemes(project, &resolved) {
            if let Some(note) = project.tracks.get_mut(track_idx)
                .and_then(|track| track.notes.iter_mut().find(|note| note.id == note_id))
            {
                if !phoneme.trim().is_empty() {
                    note.phoneme = phoneme;
                }
            }
        }
        Ok(())
    }

    fn open_or_import_path(&mut self, path: &std::path::Path, ctx: &egui::Context) {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "mue2s" => match Project::import_mue2s(path) {
                Ok(mut proj) => {
                    let phoneme_warning = self.resolve_project_phonemes(&mut proj).err();
                    let count = proj.tracks.len();
                    self.push_undo();
                    self.project = proj;
                    self.saved_project = Some(self.project.clone());
                    self.project_path = Some(path.to_path_buf());
                    self.piano.selected.clear();
                    self.piano.center_on_notes(&self.project);
                    self.status_msg = phoneme_warning.map(|e| format!("音素转换失败，保留原音素：{e}"))
                        .unwrap_or_else(|| format!("Imported MUE2S: {count} tracks · {:.1} BPM", self.project.bpm));
                }
                Err(e) => self.status_msg = e,
            },
            "e2s" => match Project::import_e2s(path) {
                Ok(mut proj) => {
                    let phoneme_warning = self.resolve_project_phonemes(&mut proj).err();
                    let count = proj.active_track().notes.len();
                    self.push_undo();
                    self.project = proj;
                    self.saved_project = Some(self.project.clone());
                    self.project_path = None;
                    self.piano.selected.clear();
                    self.piano.center_on_notes(&self.project);
                    self.status_msg = phoneme_warning.map(|e| format!("音素转换失败，保留原音素：{e}"))
                        .unwrap_or_else(|| format!("Imported E2S: {count} notes · {:.1} BPM", self.project.bpm));
                }
                Err(e) => self.status_msg = e,
            },
            "ust" | "mid" | "midi" => match import_score_via_cache(path) {
                Ok(mut proj) => {
                    let phoneme_warning = self.resolve_project_phonemes(&mut proj).err();
                    let default_singer = self
                        .project
                        .tracks
                        .get(self.project.active_track)
                        .map(|t| t.singer_name.clone())
                        .filter(|s| !s.is_empty())
                        .or_else(|| self.voicebanks.first().map(|v| v.name.clone()))
                        .unwrap_or_default();
                    for t in &mut proj.tracks {
                        if t.singer_name.is_empty() {
                            t.singer_name = default_singer.clone();
                        }
                    }
                    let n_tracks = proj.tracks.len();
                    let n_notes = proj.active_track().notes.len();
                    self.push_undo();
                    self.project = proj;
                    self.saved_project = Some(self.project.clone());
                    self.project_path = None;
                    self.piano.selected.clear();
                    self.piano.center_on_notes(&self.project);
                    let active_idx = self.project.active_track;
                    let _ = self.ensure_track_vb(active_idx);
                    self.status_msg = phoneme_warning.map(|e| format!("音素转换失败，保留原音素：{e}"))
                        .unwrap_or_else(|| format!(
                            "Imported {} via E2S cache ({n_tracks} tracks, {n_notes} notes, {:.1} BPM)",
                            path.extension().unwrap_or_default().to_string_lossy().to_ascii_uppercase(),
                            self.project.bpm
                        ));
                }
                Err(e) => self.status_msg = e,
            },
            e if is_supported_audio_ext(e) => {
                self.import_audio_file(path, ctx);
            }
            "png" | "jpg" | "jpeg" | "webp" | "bmp" => {
                self.custom_portrait_path = Some(path.to_path_buf());
                self.show_portrait = true;
                self.portrait_loaded_path = None;
                self.save_ui_prefs();
                self.status_msg = format!("Portrait set: {}", path.display());
            }
            _ => {
                self.status_msg = format!("Unsupported file: {}", path.display());
            }
        }
    }

    fn import_score_as_tracks(&mut self, path: &Path) {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let imported = match ext.as_str() {
            "mue2s" => Project::import_mue2s(path),
            "e2s" => Project::import_e2s(path),
            "ust" | "mid" | "midi" => import_score_via_cache(path),
            _ => {
                self.status_msg = format!("不支持导入的乐谱格式: .{ext}");
                return;
            }
        };
        let mut imported = match imported {
            Ok(project) => project,
            Err(error) => {
                self.status_msg = error;
                return;
            }
        };
        let phoneme_warning = self.resolve_project_phonemes(&mut imported).err();
        if imported.tracks.is_empty() {
            self.status_msg = "导入的乐谱中没有可导入的音轨".into();
            return;
        }

        let current_singer = self.project.active_track().singer_name.clone();
        let default_singer = if current_singer.is_empty() {
            self.voicebanks.first().map(|voicebank| voicebank.name.clone()).unwrap_or_default()
        } else {
            current_singer
        };
        let source_bpm = imported.bpm.max(1.0);
        let target_bpm = self.project.bpm_at_tick(0).max(1.0);
        let tick_scale = target_bpm / source_bpm;
        let imported_tracks = std::mem::take(&mut imported.tracks);
        self.push_undo();
        let first_new_track = self.project.tracks.len();
        let imported_name = path.file_stem().map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "导入音轨".into());
        for (track_index, mut track) in imported_tracks.into_iter().enumerate() {
            if track.singer_name.is_empty() {
                track.singer_name = default_singer.clone();
            }
            if track_index == 0 && track.name.trim().is_empty() {
                track.name = imported_name.clone();
            }
            for note in &mut track.notes {
                note.id = self.project.alloc_note_id();
                note.pos_tick = (note.pos_tick as f32 * tick_scale).round() as i64;
                note.dur_tick = (note.dur_tick as f32 * tick_scale).round().max(1.0) as i64;
            }
            track.pitch_curve = std::mem::take(&mut track.pitch_curve).into_iter()
                .map(|(tick, value)| ((tick as f32 * tick_scale).round() as i64, value))
                .collect();
            track.segment_cuts = track.segment_cuts.into_iter()
                .map(|tick| (tick as f32 * tick_scale).round() as i64)
                .collect();
            track.color_idx = (self.project.tracks.len() + track.color_idx) % crate::project::TRACK_PALETTE.len();
            self.project.tracks.push(track);
        }
        for audio in imported.audio_tracks {
            let index = self.project.add_audio_track(Path::new(&audio.file_path));
            let added = &mut self.project.audio_tracks[index];
            added.name = audio.name;
            added.offset_ms = audio.offset_ms;
            added.volume_db = audio.volume_db;
            added.pan = audio.pan;
            added.mute = audio.mute;
            added.solo = audio.solo;
        }
        self.project.active_track = first_new_track.min(self.project.tracks.len() - 1);
        self.piano.selected.clear();
        self.piano.center_on_notes(&self.project);
        let _ = self.ensure_track_vb(self.project.active_track);
        self.show_arrangement = true;
        self.status_msg = phoneme_warning.map(|error| format!("已导入《{}》；音素转换失败：{error}", imported_name))
            .unwrap_or_else(|| format!("已导入《{}》为新音轨", imported_name));
    }

    fn show_install_dialogs(&mut self, ctx: &egui::Context) {
        if let Some(result) = self.vocoder_versions_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.vocoder_versions_rx = None;
            match result {
                Ok(versions) => { self.vocoder_versions = versions; self.vocoder_selected_version = 0; self.vocoder_versions_error = None; }
                Err(error) => self.vocoder_versions_error = Some(error),
            }
        }
        let voicebank_events: Vec<_> = self.voicebank_install_rx.as_ref().map(|rx| rx.try_iter().collect()).unwrap_or_default();
        let mut voicebank_finished = None;
        for event in voicebank_events {
            match event {
                VoicebankInstallEvent::Progress(done, total, file) => self.voicebank_install_progress = Some((done, total, file)),
                VoicebankInstallEvent::Finished(result) => voicebank_finished = Some(result),
            }
        }
        if let Some(result) = voicebank_finished {
            self.voicebank_install_rx = None;
            self.voicebank_install_progress = None;
            match result {
                Ok(path) => {
                    if let Some(root) = path.parent() {
                        if !self.voicebank_dirs.contains(&root.to_path_buf()) { self.voicebank_dirs.push(root.to_path_buf()); }
                    }
                    self.rescan_voicebanks();
                    self.acoustic_models = discover_acoustic_models();
                    self.status_msg = format!("声库已安装：{}", path.display());
                }
                Err(error) => self.status_msg = format!("声库安装失败：{error}"),
            }
        }
        if let Some((done, total, file)) = &self.voicebank_install_progress {
            egui::Window::new("正在安装声库").collapsible(false).resizable(false).show(ctx, |ui| {
                let fraction = if *total == 0 { 0.0 } else { (*done as f32 / *total as f32).clamp(0.0, 1.0) };
                ui.label(file);
                ui.add(egui::ProgressBar::new(fraction).desired_width(320.0).show_percentage());
                ui.label(format!("{:.1} / {:.1} MB", *done as f64 / 1_048_576.0, *total as f64 / 1_048_576.0));
            });
        }
        let finished = self.vocoder_download_rx.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some(result) = finished {
            self.vocoder_download_rx = None;
            match result {
                Ok(path) => {
                    self.vocoder_path = Some(path);
                    self.vocoder_update = None;
                    self.save_ui_prefs();
                    self.reload_engine(ctx);
                    self.status_msg = "HiFi-GAN 已安装，正在重新加载引擎".into();
                }
                Err(error) => {
                    self.status_msg = format!("HiFi-GAN 下载失败：{error}");
                    if self.vocoder_download_manual { self.vocoder_manual_open = true; }
                    else { self.vocoder_offer = true; }
                }
            }
        }
        if let Some(result) = self.vocoder_update_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.vocoder_update_rx = None;
            if let Ok(Some(release)) = result {
                self.status_msg = format!("发现 HiFi-GAN 模型更新：{}", release.version);
                self.vocoder_update = Some(release);
                self.vocoder_offer = true;
            }
        }
        if self.vocoder_offer {
            let mut open = true;
            let mut start = false;
            let mut dismiss = false;
            egui::Window::new("安装 HiFi-GAN 声码器").collapsible(false).resizable(false).open(&mut open).show(ctx, |ui| {
                if let Some(release) = &self.vocoder_update {
                    ui.label(format!("检测到 HiFi-GAN 新版本 {}。当前模型可以继续使用；请选择下载来源：", release.version));
                } else {
                    ui.label("没有找到 HiFi-GAN ONNX 模型。AI 渲染需要下载约 60 MB 的模型文件。请选择下载来源：");
                }
                ui.label("模型由 OpenVPI 发布，许可：CC BY-NC-SA 4.0。");
                for (idx, label) in ["GitHub 原站", "fastgit.cc", "gh.dpic.top"].iter().enumerate() {
                    ui.radio_value(&mut self.vocoder_source, idx, *label);
                }
                if ui.button(if self.vocoder_update.is_some() { "下载更新" } else { "下载并安装" }).clicked() { start = true; }
                if ui.button(if self.vocoder_update.is_some() { "稍后更新" } else { "稍后手动选择模型" }).clicked() { dismiss = true; }
            });
            self.vocoder_offer = open && !dismiss;
            if !self.vocoder_offer && !start { self.vocoder_update = None; }
            if start {
                self.vocoder_offer = false;
                let mirror = ["GitHub", "fastgit.cc", "gh.dpic.top"][self.vocoder_source].to_owned();
                let release = self.vocoder_update.clone();
                let (tx, rx) = mpsc::channel();
                self.vocoder_download_rx = Some(rx);
                self.vocoder_download_manual = false;
                self.status_msg = format!("正在从 {mirror} 下载 HiFi-GAN…");
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let result = if let Some(release) = release {
                        install::download_vocoder_release(&install::user_data_dir(), &mirror, &release)
                    } else {
                        install::download_vocoder(&install::user_data_dir(), &mirror)
                    };
                    let _ = tx.send(result);
                    ctx.request_repaint();
                });
            }
        }
        if self.vocoder_manual_open {
            let mut open = true;
            let mut start = false;
            let mut retry = false;
            egui::Window::new("下载 HiFi-GAN 模型").collapsible(false).resizable(false).open(&mut open).show(ctx, |ui| {
                if self.vocoder_versions_rx.is_some() {
                    ui.horizontal(|ui| { ui.spinner(); ui.label("正在读取官方模型版本…"); });
                } else if let Some(error) = &self.vocoder_versions_error {
                    ui.label(format!("版本列表读取失败：{error}"));
                    if ui.button("重试").clicked() { retry = true; }
                } else if self.vocoder_versions.is_empty() {
                    ui.label("官方发布列表中没有可安装的 ONNX 模型。");
                } else {
                    ui.label("模型版本");
                    egui::ComboBox::from_id_salt("manual_vocoder_version")
                        .selected_text(&self.vocoder_versions[self.vocoder_selected_version.min(self.vocoder_versions.len() - 1)].version)
                        .show_ui(ui, |ui| {
                            for (idx, release) in self.vocoder_versions.iter().enumerate() {
                                ui.selectable_value(&mut self.vocoder_selected_version, idx, &release.version);
                            }
                        });
                    ui.label("下载来源");
                    for (idx, label) in ["GitHub 原站", "fastgit.cc", "gh.dpic.top"].iter().enumerate() {
                        ui.radio_value(&mut self.vocoder_source, idx, *label);
                    }
                    ui.label("保存目录（模型将放入该目录下的版本文件夹）");
                    ui.horizontal(|ui| {
                        ui.label(self.vocoder_download_dir.display().to_string());
                        if ui.button("选择目录…").clicked() {
                            if let Some(dir) = rfd::FileDialog::new().set_directory(&self.vocoder_download_dir).pick_folder() {
                                self.vocoder_download_dir = dir;
                            }
                        }
                    });
                    ui.label("模型由 OpenVPI 发布，许可：CC BY-NC-SA 4.0。");
                    if ui.add_enabled(self.vocoder_download_rx.is_none(), egui::Button::new("下载并加载")).clicked() { start = true; }
                }
            });
            self.vocoder_manual_open = open;
            if retry {
                self.vocoder_versions_error = None;
                self.fetch_vocoder_versions(ctx);
            }
            if start {
                let release = self.vocoder_versions[self.vocoder_selected_version].clone();
                let dir = self.vocoder_download_dir.clone();
                let mirror = ["GitHub", "fastgit.cc", "gh.dpic.top"][self.vocoder_source].to_owned();
                let (tx, rx) = mpsc::channel();
                self.vocoder_download_rx = Some(rx);
                self.vocoder_download_manual = true;
                self.vocoder_manual_open = false;
                self.status_msg = format!("正在下载 HiFi-GAN {}…", release.version);
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let result = install::download_vocoder_release(&dir, &mirror, &release);
                    let _ = tx.send(result);
                    ctx.request_repaint();
                });
            }
        }
        if let Some(archive) = self.voicebank_archive.clone() {
            let mut open = true;
            let mut install_now = false;
            egui::Window::new("安装声库压缩包").collapsible(false).resizable(false).open(&mut open).show(ctx, |ui| {
                ui.label(archive.file_name().unwrap_or_default().to_string_lossy());
                ui.label("声库名称");
                ui.text_edit_singleline(&mut self.archive_voicebank_name);
                ui.label("文件名编码");
                egui::ComboBox::from_id_salt("archive_name_encoding").selected_text(self.archive_name_encoding.label()).show_ui(ui, |ui| {
                    for encoding in TextEncoding::ALL { ui.selectable_value(&mut self.archive_name_encoding, encoding, encoding.label()); }
                });
                ui.label("文件内容编码（oto.ini、character.txt 等）");
                egui::ComboBox::from_id_salt("archive_content_encoding").selected_text(self.archive_content_encoding.label()).show_ui(ui, |ui| {
                    for encoding in TextEncoding::ALL { ui.selectable_value(&mut self.archive_content_encoding, encoding, encoding.label()); }
                });
                ui.label("声库头像");
                egui::ComboBox::from_id_salt("archive_avatar_image").selected_text(if self.archive_avatar.is_empty() { "自动 / 不指定" } else { &self.archive_avatar }).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.archive_avatar, String::new(), "自动 / 不指定");
                    for image in &self.archive_images { ui.selectable_value(&mut self.archive_avatar, image.clone(), image); }
                });
                ui.label("声库立绘");
                egui::ComboBox::from_id_salt("archive_portrait_image").selected_text(if self.archive_portrait.is_empty() { "自动 / 不指定" } else { &self.archive_portrait }).show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.archive_portrait, String::new(), "自动 / 不指定");
                    for image in &self.archive_images { ui.selectable_value(&mut self.archive_portrait, image.clone(), image); }
                });
                if ui.button("重新扫描图片").clicked() { self.archive_images = install::archive_images(&archive, self.archive_name_encoding); }
                match install::inspect_voicebank(&archive, self.archive_name_encoding) {
                    Ok(format) => { ui.label(format!("识别格式：{format}")); if ui.button("安装声库").clicked() { install_now = true; } }
                    Err(error) => { ui.label(format!("无法识别：{error}")); }
                }
            });
            if !open { self.voicebank_archive = None; }
            if install_now {
                self.voicebank_archive = None;
                let names = self.archive_name_encoding;
                let content = self.archive_content_encoding;
                let voicebank_name = if self.archive_voicebank_name.trim().is_empty() {
                    archive.file_stem().and_then(|s| s.to_str()).unwrap_or("Voicebank").to_owned()
                } else { self.archive_voicebank_name.trim().to_owned() };
                let avatar = self.archive_avatar.clone();
                let portrait = self.archive_portrait.clone();
                let (tx, rx) = mpsc::channel();
                self.voicebank_install_rx = Some(rx);
                self.voicebank_install_progress = Some((0, 0, "准备安装".into()));
                self.status_msg = format!("正在安装声库：{}", archive.display());
                let ctx = ctx.clone();
                std::thread::spawn(move || {
                    let result = install::install_voicebank(&archive, &install::user_data_dir(), names, content, &voicebank_name, &avatar, &portrait, |done, total, file| {
                        let _ = tx.send(VoicebankInstallEvent::Progress(done, total, file.to_owned()));
                        ctx.request_repaint();
                    });
                    let _ = tx.send(VoicebankInstallEvent::Finished(result));
                    ctx.request_repaint();
                });
            }
        }
    }

    fn reload_engine(&mut self, ctx: &egui::Context) {
        self.engine_error = None;
        self.engine_rx = Some(spawn_engine_load(self.vocoder_path.clone(), ctx));
    }

    fn fetch_vocoder_versions(&mut self, ctx: &egui::Context) {
        let (tx, rx) = mpsc::channel();
        self.vocoder_versions_rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(install::list_vocoder_releases());
            ctx.request_repaint();
        });
    }

    fn poll_async(&mut self, ctx: &egui::Context) {
        if let Some(result) = self.app_update_check_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.app_update_check_rx = None;
            if let Ok(Some(release)) = result { self.app_update = Some(release); }
        }
        if let Some(result) = self.app_update_download_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.app_update_download_rx = None;
            match result {
                Ok(_) => { self.allow_close_without_save = true; ctx.send_viewport_cmd(egui::ViewportCommand::Close); }
                Err(error) => self.status_msg = format!("应用更新失败: {error}"),
            }
        }
        let plugin_events: Vec<PluginFinished> = self.plugin_rx.as_ref()
            .map(|rx| rx.try_iter().collect())
            .unwrap_or_default();
        for event in plugin_events {
            self.plugin_running = false;
            self.plugin_rx = None;
            match event.result {
                Ok(updated_notes) => {
                    if event.track_idx >= self.project.tracks.len() || event.note_ids.len() != updated_notes.len() {
                        self.status_msg = "Plugin result no longer matches the current track".into();
                        continue;
                    }
                    let undo_snapshot = self.project.clone();
                    let target = &mut self.project.tracks[event.track_idx].notes;
                    for (note_id, updated) in event.note_ids.iter().zip(updated_notes) {
                        if let Some(note) = target.iter_mut().find(|note| note.id == *note_id) {
                            note.pos_tick = updated.pos_tick;
                            note.dur_tick = updated.dur_tick;
                            note.tone = updated.tone;
                            note.lyric = updated.lyric;
                            note.phoneme = updated.phoneme;
                            note.velocity = updated.velocity;
                            note.dynamics = updated.dynamics;
                            note.breath_hb = updated.breath_hb;
                            note.tension_ht = updated.tension_ht;
                            note.gender_g = updated.gender_g;
                            note.pitch_points = updated.pitch_points;
                            note.vibrato = updated.vibrato;
                        }
                    }
                    if self.project != undo_snapshot {
                        self.undo_stack.push(undo_snapshot);
                        if self.undo_stack.len() > 60 { self.undo_stack.remove(0); }
                        self.redo_stack.clear();
                    }
                    self.project.sort_active_notes();
                    self.piano.selected = event.note_ids.into_iter().collect();
                    self.status_msg = format!("Plugin applied: {}", event.name);
                }
                Err(error) => self.status_msg = format!("Plugin {} failed: {error}", event.name),
            }
        }

        let neural_events: Vec<NeuralTrackEvent> = self.neural_track_rx.as_ref()
            .map(|rx| rx.try_iter().collect())
            .unwrap_or_default();
        for event in neural_events {
            match event {
                NeuralTrackEvent::Started { job_id, sample_rate, total_ms, phrase_count, auto_play } => {
                    if job_id != self.neural_track_job { continue; }
                    self.last_sr = sample_rate.max(1);
                    self.last_channels = 1;
                    self.total_song_ms = total_ms;
                    self.last_pcm_start_ms = 0.0;
                    self.last_pcm = vec![0.0; (total_ms * sample_rate as f32 / 1000.0).ceil() as usize];
                    self.wave_peaks = vec![0.0; 1200];
                    self.neural_track_progress = (0, phrase_count);
                    self.neural_track_auto_play = auto_play;
                    self.neural_stream_started = false;
                    self.status_msg = if auto_play {
                        format!("Rendering AI phrase 1/{phrase_count}...")
                    } else {
                        format!("Rendering {phrase_count} AI phrases for full export...")
                    };
                }
                NeuralTrackEvent::RenderingPhrase { job_id, index, total } => {
                    if job_id != self.neural_track_job { continue; }
                    self.neural_track_progress = (index, total);
                    self.status_msg = format!("正在渲染 AI 第 {} / {} 段…", index + 1, total);
                }
                NeuralTrackEvent::PhonemesResolved { job_id, updates } => {
                    if job_id != self.neural_track_job { continue; }
                    let undo_snap = self.project.clone();
                    let mut changed = false;
                    for (track_idx, id, phoneme) in updates {
                        if let Some(note) = self.project.tracks.get_mut(track_idx)
                            .and_then(|track| track.notes.iter_mut().find(|note| note.id == id))
                        {
                            if note.phoneme.trim().is_empty() && !phoneme.trim().is_empty() {
                                note.phoneme = phoneme;
                                changed = true;
                            }
                        }
                    }
                    if changed {
                        self.undo_stack.push(undo_snap);
                        if self.undo_stack.len() > 60 { self.undo_stack.remove(0); }
                        self.redo_stack.clear();
                        self.auto_render_snapshot = Some(self.project.clone());
                        self.status_msg = "Phonemes resolved and added to notes".into();
                    }
                }
                NeuralTrackEvent::PhraseReady { job_id, index, start_ms, end_ms, mut pcm } => {
                    if job_id != self.neural_track_job { continue; }
                    self.neural_track_progress = (index + 1, self.neural_track_progress.1);
                    let sr = self.last_sr.max(1);
                    let clip_frames = ((end_ms - start_ms).max(0.0) * sr as f32 / 1000.0).ceil() as usize;
                    pcm.truncate(clip_frames.min(pcm.len()));
                    let dst = (start_ms.max(0.0) * sr as f32 / 1000.0).round() as usize;
                    let copy_len = pcm.len().min(self.last_pcm.len().saturating_sub(dst));
                    if copy_len > 0 {
                        self.last_pcm[dst..dst + copy_len].copy_from_slice(&pcm[..copy_len]);
                        update_waveform_peaks_range(&mut self.wave_peaks, &self.last_pcm, 1, dst, dst + copy_len);
                    }
                    if self.neural_track_auto_play {
                        let cursor = self.neural_stream_cursor_ms;
                        if end_ms > cursor {
                            let trim_frames = (((cursor - start_ms).max(0.0) * sr as f32 / 1000.0).round() as usize).min(pcm.len());
                            let phrase_start_ms = start_ms + trim_frames as f32 * 1000.0 / sr as f32;
                            let gap_frames = ((phrase_start_ms - cursor).max(0.0) * sr as f32 / 1000.0).round() as usize;
                            let mut stream_pcm = vec![0.0; gap_frames];
                            stream_pcm.extend_from_slice(&pcm[trim_frames..]);
                            let stream_stereo: Vec<f32> = stream_pcm.iter().flat_map(|&sample| [sample, sample]).collect();
                            let stem_key = self.project.active_track as u64;
                            if !self.neural_stream_started {
                                self.push_live_mix_params();
                                self.audio.start_stem_stream(
                                    vec![(stem_key, false, stream_stereo)],
                                    sr as u32,
                                    cursor,
                                    (self.neural_stream_total_ms - cursor).max(0.0),
                                    self.master_volume,
                                );
                                self.neural_stream_started = true;
                            } else if !stream_stereo.is_empty() {
                                self.audio.append_stem_stream(vec![(stem_key, false, stream_stereo)], sr as u32);
                            }
                            self.neural_stream_cursor_ms = end_ms.max(phrase_start_ms);
                        }
                    }
                    self.status_msg = format!("Rendered AI phrase {}/{}", index + 1, self.neural_track_progress.1);
                }
                NeuralTrackEvent::ProjectReady { job_id, sample_rate, total_ms, pcm_stereo, auto_play } => {
                    if job_id != self.neural_track_job { continue; }
                    self.last_sr = sample_rate.max(1);
                    self.last_channels = 2;
                    self.total_song_ms = total_ms;
                    self.last_pcm_start_ms = 0.0;
                    self.last_pcm = pcm_stereo.clone();
                    self.wave_peaks = vec![0.0; 1200];
                    update_waveform_peaks_range(
                        &mut self.wave_peaks,
                        &self.last_pcm,
                        2,
                        0,
                        self.last_pcm.len() / 2,
                    );
                    self.neural_track_auto_play = false;
                    if auto_play {
                        let start_ms = self.playhead_ms.clamp(0.0, total_ms.max(0.0));
                        let start_frame = ((start_ms * sample_rate as f32 / 1000.0).round() as usize)
                            .min(pcm_stereo.len() / 2);
                        let start_sample = start_frame.saturating_mul(2);
                        self.audio.play_pcm(
                            pcm_stereo[start_sample..].to_vec(),
                            sample_rate as u32,
                            2,
                            start_ms,
                            self.master_volume,
                        );
                    }
                }
                NeuralTrackEvent::Exported { job_id, result } => {
                    if job_id != self.neural_track_job { continue; }
                    self.status_msg = match result {
                        Ok(path) => format!("Exported full AI track: {}", path.display()),
                        Err(error) => format!("AI export failed: {error}"),
                    };
                }
                NeuralTrackEvent::Done { job_id, cancelled } => {
                    if job_id != self.neural_track_job { continue; }
                    if self.neural_track_auto_play && !cancelled {
                        let sr = self.last_sr.max(1);
                        let remaining = (self.neural_stream_total_ms - self.neural_stream_cursor_ms).max(0.0);
                        let tail_frames = (remaining * sr as f32 / 1000.0).round() as usize;
                        if !self.neural_stream_started {
                            let start = self.neural_stream_cursor_ms;
                            self.push_live_mix_params();
                            self.audio.start_stem_stream(
                                vec![(self.project.active_track as u64, false, vec![0.0; tail_frames.saturating_mul(2)])],
                                sr as u32,
                                start,
                                remaining,
                                self.master_volume,
                            );
                            self.neural_stream_started = true;
                        } else if tail_frames > 0 {
                            self.audio.append_stem_stream(
                                vec![(self.project.active_track as u64, false, vec![0.0; tail_frames.saturating_mul(2)])],
                                sr as u32,
                            );
                        }
                        self.audio.finish_stream();
                    }
                    self.neural_track_rendering = false;
                    self.neural_track_rx = None;
                    self.neural_track_cancel = None;
                    if cancelled {
                        self.status_msg = "AI render cancelled".into();
                    } else if self.neural_track_auto_play {
                        self.status_msg = if self.audio.available.load(Ordering::Relaxed) {
                            "AI phrases rendered; playback queued".into()
                        } else {
                            "AI rendered, but no audio output device is available".into()
                        };
                    }
                }
                NeuralTrackEvent::Failed { job_id, message } => {
                    if job_id != self.neural_track_job { continue; }
                    self.audio.finish_stream();
                    self.neural_track_rendering = false;
                    self.neural_track_rx = None;
                    self.neural_track_cancel = None;
                    self.status_msg = format!("AI render failed: {message}");
                }
            }
        }
        while let Ok((path, res)) = self.audio_decode_rx.try_recv() {
            self.loading_audio.remove(&path);
            match res {
                Ok(aud) => {
                    let name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    self.status_msg = format!("Loaded BGM: {name} ({:.1}s)", aud.duration_ms / 1000.0);
                    self.loaded_audio.insert(path, Arc::new(aud));
                }
                Err(e) => {
                    self.status_msg = e;
                }
            }
        }
        if let Some(rx) = &self.neural_rx {
            if let Ok(result) = rx.try_recv() {
                self.neural_rendering = false;
                self.neural_rx = None;
                match result {
                    Ok((pcm, sr, path, channels)) => {
                        self.last_pcm = pcm.clone();
                        self.last_channels = channels;
                        self.last_sr = sr;
                        self.total_song_ms = pcm.len() as f32 * 1000.0 / (sr.max(1) * channels as usize) as f32;
                        self.wave_peaks = pcm.iter().step_by((pcm.len() / 1200).max(1)).map(|x| x.abs()).collect();
                        self.audio.play_pcm(pcm, sr as u32, channels, 0.0, self.master_volume);
                        self.status_msg = format!("Neural render saved and playing: {}", path.display());
                    }
                    Err(e) => self.status_msg = format!("Neural render failed: {e}"),
                }
                ctx.request_repaint();
            }
        }
        if let Some(rx) = &self.portrait_rx {
            match rx.try_recv() {
                Ok((path, img_opt)) => {
                    if self.portrait_loading_path.as_ref() == Some(&path) {
                        self.portrait_loading_path = None;
                    }
                    self.portrait_rx = None;
                    self.portrait_loaded_path = Some(path.clone());
                    if let Some((rgba, size)) = img_opt {
                        let ci = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                        self.portrait_tex = Some(ctx.load_texture(
                            format!("portrait_{}", path.display()),
                            ci,
                            egui::TextureOptions::LINEAR,
                        ));
                    } else {
                        self.portrait_tex = None;
                        self.status_msg = format!("Portrait load failed: {}", path.display());
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.portrait_rx = None;
                    self.portrait_loading_path = None;
                }
            }
        }
        for _ in 0..8 {
            match self.avatar_rx.try_recv() {
                Ok((path, img_opt)) => {
                    self.avatar_loading.remove(&path);
                    if let Some((rgba, size)) = img_opt {
                        let ci = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
                        let tex = ctx.load_texture(
                            format!("avatar_{}", path.display()),
                            ci,
                            egui::TextureOptions::LINEAR,
                        );
                        self.avatar_textures.insert(path, tex);
                    } else {
                        self.avatar_failed.insert(path);
                    }
                }
                Err(mpsc::TryRecvError::Empty) | Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
        if let Some(rx) = &self.engine_rx {
            match rx.try_recv() {
                Ok(EngineLoadMsg::Ready(eng)) => {
                    self.dsp_cfg = eng.config();
                    self.synth = Some(SynthWorker::start(Arc::clone(&eng), ctx.clone()));
                    let dev = if eng.provider_name.contains("GPU") { "GPU" } else { "CPU" };
                    let hn = if eng.hnsep_loaded { "HN" } else { "no-HN" };
                    self.status_msg = format!(
                        "Ready · {dev} · {hn} · {}n",
                        self.project.active_track().notes.len()
                    );
                    self.engine = Some(eng);
                    self.engine_rx = None;
                }
                Ok(EngineLoadMsg::Failed(e)) => {
                    self.engine_error = Some(e.clone());
                    self.status_msg = format!("Engine error: {e}");
                    self.engine_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.engine_rx = None;
                }
            }
        }

        if let Some(synth) = &self.synth {
            while let Ok(ev) = synth.rx.try_recv() {
                match ev {
                    SynthEvent::JobStarted {
                        job_id,
                        sr,
                        channels,
                        range_start_ms,
                        total_dur_ms,
                        chunk_ms,
                        num_chunks,
                        total_notes,
                        start_chunk,
                        auto_play,
                    } => {
                        if job_id != self.job_counter {
                            continue;
                        }
                        let ch = channels.max(1) as usize;
                        let total_frames = ((total_dur_ms * sr as f32 / 1000.0).ceil().max(1.0)) as usize;
                        self.last_pcm = vec![0.0f32; total_frames * ch];
                        self.last_channels = channels;
                        self.last_sr = sr;
                        self.last_pcm_start_ms = range_start_ms;
                        self.total_song_ms = total_dur_ms;
                        self.chunk_ms = chunk_ms;
                        self.chunk_states = vec![0u8; num_chunks];
                        if start_chunk < num_chunks {
                            self.chunk_states[start_chunk] = 1;
                        }
                        self.wave_peaks = vec![0.0f32; 1024];
                        self.render_done = 0;
                        self.render_total = total_notes;
                        self.stream_job_id = if auto_play { Some(job_id) } else { None };
                    }
                    SynthEvent::Progress { job_id, done, total } => {
                        if job_id == self.job_counter {
                            self.render_done = done;
                            self.render_total = total;
                        }
                    }
                    SynthEvent::ChunkReady {
                        job_id,
                        chunk_idx,
                        chunk_start_ms,
                        chunk_end_ms: _,
                        req_playhead_ms,
                        pcm,
                        stems,
                        sr,
                        channels,
                        is_stream_chunk,
                        is_first_stream,
                        auto_play,
                    } => {
                        if job_id != self.job_counter {
                            continue;
                        }
                        if chunk_idx < self.chunk_states.len() {
                            self.chunk_states[chunk_idx] = 2;
                            if let Some(next_pending) = self.chunk_states.iter_mut().find(|s| **s == 0) {
                                *next_pending = 1;
                            }
                        }

                        let ch = channels.max(1) as usize;
                        let total_frames = self.last_pcm.len() / ch;
                        let chunk_frames = pcm.len() / ch;
                        let f0 = (((chunk_start_ms - self.last_pcm_start_ms).max(0.0) * sr as f32 / 1000.0).round() as usize)
                            .min(total_frames);
                        let copy_frames = chunk_frames.min(total_frames.saturating_sub(f0));
                        if copy_frames > 0 {
                            let dst_start = f0 * ch;
                            let copy_len = copy_frames * ch;
                            self.last_pcm[dst_start..dst_start + copy_len].copy_from_slice(&pcm[..copy_len]);
                            update_waveform_peaks_range(&mut self.wave_peaks, &self.last_pcm, channels, f0, f0 + copy_frames);
                        }

                        let ready_cnt = self.chunk_states.iter().filter(|&&s| s == 2).count();
                        let total_chunks = self.chunk_states.len();
                        self.status_msg = format!("Chunk {ready_cnt}/{total_chunks}");

                        if auto_play && is_stream_chunk && self.stream_job_id == Some(job_id) && !pcm.is_empty() {
                            if is_first_stream {
                                let trim_frames = (((req_playhead_ms - chunk_start_ms).max(0.0) * sr as f32 / 1000.0)
                                    .round() as usize)
                                    .min(chunk_frames.saturating_sub(1));
                                let actual_start_ms = chunk_start_ms + trim_frames as f32 * 1000.0 / sr.max(1) as f32;
                                let remaining_dur_ms = (self.last_pcm_start_ms + self.total_song_ms - actual_start_ms).max(0.0);
                                if !stems.is_empty() {
                                    let trimmed = stems.into_iter().map(|(key, balance, data)| {
                                        let offset = (trim_frames * 2).min(data.len());
                                        (key, balance, if offset > 0 { data[offset..].to_vec() } else { data })
                                    }).collect();
                                    self.push_live_mix_params();
                                    self.audio.start_stem_stream(trimmed, sr as u32, actual_start_ms, remaining_dur_ms, self.master_volume);
                                } else {
                                    let first_pcm = if trim_frames > 0 { pcm[trim_frames * ch..].to_vec() } else { pcm };
                                    self.audio.start_stream(first_pcm, sr as u32, channels, actual_start_ms, remaining_dur_ms, self.master_volume);
                                }
                            } else {
                                if !stems.is_empty() {
                                    self.audio.append_stem_stream(stems, sr as u32);
                                } else {
                                    self.audio.append_stream(pcm, sr as u32, channels);
                                }
                            }
                        }
                    }
                    SynthEvent::AllDone {
                        job_id,
                        render_ms,
                        cache_hits,
                        freshly_rendered,
                        cache_size,
                        export_result,
                        cancelled,
                    } => {
                        if job_id != self.job_counter {
                            continue;
                        }
                        if self.stream_job_id == Some(job_id) {
                            self.audio.finish_stream();
                            self.stream_job_id = None;
                        }
                        self.rendering = false;
                        self.cache_size = cache_size;
                        if cancelled {
                            self.status_msg = "Cancelled".into();
                            continue;
                        }
                        let ch = self.last_channels.max(1) as usize;
                        let frames = self.last_pcm.len() / ch;
                        let dur_s = frames as f32 / self.last_sr.max(1) as f32;
                        let n_chunks = self.chunk_states.len();
                        self.last_render_stats = format!(
                            "{dur_s:.2}s · {n_chunks}ch · {render_ms:.0}ms · new {freshly_rendered} / hit {cache_hits}"
                        );
                        if let Some(res) = export_result {
                            match res {
                                Ok(p) => self.status_msg = format!("Exported: {}", p.display()),
                                Err(e) => self.status_msg = format!("Export failed: {e}"),
                            }
                        } else {
                            self.status_msg = format!("Done · {dur_s:.2}s · {render_ms:.0}ms");
                        }
                    }
                    SynthEvent::Error { job_id, msg } => {
                        if job_id == self.job_counter {
                            if self.stream_job_id == Some(job_id) {
                                self.audio.finish_stream();
                                self.stream_job_id = None;
                            }
                            self.rendering = false;
                            self.status_msg = msg;
                        }
                    }
                    SynthEvent::CacheCleared => {
                        self.cache_size = 0;
                        self.status_msg = "RAM cache cleared".into();
                    }
                }
            }
        }

        if let Some(ph) = self.audio.current_playhead_ms() {
            self.playhead_ms = ph;
            self.apply_playhead_follow();
            ctx.request_repaint();
        } else {
            self.follow_paused_by_user = false;
        }
    }

    fn apply_preset(&mut self, name: &str) {
        match name {
            "universal" => {
                self.dsp_cfg.denoise_strength = 1.6;
                self.dsp_cfg.hpf_hz = 65.0;
                self.dsp_cfg.dyn_deharsh = 1.0;
                self.dsp_cfg.high_soft_start_midi = 69.0;
                self.dsp_cfg.high_soft_full_midi = 75.0;
                self.dsp_cfg.high_soft_harsh_db = 1.5;
                self.dsp_cfg.high_soft_gain_db = 1.5;
                self.dsp_cfg.high_bright_db = 2.0;
                self.status_msg = "Preset: Balanced".into();
            }
            "airy" => {
                self.dsp_cfg.denoise_strength = 1.5;
                self.dsp_cfg.hpf_hz = 65.0;
                self.dsp_cfg.dyn_deharsh = 0.85;
                self.dsp_cfg.high_soft_harsh_db = 1.0;
                self.dsp_cfg.high_soft_gain_db = 1.0;
                self.dsp_cfg.high_bright_db = 3.2;
                self.status_msg = "Preset: Bright".into();
            }
            "soft" => {
                self.dsp_cfg.denoise_strength = 1.8;
                self.dsp_cfg.hpf_hz = 70.0;
                self.dsp_cfg.dyn_deharsh = 1.35;
                self.dsp_cfg.high_soft_start_midi = 67.0;
                self.dsp_cfg.high_soft_full_midi = 73.0;
                self.dsp_cfg.high_soft_harsh_db = 2.6;
                self.dsp_cfg.high_soft_gain_db = 2.2;
                self.dsp_cfg.high_bright_db = 1.0;
                self.status_msg = "Preset: Soft".into();
            }
            "raw" => {
                self.dsp_cfg.denoise_strength = 0.0;
                self.dsp_cfg.hpf_hz = 0.0;
                self.dsp_cfg.dyn_deharsh = 0.0;
                self.dsp_cfg.high_soft_harsh_db = 0.0;
                self.dsp_cfg.high_soft_gain_db = 0.0;
                self.dsp_cfg.high_bright_db = 0.0;
                self.status_msg = "Preset: Raw".into();
            }
            _ => {}
        }
        if let Some(eng) = &self.engine {
            eng.set_config(self.dsp_cfg.clone());
        }
    }

    fn show_menu_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("menu_bar")
            .exact_height(26.0)
            .frame(
                egui::Frame::new()
                    .fill(theme_bg_panel())
                    .inner_margin(Margin::symmetric(8, 2))
                    .stroke(Stroke::new(1.0_f32, theme_border())),
            )
            .show(ctx, |ui| {
                // Make top-level menu buttons completely flat (native DAW menu bar feel)
                {
                    let v = ui.visuals_mut();
                    v.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
                    v.widgets.inactive.bg_fill = Color32::TRANSPARENT;
                    v.widgets.inactive.bg_stroke = Stroke::NONE;
                    v.widgets.hovered.weak_bg_fill = theme_bg_ctrl_hover();
                    v.widgets.hovered.bg_fill = theme_bg_ctrl_hover();
                    v.widgets.hovered.bg_stroke = Stroke::NONE;
                    v.widgets.hovered.corner_radius = CornerRadius::same(2);
                    v.widgets.open.weak_bg_fill = theme_bg_ctrl_hover();
                    v.widgets.open.bg_fill = theme_bg_ctrl_hover();
                    v.widgets.open.bg_stroke = Stroke::NONE;
                    v.widgets.open.corner_radius = CornerRadius::same(2);
                }
                ui.spacing_mut().button_padding = Vec2::new(7.0, 2.0);
                ui.spacing_mut().item_spacing.x = 2.0;

                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("E2S").strong().size(11.5).color(theme_accent()));
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(2.0);

                    let l = self.lang;
                    ui.menu_button(tr(l, "File"), |ui| {
                        if ui.button(tr(l, "New Project")).clicked() {
                            self.push_undo();
                            self.project = Project::empty();
                            self.saved_project = None;
                            self.project_path = None;
                            self.piano.selected.clear();
                            self.status_msg = "New project".into();
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Load Demo")).clicked() {
                            self.push_undo();
                            self.project = Project::demo_melody();
                            self.saved_project = None;
                            self.project_path = None;
                            self.piano.selected.clear();
                            self.piano.center_on_notes(&self.project);
                            self.status_msg = "Demo loaded".into();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Save  Ctrl+S")).clicked() {
                            self.save_project();
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Save As...")).clicked() {
                            self.save_project_as();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Open Score...")).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("Scores", &["e2s", "mue2s", "ust", "mid", "midi"])
                                .pick_file()
                            {
                                self.open_or_import_path(&p, ctx);
                            }
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Import Score...")).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("Scores", &["e2s", "mue2s", "ust", "mid", "midi"])
                                .pick_file()
                            {
                                self.import_score_as_tracks(&p);
                            }
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Import Audio (BGM)...")).clicked() {
                            self.import_audio_dialog(ctx);
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Export WAV...")).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name(format!("{}.wav", self.project.name))
                                .add_filter("WAV Audio", &["wav"])
                                .save_file()
                            {
                                self.trigger_render(false, false, Some(p), ui.ctx());
                            }
                            ui.close_menu();
                        }
                        ui.separator();
                    });

                    ui.menu_button(tr(l, "Plugins"), |ui| {
                        let plugins = self.plugins.clone();
                        if plugins.is_empty() {
                            ui.label(tr(l, "No plugins configured"));
                        }
                        for plugin in plugins {
                            if ui.button(&plugin.name).clicked() {
                                self.run_plugin(plugin, ui.ctx());
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        if ui.button(tr(l, "Reload plugin list")).clicked() {
                            match load_plugins() {
                                Ok(plugins) => {
                                    self.plugins = plugins;
                                    self.status_msg = format!("Loaded {} plugins", self.plugins.len());
                                }
                                Err(error) => self.status_msg = error,
                            }
                            ui.close_menu();
                        }
                        if let Ok(config_path) = plugin_config_path() {
                            ui.label(RichText::new(config_path.display().to_string()).size(9.0).color(theme_text_muted()));
                        }
                    });

                    ui.menu_button(tr(l, "Edit"), |ui| {
                        if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new(tr(l, "Undo  Ctrl+Z"))).clicked() {
                            self.undo();
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new(tr(l, "Redo  Ctrl+Y"))).clicked() {
                            self.redo();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Select All")).clicked() {
                            self.piano.selected = self.project.active_track().notes.iter().filter(|n| !is_sil_note(n)).map(|n| n.id).collect();
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.piano.selected.is_empty(), egui::Button::new(tr(l, "Deselect"))).clicked() {
                            self.piano.selected.clear();
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.piano.selected.is_empty(), egui::Button::new(tr(l, "Delete Sel"))).clicked() {
                            self.push_undo();
                            let sel = self.piano.selected.clone();
                            self.project.active_track_mut().notes.retain(|n| !sel.contains(&n.id));
                            self.piano.selected.clear();
                            self.status_msg = format!("Deleted {}n", sel.len());
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "View"), |ui| {
                        ui.checkbox(&mut self.show_arrangement, tr(l, "Tracks"));
                        ui.checkbox(&mut self.show_param_lane, tr(l, "Param Lane"));
                        ui.checkbox(&mut self.piano.show_wave_overlay, tr(l, "Waveform"));
                        ui.menu_button(tr(l, "Portrait"), |ui| {
                            if ui.checkbox(&mut self.show_portrait, tr(l, "Show Portrait")).changed() {
                                self.save_ui_prefs();
                            }
                            if ui.button(tr(l, "Choose Image...")).clicked() {
                                self.pick_custom_portrait();
                                ui.close_menu();
                            }
                            let has_custom = self.custom_portrait_path.is_some();
                            if ui.add_enabled(has_custom, egui::Button::new(tr(l, "Use Voicebank Auto"))).clicked() {
                                self.custom_portrait_path = None;
                                self.portrait_loaded_path = None;
                                self.save_ui_prefs();
                                ui.close_menu();
                            }
                            ui.separator();
                            let mut op_pct = self.portrait_opacity * 100.0;
                            if ui.add(egui::Slider::new(&mut op_pct, 5.0..=85.0).text(tr(l, "Opacity")).suffix("%").fixed_decimals(0)).changed() {
                                self.portrait_opacity = op_pct / 100.0;
                                self.save_ui_prefs();
                            }
                            let mut sc_pct = self.portrait_scale * 100.0;
                            if ui.add(egui::Slider::new(&mut sc_pct, 40.0..=150.0).text(tr(l, "Scale")).suffix("%").fixed_decimals(0)).changed() {
                                self.portrait_scale = sc_pct / 100.0;
                                self.save_ui_prefs();
                            }
                        });
                        ui.menu_button(tr(l, "Cards"), |ui| {
                            for (idx, tab, lbl) in [
                                (3usize, InspectorTab::Voices, tr(l, "Voices")),
                                (0, InspectorTab::Dsp, tr(l, "DSP")),
                                (1, InspectorTab::Note, tr(l, "Note")),
                                (2, InspectorTab::Sys, tr(l, "Sys")),
                            ] {
                                let mut on = self.open_cards[idx];
                                if ui.checkbox(&mut on, lbl).changed() {
                                    self.open_cards[idx] = on;
                                    if on {
                                        if !self.card_order.contains(&tab) {
                                            self.card_order.push(tab);
                                        }
                                    } else {
                                        self.card_order.retain(|t| *t != tab);
                                    }
                                }
                            }
                        });
                        ui.menu_button(tr(l, "Appearance"), |ui| {
                            let mut changed = false;
                            ui.label(tr(l, "Theme"));
                            ui.horizontal(|ui| {
                                if ui.selectable_label(!self.theme_light, tr(l, "Dark")).clicked() {
                                    self.theme_light = false;
                                    changed = true;
                                }
                                if ui.selectable_label(self.theme_light, tr(l, "Light")).clicked() {
                                    self.theme_light = true;
                                    changed = true;
                                }
                            });
                            ui.separator();
                            ui.label(tr(l, "Theme color"));
                            ui.horizontal_wrapped(|ui| {
                                for (name, rgb) in [
                                    ("Teal", [86, 144, 156]),
                                    ("Blue", [70, 126, 214]),
                                    ("Violet", [142, 105, 204]),
                                    ("Rose", [207, 100, 128]),
                                    ("Orange", [218, 135, 65]),
                                    ("Green", [77, 158, 112]),
                                    ("Red", [202, 82, 82]),
                                    ("Gold", [194, 156, 65]),
                                ] {
                                    let selected = self.accent_rgb == rgb;
                                    let color = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                                    let response = ui.add(
                                        egui::Button::new(" ")
                                            .min_size(Vec2::new(22.0, 20.0))
                                            .fill(color)
                                            .stroke(Stroke::new(if selected { 2.0_f32 } else { 1.0_f32 }, if selected { theme_text_primary() } else { theme_border() })),
                                    ).on_hover_text(name);
                                    if response.clicked() {
                                        self.accent_rgb = rgb;
                                        changed = true;
                                    }
                                }
                            });
                            if changed {
                                apply_studio_theme(ui.ctx(), self.theme_light, self.accent_rgb);
                                self.save_ui_prefs();
                            }
                        });
                        ui.separator();
                        ui.checkbox(&mut self.piano.snap_enabled, tr(l, "Magnetic Snap"));
                        ui.separator();
                        if ui.button(tr(l, "Zoom In")).clicked() {
                            self.piano.px_per_beat = (self.piano.px_per_beat * 1.22).min(420.0);
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Zoom Out")).clicked() {
                            self.piano.px_per_beat = (self.piano.px_per_beat * 0.82).max(36.0);
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Fit Notes")).clicked() {
                            self.piano.center_on_notes(&self.project);
                            ui.close_menu();
                        }
                        ui.separator();
                        ui.menu_button(tr(l, "Follow"), |ui| {
                            for mode in [FollowMode::SmoothCenter, FollowMode::Page, FollowMode::Off] {
                                if ui.selectable_label(self.follow_mode == mode, mode.label_i18n(l)).clicked() {
                                    self.follow_mode = mode;
                                    self.follow_paused_by_user = false;
                                    if self.audio.is_playing() {
                                        self.apply_playhead_follow();
                                    }
                                    ui.close_menu();
                                }
                            }
                        });
                    });

                    ui.menu_button(tr(l, "Track"), |ui| {
                        if ui.button(tr(l, "Add Track")).clicked() {
                            let singer = self.project.active_track().singer_name.clone();
                            self.push_undo();
                            let idx = self.project.add_track(singer);
                            self.project.tracks[idx].name = format!("{} {}", tr(self.lang, "Track"), idx + 1);
                            self.project.active_track = idx;
                            self.piano.selected.clear();
                            self.status_msg = format!("Added track {}", idx + 1);
                            ui.close_menu();
                        }
                        let can_remove = self.project.tracks.len() > 1;
                        if ui.add_enabled(can_remove, egui::Button::new(tr(l, "Remove Track"))).clicked() {
                            self.push_undo();
                            let rm = self.project.active_track;
                            self.project.tracks.remove(rm);
                            if self.project.active_track >= self.project.tracks.len() {
                                self.project.active_track = self.project.tracks.len() - 1;
                            }
                            self.piano.selected.clear();
                            self.status_msg = "Removed track".into();
                            ui.close_menu();
                        }
                        ui.separator();
                        let muted = self.project.active_track().mute;
                        if ui.selectable_label(muted, tr(l, "Mute Active")).clicked() {
                            self.project.active_track_mut().mute = !muted;
                            ui.close_menu();
                        }
                        let soloed = self.project.active_track().solo;
                        if ui.selectable_label(soloed, tr(l, "Solo Active")).clicked() {
                            self.project.active_track_mut().solo = !soloed;
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "Pitch"), |ui| {
                        for st in [
                            AutoPitchStyle::Pop,
                            AutoPitchStyle::Expressive,
                            AutoPitchStyle::Ballad,
                            AutoPitchStyle::Tight,
                        ] {
                            let lbl = format!("Auto: {}", st.label());
                            if ui.selectable_label(self.auto_pitch_style == st, lbl).clicked() {
                                self.run_auto_pitch(st);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        ui.label(RichText::new(tr(l, "Strength")).size(10.5).color(theme_text_muted()));
                        for (val, lbl) in [(0.7_f32, "70%"), (1.0, "100%"), (1.4, "140%")] {
                            if ui.selectable_label((self.auto_pitch_intensity - val).abs() < 0.05, lbl).clicked() {
                                self.auto_pitch_intensity = val;
                                self.run_auto_pitch(self.auto_pitch_style);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        let has_curve = !self.project.active_track().pitch_curve.is_empty();
                        if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Smooth Curve"))).clicked() {
                            self.smooth_active_pitch_curve();
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Reset Flat")).clicked() {
                            self.reset_active_pitch();
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Pitch Draw (3)")).clicked() {
                            self.piano.tool = ToolMode::PitchDraw;
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "Render"), |ui| {
                        let is_playing = self.audio.is_playing() || self.neural_track_rendering;
                        if ui.button(if is_playing { tr(l, "Stop  Space") } else { tr(l, "Play  Space") }).clicked() {
                            if is_playing {
                                self.stream_job_id = None;
                                if let Some(cancel) = &self.neural_track_cancel { cancel.store(true, Ordering::Relaxed); }
                                self.neural_track_rendering = false;
                                self.neural_track_rx = None;
                                self.neural_track_cancel = None;
                                self.audio.stop();
                            } else {
                                self.trigger_render(false, true, None, ui.ctx());
                            }
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.piano.selected.is_empty() && (self.engine.is_some() || !self.acoustic_models.is_empty()), egui::Button::new(tr(l, "Play Selected"))).clicked() {
                            self.trigger_render(true, true, None, ui.ctx());
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.rendering && self.engine.is_some(), egui::Button::new(tr(l, "Re-render"))).clicked() {
                            self.trigger_render(false, false, None, ui.ctx());
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Clear RAM Cache")).clicked() {
                            if let Some(s) = &self.synth {
                                s.clear_cache();
                            }
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Clear OU Cache")).clicked() {
                            self.clear_openutau_cache();
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "Audio"), |ui| {
                        let active_p = self.detect_active_preset();
                        for (id, lbl) in [
                            ("universal", tr(l, "Balanced")),
                            ("airy", tr(l, "Bright")),
                            ("soft", tr(l, "Soft")),
                            ("raw", tr(l, "Raw")),
                        ] {
                            if ui.selectable_label(active_p == Some(id), lbl).clicked() {
                                self.apply_preset(id);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        ui.menu_button(tr(l, "Language"), |ui| {
                            for lg in Lang::available() {
                                if ui.selectable_label(self.lang == lg, lg.display_name()).clicked() {
                                    self.lang = lg;
                                    self.save_ui_prefs();
                                    ui.close_menu();
                                }
                            }
                        });
                        ui.separator();
                        if ui.button(tr(l, "Save config.yaml")).clicked() {
                            if let Some(eng) = &self.engine {
                                eng.set_config(self.dsp_cfg.clone());
                                match eng.save_config() {
                                    Ok(()) => self.status_msg = format!("Saved {}", eng.config_path().display()),
                                    Err(e) => self.status_msg = e,
                                }
                            } else {
                                self.status_msg = "Engine not ready".into();
                            }
                            ui.close_menu();
                        }
                        let bridge_lbl = if self.http_bridge.is_some() {
                            "Stop HTTP :8572"
                        } else {
                            "Start HTTP :8572"
                        };
                        if ui.add_enabled(self.engine.is_some(), egui::Button::new(bridge_lbl)).clicked() {
                            self.toggle_http_bridge();
                            ui.close_menu();
                        }
                    });

                    // Right-aligned: quiet engine status + visible language switcher dropdown
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (lbl, col) = if let Some(eng) = &self.engine {
                            let is_gpu = eng.provider_name.contains("GPU");
                            let dev = if is_gpu { "GPU" } else { "CPU" };
                            let hn = if eng.hnsep_loaded { "HN" } else { "--" };
                            (format!("{dev} · {hn}"), if is_gpu { ACCENT_SAGE } else { ACCENT_AMBER })
                        } else if self.engine_error.is_some() {
                            ("ERR".into(), ACCENT_RED)
                        } else {
                            ("INIT".into(), theme_text_muted())
                        };
                        ui.add_space(4.0);
                        ui.label(RichText::new(lbl).monospace().size(10.5).color(theme_text_secondary()));
                        let (dr, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 3.0, col);
                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(2.0);
                        ui.menu_button(
                            RichText::new(format!("{} ▾", self.lang.code())).size(10.5).color(theme_text_secondary()),
                            |ui| {
                                for lg in Lang::available() {
                                    if ui.selectable_label(self.lang == lg, lg.display_name()).clicked() {
                                        self.lang = lg;
                                        self.save_ui_prefs();
                                        ui.close_menu();
                                    }
                                }
                            },
                        )
                        .response
                        .on_hover_text(tr(l, "Switch UI language"));
                    });
                });
            });
    }

    fn show_transport_strip(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("transport_strip")
            .exact_height(38.0)
            .frame(
                egui::Frame::new()
                    .fill(theme_bg_subbar())
                    .inner_margin(Margin::symmetric(10, 4))
                    .stroke(Stroke::new(1.0_f32, theme_border())),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let is_playing = self.audio.is_playing() || self.neural_track_rendering;

                    if transport_icon_btn(ui, "rewind", false, true)
                        .on_hover_text("Rewind to 00:00.0")
                        .clicked()
                    {
                        self.playhead_ms = 0.0;
                        self.follow_paused_by_user = false;
                        self.apply_playhead_follow();
                    }
                    if transport_icon_btn(
                        ui,
                        if is_playing { "stop" } else { "play" },
                        is_playing,
                        self.engine.is_some() || !self.acoustic_models.is_empty() || is_playing,
                    )
                    .on_hover_text("Play / Stop (Space)")
                    .clicked()
                    {
                        if is_playing {
                            self.stream_job_id = None;
                            if let Some(cancel) = &self.neural_track_cancel { cancel.store(true, Ordering::Relaxed); }
                            self.neural_track_rendering = false;
                            self.neural_track_rx = None;
                            self.neural_track_cancel = None;
                            self.audio.stop();
                        } else {
                            self.trigger_render(false, true, None, ui.ctx());
                        }
                    }
                    if transport_icon_btn(ui, "play_sel", false, !self.piano.selected.is_empty() && (self.engine.is_some() || !self.acoustic_models.is_empty()))
                        .on_hover_text("Play selected notes")
                        .clicked()
                    {
                        self.trigger_render(true, true, None, ui.ctx());
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    ui.label(
                        RichText::new(format_timecode(self.playhead_ms))
                            .monospace()
                            .size(13.0)
                            .color(theme_text_primary()),
                    );
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    ui.label(RichText::new("BPM").size(10.5).color(theme_text_muted()));
                    ui.add(
                        egui::DragValue::new(&mut self.project.bpm)
                            .range(30.0..=300.0)
                            .speed(0.5)
                            .fixed_decimals(1),
                    );
                    ui.label(
                        RichText::new(format!("{}/4", self.project.beats_per_bar.max(1)))
                            .monospace()
                            .size(11.0)
                            .color(theme_text_secondary()),
                    );

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(2.0);

                    let l = self.lang;
                    let is_paused = self.follow_paused_by_user && self.audio.is_playing();
                    let (f_lbl, f_col) = if is_paused {
                        (tr(l, "Follow: Paused"), ACCENT_AMBER)
                    } else {
                        let c = match self.follow_mode {
                            FollowMode::SmoothCenter => theme_accent(),
                            FollowMode::Page => theme_text_secondary(),
                            FollowMode::Off => theme_text_muted(),
                        };
                        (self.follow_mode.label_i18n(l), c)
                    };
                    let f_btn = egui::Button::new(RichText::new(f_lbl).size(11.0).color(f_col))
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(2));
                    if ui
                        .add(f_btn)
                        .on_hover_text("Playhead follow mode (F)")
                        .clicked()
                    {
                        self.cycle_follow_mode();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let pct = format!("{}%", (self.master_volume * 100.0).round() as i32);
                        ui.label(RichText::new(pct).monospace().size(10.5).color(theme_text_secondary()));
                        let old_w = ui.spacing().slider_width;
                        ui.spacing_mut().slider_width = 88.0;
                        if ui.add(egui::Slider::new(&mut self.master_volume, 0.0..=1.5).show_value(false)).changed() {
                            self.audio.set_volume(self.master_volume);
                        }
                        ui.spacing_mut().slider_width = old_w;
                        ui.label(RichText::new(tr(l, "Out")).size(10.5).color(theme_text_muted()));
                    });
                });
            });
    }

    fn toggle_card(&mut self, tab: InspectorTab) {
        let idx = match tab {
            InspectorTab::Dsp => 0,
            InspectorTab::Note => 1,
            InspectorTab::Sys => 2,
            InspectorTab::Voices => 3,
        };
        let next = !self.open_cards[idx];
        self.open_cards[idx] = next;
        if next {
            if !self.card_order.contains(&tab) {
                self.card_order.push(tab);
            }
        } else {
            self.card_order.retain(|t| *t != tab);
        }
    }

    /// Slim right icon rail (36px) + independent multi-card floating stack (zero workspace jump)
    fn show_inspector_panel(&mut self, ctx: &egui::Context) {
        let l = self.lang;
        egui::SidePanel::right("inspector_rail")
            .resizable(false)
            .exact_width(46.0)
            .frame(
                egui::Frame::new()
                    .fill(theme_bg_panel())
                    .inner_margin(Margin::symmetric(5, 8))
                    .stroke(Stroke::new(1.0_f32, theme_border())),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 8.0);
                    for (idx, tab, tip) in [
                        (3usize, InspectorTab::Voices, tr(l, "Voicebanks")),
                        (0, InspectorTab::Dsp, tr(l, "DSP / Tone")),
                        (1, InspectorTab::Note, tr(l, "Note Inspector")),
                        (2, InspectorTab::Sys, tr(l, "Engine & Logs")),
                    ] {
                        let active = self.open_cards[idx];
                        if rail_tab_icon_btn(ui, tab, active).on_hover_text(tip).clicked() {
                            self.toggle_card(tab);
                        }
                    }
                });
            });

        // Prune/sync animations for all 4 independent cards
        let anims = [
            ctx.animate_value_with_time(egui::Id::new("card_anim_dsp"), if self.open_cards[0] { 1.0 } else { 0.0 }, 0.14),
            ctx.animate_value_with_time(egui::Id::new("card_anim_note"), if self.open_cards[1] { 1.0 } else { 0.0 }, 0.14),
            ctx.animate_value_with_time(egui::Id::new("card_anim_sys"), if self.open_cards[2] { 1.0 } else { 0.0 }, 0.14),
            ctx.animate_value_with_time(egui::Id::new("card_anim_voices"), if self.open_cards[3] { 1.0 } else { 0.0 }, 0.14),
        ];

        self.piano.blocked_rects.clear();

        // Build ordered visible list (include cards still animating out)
        let mut visible: Vec<(InspectorTab, f32)> = Vec::with_capacity(4);
        for &tab in &self.card_order {
            let idx = match tab {
                InspectorTab::Dsp => 0,
                InspectorTab::Note => 1,
                InspectorTab::Sys => 2,
                InspectorTab::Voices => 3,
            };
            if anims[idx] > 0.01 {
                visible.push((tab, anims[idx]));
            }
        }
        for (idx, tab) in [
            (3usize, InspectorTab::Voices),
            (0, InspectorTab::Dsp),
            (1, InspectorTab::Note),
            (2, InspectorTab::Sys),
        ] {
            if anims[idx] > 0.01 && !visible.iter().any(|(t, _)| *t == tab) {
                visible.push((tab, anims[idx]));
            }
        }
        if visible.is_empty() {
            return;
        }

        let avail = ctx.available_rect();
        let card_w = 274.0_f32.min((avail.width() - 24.0).max(210.0));
        let gap_y = 8.0_f32;
        let margin_v = 8.0_f32;
        let hdr_h = 28.0_f32;
        let n = visible.len();
        let usable_h = (avail.height() - margin_v * 2.0 - gap_y * (n.saturating_sub(1)) as f32).max(140.0);

        let prefs: Vec<f32> = visible
            .iter()
            .map(|(tab, _)| match tab {
                InspectorTab::Voices => 340.0,
                InspectorTab::Dsp => 270.0,
                InspectorTab::Note => 430.0,
                InspectorTab::Sys => 290.0,
            })
            .collect();
        let pref_sum: f32 = prefs.iter().sum();
        let heights: Vec<f32> = if pref_sum <= usable_h {
            prefs
        } else {
            let scale = usable_h / pref_sum.max(1.0);
            prefs.iter().map(|p| (p * scale).max(120.0)).collect()
        };

        let mut close_tab: Option<InspectorTab> = None;
        let mut cursor_y = avail.top() + margin_v;

        for ((tab, anim), card_h) in visible.into_iter().zip(heights.into_iter()) {
            let (id_str, title) = match tab {
                InspectorTab::Voices => ("float_card_voices", tr(l, "Voices")),
                InspectorTab::Dsp => ("float_card_dsp", tr(l, "DSP")),
                InspectorTab::Note => ("float_card_note", tr(l, "Note")),
                InspectorTab::Sys => ("float_card_sys", tr(l, "Sys")),
            };
            let slide_offset = (1.0 - anim) * 26.0;
            let card_x = avail.right() - card_w - 8.0 + slide_offset;
            let body_h = (card_h - hdr_h - 1.0).max(60.0);
            let inner_w = (card_w - 20.0).max(120.0);

            let area_resp = egui::Area::new(egui::Id::new(id_str))
                .order(egui::Order::Foreground)
                .fixed_pos(Pos2::new(card_x, cursor_y))
                .interactable(anim > 0.25)
                .show(ctx, |ui| {
                    ui.set_opacity(anim);
                    egui::Frame::new()
                        .fill(Color32::from_rgb(36, 38, 43))
                        .stroke(Stroke::new(1.0_f32, theme_border_strong()))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::ZERO)
                        .shadow(egui::Shadow {
                            offset: [-2, 3],
                            blur: 12,
                            spread: 0,
                            color: Color32::from_black_alpha((115.0 * anim) as u8),
                        })
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing = Vec2::ZERO;
                            ui.set_min_size(Vec2::new(card_w, card_h));
                            ui.set_max_size(Vec2::new(card_w, card_h));

                            // Fixed-height painted header bar (immune to horizontal_centered expansion)
                            let (hdr_rect, _) = ui.allocate_exact_size(Vec2::new(card_w, hdr_h), Sense::hover());
                            ui.painter().rect_filled(
                                hdr_rect,
                                CornerRadius { nw: 4, ne: 4, sw: 0, se: 0 },
                                theme_bg_subbar(),
                            );
                            ui.painter().text(
                                Pos2::new(hdr_rect.left() + 10.0, hdr_rect.center().y),
                                Align2::LEFT_CENTER,
                                title,
                                FontId::proportional(11.5),
                                theme_text_primary(),
                            );
                            let close_rect = Rect::from_center_size(
                                Pos2::new(hdr_rect.right() - 15.0, hdr_rect.center().y),
                                Vec2::splat(24.0),
                            );
                            let close_resp = ui.interact(close_rect, egui::Id::new((id_str, "close")), Sense::click());
                            if close_resp.hovered() {
                                ui.painter().rect_filled(close_rect, CornerRadius::same(3), theme_bg_ctrl_hover());
                            }
                            let c_fg = if close_resp.hovered() { theme_text_primary() } else { theme_text_muted() };
                            let cc = close_rect.center();
                            ui.painter().line_segment([Pos2::new(cc.x - 5.0, cc.y - 5.0), Pos2::new(cc.x + 5.0, cc.y + 5.0)], Stroke::new(1.6_f32, c_fg));
                            ui.painter().line_segment([Pos2::new(cc.x + 5.0, cc.y - 5.0), Pos2::new(cc.x - 5.0, cc.y + 5.0)], Stroke::new(1.6_f32, c_fg));
                            if close_resp.on_hover_text(tr(l, "Close")).clicked() {
                                close_tab = Some(tab);
                            }
                            ui.painter().line_segment(
                                [hdr_rect.left_bottom(), hdr_rect.right_bottom()],
                                Stroke::new(1.0_f32, theme_border()),
                            );

                            // Scrollable fixed-size body
                            let (body_rect, _) = ui.allocate_exact_size(Vec2::new(card_w, body_h), Sense::hover());
                            let inner_rect = body_rect.shrink2(Vec2::new(10.0, 8.0));
                            let mut body_ui = ui.new_child(
                                egui::UiBuilder::new()
                                    .max_rect(inner_rect)
                                    .layout(egui::Layout::top_down(egui::Align::LEFT)),
                            );
                            body_ui.set_clip_rect(inner_rect.expand(1.0));
                            body_ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                            ScrollArea::vertical()
                                .id_salt((id_str, "scroll"))
                                .max_width(inner_w)
                                .max_height(inner_rect.height().max(40.0))
                                .auto_shrink([false, false])
                                .show(&mut body_ui, |ui| {
                                    ui.set_max_width(inner_w);
                                    match tab {
                                        InspectorTab::Voices => self.show_voices_tab(ui),
                                        InspectorTab::Dsp => self.show_dsp_tab(ui),
                                        InspectorTab::Note => self.show_note_tab(ui),
                                        InspectorTab::Sys => self.show_sys_tab(ui),
                                    }
                                });
                        });
                });

            self.piano.blocked_rects.push(area_resp.response.rect.expand(2.0));
            cursor_y += card_h + gap_y;
        }

        if let Some(t) = close_tab {
            self.toggle_card(t);
        }
    }

    fn detect_active_preset(&self) -> Option<&'static str> {
        let c = &self.dsp_cfg;
        let eq = |a: f32, b: f32| (a - b).abs() < 0.05;
        if eq(c.denoise_strength, 1.6)
            && eq(c.hpf_hz, 65.0)
            && eq(c.dyn_deharsh, 1.0)
            && eq(c.high_soft_start_midi, 69.0)
            && eq(c.high_soft_full_midi, 75.0)
            && eq(c.high_soft_harsh_db, 1.5)
            && eq(c.high_soft_gain_db, 1.5)
            && eq(c.high_bright_db, 2.0)
        {
            Some("universal")
        } else if eq(c.denoise_strength, 1.5)
            && eq(c.hpf_hz, 65.0)
            && eq(c.dyn_deharsh, 0.85)
            && eq(c.high_soft_harsh_db, 1.0)
            && eq(c.high_soft_gain_db, 1.0)
            && eq(c.high_bright_db, 3.2)
        {
            Some("airy")
        } else if eq(c.denoise_strength, 1.8)
            && eq(c.hpf_hz, 70.0)
            && eq(c.dyn_deharsh, 1.35)
            && eq(c.high_soft_start_midi, 67.0)
            && eq(c.high_soft_full_midi, 73.0)
            && eq(c.high_soft_harsh_db, 2.6)
            && eq(c.high_soft_gain_db, 2.2)
            && eq(c.high_bright_db, 1.0)
        {
            Some("soft")
        } else if eq(c.denoise_strength, 0.0)
            && eq(c.hpf_hz, 0.0)
            && eq(c.dyn_deharsh, 0.0)
            && eq(c.high_soft_harsh_db, 0.0)
            && eq(c.high_soft_gain_db, 0.0)
            && eq(c.high_bright_db, 0.0)
        {
            Some("raw")
        } else {
            None
        }
    }

    fn show_dsp_tab(&mut self, ui: &mut egui::Ui) {
        let active_preset = self.detect_active_preset();
        let l = self.lang;
        section_hdr(ui, tr(l, "PRESETS"));
        ui.columns(2, |cols| {
            if flat_choice_btn(&mut cols[0], tr(l, "Balanced"), active_preset == Some("universal"), theme_accent()) {
                self.apply_preset("universal");
            }
            if flat_choice_btn(&mut cols[1], tr(l, "Bright"), active_preset == Some("airy"), theme_accent()) {
                self.apply_preset("airy");
            }
        });
        ui.columns(2, |cols| {
            if flat_choice_btn(&mut cols[0], tr(l, "Soft"), active_preset == Some("soft"), theme_accent()) {
                self.apply_preset("soft");
            }
            if flat_choice_btn(&mut cols[1], tr(l, "Raw"), active_preset == Some("raw"), theme_accent()) {
                self.apply_preset("raw");
            }
        });

        let mut changed = false;
        section_hdr(ui, tr(l, "TONE"));
        let s1 = format!("{:.2}", self.dsp_cfg.dyn_deharsh);
        changed |= inline_slider_row(ui, tr(l, "Deharsh"), &mut self.dsp_cfg.dyn_deharsh, 0.0..=2.0, s1, 1.0);
        let s2 = format!("{:+.1} dB", self.dsp_cfg.high_bright_db);
        changed |= inline_slider_row(ui, tr(l, "Air 7k+"), &mut self.dsp_cfg.high_bright_db, -4.0..=5.0, s2, 2.0);
        let s3 = format!("{:.2}", self.dsp_cfg.denoise_strength);
        changed |= inline_slider_row(ui, tr(l, "Denoise"), &mut self.dsp_cfg.denoise_strength, 0.0..=3.0, s3, 1.6);

        section_hdr(ui, tr(l, "ADV"));
        egui::CollapsingHeader::new(RichText::new(tr(l, "Filter / Loop / Cushion")).size(11.0).color(theme_text_secondary()))
            .default_open(false)
            .show(ui, |ui| {
                ui.add_space(2.0);
                let hpf_s = format!("{:.0} Hz", self.dsp_cfg.hpf_hz);
                changed |= inline_slider_row(ui, "HPF", &mut self.dsp_cfg.hpf_hz, 0.0..=150.0, hpf_s, 65.0);
                let st_s = format!("{:.0}", self.dsp_cfg.high_soft_start_midi);
                changed |= inline_slider_row(ui, "SoftLo", &mut self.dsp_cfg.high_soft_start_midi, 55.0..=80.0, st_s, 69.0);
                let fl_s = format!("{:.0}", self.dsp_cfg.high_soft_full_midi);
                changed |= inline_slider_row(ui, "SoftHi", &mut self.dsp_cfg.high_soft_full_midi, 60.0..=88.0, fl_s, 75.0);
                let hd_s = format!("{:.1} dB", self.dsp_cfg.high_soft_harsh_db);
                changed |= inline_slider_row(ui, "SoftCut", &mut self.dsp_cfg.high_soft_harsh_db, 0.0..=8.0, hd_s, 1.5);
                let gd_s = format!("{:.1} dB", self.dsp_cfg.high_soft_gain_db);
                changed |= inline_slider_row(ui, "SoftGn", &mut self.dsp_cfg.high_soft_gain_db, 0.0..=6.0, gd_s, 1.5);
                changed |= ui.checkbox(&mut self.dsp_cfg.auto_loop, tr(l, "Loop sustain")).changed();
                let ar_s = format!("{:.2}x", self.dsp_cfg.auto_loop_ratio);
                changed |= inline_slider_row(ui, "LoopR", &mut self.dsp_cfg.auto_loop_ratio, 1.1..=3.0, ar_s, 1.85);
                let pk_s = format!("{:.2}", self.dsp_cfg.peak_limit);
                changed |= inline_slider_row(ui, "Peak", &mut self.dsp_cfg.peak_limit, 0.5..=1.0, pk_s, 0.95);
                ui.add_space(3.0);
                changed |= ui.checkbox(&mut self.dsp_cfg.wave_norm, tr(l, "Wave norm")).changed();
                changed |= ui.checkbox(&mut self.dsp_cfg.loop_mode, tr(l, "Loop mode")).changed();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("OriginHop").size(10.5).color(theme_text_secondary()))
                        .on_hover_text(tr(l, "Source STFT hop size (audio.origin_hop_size)"));
                    let mut oh = self.dsp_cfg.origin_hop_size as i32;
                    if ui.add(egui::DragValue::new(&mut oh).range(32..=1024).speed(16.0)).changed() {
                        self.dsp_cfg.origin_hop_size = oh.max(1) as usize;
                        changed = true;
                    }
                    ui.add_space(6.0);
                    ui.label(RichText::new("Fill").size(10.5).color(theme_text_secondary()))
                        .on_hover_text(tr(l, "Consonant/tail padding frames (processing.fill)"));
                    let mut fl = self.dsp_cfg.fill as i32;
                    if ui.add(egui::DragValue::new(&mut fl).range(0..=64).speed(1.0)).changed() {
                        self.dsp_cfg.fill = fl.max(0) as usize;
                        changed = true;
                    }
                });
            });

        if changed {
            if let Some(eng) = &self.engine {
                eng.set_config(self.dsp_cfg.clone());
            }
        }

        ui.add_space(10.0);
        ui.columns(2, |cols| {
            let apply_btn = egui::Button::new(RichText::new(tr(l, "Apply")).size(11.0).color(theme_text_primary()))
                .fill(theme_accent_active_bg())
                .stroke(Stroke::new(1.0_f32, theme_accent()))
                .corner_radius(CornerRadius::same(2));
            if cols[0].add_sized([cols[0].available_width(), 24.0], apply_btn).clicked() {
                let only_sel = !self.piano.selected.is_empty();
                self.trigger_render(only_sel, true, None, cols[0].ctx());
            }
            if cols[1]
                .add_sized(
                    [cols[1].available_width(), 24.0],
                    egui::Button::new(RichText::new(tr(l, "Save")).size(11.0)).corner_radius(CornerRadius::same(2)),
                )
                .clicked()
            {
                if let Some(eng) = &self.engine {
                    eng.set_config(self.dsp_cfg.clone());
                    match eng.save_config() {
                        Ok(()) => self.status_msg = format!("Saved {}", eng.config_path().display()),
                        Err(e) => self.status_msg = e,
                    }
                } else {
                    self.status_msg = "Engine not ready".into();
                }
            }
        });
        ui.add_space(6.0);
        ui.label(
            RichText::new(tr(l, "Live DSP · Save writes shared config.yaml"))
                .size(10.0)
                .color(theme_text_muted()),
        );
    }

    fn show_note_tab(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        if self.piano.selected.is_empty() {
            section_hdr(ui, tr(l, "SELECTION"));
            ui.label(RichText::new(tr(l, "No note selected")).size(11.5).color(theme_text_secondary()));
            ui.label(
                RichText::new(tr(l, "Click note · Ctrl multi · Dbl-click lyric"))
                    .size(10.0)
                    .color(theme_text_muted()),
            );

            section_hdr(ui, tr(l, "PITCH"));
            let pts_len = self.project.active_track().pitch_curve.len();
            ui.label(
                RichText::new(format!("PIT: {pts_len} pts"))
                    .monospace()
                    .size(10.5)
                    .color(if pts_len > 0 { ACCENT_AMBER } else { theme_text_muted() }),
            );
            ui.add_space(2.0);
            ui.columns(2, |cols| {
                if flat_choice_btn(
                    &mut cols[0],
                    tr(l, "Draw PIT"),
                    self.piano.tool == ToolMode::PitchDraw,
                    ACCENT_AMBER,
                ) {
                    self.piano.tool = ToolMode::PitchDraw;
                    self.status_msg = "Tool: Pitch Draw (L-draw / R-erase)".into();
                }
                if flat_choice_btn(&mut cols[1], tr(l, "Auto"), false, theme_accent()) {
                    self.run_auto_pitch(self.auto_pitch_style);
                }
            });
            ui.add_space(2.0);
            let s_txt = format!("{:.0}%", self.auto_pitch_intensity * 100.0);
            inline_slider_row(ui, tr(l, "Amount"), &mut self.auto_pitch_intensity, 0.3..=1.8, s_txt, 1.0);
            return;
        }

        let sel_ids: Vec<u64> = self.piano.selected.iter().copied().collect();
        let multi = sel_ids.len() > 1;
        let target_id = sel_ids[0];
        let active_vb = self.get_loaded_vb_for_track(self.project.active_track);
        let (cp, cs) = split_color_spec(&self.project.active_track().color_override);
        let resolved_info = if !multi {
            active_vb.as_ref().and_then(|vb| {
                let list = resolve_track_notes(
                    &self.project.active_track().notes,
                    vb,
                    self.project.bpm,
                    self.project.resolution,
                    cp,
                    cs,
                );
                list.into_iter().find(|r| r.note_id == target_id)
            })
        } else {
            None
        };

        let sel_range = {
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            for n in &self.project.active_track().notes {
                if self.piano.selected.contains(&n.id) {
                    lo = lo.min(n.pos_tick - 60);
                    hi = hi.max(n.pos_tick + n.dur_tick + 60);
                }
            }
            if lo < hi { Some((lo.max(0), hi)) } else { None }
        };
        let has_sel_pitch_dev = sel_range
            .map(|(t0, t1)| self.project.active_track().has_pitch_dev_in_range(t0, t1))
            .unwrap_or(false);

        let mut preview_midi = None;
        let mut need_undo = false;
        let undo_snap = self.project.clone();

        if let Some(ref_note) = self.project.active_track().notes.iter().find(|n| n.id == target_id).cloned() {
            if multi {
                section_hdr(ui, tr(l, "MULTI"));
                ui.label(
                    RichText::new(format!("{} notes", sel_ids.len()))
                        .size(11.5)
                        .color(theme_accent()),
                );
            } else if let Some(note) = self.project.active_track_mut().notes.iter_mut().find(|n| n.id == target_id) {
                section_hdr(ui, tr(l, "NOTE"));
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("#{}", note.id)).monospace().size(11.0).color(theme_text_secondary()));
                    ui.label(RichText::new(midi_to_name(note.tone)).monospace().size(11.5).color(theme_accent()));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(egui::DragValue::new(&mut note.dur_tick).range(30..=19200).speed(10.0));
                        ui.label(RichText::new(tr(l, "Dur")).size(10.5).color(theme_text_muted()));
                        if ui.add(egui::DragValue::new(&mut note.tone).range(36..=84)).changed() {
                            preview_midi = Some(note.tone);
                        }
                        ui.label(RichText::new(tr(l, "Key")).size(10.5).color(theme_text_muted()));
                    });
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new(tr(l, "Lyric")).size(11.0).color(theme_text_muted()));
                    if ui.text_edit_singleline(&mut note.lyric).changed() {
                        note.phoneme.clear();
                        need_undo = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new(tr(l, "Phoneme")).size(11.0).color(theme_text_muted()));
                    if ui.text_edit_singleline(&mut note.phoneme).changed() {
                        need_undo = true;
                    }
                });
                if let Some(rn) = &resolved_info {
                    let col = if rn.oto.is_some() || rn.is_rest { ACCENT_SAGE } else { ACCENT_RED };
                    ui.label(RichText::new(format!("Alias: {}", rn.alias)).size(10.5).color(col));
                    if let Some(oto) = &rn.oto {
                        let fname = oto.wav_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        ui.label(RichText::new(fname).size(10.0).color(theme_text_secondary()));
                        ui.label(
                            RichText::new(format!(
                                "off {:.0}  con {:.0}  cut {:.0}  pre {:.0}  ovr {:.0}",
                                oto.offset, oto.consonant, oto.cutoff, oto.preutterance, oto.overlap
                            ))
                            .monospace()
                            .size(9.5)
                            .color(theme_text_muted()),
                        );
                    }
                }
                let oto_pre_def = resolved_info.as_ref().and_then(|r| r.oto.as_ref()).map(|o| o.preutterance.max(0.0)).unwrap_or(0.0);
                let oto_ovr_def = resolved_info.as_ref().and_then(|r| r.oto.as_ref()).map(|o| o.overlap.max(0.0)).unwrap_or(0.0);
                ui.add_space(2.0);
                for (lbl, slot, def_val) in [
                    ("Pre", &mut note.preutter_override_ms, oto_pre_def),
                    ("Ovr", &mut note.overlap_override_ms, oto_ovr_def),
                    ("STP", &mut note.stp_override_ms, 0.0),
                ] {
                    ui.horizontal(|ui| {
                        let mut manual = slot.is_some();
                        if ui.checkbox(&mut manual, RichText::new(lbl).size(10.0).color(theme_text_secondary())).changed() {
                            *slot = if manual { Some(def_val) } else { None };
                            need_undo = true;
                        }
                        if let Some(v) = slot.as_mut() {
                            if ui.add(egui::DragValue::new(v).range(0.0..=500.0).speed(1.0).suffix(" ms")).changed() {
                                need_undo = true;
                            }
                        } else {
                            ui.label(RichText::new(format!("auto ({def_val:.0} ms)")).monospace().size(9.5).color(theme_text_muted()));
                        }
                    });
                }
            }

            let mut dyn_v = ref_note.dynamics;
            let mut vel_v = ref_note.velocity;
            let mut hb_v = (ref_note.breath_hb - 100.0).clamp(0.0, 100.0);
            let mut ht_v = ref_note.tension_ht;
            let mut g_v = ref_note.gender_g;
            let mut nflags_v = ref_note.flags.clone();
            let mut snap_v = ref_note.snap_first;
            section_hdr(ui, tr(l, "EXPR"));
            let s_dyn = format!("{:.0}%", dyn_v);
            let c_dyn = inline_slider_row(ui, "DYN", &mut dyn_v, 0.0..=200.0, s_dyn, 100.0);
            let s_vel = format!("{:.0}", vel_v);
            let c_vel = inline_slider_row(ui, "VEL", &mut vel_v, 20.0..=200.0, s_vel, 100.0);
            let s_hb = format!("{:.0}", hb_v);
            let c_hb = inline_slider_row(ui, "BRE", &mut hb_v, 0.0..=100.0, s_hb, 0.0);
            let s_ht = format!("{:+.0}", ht_v);
            let c_ht = inline_slider_row(ui, "TEN", &mut ht_v, -100.0..=100.0, s_ht, 0.0);
            let s_g = format!("{:+.0}", g_v);
            let c_g = inline_slider_row(ui, "GEN", &mut g_v, -300.0..=300.0, s_g, 0.0);
            let mut c_nflags = false;
            ui.horizontal(|ui| {
                ui.label(RichText::new("Flags").size(10.5).color(theme_text_secondary()))
                    .on_hover_text("e.g. g-5 Hb120 Ht20 B0");
                c_nflags = ui
                    .add(egui::TextEdit::singleline(&mut nflags_v).desired_width(ui.available_width() - 4.0).hint_text(tr(l, "Optional flags")))
                    .changed();
            });
            let eff_preview = ref_note.effective_flags(&self.project.active_track().flags);
            if !eff_preview.is_empty() {
                ui.label(RichText::new(format!("→ {eff_preview}")).monospace().size(9.5).color(theme_text_muted()));
            }
            let c_snap = ui.checkbox(&mut snap_v, tr(l, "Snap first")).changed();

            if c_dyn || c_vel || c_hb || c_ht || c_g || c_nflags || c_snap {
                need_undo = true;
                let sel = &self.piano.selected;
                for n in &mut self.project.active_track_mut().notes {
                    if sel.contains(&n.id) {
                        if c_dyn { n.dynamics = dyn_v; }
                        if c_vel { n.velocity = vel_v; }
                        if c_hb { n.breath_hb = 100.0 + hb_v; }
                        if c_ht { n.tension_ht = ht_v; }
                        if c_g { n.gender_g = g_v; }
                        if c_nflags { n.flags = nflags_v.clone(); }
                        if c_snap { n.snap_first = snap_v; }
                    }
                }
            }

            let mut vs_v = ref_note.vibrato.start_pct;
            let mut ve_v = ref_note.vibrato.end_pct;
            let mut vf_v = ref_note.vibrato.frequency_hz;
            let mut vd_v = ref_note.vibrato.depth_cents;
            let mut vfi_v = ref_note.vibrato.fade_in_pct;
            let mut vfo_v = ref_note.vibrato.fade_out_pct;
            let mut vsh_v = ref_note.vibrato.shift_pct;
            let mut c_vfi = false;
            let mut c_vfo = false;
            let mut c_vsh = false;
            let mut pitch_preset: Option<&'static str> = None;

            section_hdr(ui, tr(l, "VIB"));
            let s_vs = format!("{:.0}%", vs_v);
            let c_vs = inline_slider_row(ui, tr(l, "Start"), &mut vs_v, 0.0..=100.0, s_vs, 40.0);
            let s_ve = format!("{:.0}%", ve_v);
            let c_ve = inline_slider_row(ui, tr(l, "End"), &mut ve_v, 0.0..=100.0, s_ve, 100.0);
            let s_vf = format!("{:.1} Hz", vf_v);
            let c_vf = inline_slider_row(ui, tr(l, "Freq"), &mut vf_v, 1.0..=12.0, s_vf, 5.7);
            let s_vd = format!("{:.0} c", vd_v);
            let c_vd = inline_slider_row(ui, tr(l, "Dep"), &mut vd_v, 0.0..=120.0, s_vd, 25.0);
            if ve_v > vs_v {
                let s_fi = format!("{:.0}%", vfi_v);
                c_vfi = inline_slider_row(ui, tr(l, "In"), &mut vfi_v, 0.0..=50.0, s_fi, 15.0);
                let s_fo = format!("{:.0}%", vfo_v);
                c_vfo = inline_slider_row(ui, tr(l, "Out"), &mut vfo_v, 0.0..=50.0, s_fo, 15.0);
                let s_sh = format!("{:.0}%", vsh_v);
                c_vsh = inline_slider_row(ui, tr(l, "Phase"), &mut vsh_v, 0.0..=100.0, s_sh, 0.0);
            }
            ui.columns(3, |cols| {
                if flat_choice_btn(&mut cols[0], tr(l, "Flat"), false, theme_accent()) {
                    pitch_preset = Some("flat");
                }
                if flat_choice_btn(&mut cols[1], tr(l, "Up"), false, theme_accent()) {
                    pitch_preset = Some("up");
                }
                if flat_choice_btn(&mut cols[2], tr(l, "Down"), false, theme_accent()) {
                    pitch_preset = Some("down");
                }
            });

            section_hdr(ui, tr(l, "PITCH"));
            let s_amt = format!("{:.0}%", self.auto_pitch_intensity * 100.0);
            inline_slider_row(ui, tr(l, "Amount"), &mut self.auto_pitch_intensity, 0.3..=1.8, s_amt, 1.0);
            ui.columns(2, |cols| {
                if flat_choice_btn(
                    &mut cols[0],
                    tr(l, "Draw PIT"),
                    self.piano.tool == ToolMode::PitchDraw,
                    ACCENT_AMBER,
                ) {
                    self.piano.tool = ToolMode::PitchDraw;
                    self.status_msg = "Tool: Pitch Draw (L-draw / R-erase)".into();
                }
                if flat_choice_btn(&mut cols[1], tr(l, "Auto"), false, theme_accent()) {
                    self.run_auto_pitch(self.auto_pitch_style);
                }
            });
            ui.columns(2, |cols| {
                if cols[0]
                    .add_enabled_ui(has_sel_pitch_dev, |ui| {
                        ui.add_sized(
                            [ui.available_width(), 22.0],
                            egui::Button::new(RichText::new(tr(l, "Smooth")).size(11.0)).corner_radius(CornerRadius::same(2)),
                        )
                    })
                    .inner
                    .clicked()
                {
                    if let Some((t0, t1)) = sel_range {
                        need_undo = true;
                        self.project.active_track_mut().smooth_pitch_range(t0, t1);
                        self.status_msg = "Smoothed selection PIT".into();
                    }
                }
                if cols[1]
                    .add_enabled_ui(has_sel_pitch_dev, |ui| {
                        ui.add_sized(
                            [ui.available_width(), 22.0],
                            egui::Button::new(RichText::new(tr(l, "Clear")).size(11.0)).corner_radius(CornerRadius::same(2)),
                        )
                    })
                    .inner
                    .clicked()
                {
                    if let Some((t0, t1)) = sel_range {
                        need_undo = true;
                        self.project.active_track_mut().erase_pitch_range(t0, t1);
                        self.status_msg = "Cleared selection PIT".into();
                    }
                }
            });

            if !multi {
                let pt_count = self
                    .project
                    .active_track()
                    .notes
                    .iter()
                    .find(|n| n.id == target_id)
                    .map(|n| n.pitch_points.len())
                    .unwrap_or(0);
                let mut add_pt = false;
                let mut del_pt: Option<usize> = None;
                let mut changed_pt = false;
                let hdr_lbl = format!("{} ({pt_count})", tr(l, "Control Points"));
                egui::CollapsingHeader::new(RichText::new(hdr_lbl).size(10.5).color(theme_text_secondary()))
                    .default_open(false)
                    .show(ui, |ui| {
                        if let Some(note) = self.project.active_track_mut().notes.iter_mut().find(|n| n.id == target_id) {
                            let len = note.pitch_points.len();
                            for (pi, pt) in note.pitch_points.iter_mut().enumerate() {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    if ui.add(egui::DragValue::new(&mut pt.x_ms).range(-400.0..=5000.0).speed(2.0).suffix("ms")).changed() {
                                        changed_pt = true;
                                    }
                                    if ui.add(egui::DragValue::new(&mut pt.y_cents).range(-1200.0..=1200.0).speed(3.0).suffix("c")).changed() {
                                        changed_pt = true;
                                        if pi == 0 && pt.y_cents.abs() > 1.0 {
                                            note.snap_first = false;
                                        }
                                    }
                                    let shape_lbl = match pt.shape.as_str() {
                                        "l" => "Lin",
                                        "i" => "In",
                                        "o" => "Out",
                                        _ => "S",
                                    };
                                    egui::ComboBox::from_id_salt(("pt_shape", pi))
                                        .selected_text(shape_lbl)
                                        .width(42.0)
                                        .show_ui(ui, |ui| {
                                            for (code, lbl) in [("io", "S (io)"), ("i", "In (i)"), ("o", "Out (o)"), ("l", "Lin (l)")] {
                                                if ui.selectable_label(pt.shape == code, lbl).clicked() && pt.shape != code {
                                                    pt.shape = code.into();
                                                    changed_pt = true;
                                                }
                                            }
                                        });
                                    if len > 2 && ui.small_button("×").clicked() {
                                        del_pt = Some(pi);
                                    }
                                });
                            }
                            if ui.small_button(tr(l, "+ Point")).clicked() {
                                add_pt = true;
                            }
                            if changed_pt {
                                note.pitch_points.sort_by(|a, b| a.x_ms.total_cmp(&b.x_ms));
                            }
                        }
                    });
                if changed_pt || add_pt || del_pt.is_some() {
                    need_undo = true;
                }
                if add_pt {
                    if let Some(note) = self.project.active_track_mut().notes.iter_mut().find(|n| n.id == target_id) {
                        let new_pt = if note.pitch_points.len() >= 2 {
                            let a = &note.pitch_points[note.pitch_points.len() - 2];
                            let b = &note.pitch_points[note.pitch_points.len() - 1];
                            PitchPoint { x_ms: 0.5 * (a.x_ms + b.x_ms), y_cents: 0.5 * (a.y_cents + b.y_cents), shape: a.shape.clone() }
                        } else {
                            PitchPoint { x_ms: 60.0, y_cents: 0.0, shape: "io".into() }
                        };
                        note.pitch_points.push(new_pt);
                        note.pitch_points.sort_by(|a, b| a.x_ms.total_cmp(&b.x_ms));
                    }
                }
                if let Some(pi) = del_pt {
                    if let Some(note) = self.project.active_track_mut().notes.iter_mut().find(|n| n.id == target_id) {
                        if note.pitch_points.len() > 2 && pi < note.pitch_points.len() {
                            note.pitch_points.remove(pi);
                        }
                    }
                }
            }

            if c_vs || c_ve || c_vf || c_vd || c_vfi || c_vfo || c_vsh || pitch_preset.is_some() {
                need_undo = true;
                let sel = &self.piano.selected;
                for n in &mut self.project.active_track_mut().notes {
                    if sel.contains(&n.id) {
                        if c_vs { n.vibrato.start_pct = vs_v; }
                        if c_ve { n.vibrato.end_pct = ve_v; }
                        if c_vs || c_ve { n.vibrato.length_pct = (n.vibrato.end_pct - n.vibrato.start_pct).max(0.0); }
                        if c_vf { n.vibrato.frequency_hz = vf_v; n.vibrato.period_ms = 1000.0 / vf_v.max(0.1); }
                        if c_vd { n.vibrato.depth_cents = vd_v; }
                        if c_vfi { n.vibrato.fade_in_pct = vfi_v; }
                        if c_vfo { n.vibrato.fade_out_pct = vfo_v; }
                        if c_vsh { n.vibrato.shift_pct = vsh_v; }
                        match pitch_preset {
                            Some("flat") => n.pitch_points = Note::default_pitch_points(),
                            Some("up") => {
                                n.pitch_points = vec![
                                    PitchPoint { x_ms: -45.0, y_cents: -120.0, shape: "io".into() },
                                    PitchPoint { x_ms: 55.0, y_cents: 0.0, shape: "io".into() },
                                ];
                            }
                            Some("down") => {
                                n.pitch_points = vec![
                                    PitchPoint { x_ms: -45.0, y_cents: 120.0, shape: "io".into() },
                                    PitchPoint { x_ms: 55.0, y_cents: 0.0, shape: "io".into() },
                                ];
                            }
                            _ => {}
                        }
                    }

                }
            }
        }

        if need_undo {
            self.undo_stack.push(undo_snap);
            if self.undo_stack.len() > 60 {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
        }
        if let Some(m) = preview_midi {
            self.audio.preview_pitch(m, self.master_volume);
        }
    }

    fn project_is_dirty(&self) -> bool {
        self.saved_project.as_ref().is_none_or(|saved| saved != &self.project)
    }

    fn push_live_mix_params(&self) {
        let any_solo = self.project.tracks.iter().any(|track| track.solo)
            || self.project.audio_tracks.iter().any(|track| track.solo);
        for (index, track) in self.project.tracks.iter().enumerate() {
            let audible = if any_solo { track.solo } else { !track.mute };
            let gain = if audible { 10.0f32.powf(track.volume_db / 20.0) } else { 0.0 };
            self.audio.set_track_mix(index as u64, gain, track.pan);
        }
        for track in &self.project.audio_tracks {
            let audible = if any_solo { track.solo } else { !track.mute };
            let gain = if audible { 10.0f32.powf(track.volume_db / 20.0) } else { 0.0 };
            self.audio.set_track_mix(AUDIO_TRACK_KEY_BIT | track.id, gain, track.pan);
        }
    }

    fn save_project_to(&mut self, path: PathBuf) -> bool {
        let mut target = path;
        if target.extension().and_then(|e| e.to_str()).is_none_or(|e| !e.eq_ignore_ascii_case("e2s")) {
            target.set_extension("e2s");
        }
        match self.project.save_e2s(&target) {
            Ok(()) => {
                self.project_path = Some(target.clone());
                self.saved_project = Some(self.project.clone());
                self.status_msg = format!("Saved project: {}", target.display());
                true
            }
            Err(error) => {
                self.status_msg = error;
                false
            }
        }
    }

    fn save_project(&mut self) -> bool {
        if let Some(path) = self.project_path.clone() {
            return self.save_project_to(path);
        }
        self.save_project_as()
    }

    fn save_project_as(&mut self) -> bool {
        let default_name = format!("{}.e2s", self.project.name);
        rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter("Easy2Sound multi-track project", &["e2s"])
            .save_file()
            .is_some_and(|path| self.save_project_to(path))
    }

    fn show_app_update_prompt(&mut self, ctx: &egui::Context) {
        let Some(release) = self.app_update.clone() else { return; };
        let mut open = true;
        let mut dismiss = false;
        let mut start = false;
        egui::Window::new("Easy2Sound Studio 更新").collapsible(false).resizable(false)
            .open(&mut open).show(ctx, |ui| {
                ui.label(format!("发现 Studio 新版本 {}。", release.version));
                ui.label("选择下载来源。下载完成后会启动安装程序并关闭 Studio。");
                for (idx, label) in ["GitHub 原站", "fastgit.cc", "gh.dpic.top"].iter().enumerate() {
                    ui.radio_value(&mut self.app_update_source, idx, *label);
                }
                ui.checkbox(&mut self.skip_app_updates, "不再提醒应用更新");
                if self.project_is_dirty() {
                    ui.colored_label(Color32::YELLOW, "当前工程尚未保存。请先保存工程，再开始更新。");
                }
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.project_is_dirty() && self.app_update_download_rx.is_none(), egui::Button::new("下载并安装")).clicked() { start = true; }
                    if ui.button("稍后").clicked() { dismiss = true; }
                });
            });
        if !open || dismiss { self.app_update = None; self.save_ui_prefs(); }
        if start {
            self.save_ui_prefs();
            let mirror = ["GitHub", "fastgit.cc", "gh.dpic.top"][self.app_update_source].to_owned();
            let (tx, rx) = mpsc::channel();
            self.app_update_download_rx = Some(rx);
            self.status_msg = format!("正在从 {mirror} 下载 Studio 安装程序…");
            let ctx = ctx.clone();
            std::thread::spawn(move || { let _ = tx.send(update::download_and_launch(&release, &mirror)); ctx.request_repaint(); });
        }
    }

    fn show_exit_prompt(&mut self, ctx: &egui::Context) {
        if !self.show_exit_prompt {
            return;
        }
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            self.show_exit_prompt = false;
            return;
        }
        let l = self.lang;
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("exit_prompt_scrim"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, _) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(rect, 0.0, Color32::from_black_alpha(110));
            });

        let proj_name = self
            .project_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.project.name.clone());

        let mut action: Option<&'static str> = if ctx.input(|i| i.key_pressed(Key::Enter)) {
            Some("save")
        } else {
            None
        };
        let card_w = 356.0_f32.min((screen.width() - 32.0).max(260.0));
        egui::Window::new("exit_prompt_modal")
            .order(egui::Order::Foreground)
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(card_w, 0.0))
            .frame(
                egui::Frame::new()
                    .fill(theme_bg_panel())
                    .stroke(Stroke::new(1.0_f32, theme_border_strong()))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::ZERO)
                    .shadow(egui::Shadow {
                        offset: [0, 4],
                        blur: 14,
                        spread: 0,
                        color: Color32::from_black_alpha(85),
                    }),
            )
            .show(ctx, |ui| {
                ui.set_width(card_w);
                ui.spacing_mut().item_spacing = Vec2::ZERO;

                egui::Frame::new()
                    .inner_margin(Margin::symmetric(18, 16))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(tr(
                                l,
                                "Save changes before closing?",
                            ))
                            .strong()
                            .size(14.0)
                            .color(theme_text_primary()),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(proj_name)
                                .size(11.5)
                                .color(theme_text_secondary()),
                        );
                    });

                let (div_r, _) = ui.allocate_exact_size(Vec2::new(card_w, 1.0), Sense::hover());
                ui.painter().rect_filled(div_r, 0.0, theme_border());

                egui::Frame::new()
                    .fill(theme_bg_subbar())
                    .corner_radius(CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: 4,
                        se: 4,
                    })
                    .inner_margin(Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            let save_btn = egui::Button::new(
                                RichText::new(tr(l, "Save"))
                                    .size(11.5)
                                    .color(Color32::WHITE),
                            )
                            .fill(theme_accent())
                            .stroke(Stroke::new(1.0_f32, theme_accent()))
                            .corner_radius(CornerRadius::same(3))
                            .min_size(Vec2::new(68.0, 26.0));
                            if ui.add(save_btn).clicked() {
                                action = Some("save");
                            }

                            let discard_btn = egui::Button::new(
                                RichText::new(tr(l, "Don't Save"))
                                    .size(11.5)
                                    .color(theme_text_primary()),
                            )
                            .fill(theme_bg_ctrl())
                            .stroke(Stroke::new(1.0_f32, theme_border_strong()))
                            .corner_radius(CornerRadius::same(3))
                            .min_size(Vec2::new(72.0, 26.0));
                            if ui.add(discard_btn).clicked() {
                                action = Some("discard");
                            }

                            let cancel_btn = egui::Button::new(
                                RichText::new(tr(l, "Cancel"))
                                    .size(11.5)
                                    .color(theme_text_secondary()),
                            )
                            .fill(theme_bg_ctrl())
                            .stroke(Stroke::new(1.0_f32, theme_border()))
                            .corner_radius(CornerRadius::same(3))
                            .min_size(Vec2::new(64.0, 26.0));
                            if ui.add(cancel_btn).clicked() {
                                action = Some("cancel");
                            }
                        });
                    });
            });

        match action {
            Some("save") => {
                if self.save_project() {
                    self.show_exit_prompt = false;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
            Some("discard") => {
                self.show_exit_prompt = false;
                self.allow_close_without_save = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Some("cancel") => {
                self.show_exit_prompt = false;
            }
            _ => {}
        }
    }

    fn show_voices_tab(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        let ctx = ui.ctx().clone();
        let active_track_name = self.project.active_track().name.clone();
        let active_singer = self.project.active_track().singer_name.clone();
        let active_is_ai = self.acoustic_models.iter().any(|(n, _)| n == &active_singer);

        ui.label(
            RichText::new(format!("{}: {active_track_name}", tr(l, "Track")))
                .size(10.0)
                .color(theme_text_muted()),
        );

        let mut queue_paths: Vec<PathBuf> = Vec::new();
        let mut picked_ai: Option<(String, PathBuf)> = None;
        let mut picked_utau: Option<usize> = None;

        // ── AI Acoustic Models ──
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr(l, "AI MODELS")).strong().size(10.0).color(theme_accent()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(tr(l, "Folder...")).clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Model".into());
                        self.acoustic_model_dir = Some(p.clone());
                        if !self.acoustic_models.iter().any(|(_, existing)| existing == &p) {
                            self.acoustic_models.push((name, p));
                        }
                        self.save_ui_prefs();
                    }
                }
            });
        });
        ui.painter().line_segment(
            [
                Pos2::new(ui.cursor().left(), ui.cursor().top()),
                Pos2::new(ui.cursor().left() + ui.available_width(), ui.cursor().top()),
            ],
            Stroke::new(1.0_f32, theme_border()),
        );
        ui.add_space(4.0);

        if self.acoustic_models.is_empty() {
            ui.label(
                RichText::new(tr(l, "No AI models detected."))
                    .size(10.0)
                    .color(theme_text_muted()),
            );
        } else {
            for (name, path) in &self.acoustic_models {
                let avatar_path = find_model_avatar(path);
                if let Some(ap) = &avatar_path {
                    if !self.avatar_textures.contains_key(ap)
                        && !self.avatar_loading.contains(ap)
                        && !self.avatar_failed.contains(ap)
                    {
                        queue_paths.push(ap.clone());
                    }
                }
                let tex = avatar_path.as_ref().and_then(|ap| self.avatar_textures.get(ap));
                let selected = active_singer == *name;
                if voice_avatar_row(ui, name, "AI", theme_accent(), tex, selected).clicked() {
                    picked_ai = Some((name.clone(), path.clone()));
                }
            }
        }

        ui.add_space(8.0);

        // ── UTAU Voicebanks ──
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr(l, "UTAU VOICEBANKS")).strong().size(10.0).color(ACCENT_AMBER));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("↻").on_hover_text(tr(l, "Rescan voicebanks")).clicked() {
                    self.rescan_voicebanks();
                }
                if ui.small_button(tr(l, "+ Dir")).clicked() {
                    self.pick_voicebank_dir();
                }
            });
        });
        ui.painter().line_segment(
            [
                Pos2::new(ui.cursor().left(), ui.cursor().top()),
                Pos2::new(ui.cursor().left() + ui.available_width(), ui.cursor().top()),
            ],
            Stroke::new(1.0_f32, theme_border()),
        );
        ui.add_space(4.0);

        if self.voicebanks.is_empty() {
            ui.label(
                RichText::new(tr(l, "No UTAU voicebanks found."))
                    .size(10.0)
                    .color(theme_text_muted()),
            );
        } else {
            for (idx, vb) in self.voicebanks.iter().enumerate() {
                if let Some(ap) = &vb.avatar_path {
                    if !self.avatar_textures.contains_key(ap)
                        && !self.avatar_loading.contains(ap)
                        && !self.avatar_failed.contains(ap)
                    {
                        queue_paths.push(ap.clone());
                    }
                }
                let tex = vb.avatar_path.as_ref().and_then(|ap| self.avatar_textures.get(ap));
                let selected = !active_is_ai && active_singer == vb.name;
                let rgb = track_accent_color(idx);
                let fallback_col = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                if voice_avatar_row(ui, &vb.name, "UTAU", fallback_col, tex, selected)
                    .on_hover_text(vb.root_dir.display().to_string())
                    .clicked()
                {
                    picked_utau = Some(idx);
                }
            }
        }

        for p in queue_paths {
            self.queue_avatar_decode(&p, &ctx);
        }
        if let Some((name, path)) = picked_ai {
            self.select_ai_model_for_active_track(name, path);
        }
        if let Some(idx) = picked_utau {
            self.select_utau_vb_for_active_track(idx);
        }
        self.show_utau_color_combo(ui, "voices_utau_color");
        self.show_track_flags_row(ui);
    }

    fn show_track_flags_row(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        let mut flags_buf = self.project.active_track().flags.clone();
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr(l, "Flags")).size(10.5).color(theme_text_secondary()))
                .on_hover_text("e.g. g-5 Hb120 Ht20 B0");
            if ui
                .add(egui::TextEdit::singleline(&mut flags_buf).desired_width(ui.available_width() - 4.0).hint_text("g0 Hb100 Ht0"))
                .on_hover_text(tr(l, "Default flags merged with every note in this track"))
                .changed()
            {
                changed = true;
            }
        });
        if changed {
            self.push_undo();
            self.project.active_track_mut().flags = flags_buf;
        }
    }

    fn show_utau_color_combo(&mut self, ui: &mut egui::Ui, id_salt: &str) {
        let l = self.lang;
        let Some(vb) = self.get_loaded_vb_for_track(self.project.active_track) else {
            return;
        };
        if vb.color_options.len() <= 1 {
            return;
        }
        ui.add_space(6.0);
        let cur_spec = self.project.active_track().color_override.clone();
        let (cur_p, cur_s) = split_color_spec(&cur_spec);
        let cur_label = vb
            .color_options
            .iter()
            .find(|c| c.prefix == cur_p && c.suffix == cur_s)
            .map(|c| c.label.clone())
            .unwrap_or_else(|| vb.color_options[0].label.clone());
        let mut next_spec: Option<String> = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr(l, "Color")).size(10.5).color(theme_text_secondary()));
            egui::ComboBox::from_id_salt(id_salt)
                .selected_text(RichText::new(cur_label).size(10.5))
                .width(170.0)
                .show_ui(ui, |ui| {
                    for c in &vb.color_options {
                        let spec = if c.prefix.is_empty() && c.suffix.is_empty() {
                            String::new()
                        } else {
                            format!("{}\t{}", c.prefix, c.suffix)
                        };
                        let sel = c.prefix == cur_p && c.suffix == cur_s;
                        if ui.selectable_label(sel, &c.label).clicked() && !sel {
                            next_spec = Some(spec);
                        }
                    }
                });
        });
        if let Some(spec) = next_spec {
            self.push_undo();
            self.project.active_track_mut().color_override = spec;
        }
    }

    fn show_sys_tab(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        if ui.button(tr(l, "Download vocoder model...")).clicked() {
            self.vocoder_offer = false;
            self.vocoder_manual_open = true;
            if self.vocoder_versions.is_empty() && self.vocoder_versions_rx.is_none() {
                self.fetch_vocoder_versions(ui.ctx());
            }
        }
        section_hdr(ui, tr(l, "ENGINE"));
        if let Some(eng) = &self.engine {
            ui.label(RichText::new(format!("Backend: {}", eng.provider_name)).size(11.0).color(theme_text_primary()));
            ui.label(
                RichText::new(format!("HN-SEP: {}", if eng.hnsep_loaded { "OK" } else { "Missing" }))
                    .size(11.0)
                    .color(if eng.hnsep_loaded { ACCENT_SAGE } else { ACCENT_AMBER }),
            );
            ui.label(RichText::new(format!("{}", eng.config_path().display())).size(9.5).color(theme_text_muted()));
        } else if let Some(err) = &self.engine_error {
            ui.colored_label(ACCENT_RED, format!("Error: {err}"));
        } else {
            ui.label(RichText::new("Initializing ONNX / DirectML...").size(11.0).color(theme_text_secondary()));
        }
        section_hdr(ui, tr(l, "ACOUSTIC MODEL (AI)"));
        let model_label = self.acoustic_model_dir.as_ref().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "No model selected".into());
        ui.label(RichText::new(format!("Model: {model_label}")).size(10.0).color(theme_text_secondary()));
        let mut model_changed = false;
        egui::ComboBox::from_id_salt("acoustic_model_choice")
            .selected_text(self.acoustic_model_dir.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Select detected model".into()))
            .show_ui(ui, |ui| {
                for (name, path) in &self.acoustic_models {
                    if ui.selectable_label(self.acoustic_model_dir.as_ref() == Some(path), name).clicked() {
                        self.acoustic_model_dir = Some(path.clone());
                        model_changed = true;
                    }
                }
                if self.acoustic_models.is_empty() {
                    ui.label("No models detected. Choose a model folder below.");
                }
            });
        if model_changed { self.save_ui_prefs(); }
        if ui.small_button("Choose model folder...").clicked() {
            if let Some(p) = rfd::FileDialog::new().pick_folder() { self.acoustic_model_dir = Some(p); self.save_ui_prefs(); }
        }

        section_hdr(ui, tr(l, "UTAU VOICEBANK"));
        let active_singer = self.project.active_track().singer_name.clone();
        let active_is_ai = self.acoustic_models.iter().any(|(n, _)| n == &active_singer);
        let utau_selected_text = if !active_is_ai && !active_singer.is_empty() {
            active_singer.clone()
        } else {
            tr(l, "Select UTAU voicebank").to_string()
        };
        let mut picked_utau: Option<usize> = None;
        egui::ComboBox::from_id_salt("utau_vb_choice")
            .selected_text(utau_selected_text)
            .show_ui(ui, |ui| {
                if self.voicebanks.is_empty() {
                    ui.label(tr(l, "No UTAU voicebanks found."));
                } else {
                    for (idx, vb) in self.voicebanks.iter().enumerate() {
                        let sel = !active_is_ai && active_singer == vb.name;
                        if ui.selectable_label(sel, &vb.name).clicked() {
                            picked_utau = Some(idx);
                        }
                    }
                }
            });
        if let Some(idx) = picked_utau {
            self.select_utau_vb_for_active_track(idx);
        }
        ui.horizontal(|ui| {
            if ui.small_button(tr(l, "Add VB Dir...")).clicked() {
                self.pick_voicebank_dir();
            }
            if ui.small_button(tr(l, "Rescan")).clicked() {
                self.rescan_voicebanks();
            }
        });
        self.show_utau_color_combo(ui, "sys_utau_color");
        self.show_track_flags_row(ui);
        let vocoder_label = self.vocoder_path.as_ref().and_then(|p| p.parent()).and_then(|p| p.file_name()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "No vocoder selected".into());
        ui.label(RichText::new(format!("Vocoder: {vocoder_label}")).size(10.0).color(theme_text_secondary()));
        if let Some(path) = &self.vocoder_path {
            ui.label(RichText::new(path.display().to_string()).size(9.0).color(theme_text_muted()));
        }
        if ui.small_button("Choose vocoder ONNX...").clicked() {
            if let Some(p) = rfd::FileDialog::new().add_filter("ONNX model", &["onnx"]).pick_file() {
                self.vocoder_path = Some(p);
                self.save_ui_prefs();
                self.reload_engine(ui.ctx());
            }
        }
        let phonemer_label = self.phonemer_path.as_ref().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "None (use existing phonemes)".into());
        ui.label(RichText::new(format!("Phonemer: {phonemer_label}")).size(10.0).color(theme_text_secondary()));
        let phonemer_options = discover_phonemers();
        let mut phonemer_changed = false;
        egui::ComboBox::from_id_salt("phonemer_choice")
            .selected_text(self.phonemer_path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "None".into()))
            .show_ui(ui, |ui| {
                if ui.selectable_label(self.phonemer_path.is_none(), "None (use existing phonemes)").clicked() {
                    self.phonemer_path = None;
                    phonemer_changed = true;
                }
                for p in &phonemer_options {
                    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    if ui.selectable_label(self.phonemer_path.as_ref() == Some(p), &name).clicked() {
                        self.phonemer_path = Some(p.clone());
                        phonemer_changed = true;
                    }
                }
            });
        if phonemer_changed { self.save_ui_prefs(); }
        ui.horizontal(|ui| {
            if ui.small_button("Choose phonemer...").clicked() {
                let dialog = rfd::FileDialog::new();
                let dialog = if cfg!(windows) { dialog.add_filter("Phonemer", &["exe"]) } else { dialog };
                if let Some(p) = dialog.pick_file() {
                    self.phonemer_path = Some(p);
                    self.save_ui_prefs();
                }
            }
            if self.phonemer_path.is_some() && ui.small_button("Clear").clicked() {
                self.phonemer_path = None;
                self.save_ui_prefs();
            }
        });
        if ui.add_enabled(!self.neural_rendering, egui::Button::new("Render .e2s / .mue2s with acoustic model...")).clicked() {
            if let Some(input) = rfd::FileDialog::new().add_filter("Easy2Sound score", &["e2s", "mue2s"]).pick_file() {
                let output = rfd::FileDialog::new().set_file_name(format!("{}.wav", input.file_stem().unwrap_or_default().to_string_lossy())).add_filter("WAV", &["wav"]).save_file();
                if let Some(output) = output { self.start_neural_render(input, output, ui.ctx()); }
            }
        }
        if self.neural_rendering { ui.label(RichText::new("Neural acoustic render running...").size(10.0).color(ACCENT_AMBER)); }
        if self.neural_track_rendering {
            let (done, total) = self.neural_track_progress;
            let label = if self.neural_track_auto_play {
                format!("AI playback · rendering phrase {}/{}", done.saturating_add(1).min(total.max(1)), total)
            } else {
                format!("AI full-track export · rendering phrase {}/{}", done, total)
            };
            ui.label(RichText::new(label).size(10.0).color(ACCENT_AMBER));
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{}: {}", tr(l, "RAM Cache"), self.cache_size)).monospace().size(10.5).color(theme_text_secondary()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(tr(l, "Clear")).clicked() {
                    if let Some(s) = &self.synth {
                        s.clear_cache();
                    }
                }
            });
        });

        section_hdr(ui, tr(l, "BRIDGE"));
        let running = self.http_bridge.is_some();
        if ui
            .add_enabled(
                self.engine.is_some(),
                egui::Button::new(RichText::new(if running { "Stop :8572" } else { "Start :8572" }).size(11.0))
                    .corner_radius(CornerRadius::same(2)),
            )
            .clicked()
        {
            self.toggle_http_bridge();
        }
        ui.label(RichText::new(&self.bridge_msg).size(10.0).color(theme_text_muted()));
        if ui
            .add(egui::Button::new(RichText::new(tr(l, "Clean OU Cache")).size(11.0)).corner_radius(CornerRadius::same(2)))
            .clicked()
        {
            self.clear_openutau_cache();
        }

        section_hdr(ui, tr(l, "PORTRAIT"));
        if ui.checkbox(&mut self.show_portrait, tr(l, "Show in Piano Roll")).changed() {
            self.save_ui_prefs();
        }
        let cur_name = self
            .custom_portrait_path
            .as_ref()
            .or(self.portrait_loaded_path.as_ref())
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| tr(l, "None").into());
        ui.label(RichText::new(cur_name).size(10.0).color(theme_text_muted()));
        ui.horizontal(|ui| {
            if ui.small_button(tr(l, "Choose...")).clicked() {
                self.pick_custom_portrait();
            }
            if self.custom_portrait_path.is_some()
                && ui.small_button(tr(l, "Auto")).clicked()
            {
                self.custom_portrait_path = None;
                self.portrait_loaded_path = None;
                self.save_ui_prefs();
            }
        });
        let mut op_pct = self.portrait_opacity * 100.0;
        if ui
            .add(
                egui::Slider::new(&mut op_pct, 5.0..=85.0)
                    .text(tr(l, "Opacity"))
                    .suffix("%")
                    .fixed_decimals(0),
            )
            .changed()
        {
            self.portrait_opacity = op_pct / 100.0;
            self.save_ui_prefs();
        }
        let mut sc_pct = self.portrait_scale * 100.0;
        if ui
            .add(
                egui::Slider::new(&mut sc_pct, 40.0..=150.0)
                    .text(tr(l, "Scale"))
                    .suffix("%")
                    .fixed_decimals(0),
            )
            .changed()
        {
            self.portrait_scale = sc_pct / 100.0;
            self.save_ui_prefs();
        }

        section_hdr(ui, tr(l, "LOG"));
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr(l, "Recent")).size(10.0).color(theme_text_muted()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(tr(l, "Clear")).clicked() {
                    engine_log::clear_logs();
                }
            });
        });
        let logs = engine_log::recent_logs();
        ScrollArea::vertical()
            .id_salt("engine_log_scroll")
            .max_height(260.0)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in logs.iter().rev().take(80).rev() {
                    let col = if line.contains("ERROR") {
                        ACCENT_RED
                    } else if line.contains("WARN") {
                        ACCENT_AMBER
                    } else {
                        theme_text_secondary()
                    };
                    ui.colored_label(col, RichText::new(line).monospace().size(9.5));
                }
            });
    }

    fn show_bottom_strip(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("bottom_strip")
            .exact_height(22.0)
            .frame(
                egui::Frame::new()
                    .fill(theme_bg_panel())
                    .inner_margin(Margin::symmetric(10, 2))
                    .stroke(Stroke::new(1.0_f32, theme_border())),
            )
            .show(ctx, |ui| {
                // Subtle 2px chunk status bar along top edge when chunks exist
                if !self.chunk_states.is_empty() {
                    let top_r = ui.max_rect();
                    let n_c = self.chunk_states.len();
                    let seg_w = top_r.width() / n_c as f32;
                    for (ci, &st) in self.chunk_states.iter().enumerate() {
                        let x0 = top_r.left() + ci as f32 * seg_w;
                        let x1 = (x0 + seg_w - 1.0).max(x0 + 1.5);
                        let col = match st {
                            2 => ACCENT_SAGE,
                            1 => ACCENT_AMBER,
                            _ => Color32::from_rgb(46, 49, 55),
                        };
                        ui.painter().rect_filled(
                            Rect::from_min_max(Pos2::new(x0, top_r.top() - 2.0), Pos2::new(x1, top_r.top())),
                            0.0,
                            col,
                        );
                    }
                }
                ui.horizontal_centered(|ui| {
                    if self.rendering {
                        let frac = if self.render_total > 0 {
                            self.render_done as f32 / self.render_total as f32
                        } else {
                            0.0
                        };
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .desired_width(110.0)
                                .corner_radius(CornerRadius::same(2))
                                .text(format!("{}/{}", self.render_done, self.render_total)),
                        );
                    }
                    ui.label(RichText::new(&self.status_msg).monospace().size(10.0).color(theme_text_secondary()));
                    if !self.last_render_stats.is_empty() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(&self.last_render_stats)
                                    .monospace()
                                    .size(10.0)
                                    .color(theme_text_muted()),
                            );
                        });
                    }
                });
            });
    }
}

impl eframe::App for StudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_async(ctx);
        self.sync_audio_tracks(ctx);

        if ctx.input(|i| i.viewport().close_requested()) {
            if self.project_is_dirty() && !self.allow_close_without_save {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.show_exit_prompt = true;
            }
        }

        // Window drag-and-drop: E2S/MUE2S/MIDI scores, audio BGM, portraits
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            if let Some(path) = file.path {
                if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("zip") || ext.eq_ignore_ascii_case("uar")) {
                    self.archive_voicebank_name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                    self.archive_avatar.clear();
                    self.archive_portrait.clear();
                    self.archive_images = install::archive_images(&path, self.archive_name_encoding);
                    self.voicebank_archive = Some(path);
                } else {
                    self.open_or_import_path(&path, ctx);
                }
            }
        }
        let hovering_file = ctx.input(|i| !i.raw.hovered_files.is_empty());

        if !ctx.wants_keyboard_input() && !self.piano.is_editing_lyric() {
            if ctx.input(|i| i.key_pressed(Key::Space)) {
                if self.audio.is_playing() || self.neural_track_rendering {
                    self.stream_job_id = None;
                    if let Some(cancel) = &self.neural_track_cancel { cancel.store(true, Ordering::Relaxed); }
                    self.neural_track_rendering = false;
                    self.neural_track_rx = None;
                    self.neural_track_cancel = None;
                    self.audio.stop();
                } else {
                    self.trigger_render(false, true, None, ctx);
                }
            }
            if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(Key::Z)) {
                self.undo();
            }
            if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(Key::Y)) {
                self.redo();
            }
            if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(Key::A)) {
                self.piano.selected = self.project.active_track().notes.iter()
                    .filter(|note| !is_sil_note(note))
                    .map(|note| note.id)
                    .collect();
            }
            if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(Key::S)) {
                self.save_project();
            }
            if !ctx.input(|i| i.modifiers.ctrl)
                && !self.piano.is_editing_lyric()
                && ctx.input(|i| i.key_pressed(Key::F))
            {
                self.cycle_follow_mode();
            }
        }

        self.show_menu_bar(ctx);
        self.show_transport_strip(ctx);
        self.show_bottom_strip(ctx);
        self.show_inspector_panel(ctx);

        let active_idx = self.project.active_track;
        let rgb = track_accent_color(self.project.active_track().color_idx);
        let active_track_color = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);

        let ghost_notes: Vec<(i64, i64, i32, Color32)> = self
            .project
            .tracks
            .iter()
            .enumerate()
            .filter(|(i, t)| *i != active_idx && !t.mute)
            .flat_map(|(_, t)| {
                let grgb = track_accent_color(t.color_idx);
                let gcol = Color32::from_rgb(grgb[0], grgb[1], grgb[2]);
                t.notes.iter().filter(|n| !is_sil_note(n)).map(move |n| (n.pos_tick, n.dur_tick, n.tone, gcol))
            })
            .collect();

        let active_vb = self.get_loaded_vb_for_track(active_idx);
        let active_ai_dir = self.acoustic_models.iter()
            .find(|(name, _)| name == &self.project.active_track().singer_name)
            .map(|(_, path)| path.clone());
        self.sync_portrait(ctx, active_vb.as_ref(), active_ai_dir.as_deref());
        let (cp, cs) = split_color_spec(&self.project.active_track().color_override);
        let resolved_aliases: HashMap<u64, (String, bool)> = if let Some(vb) = &active_vb {
            resolve_track_notes(
                &self.project.active_track().notes,
                vb,
                self.project.bpm,
                self.project.resolution,
                cp,
                cs,
            )
            .into_iter()
            .map(|r| (r.note_id, r.alias, r.oto.is_some() || r.is_rest))
            .into_iter()
            .map(|(id, alias, matched)| (id, (alias, matched)))
            .collect()
        } else {
            HashMap::new()
        };

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme_bg_root()))
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::ZERO;
                let total_h = ui.available_height();
                let toolbar_h = 36.0_f32;
                let arr_split_h = if self.show_arrangement { 4.0_f32 } else { 0.0_f32 };
                let arr_h = if self.show_arrangement {
                    self.arrangement.height.clamp(84.0, (total_h * 0.34).max(110.0))
                } else {
                    0.0
                };
                let lane_split_h = if self.show_param_lane { 4.0_f32 } else { 0.0_f32 };
                let lane_h = if self.show_param_lane {
                    self.param_lane.height.clamp(110.0, (total_h * 0.36).max(120.0))
                } else {
                    0.0
                };
                let piano_h = (total_h - arr_h - arr_split_h - toolbar_h - lane_split_h - lane_h).max(160.0);

                // 1. Arrangement
                if self.show_arrangement {
                    let undo_snap = self.project.clone();
                    let bpb_f = self.project.beats_per_bar.max(1) as f32;
                    let piano_bar_px = (self.piano.px_per_beat * bpb_f).max(1.0);
                    let piano_view_bars = (
                        self.piano.scroll_x / piano_bar_px,
                        (self.piano.scroll_x + self.piano.last_canvas_w) / piano_bar_px,
                    );
                    let l = self.lang;
                    let arr_out = ui
                        .allocate_ui(Vec2::new(ui.available_width(), arr_h), |ui| {
                            self.arrangement.show(
                                ui,
                                &mut self.project,
                                &self.acoustic_models,
                                &self.voicebanks,
                                &self.phonemers,
                                &self.loaded_audio,
                                self.playhead_ms,
                                &self.chunk_states,
                                self.chunk_ms,
                                self.last_pcm_start_ms,
                                piano_view_bars,
                                l,
                            )
                        })
                        .inner;
                    if arr_out.push_undo {
                        self.undo_stack.push(undo_snap);
                        if self.undo_stack.len() > 60 {
                            self.undo_stack.remove(0);
                        }
                        self.redo_stack.clear();
                    }
                    if arr_out.request_import_audio {
                        self.import_audio_dialog(ctx);
                    }
                    if let Some(model_path) = arr_out.select_acoustic_model {
                        self.acoustic_model_dir = Some(model_path);
                        self.save_ui_prefs();
                    }
                    if let Some(vb_idx) = arr_out.select_utau_vb {
                        let _ = self.ensure_vb_loaded(vb_idx);
                        self.portrait_loaded_path = None;
                    }
                    if arr_out.changed_active_track {
                        self.piano.selected.clear();
                        let new_idx = self.project.active_track;
                        let _ = self.ensure_track_vb(new_idx);
                    }
                    if let Some(ms) = arr_out.scrub_ms {
                        self.playhead_ms = ms;
                        self.follow_paused_by_user = false;
                        self.apply_playhead_follow();
                    }
                    if arr_out.user_scrolled_h && self.audio.is_playing() {
                        self.follow_paused_by_user = true;
                    }

                    let (sr, sresp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), arr_split_h), Sense::drag());
                    let sc = if sresp.hovered() || sresp.dragged() { theme_accent() } else { theme_border() };
                    ui.painter().rect_filled(sr, 0.0, theme_bg_panel());
                    ui.painter().line_segment(
                        [Pos2::new(sr.left(), sr.center().y), Pos2::new(sr.right(), sr.center().y)],
                        Stroke::new(if sresp.hovered() || sresp.dragged() { 2.0_f32 } else { 1.0_f32 }, sc),
                    );
                    if sresp.hovered() || sresp.dragged() {
                        ctx.set_cursor_icon(CursorIcon::ResizeVertical);
                    }
                    if sresp.dragged() {
                        let dy = ui.input(|i| i.pointer.delta().y);
                        self.arrangement.height = (self.arrangement.height + dy).clamp(84.0, 340.0);
                    }
                }

                // 2. Full-width Piano Roll Toolbar (36px, flat matte, enlarged icon tools + zoom slider)
                let l = self.lang;
                let tb_frame = egui::Frame::new()
                    .fill(theme_bg_subbar())
                    .inner_margin(Margin::symmetric(8, 3))
                    .stroke(Stroke::new(1.0_f32, theme_border()));
                ui.allocate_ui(Vec2::new(ui.available_width(), toolbar_h), |ui| {
                    tb_frame.show(ui, |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
                        ui.spacing_mut().button_padding = Vec2::new(6.0, 2.0);
                        ui.horizontal_centered(|ui| {
                            if tool_icon_btn(ui, ToolMode::Select, self.piano.tool == ToolMode::Select)
                                .on_hover_text(tr(l, "Select / Move / Resize (1 / V)"))
                                .clicked()
                            {
                                self.piano.tool = ToolMode::Select;
                            }
                            if tool_icon_btn(ui, ToolMode::Pencil, self.piano.tool == ToolMode::Pencil)
                                .on_hover_text(tr(l, "Draw Note (2 / B)"))
                                .clicked()
                            {
                                self.piano.tool = ToolMode::Pencil;
                            }
                            let pitch_active = self.piano.tool == ToolMode::PitchDraw;
                            if tool_icon_btn(ui, ToolMode::PitchDraw, pitch_active)
                                .on_hover_text(tr(l, "Pitch Draw (3 / P) · R-erase"))
                                .clicked()
                            {
                                self.piano.tool = ToolMode::PitchDraw;
                            }
                            if tool_icon_btn(ui, ToolMode::Split, self.piano.tool == ToolMode::Split)
                                .on_hover_text(tr(l, "Split notes"))
                                .clicked()
                            {
                                self.piano.tool = ToolMode::Split;
                            }

                            ui.separator();
                            let split_active = self.arrangement.tool == ArrTool::Split;
                            if arr_split_icon_btn(ui, split_active)
                                .on_hover_text(tr(l, "Split arrangement clips"))
                                .clicked()
                            {
                                self.arrangement.tool = if split_active { ArrTool::Select } else { ArrTool::Split };
                            }
                            ui.separator();
                            let snap_is_on = self.piano.snap_enabled && self.piano.snap_div > 0;
                            if magnet_icon_btn(ui, snap_is_on)
                                .on_hover_text(tr(l, "Magnetic snap to notes & grid (Alt to bypass)"))
                                .clicked()
                            {
                                if snap_is_on {
                                    self.piano.snap_enabled = false;
                                } else {
                                    if self.piano.snap_div <= 0 {
                                        self.piano.snap_div = 2;
                                    }
                                    self.piano.snap_enabled = true;
                                }
                            }
                            let snap_label = if !snap_is_on {
                                tr(l, "Off")
                            } else {
                                match self.piano.snap_div {
                                    1 => "1/4",
                                    2 => "1/8",
                                    4 => "1/16",
                                    8 => "1/32",
                                    16 => "1/64",
                                    32 => "1/128",
                                    _ => "1/8",
                                }
                            };
                            egui::ComboBox::from_id_salt("snap_combo")
                                .selected_text(snap_label)
                                .width(56.0)
                                .show_ui(ui, |ui| {
                                    for (div, txt) in [
                                        (1, "1/4"),
                                        (2, "1/8"),
                                        (4, "1/16"),
                                        (8, "1/32"),
                                        (16, "1/64"),
                                        (32, "1/128"),
                                    ] {
                                        let selected = snap_is_on && self.piano.snap_div == div;
                                        if ui.selectable_label(selected, txt).clicked() {
                                            self.piano.snap_div = div;
                                            self.piano.snap_enabled = true;
                                        }
                                    }
                                    ui.separator();
                                    if ui
                                        .selectable_label(!snap_is_on, tr(l, "Off"))
                                        .clicked()
                                    {
                                        self.piano.snap_enabled = false;
                                    }
                                });
                            ui.separator();
                            if wave_icon_btn(ui, self.piano.show_wave_overlay)
                                .on_hover_text(tr(l, "Toggle waveform overlay"))
                                .clicked()
                            {
                                self.piano.show_wave_overlay = !self.piano.show_wave_overlay;
                            }
                            ui.separator();

                            ui.menu_button(RichText::new(tr(l, "Auto ▾")).size(11.0).color(theme_accent()), |ui| {
                                for st in [
                                    AutoPitchStyle::Pop,
                                    AutoPitchStyle::Expressive,
                                    AutoPitchStyle::Ballad,
                                    AutoPitchStyle::Tight,
                                ] {
                                    if ui.selectable_label(self.auto_pitch_style == st, st.label()).clicked() {
                                        self.run_auto_pitch(st);
                                        ui.close_menu();
                                    }
                                }
                                ui.separator();
                                for (val, lbl) in [(0.7_f32, "70%"), (1.0, "100%"), (1.4, "140%")] {
                                    if ui.selectable_label((self.auto_pitch_intensity - val).abs() < 0.05, lbl).clicked() {
                                        self.auto_pitch_intensity = val;
                                        self.run_auto_pitch(self.auto_pitch_style);
                                        ui.close_menu();
                                    }
                                }
                                ui.separator();
                                let has_curve = !self.project.active_track().pitch_curve.is_empty();
                                if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Smooth"))).clicked() {
                                    self.smooth_active_pitch_curve();
                                    ui.close_menu();
                                }
                                if ui.button(tr(l, "Reset Flat")).clicked() {
                                    self.reset_active_pitch();
                                    ui.close_menu();
                                }
                            });

                            if pitch_active {
                                let has_curve = !self.project.active_track().pitch_curve.is_empty();
                                if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Smooth")).small()).clicked() {
                                    self.smooth_active_pitch_curve();
                                }
                                if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Clear")).small()).clicked() {
                                    self.push_undo();
                                    self.project.active_track_mut().pitch_curve.clear();
                                    self.status_msg = "Cleared PIT curve".into();
                                }
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button(tr(l, "Fit")).on_hover_text(tr(l, "Center view on notes")).clicked() {
                                    self.piano.center_on_notes(&self.project);
                                }
                                let zoom_pct = format!("{:.0}%", self.piano.px_per_beat / 118.0 * 100.0);
                                let old_w = ui.spacing().slider_width;
                                ui.spacing_mut().slider_width = 86.0;
                                let z_resp = ui
                                    .add(
                                        egui::Slider::new(&mut self.piano.px_per_beat, 36.0..=420.0)
                                            .logarithmic(true)
                                            .show_value(false),
                                    )
                                    .on_hover_text(format!("{zoom_pct}"));
                                if z_resp.double_clicked() {
                                    self.piano.px_per_beat = 118.0;
                                }
                                ui.spacing_mut().slider_width = old_w;
                                ui.label(RichText::new(zoom_pct).monospace().size(10.0).color(theme_text_muted()));
                                ui.separator();
                                let active_t = self.project.active_track();
                                let vb_name = if active_t.singer_name.is_empty() { "No VB" } else { active_t.singer_name.as_str() };
                                ui.label(
                                    RichText::new(format!("{} · {} ({})", active_t.name, vb_name, active_t.notes.iter().filter(|n| !is_sil_note(n)).count()))
                                        .size(10.5)
                                        .color(theme_text_secondary()),
                                );
                                let (dr, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                                ui.painter().circle_filled(dr.center(), 3.2, active_track_color);
                            });
                        });
                    });
                });

                // 3. Piano Roll
                let ch = self.last_channels.max(1) as usize;
                let wave_dur_ms = (self.last_pcm.len() / ch) as f32 * 1000.0 / self.last_sr.max(1) as f32;
                let wave_overlay = if !self.wave_peaks.is_empty() && wave_dur_ms > 1.0 {
                    Some((self.wave_peaks.as_slice(), self.last_pcm_start_ms, wave_dur_ms))
                } else {
                    None
                };
                let portrait_overlay = if self.show_portrait {
                    self.portrait_tex
                        .as_ref()
                        .map(|t| (t, self.portrait_opacity, self.portrait_scale))
                } else {
                    None
                };
                let undo_snapshot = self.project.clone();
                let pr_out = ui
                    .allocate_ui(Vec2::new(ui.available_width(), piano_h), |ui| {
                        self.piano.show(
                            ui,
                            &mut self.project,
                            self.playhead_ms,
                            &resolved_aliases,
                            active_track_color,
                            &ghost_notes,
                            wave_overlay,
                            portrait_overlay,
                            l,
                        )
                    })
                    .inner;
                if pr_out.push_undo {
                    self.undo_stack.push(undo_snapshot);
                    if self.undo_stack.len() > 60 {
                        self.undo_stack.remove(0);
                    }
                    self.redo_stack.clear();
                }
                if let Some(midi) = pr_out.preview_midi {
                    self.audio.preview_pitch(midi, self.master_volume);
                }
                if let Some(midi) = pr_out.hold_pitch {
                    self.audio.hold_pitch(midi, self.master_volume);
                }
                if pr_out.release_pitch {
                    self.audio.release_pitch();
                }
                if let Some(ms) = pr_out.scrub_ms {
                    self.playhead_ms = ms;
                }
                if pr_out.user_scrolled_h && self.audio.is_playing() {
                    self.follow_paused_by_user = true;
                }
                if pr_out.double_click_play {
                    self.trigger_render(false, true, None, ui.ctx());
                }

                // 4. Param Lane
                if self.show_param_lane {
                    let (split_rect, split_resp) =
                        ui.allocate_exact_size(Vec2::new(ui.available_width(), lane_split_h), Sense::drag());
                    let sp_col = if split_resp.hovered() || split_resp.dragged() { theme_accent() } else { theme_border() };
                    ui.painter().rect_filled(split_rect, 0.0, theme_bg_panel());
                    ui.painter().line_segment(
                        [Pos2::new(split_rect.left(), split_rect.center().y), Pos2::new(split_rect.right(), split_rect.center().y)],
                        Stroke::new(if split_resp.hovered() || split_resp.dragged() { 2.0_f32 } else { 1.0_f32 }, sp_col),
                    );
                    if split_resp.hovered() || split_resp.dragged() {
                        ctx.set_cursor_icon(CursorIcon::ResizeVertical);
                    }
                    if split_resp.dragged() {
                        let dy = ui.input(|i| i.pointer.delta().y);
                        self.param_lane.height = (self.param_lane.height - dy).clamp(110.0, 280.0);
                    }

                    let lane_snap = self.project.clone();
                    let lane_out = ui
                        .allocate_ui(Vec2::new(ui.available_width(), ui.available_height()), |ui| {
                            self.param_lane.show(ui, &mut self.project, &self.piano, self.playhead_ms, l)
                        })
                        .inner;
                    if lane_out.push_undo {
                        self.undo_stack.push(lane_snap);
                        if self.undo_stack.len() > 60 {
                            self.undo_stack.remove(0);
                        }
                        self.redo_stack.clear();
                    }
                    if lane_out.switch_to_pitch_draw {
                        self.piano.tool = ToolMode::PitchDraw;
                        self.status_msg = "Tool: Pitch Draw (L-draw / R-erase)".into();
                    }
                    if lane_out.trigger_auto_pitch {
                        self.run_auto_pitch(self.auto_pitch_style);
                    }
                }
            });

        if hovering_file {
            let screen = ctx.screen_rect();
            let lp = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("file_drop_overlay"),
            ));
            lp.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(16, 22, 26, 170));
            lp.rect_stroke(
                screen.shrink(14.0),
                CornerRadius::same(8),
                Stroke::new(2.0_f32, theme_accent()),
                StrokeKind::Inside,
            );
            let hint = tr(
                self.lang,
                "Drop scores, audio, or voicebank ZIP/UAR",
            );
            let pill = Rect::from_center_size(screen.center(), Vec2::new(430.0, 44.0));
            lp.rect_filled(pill, CornerRadius::same(6), theme_bg_panel());
            lp.rect_stroke(pill, CornerRadius::same(6), Stroke::new(1.2_f32, theme_accent()), StrokeKind::Inside);
            lp.text(pill.center(), Align2::CENTER_CENTER, hint, FontId::proportional(13.0), theme_text_primary());
        }
        self.push_live_mix_params();
        self.show_exit_prompt(ctx);
        self.show_app_update_prompt(ctx);
        self.show_install_dialogs(ctx);

        // Keep a silent AI preview current after opening a project or editing it.
        // Debounce rapid drag/typing updates so one gesture only rerenders once.
        if self.auto_render_snapshot.is_none() {
            self.auto_render_snapshot = Some(self.project.clone());
        } else if self.auto_render_snapshot.as_ref().is_some_and(|snapshot| snapshot != &self.project) {
            self.auto_render_pending_since.get_or_insert_with(Instant::now);
        } else {
            self.auto_render_pending_since = None;
        }

        let has_project_audio = self.project.tracks.iter().any(|track| !track.notes.is_empty())
            || !self.project.audio_tracks.is_empty();
        let ai_render_ready = !self.acoustic_models.is_empty()
            && self.vocoder_path.as_ref().is_some_and(|path| path.is_file());
        if has_project_audio
            && ai_render_ready
            && !self.neural_track_rendering
            && !self.rendering
            && self.auto_render_pending_since.is_some_and(|since| since.elapsed().as_millis() >= 700)
        {
            self.auto_render_snapshot = Some(self.project.clone());
            self.auto_render_pending_since = None;
            self.trigger_render(false, false, None, ctx);
        } else if self.auto_render_pending_since.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }
}

fn decode_portrait_rgba(path: &std::path::Path, max_dim: u32) -> Option<(Vec<u8>, [usize; 2])> {
    let img = image::open(path).ok()?;
    let img = if img.width() > max_dim || img.height() > max_dim {
        img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let rgba = img.to_rgba8();
    let w = rgba.width() as usize;
    let h = rgba.height() as usize;
    Some((rgba.into_raw(), [w, h]))
}

/// Center-crop to a square and resize for crisp rounded voicebank avatar thumbnails.
fn decode_avatar_rgba(path: &std::path::Path, size: u32) -> Option<(Vec<u8>, [usize; 2])> {
    let img = image::open(path).ok()?;
    let w = img.width();
    let h = img.height();
    let side = w.min(h);
    let x = (w - side) / 2;
    let y = (h - side) / 2;
    let cropped = img.crop_imm(x, y, side, side);
    let resized = if side > size {
        cropped.resize_exact(size, size, image::imageops::FilterType::Triangle)
    } else {
        cropped
    };
    let rgba = resized.to_rgba8();
    let rw = rgba.width() as usize;
    let rh = rgba.height() as usize;
    Some((rgba.into_raw(), [rw, rh]))
}

fn find_model_avatar(dir: &Path) -> Option<PathBuf> {
    let (_, configured_avatar, configured_portrait) = read_voicebank_yaml(dir);
    if configured_avatar.is_some() {
        return configured_avatar;
    }
    let candidates = [dir, dir.parent().unwrap_or(dir)];
    for root in candidates {
        for name in ["avatar.png", "avatar.jpg", "icon.png", "icon.bmp", "cover.png", "portrait.png", "portrait.jpg"] {
            let p = root.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    configured_portrait
}

fn voice_avatar_row(
    ui: &mut egui::Ui,
    name: &str,
    badge: &str,
    accent: Color32,
    tex: Option<&egui::TextureHandle>,
    selected: bool,
) -> egui::Response {
    let w = ui.available_width().max(120.0);
    let row_h = 48.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, row_h), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();

    let bg = if selected {
        theme_accent_active_bg()
    } else if hovered {
        theme_bg_ctrl_hover()
    } else {
        theme_bg_ctrl()
    };
    let border = if selected {
        theme_accent()
    } else if hovered {
        theme_border_strong()
    } else {
        theme_border()
    };
    p.rect_filled(rect, CornerRadius::same(4), bg);
    p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    // 40×40 square voicebank avatar ("大头")
    let av_rect = Rect::from_min_size(Pos2::new(rect.left() + 4.0, rect.top() + 4.0), Vec2::splat(40.0));
    if let Some(t) = tex {
        p.image(
            t.id(),
            av_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        p.rect_stroke(av_rect, CornerRadius::same(4), Stroke::new(0.8_f32, theme_border_strong()), StrokeKind::Inside);
    } else {
        p.rect_filled(
            av_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 65),
        );
        p.rect_stroke(av_rect, CornerRadius::same(4), Stroke::new(0.8_f32, accent), StrokeKind::Inside);
        let initial: String = name.chars().take(1).collect();
        p.text(
            av_rect.center(),
            Align2::CENTER_CENTER,
            if initial.is_empty() { "?" } else { &initial },
            FontId::proportional(16.0),
            theme_text_primary(),
        );
    }

    let text_left = av_rect.right() + 8.0;
    let text_right = rect.right() - 8.0;
    let max_chars = ((text_right - text_left) / 10.5).floor().max(6.0) as usize;
    let disp_name: String = if name.chars().count() > max_chars {
        format!("{}…", name.chars().take(max_chars.saturating_sub(1)).collect::<String>())
    } else {
        name.to_string()
    };
    p.text(
        Pos2::new(text_left, rect.center().y - 7.0),
        Align2::LEFT_CENTER,
        disp_name,
        FontId::proportional(11.5),
        if selected { theme_text_primary() } else { theme_text_secondary() },
    );
    p.text(
        Pos2::new(text_left, rect.center().y + 9.0),
        Align2::LEFT_CENTER,
        badge,
        FontId::monospace(9.0),
        if badge == "AI" { theme_accent() } else { ACCENT_AMBER },
    );
    if selected {
        p.circle_filled(Pos2::new(rect.right() - 10.0, rect.center().y), 3.5, theme_accent());
    }
    resp
}

fn update_waveform_peaks_range(
    peaks: &mut [f32],
    interleaved: &[f32],
    channels: u16,
    frame_start: usize,
    frame_end: usize,
) {
    let ch = channels.max(1) as usize;
    let total_frames = interleaved.len() / ch;
    let bins = peaks.len();
    if total_frames == 0 || bins == 0 || frame_end <= frame_start {
        return;
    }
    let bin0 = (frame_start * bins / total_frames).min(bins.saturating_sub(1));
    let bin1 = ((frame_end * bins).div_ceil(total_frames)).min(bins);
    for b in bin0..bin1 {
        let f0 = b * total_frames / bins;
        let f1 = ((b + 1) * total_frames / bins).min(total_frames).max(f0 + 1);
        let mut pk = 0.0f32;
        for f in f0..f1 {
            for c in 0..ch {
                pk = pk.max(interleaved[f * ch + c].abs());
            }
        }
        peaks[b] = pk;
    }
}

fn install_cjk_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let candidates = [
        ("cjk_zh", r"C:\Windows\Fonts\msyh.ttc"),
        ("cjk_jp", r"C:\Windows\Fonts\YuGothM.ttc"),
        ("cjk_meiryo", r"C:\Windows\Fonts\meiryo.ttc"),
        ("cjk_simhei", r"C:\Windows\Fonts\simhei.ttf"),
        ("cjk_noto_linux", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ];
    let mut loaded_names = Vec::new();
    for (name, path) in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(name.to_string(), Arc::new(egui::FontData::from_owned(bytes)));
            loaded_names.push(name.to_string());
        }
    }
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        for n in loaded_names.iter().rev() {
            fam.insert(0, n.clone());
        }
    }
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        for n in &loaded_names {
            fam.push(n.clone());
        }
    }
    ctx.set_fonts(fonts);
}

fn apply_studio_theme(ctx: &egui::Context, light: bool, accent: [u8; 3]) {
    set_theme_palette(light, accent);
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(6.0, 4.0);
    style.spacing.button_padding = Vec2::new(7.0, 3.0);
    style.spacing.window_margin = Margin::same(8);
    style.spacing.slider_width = 130.0;
    style.spacing.slider_rail_height = 4.0;

    style.text_styles.insert(TextStyle::Body, FontId::proportional(11.5));
    style.text_styles.insert(TextStyle::Button, FontId::proportional(11.0));
    style.text_styles.insert(TextStyle::Small, FontId::proportional(10.0));
    style.text_styles.insert(TextStyle::Heading, FontId::proportional(13.0));

    let mut v = if light { egui::Visuals::light() } else { egui::Visuals::dark() };
    v.window_fill = theme_bg_panel();
    v.panel_fill = theme_bg_panel();
    v.faint_bg_color = theme_bg_subbar();
    v.extreme_bg_color = theme_bg_root();
    v.window_corner_radius = CornerRadius::same(2);
    v.window_stroke = Stroke::new(1.0_f32, theme_border_strong());
    v.menu_corner_radius = CornerRadius::same(2);

    v.widgets.noninteractive.bg_fill = theme_bg_panel();
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, theme_text_primary());
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, theme_border());
    v.widgets.noninteractive.corner_radius = CornerRadius::same(2);

    v.widgets.inactive.bg_fill = theme_bg_ctrl();
    v.widgets.inactive.weak_bg_fill = theme_bg_ctrl();
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, theme_border());
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, theme_text_primary());
    v.widgets.inactive.corner_radius = CornerRadius::same(2);

    v.widgets.hovered.bg_fill = theme_bg_ctrl_hover();
    v.widgets.hovered.weak_bg_fill = theme_bg_ctrl_hover();
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, theme_border_strong());
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, theme_text_primary());
    v.widgets.hovered.corner_radius = CornerRadius::same(2);

    v.widgets.active.bg_fill = theme_accent_active_bg();
    v.widgets.active.weak_bg_fill = theme_accent_active_bg();
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, theme_accent());
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, theme_text_primary());
    v.widgets.active.corner_radius = CornerRadius::same(2);

    v.widgets.open.bg_fill = theme_bg_ctrl_hover();
    v.widgets.open.weak_bg_fill = theme_bg_ctrl_hover();
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, theme_border_strong());
    v.widgets.open.fg_stroke = Stroke::new(1.0_f32, theme_text_primary());
    v.widgets.open.corner_radius = CornerRadius::same(2);

    v.selection.bg_fill = theme_accent_active_bg();
    v.selection.stroke = Stroke::new(1.0_f32, theme_accent());
    v.slider_trailing_fill = true;
    style.visuals = v;
    ctx.set_style(style);
}
