// Easy2Sound Studio — Matte Charcoal-Graphite Pro DAW UI
// Layout: Native Top Menu Bar -> Slim Icon Transport -> Central Stack (Tracks / Piano Roll / Param Lane)
//         -> Flat Right Inspector (DSP | Note | Sys) -> Bottom Waveform Strip
use std::collections::{HashMap, HashSet};
use std::ops::RangeInclusive;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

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
use crate::midi::import_midi;
use crate::paramlane::ParamLaneState;
use crate::phonemizer::resolve_track_notes;
use crate::pianoroll::{compute_follow_scroll_x, FollowMode, PianoRollState, ToolMode};
use crate::project::{midi_to_name, track_accent_color, Note, PitchPoint, Project};
use crate::synth::{
    build_track_render_plans, split_color_spec, AudioTrackMixItem, SynthEvent, SynthRequest,
    SynthWorker, TrackSynthPlan,
};
use crate::tracks_panel::ArrangementState;
use crate::voicebank::{default_voicebank_dirs, scan_voicebanks, Voicebank, VoicebankSummary};

// ── Matte Charcoal-Graphite DAW Palette (Cubase / SynthV Studio 2 / Ableton inspired) ──
const BG_ROOT: Color32 = Color32::from_rgb(24, 25, 28);
const BG_PANEL: Color32 = Color32::from_rgb(34, 36, 40);
const BG_SUBBAR: Color32 = Color32::from_rgb(40, 42, 47);
const BG_CTRL: Color32 = Color32::from_rgb(49, 52, 58);
const BG_CTRL_HOVER: Color32 = Color32::from_rgb(62, 66, 74);
const BORDER: Color32 = Color32::from_rgb(58, 61, 68);
const BORDER_STRONG: Color32 = Color32::from_rgb(76, 80, 89);

const ACCENT: Color32 = Color32::from_rgb(86, 144, 156); // muted steel-teal
const ACCENT_ACTIVE_BG: Color32 = Color32::from_rgb(46, 68, 74);
const ACCENT_AMBER: Color32 = Color32::from_rgb(214, 152, 74); // analog ochre (pitch curve)
const ACCENT_SAGE: Color32 = Color32::from_rgb(96, 154, 122);
const ACCENT_RED: Color32 = Color32::from_rgb(184, 90, 90);

const TEXT_PRIMARY: Color32 = Color32::from_rgb(220, 224, 230);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(151, 156, 166);
const TEXT_MUTED: Color32 = Color32::from_rgb(106, 111, 120);

#[derive(Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    Dsp,
    Note,
    Sys,
}

enum EngineLoadMsg {
    Ready(Arc<Engine>),
    Failed(String),
}

pub struct StudioApp {
    project: Project,
    undo_stack: Vec<Project>,
    redo_stack: Vec<Project>,
    current_project_path: Option<PathBuf>,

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
    open_cards: [bool; 3],
    card_order: Vec<InspectorTab>,
    show_arrangement: bool,
    show_param_lane: bool,

    auto_pitch_style: AutoPitchStyle,
    auto_pitch_intensity: f32,
    lang: Lang,

    show_portrait: bool,
    custom_portrait_path: Option<PathBuf>,
    portrait_opacity: f32,
    portrait_scale: f32,
    portrait_tex: Option<egui::TextureHandle>,
    portrait_loaded_path: Option<PathBuf>,
    portrait_loading_path: Option<PathBuf>,
    portrait_rx: Option<Receiver<(PathBuf, Option<(Vec<u8>, [usize; 2])>)>>,

    loaded_audio: HashMap<PathBuf, Arc<DecodedAudio>>,
    loading_audio: HashSet<PathBuf>,
    audio_decode_tx: Sender<(PathBuf, Result<DecodedAudio, String>)>,
    audio_decode_rx: Receiver<(PathBuf, Result<DecodedAudio, String>)>,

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
        TEXT_MUTED,
    );
    p.line_segment(
        [
            Pos2::new(rect.left(), rect.bottom() - 1.0),
            Pos2::new(rect.right(), rect.bottom() - 1.0),
        ],
        Stroke::new(1.0_f32, BORDER),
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
            if modified { TEXT_PRIMARY } else { TEXT_SECONDARY },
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
            if modified { ACCENT } else { TEXT_SECONDARY },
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
        (ACCENT_ACTIVE_BG, ACCENT, TEXT_PRIMARY)
    } else if hovered {
        (BG_CTRL_HOVER, BORDER_STRONG, TEXT_SECONDARY)
    } else {
        (Color32::TRANSPARENT, BORDER, TEXT_MUTED)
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
        ACCENT_ACTIVE_BG
    } else if hovered {
        BG_CTRL_HOVER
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
            ACCENT,
        );
    }
    let fg = if active {
        TEXT_PRIMARY
    } else if hovered {
        Color32::from_rgb(205, 210, 218)
    } else {
        TEXT_SECONDARY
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
    }
    resp
}

fn close_icon_btn(ui: &mut egui::Ui) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    if hovered {
        p.rect_filled(rect, CornerRadius::same(3), BG_CTRL_HOVER);
    }
    let fg = if hovered { TEXT_PRIMARY } else { TEXT_MUTED };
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
        BG_CTRL_HOVER
    } else {
        BG_CTRL
    };
    let border = if active {
        ACCENT_RED
    } else if hovered {
        BORDER_STRONG
    } else {
        BORDER
    };
    p.rect_filled(rect, CornerRadius::same(3), bg);
    p.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    let fg = if !enabled {
        TEXT_MUTED
    } else if active {
        Color32::from_rgb(235, 195, 195)
    } else {
        TEXT_PRIMARY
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
            p.add(egui::Shape::convex_polygon(tri, if enabled { ACCENT_SAGE } else { TEXT_MUTED }, Stroke::NONE));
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
            (ACCENT_ACTIVE_BG, ACCENT, TEXT_PRIMARY)
        }
    } else if hovered {
        (BG_CTRL_HOVER, BORDER_STRONG, TEXT_PRIMARY)
    } else {
        (
            Color32::TRANSPARENT,
            BORDER,
            if is_pitch { ACCENT_AMBER } else { TEXT_SECONDARY },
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
    }
    resp
}

fn magnet_icon_btn(ui: &mut egui::Ui, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 28.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let (bg, border, fg) = if active {
        (ACCENT_ACTIVE_BG, ACCENT, TEXT_PRIMARY)
    } else if hovered {
        (BG_CTRL_HOVER, BORDER_STRONG, TEXT_SECONDARY)
    } else {
        (Color32::TRANSPARENT, BORDER, TEXT_MUTED)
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
    let cap_col = if active { ACCENT } else { fg };
    p.line_segment([Pos2::new(c.x - 5.2, c.y - 6.8), Pos2::new(c.x - 5.2, c.y - 3.6)], Stroke::new(2.6_f32, cap_col));
    p.line_segment([Pos2::new(c.x + 5.2, c.y - 6.8), Pos2::new(c.x + 5.2, c.y - 3.6)], Stroke::new(2.6_f32, cap_col));
    resp
}

fn flat_choice_btn(ui: &mut egui::Ui, label: &str, active: bool, accent: Color32) -> bool {
    let txt = RichText::new(label)
        .size(11.0)
        .color(if active { TEXT_PRIMARY } else { TEXT_SECONDARY });
    let btn = egui::Button::new(txt)
        .fill(if active {
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 44)
        } else {
            BG_CTRL
        })
        .stroke(Stroke::new(1.0_f32, if active { accent } else { BORDER }))
        .corner_radius(CornerRadius::same(2));
    ui.add_sized([ui.available_width(), 22.0], btn).clicked()
}

fn format_timecode(ms: f32) -> String {
    let sec = ms.max(0.0) / 1000.0;
    let m = (sec / 60.0).floor() as u32;
    let s = sec - m as f32 * 60.0;
    format!("{m:02}:{s:04.1}")
}

impl StudioApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_cjk_fonts(&cc.egui_ctx);
        apply_studio_theme(&cc.egui_ctx);

        let mut project = Project::demo_melody();
        let voicebank_dirs = default_voicebank_dirs();
        let voicebanks = scan_voicebanks(&voicebank_dirs);
        let mut loaded_vbs: HashMap<PathBuf, Arc<Voicebank>> = HashMap::new();

        let preferred_idx = voicebanks
            .iter()
            .position(|v| v.name.contains("闇音レンリ") || v.name.contains("レンリ"))
            .or_else(|| if voicebanks.is_empty() { None } else { Some(0) });
        let mut init_status = "No voicebank — File > Add VB Dir".to_string();
        if let Some(i) = preferred_idx {
            let sum = &voicebanks[i];
            if let Ok(vb) = Voicebank::load(&sum.root_dir) {
                init_status = format!("Loaded {} ({} oto) · Init engine...", vb.name, vb.entries.len());
                project.active_track_mut().singer_name = vb.name.clone();
                loaded_vbs.insert(sum.root_dir.clone(), Arc::new(vb));
            }
        }

        let (tx, rx) = mpsc::channel();
        let ctx_clone = cc.egui_ctx.clone();
        std::thread::Builder::new()
            .name("e2s-engine-loader".into())
            .spawn(move || {
                match Engine::init(None) {
                    Ok(eng) => {
                        let _ = tx.send(EngineLoadMsg::Ready(eng));
                    }
                    Err(e) => {
                        let _ = tx.send(EngineLoadMsg::Failed(e));
                    }
                }
                ctx_clone.request_repaint();
            })
            .ok();

        let mut piano = PianoRollState::default();
        piano.center_on_notes(&project);

        let prefs = load_prefs();
        let custom_portrait_path = prefs.custom_portrait_path.as_deref().map(PathBuf::from);
        let (audio_decode_tx, audio_decode_rx) = mpsc::channel();
        Self {
            project,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            current_project_path: None,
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
            open_cards: [false; 3],
            card_order: Vec::new(),
            show_arrangement: true,
            show_param_lane: true,
            auto_pitch_style: AutoPitchStyle::Pop,
            auto_pitch_intensity: 1.0,
            lang: prefs.lang,
            show_portrait: prefs.show_portrait,
            custom_portrait_path,
            portrait_opacity: prefs.portrait_opacity.clamp(0.05, 0.90),
            portrait_scale: prefs.portrait_scale.clamp(0.40, 1.50),
            portrait_tex: None,
            portrait_loaded_path: None,
            portrait_loading_path: None,
            portrait_rx: None,
            loaded_audio: HashMap::new(),
            loading_audio: HashSet::new(),
            audio_decode_tx,
            audio_decode_rx,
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
        let bpm = self.project.bpm.max(20.0);
        let bpb = self.project.beats_per_bar.max(1) as f32;
        let ph_beats = (self.playhead_ms.max(0.0) * bpm) / 60000.0;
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

    fn trigger_render(&mut self, only_selected: bool, auto_play: bool, export_path: Option<PathBuf>) {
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
                track_plans.push(TrackSynthPlan { plans, gain, pan: t.pan });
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
                    track_plans.push(TrackSynthPlan { plans, gain, pan: t.pan });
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
        });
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

    fn sync_portrait(&mut self, ctx: &egui::Context, active_vb: Option<&Arc<Voicebank>>) {
        let target: Option<PathBuf> = if !self.show_portrait {
            None
        } else if let Some(p) = &self.custom_portrait_path {
            if p.is_file() { Some(p.clone()) } else { None }
        } else {
            active_vb.and_then(|vb| vb.portrait_path.clone())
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

    fn open_or_import_path(&mut self, path: &std::path::Path, ctx: &egui::Context) {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "e2sproj" | "json" => match Project::load_json(path) {
                Ok(proj) => {
                    self.push_undo();
                    self.project = proj;
                    self.current_project_path = Some(path.to_path_buf());
                    self.piano.selected.clear();
                    self.piano.center_on_notes(&self.project);
                    let active_idx = self.project.active_track;
                    let _ = self.ensure_track_vb(active_idx);
                    self.sync_audio_tracks(ctx);
                    self.status_msg = format!("Opened: {}", path.display());
                }
                Err(e) => self.status_msg = e,
            },
            "ustx" => match Project::import_ustx(path) {
                Ok(proj) => {
                    let n_notes = proj.active_track().notes.len();
                    let n_tracks = proj.tracks.len();
                    self.push_undo();
                    self.project = proj;
                    self.current_project_path = None;
                    self.piano.selected.clear();
                    self.piano.center_on_notes(&self.project);
                    let active_idx = self.project.active_track;
                    let _ = self.ensure_track_vb(active_idx);
                    self.status_msg = format!(
                        "Imported {} ({n_tracks}t, {n_notes}n, {:.1} BPM)",
                        self.project.name, self.project.bpm
                    );
                }
                Err(e) => self.status_msg = e,
            },
            "mid" | "midi" => match import_midi(path) {
                Ok(mut proj) => {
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
                    self.current_project_path = None;
                    self.piano.selected.clear();
                    self.piano.center_on_notes(&self.project);
                    let active_idx = self.project.active_track;
                    let _ = self.ensure_track_vb(active_idx);
                    self.status_msg = format!(
                        "Imported MIDI {} ({n_tracks}t, {n_notes}n, {:.1} BPM)",
                        self.project.name, self.project.bpm
                    );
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

    fn poll_async(&mut self, ctx: &egui::Context) {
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
                                let first_pcm = if trim_frames > 0 {
                                    pcm[trim_frames * ch..].to_vec()
                                } else {
                                    pcm
                                };
                                self.audio.start_stream(
                                    first_pcm,
                                    sr as u32,
                                    channels,
                                    actual_start_ms,
                                    remaining_dur_ms,
                                    self.master_volume,
                                );
                            } else {
                                self.audio.append_stream(pcm, sr as u32, channels);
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
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(8, 2))
                    .stroke(Stroke::new(1.0_f32, BORDER)),
            )
            .show(ctx, |ui| {
                // Make top-level menu buttons completely flat (native DAW menu bar feel)
                {
                    let v = ui.visuals_mut();
                    v.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
                    v.widgets.inactive.bg_fill = Color32::TRANSPARENT;
                    v.widgets.inactive.bg_stroke = Stroke::NONE;
                    v.widgets.hovered.weak_bg_fill = BG_CTRL_HOVER;
                    v.widgets.hovered.bg_fill = BG_CTRL_HOVER;
                    v.widgets.hovered.bg_stroke = Stroke::NONE;
                    v.widgets.hovered.corner_radius = CornerRadius::same(2);
                    v.widgets.open.weak_bg_fill = BG_CTRL_HOVER;
                    v.widgets.open.bg_fill = BG_CTRL_HOVER;
                    v.widgets.open.bg_stroke = Stroke::NONE;
                    v.widgets.open.corner_radius = CornerRadius::same(2);
                }
                ui.spacing_mut().button_padding = Vec2::new(7.0, 2.0);
                ui.spacing_mut().item_spacing.x = 2.0;

                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("E2S").strong().size(11.5).color(ACCENT));
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(2.0);

                    let l = self.lang;
                    ui.menu_button(tr(l, "File", "文件", "ファイル"), |ui| {
                        if ui.button(tr(l, "New Project", "新建工程", "新規プロジェクト")).clicked() {
                            self.push_undo();
                            self.project = Project::empty();
                            self.current_project_path = None;
                            self.piano.selected.clear();
                            self.status_msg = "New project".into();
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Load Demo", "载入示例", "デモ読込")).clicked() {
                            self.push_undo();
                            self.project = Project::demo_melody();
                            self.current_project_path = None;
                            self.piano.selected.clear();
                            self.piano.center_on_notes(&self.project);
                            self.status_msg = "Demo loaded".into();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Open .e2sproj...", "打开工程...", "開く...")).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("Easy2Sound", &["e2sproj", "json"])
                                .pick_file()
                            {
                                match Project::load_json(&p) {
                                    Ok(proj) => {
                                        self.push_undo();
                                        self.project = proj;
                                        self.current_project_path = Some(p.clone());
                                        self.piano.selected.clear();
                                        self.piano.center_on_notes(&self.project);
                                        self.status_msg = format!("Opened: {}", p.display());
                                    }
                                    Err(e) => self.status_msg = e,
                                }
                            }
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Save Project", "保存工程", "保存")).clicked() {
                            let target = self.current_project_path.clone().or_else(|| {
                                rfd::FileDialog::new()
                                    .set_file_name(format!("{}.e2sproj", self.project.name))
                                    .add_filter("Easy2Sound", &["e2sproj"])
                                    .save_file()
                            });
                            if let Some(p) = target {
                                match self.project.save_json(&p) {
                                    Ok(()) => {
                                        self.current_project_path = Some(p.clone());
                                        self.status_msg = format!("Saved: {}", p.display());
                                    }
                                    Err(e) => self.status_msg = e,
                                }
                            }
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Import .ustx...", "导入 .ustx...", ".ustx 読込...")).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("OpenUtau USTX", &["ustx"])
                                .pick_file()
                            {
                                match Project::import_ustx(&p) {
                                    Ok(proj) => {
                                        let n_notes = proj.active_track().notes.len();
                                        let n_tracks = proj.tracks.len();
                                        self.push_undo();
                                        self.project = proj;
                                        self.current_project_path = None;
                                        self.piano.selected.clear();
                                        self.piano.center_on_notes(&self.project);
                                        let active_idx = self.project.active_track;
                                        let _ = self.ensure_track_vb(active_idx);
                                        self.status_msg = format!(
                                            "Imported {} ({n_tracks}t, {n_notes}n, {:.1} BPM)",
                                            self.project.name, self.project.bpm
                                        );
                                    }
                                    Err(e) => self.status_msg = e,
                                }
                            }
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Import MIDI (.mid)...", "导入 MIDI (.mid)...", "MIDI 読込 (.mid)...")).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("MIDI", &["mid", "midi"])
                                .pick_file()
                            {
                                self.open_or_import_path(&p, ctx);
                            }
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Import Audio (BGM)...", "导入伴奏音频...", "伴奏オーディオ読込...")).clicked() {
                            self.import_audio_dialog(ctx);
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Export WAV...", "导出 WAV...", "WAV 出力...")).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name(format!("{}.wav", self.project.name))
                                .add_filter("WAV Audio", &["wav"])
                                .save_file()
                            {
                                self.trigger_render(false, false, Some(p));
                            }
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Add VB Dir...", "添加声库目录...", "音源フォルダ追加...")).clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                if !self.voicebank_dirs.iter().any(|d| d == &dir) {
                                    self.voicebank_dirs.push(dir);
                                }
                                self.voicebanks = scan_voicebanks(&self.voicebank_dirs);
                                self.status_msg = format!("Scanned {} voicebanks", self.voicebanks.len());
                            }
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "Edit", "编辑", "編集"), |ui| {
                        if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new(tr(l, "Undo  Ctrl+Z", "撤销  Ctrl+Z", "元に戻す  Ctrl+Z"))).clicked() {
                            self.undo();
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new(tr(l, "Redo  Ctrl+Y", "重做  Ctrl+Y", "やり直し  Ctrl+Y"))).clicked() {
                            self.redo();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Select All", "全选", "すべて選択")).clicked() {
                            self.piano.selected = self.project.active_track().notes.iter().map(|n| n.id).collect();
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.piano.selected.is_empty(), egui::Button::new(tr(l, "Deselect", "取消选择", "選択解除"))).clicked() {
                            self.piano.selected.clear();
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.piano.selected.is_empty(), egui::Button::new(tr(l, "Delete Sel", "删除选中", "選択削除"))).clicked() {
                            self.push_undo();
                            let sel = self.piano.selected.clone();
                            self.project.active_track_mut().notes.retain(|n| !sel.contains(&n.id));
                            self.piano.selected.clear();
                            self.status_msg = format!("Deleted {}n", sel.len());
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "View", "视图", "表示"), |ui| {
                        ui.checkbox(&mut self.show_arrangement, tr(l, "Tracks", "音轨栏", "トラック"));
                        ui.checkbox(&mut self.show_param_lane, tr(l, "Param Lane", "参数栏", "パラメータ"));
                        ui.checkbox(&mut self.piano.show_wave_overlay, tr(l, "Waveform", "背景波形", "背景波形"));
                        ui.menu_button(tr(l, "Portrait", "立绘背景", "立ち絵背景"), |ui| {
                            if ui.checkbox(&mut self.show_portrait, tr(l, "Show Portrait", "显示立绘", "立ち絵を表示")).changed() {
                                self.save_ui_prefs();
                            }
                            if ui.button(tr(l, "Choose Image...", "选择图片...", "画像を選択...")).clicked() {
                                self.pick_custom_portrait();
                                ui.close_menu();
                            }
                            let has_custom = self.custom_portrait_path.is_some();
                            if ui.add_enabled(has_custom, egui::Button::new(tr(l, "Use Voicebank Auto", "跟随声库立绘", "音源の立ち絵を使う"))).clicked() {
                                self.custom_portrait_path = None;
                                self.portrait_loaded_path = None;
                                self.save_ui_prefs();
                                ui.close_menu();
                            }
                            ui.separator();
                            let mut op_pct = self.portrait_opacity * 100.0;
                            if ui.add(egui::Slider::new(&mut op_pct, 5.0..=85.0).text(tr(l, "Opacity", "透明度", "不透明度")).suffix("%").fixed_decimals(0)).changed() {
                                self.portrait_opacity = op_pct / 100.0;
                                self.save_ui_prefs();
                            }
                            let mut sc_pct = self.portrait_scale * 100.0;
                            if ui.add(egui::Slider::new(&mut sc_pct, 40.0..=150.0).text(tr(l, "Scale", "缩放", "倍率")).suffix("%").fixed_decimals(0)).changed() {
                                self.portrait_scale = sc_pct / 100.0;
                                self.save_ui_prefs();
                            }
                        });
                        ui.menu_button(tr(l, "Cards", "侧边卡片", "カード"), |ui| {
                            for (idx, tab, lbl) in [
                                (0usize, InspectorTab::Dsp, tr(l, "DSP", "调音", "DSP")),
                                (1, InspectorTab::Note, tr(l, "Note", "音符", "ノート")),
                                (2, InspectorTab::Sys, tr(l, "Sys", "系统", "設定")),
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
                        ui.separator();
                        ui.checkbox(&mut self.piano.snap_enabled, tr(l, "Magnetic Snap", "磁吸对齐", "スナップ"));
                        ui.separator();
                        if ui.button(tr(l, "Zoom In", "放大", "拡大")).clicked() {
                            self.piano.px_per_beat = (self.piano.px_per_beat * 1.22).min(420.0);
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Zoom Out", "缩小", "縮小")).clicked() {
                            self.piano.px_per_beat = (self.piano.px_per_beat * 0.82).max(36.0);
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Fit Notes", "居中音符", "ノートに合わせる")).clicked() {
                            self.piano.center_on_notes(&self.project);
                            ui.close_menu();
                        }
                        ui.separator();
                        ui.menu_button(tr(l, "Follow", "走带跟随", "再生追従"), |ui| {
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

                    ui.menu_button(tr(l, "Track", "音轨", "トラック"), |ui| {
                        if ui.button(tr(l, "Add Track", "添加音轨", "トラック追加")).clicked() {
                            let singer = self.project.active_track().singer_name.clone();
                            self.push_undo();
                            let idx = self.project.add_track(singer);
                            self.project.active_track = idx;
                            self.piano.selected.clear();
                            self.status_msg = format!("Added track {}", idx + 1);
                            ui.close_menu();
                        }
                        let can_remove = self.project.tracks.len() > 1;
                        if ui.add_enabled(can_remove, egui::Button::new(tr(l, "Remove Track", "删除音轨", "トラック削除"))).clicked() {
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
                        if ui.selectable_label(muted, tr(l, "Mute Active", "静音当前轨", "ミュート")).clicked() {
                            self.project.active_track_mut().mute = !muted;
                            ui.close_menu();
                        }
                        let soloed = self.project.active_track().solo;
                        if ui.selectable_label(soloed, tr(l, "Solo Active", "独奏当前轨", "ソロ")).clicked() {
                            self.project.active_track_mut().solo = !soloed;
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "Pitch", "音高", "ピッチ"), |ui| {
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
                        ui.label(RichText::new(tr(l, "Strength", "强度", "強さ")).size(10.5).color(TEXT_MUTED));
                        for (val, lbl) in [(0.7_f32, "70%"), (1.0, "100%"), (1.4, "140%")] {
                            if ui.selectable_label((self.auto_pitch_intensity - val).abs() < 0.05, lbl).clicked() {
                                self.auto_pitch_intensity = val;
                                self.run_auto_pitch(self.auto_pitch_style);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        let has_curve = !self.project.active_track().pitch_curve.is_empty();
                        if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Smooth Curve", "平滑曲线", "滑らかにする"))).clicked() {
                            self.smooth_active_pitch_curve();
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Reset Flat", "重置平直", "フラット化")).clicked() {
                            self.reset_active_pitch();
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Pitch Draw (3)", "直绘音高 (3)", "直接描画 (3)")).clicked() {
                            self.piano.tool = ToolMode::PitchDraw;
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "Render", "渲染", "再生"), |ui| {
                        let is_playing = self.audio.is_playing();
                        if ui.button(if is_playing { tr(l, "Stop  Space", "停止  Space", "停止  Space") } else { tr(l, "Play  Space", "播放  Space", "再生  Space") }).clicked() {
                            if is_playing {
                                self.stream_job_id = None;
                                self.audio.stop();
                            } else {
                                self.trigger_render(false, true, None);
                            }
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.piano.selected.is_empty(), egui::Button::new(tr(l, "Play Selected", "试听选中", "選択再生"))).clicked() {
                            self.trigger_render(true, true, None);
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.rendering && self.engine.is_some(), egui::Button::new(tr(l, "Re-render", "重渲染", "再レンダリング"))).clicked() {
                            self.trigger_render(false, false, None);
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button(tr(l, "Clear RAM Cache", "清空内存缓存", "メモリキャッシュ消去")).clicked() {
                            if let Some(s) = &self.synth {
                                s.clear_cache();
                            }
                            ui.close_menu();
                        }
                        if ui.button(tr(l, "Clear OU Cache", "清理 OU 缓存", "OUキャッシュ消去")).clicked() {
                            self.clear_openutau_cache();
                            ui.close_menu();
                        }
                    });

                    ui.menu_button(tr(l, "Audio", "音频", "音声"), |ui| {
                        let active_p = self.detect_active_preset();
                        for (id, lbl) in [
                            ("universal", tr(l, "Balanced", "平衡", "バランス")),
                            ("airy", tr(l, "Bright", "明亮", "ブライト")),
                            ("soft", tr(l, "Soft", "柔和", "ソフト")),
                            ("raw", tr(l, "Raw", "原声", "原音")),
                        ] {
                            if ui.selectable_label(active_p == Some(id), lbl).clicked() {
                                self.apply_preset(id);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        ui.menu_button(tr(l, "Language", "语言", "言語"), |ui| {
                            for lg in Lang::ALL {
                                if ui.selectable_label(self.lang == lg, lg.display_name()).clicked() {
                                    self.lang = lg;
                                    self.save_ui_prefs();
                                    ui.close_menu();
                                }
                            }
                        });
                        ui.separator();
                        if ui.button(tr(l, "Save config.yaml", "保存 config.yaml", "config.yaml 保存")).clicked() {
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
                            ("INIT".into(), TEXT_MUTED)
                        };
                        ui.add_space(4.0);
                        ui.label(RichText::new(lbl).monospace().size(10.5).color(TEXT_SECONDARY));
                        let (dr, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 3.0, col);
                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(2.0);
                        ui.menu_button(
                            RichText::new(format!("{} ▾", self.lang.code())).size(10.5).color(TEXT_SECONDARY),
                            |ui| {
                                for lg in Lang::ALL {
                                    if ui.selectable_label(self.lang == lg, lg.display_name()).clicked() {
                                        self.lang = lg;
                                        self.save_ui_prefs();
                                        ui.close_menu();
                                    }
                                }
                            },
                        )
                        .response
                        .on_hover_text(tr(l, "Switch UI language", "切换界面语言", "表示言語を切替"));
                    });
                });
            });
    }

    fn show_transport_strip(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("transport_strip")
            .exact_height(38.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_SUBBAR)
                    .inner_margin(Margin::symmetric(10, 4))
                    .stroke(Stroke::new(1.0_f32, BORDER)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let is_playing = self.audio.is_playing();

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
                        self.engine.is_some() || is_playing,
                    )
                    .on_hover_text("Play / Stop (Space)")
                    .clicked()
                    {
                        if is_playing {
                            self.stream_job_id = None;
                            self.audio.stop();
                        } else {
                            self.trigger_render(false, true, None);
                        }
                    }
                    if transport_icon_btn(ui, "play_sel", false, !self.piano.selected.is_empty() && self.engine.is_some())
                        .on_hover_text("Play selected notes")
                        .clicked()
                    {
                        self.trigger_render(true, true, None);
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    ui.label(
                        RichText::new(format_timecode(self.playhead_ms))
                            .monospace()
                            .size(13.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    ui.label(RichText::new("BPM").size(10.5).color(TEXT_MUTED));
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
                            .color(TEXT_SECONDARY),
                    );

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(2.0);

                    let l = self.lang;
                    let is_paused = self.follow_paused_by_user && self.audio.is_playing();
                    let (f_lbl, f_col) = if is_paused {
                        (tr(l, "Follow: Paused", "跟随: 暂停", "追従: 一時停止"), ACCENT_AMBER)
                    } else {
                        let c = match self.follow_mode {
                            FollowMode::SmoothCenter => ACCENT,
                            FollowMode::Page => TEXT_SECONDARY,
                            FollowMode::Off => TEXT_MUTED,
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
                        ui.label(RichText::new(pct).monospace().size(10.5).color(TEXT_SECONDARY));
                        let old_w = ui.spacing().slider_width;
                        ui.spacing_mut().slider_width = 88.0;
                        if ui.add(egui::Slider::new(&mut self.master_volume, 0.0..=1.5).show_value(false)).changed() {
                            self.audio.set_volume(self.master_volume);
                        }
                        ui.spacing_mut().slider_width = old_w;
                        ui.label(RichText::new(tr(l, "Out", "输出", "出力")).size(10.5).color(TEXT_MUTED));
                    });
                });
            });
    }

    fn toggle_card(&mut self, tab: InspectorTab) {
        let idx = match tab {
            InspectorTab::Dsp => 0,
            InspectorTab::Note => 1,
            InspectorTab::Sys => 2,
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
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(5, 8))
                    .stroke(Stroke::new(1.0_f32, BORDER)),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 8.0);
                    for (idx, tab, tip) in [
                        (0usize, InspectorTab::Dsp, tr(l, "DSP / Tone", "音色调音台", "トーン / DSP")),
                        (1, InspectorTab::Note, tr(l, "Note Inspector", "音符参数", "ノート設定")),
                        (2, InspectorTab::Sys, tr(l, "Engine & Logs", "引擎与日志", "エンジン / ログ")),
                    ] {
                        let active = self.open_cards[idx];
                        if rail_tab_icon_btn(ui, tab, active).on_hover_text(tip).clicked() {
                            self.toggle_card(tab);
                        }
                    }
                });
            });

        // Prune/sync animations for all 3 independent cards
        let anims = [
            ctx.animate_value_with_time(egui::Id::new("card_anim_dsp"), if self.open_cards[0] { 1.0 } else { 0.0 }, 0.14),
            ctx.animate_value_with_time(egui::Id::new("card_anim_note"), if self.open_cards[1] { 1.0 } else { 0.0 }, 0.14),
            ctx.animate_value_with_time(egui::Id::new("card_anim_sys"), if self.open_cards[2] { 1.0 } else { 0.0 }, 0.14),
        ];

        self.piano.blocked_rects.clear();

        // Build ordered visible list (include cards still animating out)
        let mut visible: Vec<(InspectorTab, f32)> = Vec::with_capacity(3);
        for &tab in &self.card_order {
            let idx = match tab {
                InspectorTab::Dsp => 0,
                InspectorTab::Note => 1,
                InspectorTab::Sys => 2,
            };
            if anims[idx] > 0.01 {
                visible.push((tab, anims[idx]));
            }
        }
        for (idx, tab) in [(0usize, InspectorTab::Dsp), (1, InspectorTab::Note), (2, InspectorTab::Sys)] {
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
                InspectorTab::Dsp => ("float_card_dsp", tr(l, "DSP", "调音", "DSP")),
                InspectorTab::Note => ("float_card_note", tr(l, "Note", "音符", "ノート")),
                InspectorTab::Sys => ("float_card_sys", tr(l, "Sys", "系统", "設定")),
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
                        .stroke(Stroke::new(1.0_f32, BORDER_STRONG))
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
                                BG_SUBBAR,
                            );
                            ui.painter().text(
                                Pos2::new(hdr_rect.left() + 10.0, hdr_rect.center().y),
                                Align2::LEFT_CENTER,
                                title,
                                FontId::proportional(11.5),
                                TEXT_PRIMARY,
                            );
                            let close_rect = Rect::from_center_size(
                                Pos2::new(hdr_rect.right() - 15.0, hdr_rect.center().y),
                                Vec2::splat(24.0),
                            );
                            let close_resp = ui.interact(close_rect, egui::Id::new((id_str, "close")), Sense::click());
                            if close_resp.hovered() {
                                ui.painter().rect_filled(close_rect, CornerRadius::same(3), BG_CTRL_HOVER);
                            }
                            let c_fg = if close_resp.hovered() { TEXT_PRIMARY } else { TEXT_MUTED };
                            let cc = close_rect.center();
                            ui.painter().line_segment([Pos2::new(cc.x - 5.0, cc.y - 5.0), Pos2::new(cc.x + 5.0, cc.y + 5.0)], Stroke::new(1.6_f32, c_fg));
                            ui.painter().line_segment([Pos2::new(cc.x + 5.0, cc.y - 5.0), Pos2::new(cc.x - 5.0, cc.y + 5.0)], Stroke::new(1.6_f32, c_fg));
                            if close_resp.on_hover_text(tr(l, "Close", "收起", "閉じる")).clicked() {
                                close_tab = Some(tab);
                            }
                            ui.painter().line_segment(
                                [hdr_rect.left_bottom(), hdr_rect.right_bottom()],
                                Stroke::new(1.0_f32, BORDER),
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
        section_hdr(ui, tr(l, "PRESETS", "预设", "プリセット"));
        ui.columns(2, |cols| {
            if flat_choice_btn(&mut cols[0], tr(l, "Balanced", "平衡", "バランス"), active_preset == Some("universal"), ACCENT) {
                self.apply_preset("universal");
            }
            if flat_choice_btn(&mut cols[1], tr(l, "Bright", "明亮", "ブライト"), active_preset == Some("airy"), ACCENT) {
                self.apply_preset("airy");
            }
        });
        ui.columns(2, |cols| {
            if flat_choice_btn(&mut cols[0], tr(l, "Soft", "柔和", "ソフト"), active_preset == Some("soft"), ACCENT) {
                self.apply_preset("soft");
            }
            if flat_choice_btn(&mut cols[1], tr(l, "Raw", "原声", "原音"), active_preset == Some("raw"), ACCENT) {
                self.apply_preset("raw");
            }
        });

        let mut changed = false;
        section_hdr(ui, tr(l, "TONE", "音色", "トーン"));
        let s1 = format!("{:.2}", self.dsp_cfg.dyn_deharsh);
        changed |= inline_slider_row(ui, tr(l, "Deharsh", "去刺耳", "歯擦音"), &mut self.dsp_cfg.dyn_deharsh, 0.0..=2.0, s1, 1.0);
        let s2 = format!("{:+.1} dB", self.dsp_cfg.high_bright_db);
        changed |= inline_slider_row(ui, tr(l, "Air 7k+", "空气感", "エアー"), &mut self.dsp_cfg.high_bright_db, -4.0..=5.0, s2, 2.0);
        let s3 = format!("{:.2}", self.dsp_cfg.denoise_strength);
        changed |= inline_slider_row(ui, tr(l, "Denoise", "降噪", "ノイズ"), &mut self.dsp_cfg.denoise_strength, 0.0..=3.0, s3, 1.6);

        section_hdr(ui, tr(l, "ADV", "高级", "詳細"));
        egui::CollapsingHeader::new(RichText::new(tr(l, "Filter / Loop / Cushion", "滤波 / 循环 / 高音柔化", "フィルタ / ループ / 高音")).size(11.0).color(TEXT_SECONDARY))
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
                changed |= ui.checkbox(&mut self.dsp_cfg.auto_loop, tr(l, "Loop sustain", "长音循环", "ロングトーン")).changed();
                let ar_s = format!("{:.2}x", self.dsp_cfg.auto_loop_ratio);
                changed |= inline_slider_row(ui, "LoopR", &mut self.dsp_cfg.auto_loop_ratio, 1.1..=3.0, ar_s, 1.85);
                let pk_s = format!("{:.2}", self.dsp_cfg.peak_limit);
                changed |= inline_slider_row(ui, "Peak", &mut self.dsp_cfg.peak_limit, 0.5..=1.0, pk_s, 0.95);
            });

        if changed {
            if let Some(eng) = &self.engine {
                eng.set_config(self.dsp_cfg.clone());
            }
        }

        ui.add_space(10.0);
        ui.columns(2, |cols| {
            let apply_btn = egui::Button::new(RichText::new(tr(l, "Apply", "应用", "適用")).size(11.0).color(TEXT_PRIMARY))
                .fill(ACCENT_ACTIVE_BG)
                .stroke(Stroke::new(1.0_f32, ACCENT))
                .corner_radius(CornerRadius::same(2));
            if cols[0].add_sized([cols[0].available_width(), 24.0], apply_btn).clicked() {
                let only_sel = !self.piano.selected.is_empty();
                self.trigger_render(only_sel, true, None);
            }
            if cols[1]
                .add_sized(
                    [cols[1].available_width(), 24.0],
                    egui::Button::new(RichText::new(tr(l, "Save", "保存", "保存")).size(11.0)).corner_radius(CornerRadius::same(2)),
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
            RichText::new(tr(l, "Live DSP · Save writes shared config.yaml", "实时生效 · 保存写入共享 config.yaml", "即時反映 · 保存で config.yaml 更新"))
                .size(10.0)
                .color(TEXT_MUTED),
        );
    }

    fn show_note_tab(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        if self.piano.selected.is_empty() {
            section_hdr(ui, tr(l, "SELECTION", "选择", "選択"));
            ui.label(RichText::new(tr(l, "No note selected", "未选中音符", "ノート未選択")).size(11.5).color(TEXT_SECONDARY));
            ui.label(
                RichText::new(tr(l, "Click note · Ctrl multi · Dbl-click lyric", "单击选中 · Ctrl 多选 · 双击改词", "クリック選択 · Ctrl複数 · ダブルクリック歌詞"))
                    .size(10.0)
                    .color(TEXT_MUTED),
            );

            section_hdr(ui, tr(l, "PITCH", "音高", "ピッチ"));
            let pts_len = self.project.active_track().pitch_curve.len();
            ui.label(
                RichText::new(format!("PIT: {pts_len} pts"))
                    .monospace()
                    .size(10.5)
                    .color(if pts_len > 0 { ACCENT_AMBER } else { TEXT_MUTED }),
            );
            ui.add_space(2.0);
            ui.columns(2, |cols| {
                if flat_choice_btn(
                    &mut cols[0],
                    tr(l, "Draw PIT", "直绘音高", "直接描画"),
                    self.piano.tool == ToolMode::PitchDraw,
                    ACCENT_AMBER,
                ) {
                    self.piano.tool = ToolMode::PitchDraw;
                    self.status_msg = "Tool: Pitch Draw (L-draw / R-erase)".into();
                }
                if flat_choice_btn(&mut cols[1], tr(l, "Auto", "自动", "自動"), false, ACCENT) {
                    self.run_auto_pitch(self.auto_pitch_style);
                }
            });
            ui.add_space(2.0);
            let s_txt = format!("{:.0}%", self.auto_pitch_intensity * 100.0);
            inline_slider_row(ui, tr(l, "Amount", "强度", "強さ"), &mut self.auto_pitch_intensity, 0.3..=1.8, s_txt, 1.0);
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
                section_hdr(ui, tr(l, "MULTI", "多选", "複数選択"));
                ui.label(
                    RichText::new(format!("{} notes", sel_ids.len()))
                        .size(11.5)
                        .color(ACCENT),
                );
            } else if let Some(note) = self.project.active_track_mut().notes.iter_mut().find(|n| n.id == target_id) {
                section_hdr(ui, tr(l, "NOTE", "音符", "ノート"));
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("#{}", note.id)).monospace().size(11.0).color(TEXT_SECONDARY));
                    ui.label(RichText::new(midi_to_name(note.tone)).monospace().size(11.5).color(ACCENT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(egui::DragValue::new(&mut note.dur_tick).range(30..=19200).speed(10.0));
                        ui.label(RichText::new(tr(l, "Dur", "时长", "長")).size(10.5).color(TEXT_MUTED));
                        if ui.add(egui::DragValue::new(&mut note.tone).range(36..=84)).changed() {
                            preview_midi = Some(note.tone);
                        }
                        ui.label(RichText::new(tr(l, "Key", "音高", "音")).size(10.5).color(TEXT_MUTED));
                    });
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new(tr(l, "Lyric", "歌词", "歌詞")).size(11.0).color(TEXT_MUTED));
                    ui.text_edit_singleline(&mut note.lyric);
                });
                if let Some(rn) = &resolved_info {
                    let col = if rn.oto.is_some() || rn.is_rest { ACCENT_SAGE } else { ACCENT_RED };
                    ui.label(RichText::new(format!("Alias: {}", rn.alias)).size(10.5).color(col));
                    if let Some(oto) = &rn.oto {
                        let fname = oto.wav_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        ui.label(RichText::new(fname).size(10.0).color(TEXT_SECONDARY));
                        ui.label(
                            RichText::new(format!(
                                "off {:.0}  con {:.0}  cut {:.0}  pre {:.0}  ovr {:.0}",
                                oto.offset, oto.consonant, oto.cutoff, oto.preutterance, oto.overlap
                            ))
                            .monospace()
                            .size(9.5)
                            .color(TEXT_MUTED),
                        );
                    }
                }
            }

            let mut dyn_v = ref_note.dynamics;
            let mut vel_v = ref_note.velocity;
            let mut hb_v = ref_note.breath_hb;
            let mut ht_v = ref_note.tension_ht;
            let mut g_v = ref_note.gender_g;
            let mut snap_v = ref_note.snap_first;
            section_hdr(ui, tr(l, "EXPR", "表情", "表情"));
            let s_dyn = format!("{:.0}%", dyn_v);
            let c_dyn = inline_slider_row(ui, "DYN", &mut dyn_v, 0.0..=200.0, s_dyn, 100.0);
            let s_vel = format!("{:.0}", vel_v);
            let c_vel = inline_slider_row(ui, "VEL", &mut vel_v, 20.0..=200.0, s_vel, 100.0);
            let s_hb = format!("{:.0}", hb_v);
            let c_hb = inline_slider_row(ui, "BRE", &mut hb_v, 0.0..=250.0, s_hb, 100.0);
            let s_ht = format!("{:+.0}", ht_v);
            let c_ht = inline_slider_row(ui, "TEN", &mut ht_v, -100.0..=100.0, s_ht, 0.0);
            let s_g = format!("{:+.0}", g_v);
            let c_g = inline_slider_row(ui, "GEN", &mut g_v, -300.0..=300.0, s_g, 0.0);
            if !multi {
                if let Some(note) = self.project.active_track_mut().notes.iter_mut().find(|n| n.id == target_id) {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Flags").size(10.5).color(TEXT_MUTED));
                        ui.text_edit_singleline(&mut note.flags);
                    });
                }
            }
            let c_snap = ui.checkbox(&mut snap_v, tr(l, "Snap first", "首点衔接", "先頭接続")).changed();

            if c_dyn || c_vel || c_hb || c_ht || c_g || c_snap {
                need_undo = true;
                let sel = &self.piano.selected;
                for n in &mut self.project.active_track_mut().notes {
                    if sel.contains(&n.id) {
                        if c_dyn { n.dynamics = dyn_v; }
                        if c_vel { n.velocity = vel_v; }
                        if c_hb { n.breath_hb = hb_v; }
                        if c_ht { n.tension_ht = ht_v; }
                        if c_g { n.gender_g = g_v; }
                        if c_snap { n.snap_first = snap_v; }
                    }
                }
            }

            let mut vl_v = ref_note.vibrato.length_pct;
            let mut vp_v = ref_note.vibrato.period_ms;
            let mut vd_v = ref_note.vibrato.depth_cents;
            let mut vfi_v = ref_note.vibrato.fade_in_pct;
            let mut vfo_v = ref_note.vibrato.fade_out_pct;
            let mut c_vfi = false;
            let mut c_vfo = false;
            let mut pitch_preset: Option<&'static str> = None;

            section_hdr(ui, tr(l, "VIB", "颤音", "ビブラート"));
            let s_vl = format!("{:.0}%", vl_v);
            let c_vl = inline_slider_row(ui, tr(l, "Len", "长度", "長"), &mut vl_v, 0.0..=100.0, s_vl, 0.0);
            let s_vp = format!("{:.0} ms", vp_v);
            let c_vp = inline_slider_row(ui, tr(l, "Per", "周期", "周期"), &mut vp_v, 80.0..=400.0, s_vp, 175.0);
            let s_vd = format!("{:.0} c", vd_v);
            let c_vd = inline_slider_row(ui, tr(l, "Dep", "深度", "深"), &mut vd_v, 0.0..=120.0, s_vd, 25.0);
            if vl_v > 0.5 {
                let s_fi = format!("{:.0}%", vfi_v);
                c_vfi = inline_slider_row(ui, tr(l, "In", "淡入", "入"), &mut vfi_v, 0.0..=50.0, s_fi, 15.0);
                let s_fo = format!("{:.0}%", vfo_v);
                c_vfo = inline_slider_row(ui, tr(l, "Out", "淡出", "出"), &mut vfo_v, 0.0..=50.0, s_fo, 15.0);
            }
            ui.columns(3, |cols| {
                if flat_choice_btn(&mut cols[0], tr(l, "Flat", "平直", "平"), false, ACCENT) {
                    pitch_preset = Some("flat");
                }
                if flat_choice_btn(&mut cols[1], tr(l, "Up", "上滑", "上"), false, ACCENT) {
                    pitch_preset = Some("up");
                }
                if flat_choice_btn(&mut cols[2], tr(l, "Down", "下滑", "下"), false, ACCENT) {
                    pitch_preset = Some("down");
                }
            });

            section_hdr(ui, tr(l, "PITCH", "音高", "ピッチ"));
            let s_amt = format!("{:.0}%", self.auto_pitch_intensity * 100.0);
            inline_slider_row(ui, tr(l, "Amount", "强度", "強さ"), &mut self.auto_pitch_intensity, 0.3..=1.8, s_amt, 1.0);
            ui.columns(2, |cols| {
                if flat_choice_btn(
                    &mut cols[0],
                    tr(l, "Draw PIT", "直绘音高", "直接描画"),
                    self.piano.tool == ToolMode::PitchDraw,
                    ACCENT_AMBER,
                ) {
                    self.piano.tool = ToolMode::PitchDraw;
                    self.status_msg = "Tool: Pitch Draw (L-draw / R-erase)".into();
                }
                if flat_choice_btn(&mut cols[1], tr(l, "Auto", "自动", "自動"), false, ACCENT) {
                    self.run_auto_pitch(self.auto_pitch_style);
                }
            });
            ui.columns(2, |cols| {
                if cols[0]
                    .add_enabled_ui(has_sel_pitch_dev, |ui| {
                        ui.add_sized(
                            [ui.available_width(), 22.0],
                            egui::Button::new(RichText::new(tr(l, "Smooth", "平滑", "滑らか")).size(11.0)).corner_radius(CornerRadius::same(2)),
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
                            egui::Button::new(RichText::new(tr(l, "Clear", "清除", "消去")).size(11.0)).corner_radius(CornerRadius::same(2)),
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

            if c_vl || c_vp || c_vd || c_vfi || c_vfo || pitch_preset.is_some() {
                need_undo = true;
                let sel = &self.piano.selected;
                for n in &mut self.project.active_track_mut().notes {
                    if sel.contains(&n.id) {
                        if c_vl { n.vibrato.length_pct = vl_v; }
                        if c_vp { n.vibrato.period_ms = vp_v; }
                        if c_vd { n.vibrato.depth_cents = vd_v; }
                        if c_vfi { n.vibrato.fade_in_pct = vfi_v; }
                        if c_vfo { n.vibrato.fade_out_pct = vfo_v; }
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

    fn show_sys_tab(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        section_hdr(ui, tr(l, "ENGINE", "引擎", "エンジン"));
        if let Some(eng) = &self.engine {
            ui.label(RichText::new(format!("Backend: {}", eng.provider_name)).size(11.0).color(TEXT_PRIMARY));
            ui.label(
                RichText::new(format!("HN-SEP: {}", if eng.hnsep_loaded { "OK" } else { "Missing" }))
                    .size(11.0)
                    .color(if eng.hnsep_loaded { ACCENT_SAGE } else { ACCENT_AMBER }),
            );
            ui.label(RichText::new(format!("{}", eng.config_path().display())).size(9.5).color(TEXT_MUTED));
        } else if let Some(err) = &self.engine_error {
            ui.colored_label(ACCENT_RED, format!("Error: {err}"));
        } else {
            ui.label(RichText::new("Initializing ONNX / DirectML...").size(11.0).color(TEXT_SECONDARY));
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{}: {}", tr(l, "RAM Cache", "内存缓存", "キャッシュ"), self.cache_size)).monospace().size(10.5).color(TEXT_SECONDARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(tr(l, "Clear", "清空", "消去")).clicked() {
                    if let Some(s) = &self.synth {
                        s.clear_cache();
                    }
                }
            });
        });

        section_hdr(ui, tr(l, "BRIDGE", "桥接", "連携"));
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
        ui.label(RichText::new(&self.bridge_msg).size(10.0).color(TEXT_MUTED));
        if ui
            .add(egui::Button::new(RichText::new(tr(l, "Clean OU Cache", "清理 OU 缓存", "OUキャッシュ消去")).size(11.0)).corner_radius(CornerRadius::same(2)))
            .clicked()
        {
            self.clear_openutau_cache();
        }

        section_hdr(ui, tr(l, "PORTRAIT", "立绘背景", "立ち絵背景"));
        if ui.checkbox(&mut self.show_portrait, tr(l, "Show in Piano Roll", "在钢琴窗显示立绘", "ピアノロールに表示")).changed() {
            self.save_ui_prefs();
        }
        let cur_name = self
            .custom_portrait_path
            .as_ref()
            .or(self.portrait_loaded_path.as_ref())
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| tr(l, "None", "无（跟随声库）", "なし（音源自動）").into());
        ui.label(RichText::new(cur_name).size(10.0).color(TEXT_MUTED));
        ui.horizontal(|ui| {
            if ui.small_button(tr(l, "Choose...", "选择图片...", "選択...")).clicked() {
                self.pick_custom_portrait();
            }
            if self.custom_portrait_path.is_some()
                && ui.small_button(tr(l, "Auto", "跟随声库", "音源自動")).clicked()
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
                    .text(tr(l, "Opacity", "透明度", "不透明度"))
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
                    .text(tr(l, "Scale", "缩放", "倍率"))
                    .suffix("%")
                    .fixed_decimals(0),
            )
            .changed()
        {
            self.portrait_scale = sc_pct / 100.0;
            self.save_ui_prefs();
        }

        section_hdr(ui, tr(l, "LOG", "日志", "ログ"));
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr(l, "Recent", "最近", "履歴")).size(10.0).color(TEXT_MUTED));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(tr(l, "Clear", "清空", "消去")).clicked() {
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
                        TEXT_SECONDARY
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
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(10, 2))
                    .stroke(Stroke::new(1.0_f32, BORDER)),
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
                    ui.label(RichText::new(&self.status_msg).monospace().size(10.0).color(TEXT_SECONDARY));
                    if !self.last_render_stats.is_empty() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new(&self.last_render_stats)
                                    .monospace()
                                    .size(10.0)
                                    .color(TEXT_MUTED),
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

        // Window drag-and-drop: projects (.e2sproj/.ustx), MIDI (.mid/.midi), audio BGM, portraits
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            if let Some(path) = file.path {
                self.open_or_import_path(&path, ctx);
            }
        }
        let hovering_file = ctx.input(|i| !i.raw.hovered_files.is_empty());

        if !ctx.wants_keyboard_input() && !self.piano.is_editing_lyric() {
            if ctx.input(|i| i.key_pressed(Key::Space)) {
                if self.audio.is_playing() {
                    self.stream_job_id = None;
                    self.audio.stop();
                } else {
                    self.trigger_render(false, true, None);
                }
            }
            if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(Key::Z)) {
                self.undo();
            }
            if ctx.input(|i| i.modifiers.ctrl && i.key_pressed(Key::Y)) {
                self.redo();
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
                t.notes.iter().map(move |n| (n.pos_tick, n.dur_tick, n.tone, gcol))
            })
            .collect();

        let active_vb = self.get_loaded_vb_for_track(active_idx);
        self.sync_portrait(ctx, active_vb.as_ref());
        let (cp, cs) = split_color_spec(&self.project.active_track().color_override);
        let resolved_aliases: Vec<(u64, String, bool)> = if let Some(vb) = &active_vb {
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
            .collect()
        } else {
            Vec::new()
        };

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_ROOT))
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
                                &self.voicebanks,
                                &self.loaded_vbs,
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
                    if let Some((_, vidx)) = arr_out.load_vb_for_track {
                        let _ = self.ensure_vb_loaded(vidx);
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
                    let sc = if sresp.hovered() || sresp.dragged() { ACCENT } else { BORDER };
                    ui.painter().rect_filled(sr, 0.0, BG_PANEL);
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
                    .fill(BG_SUBBAR)
                    .inner_margin(Margin::symmetric(8, 3))
                    .stroke(Stroke::new(1.0_f32, BORDER));
                ui.allocate_ui(Vec2::new(ui.available_width(), toolbar_h), |ui| {
                    tb_frame.show(ui, |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
                        ui.spacing_mut().button_padding = Vec2::new(6.0, 2.0);
                        ui.horizontal_centered(|ui| {
                            if tool_icon_btn(ui, ToolMode::Select, self.piano.tool == ToolMode::Select)
                                .on_hover_text(tr(l, "Select / Move / Resize (1 / V)", "选择 / 移动 / 缩放 (1 / V)", "選択 / 移動 / 伸縮 (1 / V)"))
                                .clicked()
                            {
                                self.piano.tool = ToolMode::Select;
                            }
                            if tool_icon_btn(ui, ToolMode::Pencil, self.piano.tool == ToolMode::Pencil)
                                .on_hover_text(tr(l, "Draw Note (2 / B)", "画笔新建音符 (2 / B)", "ノート描画 (2 / B)"))
                                .clicked()
                            {
                                self.piano.tool = ToolMode::Pencil;
                            }
                            let pitch_active = self.piano.tool == ToolMode::PitchDraw;
                            if tool_icon_btn(ui, ToolMode::PitchDraw, pitch_active)
                                .on_hover_text(tr(l, "Pitch Draw (3 / P) · R-erase", "直绘音高 (3 / P) · 右键擦除", "ピッチ直接描画 (3 / P) · 右消去"))
                                .clicked()
                            {
                                self.piano.tool = ToolMode::PitchDraw;
                            }

                            ui.separator();
                            let snap_is_on = self.piano.snap_enabled && self.piano.snap_div > 0;
                            if magnet_icon_btn(ui, snap_is_on)
                                .on_hover_text(tr(l, "Magnetic snap to notes & grid (Alt to bypass)", "磁吸对齐音符边缘与网格（按住 Alt 临时关闭）", "ノート端とグリッドへ吸着（Altで一時解除）"))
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
                                tr(l, "Off", "关闭", "オフ")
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
                                        .selectable_label(!snap_is_on, tr(l, "Off", "关闭", "オフ"))
                                        .clicked()
                                    {
                                        self.piano.snap_enabled = false;
                                    }
                                });
                            ui.separator();
                            if wave_icon_btn(ui, self.piano.show_wave_overlay)
                                .on_hover_text(tr(l, "Toggle waveform overlay", "显示 / 隐藏音符下方的半透明波形", "ノート下の半透明波形を表示/非表示"))
                                .clicked()
                            {
                                self.piano.show_wave_overlay = !self.piano.show_wave_overlay;
                            }
                            ui.separator();

                            ui.menu_button(RichText::new(tr(l, "Auto ▾", "自动 ▾", "自動 ▾")).size(11.0).color(ACCENT), |ui| {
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
                                if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Smooth", "平滑", "滑らか"))).clicked() {
                                    self.smooth_active_pitch_curve();
                                    ui.close_menu();
                                }
                                if ui.button(tr(l, "Reset Flat", "重置平直", "フラット化")).clicked() {
                                    self.reset_active_pitch();
                                    ui.close_menu();
                                }
                            });

                            if pitch_active {
                                let has_curve = !self.project.active_track().pitch_curve.is_empty();
                                if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Smooth", "平滑", "滑らか")).small()).clicked() {
                                    self.smooth_active_pitch_curve();
                                }
                                if ui.add_enabled(has_curve, egui::Button::new(tr(l, "Clear", "清除", "消去")).small()).clicked() {
                                    self.push_undo();
                                    self.project.active_track_mut().pitch_curve.clear();
                                    self.status_msg = "Cleared PIT curve".into();
                                }
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button(tr(l, "Fit", "居中", "全体")).on_hover_text(tr(l, "Center view on notes", "居中定位音符", "ノートに合わせる")).clicked() {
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
                                ui.label(RichText::new(zoom_pct).monospace().size(10.0).color(TEXT_MUTED));
                                ui.separator();
                                let active_t = self.project.active_track();
                                let vb_name = if active_t.singer_name.is_empty() { "No VB" } else { active_t.singer_name.as_str() };
                                ui.label(
                                    RichText::new(format!("{} · {} ({})", active_t.name, vb_name, active_t.notes.len()))
                                        .size(10.5)
                                        .color(TEXT_SECONDARY),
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
                if let Some(ms) = pr_out.scrub_ms {
                    self.playhead_ms = ms;
                }
                if pr_out.user_scrolled_h && self.audio.is_playing() {
                    self.follow_paused_by_user = true;
                }
                if pr_out.double_click_play {
                    self.trigger_render(false, true, None);
                }

                // 4. Param Lane
                if self.show_param_lane {
                    let (split_rect, split_resp) =
                        ui.allocate_exact_size(Vec2::new(ui.available_width(), lane_split_h), Sense::drag());
                    let sp_col = if split_resp.hovered() || split_resp.dragged() { ACCENT } else { BORDER };
                    ui.painter().rect_filled(split_rect, 0.0, BG_PANEL);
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
                Stroke::new(2.0_f32, ACCENT),
                StrokeKind::Inside,
            );
            let hint = tr(
                self.lang,
                "Drop .e2sproj / .ustx / .mid / Audio (WAV·MP3·FLAC·OGG)",
                "拖放导入 .e2sproj / .ustx / .mid / 伴奏音频 (WAV·MP3·FLAC·OGG)",
                "ドロップして読込 (.e2sproj / .ustx / .mid / 伴奏音声)",
            );
            let pill = Rect::from_center_size(screen.center(), Vec2::new(430.0, 44.0));
            lp.rect_filled(pill, CornerRadius::same(6), BG_PANEL);
            lp.rect_stroke(pill, CornerRadius::same(6), Stroke::new(1.2_f32, ACCENT), StrokeKind::Inside);
            lp.text(pill.center(), Align2::CENTER_CENTER, hint, FontId::proportional(13.0), TEXT_PRIMARY);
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

fn apply_studio_theme(ctx: &egui::Context) {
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

    let mut v = egui::Visuals::dark();
    v.window_fill = BG_PANEL;
    v.panel_fill = BG_PANEL;
    v.faint_bg_color = BG_SUBBAR;
    v.extreme_bg_color = BG_ROOT;
    v.window_corner_radius = CornerRadius::same(2);
    v.window_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    v.menu_corner_radius = CornerRadius::same(2);

    v.widgets.noninteractive.bg_fill = BG_PANEL;
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(2);

    v.widgets.inactive.bg_fill = BG_CTRL;
    v.widgets.inactive.weak_bg_fill = BG_CTRL;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CornerRadius::same(2);

    v.widgets.hovered.bg_fill = BG_CTRL_HOVER;
    v.widgets.hovered.weak_bg_fill = BG_CTRL_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    v.widgets.hovered.corner_radius = CornerRadius::same(2);

    v.widgets.active.bg_fill = ACCENT_ACTIVE_BG;
    v.widgets.active.weak_bg_fill = ACCENT_ACTIVE_BG;
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    v.widgets.active.corner_radius = CornerRadius::same(2);

    v.widgets.open.bg_fill = BG_CTRL_HOVER;
    v.widgets.open.weak_bg_fill = BG_CTRL_HOVER;
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    v.widgets.open.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    v.widgets.open.corner_radius = CornerRadius::same(2);

    v.selection.bg_fill = ACCENT_ACTIVE_BG;
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.slider_trailing_fill = true;
    style.visuals = v;
    ctx.set_style(style);
}
