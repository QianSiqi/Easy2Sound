// 60fps 精绘钢琴窗组件（拟真内嵌黑白键、分层质感音符块、光晕金色音高曲线、无破损图标）
use std::collections::{HashMap, HashSet};

use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Key, Pos2, Rect, RichText, Sense,
    Stroke, StrokeKind, Vec2,
};

use crate::i18n::{tr, Lang};
use crate::theme::*;
use crate::project::{is_sil_note, midi_to_name, ms_to_tick, tick_to_ms, Note, Project, Track, PITCH_GRID_TICKS};
use crate::synth::{base_abs_pitch_cents_at_tick, eval_connected_base_pitch_cents};

const MIN_MIDI: i32 = 36; // C2
const MAX_MIDI: i32 = 84; // C6
const NUM_KEYS: i32 = MAX_MIDI - MIN_MIDI + 1;
pub const KEYBOARD_W: f32 = 64.0;
const RULER_H: f32 = 30.0;
const H_SCROLL_H: f32 = 12.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FollowMode {
    SmoothCenter,
    Page,
    Off,
}

impl FollowMode {
    pub fn next(self) -> Self {
        match self {
            Self::SmoothCenter => Self::Page,
            Self::Page => Self::Off,
            Self::Off => Self::SmoothCenter,
        }
    }

    pub fn label(self) -> &'static str {
        self.label_i18n(Lang::En)
    }

    pub fn label_i18n(self, lang: Lang) -> &'static str {
        match self {
            Self::SmoothCenter => tr(lang, "Follow: Lock", "跟随: 锁定", "追従: 固定"),
            Self::Page => tr(lang, "Follow: Page", "跟随: 翻页", "追従: 頁"),
            Self::Off => tr(lang, "Follow: Off", "跟随: 关", "追従: 切"),
        }
    }
}

/// 计算走带跟随模式下的目标水平滚动位置（px）
pub fn compute_follow_scroll_x(
    mode: FollowMode,
    current_scroll_x: f32,
    playhead_px: f32,
    viewport_w: f32,
) -> f32 {
    let vw = viewport_w.max(160.0);
    match mode {
        FollowMode::SmoothCenter => (playhead_px - vw * 0.32).max(0.0),
        FollowMode::Page => {
            let rel = playhead_px - current_scroll_x;
            if rel > vw * 0.88 || rel < 0.0 {
                (playhead_px - vw * 0.14).max(0.0)
            } else {
                current_scroll_x
            }
        }
        FollowMode::Off => current_scroll_x,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ToolMode {
    Select,
    Pencil,
    PitchDraw,
    Split,
}

#[derive(Clone, Copy)]
enum DragKind {
    Move {
        anchor_id: u64,
        start_pointer: Pos2,
        anchor_orig_pos: i64,
        anchor_orig_dur: i64,
        anchor_orig_tone: i32,
        snapshot_pushed: bool,
    },
    ResizeEnd {
        note_id: u64,
        orig_pos: i64,
        orig_dur: i64,
        start_x: f32,
        snapshot_pushed: bool,
    },
    ResizeStart {
        note_id: u64,
        orig_pos: i64,
        orig_end: i64,
        start_x: f32,
        snapshot_pushed: bool,
    },
    Scrub,
    PianoKey {
        midi: i32,
    },
    PitchPaint {
        last_tick: i64,
        last_abs_midi: f32,
        snapshot_pushed: bool,
    },
    PitchErase {
        last_tick: i64,
        snapshot_pushed: bool,
    },
    PitchPoint {
        note_id: u64,
        point_idx: usize,
        snapshot_pushed: bool,
    },
    BoxSelect {
        start: Pos2,
        cur: Pos2,
        additive: bool,
    },
    HScroll {
        start_x: f32,
        orig_scroll_x: f32,
        thumb_travel: f32,
        max_scroll_x: f32,
    },
}

pub struct PianoRollState {
    pub scroll_x: f32,
    pub scroll_y: f32,
    pub last_canvas_w: f32,
    pub last_canvas_rect: Rect,
    pub blocked_rects: Vec<Rect>,
    pub px_per_beat: f32,
    pub row_h: f32,
    pub tool: ToolMode,
    pub snap_div: i64, // 0=Off(无级), 1=1/4拍, 2=1/8拍, 4=1/16拍, 8=1/32拍, 16=1/64拍, 32=1/128拍
    pub snap_enabled: bool,
    pub show_wave_overlay: bool,
    pub selected: HashSet<u64>,
    drag: Option<DragKind>,
    box_base_selected: HashSet<u64>,
    clipboard: Vec<Note>,
    context_menu_pos: Option<Pos2>,
    context_menu_on_note: bool,
    context_menu_rect: Rect,
    snap_guide_tick: Option<i64>,
    editing_note_id: Option<u64>,
    editing_text: String,
    request_edit_focus: bool,
    last_preview_midi: i32,
    active_key_midi: Option<(i32, f64)>,
}

impl Default for PianoRollState {
    fn default() -> Self {
        Self {
            scroll_x: 0.0,
            scroll_y: (MAX_MIDI - 74) as f32 * 23.0,
            last_canvas_w: 960.0,
            last_canvas_rect: Rect::NOTHING,
            blocked_rects: Vec::new(),
            px_per_beat: 118.0,
            row_h: 23.0,
            tool: ToolMode::Select,
            snap_div: 2,
            snap_enabled: true,
            show_wave_overlay: true,
            selected: HashSet::new(),
            drag: None,
            box_base_selected: HashSet::new(),
            clipboard: Vec::new(),
            context_menu_pos: None,
            context_menu_on_note: false,
            context_menu_rect: Rect::NOTHING,
            snap_guide_tick: None,
            editing_note_id: None,
            editing_text: String::new(),
            request_edit_focus: false,
            last_preview_midi: -1,
            active_key_midi: None,
        }
    }
}

/// Magnetic snapping helper: prioritizes nearby other-note edges within `~11px`,
/// then snaps to the active grid division. Holding Alt or disabling snap bypasses.
pub fn snap_tick_magnetic(
    raw_tick: i64,
    notes: &[Note],
    exclude_ids: &HashSet<u64>,
    resolution: i64,
    snap_div: i64,
    snap_enabled: bool,
    alt_bypass: bool,
    px_per_beat: f32,
) -> (i64, Option<i64>) {
    let clamped_raw = raw_tick.max(0);
    if !snap_enabled || alt_bypass || snap_div <= 0 {
        return (clamped_raw, None);
    }
    let res = resolution.max(1);
    let ppb = px_per_beat.max(1.0);
    let step = (res / snap_div).max(1);
    let mag_ticks = (((11.0 / ppb) * res as f32).round() as i64).clamp(15, step.max(60));

    // 1. Magnetic snap to adjacent note start/end edges
    let mut best_edge: Option<(i64, i64)> = None; // (dist, edge_tick)
    for n in notes {
        if exclude_ids.contains(&n.id) || is_sil_note(n) {
            continue;
        }
        let s = n.pos_tick.max(0);
        let e = s.saturating_add(n.dur_tick.max(0));
        for edge in [s, e] {
            let d = (edge - clamped_raw).abs();
            if d <= mag_ticks && best_edge.is_none_or(|(bd, _)| d < bd) {
                best_edge = Some((d, edge));
            }
        }
    }
    if let Some((_, edge)) = best_edge {
        return (edge.max(0), Some(edge.max(0)));
    }

    // 2. Grid snap
    let grid = (((clamped_raw as f64 / step as f64).round() as i64).saturating_mul(step)).max(0);
    (grid, Some(grid))
}

fn note_edge_width(rect_w: f32) -> f32 {
    (rect_w * 0.30).clamp(6.0, 12.0)
}

pub struct PianoRollOutput {
    pub edited: bool,
    pub push_undo: bool,
    pub preview_midi: Option<i32>,
    pub hold_pitch: Option<i32>,
    pub release_pitch: bool,
    pub scrub_ms: Option<f32>,
    pub double_click_play: bool,
    pub play_selected: bool,
    pub user_scrolled_h: bool,
}

fn is_black_key(midi: i32) -> bool {
    matches!(midi.rem_euclid(12), 1 | 3 | 6 | 8 | 10)
}

impl PianoRollState {
    pub fn snap_ticks(&self, resolution: i64) -> i64 {
        if !self.snap_enabled || self.snap_div <= 0 {
            return 1;
        }
        (resolution / self.snap_div).max(1)
    }

    pub fn quantize_tick(&self, tick: i64, resolution: i64) -> i64 {
        if !self.snap_enabled || self.snap_div <= 0 {
            return tick.max(0);
        }
        let step = self.snap_ticks(resolution);
        (((tick as f64 / step as f64).round() as i64).saturating_mul(step)).max(0)
    }

    pub fn is_editing_lyric(&self) -> bool {
        self.editing_note_id.is_some()
    }

    pub fn is_context_menu_open(&self) -> bool {
        self.context_menu_pos.is_some()
    }

    pub fn has_clipboard(&self) -> bool {
        !self.clipboard.is_empty()
    }

    pub fn select_all(&mut self, project: &Project) {
        self.selected = project.active_track().notes.iter().map(|n| n.id).collect();
    }

    pub fn copy_selected(&mut self, project: &Project) -> usize {
        let mut items: Vec<Note> = project
            .active_track()
            .notes
            .iter()
            .filter(|n| self.selected.contains(&n.id))
            .cloned()
            .collect();
        if items.is_empty() {
            return 0;
        }
        let min_tick = items.iter().map(|n| n.pos_tick).min().unwrap_or(0);
        for n in &mut items {
            n.pos_tick = n.pos_tick.saturating_sub(min_tick);
        }
        let cnt = items.len();
        self.clipboard = items;
        cnt
    }

    pub fn cut_selected(&mut self, project: &mut Project) -> usize {
        let cnt = self.copy_selected(project);
        if cnt == 0 {
            return 0;
        }
        let sel = &self.selected;
        project.active_track_mut().notes.retain(|n| !sel.contains(&n.id));
        self.selected.clear();
        cnt
    }

    pub fn paste_at_tick(&mut self, project: &mut Project, target_tick: i64) -> usize {
        if self.clipboard.is_empty() {
            return 0;
        }
        let base = target_tick.max(0);
        let cloned = self.clipboard.clone();
        self.selected.clear();
        for mut n in cloned {
            let id = project.alloc_note_id();
            n.id = id;
            n.pos_tick = n.pos_tick.saturating_add(base).max(0);
            project.active_track_mut().notes.push(n);
            self.selected.insert(id);
        }
        project.sort_active_notes();
        self.selected.len()
    }

    pub fn duplicate_selected(&mut self, project: &mut Project) -> usize {
        let mut items: Vec<Note> = project
            .active_track()
            .notes
            .iter()
            .filter(|n| self.selected.contains(&n.id))
            .cloned()
            .collect();
        if items.is_empty() {
            return 0;
        }
        let min_tick = items.iter().map(|n| n.pos_tick).min().unwrap_or(0);
        let max_end = items.iter().map(|n| n.pos_tick + n.dur_tick).max().unwrap_or(min_tick);
        let shift = (max_end - min_tick).max(self.snap_ticks(project.resolution).max(120));
        self.selected.clear();
        for n in &mut items {
            let id = project.alloc_note_id();
            n.id = id;
            n.pos_tick = n.pos_tick.saturating_add(shift).max(0);
            self.selected.insert(id);
        }
        project.active_track_mut().notes.extend(items);
        project.sort_active_notes();
        self.selected.len()
    }

    pub fn split_selected(&mut self, project: &mut Project) -> usize {
        let mut new_notes: Vec<Note> = Vec::new();
        let mut split_cnt = 0usize;
        let sel = self.selected.clone();
        for n in &mut project.active_track_mut().notes {
            if sel.contains(&n.id) && n.dur_tick >= 60 {
                let first_dur = n.dur_tick / 2;
                let second_dur = n.dur_tick - first_dur;
                let second_pos = n.pos_tick + first_dur;
                n.dur_tick = first_dur;
                let mut right = n.clone();
                right.pos_tick = second_pos;
                right.dur_tick = second_dur;
                right.lyric = "-".into();
                new_notes.push(right);
                split_cnt += 1;
            }
        }
        if split_cnt > 0 {
            for mut rn in new_notes {
                let id = project.alloc_note_id();
                rn.id = id;
                project.active_track_mut().notes.push(rn);
                self.selected.insert(id);
            }
            project.sort_active_notes();
        }
        split_cnt
    }

    fn start_inline_edit(&mut self, note_id: u64, lyric: &str) {
        self.selected.clear();
        self.selected.insert(note_id);
        self.editing_note_id = Some(note_id);
        self.editing_text = lyric.to_string();
        self.request_edit_focus = true;
        self.drag = None;
    }

    pub fn center_on_notes(&mut self, project: &Project) {
        let notes = &project.active_track().notes;
        if notes.is_empty() {
            return;
        }
        let avg_midi = notes.iter().map(|n| n.tone).sum::<i32>() as f32 / notes.len() as f32;
        self.scroll_y = ((MAX_MIDI as f32 - avg_midi) - 6.0).max(0.0) * self.row_h;
        let first_tick = notes.iter().map(|n| n.pos_tick).min().unwrap_or(0);
        let first_beat = first_tick as f32 / project.resolution.max(1) as f32;
        self.scroll_x = (first_beat - 0.5).max(0.0) * self.px_per_beat;
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        project: &mut Project,
        playhead_ms: f32,
        resolved_aliases: &HashMap<u64, (String, bool)>,
        track_color: Color32,
        ghost_notes: &[(i64, i64, i32, Color32)],
        wave_overlay: Option<(&[f32], f32, f32)>,
        portrait: Option<(&egui::TextureHandle, f32, f32)>,
        lang: Lang,
    ) -> PianoRollOutput {
        let mut out = PianoRollOutput {
            edited: false,
            push_undo: false,
            preview_midi: None,
            hold_pitch: None,
            release_pitch: false,
            scrub_ms: None,
            double_click_play: false,
            play_selected: false,
            user_scrolled_h: false,
        };

        let now = ui.input(|i| i.time);
        if !matches!(self.drag, Some(DragKind::PianoKey { .. })) {
            if let Some((_, t0)) = self.active_key_midi {
                if now - t0 > 0.25 {
                    self.active_key_midi = None;
                }
            }
        }

        let total_rect = ui.available_rect_before_wrap();
        let (resp, painter) = ui.allocate_painter(total_rect.size(), Sense::click_and_drag());
        let canvas_bottom = (total_rect.bottom() - H_SCROLL_H).max(total_rect.top() + RULER_H + 40.0);
        let canvas_rect = Rect::from_min_max(
            Pos2::new(total_rect.left() + KEYBOARD_W, total_rect.top() + RULER_H),
            Pos2::new(total_rect.right(), canvas_bottom),
        );
        self.last_canvas_w = canvas_rect.width().max(160.0);
        self.last_canvas_rect = canvas_rect;
        let blocked = self.blocked_rects.clone();
        let ctx_rect = self.context_menu_rect;
        let is_blocked = move |p: Pos2| {
            blocked.iter().any(|r| r.contains(p)) || (ctx_rect.is_positive() && ctx_rect.contains(p))
        };
        let ruler_rect = Rect::from_min_max(
            Pos2::new(total_rect.left() + KEYBOARD_W, total_rect.top()),
            Pos2::new(total_rect.right(), total_rect.top() + RULER_H),
        );
        let kb_rect = Rect::from_min_max(
            Pos2::new(total_rect.left(), total_rect.top() + RULER_H),
            Pos2::new(total_rect.left() + KEYBOARD_W, canvas_bottom),
        );
        let corner_rect = Rect::from_min_max(
            total_rect.min,
            Pos2::new(total_rect.left() + KEYBOARD_W, total_rect.top() + RULER_H),
        );
        let hscroll_corner = Rect::from_min_max(
            Pos2::new(total_rect.left(), canvas_bottom),
            Pos2::new(total_rect.left() + KEYBOARD_W, total_rect.bottom()),
        );
        let hscroll_rect = Rect::from_min_max(
            Pos2::new(total_rect.left() + KEYBOARD_W, canvas_bottom),
            total_rect.max,
        );

        let max_scroll_y = (NUM_KEYS as f32 * self.row_h - canvas_rect.height()).max(0.0);

        // 滚轮缩放与滚动
        if resp.hovered() || ui.rect_contains_pointer(total_rect) {
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            let mods = ui.input(|i| i.modifiers);
            if mods.ctrl && scroll.y.abs() > 0.1 {
                let factor = (1.0 + scroll.y * 0.0025).clamp(0.75, 1.35);
                let old_ppb = self.px_per_beat;
                self.px_per_beat = (self.px_per_beat * factor).clamp(36.0, 420.0);
                if let Some(p) = ui.input(|i| i.pointer.hover_pos()) {
                    let local_x = (p.x - canvas_rect.left()).max(0.0);
                    let beat_under = (local_x + self.scroll_x) / old_ppb;
                    self.scroll_x = (beat_under * self.px_per_beat - local_x).max(0.0);
                }
            } else if mods.shift {
                let dx = if scroll.x.abs() > 0.1 { scroll.x } else { scroll.y };
                self.scroll_x = (self.scroll_x - dx * 1.4).max(0.0);
                if dx.abs() > 0.1 {
                    out.user_scrolled_h = true;
                }
            } else {
                self.scroll_y = (self.scroll_y - scroll.y * 1.1).clamp(0.0, max_scroll_y);
                self.scroll_x = (self.scroll_x - scroll.x * 1.1).max(0.0);
                if scroll.x.abs() > 0.1 {
                    out.user_scrolled_h = true;
                }
            }
        }

        // 中键拖动画布
        if ui.input(|i| i.pointer.middle_down()) && ui.rect_contains_pointer(canvas_rect) {
            let delta = ui.input(|i| i.pointer.delta());
            self.scroll_x = (self.scroll_x - delta.x).max(0.0);
            self.scroll_y = (self.scroll_y - delta.y).clamp(0.0, max_scroll_y);
            if delta.x.abs() > 0.1 {
                out.user_scrolled_h = true;
            }
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        }

        // 工具切换、选择、剪贴板与删除快捷键（仅在非行内编辑时）
        if self.editing_note_id.is_none() && !ui.ctx().wants_keyboard_input() {
            let ctrl = ui.input(|i| i.modifiers.ctrl);
            if ctrl {
                if ui.input(|i| i.key_pressed(Key::A)) {
                    self.select_all(project);
                } else if ui.input(|i| i.key_pressed(Key::C)) {
                    self.copy_selected(project);
                } else if ui.input(|i| i.key_pressed(Key::X)) && !self.selected.is_empty() {
                    out.push_undo = true;
                    self.cut_selected(project);
                    out.edited = true;
                } else if ui.input(|i| i.key_pressed(Key::V)) && !self.clipboard.is_empty() {
                    let t_tick = project.ms_to_tick(playhead_ms).max(0);
                    out.push_undo = true;
                    self.paste_at_tick(project, t_tick);
                    out.edited = true;
                } else if ui.input(|i| i.key_pressed(Key::D)) && !self.selected.is_empty() {
                    out.push_undo = true;
                    self.duplicate_selected(project);
                    out.edited = true;
                }
            } else {
                if ui.input(|i| i.key_pressed(Key::Num1) || i.key_pressed(Key::V)) {
                    self.tool = ToolMode::Select;
                } else if ui.input(|i| i.key_pressed(Key::Num2) || i.key_pressed(Key::B)) {
                    self.tool = ToolMode::Pencil;
                } else if ui.input(|i| i.key_pressed(Key::Num3) || i.key_pressed(Key::P)) {
                    self.tool = ToolMode::PitchDraw;
                } else if ui.input(|i| i.key_pressed(Key::Num4) || i.key_pressed(Key::S)) {
                    self.tool = ToolMode::Split;
                } else if ui.input(|i| i.key_pressed(Key::Escape)) {
                    if self.context_menu_pos.is_some() {
                        self.context_menu_pos = None;
                        self.context_menu_rect = Rect::NOTHING;
                    } else {
                        self.selected.clear();
                    }
                }
            }
            if ui.input(|i| i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace))
                && !self.selected.is_empty()
            {
                out.push_undo = true;
                let sel = &self.selected;
                project.active_track_mut().notes.retain(|n| !sel.contains(&n.id));
                self.selected.clear();
                out.edited = true;
            }
            if (ui.input(|i| i.key_pressed(Key::Enter) || i.key_pressed(Key::F2)))
                && !self.selected.is_empty()
            {
                if let Some(&first_id) = self.selected.iter().next() {
                    if let Some(lyric) = project
                        .active_track()
                        .notes
                        .iter()
                        .find(|n| n.id == first_id)
                        .map(|n| n.lyric.clone())
                    {
                        self.start_inline_edit(first_id, &lyric);
                    }
                }
            }
        }

        let res = project.resolution.max(1) as f32;
        let bpm = project.bpm.max(20.0);
        let ppb = self.px_per_beat;
        let sx = self.scroll_x;
        let sy = self.scroll_y;
        let rh = self.row_h;
        let tick_to_x = |tick: i64| canvas_rect.left() + (tick as f32 / res) * ppb - sx;
        let x_to_tick = |x: f32| (((x - canvas_rect.left() + sx) / ppb) * res).round() as i64;
        let midi_to_y = |midi: i32| canvas_rect.top() + (MAX_MIDI - midi) as f32 * rh - sy;
        let y_to_midi = |y: f32| {
            let row = ((y - canvas_rect.top() + sy) / rh).floor() as i32;
            (MAX_MIDI - row).clamp(MIN_MIDI, MAX_MIDI)
        };

        // ── Matte Charcoal Canvas & Low-Contrast Hairline Grid ──
        let bg_white_lane = theme_piano_white();
        let bg_black_lane = theme_piano_black();
        // Translucent neutral hairlines blend cleanly over both dark lanes and character portraits.
        let grid_line = Color32::from_rgba_unmultiplied(180, 184, 194, 8);
        let octave_line = Color32::from_rgba_unmultiplied(180, 184, 194, 22);
        let beat_line = Color32::from_rgba_unmultiplied(180, 184, 194, 17);
        let bar_line = Color32::from_rgba_unmultiplied(180, 184, 194, 36);

        let cp = painter.with_clip_rect(canvas_rect);
        cp.rect_filled(canvas_rect, 0.0, bg_white_lane);

        // Pass 1: lane background fills
        for midi in MIN_MIDI..=MAX_MIDI {
            let y0 = midi_to_y(midi);
            if y0 + rh < canvas_rect.top() || y0 > canvas_rect.bottom() {
                continue;
            }
            if is_black_key(midi) {
                cp.rect_filled(
                    Rect::from_min_max(Pos2::new(canvas_rect.left(), y0), Pos2::new(canvas_rect.right(), y0 + rh)),
                    0.0,
                    bg_black_lane,
                );
            }
        }

        // Pass 2: optional singer character portrait anchored bottom-right
        if let Some((tex, opacity, scale)) = portrait {
            let ts = tex.size_vec2();
            if ts.x > 1.0 && ts.y > 1.0 && opacity > 0.01 {
                let target_h = (canvas_rect.height() * scale.clamp(0.35, 1.6)).max(60.0);
                let target_w = target_h * (ts.x / ts.y);
                let max_w = canvas_rect.width() * 0.92;
                let (dw, dh) = if target_w > max_w {
                    (max_w, max_w * (ts.y / ts.x))
                } else {
                    (target_w, target_h)
                };
                let dst = Rect::from_min_max(
                    Pos2::new(canvas_rect.right() - dw - 8.0, canvas_rect.bottom() - dh),
                    Pos2::new(canvas_rect.right() - 8.0, canvas_rect.bottom()),
                );
                let alpha = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
                cp.image(
                    tex.id(),
                    dst,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::from_rgba_unmultiplied(255, 255, 255, alpha),
                );
            }
        }

        // Pass 3: horizontal pitch guide hairlines (drawn softly above portrait)
        for midi in MIN_MIDI..=MAX_MIDI {
            let y0 = midi_to_y(midi);
            if y0 + rh < canvas_rect.top() || y0 > canvas_rect.bottom() {
                continue;
            }
            let lc = if midi.rem_euclid(12) == 0 {
                octave_line
            } else {
                grid_line
            };
            cp.line_segment(
                [Pos2::new(canvas_rect.left(), y0 + rh), Pos2::new(canvas_rect.right(), y0 + rh)],
                Stroke::new(1.0_f32, lc),
            );
        }

        let start_beat = (sx / ppb).floor().max(0.0) as i64;
        let visible_beats = (canvas_rect.width() / ppb).ceil() as i64 + 2;
        let bpb = project.beats_per_bar.max(1) as i64;
        // Dynamically follow snap division (1/4..1/128); cap density at 6.5px spacing to avoid crowding.
        let active_sub_div = if self.snap_enabled && self.snap_div > 1 {
            let mut d = self.snap_div;
            while d > 1 && ppb / (d as f32) < 6.5 {
                d /= 2;
            }
            d
        } else {
            1
        };
        for b in start_beat..=(start_beat + visible_beats) {
            let x = canvas_rect.left() + b as f32 * ppb - sx;
            let is_bar = b % bpb == 0;
            cp.line_segment(
                [Pos2::new(x, canvas_rect.top()), Pos2::new(x, canvas_rect.bottom())],
                Stroke::new(1.0_f32, if is_bar { bar_line } else { beat_line }),
            );
            if active_sub_div > 1 {
                for s in 1..active_sub_div {
                    let sx_line = x + (s as f32 / active_sub_div as f32) * ppb;
                    let frac_denom = if (active_sub_div as u64).is_power_of_two() {
                        active_sub_div >> s.trailing_zeros()
                    } else {
                        active_sub_div
                    };
                    let base_a = match frac_denom {
                        2 => 12.0_f32,
                        4 => 8.0_f32,
                        8 => 6.0_f32,
                        16 => 5.0_f32,
                        _ => 4.0_f32,
                    };
                    let spacing_px = ppb / (frac_denom as f32);
                    let fade = ((spacing_px - 6.0) / 12.0).clamp(0.45, 1.0);
                    let alpha = (base_a * fade).round().clamp(2.0, 14.0) as u8;
                    cp.line_segment(
                        [Pos2::new(sx_line, canvas_rect.top()), Pos2::new(sx_line, canvas_rect.bottom())],
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(180, 184, 194, alpha)),
                    );
                }
            }
        }

        // ── 其他音轨半透明参考音符（Ghost Notes） ──
        for &(g_pos, g_dur, g_tone, g_col) in ghost_notes {
            let x0 = tick_to_x(g_pos);
            let x1 = tick_to_x(g_pos + g_dur);
            let y0 = midi_to_y(g_tone) + 2.5;
            let y1 = y0 + rh - 5.0;
            if x1 < canvas_rect.left() - 10.0 || x0 > canvas_rect.right() + 10.0 || y1 < canvas_rect.top() || y0 > canvas_rect.bottom() {
                continue;
            }
            let gr = Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1.max(x0 + 6.0), y1));
            cp.rect_filled(gr, CornerRadius::same(4), Color32::from_rgba_unmultiplied(g_col.r(), g_col.g(), g_col.b(), 36));
            cp.rect_stroke(gr, CornerRadius::same(4), Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(g_col.r(), g_col.g(), g_col.b(), 75)), StrokeKind::Inside);
        }

        // ── Semi-transparent Per-Note Waveform (uniform fixed gap below every note) ──
        if self.show_wave_overlay {
            if let Some((peaks, w_start_ms, w_dur_ms)) = wave_overlay {
                if !peaks.is_empty() && w_dur_ms > 1.0 && bpm > 1.0 {
                    const WAVE_GAP_PX: f32 = 4.0;
                    const WAVE_HALF_H: f32 = 18.0;
                    let n = peaks.len();
                    let w_end_ms = w_start_ms + w_dur_ms;
                    let is_rest_fn = |note: &Note| matches!(note.lyric.trim(), "" | "R" | "r" | "・");

                    for note in &project.active_track().notes {
                        if is_rest_fn(note) || is_sil_note(note) {
                            continue;
                        }
                        let x0 = tick_to_x(note.pos_tick);
                        let x1 = tick_to_x(note.pos_tick + note.dur_tick);
                        let y1 = midi_to_y(note.tone) + 1.5 + (rh - 3.0);
                        let mid_y = y1 + WAVE_GAP_PX + WAVE_HALF_H;
                        if x1 < canvas_rect.left() - 2.0
                            || x0 > canvas_rect.right() + 2.0
                            || mid_y + WAVE_HALF_H < canvas_rect.top()
                            || mid_y - WAVE_HALF_H > canvas_rect.bottom()
                        {
                            continue;
                        }
                        let n_start_ms = project.tick_to_ms(note.pos_tick);
                        let n_end_ms = project.tick_to_ms(note.pos_tick + note.dur_tick);
                        if n_end_ms <= w_start_ms || n_start_ms >= w_end_ms {
                            continue;
                        }
                        let vx0 = x0.max(canvas_rect.left());
                        let vx1 = x1.min(canvas_rect.right());
                        if vx1 <= vx0 {
                            continue;
                        }
                        cp.line_segment(
                            [Pos2::new(vx0, mid_y), Pos2::new(vx1, mid_y)],
                            Stroke::new(0.7_f32, Color32::from_white_alpha(18)),
                        );
                        let note_w = (x1 - x0).max(1.0);
                        let note_dur_ms = (n_end_ms - n_start_ms).max(1.0);
                        let step_px = 2.2_f32;
                        let mut x = vx0;
                        while x < vx1 {
                            let u0 = ((x - x0) / note_w).clamp(0.0, 1.0);
                            let u1 = (((x + step_px) - x0) / note_w).clamp(0.0, 1.0);
                            let t0_ms = n_start_ms + u0 * note_dur_ms;
                            let t1_ms = n_start_ms + u1 * note_dur_ms;
                            let b0 = (((t0_ms - w_start_ms) / w_dur_ms) * n as f32).floor() as isize;
                            let b1 = (((t1_ms - w_start_ms) / w_dur_ms) * n as f32).ceil() as isize;
                            let i0 = b0.clamp(0, n as isize - 1) as usize;
                            let i1 = b1.clamp(i0 as isize + 1, n as isize) as usize;
                            let mut pk = 0.0_f32;
                            for &v in &peaks[i0..i1] {
                                pk = pk.max(v);
                            }
                            if pk > 0.002 {
                                let h = (pk.clamp(0.0, 1.0).powf(0.85) * WAVE_HALF_H).max(0.8);
                                let col = if 0.5 * (t0_ms + t1_ms) <= playhead_ms {
                                    Color32::from_rgba_unmultiplied(92, 162, 174, 118)
                                } else {
                                    Color32::from_rgba_unmultiplied(134, 144, 158, 68)
                                };
                                cp.line_segment(
                                    [Pos2::new(x + 0.5, mid_y - h), Pos2::new(x + 0.5, mid_y + h)],
                                    Stroke::new(1.6_f32, col),
                                );
                            }
                            x += step_px;
                        }
                    }
                }
            }
        }

        // ── 分层质感音符块（O(1) 哈希表查别名 + 悬停位置提升到循环外） ──
        let cur_hover_pos = ui.input(|i| i.pointer.hover_pos());
        let notes_ref = &project.active_track().notes;
        let pitch_draw_active = self.tool == ToolMode::PitchDraw;
        let mut note_rects: Vec<(u64, Rect)> = Vec::new();
        for note in notes_ref {
            if is_sil_note(note) {
                continue;
            }
            let x0 = tick_to_x(note.pos_tick);
            let x1 = tick_to_x(note.pos_tick + note.dur_tick);
            let y0 = midi_to_y(note.tone) + 1.5;
            let y1 = y0 + rh - 3.0;
            if x1 < canvas_rect.left() - 20.0 || x0 > canvas_rect.right() + 20.0 || y1 < canvas_rect.top() || y0 > canvas_rect.bottom() {
                continue;
            }
            let r = Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1.max(x0 + 10.0), y1));
            note_rects.push((note.id, r));

            let is_sel = self.selected.contains(&note.id);
            let (_alias_txt, matched_ok) = resolved_aliases
                .get(&note.id)
                .map(|(al, ok)| (al.as_str(), *ok))
                .unwrap_or(("", true));

            let (mut fill_body, border_col) = if is_sel {
                (Color32::from_rgb(82, 138, 152), Color32::from_rgb(205, 220, 226))
            } else if !matched_ok {
                (Color32::from_rgb(148, 66, 70), Color32::from_rgb(206, 128, 132))
            } else {
                (
                    Color32::from_rgb(
                        (track_color.r() as f32 * 0.56 + 22.0) as u8,
                        (track_color.g() as f32 * 0.56 + 24.0) as u8,
                        (track_color.b() as f32 * 0.56 + 28.0) as u8,
                    ),
                    Color32::from_rgb(
                        (track_color.r() as f32 * 0.85 + 24.0).min(255.0) as u8,
                        (track_color.g() as f32 * 0.85 + 24.0).min(255.0) as u8,
                        (track_color.b() as f32 * 0.85 + 24.0).min(255.0) as u8,
                    ),
                )
            };
            if pitch_draw_active {
                fill_body = Color32::from_rgba_unmultiplied(fill_body.r(), fill_body.g(), fill_body.b(), if is_sel { 150 } else { 112 });
            }

            cp.rect_filled(r, CornerRadius::same(2), fill_body);
            cp.rect_stroke(
                r,
                CornerRadius::same(2),
                Stroke::new(if is_sel { 1.4_f32 } else { 0.9_f32 }, border_col),
                StrokeKind::Inside,
            );

            // Edge resize handles on selected or hovered notes (left & right edges)
            let is_hov = cur_hover_pos.is_some_and(|hp| r.contains(hp));
            if r.width() > 20.0 && (is_sel || is_hov) && !pitch_draw_active {
                let hc = Color32::from_white_alpha(if is_sel { 150 } else { 105 });
                cp.line_segment(
                    [Pos2::new(r.right() - 3.5, r.top() + 4.5), Pos2::new(r.right() - 3.5, r.bottom() - 4.5)],
                    Stroke::new(1.4_f32, hc),
                );
                if is_hov {
                    cp.line_segment(
                        [Pos2::new(r.left() + 3.5, r.top() + 4.5), Pos2::new(r.left() + 3.5, r.bottom() - 4.5)],
                        Stroke::new(1.2_f32, Color32::from_white_alpha(95)),
                    );
                }
            }

            if self.editing_note_id != Some(note.id) && r.width() > 14.0 {
                let clipped = cp.with_clip_rect(r.shrink2(Vec2::new(4.0, 0.0)));
                let galley = clipped.layout_no_wrap(
                    note.lyric.clone(),
                    FontId::proportional(12.5),
                    Color32::from_rgb(248, 250, 252),
                );
                clipped.galley(
                    Pos2::new(r.left() + 6.0, r.center().y - galley.size().y * 0.5),
                    galley,
                    Color32::from_rgb(248, 250, 252),
                );
            }
            if !note.phoneme.trim().is_empty() {
                cp.text(
                    Pos2::new(r.left() + 4.0, r.top() - 2.0),
                    Align2::LEFT_BOTTOM,
                    note.phoneme.trim(),
                    FontId::proportional(10.0),
                    Color32::from_rgb(186, 201, 216),
                );
            }
        }

        // ── Warm Ochre Continuous Pitch Curve ──
        let track_ref = project.active_track();
        let halo_stroke = Stroke::new(3.2_f32, Color32::from_black_alpha(125));
        let pitch_stroke = Stroke::new(1.7_f32, Color32::from_rgb(214, 152, 74));
        let edited_halo = Stroke::new(3.6_f32, Color32::from_black_alpha(140));
        let edited_stroke = Stroke::new(2.0_f32, Color32::from_rgb(230, 166, 78));
        let base_ref_stroke = Stroke::new(1.0_f32, Color32::from_white_alpha(58));

        let is_rest_note = |n: &Note| is_sil_note(n) || matches!(n.lyric.trim(), "" | "R" | "r" | "・");
        let mut phrase_base: Vec<Pos2> = Vec::new();
        let mut phrase_total: Vec<Pos2> = Vec::new();
        let mut phrase_has_dev = false;

        let flush_phrase = |cp: &egui::Painter,
                            base_pts: &mut Vec<Pos2>,
                            total_pts: &mut Vec<Pos2>,
                            has_dev: &mut bool| {
            if total_pts.len() >= 2 {
                if *has_dev {
                    cp.add(egui::Shape::line(std::mem::take(base_pts), base_ref_stroke));
                    cp.add(egui::Shape::line(total_pts.clone(), edited_halo));
                    cp.add(egui::Shape::line(std::mem::take(total_pts), edited_stroke));
                } else {
                    cp.add(egui::Shape::line(total_pts.clone(), halo_stroke));
                    cp.add(egui::Shape::line(std::mem::take(total_pts), pitch_stroke));
                    base_pts.clear();
                }
            } else {
                base_pts.clear();
                total_pts.clear();
            }
            *has_dev = false;
        };

        let has_pitch_curve = !track_ref.pitch_curve.is_empty();
        let ms_to_tick_scale = bpm * res / 60000.0;
        let pre_tick_cap = ms_to_tick(120.0, bpm, project.resolution).max(0);
        for (idx, note) in notes_ref.iter().enumerate() {
            if is_rest_note(note) || is_sil_note(note) {
                flush_phrase(&cp, &mut phrase_base, &mut phrase_total, &mut phrase_has_dev);
                continue;
            }
            let x0 = tick_to_x(note.pos_tick);
            let x1 = tick_to_x(note.pos_tick + note.dur_tick);
            let is_conn_pair = |a: &Note, b: &Note| -> bool {
                !is_rest_note(a)
                    && !is_rest_note(b)
                    && b.pos_tick >= a.pos_tick
                    && tick_to_ms(b.pos_tick - (a.pos_tick + a.dur_tick.max(0)), bpm, project.resolution) <= 150.0
            };
            let conn_prev = idx > 0 && is_conn_pair(&notes_ref[idx - 1], note);
            let conn_next = idx + 1 < notes_ref.len() && is_conn_pair(note, &notes_ref[idx + 1]);

            if x1 < canvas_rect.left() - 160.0 || x0 > canvas_rect.right() + 160.0 {
                if !conn_next {
                    flush_phrase(&cp, &mut phrase_base, &mut phrase_total, &mut phrase_has_dev);
                }
                continue;
            }

            let note_dur_ms = tick_to_ms(note.dur_tick, bpm, project.resolution).max(20.0);
            let lead_tick = if has_pitch_curve && !conn_prev {
                let avail_pre = if idx > 0 {
                    (note.pos_tick - (notes_ref[idx - 1].pos_tick + notes_ref[idx - 1].dur_tick))
                        .clamp(0, pre_tick_cap)
                } else {
                    note.pos_tick.clamp(0, pre_tick_cap)
                };
                if avail_pre > 0 && track_ref.has_pitch_dev_in_range(note.pos_tick - avail_pre, note.pos_tick) {
                    avail_pre
                } else {
                    0
                }
            } else {
                0
            };

            let t_start_ms = -tick_to_ms(lead_tick, bpm, project.resolution);
            let x_draw_start = tick_to_x(note.pos_tick - lead_tick);
            let n_steps = (((x1 - x_draw_start) / 3.0).ceil().max(6.0) as usize).min(192);

            for s in 0..=n_steps {
                let u = s as f32 / n_steps as f32;
                let t_ms = t_start_ms + u * (note_dur_ms - t_start_ms);
                let px = x_draw_start + (x1 - x_draw_start) * u;
                if s == 0 && phrase_total.last().is_some_and(|p| (p.x - px).abs() < 0.6) {
                    continue;
                }
                let base_c = eval_connected_base_pitch_cents(notes_ref, idx, t_ms, bpm, project.resolution);
                let total_c = if has_pitch_curve {
                    let abs_tick = note.pos_tick as f32 + t_ms * ms_to_tick_scale;
                    let dev = track_ref.eval_pitch_dev_cents(abs_tick);
                    (base_c + dev).clamp(-2048.0, 2047.0)
                } else {
                    base_c
                };
                if has_pitch_curve && (total_c - base_c).abs() > 1.5 {
                    phrase_has_dev = true;
                }
                let y_center = midi_to_y(note.tone) + rh * 0.5;
                if has_pitch_curve {
                    phrase_base.push(Pos2::new(px, y_center - (base_c / 100.0) * rh));
                }
                phrase_total.push(Pos2::new(px, y_center - (total_c / 100.0) * rh));
            }

            if conn_next {
                let next_note = &notes_ref[idx + 1];
                let gap_ticks = next_note.pos_tick - (note.pos_tick + note.dur_tick);
                let gap_ms = tick_to_ms(gap_ticks, bpm, project.resolution);
                if gap_ms > 0.5 {
                    let g_steps = ((gap_ms / 18.0).ceil() as usize).clamp(2, 6);
                    for gs in 1..g_steps {
                        let gu = gs as f32 / g_steps as f32;
                        let tick_g = (note.pos_tick + note.dur_tick) as f32 + gap_ticks as f32 * gu;
                        let t_rel_next = tick_to_ms((tick_g - next_note.pos_tick as f32).round() as i64, bpm, project.resolution);
                        let gx = canvas_rect.left() + (tick_g / res) * ppb - sx;
                        let base_c = eval_connected_base_pitch_cents(notes_ref, idx + 1, t_rel_next, bpm, project.resolution);
                        let total_c = if has_pitch_curve {
                            let dev = track_ref.eval_pitch_dev_cents(tick_g);
                            (base_c + dev).clamp(-2048.0, 2047.0)
                        } else {
                            base_c
                        };
                        if has_pitch_curve && (total_c - base_c).abs() > 1.5 {
                            phrase_has_dev = true;
                        }
                        let y_center = midi_to_y(next_note.tone) + rh * 0.5;
                        if has_pitch_curve {
                            phrase_base.push(Pos2::new(gx, y_center - (base_c / 100.0) * rh));
                        }
                        phrase_total.push(Pos2::new(gx, y_center - (total_c / 100.0) * rh));
                    }
                }
            } else {
                flush_phrase(&cp, &mut phrase_base, &mut phrase_total, &mut phrase_has_dev);
            }
        }
        flush_phrase(&cp, &mut phrase_base, &mut phrase_total, &mut phrase_has_dev);

        // ── Interactive pitch control point handles for a single selected note ──
        let mut pitch_handles: Vec<(u64, usize, Pos2)> = Vec::new();
        if self.selected.len() == 1 && matches!(self.tool, ToolMode::Select | ToolMode::PitchDraw) {
            let sel_id = *self.selected.iter().next().unwrap();
            if let Some(note) = project.active_track().notes.iter().find(|n| n.id == sel_id && !is_sil_note(n)) {
                let local_bpm = project.bpm_at_tick(note.pos_tick);
                let ms_to_t = local_bpm * res / 60000.0;
                let y_center = midi_to_y(note.tone) + rh * 0.5;
                let active_hp = match self.drag {
                    Some(DragKind::PitchPoint { note_id, point_idx, .. }) if note_id == note.id => Some(point_idx),
                    _ => None,
                };
                let cur_hover = ui.input(|i| i.pointer.hover_pos());
                for (pi, pt) in note.pitch_points.iter().enumerate() {
                    let pt_tick = note.pos_tick as f32 + pt.x_ms * ms_to_t;
                    let hx = canvas_rect.left() + (pt_tick / res) * ppb - sx;
                    let hy = y_center - (pt.y_cents / 100.0) * rh;
                    let hp = Pos2::new(hx, hy);
                    pitch_handles.push((note.id, pi, hp));
                    if !canvas_rect.expand(12.0).contains(hp) {
                        continue;
                    }
                    let is_act = active_hp == Some(pi);
                    let is_hov = cur_hover.is_some_and(|p| p.distance(hp) <= 8.5);
                    let rad = if is_act || is_hov { 6.2 } else { 4.8 };
                    let fill = if is_act {
                        Color32::WHITE
                    } else {
                        Color32::from_rgb(245, 198, 92)
                    };
                    let diamond = vec![
                        Pos2::new(hp.x, hp.y - rad),
                        Pos2::new(hp.x + rad, hp.y),
                        Pos2::new(hp.x, hp.y + rad),
                        Pos2::new(hp.x - rad, hp.y),
                    ];
                    cp.add(egui::Shape::convex_polygon(diamond, fill, Stroke::new(1.2_f32, Color32::from_rgb(20, 22, 26))));
                    if is_act {
                        let lbl = format!("{:+.0}ms {:+.0}c", pt.x_ms, pt.y_cents);
                        let tip = Rect::from_min_size(
                            Pos2::new((hp.x + 10.0).min(canvas_rect.right() - 100.0), (hp.y - 22.0).max(canvas_rect.top() + 4.0)),
                            Vec2::new(94.0, 17.0),
                        );
                        cp.rect_filled(tip, CornerRadius::same(3), Color32::from_rgb(22, 24, 28));
                        cp.rect_stroke(tip, CornerRadius::same(3), Stroke::new(0.9_f32, Color32::from_rgb(245, 198, 92)), StrokeKind::Inside);
                        cp.text(tip.center(), Align2::CENTER_CENTER, lbl, FontId::monospace(9.0), Color32::WHITE);
                    }
                }
            }
        }

        // ── Magnetic Snap Guide Line (visible during Move / Resize) ──
        if let Some(gt) = self.snap_guide_tick {
            let gx = tick_to_x(gt);
            if gx.is_finite() && gx >= canvas_rect.left() && gx <= canvas_rect.right() {
                cp.line_segment(
                    [Pos2::new(gx, canvas_rect.top()), Pos2::new(gx, canvas_rect.bottom())],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(110, 190, 206, 165)),
                );
            }
        }

        // ── Studio Steel Playhead ──
        let ph_beats = project.ms_to_tick(playhead_ms.max(0.0)).max(0) as f32 / res;
        let ph_x = canvas_rect.left() + ph_beats * ppb - sx;
        if ph_x >= canvas_rect.left() && ph_x <= canvas_rect.right() {
            cp.line_segment(
                [Pos2::new(ph_x, canvas_rect.top()), Pos2::new(ph_x, canvas_rect.bottom())],
                Stroke::new(1.5_f32, Color32::from_rgb(92, 162, 174)),
            );
        }

        // ── Top Time Ruler ──
        let rp = painter.with_clip_rect(ruler_rect);
        rp.rect_filled(ruler_rect, 0.0, theme_bg_panel());
        rp.line_segment(
            [Pos2::new(ruler_rect.left(), ruler_rect.bottom()), Pos2::new(ruler_rect.right(), ruler_rect.bottom())],
            Stroke::new(1.0_f32, theme_border()),
        );
        for b in start_beat..=(start_beat + visible_beats) {
            let x = canvas_rect.left() + b as f32 * ppb - sx;
            let is_bar = b % bpb == 0;
            if is_bar {
                let bar_no = b / bpb + 1;
                rp.line_segment(
                    [Pos2::new(x, ruler_rect.top() + 5.0), Pos2::new(x, ruler_rect.bottom())],
                    Stroke::new(1.0_f32, Color32::from_rgb(84, 88, 96)),
                );
                rp.text(
                    Pos2::new(x + 5.0, ruler_rect.center().y),
                    Align2::LEFT_CENTER,
                    format!("{bar_no}"),
                    FontId::monospace(10.5),
                    Color32::from_rgb(176, 180, 190),
                );
            } else {
                rp.line_segment(
                    [Pos2::new(x, ruler_rect.bottom() - 7.0), Pos2::new(x, ruler_rect.bottom())],
                    Stroke::new(1.0_f32, theme_border()),
                );
            }
            if active_sub_div > 1 {
                for s in 1..active_sub_div {
                    let sx_line = x + (s as f32 / active_sub_div as f32) * ppb;
                    let frac_denom = if (active_sub_div as u64).is_power_of_two() {
                        active_sub_div >> s.trailing_zeros()
                    } else {
                        active_sub_div
                    };
                    let (th, alpha) = match frac_denom {
                        2 => (5.0_f32, 46u8),
                        4 => (3.5_f32, 30u8),
                        8 => (2.5_f32, 20u8),
                        _ => (2.0_f32, 14u8),
                    };
                    rp.line_segment(
                        [Pos2::new(sx_line, ruler_rect.bottom() - th), Pos2::new(sx_line, ruler_rect.bottom())],
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(150, 156, 168, alpha)),
                    );
                }
            }
        }
        if let Some(gt) = self.snap_guide_tick {
            let gx = tick_to_x(gt);
            if gx.is_finite() && gx >= ruler_rect.left() && gx <= ruler_rect.right() {
                let dm = vec![
                    Pos2::new(gx, ruler_rect.bottom() - 8.0),
                    Pos2::new(gx + 3.5, ruler_rect.bottom() - 4.0),
                    Pos2::new(gx, ruler_rect.bottom()),
                    Pos2::new(gx - 3.5, ruler_rect.bottom() - 4.0),
                ];
                rp.add(egui::Shape::convex_polygon(dm, Color32::from_rgb(110, 190, 206), Stroke::NONE));
            }
        }
        if ph_x >= ruler_rect.left() && ph_x <= ruler_rect.right() {
            let head = vec![
                Pos2::new(ph_x - 5.0, ruler_rect.bottom() - 11.0),
                Pos2::new(ph_x + 5.0, ruler_rect.bottom() - 11.0),
                Pos2::new(ph_x + 5.0, ruler_rect.bottom() - 5.0),
                Pos2::new(ph_x, ruler_rect.bottom()),
                Pos2::new(ph_x - 5.0, ruler_rect.bottom() - 5.0),
            ];
            rp.add(egui::Shape::convex_polygon(head, Color32::from_rgb(92, 162, 174), Stroke::NONE));
        }

        // ── Matte Studio Piano Keyboard ──
        let kp = painter.with_clip_rect(kb_rect);
        kp.rect_filled(kb_rect, 0.0, theme_bg_subbar());
        let active_m = self.active_key_midi.map(|(m, _)| m);

        for midi in MIN_MIDI..=MAX_MIDI {
            let y0 = midi_to_y(midi);
            if y0 + rh < kb_rect.top() || y0 > kb_rect.bottom() {
                continue;
            }
            let black = is_black_key(midi);
            let krect = Rect::from_min_max(
                Pos2::new(kb_rect.left(), y0),
                Pos2::new(kb_rect.right() - 1.0, y0 + rh),
            );
            let is_pressed = active_m == Some(midi);
            let white_fill = if is_pressed && !black {
                Color32::from_rgb(86, 144, 156)
            } else if black {
                Color32::from_rgb(176, 180, 188)
            } else {
                Color32::from_rgb(198, 202, 209)
            };
            kp.rect_filled(krect, 0.0, white_fill);
            kp.line_segment(
                [Pos2::new(krect.left(), krect.bottom()), Pos2::new(krect.right(), krect.bottom())],
                Stroke::new(0.8_f32, Color32::from_rgb(138, 142, 152)),
            );
            if midi.rem_euclid(12) == 0 {
                let col = if is_pressed {
                    Color32::WHITE
                } else {
                    theme_bg_ctrl_hover()
                };
                kp.text(
                    Pos2::new(krect.right() - 5.0, krect.center().y),
                    Align2::RIGHT_CENTER,
                    midi_to_name(midi),
                    FontId::monospace(10.0),
                    col,
                );
            }
        }
        for midi in MIN_MIDI..=MAX_MIDI {
            if !is_black_key(midi) {
                continue;
            }
            let y0 = midi_to_y(midi) + 1.0;
            if y0 + rh < kb_rect.top() || y0 > kb_rect.bottom() {
                continue;
            }
            let is_pressed = active_m == Some(midi);
            let brect = Rect::from_min_max(
                Pos2::new(kb_rect.left(), y0),
                Pos2::new(kb_rect.left() + KEYBOARD_W * 0.62, y0 + rh - 2.0),
            );
            let bfill = if is_pressed {
                Color32::from_rgb(76, 128, 140)
            } else {
                theme_bg_ctrl()
            };
            kp.rect_filled(brect, CornerRadius { nw: 0, sw: 0, ne: 2, se: 2 }, bfill);
        }

        painter.line_segment(
            [Pos2::new(kb_rect.right(), kb_rect.top()), Pos2::new(kb_rect.right(), kb_rect.bottom())],
            Stroke::new(1.0_f32, theme_border()),
        );
        painter.rect_filled(corner_rect, 0.0, theme_bg_panel());
        painter.rect_stroke(corner_rect, 0.0, Stroke::new(1.0_f32, theme_border()), StrokeKind::Inside);

        // ── Bottom Horizontal Timeline Scrollbar (with playhead & song extent markers) ──
        let max_note_tick = project
            .active_track()
            .notes
            .iter()
            .map(|n| n.pos_tick + n.dur_tick)
            .max()
            .unwrap_or(0);
        let ph_tick = project.ms_to_tick(playhead_ms).max(0);
        let content_beats = ((max_note_tick.max(ph_tick) as f32 / res) + 8.0).max(32.0);
        let total_w = (content_beats * ppb).max(canvas_rect.width() + self.scroll_x);
        let max_scroll_x = (total_w - canvas_rect.width()).max(1.0);
        let vis_frac = (canvas_rect.width() / total_w).clamp(0.04, 1.0);
        let h_thumb_w = (hscroll_rect.width() * vis_frac).max(28.0);
        let h_thumb_travel = (hscroll_rect.width() - h_thumb_w).max(0.0);
        let h_scroll_frac = (self.scroll_x / max_scroll_x).clamp(0.0, 1.0);
        let h_thumb_x = hscroll_rect.left() + h_thumb_travel * h_scroll_frac;
        let h_thumb_rect = Rect::from_min_max(
            Pos2::new(h_thumb_x, hscroll_rect.top() + 2.0),
            Pos2::new(h_thumb_x + h_thumb_w, hscroll_rect.bottom() - 2.0),
        );
        painter.rect_filled(hscroll_corner, 0.0, theme_bg_subbar());
        painter.rect_filled(hscroll_rect, 0.0, theme_bg_root());
        painter.line_segment(
            [hscroll_corner.left_top(), hscroll_rect.right_top()],
            Stroke::new(1.0_f32, theme_border()),
        );
        // Song notes mini span bar inside scrollbar track
        if max_note_tick > 0 {
            let song_end_x = hscroll_rect.left()
                + ((max_note_tick as f32 / res) * ppb / total_w).clamp(0.0, 1.0) * hscroll_rect.width();
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(hscroll_rect.left(), hscroll_rect.center().y - 1.5),
                    Pos2::new(song_end_x.max(hscroll_rect.left() + 2.0), hscroll_rect.center().y + 1.5),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(track_color.r(), track_color.g(), track_color.b(), 65),
            );
        }
        let h_thumb_hovered = ui.input(|i| i.pointer.hover_pos()).is_some_and(|p| h_thumb_rect.contains(p));
        let h_thumb_dragging = matches!(self.drag, Some(DragKind::HScroll { .. }));
        let h_thumb_col = if h_thumb_dragging {
            Color32::from_rgb(86, 144, 156)
        } else if h_thumb_hovered {
            Color32::from_rgb(104, 114, 128)
        } else {
            Color32::from_rgb(70, 76, 86)
        };
        painter.rect_filled(h_thumb_rect, CornerRadius::same(4), h_thumb_col);
        // Playhead position notch inside scrollbar
        let ph_bar_x = hscroll_rect.left()
            + ((ph_tick as f32 / res) * ppb / total_w).clamp(0.0, 1.0) * hscroll_rect.width();
        painter.line_segment(
            [Pos2::new(ph_bar_x, hscroll_rect.top() + 1.0), Pos2::new(ph_bar_x, hscroll_rect.bottom() - 1.0)],
            Stroke::new(2.0_f32, Color32::from_rgb(92, 162, 174)),
        );

        // ── 鼠标交互 ──
        let pointer_pos = ui.input(|i| i.pointer.interact_pos());
        let press_origin = ui.input(|i| i.pointer.press_origin());
        let hover_pos = ui.input(|i| i.pointer.hover_pos());
        let ctrl = ui.input(|i| i.modifiers.ctrl);
        let shift = ui.input(|i| i.modifiers.shift);
        let alt = ui.input(|i| i.modifiers.alt);

        let y_to_abs_midi = |y: f32| {
            (MAX_MIDI as f32 + 0.5 - (y - canvas_rect.top() + sy) / rh)
                .clamp(MIN_MIDI as f32 - 2.0, MAX_MIDI as f32 + 2.0)
        };

        if self.drag.is_none() {
            if let Some(hp) = hover_pos {
                if is_blocked(hp) {
                    // Yield hover cursor to floating tool islands
                } else if canvas_rect.contains(hp) {
                    if self.tool == ToolMode::PitchDraw || self.tool == ToolMode::Split {
                        ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
                    } else if let Some((_, nr)) = note_rects.iter().rev().find(|(_, nr)| nr.contains(hp)) {
                        let ew = note_edge_width(nr.width());
                        if hp.x >= nr.right() - ew || hp.x <= nr.left() + ew {
                            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                        } else {
                            ui.ctx().set_cursor_icon(CursorIcon::Grab);
                        }
                    } else if self.tool == ToolMode::Pencil {
                        ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
                    }
                } else if ruler_rect.contains(hp) || kb_rect.contains(hp) || hscroll_rect.contains(hp) {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
            }
        }

        // 直绘音高模式悬停光环与音高读数胶囊（及右键擦除提示条）
        if self.tool == ToolMode::PitchDraw {
            if let Some(DragKind::PitchErase { last_tick, .. }) = self.drag {
                if let Some(cur_pos) = pointer_pos {
                    let x_a = tick_to_x(last_tick);
                    let x_b = cur_pos.x;
                    let er = Rect::from_min_max(
                        Pos2::new(x_a.min(x_b) - 4.0, canvas_rect.top()),
                        Pos2::new(x_a.max(x_b) + 4.0, canvas_rect.bottom()),
                    );
                    cp.rect_filled(er, 0.0, Color32::from_rgba_unmultiplied(251, 113, 133, 38));
                    cp.rect_stroke(er, 0.0, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(251, 113, 133, 140)), StrokeKind::Inside);
                }
            }
            if let Some(hp) = hover_pos {
                if canvas_rect.contains(hp) && !is_blocked(hp) {
                    let erasing = matches!(self.drag, Some(DragKind::PitchErase { .. }));
                    let ring_col = if erasing { Color32::from_rgb(251, 113, 133) } else { Color32::from_rgb(255, 196, 66) };
                    cp.circle_stroke(hp, 5.0, Stroke::new(1.6_f32, ring_col));
                    cp.line_segment(
                        [Pos2::new(hp.x, canvas_rect.top()), Pos2::new(hp.x, canvas_rect.bottom())],
                        Stroke::new(0.7_f32, Color32::from_rgba_unmultiplied(ring_col.r(), ring_col.g(), ring_col.b(), 55)),
                    );
                    let label = if erasing {
                        tr(lang, "Eraser", "橡皮擦", "消しゴム").to_string()
                    } else {
                        let am = y_to_abs_midi(hp.y);
                        let near = am.round() as i32;
                        let cents = ((am - near as f32) * 100.0).round() as i32;
                        format!("{} {:+}c", midi_to_name(near), cents)
                    };
                    let pill_pos = Pos2::new(
                        (hp.x + 12.0).min(canvas_rect.right() - 78.0),
                        (hp.y - 24.0).max(canvas_rect.top() + 4.0),
                    );
                    let pill_rect = Rect::from_min_size(pill_pos, Vec2::new(72.0, 20.0));
                    cp.rect_filled(pill_rect, CornerRadius::same(4), Color32::from_rgb(15, 23, 42));
                    cp.rect_stroke(pill_rect, CornerRadius::same(4), Stroke::new(1.0_f32, ring_col), StrokeKind::Inside);
                    cp.text(pill_rect.center(), Align2::CENTER_CENTER, label, FontId::monospace(10.5), Color32::WHITE);
                }
            }
        }

        // Split-tool hover preview line on notes
        if self.tool == ToolMode::Split && self.drag.is_none() {
            if let Some(hp) = hover_pos {
                if canvas_rect.contains(hp) && !is_blocked(hp) {
                    if let Some((nid, nr)) = note_rects.iter().rev().find(|(_, nr)| nr.contains(hp)) {
                        if let Some(n) = project.active_track().notes.iter().find(|n| n.id == *nid) {
                            if n.dur_tick >= 30 {
                                let empty_ex = HashSet::new();
                                let (snapped, _) = snap_tick_magnetic(
                                    x_to_tick(hp.x),
                                    &project.active_track().notes,
                                    &empty_ex,
                                    project.resolution,
                                    self.snap_div,
                                    self.snap_enabled,
                                    alt,
                                    ppb,
                                );
                                let cut_tick = snapped.clamp(n.pos_tick + 15, n.pos_tick + n.dur_tick - 15);
                                let cx = tick_to_x(cut_tick);
                                let cut_col = Color32::from_rgb(236, 174, 82);
                                cp.line_segment(
                                    [Pos2::new(cx, nr.top() - 4.0), Pos2::new(cx, nr.bottom() + 4.0)],
                                    Stroke::new(1.8_f32, cut_col),
                                );
                                let pill_r = Rect::from_min_size(
                                    Pos2::new((cx + 6.0).min(canvas_rect.right() - 56.0), (nr.top() - 20.0).max(canvas_rect.top() + 2.0)),
                                    Vec2::new(48.0, 16.0),
                                );
                                cp.rect_filled(pill_r, CornerRadius::same(3), Color32::from_rgb(22, 24, 28));
                                cp.rect_stroke(pill_r, CornerRadius::same(3), Stroke::new(1.0_f32, cut_col), StrokeKind::Inside);
                                cp.text(pill_r.center(), Align2::CENTER_CENTER, tr(lang, "Cut", "切割", "分割"), FontId::proportional(9.5), cut_col);
                            }
                        }
                    }
                }
            }
        }

        // Immediate piano-key press-and-hold (0px drag threshold, sustains sound & highlights while held)
        let primary_pressed_now = ui.input(|i| i.pointer.primary_pressed());
        let primary_down_now = ui.input(|i| i.pointer.primary_down());
        if primary_pressed_now && self.drag.is_none() {
            if let Some(pos) = press_origin.or(pointer_pos) {
                if kb_rect.contains(pos) && !is_blocked(pos) {
                    let midi = y_to_midi(pos.y);
                    self.active_key_midi = Some((midi, now));
                    self.drag = Some(DragKind::PianoKey { midi });
                    out.hold_pitch = Some(midi);
                }
            }
        }
        if let Some(DragKind::PianoKey { midi: held_midi }) = self.drag {
            if primary_down_now {
                let next_midi = ui
                    .input(|i| i.pointer.interact_pos().or(i.pointer.hover_pos()))
                    .map(|p| y_to_midi(p.y))
                    .unwrap_or(held_midi);
                self.active_key_midi = Some((next_midi, now));
                if next_midi != held_midi {
                    self.drag = Some(DragKind::PianoKey { midi: next_midi });
                    out.hold_pitch = Some(next_midi);
                }
                ui.ctx().request_repaint();
            } else {
                self.drag = None;
                self.active_key_midi = None;
                out.release_pitch = true;
            }
        }

        // 双击：音符上打开行内歌词编辑；空白处添加新音符（直绘音高与切割模式下禁用以免误触）
        let mut just_opened_inline_edit = false;
        if resp.double_clicked_by(egui::PointerButton::Primary)
            && !matches!(self.tool, ToolMode::PitchDraw | ToolMode::Split)
        {
            if let Some(pos) = pointer_pos {
                if is_blocked(pos) {
                    // Ignore double-clicks on floating islands
                } else if canvas_rect.contains(pos) {
                    if let Some((nid, _)) = note_rects.iter().rev().find(|(_, nr)| nr.contains(pos)) {
                        if let Some(lyric) = project
                            .active_track()
                            .notes
                            .iter()
                            .find(|n| n.id == *nid)
                            .map(|n| n.lyric.clone())
                        {
                            self.start_inline_edit(*nid, &lyric);
                            just_opened_inline_edit = true;
                        }
                    } else {
                        let tick = self.quantize_tick(x_to_tick(pos.x), project.resolution);
                        let midi = y_to_midi(pos.y);
                        let dur = self.snap_ticks(project.resolution).max(240);
                        out.push_undo = true;
                        let id = project.alloc_note_id();
                        project.active_track_mut().notes.push(Note::new_default(id, tick, dur, midi, "あ".into()));
                        project.sort_active_notes();
                        self.selected.clear();
                        self.selected.insert(id);
                        out.edited = true;
                        out.preview_midi = Some(midi);
                        self.active_key_midi = Some((midi, now));
                        just_opened_inline_edit = true;
                    }
                } else if ruler_rect.contains(pos) {
                    out.double_click_play = true;
                }
            }
        }

        // Click & drag start (use press_origin so dragging near a note edge never misses Resize!)
        let is_drag_start = resp.drag_started_by(egui::PointerButton::Primary);
        let is_click = resp.clicked_by(egui::PointerButton::Primary);
        if !just_opened_inline_edit && (is_drag_start || is_click) {
            let hit_pos = if is_drag_start { press_origin.or(pointer_pos) } else { pointer_pos };
            if let Some(pos) = hit_pos {
                if is_blocked(pos) {
                    // Ignore clicks/drags starting on floating tool islands or context menu
                } else if hscroll_rect.contains(pos) {
                    if h_thumb_rect.contains(pos) && is_drag_start {
                        self.drag = Some(DragKind::HScroll {
                            start_x: pos.x,
                            orig_scroll_x: self.scroll_x,
                            thumb_travel: h_thumb_travel,
                            max_scroll_x,
                        });
                    } else {
                        let frac = ((pos.x - hscroll_rect.left() - h_thumb_w * 0.5) / h_thumb_travel.max(1.0)).clamp(0.0, 1.0);
                        self.scroll_x = frac * max_scroll_x;
                        out.user_scrolled_h = true;
                        if is_drag_start {
                            self.drag = Some(DragKind::HScroll {
                                start_x: pos.x,
                                orig_scroll_x: self.scroll_x,
                                thumb_travel: h_thumb_travel,
                                max_scroll_x,
                            });
                        }
                    }
                } else if ruler_rect.contains(pos) {
                    let tick = x_to_tick(pos.x).max(0);
                    out.scrub_ms = Some(project.tick_to_ms(tick));
                    if is_drag_start {
                        self.drag = Some(DragKind::Scrub);
                    }
                } else if kb_rect.contains(pos) {
                    // Handled immediately on primary_pressed by DragKind::PianoKey
                } else if self.tool == ToolMode::Split && canvas_rect.contains(pos) {
                    if let Some((nid, _)) = note_rects.iter().rev().find(|(_, nr)| nr.contains(pos)).copied() {
                        let empty_ex = HashSet::new();
                        let (snapped, _) = snap_tick_magnetic(
                            x_to_tick(pos.x),
                            &project.active_track().notes,
                            &empty_ex,
                            project.resolution,
                            self.snap_div,
                            self.snap_enabled,
                            alt,
                            ppb,
                        );
                        let mut split_copy: Option<Note> = None;
                        if let Some(n) = project.active_track_mut().notes.iter_mut().find(|n| n.id == nid) {
                            if n.dur_tick >= 30 {
                                let cut_tick = snapped.clamp(n.pos_tick + 15, n.pos_tick + n.dur_tick - 15);
                                let orig_end = n.pos_tick + n.dur_tick;
                                if cut_tick > n.pos_tick && cut_tick < orig_end {
                                    out.push_undo = true;
                                    n.dur_tick = cut_tick - n.pos_tick;
                                    let mut right = n.clone();
                                    right.pos_tick = cut_tick;
                                    right.dur_tick = orig_end - cut_tick;
                                    right.lyric = "-".into();
                                    split_copy = Some(right);
                                }
                            }
                        }
                        if let Some(mut right) = split_copy {
                            let new_id = project.alloc_note_id();
                            right.id = new_id;
                            project.active_track_mut().notes.push(right);
                            project.sort_active_notes();
                            self.selected.clear();
                            self.selected.insert(new_id);
                            out.edited = true;
                        }
                    }
                } else if self.tool == ToolMode::PitchDraw && canvas_rect.contains(pos) {
                    let cur_tick = x_to_tick(pos.x).max(0);
                    let cur_abs_midi = y_to_abs_midi(pos.y);
                    let proj_res = project.resolution;
                    out.push_undo = true;
                    let wrote = apply_piano_pitch_stroke(
                        project.active_track_mut(),
                        cur_tick,
                        cur_abs_midi,
                        cur_tick,
                        cur_abs_midi,
                        bpm,
                        proj_res,
                    );
                    if wrote {
                        out.edited = true;
                    }
                    if is_drag_start {
                        self.drag = Some(DragKind::PitchPaint {
                            last_tick: cur_tick,
                            last_abs_midi: cur_abs_midi,
                            snapshot_pushed: true,
                        });
                    }
                } else if canvas_rect.contains(pos) {
                    if self.editing_note_id.is_some() {
                        self.commit_inline_edit(project, &mut out);
                    }

                    // Priority hit-test on pitch control point handles for single selected note
                    if let Some(&(hnid, hidx, _)) = pitch_handles.iter().rev().find(|(_, _, hp)| hp.distance(pos) <= 9.0) {
                        if is_drag_start {
                            self.drag = Some(DragKind::PitchPoint {
                                note_id: hnid,
                                point_idx: hidx,
                                snapshot_pushed: false,
                            });
                        }
                    } else if let Some((nid, nr)) = note_rects.iter().rev().find(|(_, nr)| nr.contains(pos)).copied() {
                        if ctrl {
                            if !self.selected.insert(nid) {
                                self.selected.remove(&nid);
                            }
                        } else if !self.selected.contains(&nid) {
                            self.selected.clear();
                            self.selected.insert(nid);
                        }
                        if let Some(n) = project.active_track().notes.iter().find(|n| n.id == nid) {
                            out.preview_midi = Some(n.tone);
                            self.last_preview_midi = n.tone;
                            self.active_key_midi = Some((n.tone, now));
                            if is_drag_start {
                                let ew = note_edge_width(nr.width());
                                if pos.x >= nr.right() - ew {
                                    self.drag = Some(DragKind::ResizeEnd {
                                        note_id: nid,
                                        orig_pos: n.pos_tick,
                                        orig_dur: n.dur_tick,
                                        start_x: pos.x,
                                        snapshot_pushed: false,
                                    });
                                } else if pos.x <= nr.left() + ew && n.dur_tick > 30 {
                                    self.drag = Some(DragKind::ResizeStart {
                                        note_id: nid,
                                        orig_pos: n.pos_tick,
                                        orig_end: n.pos_tick.saturating_add(n.dur_tick),
                                        start_x: pos.x,
                                        snapshot_pushed: false,
                                    });
                                } else {
                                    self.drag = Some(DragKind::Move {
                                        anchor_id: nid,
                                        start_pointer: pos,
                                        anchor_orig_pos: n.pos_tick,
                                        anchor_orig_dur: n.dur_tick,
                                        anchor_orig_tone: n.tone,
                                        snapshot_pushed: false,
                                    });
                                }
                            }
                        }
                    } else if self.tool == ToolMode::Pencil {
                        let empty_ex = HashSet::new();
                        let (tick, _) = snap_tick_magnetic(
                            x_to_tick(pos.x),
                            &project.active_track().notes,
                            &empty_ex,
                            project.resolution,
                            self.snap_div,
                            self.snap_enabled,
                            alt,
                            ppb,
                        );
                        let midi = y_to_midi(pos.y);
                        let dur = self.snap_ticks(project.resolution).max(240);
                        out.push_undo = true;
                        let id = project.alloc_note_id();
                        project.active_track_mut().notes.push(Note::new_default(id, tick, dur, midi, "あ".into()));
                        project.sort_active_notes();
                        self.selected.clear();
                        self.selected.insert(id);
                        out.edited = true;
                        out.preview_midi = Some(midi);
                        self.active_key_midi = Some((midi, now));
                        if is_drag_start {
                            self.drag = Some(DragKind::ResizeEnd {
                                note_id: id,
                                orig_pos: tick,
                                orig_dur: dur,
                                start_x: pos.x,
                                snapshot_pushed: true,
                            });
                        }
                    } else if self.tool == ToolMode::Select && is_drag_start {
                        let additive = ctrl || shift;
                        if !additive {
                            self.selected.clear();
                        }
                        self.box_base_selected = self.selected.clone();
                        self.drag = Some(DragKind::BoxSelect {
                            start: pos,
                            cur: pos,
                            additive,
                        });
                    } else if !ctrl && !shift {
                        self.selected.clear();
                    }
                }
            }
        }

        // Close context menu when clicking outside with primary button
        if self.context_menu_pos.is_some()
            && ui.input(|i| i.pointer.primary_pressed())
            && ui.input(|i| i.pointer.press_origin()).is_some_and(|p| !self.context_menu_rect.contains(p))
        {
            self.context_menu_pos = None;
            self.context_menu_rect = Rect::NOTHING;
        }

        // Right-click: pitch erase in PitchDraw mode, otherwise note/canvas context menu
        if self.tool == ToolMode::PitchDraw
            && (resp.clicked_by(egui::PointerButton::Secondary) || resp.drag_started_by(egui::PointerButton::Secondary))
        {
            if let Some(pos) = pointer_pos {
                if canvas_rect.contains(pos) && !is_blocked(pos) {
                    let cur_tick = x_to_tick(pos.x).max(0);
                    out.push_undo = true;
                    project.active_track_mut().erase_pitch_range(cur_tick - 15, cur_tick + 15);
                    out.edited = true;
                    if resp.drag_started_by(egui::PointerButton::Secondary) {
                        self.drag = Some(DragKind::PitchErase {
                            last_tick: cur_tick,
                            snapshot_pushed: true,
                        });
                    }
                }
            }
        } else if self.tool != ToolMode::PitchDraw && resp.clicked_by(egui::PointerButton::Secondary) {
            if let Some(pos) = pointer_pos {
                if canvas_rect.contains(pos) && !blocked_contains(&self.blocked_rects, pos) {
                    if let Some((nid, _)) = note_rects.iter().rev().find(|(_, nr)| nr.contains(pos)).copied() {
                        if !self.selected.contains(&nid) {
                            self.selected.clear();
                            self.selected.insert(nid);
                        }
                        self.context_menu_pos = Some(pos);
                        self.context_menu_on_note = true;
                    } else {
                        self.context_menu_pos = Some(pos);
                        self.context_menu_on_note = false;
                    }
                }
            }
        }

        // 拖拽进行中（PianoKey 由上面 primary_down 分支独立驱动）
        if let Some(drag_state) = self.drag.filter(|d| !matches!(d, DragKind::PianoKey { .. })) {
            let primary_drag = resp.dragged_by(egui::PointerButton::Primary);
            let secondary_drag = resp.dragged_by(egui::PointerButton::Secondary);
            if primary_drag || secondary_drag {
                if let Some(pos) = pointer_pos {
                    match drag_state {
                        DragKind::PitchPaint { last_tick, last_abs_midi, snapshot_pushed } if primary_drag => {
                            let cur_tick = x_to_tick(pos.x).max(0);
                            let cur_abs_midi = y_to_abs_midi(pos.y);
                            let proj_res = project.resolution;
                            if !snapshot_pushed {
                                out.push_undo = true;
                            }
                            let wrote = apply_piano_pitch_stroke(
                                project.active_track_mut(),
                                last_tick,
                                last_abs_midi,
                                cur_tick,
                                cur_abs_midi,
                                bpm,
                                proj_res,
                            );
                            if wrote {
                                out.edited = true;
                            }
                            self.drag = Some(DragKind::PitchPaint {
                                last_tick: cur_tick,
                                last_abs_midi: cur_abs_midi,
                                snapshot_pushed: true,
                            });
                        }
                        DragKind::PitchErase { last_tick, snapshot_pushed } if secondary_drag => {
                            let cur_tick = x_to_tick(pos.x).max(0);
                            if !snapshot_pushed {
                                out.push_undo = true;
                            }
                            project.active_track_mut().erase_pitch_range(last_tick, cur_tick);
                            out.edited = true;
                            self.drag = Some(DragKind::PitchErase {
                                last_tick: cur_tick,
                                snapshot_pushed: true,
                            });
                        }
                        DragKind::PitchPoint { note_id, point_idx, snapshot_pushed } if primary_drag && pos.x.is_finite() && pos.y.is_finite() => {
                            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                            let note_bpm = project
                                .active_track()
                                .notes
                                .iter()
                                .find(|n| n.id == note_id)
                                .map(|n| project.bpm_at_tick(n.pos_tick))
                                .unwrap_or(bpm);
                            let t_to_ms = 60000.0 / (note_bpm.max(20.0) * res);
                            if let Some(n) = project.active_track_mut().notes.iter_mut().find(|n| n.id == note_id) {
                                if let Some(pt) = n.pitch_points.get_mut(point_idx) {
                                    let note_dur_ms = (n.dur_tick as f32 * t_to_ms).max(40.0);
                                    let rel_tick = ((pos.x - canvas_rect.left() + sx) / ppb) * res - n.pos_tick as f32;
                                    let next_x = (rel_tick * t_to_ms).clamp(-400.0, note_dur_ms + 400.0);
                                    let y_center = midi_to_y(n.tone) + rh * 0.5;
                                    let mut next_y = ((y_center - pos.y) / rh * 100.0).clamp(-1200.0, 1200.0);
                                    if !alt && next_y.abs() <= 8.0 {
                                        next_y = 0.0;
                                    }
                                    if !snapshot_pushed {
                                        out.push_undo = true;
                                        self.drag = Some(DragKind::PitchPoint {
                                            note_id,
                                            point_idx,
                                            snapshot_pushed: true,
                                        });
                                    }
                                    pt.x_ms = next_x;
                                    pt.y_cents = next_y;
                                    if point_idx == 0 && next_y.abs() > 1.0 {
                                        n.snap_first = false;
                                    }
                                    out.edited = true;
                                }
                            }
                        }
                        DragKind::Scrub if primary_drag => {
                            let tick = x_to_tick(pos.x).max(0);
                            out.scrub_ms = Some(project.tick_to_ms(tick));
                        }
                        DragKind::HScroll { start_x, orig_scroll_x, thumb_travel, max_scroll_x } if primary_drag => {
                            if thumb_travel > 1.0 {
                                let dx = pos.x - start_x;
                                self.scroll_x = (orig_scroll_x + (dx / thumb_travel) * max_scroll_x).clamp(0.0, max_scroll_x);
                                out.user_scrolled_h = true;
                            }
                        }
                        DragKind::BoxSelect { start, additive, .. } if primary_drag => {
                            let sel_rect = Rect::from_two_pos(start, pos).intersect(canvas_rect);
                            if additive {
                                self.selected = self.box_base_selected.clone();
                            } else {
                                self.selected.clear();
                            }
                            for n in &project.active_track().notes {
                                let nx0 = tick_to_x(n.pos_tick);
                                let nx1 = tick_to_x(n.pos_tick + n.dur_tick).max(nx0 + 6.0);
                                let ny0 = midi_to_y(n.tone) + 1.5;
                                let ny1 = ny0 + rh - 3.0;
                                let nr = Rect::from_min_max(Pos2::new(nx0, ny0), Pos2::new(nx1, ny1));
                                if nr.intersects(sel_rect) {
                                    self.selected.insert(n.id);
                                }
                            }
                            self.drag = Some(DragKind::BoxSelect {
                                start,
                                cur: pos,
                                additive,
                            });
                        }
                        DragKind::Move {
                            anchor_id,
                            start_pointer,
                            anchor_orig_pos,
                            anchor_orig_dur,
                            anchor_orig_tone,
                            snapshot_pushed,
                        } if primary_drag && pos.x.is_finite() && pos.y.is_finite() && ppb > 1.0 && rh > 1.0 => {
                            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                            let dx = pos.x - start_pointer.x;
                            let dy = pos.y - start_pointer.y;
                            let d_tick_raw = ((dx / ppb) * res).round() as i64;
                            let raw_start = anchor_orig_pos.saturating_add(d_tick_raw).max(0);
                            let raw_end = raw_start.saturating_add(anchor_orig_dur.max(0));
                            let mut excl = self.selected.clone();
                            excl.insert(anchor_id);
                            let proj_res = project.resolution;
                            let (s_start, g_start) = snap_tick_magnetic(
                                raw_start,
                                &project.active_track().notes,
                                &excl,
                                proj_res,
                                self.snap_div,
                                self.snap_enabled,
                                alt,
                                ppb,
                            );
                            let (s_end, g_end) = snap_tick_magnetic(
                                raw_end,
                                &project.active_track().notes,
                                &excl,
                                proj_res,
                                self.snap_div,
                                self.snap_enabled,
                                alt,
                                ppb,
                            );
                            let (new_anchor_pos, guide) = if (s_end - raw_end).abs() < (s_start - raw_start).abs() {
                                ((s_end.saturating_sub(anchor_orig_dur.max(0))).max(0), g_end)
                            } else {
                                (s_start.max(0), g_start)
                            };
                            self.snap_guide_tick = guide;

                            let d_midi = -(dy / rh).round() as i32;
                            let new_anchor_tone = (anchor_orig_tone + d_midi).clamp(MIN_MIDI, MAX_MIDI);

                            let anchor_info = project
                                .active_track()
                                .notes
                                .iter()
                                .find(|n| n.id == anchor_id)
                                .map(|n| (n.pos_tick, n.tone));
                            if let Some((cur_pos, cur_tone)) = anchor_info {
                                let mut delta_tick = new_anchor_pos.saturating_sub(cur_pos);
                                let mut delta_midi = new_anchor_tone - cur_tone;
                                // Preserve relative spacing when moving multiple notes together
                                let mut min_pos = i64::MAX;
                                let mut min_tone = i32::MAX;
                                let mut max_tone = i32::MIN;
                                for n in &project.active_track().notes {
                                    if excl.contains(&n.id) {
                                        min_pos = min_pos.min(n.pos_tick);
                                        min_tone = min_tone.min(n.tone);
                                        max_tone = max_tone.max(n.tone);
                                    }
                                }
                                if min_pos < i64::MAX {
                                    delta_tick = delta_tick.max(-min_pos);
                                    delta_midi = delta_midi.clamp(MIN_MIDI - min_tone, MAX_MIDI - max_tone);
                                }
                                if delta_tick != 0 || delta_midi != 0 {
                                    if !snapshot_pushed {
                                        out.push_undo = true;
                                        self.drag = Some(DragKind::Move {
                                            anchor_id,
                                            start_pointer,
                                            anchor_orig_pos,
                                            anchor_orig_dur,
                                            anchor_orig_tone,
                                            snapshot_pushed: true,
                                        });
                                    }
                                    for n in &mut project.active_track_mut().notes {
                                        if excl.contains(&n.id) {
                                            n.pos_tick = n.pos_tick.saturating_add(delta_tick).max(0);
                                            n.tone = (n.tone + delta_midi).clamp(MIN_MIDI, MAX_MIDI);
                                        }
                                    }
                                    let new_tone_actual = cur_tone + delta_midi;
                                    if delta_midi != 0 && new_tone_actual != self.last_preview_midi {
                                        out.preview_midi = Some(new_tone_actual);
                                        self.last_preview_midi = new_tone_actual;
                                        self.active_key_midi = Some((new_tone_actual, now));
                                    }
                                    out.edited = true;
                                }
                            }
                        }
                        DragKind::ResizeEnd {
                            note_id,
                            orig_pos,
                            orig_dur,
                            start_x,
                            snapshot_pushed,
                        } if primary_drag && pos.x.is_finite() && ppb > 1.0 => {
                            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                            let dx = pos.x - start_x;
                            let d_tick = ((dx / ppb) * res).round() as i64;
                            let raw_end = orig_pos.saturating_add(orig_dur).saturating_add(d_tick);
                            let mut excl = HashSet::new();
                            excl.insert(note_id);
                            let proj_res = project.resolution;
                            let min_dur = if self.snap_enabled && !alt && self.snap_div > 0 {
                                (self.snap_ticks(proj_res) / 2).clamp(15, 60)
                            } else {
                                5
                            };
                            let (snapped_end, guide) = snap_tick_magnetic(
                                raw_end,
                                &project.active_track().notes,
                                &excl,
                                proj_res,
                                self.snap_div,
                                self.snap_enabled,
                                alt,
                                ppb,
                            );
                            let target_end = snapped_end.max(orig_pos.saturating_add(min_dur));
                            let target_dur = target_end.saturating_sub(orig_pos).max(min_dur);
                            self.snap_guide_tick = guide.map(|_| target_end);
                            if let Some(n) = project.active_track_mut().notes.iter_mut().find(|n| n.id == note_id) {
                                if n.dur_tick != target_dur {
                                    if !snapshot_pushed {
                                        out.push_undo = true;
                                        self.drag = Some(DragKind::ResizeEnd {
                                            note_id,
                                            orig_pos,
                                            orig_dur,
                                            start_x,
                                            snapshot_pushed: true,
                                        });
                                    }
                                    n.dur_tick = target_dur;
                                    out.edited = true;
                                }
                            }
                        }
                        DragKind::ResizeStart {
                            note_id,
                            orig_pos,
                            orig_end,
                            start_x,
                            snapshot_pushed,
                        } if primary_drag && pos.x.is_finite() && ppb > 1.0 => {
                            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                            let dx = pos.x - start_x;
                            let d_tick = ((dx / ppb) * res).round() as i64;
                            let raw_start = orig_pos.saturating_add(d_tick).max(0);
                            let mut excl = HashSet::new();
                            excl.insert(note_id);
                            let proj_res = project.resolution;
                            let min_dur = if self.snap_enabled && !alt && self.snap_div > 0 {
                                (self.snap_ticks(proj_res) / 2).clamp(15, 60)
                            } else {
                                5
                            };
                            let (snapped_start, guide) = snap_tick_magnetic(
                                raw_start,
                                &project.active_track().notes,
                                &excl,
                                proj_res,
                                self.snap_div,
                                self.snap_enabled,
                                alt,
                                ppb,
                            );
                            let target_start = snapped_start.clamp(0, orig_end.saturating_sub(min_dur).max(0));
                            let target_dur = orig_end.saturating_sub(target_start).max(min_dur);
                            self.snap_guide_tick = guide.map(|_| target_start);
                            if let Some(n) = project.active_track_mut().notes.iter_mut().find(|n| n.id == note_id) {
                                if n.pos_tick != target_start || n.dur_tick != target_dur {
                                    if !snapshot_pushed {
                                        out.push_undo = true;
                                        self.drag = Some(DragKind::ResizeStart {
                                            note_id,
                                            orig_pos,
                                            orig_end,
                                            start_x,
                                            snapshot_pushed: true,
                                        });
                                    }
                                    n.pos_tick = target_start;
                                    n.dur_tick = target_dur;
                                    out.edited = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if resp.drag_stopped() || (!primary_drag && !secondary_drag) {
                if matches!(drag_state, DragKind::Move { .. } | DragKind::ResizeStart { .. }) {
                    project.sort_active_notes();
                }
                if let DragKind::PitchPoint { note_id, .. } = drag_state {
                    if let Some(n) = project.active_track_mut().notes.iter_mut().find(|n| n.id == note_id) {
                        n.pitch_points.sort_by(|a, b| a.x_ms.total_cmp(&b.x_ms));
                    }
                }
                if matches!(drag_state, DragKind::BoxSelect { .. }) {
                    self.box_base_selected.clear();
                }
                self.drag = None;
                self.snap_guide_tick = None;
                self.last_preview_midi = -1;
            }
        }

        // Render active marquee selection rectangle
        if let Some(DragKind::BoxSelect { start, cur, .. }) = self.drag {
            let sel_rect = Rect::from_two_pos(start, cur).intersect(canvas_rect);
            cp.rect_filled(sel_rect, CornerRadius::same(2), Color32::from_rgba_unmultiplied(86, 144, 156, 38));
            cp.rect_stroke(
                sel_rect,
                CornerRadius::same(2),
                Stroke::new(1.0_f32, Color32::from_rgb(110, 190, 206)),
                StrokeKind::Inside,
            );
        }

        // ── Right-click Note / Canvas Context Menu ──
        if let Some(mpos) = self.context_menu_pos {
            let screen = ui.ctx().screen_rect();
            let menu_w = 190.0_f32;
            let approx_h = if self.context_menu_on_note { 295.0_f32 } else { 98.0_f32 };
            let clamped = Pos2::new(
                mpos.x.min((screen.right() - menu_w - 6.0).max(screen.left())),
                mpos.y.min((screen.bottom() - approx_h - 6.0).max(screen.top())),
            );
            let click_tick = self.quantize_tick(x_to_tick(mpos.x), project.resolution);
            let click_midi = y_to_midi(mpos.y);
            let on_note = self.context_menu_on_note;
            let sel_cnt = self.selected.len();
            let has_clip = !self.clipboard.is_empty();
            let single_info = if sel_cnt == 1 {
                let id = *self.selected.iter().next().unwrap();
                project
                    .active_track()
                    .notes
                    .iter()
                    .find(|n| n.id == id)
                    .map(|n| (id, n.lyric.clone(), n.tone))
            } else {
                None
            };
            let mut close_menu = false;
            let area_resp = egui::Area::new(egui::Id::new("piano_note_ctx_menu"))
                .fixed_pos(clamped)
                .order(egui::Order::Tooltip)
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(theme_bg_panel())
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(76, 80, 89)))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(egui::Margin::same(5))
                        .show(ui, |ui| {
                            ui.set_min_width(menu_w - 10.0);
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
                            let menu_btn = |ui: &mut egui::Ui, label: &str, enabled: bool, color: Color32| {
                                ui.add_enabled(
                                    enabled,
                                    egui::Button::new(RichText::new(label).size(11.5).color(if enabled { color } else { Color32::from_rgb(96, 100, 110) }))
                                        .fill(Color32::TRANSPARENT)
                                        .min_size(Vec2::new(menu_w - 14.0, 22.0)),
                                )
                            };
                            let fg = Color32::from_rgb(220, 224, 230);
                            if on_note {
                                let hdr = if let Some((_, ref lyr, tone)) = single_info {
                                    format!("{} · {}", lyr, midi_to_name(tone))
                                } else {
                                    format!("{sel_cnt} notes")
                                };
                                ui.label(RichText::new(hdr).monospace().size(10.0).color(Color32::from_rgb(122, 168, 180)));
                                ui.separator();

                                if let Some((id, ref lyr, _)) = single_info {
                                    if menu_btn(ui, tr(lang, "Edit Lyric  F2", "编辑歌词  F2", "歌詞編集  F2"), true, fg).clicked() {
                                        self.start_inline_edit(id, lyr);
                                        close_menu = true;
                                    }
                                }
                                if menu_btn(ui, tr(lang, "Play Selected", "试听选中", "選択再生"), sel_cnt > 0, Color32::from_rgb(110, 190, 206)).clicked() {
                                    out.play_selected = true;
                                    close_menu = true;
                                }
                                ui.separator();
                                if menu_btn(ui, tr(lang, "Cut  Ctrl+X", "剪切  Ctrl+X", "切り取り  Ctrl+X"), sel_cnt > 0, fg).clicked() {
                                    out.push_undo = true;
                                    self.cut_selected(project);
                                    out.edited = true;
                                    close_menu = true;
                                }
                                if menu_btn(ui, tr(lang, "Copy  Ctrl+C", "复制  Ctrl+C", "コピー  Ctrl+C"), sel_cnt > 0, fg).clicked() {
                                    self.copy_selected(project);
                                    close_menu = true;
                                }
                                if menu_btn(ui, tr(lang, "Paste  Ctrl+V", "粘贴  Ctrl+V", "貼付  Ctrl+V"), has_clip, fg).clicked() {
                                    out.push_undo = true;
                                    self.paste_at_tick(project, click_tick);
                                    out.edited = true;
                                    close_menu = true;
                                }
                                if menu_btn(ui, tr(lang, "Duplicate  Ctrl+D", "复制并后接  Ctrl+D", "複製  Ctrl+D"), sel_cnt > 0, fg).clicked() {
                                    out.push_undo = true;
                                    self.duplicate_selected(project);
                                    out.edited = true;
                                    close_menu = true;
                                }
                                if menu_btn(ui, tr(lang, "Split in Half", "一分为二", "2分割"), sel_cnt > 0, fg).clicked() {
                                    out.push_undo = true;
                                    if self.split_selected(project) > 0 {
                                        out.edited = true;
                                    }
                                    close_menu = true;
                                }
                                ui.separator();
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(tr(lang, "Pitch", "移调", "移調")).size(10.5).color(Color32::from_rgb(150, 156, 166)));
                                    for (delta, lbl) in [(-12, "-8v"), (-1, "-1"), (1, "+1"), (12, "+8v")] {
                                        if ui.add(egui::Button::new(RichText::new(lbl).monospace().size(10.0)).min_size(Vec2::new(30.0, 20.0))).clicked() {
                                            out.push_undo = true;
                                            let sel = &self.selected;
                                            for n in &mut project.active_track_mut().notes {
                                                if sel.contains(&n.id) {
                                                    n.tone = (n.tone + delta).clamp(MIN_MIDI, MAX_MIDI);
                                                }
                                            }
                                            out.edited = true;
                                            close_menu = true;
                                        }
                                    }
                                });
                                if menu_btn(ui, tr(lang, "Reset Pitch / Vib", "重置音高 / 颤音", "ピッチ/ビブ初期化"), sel_cnt > 0, fg).clicked() {
                                    out.push_undo = true;
                                    let sel = &self.selected;
                                    for n in &mut project.active_track_mut().notes {
                                        if sel.contains(&n.id) {
                                            n.pitch_points = Note::default_pitch_points();
                                            n.vibrato = crate::project::Vibrato::default();
                                        }
                                    }
                                    out.edited = true;
                                    close_menu = true;
                                }
                                ui.separator();
                                if menu_btn(ui, tr(lang, "Select All  Ctrl+A", "全选  Ctrl+A", "すべて選択  Ctrl+A"), true, fg).clicked() {
                                    self.select_all(project);
                                    close_menu = true;
                                }
                                if menu_btn(ui, tr(lang, "Delete  Del", "删除  Del", "削除  Del"), sel_cnt > 0, Color32::from_rgb(220, 118, 118)).clicked() {
                                    out.push_undo = true;
                                    let sel = &self.selected;
                                    project.active_track_mut().notes.retain(|n| !sel.contains(&n.id));
                                    self.selected.clear();
                                    out.edited = true;
                                    close_menu = true;
                                }
                            } else {
                                if menu_btn(ui, tr(lang, "Add Note Here", "在此添加音符", "ここにノート追加"), true, fg).clicked() {
                                    let dur = self.snap_ticks(project.resolution).max(240);
                                    out.push_undo = true;
                                    let id = project.alloc_note_id();
                                    project.active_track_mut().notes.push(Note::new_default(id, click_tick, dur, click_midi, "あ".into()));
                                    project.sort_active_notes();
                                    self.selected.clear();
                                    self.selected.insert(id);
                                    out.edited = true;
                                    out.preview_midi = Some(click_midi);
                                    self.active_key_midi = Some((click_midi, now));
                                    close_menu = true;
                                }
                                if menu_btn(ui, tr(lang, "Paste Here  Ctrl+V", "粘贴到此  Ctrl+V", "ここに貼付  Ctrl+V"), has_clip, fg).clicked() {
                                    out.push_undo = true;
                                    self.paste_at_tick(project, click_tick);
                                    out.edited = true;
                                    close_menu = true;
                                }
                                ui.separator();
                                if menu_btn(ui, tr(lang, "Select All  Ctrl+A", "全选  Ctrl+A", "すべて選択  Ctrl+A"), true, fg).clicked() {
                                    self.select_all(project);
                                    close_menu = true;
                                }
                            }
                        });
                });
            self.context_menu_rect = area_resp.response.rect;
            if close_menu {
                self.context_menu_pos = None;
                self.context_menu_rect = Rect::NOTHING;
            }
        }

        // ── 行内歌词编辑浮窗 ──
        if let Some(edit_id) = self.editing_note_id {
            if let Some(note_idx) = project.active_track().notes.iter().position(|n| n.id == edit_id) {
                let x0 = tick_to_x(project.active_track().notes[note_idx].pos_tick);
                let y0 = midi_to_y(project.active_track().notes[note_idx].tone);
                let clamped_x = x0.clamp(canvas_rect.left(), (canvas_rect.right() - 120.0).max(canvas_rect.left()));
                let clamped_y = y0.clamp(canvas_rect.top(), (canvas_rect.bottom() - 32.0).max(canvas_rect.top()));
                let just_focused = self.request_edit_focus;
                let mut commit = false;
                let mut cancel = false;
                let mut tab_dir: i32 = 0;

                egui::Area::new(egui::Id::new("inline_lyric_editor"))
                    .fixed_pos(Pos2::new(clamped_x, clamped_y))
                    .order(egui::Order::Foreground)
                    .show(ui.ctx(), |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgb(15, 23, 42))
                            .stroke(Stroke::new(1.5_f32, Color32::from_rgb(56, 189, 248)))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(egui::Margin::symmetric(6, 3))
                            .show(ui, |ui| {
                                let te = egui::TextEdit::singleline(&mut self.editing_text)
                                    .desired_width(96.0)
                                    .lock_focus(true)
                                    .font(FontId::proportional(13.0));
                                let mut output = te.show(ui);
                                let r = output.response;
                                if just_focused {
                                    r.request_focus();
                                    let len = self.editing_text.chars().count();
                                    output.state.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                                        egui::text::CCursor::new(0),
                                        egui::text::CCursor::new(len),
                                    )));
                                    output.state.store(ui.ctx(), r.id);
                                    self.request_edit_focus = false;
                                } else if ui.input(|i| i.key_pressed(Key::Escape)) {
                                    cancel = true;
                                } else if ui.input(|i| i.key_pressed(Key::Tab)) {
                                    tab_dir = if ui.input(|i| i.modifiers.shift) { -1 } else { 1 };
                                    commit = true;
                                } else if ui.input(|i| i.key_pressed(Key::Enter)) {
                                    commit = true;
                                } else if r.lost_focus() {
                                    commit = true;
                                }
                            });
                    });
                if cancel {
                    self.editing_note_id = None;
                } else if commit {
                    self.commit_inline_edit(project, &mut out);
                    if tab_dir != 0 {
                        let notes = &project.active_track().notes;
                        let target_idx = if tab_dir > 0 {
                            note_idx + 1
                        } else {
                            note_idx.wrapping_sub(1)
                        };
                        if let Some(next_note) = notes.get(target_idx) {
                            let nid = next_note.id;
                            let nly = next_note.lyric.clone();
                            self.start_inline_edit(nid, &nly);
                        }
                    }
                }
            } else {
                self.editing_note_id = None;
            }
        }

        out
    }

    fn commit_inline_edit(&mut self, project: &mut Project, out: &mut PianoRollOutput) {
        if let Some(id) = self.editing_note_id.take() {
            let trimmed = self.editing_text.trim().to_string();
            if !trimmed.is_empty() {
                if let Some(n) = project.active_track_mut().notes.iter_mut().find(|n| n.id == id) {
                    if n.lyric != trimmed {
                        out.push_undo = true;
                        n.lyric = trimmed;
                        n.phoneme.clear();
                        out.edited = true;
                    }
                }
            }
        }
    }
}

fn blocked_contains(rects: &[Rect], p: Pos2) -> bool {
    rects.iter().any(|r| r.contains(p))
}

/// 将钢琴窗直绘绝对音高笔画转换为相对于基础音高曲线的 5-tick 偏移量并写入音轨
fn apply_piano_pitch_stroke(
    track: &mut Track,
    t0: i64,
    midi0: f32,
    t1: i64,
    midi1: f32,
    bpm: f32,
    resolution: i64,
) -> bool {
    let g = PITCH_GRID_TICKS as f32;
    let q0 = ((t0 as f32 / g).round() as i64 * PITCH_GRID_TICKS).max(0);
    let q1 = ((t1 as f32 / g).round() as i64 * PITCH_GRID_TICKS).max(0);
    let (ta, ma, tb, mb) = if q0 <= q1 {
        (q0, midi0, q1, midi1)
    } else {
        (q1, midi1, q0, midi0)
    };

    let mut writes: Vec<(i64, f32)> = Vec::new();
    let mut t = ta;
    while t <= tb {
        if let Some(base_abs) = base_abs_pitch_cents_at_tick(track, t, bpm, resolution) {
            let target_midi = if tb == ta {
                mb
            } else {
                ma + (mb - ma) * ((t - ta) as f32 / (tb - ta) as f32)
            };
            let dev = (target_midi * 100.0 - base_abs).clamp(-1200.0, 1200.0);
            writes.push((t, dev));
        }
        t += PITCH_GRID_TICKS;
    }
    if writes.is_empty() {
        return false;
    }
    let first_w = writes.first().unwrap().0;
    let last_w = writes.last().unwrap().0;
    if first_w >= PITCH_GRID_TICKS {
        track.pitch_curve.entry(first_w - PITCH_GRID_TICKS).or_insert(0.0);
    }
    track.pitch_curve.entry(last_w + PITCH_GRID_TICKS).or_insert(0.0);
    for (k, v) in writes {
        track.pitch_curve.insert(k, v);
    }
    true
}
