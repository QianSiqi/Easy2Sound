// 底部时间对齐参数编辑轨（动态/辅音/气声/张力/性别/颤音/直绘音高，支持自由画笔、直线斜坡与右键复位）
use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Margin, Pos2, Rect, RichText, Sense,
    Stroke, StrokeKind, Vec2,
};

use crate::theme::*;
use crate::i18n::{tr, Lang};
use crate::pianoroll::{PianoRollState, KEYBOARD_W};
use crate::project::{is_sil_note, tick_to_ms, Note, Project, Track};
use crate::synth::eval_connected_total_pitch_cents;

const ACCENT_PITCH: Color32 = Color32::from_rgb(214, 152, 74);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ParamTool {
    Brush,
    Line,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    Dynamics,
    Velocity,
    Breath,
    Tension,
    Gender,
    Vibrato,
    Pitch,
}

impl ParamKind {
    pub const ALL: [ParamKind; 7] = [
        ParamKind::Dynamics,
        ParamKind::Velocity,
        ParamKind::Breath,
        ParamKind::Tension,
        ParamKind::Gender,
        ParamKind::Vibrato,
        ParamKind::Pitch,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ParamKind::Dynamics => "DYN",
            ParamKind::Velocity => "VEL",
            ParamKind::Breath => "BRE",
            ParamKind::Tension => "TEN",
            ParamKind::Gender => "GEN",
            ParamKind::Vibrato => "VIB",
            ParamKind::Pitch => "PIT",
        }
    }

    pub fn accent(self) -> Color32 {
        match self {
            ParamKind::Dynamics => Color32::from_rgb(88, 148, 164),
            ParamKind::Velocity => Color32::from_rgb(122, 132, 176),
            ParamKind::Breath => Color32::from_rgb(90, 152, 140),
            ParamKind::Tension => Color32::from_rgb(176, 108, 104),
            ParamKind::Gender => Color32::from_rgb(146, 122, 172),
            ParamKind::Vibrato => Color32::from_rgb(98, 156, 122),
            ParamKind::Pitch => Color32::from_rgb(214, 152, 74),
        }
    }

    pub fn range_and_default(self) -> (f32, f32, f32) {
        match self {
            ParamKind::Dynamics => (0.0, 200.0, 100.0),
            ParamKind::Velocity => (20.0, 200.0, 100.0),
            ParamKind::Breath => (0.0, 100.0, 0.0),
            ParamKind::Tension => (-100.0, 100.0, 0.0),
            ParamKind::Gender => (-300.0, 300.0, 0.0),
            ParamKind::Vibrato => (0.0, 120.0, 0.0),
            ParamKind::Pitch => (-400.0, 400.0, 0.0),
        }
    }

    pub fn get(self, n: &Note) -> f32 {
        match self {
            ParamKind::Dynamics => n.dynamics,
            ParamKind::Velocity => n.velocity,
            ParamKind::Breath => (n.breath_hb - 100.0).clamp(0.0, 100.0),
            ParamKind::Tension => n.tension_ht,
            ParamKind::Gender => n.gender_g,
            ParamKind::Vibrato => if n.vibrato.end_pct > n.vibrato.start_pct { n.vibrato.depth_cents } else { 0.0 },
            ParamKind::Pitch => n.pitch_points.first().map(|p| p.y_cents).unwrap_or(0.0),
        }
    }

    pub fn set(self, n: &mut Note, val: f32) {
        let (lo, hi, _) = self.range_and_default();
        let v = val.clamp(lo, hi);
        match self {
            ParamKind::Dynamics => n.dynamics = v,
            ParamKind::Velocity => n.velocity = v,
            ParamKind::Breath => n.breath_hb = 100.0 + v,
            ParamKind::Tension => n.tension_ht = v,
            ParamKind::Gender => n.gender_g = v,
            ParamKind::Vibrato => {
                n.vibrato.depth_cents = v;
                n.vibrato.start_pct = if v > 1.0 {
                    if n.vibrato.end_pct - n.vibrato.start_pct < 20.0 { 40.0 } else { n.vibrato.start_pct }
                } else {
                    100.0
                };
                n.vibrato.end_pct = if v > 1.0 { 100.0 } else { 100.0 };
                n.vibrato.length_pct = n.vibrato.end_pct - n.vibrato.start_pct;
            }
            ParamKind::Pitch => {
                if n.pitch_points.is_empty() {
                    n.pitch_points = Note::default_pitch_points();
                }
                n.pitch_points[0].y_cents = v;
                if v.abs() > 1.0 {
                    n.snap_first = false;
                }
            }
        }
    }

    pub fn reset(self, n: &mut Note) {
        let (_, _, def) = self.range_and_default();
        match self {
            ParamKind::Pitch => {
                n.pitch_points = Note::default_pitch_points();
                n.snap_first = true;
            }
            _ => self.set(n, def),
        }
    }

    fn format_short(self, val: f32) -> String {
        match self {
            ParamKind::Dynamics => format!("DYN {:.0}", val),
            ParamKind::Velocity => format!("VEL {:.0}", val),
            ParamKind::Breath => format!("BRE {:.0}", val),
            ParamKind::Tension => format!("Ht {:+.0}", val),
            ParamKind::Gender => format!("g {:+.0}", val),
            ParamKind::Vibrato => format!("VIB {:.0}c", val),
            ParamKind::Pitch => format!("PIT {:+.0}c", val),
        }
    }

    fn format_bar_val(self, val: f32) -> String {
        match self {
            ParamKind::Dynamics | ParamKind::Velocity | ParamKind::Breath => format!("{:.0}", val),
            ParamKind::Tension | ParamKind::Gender => format!("{:+.0}", val),
            ParamKind::Vibrato => format!("{:.0}c", val),
            ParamKind::Pitch => format!("{:+.0}c", val),
        }
    }

    fn curve_ref(self, track: &Track) -> Option<&std::collections::BTreeMap<i64, f32>> {
        match self {
            ParamKind::Dynamics => Some(&track.dyn_curve),
            ParamKind::Breath => Some(&track.bre_curve),
            ParamKind::Tension => Some(&track.ten_curve),
            ParamKind::Gender => Some(&track.gen_curve),
            _ => None,
        }
    }

    fn curve_mut(self, track: &mut Track) -> Option<&mut std::collections::BTreeMap<i64, f32>> {
        match self {
            ParamKind::Dynamics => Some(&mut track.dyn_curve),
            ParamKind::Breath => Some(&mut track.bre_curve),
            ParamKind::Tension => Some(&mut track.ten_curve),
            ParamKind::Gender => Some(&mut track.gen_curve),
            _ => None,
        }
    }

    fn has_edits(self, track: &Track) -> bool {
        if self == ParamKind::Pitch {
            return !track.pitch_curve.is_empty()
                || track.notes.iter().any(|n| !is_sil_note(n) && n.pitch_points.iter().any(|p| p.y_cents.abs() > 0.5));
        }
        if self.curve_ref(track).is_some_and(|c| !c.is_empty()) {
            return true;
        }
        let (_, _, def) = self.range_and_default();
        track.notes.iter().any(|n| !is_sil_note(n) && (self.get(n) - def).abs() > 0.5)
    }
}

pub struct ParamLaneState {
    pub active: ParamKind,
    pub tool: ParamTool,
    pub pitch_range_cents: f32,
    pub height: f32,
    snapshot_pushed: bool,
    last_drag_tick: Option<i64>,
    last_drag_val: Option<f32>,
    line_anchor: Option<(i64, f32, Pos2)>,
}

impl Default for ParamLaneState {
    fn default() -> Self {
        Self {
            active: ParamKind::Dynamics,
            tool: ParamTool::Brush,
            pitch_range_cents: 400.0,
            height: 176.0,
            snapshot_pushed: false,
            last_drag_tick: None,
            last_drag_val: None,
            line_anchor: None,
        }
    }
}

pub struct ParamLaneOutput {
    pub edited: bool,
    pub push_undo: bool,
    pub switch_to_pitch_draw: bool,
    pub trigger_auto_pitch: bool,
}

fn apply_ramp_to_notes(track: &mut Track, kind: ParamKind, t0: i64, v0: f32, t1: i64, v1: f32) -> bool {
    let mut changed = false;
    if t0 == t1 {
        if let Some(note) = track.notes.iter_mut().find(|n| !is_sil_note(n) && t0 >= n.pos_tick && t0 <= n.pos_tick + n.dur_tick) {
            kind.set(note, v0);
            changed = true;
        }
        return changed;
    }
    let lo_t = t0.min(t1);
    let hi_t = t0.max(t1);
    let span = (t1 - t0) as f32;
    for note in &mut track.notes {
        if is_sil_note(note) { continue; }
        let n_end = note.pos_tick + note.dur_tick;
        if n_end < lo_t || note.pos_tick > hi_t {
            continue;
        }
        let mid = note.pos_tick + note.dur_tick / 2;
        let u = ((mid - t0) as f32 / span).clamp(0.0, 1.0);
        kind.set(note, v0 + (v1 - v0) * u);
        changed = true;
    }
    changed
}

fn param_tool_icon_btn(ui: &mut egui::Ui, tool: ParamTool, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(32.0, 26.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    let bg = if active {
        Color32::from_rgb(46, 68, 74)
    } else if hovered {
        Color32::from_rgb(56, 60, 68)
    } else {
        Color32::TRANSPARENT
    };
    let border = if active {
        Color32::from_rgb(86, 144, 156)
    } else if hovered {
        Color32::from_rgb(76, 80, 89)
    } else {
        Color32::from_rgb(54, 57, 64)
    };
    p.rect_filled(rect, CornerRadius::same(3), bg);
    p.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, border), StrokeKind::Inside);

    let fg = if active {
        Color32::from_rgb(228, 232, 238)
    } else if hovered {
        Color32::from_rgb(205, 210, 218)
    } else {
        Color32::from_rgb(148, 154, 164)
    };
    let c = rect.center();
    match tool {
        ParamTool::Brush => {
            // Freehand smooth wave brush stroke
            let pts: Vec<Pos2> = (0..=8)
                .map(|i| {
                    let u = i as f32 / 8.0;
                    let x = c.x - 8.0 + u * 16.0;
                    let y = c.y - (u * std::f32::consts::TAU).sin() * 4.2;
                    Pos2::new(x, y)
                })
                .collect();
            p.add(egui::Shape::line(pts, Stroke::new(2.0_f32, fg)));
        }
        ParamTool::Line => {
            // Diagonal ramp line with endpoint dots
            let a = Pos2::new(c.x - 7.2, c.y + 5.2);
            let b = Pos2::new(c.x + 7.2, c.y - 5.2);
            p.line_segment([a, b], Stroke::new(1.9_f32, fg));
            p.circle_filled(a, 2.4, fg);
            p.circle_filled(b, 2.4, fg);
        }
    }
    resp
}

impl ParamLaneState {
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        project: &mut Project,
        piano: &PianoRollState,
        playhead_ms: f32,
        lang: Lang,
    ) -> ParamLaneOutput {
        let mut out = ParamLaneOutput {
            edited: false,
            push_undo: false,
            switch_to_pitch_draw: false,
            trigger_auto_pitch: false,
        };

        // 顶部 32px 参数选择与绘图工具条
        egui::Frame::new()
            .fill(theme_bg_subbar())
            .stroke(Stroke::new(1.0_f32, theme_border()))
            .inner_margin(Margin::symmetric(8, 3))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
                ui.horizontal(|ui| {
                    for kind in ParamKind::ALL {
                        let active = self.active == kind;
                        let col = kind.accent();
                        let edited = kind.has_edits(project.active_track());
                        let text = if active {
                            RichText::new(kind.label()).size(11.0).strong().color(Color32::WHITE)
                        } else {
                            RichText::new(kind.label()).size(11.0).color(Color32::from_rgb(160, 174, 196))
                        };
                        let btn = if active {
                            egui::Button::new(text)
                                .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 64))
                                .stroke(Stroke::new(1.0_f32, col))
                        } else {
                            egui::Button::new(text)
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE)
                        };
                        let resp = ui.add(btn);
                        if edited {
                            ui.painter().circle_filled(
                                Pos2::new(resp.rect.right() - 4.0, resp.rect.top() + 4.0),
                                2.4,
                                col,
                            );
                        }
                        if resp.clicked() {
                            self.active = kind;
                            self.line_anchor = None;
                        }
                    }

                    ui.separator();
                    if param_tool_icon_btn(ui, ParamTool::Brush, self.tool == ParamTool::Brush)
                        .on_hover_text(tr(lang, "Brush (freehand)", "画笔（自由绘制）", "ブラシ（フリーハンド）"))
                        .clicked()
                    {
                        self.tool = ParamTool::Brush;
                        self.line_anchor = None;
                    }
                    if param_tool_icon_btn(ui, ParamTool::Line, self.tool == ParamTool::Line)
                        .on_hover_text(tr(lang, "Line (ramp)", "直线（斜坡）", "直線（ランプ）"))
                        .clicked()
                    {
                        self.tool = ParamTool::Line;
                        self.line_anchor = None;
                    }

                    if self.active == ParamKind::Pitch {
                        ui.separator();
                        let rng_lbl = if self.pitch_range_cents <= 450.0 { "±4st" } else { "±12st" };
                        if ui.small_button(rng_lbl).on_hover_text(tr(lang, "Toggle pitch range", "切换音高范围", "範囲切替")).clicked() {
                            self.pitch_range_cents = if self.pitch_range_cents <= 450.0 { 1200.0 } else { 400.0 };
                        }
                        if ui.small_button(tr(lang, "Smooth", "平滑", "滑らか")).clicked() {
                            let range = selected_or_full_range(project.active_track(), &piano.selected);
                            if let Some((t0, t1)) = range {
                                out.push_undo = true;
                                project.active_track_mut().smooth_pitch_range(t0, t1);
                                out.edited = true;
                            }
                        }
                        if ui.small_button(tr(lang, "Auto", "自动", "自動")).on_hover_text(tr(lang, "Generate natural Auto-Pitch", "生成自然自动音高", "自然ピッチ自動生成")).clicked() {
                            out.trigger_auto_pitch = true;
                        }
                        let jump_btn = egui::Button::new(
                            RichText::new(tr(lang, "Edit PIT", "直绘音高", "直接描画")).size(10.5).color(Color32::from_rgb(20, 22, 25)),
                        )
                        .fill(ACCENT_PITCH)
                        .stroke(Stroke::NONE);
                        if ui.add(jump_btn).on_hover_text("Switch Piano Roll to Pitch Draw (3 / P)").clicked() {
                            out.switch_to_pitch_draw = true;
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button(tr(lang, "Reset", "重置", "初期化")).clicked() {
                            out.push_undo = true;
                            let k = self.active;
                            let trk = project.active_track_mut();
                            if k == ParamKind::Pitch {
                                trk.pitch_curve.clear();
                            } else if let Some(c) = k.curve_mut(trk) {
                                c.clear();
                            }
                            for n in &mut trk.notes {
                                if !is_sil_note(n) { k.reset(n); }
                            }
                            out.edited = true;
                        }
                        if ui
                            .add_enabled(!piano.selected.is_empty(), egui::Button::new(RichText::new(tr(lang, "Reset Sel", "重置选中", "選択解除")).size(10.5)))
                            .clicked()
                        {
                            out.push_undo = true;
                            let k = self.active;
                            let sel = &piano.selected;
                            let trk = project.active_track_mut();
                            if k == ParamKind::Pitch || k.curve_ref(trk).is_some() {
                                let spans: Vec<(i64, i64)> = trk
                                    .notes
                                    .iter()
                                    .filter(|n| sel.contains(&n.id) && !is_sil_note(n))
                                    .map(|n| (n.pos_tick - 60, n.pos_tick + n.dur_tick + 60))
                                    .collect();
                                for (t0, t1) in spans {
                                    if k == ParamKind::Pitch {
                                        trk.erase_pitch_range(t0, t1);
                                    } else if let Some(c) = k.curve_mut(trk) {
                                        Track::erase_curve_range(c, t0, t1);
                                    }
                                }
                            }
                            for n in &mut trk.notes {
                                if sel.contains(&n.id) && !is_sil_note(n) {
                                    k.reset(n);
                                }
                            }
                            out.edited = true;
                        }
                    });
                });
            });

        // 下方时间对齐参数画布
        let avail = ui.available_size();
        let lane_h = avail.y.max(84.0);
        let (total_rect, resp) = ui.allocate_exact_size(Vec2::new(avail.x.max(120.0), lane_h), Sense::click_and_drag());
        let axis_rect = Rect::from_min_max(
            total_rect.min,
            Pos2::new(total_rect.left() + KEYBOARD_W, total_rect.bottom()),
        );
        let canvas_rect = Rect::from_min_max(
            Pos2::new(total_rect.left() + KEYBOARD_W, total_rect.top()),
            total_rect.max,
        );

        let painter = ui.painter();
        let ap = painter.with_clip_rect(axis_rect);
        ap.rect_filled(axis_rect, 0.0, theme_bg_panel());
        ap.line_segment(
            [Pos2::new(axis_rect.right(), axis_rect.top()), Pos2::new(axis_rect.right(), axis_rect.bottom())],
            Stroke::new(1.0_f32, theme_border()),
        );

        let (lo, hi, def_val) = if self.active == ParamKind::Pitch {
            (-self.pitch_range_cents, self.pitch_range_cents, 0.0)
        } else {
            self.active.range_and_default()
        };
        let accent = self.active.accent();
        let pad_y = 11.0_f32;
        let plot_top = canvas_rect.top() + pad_y;
        let plot_bot = canvas_rect.bottom() - pad_y;
        let plot_h = (plot_bot - plot_top).max(20.0);

        let val_to_y = |v: f32| {
            let u = ((v - lo) / (hi - lo).max(1e-3)).clamp(0.0, 1.0);
            plot_bot - u * plot_h
        };
        let y_to_val = |y: f32| {
            let u = ((plot_bot - y) / plot_h).clamp(0.0, 1.0);
            lo + u * (hi - lo)
        };
        let base_y = val_to_y(def_val);

        let fmt_axis = |v: f32| -> String {
            if matches!(self.active, ParamKind::Tension | ParamKind::Gender | ParamKind::Pitch) {
                format!("{:+.0}", v)
            } else {
                format!("{:.0}", v)
            }
        };

        // 5 档水平刻度值（避免 def == lo 时重复重叠）
        let axis_vals = [
            hi,
            lo + (hi - lo) * 0.75,
            lo + (hi - lo) * 0.50,
            lo + (hi - lo) * 0.25,
            lo,
        ];
        for (i, &av) in axis_vals.iter().enumerate() {
            let y = val_to_y(av);
            let is_def = (av - def_val).abs() < 1e-2;
            let col = if is_def { accent } else if i == 0 || i == 4 { theme_text_secondary() } else { theme_text_muted() };
            ap.text(Pos2::new(axis_rect.right() - 6.0, y), Align2::RIGHT_CENTER, fmt_axis(av), FontId::monospace(9.8), col);
        }

        // 画布背景与共享时间网格
        let cp = painter.with_clip_rect(canvas_rect);
        cp.rect_filled(canvas_rect, 0.0, theme_bg_root());

        for &av in &axis_vals {
            let y = val_to_y(av);
            let is_def = (av - def_val).abs() < 1e-2;
            let sc = if is_def {
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 105)
            } else {
                Color32::from_rgb(24, 30, 44)
            };
            cp.line_segment(
                [Pos2::new(canvas_rect.left(), y), Pos2::new(canvas_rect.right(), y)],
                Stroke::new(if is_def { 1.1_f32 } else { 0.8_f32 }, sc),
            );
        }

        let res = project.resolution.max(1) as f32;
        let bpm = project.bpm.max(20.0);
        let ppb = piano.px_per_beat;
        let sx = piano.scroll_x;
        let tick_to_x = |tick: i64| canvas_rect.left() + (tick as f32 / res) * ppb - sx;
        let x_to_tick = |x: f32| (((x - canvas_rect.left() + sx) / ppb) * res).round() as i64;

        let start_beat = (sx / ppb).floor().max(0.0) as i64;
        let visible_beats = (canvas_rect.width() / ppb).ceil() as i64 + 2;
        let bpb = project.beats_per_bar.max(1) as i64;
        for b in start_beat..=(start_beat + visible_beats) {
            let x = canvas_rect.left() + b as f32 * ppb - sx;
            let is_bar = b % bpb == 0;
            cp.line_segment(
                [Pos2::new(x, canvas_rect.top()), Pos2::new(x, canvas_rect.bottom())],
                Stroke::new(
                    if is_bar { 1.1_f32 } else { 0.8_f32 },
                    if is_bar { Color32::from_rgb(56, 68, 94) } else { Color32::from_rgb(28, 34, 48) },
                ),
            );
        }

        // 绘制每个音符的参数柱或自由音高偏移曲线
        let track_ref = project.active_track();
        let notes_ref = &track_ref.notes;
        if self.active == ParamKind::Pitch {
            for (idx, note) in notes_ref.iter().enumerate() {
                if is_sil_note(note) { continue; }
                let x0 = tick_to_x(note.pos_tick);
                let x1 = tick_to_x(note.pos_tick + note.dur_tick);
                if x1 < canvas_rect.left() - 20.0 || x0 > canvas_rect.right() + 20.0 {
                    continue;
                }
                let is_sel = piano.selected.contains(&note.id);
                let bar_w = (x1 - x0).max(4.0);
                cp.rect_filled(
                    Rect::from_min_max(Pos2::new(x0, plot_top), Pos2::new(x0 + bar_w, plot_bot)),
                    CornerRadius::same(2),
                    Color32::from_white_alpha(if is_sel { 14 } else { 5 }),
                );
                if bar_w > 22.0 {
                    cp.text(
                        Pos2::new(x0 + 4.0, plot_bot + 1.0),
                        Align2::LEFT_BOTTOM,
                        &note.lyric,
                        FontId::proportional(10.0),
                        Color32::from_white_alpha(if is_sel { 190 } else { 110 }),
                    );
                }

                // 叠绘连续合成总音高曲线（含相邻衔接 + 颤音 + 自由偏移）作为半透明参考
                let note_dur_ms = tick_to_ms(note.dur_tick, bpm, project.resolution).max(20.0);
                let n_steps = (((x1 - x0) / 4.0).ceil().max(4.0) as usize).min(64);
                let mut total_pts = Vec::with_capacity(n_steps + 1);
                for s in 0..=n_steps {
                    let u = s as f32 / n_steps as f32;
                    let c = eval_connected_total_pitch_cents(track_ref, idx, u * note_dur_ms, bpm, project.resolution);
                    total_pts.push(Pos2::new(x0 + (x1 - x0) * u, val_to_y(c)));
                }
                if total_pts.len() >= 2 {
                    cp.add(egui::Shape::line(total_pts, Stroke::new(1.2_f32, Color32::from_white_alpha(72))));
                }
            }

            // 连续绘制音轨级自由音高偏移曲线（pitd）与面积填充
            if !track_ref.pitch_curve.is_empty() {
                let vis_steps = ((canvas_rect.width() / 3.0).ceil().max(16.0) as usize).min(720);
                let mut curve_pts = Vec::with_capacity(vis_steps + 1);
                let area_fill = Color32::from_rgba_unmultiplied(ACCENT_PITCH.r(), ACCENT_PITCH.g(), ACCENT_PITCH.b(), 42);
                for s in 0..=vis_steps {
                    let u = s as f32 / vis_steps as f32;
                    let x = canvas_rect.left() + u * canvas_rect.width();
                    let t = ((x - canvas_rect.left() + sx) / ppb) * res;
                    let dev = track_ref.eval_pitch_dev_cents(t);
                    let y = val_to_y(dev);
                    if dev.abs() > 1.0 {
                        cp.line_segment([Pos2::new(x, base_y), Pos2::new(x, y)], Stroke::new(3.0_f32, area_fill));
                    }
                    curve_pts.push(Pos2::new(x, y));
                }
                if curve_pts.len() >= 2 {
                    cp.add(egui::Shape::line(curve_pts.clone(), Stroke::new(3.4_f32, Color32::from_black_alpha(120))));
                    cp.add(egui::Shape::line(curve_pts, Stroke::new(2.1_f32, ACCENT_PITCH)));
                }
            }
        } else {
            for note in notes_ref {
                if is_sil_note(note) { continue; }
                let x0 = tick_to_x(note.pos_tick);
                let x1 = tick_to_x(note.pos_tick + note.dur_tick);
                if x1 < canvas_rect.left() - 20.0 || x0 > canvas_rect.right() + 20.0 {
                    continue;
                }
                let is_sel = piano.selected.contains(&note.id);
                let val = self.active.get(note);
                let vy = val_to_y(val);
                let bar_w = (x1 - x0 - 2.0).max(6.0);
                let top_y = vy.min(base_y);
                let bot_y = vy.max(base_y);

                cp.rect_filled(
                    Rect::from_min_max(Pos2::new(x0, plot_top), Pos2::new(x0 + bar_w, plot_bot)),
                    CornerRadius::same(2),
                    Color32::from_white_alpha(if is_sel { 14 } else { 5 }),
                );
                let fill_alpha = if is_sel { 104 } else { 62 };
                if (bot_y - top_y) > 1.0 {
                    cp.rect_filled(
                        Rect::from_min_max(Pos2::new(x0, top_y), Pos2::new(x0 + bar_w, bot_y)),
                        CornerRadius::same(2),
                        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), fill_alpha),
                    );
                }
                cp.line_segment(
                    [Pos2::new(x0, vy), Pos2::new(x0 + bar_w, vy)],
                    Stroke::new(if is_sel { 2.8_f32 } else { 2.2_f32 }, accent),
                );
                cp.circle_filled(Pos2::new(x0 + 3.0, vy), if is_sel { 4.2 } else { 3.0 }, Color32::WHITE);

                // 修改过的宽音符显示数值标签
                if bar_w > 28.0 && (val - def_val).abs() > 0.5 {
                    let lbl_y = if vy <= plot_top + 14.0 { vy + 10.0 } else { vy - 8.0 };
                    cp.text(
                        Pos2::new(x0 + bar_w * 0.5, lbl_y),
                        Align2::CENTER_CENTER,
                        self.active.format_bar_val(val),
                        FontId::monospace(9.5),
                        Color32::from_white_alpha(if is_sel { 245 } else { 195 }),
                    );
                }
                if bar_w > 22.0 {
                    cp.text(
                        Pos2::new(x0 + 4.0, plot_bot + 1.0),
                        Align2::LEFT_BOTTOM,
                        &note.lyric,
                        FontId::proportional(10.0),
                        Color32::from_white_alpha(if is_sel { 190 } else { 110 }),
                    );
                }
            }
            // Continuous automation curve overlay for DYN / BRE / TEN / GEN
            if let Some(curve) = self.active.curve_ref(track_ref) {
                if !curve.is_empty() {
                    let vis_steps = ((canvas_rect.width() / 3.0).ceil().max(16.0) as usize).min(720);
                    let area_fill = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 44);
                    let mut seg: Vec<Pos2> = Vec::with_capacity(64);
                    let flush = |cp: &egui::Painter, pts: &mut Vec<Pos2>| {
                        if pts.len() >= 2 {
                            cp.add(egui::Shape::line(pts.clone(), Stroke::new(3.4_f32, Color32::from_black_alpha(110))));
                            cp.add(egui::Shape::line(std::mem::take(pts), Stroke::new(2.1_f32, accent)));
                        } else {
                            pts.clear();
                        }
                    };
                    for s in 0..=vis_steps {
                        let u = s as f32 / vis_steps as f32;
                        let x = canvas_rect.left() + u * canvas_rect.width();
                        let t = ((x - canvas_rect.left() + sx) / ppb) * res;
                        if let Some(v) = Track::eval_curve_opt(curve, t) {
                            let y = val_to_y(v);
                            if (v - def_val).abs() > 0.5 {
                                cp.line_segment([Pos2::new(x, base_y), Pos2::new(x, y)], Stroke::new(2.8_f32, area_fill));
                            }
                            seg.push(Pos2::new(x, y));
                        } else if !seg.is_empty() {
                            flush(&cp, &mut seg);
                        }
                    }
                    flush(&cp, &mut seg);
                }
            }
        }

        // 同步播放游标（支持分段 tempo_map）
        let ph_beats = project.ms_to_tick(playhead_ms.max(0.0)).max(0) as f32 / res;
        let ph_x = canvas_rect.left() + ph_beats * ppb - sx;
        if ph_x >= canvas_rect.left() && ph_x <= canvas_rect.right() {
            cp.line_segment(
                [Pos2::new(ph_x, canvas_rect.top()), Pos2::new(ph_x, canvas_rect.bottom())],
                Stroke::new(1.8_f32, theme_accent()),
            );
        }

        // 交互：左键自由画笔/直线斜坡，右键擦除/复位
        let pointer = ui.input(|i| i.pointer.interact_pos());
        let hover_pos = ui.input(|i| i.pointer.hover_pos());
        let primary_down = resp.clicked_by(egui::PointerButton::Primary) || resp.dragged_by(egui::PointerButton::Primary);
        let secondary_down = resp.clicked_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Secondary);

        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
        }

        if self.tool == ParamTool::Line && primary_down {
            if let Some(pos) = pointer {
                if canvas_rect.contains(pos) {
                    let cur_tick = x_to_tick(pos.x).max(0);
                    let cur_val = y_to_val(pos.y);
                    let (a_tick, a_val, a_pos) = *self.line_anchor.get_or_insert((cur_tick, cur_val, pos));
                    cp.line_segment([a_pos, pos], Stroke::new(2.0_f32, accent));
                    cp.circle_filled(a_pos, 4.0, Color32::WHITE);
                    cp.circle_filled(pos, 4.0, accent);
                    let preview_txt = format!("{} → {}", self.active.format_bar_val(a_val), self.active.format_bar_val(cur_val));
                    let tip_pos = Pos2::new((pos.x + 12.0).min(canvas_rect.right() - 104.0), (pos.y - 24.0).max(canvas_rect.top() + 4.0));
                    let tip_rect = Rect::from_min_size(tip_pos, Vec2::new(98.0, 20.0));
                    cp.rect_filled(tip_rect, CornerRadius::same(4), Color32::from_rgb(15, 23, 42));
                    cp.rect_stroke(tip_rect, CornerRadius::same(4), Stroke::new(1.0_f32, accent), StrokeKind::Inside);
                    cp.text(tip_rect.center(), Align2::CENTER_CENTER, preview_txt, FontId::monospace(10.0), Color32::WHITE);
                    self.last_drag_tick = Some(cur_tick);
                    self.last_drag_val = Some(cur_val);
                    let _ = (a_tick, a_val);
                }
            }
        } else if (primary_down || secondary_down) && pointer.is_some_and(|p| canvas_rect.contains(p)) {
            let pos = pointer.unwrap();
            let cur_tick = x_to_tick(pos.x).max(0);
            let cur_val = y_to_val(pos.y);
            let prev_tick = self.last_drag_tick.unwrap_or(cur_tick);
            let prev_val = self.last_drag_val.unwrap_or(cur_val);

            if self.active == ParamKind::Pitch {
                if !self.snapshot_pushed {
                    out.push_undo = true;
                    self.snapshot_pushed = true;
                }
                if secondary_down {
                    project.active_track_mut().erase_pitch_range(prev_tick.min(cur_tick) - 10, prev_tick.max(cur_tick) + 10);
                } else {
                    project.active_track_mut().draw_pitch_dev_stroke(prev_tick, prev_val, cur_tick, cur_val);
                }
                out.edited = true;
            } else if self.active.curve_ref(project.active_track()).is_some() {
                if !self.snapshot_pushed {
                    out.push_undo = true;
                    self.snapshot_pushed = true;
                }
                let (lo, hi, _) = self.active.range_and_default();
                let k = self.active;
                if secondary_down {
                    let lo_t = prev_tick.min(cur_tick) - 10;
                    let hi_t = prev_tick.max(cur_tick) + 10;
                    if let Some(c) = k.curve_mut(project.active_track_mut()) {
                        Track::erase_curve_range(c, lo_t, hi_t);
                    }
                    for n in &mut project.active_track_mut().notes {
                        if !is_sil_note(n) && n.pos_tick + n.dur_tick >= lo_t && n.pos_tick <= hi_t {
                            k.reset(n);
                        }
                    }
                } else if let Some(c) = k.curve_mut(project.active_track_mut()) {
                    Track::draw_curve_stroke(c, prev_tick, prev_val, cur_tick, cur_val, lo, hi);
                }
                out.edited = true;
            } else {
                let changed = if secondary_down {
                    let lo_t = prev_tick.min(cur_tick);
                    let hi_t = prev_tick.max(cur_tick);
                    let mut any = false;
                    for n in &mut project.active_track_mut().notes {
                        if !is_sil_note(n) && n.pos_tick + n.dur_tick >= lo_t && n.pos_tick <= hi_t {
                            if !self.snapshot_pushed {
                                out.push_undo = true;
                                self.snapshot_pushed = true;
                            }
                            self.active.reset(n);
                            any = true;
                        }
                    }
                    any
                } else {
                    if !self.snapshot_pushed {
                        let lo_t = prev_tick.min(cur_tick);
                        let hi_t = prev_tick.max(cur_tick);
                        if project.active_track().notes.iter().any(|n| !is_sil_note(n) && n.pos_tick + n.dur_tick >= lo_t && n.pos_tick <= hi_t) {
                            out.push_undo = true;
                            self.snapshot_pushed = true;
                        }
                    }
                    apply_ramp_to_notes(project.active_track_mut(), self.active, prev_tick, prev_val, cur_tick, cur_val)
                };
                if changed {
                    out.edited = true;
                }
            }
            self.last_drag_tick = Some(cur_tick);
            self.last_drag_val = Some(cur_val);
        }

        // 悬停十字参考线与数值气泡
        if let Some(hp) = hover_pos {
            if canvas_rect.contains(hp) && self.line_anchor.is_none() {
                cp.line_segment(
                    [Pos2::new(hp.x, canvas_rect.top()), Pos2::new(hp.x, canvas_rect.bottom())],
                    Stroke::new(0.7_f32, Color32::from_white_alpha(28)),
                );
                cp.line_segment(
                    [Pos2::new(canvas_rect.left(), hp.y), Pos2::new(canvas_rect.right(), hp.y)],
                    Stroke::new(0.7_f32, Color32::from_white_alpha(28)),
                );
                let h_tick = x_to_tick(hp.x).max(0);
                let h_val = y_to_val(hp.y);
                let lyric_prefix = project
                    .active_track()
                    .notes
                    .iter()
                    .find(|n| h_tick >= n.pos_tick && h_tick <= n.pos_tick + n.dur_tick)
                    .map(|n| format!("{} · ", n.lyric))
                    .unwrap_or_default();
                let shown = format!("{lyric_prefix}{}", self.active.format_short(h_val));
                let w = (shown.chars().count() as f32 * 7.2 + 16.0).clamp(74.0, 148.0);
                let tip_pos = Pos2::new((hp.x + 12.0).min(canvas_rect.right() - w - 4.0), (hp.y - 24.0).max(canvas_rect.top() + 4.0));
                let tip_rect = Rect::from_min_size(tip_pos, Vec2::new(w, 18.0));
                cp.rect_filled(tip_rect, CornerRadius::same(2), Color32::from_rgb(30, 32, 36));
                cp.rect_stroke(tip_rect, CornerRadius::same(2), Stroke::new(1.0_f32, accent), StrokeKind::Inside);
                cp.text(tip_rect.center(), Align2::CENTER_CENTER, shown, FontId::monospace(10.0), Color32::WHITE);
            }
        }

        // 释放提交直线斜坡或复位拖拽状态
        if resp.drag_stopped() || (!primary_down && !secondary_down) {
            if let Some((a_tick, a_val, _)) = self.line_anchor.take() {
                if let (Some(b_tick), Some(b_val)) = (self.last_drag_tick, self.last_drag_val) {
                    out.push_undo = true;
                    if self.active == ParamKind::Pitch {
                        project.active_track_mut().draw_pitch_dev_stroke(a_tick, a_val, b_tick, b_val);
                        out.edited = true;
                    } else if self.active.curve_ref(project.active_track()).is_some() {
                        let (lo, hi, _) = self.active.range_and_default();
                        if let Some(c) = self.active.curve_mut(project.active_track_mut()) {
                            Track::draw_curve_stroke(c, a_tick, a_val, b_tick, b_val, lo, hi);
                        }
                        out.edited = true;
                    } else if apply_ramp_to_notes(project.active_track_mut(), self.active, a_tick, a_val, b_tick, b_val) {
                        out.edited = true;
                    }
                }
            }
            self.snapshot_pushed = false;
            self.last_drag_tick = None;
            self.last_drag_val = None;
        }

        out
    }
}

fn selected_or_full_range(track: &Track, selected: &std::collections::HashSet<u64>) -> Option<(i64, i64)> {
    if !selected.is_empty() {
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for n in &track.notes {
            if selected.contains(&n.id) && !is_sil_note(n) {
                lo = lo.min(n.pos_tick - 60);
                hi = hi.max(n.pos_tick + n.dur_tick + 60);
            }
        }
        if lo < hi {
            return Some((lo.max(0), hi));
        }
    }
    let (&first, _) = track.pitch_curve.first_key_value()?;
    let (&last, _) = track.pitch_curve.last_key_value()?;
    Some((first, last))
}
