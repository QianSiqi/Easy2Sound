// 顶部横向编曲音轨区（参照 Synthesizer V Studio / OpenUtau 经典布局）：
// 左侧紧凑 2 行轨头（264px × 56px）+ 右侧对齐水平时间轴（声部 Clips + 缩略音符预览 + 播放游标）
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Key, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, StrokeKind, Vec2,
};

use crate::audio_track::DecodedAudio;
use crate::theme::*;
use crate::i18n::{tr, Lang};
use crate::project::{is_sil_note, track_accent_color, Project, TRACK_PALETTE};
use crate::voicebank::VoicebankSummary;

const ACCENT_AMBER: Color32 = Color32::from_rgb(206, 146, 72);
const ACCENT_SAGE: Color32 = Color32::from_rgb(96, 154, 122);
pub const HEADER_COL_W: f32 = 286.0;
pub const TOP_RULER_H: f32 = 22.0;
pub const ROW_H: f32 = 56.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ArrTool {
    Select,
    Drag,
    Split,
}

#[derive(Clone, Copy)]
struct SegDragState {
    track_idx: usize,
    start_x: f32,
    seg_t0: i64,
    seg_t1: i64,
    multi_seg: bool,
    last_delta_tick: i64,
    snapshot_pushed: bool,
}

#[derive(Clone, Copy)]
struct BpmEditState {
    tick: i64,
    draft_bpm: f32,
    pos: Pos2,
    focus_req: bool,
}

pub struct ArrangementState {
    pub height: f32,
    pub px_per_bar: f32,
    pub scroll_x: f32,
    pub last_lane_w: f32,
    pub tool: ArrTool,
    seg_drag: Option<SegDragState>,
    bpm_edit: Option<BpmEditState>,
}

impl Default for ArrangementState {
    fn default() -> Self {
        Self {
            height: 156.0,
            px_per_bar: 68.0,
            scroll_x: 0.0,
            last_lane_w: 720.0,
            tool: ArrTool::Select,
            seg_drag: None,
            bpm_edit: None,
        }
    }
}

pub struct ArrangementOutput {
    pub changed_active_track: bool,
    pub push_undo: bool,
    pub select_acoustic_model: Option<PathBuf>,
    pub select_utau_vb: Option<usize>,
    pub changed_track_phonemer: bool,
    pub request_import_audio: bool,
    pub scrub_ms: Option<f32>,
    pub user_scrolled_h: bool,
}

/// Matte pro-DAW vector rotary knob: mouse wheel or vertical drag (Shift=fine), double-click to reset.
fn rotary_knob(
    ui: &mut egui::Ui,
    value: &mut f32,
    min: f32,
    max: f32,
    default_val: f32,
    bipolar: bool,
    active_col: Color32,
    readout: String,
    tip: &str,
) -> egui::Response {
    let size = 24.0_f32;
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click_and_drag());
    let span = (max - min).max(1e-5);
    let fine = ui.input(|i| i.modifiers.shift);
    let mut wheel_used = false;

    if resp.double_clicked() {
        *value = default_val;
        resp.mark_changed();
    } else if resp.dragged() {
        let dy = -ui.input(|i| i.pointer.delta().y);
        if dy.abs() > 0.01 {
            let sens = if fine { 0.0018 } else { 0.0068 };
            *value = (*value + dy * sens * span).clamp(min, max);
            resp.mark_changed();
        }
    } else if resp.hovered() {
        let scroll_y = ui.input(|i| {
            if i.raw_scroll_delta.y.abs() > 0.01 {
                i.raw_scroll_delta.y
            } else {
                i.smooth_scroll_delta.y
            }
        });
        if scroll_y.abs() > 0.01 {
            let step_frac = if fine { 0.008 } else { 0.032 };
            let notches = scroll_y / 50.0;
            *value = (*value + notches * step_frac * span).clamp(min, max);
            resp.mark_changed();
            wheel_used = true;
            // Consume scroll so the parent track list ScrollArea stays put
            ui.input_mut(|i| {
                i.raw_scroll_delta.y = 0.0;
                i.smooth_scroll_delta.y = 0.0;
            });
        }
    }
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
    }

    let t = ((*value - min) / span).clamp(0.0, 1.0);
    let start_ang = -5.0 * std::f32::consts::FRAC_PI_4; // 7:30
    let sweep = 3.0 * std::f32::consts::FRAC_PI_2; // 270 deg clockwise
    let cur_ang = start_ang + t * sweep;
    let center_ang = -std::f32::consts::FRAC_PI_2; // 12:00

    let p = ui.painter();
    let c = rect.center();
    let arc_r = 9.6_f32;
    let dial_r = 6.9_f32;
    let hot = resp.hovered() || resp.dragged();

    let arc_pts = |a0: f32, a1: f32, segs: usize| -> Vec<Pos2> {
        (0..=segs)
            .map(|i| {
                let u = i as f32 / segs as f32;
                let a = a0 + (a1 - a0) * u;
                Pos2::new(c.x + a.cos() * arc_r, c.y + a.sin() * arc_r)
            })
            .collect()
    };

    // Background 270-degree track arc
    p.add(egui::Shape::line(
        arc_pts(start_ang, start_ang + sweep, 24),
        Stroke::new(2.0_f32, Color32::from_rgb(56, 59, 67)),
    ));

    // Center detent tick for bipolar (Pan) knob
    if bipolar {
        let p0 = Pos2::new(c.x, c.y - arc_r - 1.5);
        let p1 = Pos2::new(c.x, c.y - arc_r + 1.2);
        p.line_segment([p0, p1], Stroke::new(1.0_f32, Color32::from_rgb(104, 108, 118)));
    }

    // Active arc
    let (a0, a1) = if bipolar {
        if cur_ang >= center_ang {
            (center_ang, cur_ang)
        } else {
            (cur_ang, center_ang)
        }
    } else {
        (start_ang, cur_ang)
    };
    if (a1 - a0).abs() > 0.02 {
        let segs = (((a1 - a0).abs() / sweep) * 24.0).ceil().max(2.0) as usize;
        p.add(egui::Shape::line(
            arc_pts(a0, a1, segs),
            Stroke::new(2.2_f32, active_col),
        ));
    }

    // Matte dial cap + bevel ring + radial pointer
    p.circle_filled(
        c,
        dial_r,
        if hot {
            Color32::from_rgb(52, 55, 62)
        } else {
            Color32::from_rgb(41, 44, 50)
        },
    );
    p.circle_stroke(
        c,
        dial_r,
        Stroke::new(
            1.0_f32,
            if hot {
                active_col
            } else {
                Color32::from_rgb(70, 74, 83)
            },
        ),
    );
    let ptr_in = Pos2::new(c.x + cur_ang.cos() * 2.2, c.y + cur_ang.sin() * 2.2);
    let ptr_out = Pos2::new(c.x + cur_ang.cos() * (dial_r - 0.6), c.y + cur_ang.sin() * (dial_r - 0.6));
    p.line_segment(
        [ptr_in, ptr_out],
        Stroke::new(1.7_f32, if hot { theme_text_primary() } else { Color32::from_rgb(206, 210, 218) }),
    );

    // Floating micro value pill while hovering or adjusting via wheel/drag
    if resp.dragged() || resp.hovered() || wheel_used {
        let lp = ui.ctx().layer_painter(egui::LayerId::new(
            egui::Order::Tooltip,
            egui::Id::new("knob_live_pill"),
        ));
        let pill_r = Rect::from_center_size(Pos2::new(c.x, rect.top() - 12.0), Vec2::new(46.0, 16.0));
        lp.rect_filled(pill_r, CornerRadius::same(3), Color32::from_rgb(24, 26, 30));
        lp.rect_stroke(pill_r, CornerRadius::same(3), Stroke::new(1.0_f32, active_col), StrokeKind::Inside);
        lp.text(pill_r.center(), Align2::CENTER_CENTER, &readout, FontId::monospace(9.5), theme_text_primary());
    }

    resp.on_hover_text(format!("{readout} · {tip}"))
}

fn format_pan(pan: f32) -> String {
    let v = (pan * 100.0).round() as i32;
    if v.abs() <= 1 {
        "C".into()
    } else if v < 0 {
        format!("L{}", -v)
    } else {
        format!("R{v}")
    }
}

fn phonemer_menu_name(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    match stem.to_ascii_lowercase().as_str() {
        "zh-xsampa-ysq" => "中文 · X-SAMPA".into(),
        "yue-xsampa-ysq" => "粤语 · X-SAMPA".into(),
        "ch-ddy-ysq" => "中文 · 拼音".into(),
        _ => stem.into_owned(),
    }
}

fn phonemer_short_name(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    match stem.to_ascii_lowercase().as_str() {
        "zh-xsampa-ysq" => "ZH XS".into(),
        "yue-xsampa-ysq" => "YUE XS".into(),
        "ch-ddy-ysq" => "ZH PY".into(),
        _ => stem.into_owned(),
    }
}

fn ms_pill_btn(
    ui: &mut egui::Ui,
    text: &str,
    active: bool,
    active_bg: Color32,
    active_border: Color32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(20.0, 18.0), Sense::click());
    let bg = if active {
        active_bg
    } else if resp.hovered() {
        Color32::from_rgb(60, 64, 72)
    } else {
        Color32::from_rgb(46, 49, 55)
    };
    let border = if active {
        active_border
    } else {
        Color32::from_rgb(66, 70, 78)
    };
    let fg = if active { Color32::from_rgb(20, 22, 25) } else { theme_text_secondary() };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(2), bg);
    p.rect_stroke(rect, CornerRadius::same(2), Stroke::new(1.0_f32, border), StrokeKind::Inside);
    p.text(rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(10.0), fg);
    resp
}

impl ArrangementState {
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        project: &mut Project,
        acoustic_models: &[(String, PathBuf)],
        voicebanks: &[VoicebankSummary],
        phonemers: &[PathBuf],
        loaded_audio: &HashMap<PathBuf, Arc<DecodedAudio>>,
        playhead_ms: f32,
        chunk_states: &[u8],
        chunk_ms: f32,
        range_start_ms: f32,
        piano_view_bars: (f32, f32),
        lang: Lang,
    ) -> ArrangementOutput {
        let mut out = ArrangementOutput {
            changed_active_track: false,
            push_undo: false,
            select_acoustic_model: None,
            select_utau_vb: None,
            changed_track_phonemer: false,
            request_import_audio: false,
            scrub_ms: None,
            user_scrolled_h: false,
        };

        let area_rect = ui.available_rect_before_wrap();
        let lane_w = (area_rect.width() - HEADER_COL_W).max(120.0);
        self.last_lane_w = lane_w;

        // 编曲时间轴水平滚动（Shift+滚轮 / 触控板横滑 / 中键拖拽）
        let timeline_hit_rect = Rect::from_min_max(
            Pos2::new(area_rect.left() + HEADER_COL_W, area_rect.top()),
            area_rect.max,
        );
        if ui.rect_contains_pointer(timeline_hit_rect) {
            let scroll = ui.input(|i| i.smooth_scroll_delta);
            let mods = ui.input(|i| i.modifiers);
            if mods.shift {
                let dx = if scroll.x.abs() > 0.1 { scroll.x } else { scroll.y };
                if dx.abs() > 0.1 {
                    self.scroll_x = (self.scroll_x - dx * 1.4).max(0.0);
                    out.user_scrolled_h = true;
                }
            } else if scroll.x.abs() > 0.1 {
                self.scroll_x = (self.scroll_x - scroll.x * 1.2).max(0.0);
                out.user_scrolled_h = true;
            }
            if ui.input(|i| i.pointer.middle_down()) {
                let delta = ui.input(|i| i.pointer.delta());
                if delta.x.abs() > 0.1 {
                    self.scroll_x = (self.scroll_x - delta.x).max(0.0);
                    out.user_scrolled_h = true;
                    ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                }
            }
        }

        let res = project.resolution.max(1) as f32;
        let bpb = project.beats_per_bar.max(1) as f32;
        let ticks_per_bar = res * bpb;
        let ppb_bar = self.px_per_bar.max(28.0);
        let arr_sx = self.scroll_x;
        let bar_to_x = |left: f32, bar: f32| left + bar * ppb_bar - arr_sx;
        let ph_bar = project.ms_to_tick(playhead_ms.max(0.0)).max(0) as f32 / ticks_per_bar;
        let start_bar = (arr_sx / ppb_bar).floor().max(0.0) as i32;
        let visible_bars = (lane_w / ppb_bar).ceil() as i32 + 2;

        // ── 顶部 24px 标题与小节标尺 ──
        let (ruler_row_rect, _) = ui.allocate_exact_size(Vec2::new(area_rect.width(), TOP_RULER_H), Sense::hover());
        let left_top = Rect::from_min_max(ruler_row_rect.min, Pos2::new(ruler_row_rect.left() + HEADER_COL_W, ruler_row_rect.bottom()));
        let right_top = Rect::from_min_max(Pos2::new(left_top.right(), ruler_row_rect.top()), ruler_row_rect.max);

        let painter = ui.painter();
        painter.rect_filled(left_top, 0.0, theme_bg_panel());
        painter.rect_filled(right_top, 0.0, theme_bg_panel());
        painter.line_segment([left_top.left_bottom(), right_top.right_bottom()], Stroke::new(1.0_f32, theme_border()));
        painter.line_segment([left_top.right_top(), left_top.right_bottom()], Stroke::new(1.0_f32, theme_border()));

        // 左侧标题 + 新增音轨按钮
        {
            let mut add_rect_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_top.shrink2(Vec2::new(8.0, 1.0))));
            add_rect_ui.horizontal_centered(|ui| {
                ui.label(RichText::new(tr(lang, "Tracks")).strong().size(11.0).color(theme_text_secondary()));
                ui.add_space(4.0);
                let total_t = project.tracks.len() + project.audio_tracks.len();
                ui.label(RichText::new(format!("({total_t})")).monospace().size(10.0).color(theme_text_muted()));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(RichText::new("+").size(12.0).color(theme_text_primary())).min_size(Vec2::new(20.0, 16.0)))
                        .on_hover_text(tr(lang, "Add vocal track"))
                        .clicked()
                    {
                        out.push_undo = true;
                        let default_singer = project
                            .tracks
                            .get(project.active_track)
                            .map(|t| t.singer_name.clone())
                            .filter(|s| !s.is_empty())
                            .or_else(|| acoustic_models.first().map(|(name, _)| name.clone()))
                            .or_else(|| voicebanks.first().map(|vb| vb.name.clone()))
                            .unwrap_or_default();
                        project.add_track(default_singer);
                        out.changed_active_track = true;
                    }
                    if ui.add(egui::Button::new(RichText::new("♪+").size(10.5).color(ACCENT_SAGE)).min_size(Vec2::new(24.0, 16.0)))
                        .on_hover_text(tr(lang, "Import audio track (BGM)"))
                        .clicked()
                    {
                        out.request_import_audio = true;
                    }
                });
            });
        }

        // Measure ruler + viewport bar + scrub playhead
        let rp = ui.painter().with_clip_rect(right_top);
        let vx0 = bar_to_x(right_top.left(), piano_view_bars.0);
        let vx1 = bar_to_x(right_top.left(), piano_view_bars.1);
        if vx1 > right_top.left() && vx0 < right_top.right() {
            rp.rect_filled(
                Rect::from_min_max(
                    Pos2::new(vx0.max(right_top.left()), right_top.top()),
                    Pos2::new(vx1.min(right_top.right()).max(vx0.max(right_top.left()) + 3.0), right_top.top() + 2.0),
                ),
                0.0,
                Color32::from_rgba_unmultiplied(theme_accent().r(), theme_accent().g(), theme_accent().b(), 175),
            );
        }
        for b in start_bar..=(start_bar + visible_bars) {
            let x = bar_to_x(right_top.left(), b as f32);
            let major = b % 2 == 0 || ppb_bar >= 52.0;
            rp.line_segment(
                [Pos2::new(x, right_top.top() + if major { 6.0 } else { 13.0 }), Pos2::new(x, right_top.bottom())],
                Stroke::new(1.0_f32, if major { Color32::from_rgb(84, 88, 96) } else { Color32::from_rgb(56, 59, 66) }),
            );
            if major {
                rp.text(
                    Pos2::new(x + 4.0, right_top.center().y),
                    Align2::LEFT_CENTER,
                    format!("{}", b + 1),
                    FontId::monospace(10.0),
                    theme_text_muted(),
                );
            }
        }
        if !chunk_states.is_empty() && chunk_ms > 1.0 {
            let strip_y0 = right_top.bottom() - 2.0;
            let strip_y1 = right_top.bottom();
            for (ci, &st) in chunk_states.iter().enumerate() {
                let t0_ms = range_start_ms + ci as f32 * chunk_ms;
                let t1_ms = t0_ms + chunk_ms;
                let b0 = project.ms_to_tick(t0_ms) as f32 / ticks_per_bar;
                let b1 = project.ms_to_tick(t1_ms) as f32 / ticks_per_bar;
                let x0 = bar_to_x(right_top.left(), b0);
                let x1 = bar_to_x(right_top.left(), b1);
                if x1 < right_top.left() || x0 > right_top.right() {
                    continue;
                }
                let col = match st {
                    2 => ACCENT_SAGE,
                    1 => ACCENT_AMBER,
                    _ => Color32::from_rgb(52, 55, 62),
                };
                rp.rect_filled(
                    Rect::from_min_max(Pos2::new(x0 + 0.5, strip_y0), Pos2::new((x1 - 0.5).max(x0 + 1.5), strip_y1)),
                    0.0,
                    col,
                );
            }
        }
        // Render tempo change marker badges from `project.tempo_map`
        for ev in &project.tempo_map {
            let tx = bar_to_x(right_top.left(), ev.tick as f32 / ticks_per_bar);
            if tx < right_top.left() - 40.0 || tx > right_top.right() + 40.0 {
                continue;
            }
            rp.line_segment(
                [Pos2::new(tx, right_top.top()), Pos2::new(tx, right_top.bottom())],
                Stroke::new(1.1_f32, ACCENT_AMBER),
            );
            let lbl = format!("{:.0}", ev.bpm);
            let bw = (lbl.len() as f32 * 6.0 + 8.0).max(24.0);
            let br = Rect::from_min_size(Pos2::new(tx + 2.0, right_top.top() + 2.0), Vec2::new(bw, 13.0));
            rp.rect_filled(br, CornerRadius::same(2), Color32::from_rgba_unmultiplied(ACCENT_AMBER.r(), ACCENT_AMBER.g(), ACCENT_AMBER.b(), 46));
            rp.rect_stroke(br, CornerRadius::same(2), Stroke::new(0.8_f32, ACCENT_AMBER), StrokeKind::Inside);
            rp.text(br.center(), Align2::CENTER_CENTER, lbl, FontId::monospace(8.5), Color32::from_rgb(245, 204, 136));
        }

        let ph_rx = bar_to_x(right_top.left(), ph_bar);
        if ph_rx >= right_top.left() && ph_rx <= right_top.right() {
            let head = vec![
                Pos2::new(ph_rx - 4.0, right_top.bottom() - 8.0),
                Pos2::new(ph_rx + 4.0, right_top.bottom() - 8.0),
                Pos2::new(ph_rx, right_top.bottom()),
            ];
            rp.add(egui::Shape::convex_polygon(head, theme_accent(), Stroke::NONE));
        }

        let ruler_resp = ui
            .interact(right_top, egui::Id::new("arr_ruler_scrub"), Sense::click_and_drag())
            .on_hover_text(tr(
                lang,
                "Click/drag to scrub · Double-click to edit BPM at position",
            ));
        if ruler_resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if ruler_resp.double_clicked() {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                let alt = ui.input(|i| i.modifiers.alt);
                let mut target_tick = {
                    let bar = ((pos.x - right_top.left() + arr_sx) / ppb_bar).max(0.0);
                    let raw = (bar * ticks_per_bar).round() as i64;
                    if alt {
                        raw.max(0)
                    } else {
                        let step = project.resolution.max(1);
                        (((raw as f64 / step as f64).round() as i64) * step).max(0)
                    }
                };
                // Snap directly onto an existing tempo marker if double-clicked near it
                if let Some(ev) = project.tempo_map.iter().find(|e| {
                    let ex = bar_to_x(right_top.left(), e.tick as f32 / ticks_per_bar);
                    (ex - pos.x).abs() <= 14.0
                }) {
                    target_tick = ev.tick;
                }
                let init_bpm = project.bpm_at_tick(target_tick);
                self.bpm_edit = Some(BpmEditState {
                    tick: target_tick,
                    draft_bpm: init_bpm,
                    pos,
                    focus_req: true,
                });
            }
        } else if ruler_resp.clicked() || ruler_resp.dragged() {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                let bar = ((pos.x - right_top.left() + arr_sx) / ppb_bar).max(0.0);
                let tick = (bar * ticks_per_bar).round() as i64;
                out.scrub_ms = Some(project.tick_to_ms(tick));
            }
        }

        // ── 可滚动同步音轨行（左轨头 + 右时间轴泳道，含伴奏音频轨） ──
        let track_count = project.tracks.len();
        let audio_count = project.audio_tracks.len();
        let mut remove_idx: Option<usize> = None;
        let mut remove_audio_idx: Option<usize> = None;
        let rows_h = (area_rect.height() - TOP_RULER_H).max(ROW_H);

        ScrollArea::vertical()
            .id_salt("arr_rows_scroll")
            .max_height(rows_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for i in 0..track_count {
                    let is_active = project.active_track == i;
                    let rgb = track_accent_color(project.tracks[i].color_idx);
                    let accent = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);

                    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(area_rect.width(), ROW_H), Sense::hover());
                    let hdr_rect = Rect::from_min_max(row_rect.min, Pos2::new(row_rect.left() + HEADER_COL_W, row_rect.bottom()));
                    let lane_rect = Rect::from_min_max(Pos2::new(hdr_rect.right(), row_rect.top()), row_rect.max);

                    let p = ui.painter();
                    p.rect_filled(hdr_rect, 0.0, if is_active { theme_bg_panel() } else { theme_bg_subbar() });
                    p.rect_filled(lane_rect, 0.0, if is_active { theme_bg_subbar() } else { theme_bg_root() });
                    // 底部与竖向分隔线
                    p.line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0_f32, theme_border()));
                    p.line_segment([hdr_rect.right_top(), hdr_rect.right_bottom()], Stroke::new(1.0_f32, theme_border()));
                    // 左侧 4px 音轨色条
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(hdr_rect.left(), hdr_rect.top() + 1.0), Pos2::new(hdr_rect.left() + 4.0, hdr_rect.bottom() - 1.0)),
                        0.0,
                        accent,
                    );

                    // 右侧时间轴泳道
                    let lp = p.with_clip_rect(lane_rect);
                    for b in start_bar..=(start_bar + visible_bars) {
                        let x = bar_to_x(lane_rect.left(), b as f32);
                        lp.line_segment(
                            [Pos2::new(x, lane_rect.top()), Pos2::new(x, lane_rect.bottom())],
                            Stroke::new(0.8_f32, Color32::from_rgb(38, 40, 46)),
                        );
                    }
                    for ev in &project.tempo_map {
                        let tx = bar_to_x(lane_rect.left(), ev.tick as f32 / ticks_per_bar);
                        if tx >= lane_rect.left() && tx <= lane_rect.right() {
                            lp.line_segment(
                                [Pos2::new(tx, lane_rect.top()), Pos2::new(tx, lane_rect.bottom())],
                                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(ACCENT_AMBER.r(), ACCENT_AMBER.g(), ACCENT_AMBER.b(), 120)),
                            );
                        }
                    }
                    {
                        let trk = &project.tracks[i];
                        let visible_notes: Vec<_> = trk.notes.iter().filter(|n| !is_sil_note(n)).collect();
                        if !visible_notes.is_empty() {
                            // Single pass for clip bounds & pitch range
                            let mut min_tick = i64::MAX;
                            let mut max_tick = i64::MIN;
                            let mut min_tone = i32::MAX;
                            let mut max_tone = i32::MIN;
                            for n in &visible_notes {
                                min_tick = min_tick.min(n.pos_tick);
                                max_tick = max_tick.max(n.pos_tick + n.dur_tick);
                                min_tone = min_tone.min(n.tone);
                                max_tone = max_tone.max(n.tone);
                            }
                            let tone_span = (max_tone - min_tone).max(6) as f32;

                            // Build sorted visual segment boundaries from `segment_cuts`
                            let mut bounds: Vec<i64> = Vec::with_capacity(trk.segment_cuts.len() + 2);
                            bounds.push(min_tick);
                            for &c in &trk.segment_cuts {
                                if c > min_tick && c < max_tick {
                                    bounds.push(c);
                                }
                            }
                            bounds.push(max_tick);
                            bounds.sort_unstable();
                            bounds.dedup();
                            let multi_seg = bounds.len() > 2;
                            let vis_l = lane_rect.left() - 2.0;
                            let vis_r = lane_rect.right() + 2.0;
                            let short_s: String = trk.singer_name.chars().take(10).collect();

                            for (seg_idx, w) in bounds.windows(2).enumerate() {
                                let st0 = w[0];
                                let st1 = w[1];
                                let cx0 = bar_to_x(lane_rect.left(), st0 as f32 / ticks_per_bar);
                                let cx1 = bar_to_x(lane_rect.left(), st1 as f32 / ticks_per_bar).max(cx0 + 10.0);
                                if cx1 < lane_rect.left() || cx0 > lane_rect.right() {
                                    continue;
                                }
                                let seg_gap = if multi_seg { 1.5_f32 } else { 0.0 };
                                let clip_rect = Rect::from_min_max(
                                    Pos2::new(cx0 + seg_gap, lane_rect.top() + 3.0),
                                    Pos2::new((cx1 - seg_gap).max(cx0 + seg_gap + 6.0), lane_rect.bottom() - 3.0),
                                );
                                let alpha = if trk.mute { 18 } else if is_active { 56 } else { 34 };
                                lp.rect_filled(clip_rect, CornerRadius::same(2), Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], alpha));
                                lp.rect_stroke(
                                    clip_rect,
                                    CornerRadius::same(2),
                                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], if trk.mute { 65 } else { 150 })),
                                    StrokeKind::Inside,
                                );
                                let title = if multi_seg {
                                    if trk.singer_name.is_empty() {
                                        format!("{} · #{}", trk.name, seg_idx + 1)
                                    } else {
                                        format!("{} #{} · {}", trk.name, seg_idx + 1, short_s)
                                    }
                                } else if trk.singer_name.is_empty() {
                                    trk.name.clone()
                                } else {
                                    format!("{} · {}", trk.name, short_s)
                                };
                                lp.with_clip_rect(clip_rect.shrink2(Vec2::new(4.0, 1.0))).text(
                                    Pos2::new(clip_rect.left() + 4.0, clip_rect.top() + 7.5),
                                    Align2::LEFT_CENTER,
                                    title,
                                    FontId::proportional(9.8),
                                    Color32::from_white_alpha(if trk.mute { 95 } else { 200 }),
                                );
                                let note_top = clip_rect.top() + 15.0;
                                let note_bot = clip_rect.bottom() - 4.0;
                                let note_h_area = (note_bot - note_top).max(10.0);
                                let note_col = Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], if trk.mute { 80 } else { 210 });
                                let mut last_px = i32::MIN;
                                let mut last_py = i32::MIN;
                                for n in &trk.notes {
                                    if is_sil_note(n) {
                                        continue;
                                    }
                                    let n_mid = n.pos_tick + n.dur_tick / 2;
                                    if n_mid < st0 || (seg_idx + 2 < bounds.len() && n_mid >= st1) {
                                        continue;
                                    }
                                    let nx0 = bar_to_x(lane_rect.left(), n.pos_tick as f32 / ticks_per_bar);
                                    let nx1 = bar_to_x(lane_rect.left(), (n.pos_tick + n.dur_tick) as f32 / ticks_per_bar).max(nx0 + 2.0);
                                    if nx1 < vis_l || nx0 > vis_r {
                                        continue;
                                    }
                                    let u = (n.tone - min_tone) as f32 / tone_span;
                                    let ny = note_bot - u * (note_h_area - 2.0);
                                    let px_i = nx0.round() as i32;
                                    let py_i = ny.round() as i32;
                                    if px_i == last_px && py_i == last_py && (nx1 - nx0) <= 3.0 {
                                        continue;
                                    }
                                    last_px = px_i;
                                    last_py = py_i;
                                    lp.rect_filled(
                                        Rect::from_min_max(Pos2::new(nx0, ny - 2.0), Pos2::new(nx1, ny)),
                                        0.0,
                                        note_col,
                                    );
                                }
                            }
                            // Cut seam vertical markers
                            for &c in &trk.segment_cuts {
                                let cx = bar_to_x(lane_rect.left(), c as f32 / ticks_per_bar);
                                if cx >= lane_rect.left() && cx <= lane_rect.right() {
                                    lp.line_segment(
                                        [Pos2::new(cx, lane_rect.top() + 2.0), Pos2::new(cx, lane_rect.bottom() - 2.0)],
                                        Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(ACCENT_AMBER.r(), ACCENT_AMBER.g(), ACCENT_AMBER.b(), 165)),
                                    );
                                }
                            }
                        } else {
                            lp.text(
                                Pos2::new(lane_rect.left() + 10.0, lane_rect.center().y),
                                Align2::LEFT_CENTER,
                                tr(lang, "Empty"),
                                FontId::proportional(10.0),
                                theme_text_muted(),
                            );
                        }
                    }

                    if ph_rx >= lane_rect.left() && ph_rx <= lane_rect.right() {
                        lp.line_segment(
                            [Pos2::new(ph_rx, lane_rect.top()), Pos2::new(ph_rx, lane_rect.bottom())],
                            Stroke::new(1.3_f32, theme_accent()),
                        );
                    }

                    // Split tool hover preview & bar:beat badge
                    let arr_alt = ui.input(|inp| inp.modifiers.alt);
                    let snap_cut_tick = |px: f32| -> i64 {
                        let raw_bar = ((px - lane_rect.left() + arr_sx) / ppb_bar).max(0.0);
                        let raw_tick = (raw_bar * ticks_per_bar).round() as i64;
                        if arr_alt {
                            raw_tick.max(0)
                        } else {
                            let step = project.resolution.max(1); // snap to beat
                            (((raw_tick as f64 / step as f64).round() as i64) * step).max(0)
                        }
                    };
                    let lane_resp = ui.interact(lane_rect, egui::Id::new(("arr_lane_click", i)), Sense::click_and_drag());
                    if self.tool == ArrTool::Drag {
                        let dragging_this = self.seg_drag.is_some_and(|sd| sd.track_idx == i);
                        if dragging_this {
                            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                        } else if lane_resp.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::Grab);
                        }
                        if lane_resp.drag_started_by(egui::PointerButton::Primary) {
                            if let Some(pos) = ui.input(|inp| inp.pointer.press_origin().or(inp.pointer.interact_pos())) {
                                let trk = &project.tracks[i];
                                let visible_notes: Vec<_> = trk.notes.iter().filter(|n| !is_sil_note(n)).collect();
                                if !visible_notes.is_empty() {
                                    let min_t = visible_notes.iter().map(|n| n.pos_tick).min().unwrap_or(0);
                                    let max_t = visible_notes.iter().map(|n| n.pos_tick + n.dur_tick).max().unwrap_or(min_t);
                                    let mut bounds: Vec<i64> = Vec::with_capacity(trk.segment_cuts.len() + 2);
                                    bounds.push(min_t);
                                    for &c in &trk.segment_cuts {
                                        if c > min_t && c < max_t {
                                            bounds.push(c);
                                        }
                                    }
                                    bounds.push(max_t);
                                    bounds.sort_unstable();
                                    bounds.dedup();
                                    let multi = bounds.len() > 2;
                                    let hit_seg = bounds.windows(2).find(|w| {
                                        let cx0 = bar_to_x(lane_rect.left(), w[0] as f32 / ticks_per_bar);
                                        let cx1 = bar_to_x(lane_rect.left(), w[1] as f32 / ticks_per_bar).max(cx0 + 10.0);
                                        pos.x >= cx0 && pos.x <= cx1
                                    });
                                    if let Some(w) = hit_seg {
                                        self.seg_drag = Some(SegDragState {
                                            track_idx: i,
                                            start_x: pos.x,
                                            seg_t0: w[0],
                                            seg_t1: w[1],
                                            multi_seg: multi,
                                            last_delta_tick: 0,
                                            snapshot_pushed: false,
                                        });
                                        if project.active_track != i {
                                            project.active_track = i;
                                            out.changed_active_track = true;
                                        }
                                    }
                                }
                            }
                        }
                        if dragging_this && lane_resp.dragged_by(egui::PointerButton::Primary) {
                            if let (Some(mut sd), Some(pos)) = (self.seg_drag, ui.input(|inp| inp.pointer.interact_pos())) {
                                let raw_bars = (pos.x - sd.start_x) / ppb_bar;
                                let raw_delta = (raw_bars * ticks_per_bar).round() as i64;
                                let snapped_delta = if arr_alt {
                                    raw_delta
                                } else {
                                    let step = project.resolution.max(1);
                                    ((raw_delta as f64 / step as f64).round() as i64) * step
                                };
                                let step_dt = snapped_delta - sd.last_delta_tick;
                                if step_dt != 0 {
                                    let trk = &mut project.tracks[i];
                                    let min_movable = trk
                                        .notes
                                        .iter()
                                        .filter(|n| {
                                            if !sd.multi_seg {
                                                true
                                            } else {
                                                let mid = n.pos_tick + n.dur_tick / 2;
                                                mid >= sd.seg_t0 && mid < sd.seg_t1
                                            }
                                        })
                                        .map(|n| n.pos_tick)
                                        .min()
                                        .unwrap_or(0);
                                    let clamped_step = step_dt.max(-min_movable);
                                    if clamped_step != 0 {
                                        if !sd.snapshot_pushed {
                                            out.push_undo = true;
                                            sd.snapshot_pushed = true;
                                        }
                                        for n in &mut trk.notes {
                                            let hit = if !sd.multi_seg {
                                                true
                                            } else {
                                                let mid = n.pos_tick + n.dur_tick / 2;
                                                mid >= sd.seg_t0 && mid < sd.seg_t1
                                            };
                                            if hit {
                                                n.pos_tick = n.pos_tick.saturating_add(clamped_step).max(0);
                                            }
                                        }
                                        if sd.multi_seg {
                                            sd.seg_t0 = sd.seg_t0.saturating_add(clamped_step).max(0);
                                            sd.seg_t1 = sd.seg_t1.saturating_add(clamped_step).max(sd.seg_t0);
                                        } else {
                                            for c in &mut trk.segment_cuts {
                                                *c = (*c).saturating_add(clamped_step).max(0);
                                            }
                                        }
                                        sd.last_delta_tick += clamped_step;
                                        trk.notes.sort_by_key(|n| (n.pos_tick, n.tone));
                                    }
                                    self.seg_drag = Some(sd);
                                }
                            }
                        } else if !dragging_this && lane_resp.dragged_by(egui::PointerButton::Primary) {
                            let dx = ui.input(|inp| inp.pointer.delta().x);
                            if dx.abs() > 0.1 {
                                self.scroll_x = (self.scroll_x - dx).max(0.0);
                                out.user_scrolled_h = true;
                            }
                        }
                        if dragging_this && (lane_resp.drag_stopped() || !ui.input(|inp| inp.pointer.primary_down())) {
                            self.seg_drag = None;
                        }
                    } else if self.tool == ArrTool::Split && lane_resp.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
                        if let Some(hp) = ui.input(|inp| inp.pointer.hover_pos()) {
                            let ct = snap_cut_tick(hp.x);
                            let cx = bar_to_x(lane_rect.left(), ct as f32 / ticks_per_bar);
                            lp.line_segment(
                                [Pos2::new(cx, lane_rect.top()), Pos2::new(cx, lane_rect.bottom())],
                                Stroke::new(1.8_f32, ACCENT_AMBER),
                            );
                            let bar_no = (ct / (project.resolution.max(1) * project.beats_per_bar.max(1) as i64)) + 1;
                            let beat_no = ((ct / project.resolution.max(1)) % project.beats_per_bar.max(1) as i64) + 1;
                            let pill_r = Rect::from_min_size(
                                Pos2::new((cx + 5.0).min(lane_rect.right() - 48.0), lane_rect.top() + 3.0),
                                Vec2::new(42.0, 15.0),
                            );
                            lp.rect_filled(pill_r, CornerRadius::same(2), Color32::from_rgb(20, 22, 26));
                            lp.rect_stroke(pill_r, CornerRadius::same(2), Stroke::new(1.0_f32, ACCENT_AMBER), StrokeKind::Inside);
                            lp.text(pill_r.center(), Align2::CENTER_CENTER, format!("{bar_no}:{beat_no}"), FontId::monospace(9.0), ACCENT_AMBER);
                        }
                    }
                    if lane_resp.clicked() {
                        if self.tool == ArrTool::Split {
                            if let Some(pos) = ui.input(|inp| inp.pointer.interact_pos()) {
                                let cut_tick = snap_cut_tick(pos.x);
                                let mut new_rights = Vec::new();
                                let mut did_change = false;
                                {
                                    let trk = &mut project.tracks[i];
                                    if let (Some(mn), Some(mx)) = (
                                        trk.notes.iter().filter(|n| !is_sil_note(n)).map(|n| n.pos_tick).min(),
                                        trk.notes.iter().filter(|n| !is_sil_note(n)).map(|n| n.pos_tick + n.dur_tick).max(),
                                    ) {
                                        if cut_tick > mn && cut_tick < mx {
                                            if !trk.segment_cuts.contains(&cut_tick) {
                                                out.push_undo = true;
                                                trk.segment_cuts.push(cut_tick);
                                                trk.segment_cuts.sort_unstable();
                                                trk.segment_cuts.dedup();
                                                did_change = true;
                                            }
                                            // Split any note crossing the segment boundary
                                            for n in &mut trk.notes {
                                                let end = n.pos_tick + n.dur_tick;
                                                if !is_sil_note(n) && n.pos_tick < cut_tick && end > cut_tick {
                                                    if !did_change {
                                                        out.push_undo = true;
                                                        did_change = true;
                                                    }
                                                    let mut right = n.clone();
                                                    n.dur_tick = (cut_tick - n.pos_tick).max(15);
                                                    right.pos_tick = cut_tick;
                                                    right.dur_tick = (end - cut_tick).max(15);
                                                    right.lyric = "-".into();
                                                    new_rights.push(right);
                                                }
                                            }
                                        }
                                    }
                                }
                                if !new_rights.is_empty() {
                                    for mut rn in new_rights {
                                        rn.id = project.alloc_note_id();
                                        project.tracks[i].notes.push(rn);
                                    }
                                    project.tracks[i].notes.sort_by_key(|n| (n.pos_tick, n.tone));
                                }
                                let _ = did_change;
                            }
                        } else if project.active_track != i {
                            project.active_track = i;
                            out.changed_active_track = true;
                        }
                    } else if lane_resp.secondary_clicked() {
                        // Right-click near a cut line merges the two adjacent segments back together
                        if let Some(pos) = ui.input(|inp| inp.pointer.interact_pos()) {
                            let trk = &mut project.tracks[i];
                            if let Some(ci) = trk.segment_cuts.iter().position(|&c| {
                                let cx = bar_to_x(lane_rect.left(), c as f32 / ticks_per_bar);
                                (cx - pos.x).abs() <= 8.0
                            }) {
                                out.push_undo = true;
                                trk.segment_cuts.remove(ci);
                            }
                        }
                    }

                    // 左侧紧凑 2 行轨头 UI
                    let inner_hdr = Rect::from_min_max(
                        Pos2::new(hdr_rect.left() + 9.0, hdr_rect.top() + 5.0),
                        Pos2::new(hdr_rect.right() - 7.0, hdr_rect.bottom() - 4.0),
                    );
                    let mut hdr_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner_hdr));
                    hdr_ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        let trk = &mut project.tracks[i];

                        // 第 1 行：色点 + 轨名 + 计数 + M / S + 删
                        ui.horizontal(|ui| {
                            let (dot_r, dot_resp) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::click());
                            ui.painter().circle_filled(dot_r.center(), 4.5, accent);
                            if dot_resp.on_hover_text("切换音轨配色").clicked() {
                                trk.color_idx = (trk.color_idx + 1) % TRACK_PALETTE.len();
                            }

                            let phonemer_w = 96.0;
                            let controls_w = if track_count > 1 { 88.0 } else { 70.0 };
                            let name_w = (ui.available_width() - controls_w - phonemer_w - 8.0).max(48.0);
                            let te = egui::TextEdit::singleline(&mut trk.name)
                                .frame(false)
                                .desired_width(name_w)
                                .font(FontId::proportional(12.0))
                                .text_color(if is_active { theme_text_primary() } else { theme_text_secondary() });
                            if ui.add(te).clicked() && project.active_track != i {
                                project.active_track = i;
                                out.changed_active_track = true;
                            }

                            let phonemer_label = if trk.phonemer_path.is_empty() {
                                "P: Global".to_string()
                            } else {
                                let path = std::path::Path::new(&trk.phonemer_path);
                                format!("P: {}", phonemer_short_name(path))
                            };
                            egui::ComboBox::from_id_salt(("arr_phonemer", i))
                                .selected_text(RichText::new(phonemer_label).size(9.0))
                                .width(phonemer_w)
                                .show_ui(ui, |ui| {
                                    if ui.selectable_label(trk.phonemer_path.is_empty(), tr(lang, "Global phonemer")).clicked() {
                                        if !trk.phonemer_path.is_empty() {
                                            trk.phonemer_path.clear();
                                            for note in &mut trk.notes { note.phoneme.clear(); }
                                            out.changed_track_phonemer = true;
                                            out.push_undo = true;
                                        }
                                    }
                                    for path in phonemers {
                                        let value = path.to_string_lossy().into_owned();
                                        let label = phonemer_menu_name(path);
                                        if ui.selectable_label(trk.phonemer_path == value, label).clicked() {
                                            if trk.phonemer_path != value {
                                                trk.phonemer_path = value;
                                                for note in &mut trk.notes { note.phoneme.clear(); }
                                                out.changed_track_phonemer = true;
                                                out.push_undo = true;
                                            }
                                        }
                                    }
                                });

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if track_count > 1 {
                                    if ui.add(egui::Button::new(RichText::new("×").size(12.0).color(theme_text_muted())).frame(false))
                                        .on_hover_text("删除音轨")
                                        .clicked()
                                    {
                                        remove_idx = Some(i);
                                    }
                                }
                                if ms_pill_btn(ui, "S", trk.solo, theme_accent(), Color32::from_rgb(130, 178, 190))
                                    .on_hover_text("Solo")
                                    .clicked()
                                {
                                    trk.solo = !trk.solo;
                                }
                                if ms_pill_btn(ui, "M", trk.mute, ACCENT_AMBER, Color32::from_rgb(228, 178, 108))
                                    .on_hover_text("Mute")
                                    .clicked()
                                {
                                    trk.mute = !trk.mute;
                                }
                                ui.label(RichText::new(format!("{}", trk.notes.iter().filter(|n| !is_sil_note(n)).count())).monospace().size(10.0).color(theme_text_muted()));
                            });
                        });

                        // 第 2 行：声库选择（AI / UTAU 分组） + dB + Pan
                        ui.horizontal(|ui| {
                            let is_ai_selected = acoustic_models.iter().any(|(n, _)| n == &trk.singer_name);
                            let is_utau_selected = !is_ai_selected
                                && !trk.singer_name.is_empty()
                                && voicebanks.iter().any(|v| v.name == trk.singer_name);
                            let raw_short: String = trk.singer_name.chars().take(12).collect();
                            let combo_label = if trk.singer_name.is_empty() {
                                tr(lang, "Select voice").to_string()
                            } else if is_ai_selected {
                                format!("[AI] {raw_short}")
                            } else if is_utau_selected {
                                format!("[UTAU] {raw_short}")
                            } else {
                                raw_short
                            };
                            egui::ComboBox::from_id_salt(("arr_vb", i))
                                .selected_text(RichText::new(combo_label).size(10.0))
                                .width(150.0)
                                .show_ui(ui, |ui| {
                                    ui.label(
                                        RichText::new(tr(lang, "AI Models"))
                                            .size(9.5)
                                            .strong()
                                            .color(theme_accent()),
                                    );
                                    if acoustic_models.is_empty() {
                                        ui.label(
                                            RichText::new(tr(lang, "  (None detected)"))
                                                .size(9.5)
                                                .color(theme_text_muted()),
                                        );
                                    } else {
                                        for (name, path) in acoustic_models {
                                            if ui.selectable_label(trk.singer_name == *name, name).clicked() {
                                                trk.singer_name = name.clone();
                                                trk.color_override.clear();
                                                out.select_acoustic_model = Some(path.clone());
                                            }
                                        }
                                    }
                                    ui.separator();
                                    ui.label(
                                        RichText::new(tr(lang, "UTAU Voicebanks"))
                                            .size(9.5)
                                            .strong()
                                            .color(ACCENT_AMBER),
                                    );
                                    if voicebanks.is_empty() {
                                        ui.label(
                                            RichText::new(tr(lang, "  (None detected)"))
                                                .size(9.5)
                                                .color(theme_text_muted()),
                                        );
                                    } else {
                                        for (vb_idx, vb) in voicebanks.iter().enumerate() {
                                            let selected = !is_ai_selected && trk.singer_name == vb.name;
                                            if ui.selectable_label(selected, &vb.name).clicked() {
                                                trk.singer_name = vb.name.clone();
                                                trk.color_override.clear();
                                                out.select_utau_vb = Some(vb_idx);
                                            }
                                        }
                                    }
                                });

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                // Stereo Pan knob (bipolar, double-click center)
                                let pan_txt = format_pan(trk.pan);
                                rotary_knob(
                                    ui,
                                    &mut trk.pan,
                                    -1.0,
                                    1.0,
                                    0.0,
                                    true,
                                    ACCENT_AMBER,
                                    pan_txt,
                                    tr(lang, "Pan (dbl-click C)"),
                                );
                                ui.label(RichText::new("P").monospace().size(9.0).color(theme_text_muted()));
                                ui.add_space(2.0);
                                // Volume dB knob (double-click 0.0 dB)
                                let vol_txt = format!("{:+.1}dB", trk.volume_db);
                                rotary_knob(
                                    ui,
                                    &mut trk.volume_db,
                                    -24.0,
                                    6.0,
                                    0.0,
                                    false,
                                    accent,
                                    vol_txt,
                                    tr(lang, "Vol (dbl-click 0dB)"),
                                );
                                ui.label(RichText::new("V").monospace().size(9.0).color(theme_text_muted()));
                            });
                        });
                    });
                }

                // ── 伴奏音频轨道（WAV / MP3 / FLAC / OGG / M4A） ──
                for ai in 0..audio_count {
                    let rgb = track_accent_color(project.audio_tracks[ai].color_idx);
                    let accent = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                    let path_buf = PathBuf::from(&project.audio_tracks[ai].file_path);
                    let decoded = loaded_audio.get(&path_buf);

                    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(area_rect.width(), ROW_H), Sense::hover());
                    let hdr_rect = Rect::from_min_max(row_rect.min, Pos2::new(row_rect.left() + HEADER_COL_W, row_rect.bottom()));
                    let lane_rect = Rect::from_min_max(Pos2::new(hdr_rect.right(), row_rect.top()), row_rect.max);

                    let p = ui.painter();
                    p.rect_filled(hdr_rect, 0.0, theme_bg_subbar());
                    p.rect_filled(lane_rect, 0.0, theme_bg_root());
                    p.line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0_f32, theme_border()));
                    p.line_segment([hdr_rect.right_top(), hdr_rect.right_bottom()], Stroke::new(1.0_f32, theme_border()));
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(hdr_rect.left(), hdr_rect.top() + 1.0), Pos2::new(hdr_rect.left() + 4.0, hdr_rect.bottom() - 1.0)),
                        0.0,
                        accent,
                    );

                    // 右侧伴奏时间轴波形块（支持横向拖拽偏移）
                    let lp = p.with_clip_rect(lane_rect);
                    for b in start_bar..=(start_bar + visible_bars) {
                        let x = bar_to_x(lane_rect.left(), b as f32);
                        lp.line_segment(
                            [Pos2::new(x, lane_rect.top()), Pos2::new(x, lane_rect.bottom())],
                            Stroke::new(0.8_f32, Color32::from_rgb(38, 40, 46)),
                        );
                    }
                    for ev in &project.tempo_map {
                        let tx = bar_to_x(lane_rect.left(), ev.tick as f32 / ticks_per_bar);
                        if tx >= lane_rect.left() && tx <= lane_rect.right() {
                            lp.line_segment(
                                [Pos2::new(tx, lane_rect.top()), Pos2::new(tx, lane_rect.bottom())],
                                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(ACCENT_AMBER.r(), ACCENT_AMBER.g(), ACCENT_AMBER.b(), 120)),
                            );
                        }
                    }
                    let offset_ms = project.audio_tracks[ai].offset_ms.max(0.0);
                    let muted = project.audio_tracks[ai].mute;
                    let mut drag_delta_ms = 0.0f32;
                    if let Some(aud) = decoded {
                        let b0 = project.ms_to_tick(offset_ms) as f32 / ticks_per_bar;
                        let b1 = project.ms_to_tick(offset_ms + aud.duration_ms) as f32 / ticks_per_bar;
                        let cx0 = bar_to_x(lane_rect.left(), b0);
                        let cx1 = bar_to_x(lane_rect.left(), b1).max(cx0 + 18.0);
                        let clip_rect = Rect::from_min_max(
                            Pos2::new(cx0, lane_rect.top() + 3.0),
                            Pos2::new(cx1, lane_rect.bottom() - 3.0),
                        );
                        let alpha = if muted { 18 } else { 42 };
                        lp.rect_filled(clip_rect, CornerRadius::same(2), Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], alpha));
                        lp.rect_stroke(
                            clip_rect,
                            CornerRadius::same(2),
                            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], if muted { 65 } else { 155 })),
                            StrokeKind::Inside,
                        );
                        let clip_w = (cx1 - cx0).max(1.0);
                        let mid_y = (clip_rect.top() + 15.0 + clip_rect.bottom() - 4.0) * 0.5;
                        let half_h = ((clip_rect.bottom() - 4.0) - (clip_rect.top() + 15.0)).max(8.0) * 0.48;
                        let vx0 = cx0.max(lane_rect.left());
                        let vx1 = cx1.min(lane_rect.right());
                        if vx1 > vx0 && !aud.peaks.is_empty() {
                            let n_bins = aud.peaks.len();
                            let wcol = Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], if muted { 75 } else { 195 });
                            let step_px = 2.0_f32;
                            let mut x = vx0;
                            while x < vx1 {
                                let u0 = ((x - cx0) / clip_w).clamp(0.0, 1.0);
                                let u1 = (((x + step_px) - cx0) / clip_w).clamp(0.0, 1.0);
                                let i0 = ((u0 * n_bins as f32).floor() as usize).min(n_bins - 1);
                                let i1 = ((u1 * n_bins as f32).ceil() as usize).clamp(i0 + 1, n_bins);
                                let mut pk = 0.0_f32;
                                for &v in &aud.peaks[i0..i1] {
                                    if v > pk {
                                        pk = v;
                                    }
                                }
                                let h = (pk.clamp(0.0, 1.0) * half_h).max(0.7);
                                lp.line_segment(
                                    [Pos2::new(x + 0.5, mid_y - h), Pos2::new(x + 0.5, mid_y + h)],
                                    Stroke::new(1.2_f32, wcol),
                                );
                                x += step_px;
                            }
                        }
                        let file_lbl = format!(
                            "{}  ({:.1}s)",
                            project.audio_tracks[ai].name,
                            aud.duration_ms / 1000.0
                        );
                        lp.with_clip_rect(clip_rect.shrink2(Vec2::new(4.0, 1.0))).text(
                            Pos2::new(clip_rect.left() + 4.0, clip_rect.top() + 7.5),
                            Align2::LEFT_CENTER,
                            file_lbl,
                            FontId::proportional(9.8),
                            Color32::from_white_alpha(if muted { 95 } else { 205 }),
                        );
                        let vis_clip = clip_rect.intersect(lane_rect);
                        if vis_clip.is_positive() {
                            let c_resp = ui.interact(vis_clip, egui::Id::new(("arr_audio_drag", project.audio_tracks[ai].id)), Sense::drag());
                            if c_resp.hovered() {
                                ui.ctx().set_cursor_icon(CursorIcon::Grab);
                            }
                            if c_resp.dragged() {
                                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                                let dx = ui.input(|inp| inp.pointer.delta().x);
                                let bars_delta = dx / ppb_bar;
                                let local_bpm = project.bpm_at_tick(project.ms_to_tick(offset_ms));
                                let ms_per_bar = 60000.0 * bpb / local_bpm;
                                drag_delta_ms = bars_delta * ms_per_bar;
                            }
                        }
                    } else {
                        lp.text(
                            Pos2::new(lane_rect.left() + 10.0, lane_rect.center().y),
                            Align2::LEFT_CENTER,
                            tr(lang, "Loading audio..."),
                            FontId::proportional(10.0),
                            theme_text_muted(),
                        );
                    }
                    if drag_delta_ms.abs() > 0.01 {
                        project.audio_tracks[ai].offset_ms = (project.audio_tracks[ai].offset_ms + drag_delta_ms).max(0.0);
                    }

                    if ph_rx >= lane_rect.left() && ph_rx <= lane_rect.right() {
                        lp.line_segment(
                            [Pos2::new(ph_rx, lane_rect.top()), Pos2::new(ph_rx, lane_rect.bottom())],
                            Stroke::new(1.3_f32, theme_accent()),
                        );
                    }

                    // 左侧伴奏轨头
                    let inner_hdr = Rect::from_min_max(
                        Pos2::new(hdr_rect.left() + 9.0, hdr_rect.top() + 5.0),
                        Pos2::new(hdr_rect.right() - 7.0, hdr_rect.bottom() - 4.0),
                    );
                    let mut hdr_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner_hdr));
                    hdr_ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        let at = &mut project.audio_tracks[ai];

                        ui.horizontal(|ui| {
                            let (badge_r, _) = ui.allocate_exact_size(Vec2::new(28.0, 14.0), Sense::hover());
                            ui.painter().rect_filled(badge_r, CornerRadius::same(2), Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], 65));
                            ui.painter().text(badge_r.center(), Align2::CENTER_CENTER, "BGM", FontId::monospace(8.5), theme_text_primary());

                            let name_w = (ui.available_width() - 70.0).max(58.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut at.name)
                                    .frame(false)
                                    .desired_width(name_w)
                                    .font(FontId::proportional(11.5))
                                    .text_color(theme_text_primary()),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.add(egui::Button::new(RichText::new("×").size(12.0).color(theme_text_muted())).frame(false))
                                    .on_hover_text(tr(lang, "Remove audio track"))
                                    .clicked()
                                {
                                    remove_audio_idx = Some(ai);
                                }
                                if ms_pill_btn(ui, "S", at.solo, theme_accent(), Color32::from_rgb(130, 178, 190))
                                    .on_hover_text("Solo")
                                    .clicked()
                                {
                                    at.solo = !at.solo;
                                }
                                if ms_pill_btn(ui, "M", at.mute, ACCENT_AMBER, Color32::from_rgb(228, 178, 108))
                                    .on_hover_text("Mute")
                                    .clicked()
                                {
                                    at.mute = !at.mute;
                                }
                            });
                        });

                        ui.horizontal(|ui| {
                            let mut off_s = at.offset_ms / 1000.0;
                            let off_dv = ui.add(
                                egui::DragValue::new(&mut off_s)
                                    .range(0.0..=600.0)
                                    .speed(0.05)
                                    .suffix("s")
                                    .fixed_decimals(2),
                            ).on_hover_text(tr(lang, "Start offset (dbl-click 0)"));
                            if off_dv.changed() {
                                at.offset_ms = (off_s * 1000.0).max(0.0);
                            }
                            if off_dv.double_clicked() {
                                at.offset_ms = 0.0;
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                let pan_txt = format_pan(at.pan);
                                rotary_knob(
                                    ui,
                                    &mut at.pan,
                                    -1.0,
                                    1.0,
                                    0.0,
                                    true,
                                    ACCENT_AMBER,
                                    pan_txt,
                                    tr(lang, "Pan (dbl-click C)"),
                                );
                                ui.label(RichText::new("P").monospace().size(9.0).color(theme_text_muted()));
                                ui.add_space(2.0);
                                let vol_txt = format!("{:+.1}dB", at.volume_db);
                                rotary_knob(
                                    ui,
                                    &mut at.volume_db,
                                    -24.0,
                                    6.0,
                                    -3.0,
                                    false,
                                    accent,
                                    vol_txt,
                                    tr(lang, "Vol (dbl-click -3dB)"),
                                );
                                ui.label(RichText::new("V").monospace().size(9.0).color(theme_text_muted()));
                            });
                        });
                    });
                }
            });

        if let Some(idx) = remove_idx {
            out.push_undo = true;
            project.remove_track(idx);
            out.changed_active_track = true;
        }
        if let Some(ai) = remove_audio_idx {
            out.push_undo = true;
            project.remove_audio_track(ai);
        }

        // Inline ruler double-click BPM editor popover
        if let Some(mut edit) = self.bpm_edit {
            let screen = ui.ctx().screen_rect();
            let bpb_i = project.beats_per_bar.max(1) as i64;
            let res_i = project.resolution.max(1);
            let bar_no = edit.tick / (res_i * bpb_i) + 1;
            let beat_no = (edit.tick / res_i) % bpb_i + 1;
            let exists_marker = edit.tick > 0 && project.tempo_map.iter().any(|e| e.tick == edit.tick);
            let just_opened = edit.focus_req;
            let pop_w = if exists_marker { 196.0_f32 } else { 168.0_f32 };
            let clamped = Pos2::new(
                edit.pos.x.min((screen.right() - pop_w - 8.0).max(screen.left())),
                (edit.pos.y + 10.0).min((screen.bottom() - 34.0).max(screen.top())),
            );
            let mut do_apply = false;
            let mut do_delete = false;
            let mut do_cancel = false;

            let area_resp = egui::Area::new(egui::Id::new("arr_bpm_edit_popover"))
                .fixed_pos(clamped)
                .order(egui::Order::Tooltip)
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(theme_bg_panel())
                        .stroke(Stroke::new(1.0_f32, ACCENT_AMBER))
                        .corner_radius(CornerRadius::same(3))
                        .inner_margin(egui::Margin::symmetric(6, 4))
                        .show(ui, |ui| {
                            ui.set_max_width(pop_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                let tip = if edit.tick == 0 { "Base BPM" } else { "BPM" };
                                ui.label(RichText::new(format!("{bar_no}:{beat_no}")).monospace().size(9.5).color(ACCENT_AMBER))
                                    .on_hover_text(tip);
                                let dv = ui.add_sized(
                                    [48.0, 18.0],
                                    egui::DragValue::new(&mut edit.draft_bpm)
                                        .range(30.0..=300.0)
                                        .speed(0.5)
                                        .fixed_decimals(1),
                                );
                                if edit.focus_req {
                                    dv.request_focus();
                                    edit.focus_req = false;
                                }
                                if ui.add(egui::Button::new(RichText::new(tr(lang, "OK")).size(9.5)).min_size(Vec2::new(24.0, 18.0))).clicked() {
                                    do_apply = true;
                                }
                                if exists_marker && ui.add(egui::Button::new(RichText::new(tr(lang, "Del")).size(9.5).color(Color32::from_rgb(220, 128, 128))).min_size(Vec2::new(22.0, 18.0))).clicked() {
                                    do_delete = true;
                                }
                                if ui.add(egui::Button::new(RichText::new("×").size(10.5).color(theme_text_muted())).frame(false)).clicked() {
                                    do_cancel = true;
                                }
                            });
                        });
                });

            if ui.input(|i| i.key_pressed(Key::Escape)) {
                do_cancel = true;
            } else if ui.input(|i| i.key_pressed(Key::Enter)) {
                do_apply = true;
            }
            let pop_rect = area_resp.response.rect;
            if !just_opened
                && ui.input(|i| i.pointer.primary_pressed())
                && ui.input(|i| i.pointer.press_origin()).is_some_and(|p| !pop_rect.contains(p))
            {
                do_cancel = true;
            }

            if do_apply {
                out.push_undo = true;
                project.set_tempo_at_tick(edit.tick, edit.draft_bpm);
                self.bpm_edit = None;
            } else if do_delete {
                out.push_undo = true;
                project.remove_tempo_at_tick(edit.tick);
                self.bpm_edit = None;
            } else if do_cancel {
                self.bpm_edit = None;
            } else {
                self.bpm_edit = Some(edit);
            }
        }

        out
    }
}
