// 顶部横向编曲音轨区（参照 Synthesizer V Studio / OpenUtau 经典布局）：
// 左侧紧凑 2 行轨头（264px × 56px）+ 右侧对齐水平时间轴（声部 Clips + 缩略音符预览 + 播放游标）
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Pos2, Rect, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, Vec2,
};

use crate::audio_track::DecodedAudio;
use crate::i18n::{tr, Lang};
use crate::project::{ms_to_tick, tick_to_ms, track_accent_color, Project, TRACK_PALETTE};
use crate::voicebank::{Voicebank, VoicebankSummary};

const BG_HEADER: Color32 = Color32::from_rgb(35, 37, 42);
const BG_HEADER_ACTIVE: Color32 = Color32::from_rgb(44, 47, 54);
const BG_LANE: Color32 = Color32::from_rgb(24, 25, 28);
const BG_LANE_ACTIVE: Color32 = Color32::from_rgb(29, 31, 35);
const BG_RULER: Color32 = Color32::from_rgb(34, 36, 40);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(58, 61, 68);
const ACCENT_STEEL: Color32 = Color32::from_rgb(86, 144, 156);
const ACCENT_AMBER: Color32 = Color32::from_rgb(206, 146, 72);
const ACCENT_SAGE: Color32 = Color32::from_rgb(96, 154, 122);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(220, 224, 230);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(151, 156, 166);
const TEXT_MUTED: Color32 = Color32::from_rgb(106, 111, 120);

pub const HEADER_COL_W: f32 = 276.0;
pub const TOP_RULER_H: f32 = 22.0;
pub const ROW_H: f32 = 50.0;

pub struct ArrangementState {
    pub height: f32,
    pub px_per_bar: f32,
    pub scroll_x: f32,
    pub last_lane_w: f32,
}

impl Default for ArrangementState {
    fn default() -> Self {
        Self {
            height: 156.0,
            px_per_bar: 68.0,
            scroll_x: 0.0,
            last_lane_w: 720.0,
        }
    }
}

pub struct ArrangementOutput {
    pub changed_active_track: bool,
    pub push_undo: bool,
    pub load_vb_for_track: Option<(usize, usize)>,
    pub request_import_audio: bool,
    pub scrub_ms: Option<f32>,
    pub user_scrolled_h: bool,
}

fn encode_color_spec(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() && suffix.is_empty() {
        String::new()
    } else if prefix.is_empty() {
        suffix.to_string()
    } else {
        format!("{prefix}\t{suffix}")
    }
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
    let fg = if active { Color32::from_rgb(20, 22, 25) } else { TEXT_SECONDARY };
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
        voicebanks: &[VoicebankSummary],
        loaded_vbs: &HashMap<PathBuf, Arc<Voicebank>>,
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
            load_vb_for_track: None,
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
        let bpm = project.bpm.max(20.0);
        let ppb_bar = self.px_per_bar.max(28.0);
        let arr_sx = self.scroll_x;
        let bar_to_x = |left: f32, bar: f32| left + bar * ppb_bar - arr_sx;
        let ph_bar = (playhead_ms.max(0.0) * bpm) / (60000.0 * bpb);
        let start_bar = (arr_sx / ppb_bar).floor().max(0.0) as i32;
        let visible_bars = (lane_w / ppb_bar).ceil() as i32 + 2;

        // ── 顶部 24px 标题与小节标尺 ──
        let (ruler_row_rect, _) = ui.allocate_exact_size(Vec2::new(area_rect.width(), TOP_RULER_H), Sense::hover());
        let left_top = Rect::from_min_max(ruler_row_rect.min, Pos2::new(ruler_row_rect.left() + HEADER_COL_W, ruler_row_rect.bottom()));
        let right_top = Rect::from_min_max(Pos2::new(left_top.right(), ruler_row_rect.top()), ruler_row_rect.max);

        let painter = ui.painter();
        painter.rect_filled(left_top, 0.0, BG_RULER);
        painter.rect_filled(right_top, 0.0, BG_RULER);
        painter.line_segment([left_top.left_bottom(), right_top.right_bottom()], Stroke::new(1.0_f32, BORDER_SUBTLE));
        painter.line_segment([left_top.right_top(), left_top.right_bottom()], Stroke::new(1.0_f32, BORDER_SUBTLE));

        // 左侧标题 + 新增音轨按钮
        {
            let mut add_rect_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_top.shrink2(Vec2::new(8.0, 1.0))));
            add_rect_ui.horizontal_centered(|ui| {
                ui.label(RichText::new(tr(lang, "Tracks", "音轨", "トラック")).strong().size(11.0).color(TEXT_SECONDARY));
                ui.add_space(4.0);
                let total_t = project.tracks.len() + project.audio_tracks.len();
                ui.label(RichText::new(format!("({total_t})")).monospace().size(10.0).color(TEXT_MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(RichText::new("+").size(12.0).color(TEXT_PRIMARY)).min_size(Vec2::new(20.0, 16.0)))
                        .on_hover_text(tr(lang, "Add vocal track", "新增人声音轨", "ボーカルトラック追加"))
                        .clicked()
                    {
                        out.push_undo = true;
                        let default_singer = project
                            .tracks
                            .get(project.active_track)
                            .map(|t| t.singer_name.clone())
                            .filter(|s| !s.is_empty())
                            .or_else(|| voicebanks.first().map(|v| v.name.clone()))
                            .unwrap_or_default();
                        project.add_track(default_singer);
                        out.changed_active_track = true;
                    }
                    if ui.add(egui::Button::new(RichText::new("♪+").size(10.5).color(ACCENT_SAGE)).min_size(Vec2::new(24.0, 16.0)))
                        .on_hover_text(tr(lang, "Import audio track (BGM)", "导入伴奏音频轨", "伴奏オーディオ読込"))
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
                Color32::from_rgba_unmultiplied(ACCENT_STEEL.r(), ACCENT_STEEL.g(), ACCENT_STEEL.b(), 175),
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
                    TEXT_MUTED,
                );
            }
        }
        if !chunk_states.is_empty() && chunk_ms > 1.0 {
            let strip_y0 = right_top.bottom() - 2.0;
            let strip_y1 = right_top.bottom();
            for (ci, &st) in chunk_states.iter().enumerate() {
                let t0_ms = range_start_ms + ci as f32 * chunk_ms;
                let t1_ms = t0_ms + chunk_ms;
                let b0 = ms_to_tick(t0_ms, bpm, project.resolution) as f32 / ticks_per_bar;
                let b1 = ms_to_tick(t1_ms, bpm, project.resolution) as f32 / ticks_per_bar;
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
        let ph_rx = bar_to_x(right_top.left(), ph_bar);
        if ph_rx >= right_top.left() && ph_rx <= right_top.right() {
            let head = vec![
                Pos2::new(ph_rx - 4.0, right_top.bottom() - 8.0),
                Pos2::new(ph_rx + 4.0, right_top.bottom() - 8.0),
                Pos2::new(ph_rx, right_top.bottom()),
            ];
            rp.add(egui::Shape::convex_polygon(head, ACCENT_STEEL, Stroke::NONE));
        }

        let ruler_resp = ui.interact(right_top, egui::Id::new("arr_ruler_scrub"), Sense::click_and_drag());
        if ruler_resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if ruler_resp.clicked() || ruler_resp.dragged() {
            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                let bar = ((pos.x - right_top.left() + arr_sx) / ppb_bar).max(0.0);
                let tick = (bar * ticks_per_bar).round() as i64;
                out.scrub_ms = Some(tick_to_ms(tick, bpm, project.resolution));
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
                    p.rect_filled(hdr_rect, 0.0, if is_active { BG_HEADER_ACTIVE } else { BG_HEADER });
                    p.rect_filled(lane_rect, 0.0, if is_active { BG_LANE_ACTIVE } else { BG_LANE });
                    // 底部与竖向分隔线
                    p.line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0_f32, BORDER_SUBTLE));
                    p.line_segment([hdr_rect.right_top(), hdr_rect.right_bottom()], Stroke::new(1.0_f32, BORDER_SUBTLE));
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
                    {
                        let trk = &project.tracks[i];
                        if !trk.notes.is_empty() {
                            let min_tick = trk.notes.iter().map(|n| n.pos_tick).min().unwrap_or(0);
                            let max_tick = trk.notes.iter().map(|n| n.pos_tick + n.dur_tick).max().unwrap_or(480);
                            let min_tone = trk.notes.iter().map(|n| n.tone).min().unwrap_or(60);
                            let max_tone = trk.notes.iter().map(|n| n.tone).max().unwrap_or(72);
                            let tone_span = (max_tone - min_tone).max(6) as f32;

                            let cx0 = bar_to_x(lane_rect.left(), min_tick as f32 / ticks_per_bar);
                            let cx1 = bar_to_x(lane_rect.left(), max_tick as f32 / ticks_per_bar).max(cx0 + 18.0);
                            let clip_rect = Rect::from_min_max(
                                Pos2::new(cx0, lane_rect.top() + 3.0),
                                Pos2::new(cx1, lane_rect.bottom() - 3.0),
                            );
                            let alpha = if trk.mute { 18 } else if is_active { 56 } else { 34 };
                            lp.rect_filled(clip_rect, CornerRadius::same(2), Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], alpha));
                            lp.rect_stroke(
                                clip_rect,
                                CornerRadius::same(2),
                                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], if trk.mute { 65 } else { 150 })),
                                StrokeKind::Inside,
                            );
                            let title = if trk.singer_name.is_empty() {
                                trk.name.clone()
                            } else {
                                let short_s: String = trk.singer_name.chars().take(10).collect();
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
                            for n in &trk.notes {
                                let nx0 = bar_to_x(lane_rect.left(), n.pos_tick as f32 / ticks_per_bar);
                                let nx1 = bar_to_x(lane_rect.left(), (n.pos_tick + n.dur_tick) as f32 / ticks_per_bar).max(nx0 + 2.0);
                                let u = (n.tone - min_tone) as f32 / tone_span;
                                let ny = note_bot - u * (note_h_area - 2.0);
                                lp.rect_filled(
                                    Rect::from_min_max(Pos2::new(nx0, ny - 2.0), Pos2::new(nx1, ny)),
                                    0.0,
                                    note_col,
                                );
                            }
                        } else {
                            lp.text(
                                Pos2::new(lane_rect.left() + 10.0, lane_rect.center().y),
                                Align2::LEFT_CENTER,
                                tr(lang, "Empty", "空", "空"),
                                FontId::proportional(10.0),
                                TEXT_MUTED,
                            );
                        }
                    }

                    if ph_rx >= lane_rect.left() && ph_rx <= lane_rect.right() {
                        lp.line_segment(
                            [Pos2::new(ph_rx, lane_rect.top()), Pos2::new(ph_rx, lane_rect.bottom())],
                            Stroke::new(1.3_f32, ACCENT_STEEL),
                        );
                    }

                    let lane_resp = ui.interact(lane_rect, egui::Id::new(("arr_lane_click", i)), Sense::click());
                    if lane_resp.clicked() && project.active_track != i {
                        project.active_track = i;
                        out.changed_active_track = true;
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

                            let name_w = (ui.available_width() - if track_count > 1 { 88.0 } else { 70.0 }).max(58.0);
                            let te = egui::TextEdit::singleline(&mut trk.name)
                                .frame(false)
                                .desired_width(name_w)
                                .font(FontId::proportional(12.0))
                                .text_color(if is_active { TEXT_PRIMARY } else { TEXT_SECONDARY });
                            if ui.add(te).clicked() && project.active_track != i {
                                project.active_track = i;
                                out.changed_active_track = true;
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if track_count > 1 {
                                    if ui.add(egui::Button::new(RichText::new("×").size(12.0).color(TEXT_MUTED)).frame(false))
                                        .on_hover_text("删除音轨")
                                        .clicked()
                                    {
                                        remove_idx = Some(i);
                                    }
                                }
                                if ms_pill_btn(ui, "S", trk.solo, ACCENT_STEEL, Color32::from_rgb(130, 178, 190))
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
                                ui.label(RichText::new(format!("{}", trk.notes.len())).monospace().size(10.0).color(TEXT_MUTED));
                            });
                        });

                        // 第 2 行：紧凑声库 + 音色 + dB + Pan
                        ui.horizontal(|ui| {
                            let singer_display = if trk.singer_name.is_empty() {
                                voicebanks.first().map(|v| v.name.as_str()).unwrap_or("无声库")
                            } else {
                                trk.singer_name.as_str()
                            };
                            let matched_vb = voicebanks
                                .iter()
                                .find(|v| v.name == trk.singer_name || (!trk.singer_name.is_empty() && (v.name.contains(&trk.singer_name) || trk.singer_name.contains(&v.name))))
                                .or_else(|| voicebanks.first())
                                .and_then(|v| loaded_vbs.get(&v.root_dir));
                            let has_colors = matched_vb.is_some_and(|vb| vb.color_options.len() > 1);
                            let vb_w = if has_colors { 90.0 } else { 150.0 };
                            let max_chars = if has_colors { 6 } else { 11 };
                            let mut short_label: String = singer_display.chars().take(max_chars).collect();
                            if singer_display.chars().count() > max_chars {
                                short_label.push('…');
                            }
                            egui::ComboBox::from_id_salt(("arr_vb", i))
                                .selected_text(RichText::new(short_label).size(10.0))
                                .width(vb_w)
                                .show_ui(ui, |ui| {
                                    for (vidx, vb) in voicebanks.iter().enumerate() {
                                        if ui.selectable_label(trk.singer_name == vb.name, &vb.name).clicked() {
                                            trk.singer_name = vb.name.clone();
                                            trk.color_override.clear();
                                            out.load_vb_for_track = Some((i, vidx));
                                        }
                                    }
                                });

                            if let Some(vb) = matched_vb {
                                if vb.color_options.len() > 1 {
                                    let cur_spec = trk.color_override.clone();
                                    let cur_lbl: String = vb
                                        .color_options
                                        .iter()
                                        .find(|c| encode_color_spec(&c.prefix, &c.suffix) == cur_spec)
                                        .map(|c| {
                                            let base = c.label.split(['(', '（']).next().unwrap_or(&c.label).trim();
                                            if base == "默认" {
                                                "Def".to_string()
                                            } else {
                                                base.chars().take(4).collect()
                                            }
                                        })
                                        .unwrap_or_else(|| "Def".into());
                                    egui::ComboBox::from_id_salt(("arr_clr", i))
                                        .selected_text(RichText::new(cur_lbl).size(9.8).color(TEXT_SECONDARY))
                                        .width(54.0)
                                        .show_ui(ui, |ui| {
                                            for c in &vb.color_options {
                                                let spec = encode_color_spec(&c.prefix, &c.suffix);
                                                if ui.selectable_label(cur_spec == spec, &c.label).clicked() {
                                                    trk.color_override = spec;
                                                }
                                            }
                                        });
                                }
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                // 声像 Pan 拖动调整（双击归中）
                                let pan_dv = ui.add(
                                    egui::DragValue::new(&mut trk.pan)
                                        .range(-1.0..=1.0)
                                        .speed(0.02)
                                        .custom_formatter(|v, _| format_pan(v as f32)),
                                ).on_hover_text("拖拽调整声像（双击归中）");
                                if pan_dv.double_clicked() {
                                    trk.pan = 0.0;
                                }
                                // 音量 dB 拖动调整（双击归零）
                                let vol_dv = ui.add(
                                    egui::DragValue::new(&mut trk.volume_db)
                                        .range(-24.0..=6.0)
                                        .speed(0.2)
                                        .suffix("dB")
                                        .fixed_decimals(1),
                                ).on_hover_text("拖拽调整音量 dB（双击归零）");
                                if vol_dv.double_clicked() {
                                    trk.volume_db = 0.0;
                                }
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
                    p.rect_filled(hdr_rect, 0.0, BG_HEADER);
                    p.rect_filled(lane_rect, 0.0, BG_LANE);
                    p.line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0_f32, BORDER_SUBTLE));
                    p.line_segment([hdr_rect.right_top(), hdr_rect.right_bottom()], Stroke::new(1.0_f32, BORDER_SUBTLE));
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
                    let offset_ms = project.audio_tracks[ai].offset_ms.max(0.0);
                    let muted = project.audio_tracks[ai].mute;
                    let mut drag_delta_ms = 0.0f32;
                    if let Some(aud) = decoded {
                        let b0 = ms_to_tick(offset_ms, bpm, project.resolution) as f32 / ticks_per_bar;
                        let b1 = ms_to_tick(offset_ms + aud.duration_ms, bpm, project.resolution) as f32 / ticks_per_bar;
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
                                let ms_per_bar = 60000.0 * bpb / bpm;
                                drag_delta_ms = bars_delta * ms_per_bar;
                            }
                        }
                    } else {
                        lp.text(
                            Pos2::new(lane_rect.left() + 10.0, lane_rect.center().y),
                            Align2::LEFT_CENTER,
                            tr(lang, "Loading audio...", "正在解码伴奏...", "伴奏読込中..."),
                            FontId::proportional(10.0),
                            TEXT_MUTED,
                        );
                    }
                    if drag_delta_ms.abs() > 0.01 {
                        project.audio_tracks[ai].offset_ms = (project.audio_tracks[ai].offset_ms + drag_delta_ms).max(0.0);
                    }

                    if ph_rx >= lane_rect.left() && ph_rx <= lane_rect.right() {
                        lp.line_segment(
                            [Pos2::new(ph_rx, lane_rect.top()), Pos2::new(ph_rx, lane_rect.bottom())],
                            Stroke::new(1.3_f32, ACCENT_STEEL),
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
                            ui.painter().text(badge_r.center(), Align2::CENTER_CENTER, "BGM", FontId::monospace(8.5), TEXT_PRIMARY);

                            let name_w = (ui.available_width() - 70.0).max(58.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut at.name)
                                    .frame(false)
                                    .desired_width(name_w)
                                    .font(FontId::proportional(11.5))
                                    .text_color(TEXT_PRIMARY),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.add(egui::Button::new(RichText::new("×").size(12.0).color(TEXT_MUTED)).frame(false))
                                    .on_hover_text(tr(lang, "Remove audio track", "移除伴奏轨", "伴奏削除"))
                                    .clicked()
                                {
                                    remove_audio_idx = Some(ai);
                                }
                                if ms_pill_btn(ui, "S", at.solo, ACCENT_STEEL, Color32::from_rgb(130, 178, 190))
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
                            ).on_hover_text(tr(lang, "Start offset (dbl-click 0)", "起始偏移秒（双击归零）", "開始オフセット（複クリックで0）"));
                            if off_dv.changed() {
                                at.offset_ms = (off_s * 1000.0).max(0.0);
                            }
                            if off_dv.double_clicked() {
                                at.offset_ms = 0.0;
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let pan_dv = ui.add(
                                    egui::DragValue::new(&mut at.pan)
                                        .range(-1.0..=1.0)
                                        .speed(0.02)
                                        .custom_formatter(|v, _| format_pan(v as f32)),
                                );
                                if pan_dv.double_clicked() {
                                    at.pan = 0.0;
                                }
                                let vol_dv = ui.add(
                                    egui::DragValue::new(&mut at.volume_db)
                                        .range(-24.0..=6.0)
                                        .speed(0.2)
                                        .suffix("dB")
                                        .fixed_decimals(1),
                                );
                                if vol_dv.double_clicked() {
                                    at.volume_db = -3.0;
                                }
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

        out
    }
}
