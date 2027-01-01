use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use eframe::egui::Color32;

static THEME_LIGHT: AtomicBool = AtomicBool::new(false);
static THEME_ACCENT_RGB: AtomicU32 = AtomicU32::new((86 << 16) | (144 << 8) | 156);

pub fn set_theme_palette(light: bool, accent: [u8; 3]) {
    THEME_LIGHT.store(light, Ordering::Relaxed);
    THEME_ACCENT_RGB.store(((accent[0] as u32) << 16) | ((accent[1] as u32) << 8) | accent[2] as u32, Ordering::Relaxed);
}

fn palette_color(dark: [u8; 3], light: [u8; 3]) -> Color32 {
    let rgb = if THEME_LIGHT.load(Ordering::Relaxed) { light } else { dark };
    Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}

pub fn theme_bg_root() -> Color32 { palette_color([24, 25, 28], [241, 243, 246]) }
pub fn theme_bg_panel() -> Color32 { palette_color([34, 36, 40], [250, 251, 253]) }
pub fn theme_bg_subbar() -> Color32 { palette_color([40, 42, 47], [231, 234, 239]) }
pub fn theme_bg_ctrl() -> Color32 { palette_color([49, 52, 58], [222, 226, 232]) }
pub fn theme_bg_ctrl_hover() -> Color32 { palette_color([62, 66, 74], [210, 216, 224]) }
pub fn theme_border() -> Color32 { palette_color([58, 61, 68], [192, 199, 209]) }
pub fn theme_border_strong() -> Color32 { palette_color([76, 80, 89], [164, 173, 185]) }
pub fn theme_text_primary() -> Color32 { palette_color([220, 224, 230], [34, 40, 48]) }
pub fn theme_text_secondary() -> Color32 { palette_color([151, 156, 166], [82, 91, 103]) }
pub fn theme_text_muted() -> Color32 { palette_color([106, 111, 120], [116, 126, 139]) }
pub fn theme_piano_white() -> Color32 { palette_color([28, 30, 34], [248, 249, 251]) }
pub fn theme_piano_black() -> Color32 { palette_color([23, 25, 29], [224, 228, 234]) }
pub fn theme_accent() -> Color32 {
    let rgb = THEME_ACCENT_RGB.load(Ordering::Relaxed);
    Color32::from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
}
pub fn theme_accent_active_bg() -> Color32 {
    let accent = THEME_ACCENT_RGB.load(Ordering::Relaxed);
    let rgb = [(accent >> 16) as u8, (accent >> 8) as u8, accent as u8];
    let base = if THEME_LIGHT.load(Ordering::Relaxed) { [255, 255, 255] } else { [24, 25, 28] };
    let amount = if THEME_LIGHT.load(Ordering::Relaxed) { 0.16 } else { 0.36 };
    Color32::from_rgb(
        (base[0] as f32 * (1.0 - amount) + rgb[0] as f32 * amount) as u8,
        (base[1] as f32 * (1.0 - amount) + rgb[1] as f32 * amount) as u8,
        (base[2] as f32 * (1.0 - amount) + rgb[2] as f32 * amount) as u8,
    )
}
