// Lightweight UI localization (English / 简体中文 / 日本語)
use std::path::PathBuf;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Lang {
    En,
    Zh,
    Ja,
}

impl Default for Lang {
    fn default() -> Self {
        Self::En
    }
}

impl Lang {
    pub const ALL: [Lang; 3] = [Lang::En, Lang::Zh, Lang::Ja];

    pub fn code(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Zh => "中文",
            Self::Ja => "日本語",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Zh => "简体中文",
            Self::Ja => "日本語",
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_portrait_opacity() -> f32 {
    0.28
}

fn default_portrait_scale() -> f32 {
    0.96
}

fn default_theme() -> String { "dark".into() }
fn default_accent_rgb() -> [u8; 3] { [86, 144, 156] }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UiPrefs {
    #[serde(default)]
    pub lang: Lang,
    #[serde(default = "default_true")]
    pub show_portrait: bool,
    #[serde(default)]
    pub custom_portrait_path: Option<String>,
    #[serde(default = "default_portrait_opacity")]
    pub portrait_opacity: f32,
    #[serde(default = "default_portrait_scale")]
    pub portrait_scale: f32,
    #[serde(default)]
    pub acoustic_model_dir: Option<String>,
    #[serde(default)]
    pub vocoder_path: Option<String>,
    #[serde(default)]
    pub phonemer_path: Option<String>,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_accent_rgb")]
    pub accent_rgb: [u8; 3],
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            lang: Lang::default(),
            show_portrait: true,
            custom_portrait_path: None,
            portrait_opacity: default_portrait_opacity(),
            portrait_scale: default_portrait_scale(),
            acoustic_model_dir: None,
            vocoder_path: None,
            phonemer_path: None,
            theme: default_theme(),
            accent_rgb: default_accent_rgb(),
        }
    }
}

fn prefs_path() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return Some(dir.join("ui_prefs.json"));
        }
    }
    std::env::var_os("LOCALAPPDATA")
        .map(|d| PathBuf::from(d).join("Easy2Sound").join("ui_prefs.json"))
}

pub fn load_prefs() -> UiPrefs {
    let Some(p) = prefs_path() else {
        return UiPrefs::default();
    };
    let Ok(txt) = std::fs::read_to_string(p) else {
        return UiPrefs::default();
    };
    serde_json::from_str::<UiPrefs>(&txt).unwrap_or_default()
}

pub fn save_prefs(prefs: &UiPrefs) {
    let Some(p) = prefs_path() else {
        return;
    };
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(prefs) {
        let _ = std::fs::write(p, json);
    }
}

#[allow(dead_code)]
pub fn load_lang() -> Lang {
    load_prefs().lang
}

#[allow(dead_code)]
pub fn save_lang(lang: Lang) {
    let mut prefs = load_prefs();
    prefs.lang = lang;
    save_prefs(&prefs);
}

#[inline]
pub fn tr(lang: Lang, en: &'static str, zh: &'static str, ja: &'static str) -> &'static str {
    match lang {
        Lang::En => en,
        Lang::Zh => zh,
        Lang::Ja => ja,
    }
}
