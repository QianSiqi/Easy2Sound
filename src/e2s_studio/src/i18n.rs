use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Serialize, Deserialize)]
pub enum Lang { En, Zh, Ja }
impl Default for Lang { fn default() -> Self { Self::En } }
impl Lang {
    fn id(self) -> &'static str { match self { Self::En => "en", Self::Zh => "zh", Self::Ja => "ja" } }
    pub fn code(self) -> &'static str { self.id() }
    pub fn display_name(self) -> &'static str {
        locales().iter().find(|l| l.lang == self).map(|l| l.name).unwrap_or(match self { Self::En => "English", Self::Zh => "简体中文", Self::Ja => "日本語" })
    }
    pub fn available() -> Vec<Lang> { locales().iter().map(|l| l.lang).collect() }
}

struct Locale { lang: Lang, name: &'static str, entries: HashMap<String, &'static str> }
static LOCALES: OnceLock<Vec<Locale>> = OnceLock::new();

fn locale_dir() -> PathBuf {
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.join("lang"))) {
        if dir.is_dir() { return dir; }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("lang")
}
fn locales() -> &'static [Locale] {
    LOCALES.get_or_init(|| {
        let mut result = Vec::new();
        let Ok(paths) = std::fs::read_dir(locale_dir()) else { return result; };
        let mut files: Vec<_> = paths.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
        files.sort();
        for path in files {
            let Ok(text) = std::fs::read_to_string(path) else { continue; };
            let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else { continue; };
            let Some(meta) = json.get("_meta") else { continue; };
            let Some(id) = meta.get("id").and_then(|v| v.as_str()) else { continue; };
            let lang = match id { "en" => Lang::En, "zh" => Lang::Zh, "ja" => Lang::Ja, _ => continue };
            let name = meta.get("name").and_then(|v| v.as_str()).unwrap_or(id);
            let name: &'static str = Box::leak(name.to_owned().into_boxed_str());
            let entries = json.as_object().into_iter().flatten().filter(|(k, _)| k.as_str() != "_meta")
                .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), Box::leak(v.to_owned().into_boxed_str()) as &'static str))).collect();
            result.push(Locale { lang, name, entries });
        }
        result
    })
}

pub fn tr(lang: Lang, key: &'static str) -> &'static str {
    locales().iter().find(|l| l.lang == lang).and_then(|l| l.entries.get(key).copied())
        .or_else(|| locales().iter().find(|l| l.lang == Lang::En).and_then(|l| l.entries.get(key).copied()))
        .unwrap_or(key)
}

fn default_true() -> bool { true }
fn default_portrait_opacity() -> f32 { 0.28 }
fn default_portrait_scale() -> f32 { 0.96 }
fn default_theme() -> String { "dark".into() }
fn default_accent_rgb() -> [u8; 3] { [86, 144, 156] }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UiPrefs {
    #[serde(default)] pub lang: Lang,
    #[serde(default = "default_true")] pub show_portrait: bool,
    #[serde(default)] pub custom_portrait_path: Option<String>,
    #[serde(default = "default_portrait_opacity")] pub portrait_opacity: f32,
    #[serde(default = "default_portrait_scale")] pub portrait_scale: f32,
    #[serde(default)] pub acoustic_model_dir: Option<String>,
    #[serde(default)] pub vocoder_path: Option<String>,
    #[serde(default)] pub phonemer_path: Option<String>,
    #[serde(default = "default_theme")] pub theme: String,
    #[serde(default = "default_accent_rgb")] pub accent_rgb: [u8; 3],
    #[serde(default)] pub skip_app_updates: bool,
}
impl Default for UiPrefs {
    fn default() -> Self { Self { lang: Lang::default(), show_portrait: true, custom_portrait_path: None,
        portrait_opacity: default_portrait_opacity(), portrait_scale: default_portrait_scale(), acoustic_model_dir: None,
        vocoder_path: None, phonemer_path: None, theme: default_theme(), accent_rgb: default_accent_rgb(), skip_app_updates: false } }
}
fn prefs_path() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("ui_prefs.json")))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Easy2Sound").join("ui_prefs.json")))
}
pub fn load_prefs() -> UiPrefs {
    prefs_path().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}
pub fn save_prefs(prefs: &UiPrefs) {
    let Some(p) = prefs_path() else { return; };
    if let Some(parent) = p.parent() { let _ = std::fs::create_dir_all(parent); }
    if let Ok(json) = serde_json::to_string_pretty(prefs) { let _ = std::fs::write(p, json); }
}
pub fn load_lang() -> Lang { load_prefs().lang }
pub fn save_lang(lang: Lang) { let mut prefs = load_prefs(); prefs.lang = lang; save_prefs(&prefs); }
