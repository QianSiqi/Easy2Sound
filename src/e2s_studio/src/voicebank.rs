// UTAU / OpenUtau 声库扫描与 oto.ini / prefix.map / character.yaml 解析
// 自动兼容 UTF-8 与 Shift-JIS/CP932，并按「常规连续音优先」顺序加载子目录
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use e2s_engine::pitch::note_to_midi;
use yaml_rust2::{Yaml, YamlLoader};

#[derive(Clone, Debug)]
pub struct OtoEntry {
    pub alias: String,
    pub wav_path: PathBuf,
    pub offset: f32,
    pub consonant: f32,
    pub cutoff: f32,
    pub preutterance: f32,
    pub overlap: f32,
}

#[derive(Clone, Debug)]
pub struct PrefixEntry {
    pub prefix: String,
    pub suffix: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubbankColor {
    pub label: String,
    pub prefix: String,
    pub suffix: String,
}

#[derive(Clone, Debug)]
pub struct VoicebankSummary {
    pub name: String,
    pub root_dir: PathBuf,
    pub avatar_path: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct Voicebank {
    pub name: String,
    pub author: String,
    pub root_dir: PathBuf,
    pub entries: HashMap<String, OtoEntry>,
    pub entries_lower: HashMap<String, OtoEntry>,
    pub prefix_map: HashMap<i32, PrefixEntry>,
    pub color_options: Vec<SubbankColor>,
    pub portrait_path: Option<PathBuf>,
    pub portrait_opacity: Option<f32>,
}

/// 先尝试 UTF-8 解码，否则回退 Shift-JIS (CP932)
pub fn decode_text_bytes(bytes: &[u8]) -> String {
    let slice = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        bytes
    };
    if let Ok(s) = std::str::from_utf8(slice) {
        return s.to_string();
    }
    let (decoded, _, _) = encoding_rs::SHIFT_JIS.decode(slice);
    decoded.into_owned()
}

fn read_text_auto(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
    Ok(decode_text_bytes(&bytes))
}

fn has_oto_recursive(dir: &Path, depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    if dir.join("oto.ini").is_file() {
        return true;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() && has_oto_recursive(&p, depth - 1) {
            return true;
        }
    }
    false
}

fn read_character_txt_fields(dir: &Path) -> (Option<String>, Option<String>, Option<PathBuf>) {
    let p = dir.join("character.txt");
    let Ok(text) = read_text_auto(&p) else {
        return (None, None, None);
    };
    let mut name = None;
    let mut author = None;
    let mut image_path = None;
    for line in text.lines() {
        let l = line.trim();
        if let Some((k, v)) = l.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if val.is_empty() {
                continue;
            }
            if key == "name" {
                name = Some(val.to_string());
            } else if key == "author" {
                author = Some(val.to_string());
            } else if key == "image" {
                let normalized = val.replace('\\', "/");
                let candidate = dir.join(normalized);
                if candidate.is_file() {
                    image_path = Some(candidate);
                }
            }
        }
    }
    (name, author, image_path)
}

fn read_character_txt(dir: &Path) -> (Option<String>, Option<String>) {
    let (name, author, _) = read_character_txt_fields(dir);
    (name, author)
}

/// Resolve voicebank avatar ("大头") path without decoding the image.
/// Priority: character.txt `image=` -> character.yaml `image:` -> common icon files -> `portrait:`.
fn find_avatar_path(
    dir: &Path,
    config_avatar: Option<PathBuf>,
    char_txt_image: Option<PathBuf>,
    yaml_portrait: Option<PathBuf>,
) -> Option<PathBuf> {
    if config_avatar.is_some() { return config_avatar; }
    if char_txt_image.is_some() {
        return char_txt_image;
    }
    if let Ok(text) = read_text_auto(&dir.join("character.yaml")) {
        if let Ok(docs) = YamlLoader::load_from_str(&text) {
            if let Some(root) = docs.first().and_then(|d| d.as_hash()) {
                if let Some(rel) = root
                    .get(&Yaml::String("image".into()))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let candidate = dir.join(rel.replace('\\', "/"));
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
        }
    }
    for name in [
        "icon.png",
        "icon.bmp",
        "icon.jpg",
        "icon.webp",
        "avatar.png",
        "avatar.bmp",
        "avatar.jpg",
        "cover.png",
    ] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    yaml_portrait
}

fn read_character_yaml(dir: &Path) -> (Option<String>, Vec<SubbankColor>, Option<PathBuf>, Option<f32>) {
    let p = dir.join("character.yaml");
    let Ok(text) = read_text_auto(&p) else {
        return (None, Vec::new(), None, None);
    };
    let Ok(docs) = YamlLoader::load_from_str(&text) else {
        return (None, Vec::new(), None, None);
    };
    let Some(root) = docs.first().and_then(|d| d.as_hash()) else {
        return (None, Vec::new(), None, None);
    };

    let get_s = |h: &yaml_rust2::yaml::Hash, key: &str| {
        h.get(&Yaml::String(key.into())).and_then(|v| v.as_str()).map(|s| s.to_string())
    };
    let name = get_s(root, "name").filter(|s| !s.trim().is_empty());
    let portrait_path = get_s(root, "portrait")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|rel| dir.join(rel))
        .filter(|path| path.is_file());
    let portrait_opacity = root
        .get(&Yaml::String("portrait_opacity".into()))
        .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|n| n as f64)))
        .map(|v| (v as f32).clamp(0.05, 1.0));
    let mut colors = Vec::new();
    if let Some(subbanks) = root.get(&Yaml::String("subbanks".into())).and_then(|v| v.as_vec()) {
        for sb in subbanks {
            let Some(h) = sb.as_hash() else { continue };
            let color = get_s(h, "color").unwrap_or_default();
            let prefix = get_s(h, "prefix").unwrap_or_default();
            let suffix = get_s(h, "suffix").unwrap_or_default();
            if color.is_empty() && prefix.is_empty() && suffix.is_empty() {
                continue;
            }
            let label = if color.trim().is_empty() {
                format!("{prefix}{suffix}")
            } else if !suffix.is_empty() {
                format!("{color} ({suffix})")
            } else {
                color
            };
            if !colors.iter().any(|c: &SubbankColor| c.prefix == prefix && c.suffix == suffix) {
                colors.push(SubbankColor { label, prefix, suffix });
            }
        }
    }
    (name, colors, portrait_path, portrait_opacity)
}

pub(crate) fn read_voicebank_yaml(dir: &Path) -> (Option<String>, Option<PathBuf>, Option<PathBuf>) {
    let Ok(text) = read_text_auto(&dir.join("voicebank.yaml")) else { return (None, None, None); };
    let Ok(docs) = YamlLoader::load_from_str(&text) else { return (None, None, None); };
    let Some(root) = docs.first().and_then(|d| d.as_hash()) else { return (None, None, None); };
    let get_path = |key: &str| root.get(&Yaml::String(key.into())).and_then(|v| v.as_str())
        .map(str::trim).filter(|v| !v.is_empty()).map(|v| dir.join(v.replace('\\', "/"))).filter(|p| p.is_file());
    let name = root.get(&Yaml::String("name".into())).and_then(|v| v.as_str())
        .map(str::trim).filter(|v| !v.is_empty()).map(str::to_owned);
    (name, get_path("avatar"), get_path("portrait"))
}

pub fn default_voicebank_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let installed = crate::install::user_data_dir().join("Singers-utau");
    if installed.is_dir() { dirs.push(installed); }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let ou_singers = PathBuf::from(profile).join("Documents").join("OpenUtau").join("Singers");
        if ou_singers.is_dir() {
            dirs.push(ou_singers);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            let candidates = [
                d.join("Singers-utau"),
                d.join("..").join("Singers-utau"),
                d.join("singers"),
                d.join("..").join("singers"),
                d.join("..").join("..").join("singers"),
            ];
            for c in candidates {
                if c.is_dir() && !dirs.iter().any(|x| x == &c) {
                    dirs.push(c);
                }
            }
        }
    }
    dirs
}

pub fn scan_voicebanks(search_dirs: &[PathBuf]) -> Vec<VoicebankSummary> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for root in search_dirs {
        let Ok(rd) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            let is_vb = p.join("character.txt").is_file()
                || p.join("character.yaml").is_file()
                || p.join("voicebank.yaml").is_file()
                || has_oto_recursive(&p, 3);
            if !is_vb {
                continue;
            }
            let key = p.to_string_lossy().to_ascii_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let (name_txt, _, image_txt) = read_character_txt_fields(&p);
            let (name_yaml, _, portrait_yaml, _) = read_character_yaml(&p);
            let (config_name, config_avatar, config_portrait) = read_voicebank_yaml(&p);
            let avatar_path = find_avatar_path(&p, config_avatar, image_txt, config_portrait.or(portrait_yaml));
            let fallback = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Voicebank".into());
            out.push(VoicebankSummary {
                name: config_name.or(name_txt).or(name_yaml).unwrap_or(fallback),
                root_dir: p,
                avatar_path,
            });
        }
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

/// 为子目录打优先级分（越小越先加载），保证常规连续音不被特殊表情/单独音覆盖
fn subbank_priority(rel_name: &str) -> (u8, String) {
    let lower = rel_name.to_lowercase();
    let is_specialty = rel_name.contains("エッジ")
        || rel_name.contains("ささやき")
        || rel_name.contains("弱")
        || rel_name.contains("叫び")
        || rel_name.contains("力み")
        || rel_name.contains("語尾")
        || rel_name.contains("ブレス")
        || rel_name.contains("エクストラ")
        || rel_name.contains('↑')
        || lower.contains("edge")
        || lower.contains("whisper")
        || lower.starts_with("c_")
        || lower.starts_with("w_");
    let is_cv_only = rel_name.contains("単独音");
    let is_normal_prefix = lower.starts_with("n_");
    let is_vcv = rel_name.contains("連続音");

    let rank = if rel_name.is_empty() {
        0
    } else if is_normal_prefix {
        1
    } else if is_vcv && !is_specialty {
        1
    } else if !is_specialty && !is_cv_only {
        2
    } else if is_cv_only && !is_specialty {
        3
    } else {
        4
    };
    (rank, lower)
}

fn collect_oto_files(root: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let oto = dir.join("oto.ini");
    if oto.is_file() {
        out.push(oto);
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut subdirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort_by_key(|p| {
        let rel = p
            .strip_prefix(root)
            .map(|r| r.to_string_lossy().into_owned())
            .unwrap_or_default();
        subbank_priority(&rel)
    });
    for sd in subdirs {
        collect_oto_files(root, &sd, depth - 1, out);
    }
}

impl Voicebank {
    pub fn load(dir: &Path) -> Result<Self, String> {
        if !dir.is_dir() {
            return Err(format!("声库目录不存在: {}", dir.display()));
        }
        let (name_txt, author_opt) = read_character_txt(dir);
        let (name_yaml, yaml_colors, portrait_path, portrait_opacity) = read_character_yaml(dir);
        let (config_name, _config_avatar, config_portrait) = read_voicebank_yaml(dir);
        let fallback_name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Voicebank".into());

        // 解析 prefix.map
        let mut prefix_map = HashMap::new();
        let pmap_path = dir.join("prefix.map");
        if pmap_path.is_file() {
            if let Ok(text) = read_text_auto(&pmap_path) {
                for line in text.lines() {
                    let line = line.trim_end_matches('\r');
                    if line.trim().is_empty() {
                        continue;
                    }
                    let cols: Vec<&str> = line.split('\t').collect();
                    if cols.len() >= 2 {
                        if let Ok(midi) = note_to_midi(cols[0].trim()) {
                            let prefix = cols.get(1).copied().unwrap_or("").trim().to_string();
                            let suffix = cols.get(2).copied().unwrap_or("").trim().to_string();
                            prefix_map.insert(midi, PrefixEntry { prefix, suffix });
                        }
                    }
                }
            }
        }

        // 按优先级收集并解析 oto.ini（常规连续音优先于特殊音色）
        let mut oto_files = Vec::new();
        collect_oto_files(dir, dir, 4, &mut oto_files);

        let mut entries = HashMap::new();
        let mut entries_lower = HashMap::new();
        let mut has_c_sub = false;
        let mut has_w_sub = false;
        let mut has_n_sub = false;

        for oto_path in oto_files {
            let Some(parent) = oto_path.parent() else {
                continue;
            };
            if let Some(dname) = parent.file_name().and_then(|s| s.to_str()) {
                if dname.starts_with("C_") { has_c_sub = true; }
                if dname.starts_with("W_") { has_w_sub = true; }
                if dname.starts_with("N_") { has_n_sub = true; }
            }
            let Ok(text) = read_text_auto(&oto_path) else {
                continue;
            };
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let Some((wav_rel, rest)) = line.split_once('=') else {
                    continue;
                };
                let wav_rel = wav_rel.trim();
                if wav_rel.is_empty() {
                    continue;
                }
                let cols: Vec<&str> = rest.split(',').collect();
                if cols.len() < 6 {
                    continue;
                }
                let wav_path = parent.join(wav_rel);
                if !wav_path.is_file() {
                    continue;
                }
                let alias_raw = cols[0].trim();
                let alias = if alias_raw.is_empty() {
                    Path::new(wav_rel)
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default()
                } else {
                    alias_raw.to_string()
                };
                if alias.is_empty() {
                    continue;
                }
                let parse_f = |s: &str| s.trim().parse::<f32>().unwrap_or(0.0);
                let entry = OtoEntry {
                    alias: alias.clone(),
                    wav_path,
                    offset: parse_f(cols[1]),
                    consonant: parse_f(cols[2]),
                    cutoff: parse_f(cols[3]),
                    preutterance: parse_f(cols[4]),
                    overlap: parse_f(cols[5]),
                };
                let lower = alias.to_lowercase();
                entries.entry(alias).or_insert_with(|| entry.clone());
                entries_lower.entry(lower).or_insert(entry);
            }
        }

        // 构造子声库音色选项：优先使用 character.yaml，否则识别 Renri 等 N_/C_/W_ 命名规则
        let mut color_options = vec![SubbankColor {
            label: "默认 (Normal)".into(),
            prefix: String::new(),
            suffix: String::new(),
        }];
        if !yaml_colors.is_empty() {
            color_options.extend(yaml_colors);
        } else if has_n_sub && (has_c_sub || has_w_sub) {
            if has_c_sub {
                color_options.push(SubbankColor {
                    label: "Clear (C)".into(),
                    prefix: String::new(),
                    suffix: "C".into(),
                });
            }
            if has_w_sub {
                color_options.push(SubbankColor {
                    label: "Whisper (W)".into(),
                    prefix: String::new(),
                    suffix: "W".into(),
                });
            }
        }

        Ok(Voicebank {
            name: config_name.or(name_txt).or(name_yaml).unwrap_or(fallback_name),
            author: author_opt.unwrap_or_default(),
            root_dir: dir.to_path_buf(),
            entries,
            entries_lower,
            prefix_map,
            color_options,
            portrait_path: config_portrait.or(portrait_path),
            portrait_opacity,
        })
    }

    pub fn lookup(&self, alias: &str) -> Option<&OtoEntry> {
        if let Some(e) = self.entries.get(alias) {
            return Some(e);
        }
        self.entries_lower.get(&alias.to_lowercase())
    }
}
