use std::fs::{self, File};
use std::io::{copy, Read, Write};
use std::path::{Component, Path, PathBuf};
use encoding_rs::{Encoding, UTF_8, SHIFT_JIS, GBK, BIG5};
use zip::ZipArchive;

pub const VOCODER_DIR: &str = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02";
pub const VOCODER_URL: &str = "https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep";

pub fn user_data_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_exe().ok().and_then(|path| path.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from(".")))
        .join("Easy2Sound")
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TextEncoding { Utf8, ShiftJis, Gbk, Big5 }
impl TextEncoding {
    pub const ALL: [Self; 4] = [Self::Utf8, Self::ShiftJis, Self::Gbk, Self::Big5];
    pub fn label(self) -> &'static str { match self { Self::Utf8 => "UTF-8", Self::ShiftJis => "Shift-JIS / CP932", Self::Gbk => "GBK", Self::Big5 => "Big5" } }
    fn codec(self) -> &'static Encoding { match self { Self::Utf8 => UTF_8, Self::ShiftJis => SHIFT_JIS, Self::Gbk => GBK, Self::Big5 => BIG5 } }
    fn decode(self, bytes: &[u8]) -> String { self.codec().decode(bytes).0.into_owned() }
}

pub fn download_vocoder(exe_dir: &Path, mirror: &str) -> Result<PathBuf, String> {
    let url = if mirror == "GitHub" { VOCODER_URL.to_owned() } else { format!("https://{mirror}/{VOCODER_URL}") };
    let response = reqwest::blocking::Client::builder().timeout(std::time::Duration::from_secs(600)).build()
        .map_err(|e| e.to_string())?.get(url).send().map_err(|e| e.to_string())?
        .error_for_status().map_err(|e| e.to_string())?;
    let target = exe_dir.join(VOCODER_DIR);
    fs::create_dir_all(&target).map_err(|e| e.to_string())?;
    let mut zip = ZipArchive::new(std::io::Cursor::new(response.bytes().map_err(|e| e.to_string())?))
        .map_err(|e| format!("下载内容不是 ZIP：{e}"))?;
    let mut found = false;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().replace('\\', "/");
        let Some(base) = name.rsplit('/').next() else { continue; };
        if !matches!(base, "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.onnx" | "vocoder.yaml" | "NOTICE.txt" | "NOTICE.zh-CN.txt" | "STATEMENTS.txt") { continue; }
        let output_name = if base.ends_with(".onnx") { "model.onnx" } else { base };
        let path = target.join(output_name);
        let temp = path.with_extension("download");
        let mut out = File::create(&temp).map_err(|e| e.to_string())?;
        copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
        fs::rename(&temp, &path).map_err(|e| e.to_string())?;
        found |= output_name == "model.onnx";
    }
    if !found { return Err("官方压缩包中没有 model.onnx；请手动选择 ONNX 模型".into()); }
    Ok(target.join("model.onnx"))
}

pub fn inspect_voicebank(path: &Path, names: TextEncoding) -> Result<String, String> {
    let mut zip = ZipArchive::new(File::open(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut oto = false;
    let mut character = false;
    let mut acoustic = false;
    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = names.decode(entry.name_raw()).replace('\\', "/").to_ascii_lowercase();
        oto |= name.ends_with("/oto.ini") || name == "oto.ini";
        character |= name.ends_with("/character.txt") || name.ends_with("/character.yaml") || name == "character.txt" || name == "character.yaml";
        acoustic |= name.ends_with("/model_meta.json") || name == "model_meta.json";
    }
    if oto { Ok("UTAU / OpenUtau (oto.ini)".into()) }
    else if acoustic { Ok("AI acoustic model (model_meta.json)".into()) }
    else if character { Ok("UTAU / OpenUtau (character file)".into()) }
    else { Err("未发现 oto.ini、character 文件或 model_meta.json".into()) }
}

pub fn install_voicebank(path: &Path, exe_dir: &Path, names: TextEncoding, content: TextEncoding) -> Result<PathBuf, String> {
    let format = inspect_voicebank(path, names)?;
    let root = exe_dir.join(if format.starts_with("AI") { "Singers" } else { "Singers-utau" });
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Voicebank");
    let safe_stem: String = stem.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    let mut dest = root.join(&safe_stem);
    for n in 2..1000 { if !dest.exists() { break; } dest = root.join(format!("{safe_stem}_{n}")); }
    fs::create_dir_all(&dest).map_err(|e| e.to_string())?;
    let mut zip = ZipArchive::new(File::open(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut archive_root = String::new();
    let mut best_priority = 0;
    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = names.decode(entry.name_raw()).replace('\\', "/");
        let base = name.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
        let priority = if matches!(base.as_str(), "character.txt" | "character.yaml" | "model_meta.json") { 2 }
            else if base == "oto.ini" { 1 } else { 0 };
        if priority > best_priority {
            let mut prefix = name.rsplit_once('/').map(|(prefix, _)| prefix).unwrap_or("");
            if base == "model_meta.json" && prefix.ends_with("/onnx") {
                prefix = prefix.rsplit_once('/').map(|(parent, _)| parent).unwrap_or("");
            }
            archive_root = if prefix.is_empty() { String::new() } else { format!("{prefix}/") };
            best_priority = priority;
        }
    }
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let decoded = names.decode(entry.name_raw()).replace('\\', "/");
        let Some(stripped) = decoded.strip_prefix(&archive_root) else { continue; };
        if stripped.is_empty() { continue; }
        let relative = Path::new(stripped);
        if relative.components().any(|c| !matches!(c, Component::Normal(_))) { continue; }
        let output = dest.join(relative);
        if entry.is_dir() { fs::create_dir_all(&output).map_err(|e| e.to_string())?; continue; }
        if let Some(parent) = output.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
        let file_name = output.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let is_text = matches!(file_name.as_str(), "oto.ini" | "character.txt" | "character.yaml" | "prefix.map" | "readme.txt");
        if is_text {
            let mut bytes = Vec::new(); entry.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            File::create(&output).and_then(|mut f| f.write_all(content.decode(&bytes).as_bytes())).map_err(|e| e.to_string())?;
        } else {
            let mut out = File::create(&output).map_err(|e| e.to_string())?;
            copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
        }
    }
    Ok(dest)
}
