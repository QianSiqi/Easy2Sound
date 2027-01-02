use std::fs::{self, File};
use std::io::{copy, Read, Write};
use std::path::{Component, Path, PathBuf};
use encoding_rs::{Encoding, UTF_8, SHIFT_JIS, GBK, BIG5};
use zip::ZipArchive;

pub const VOCODER_DIR: &str = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02";
pub const VOCODER_URL: &str = "https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep";
const VOCODER_PREFIX: &str = "pc_nsf_hifigan_44.1k_hop512_128bin_";
const RELEASE_PREFIX: &str = "pc-nsf-hifigan-44.1k-hop512-128bin-";

#[derive(Clone)]
pub struct VocoderRelease {
    pub version: String,
    pub asset_url: String,
    pub asset_name: String,
}

pub fn installed_vocoder_version(path: &Path) -> Option<String> {
    path.parent()?.file_name()?.to_str()?.strip_prefix(VOCODER_PREFIX).map(str::to_owned)
}

pub fn check_vocoder_update(path: &Path) -> Result<Option<VocoderRelease>, String> {
    let Some(current) = installed_vocoder_version(path) else { return Ok(None); };
    Ok(list_vocoder_releases()?.into_iter().find(|release| release.version.as_str() > current.as_str()))
}

pub fn list_vocoder_releases() -> Result<Vec<VocoderRelease>, String> {
    let client = reqwest::blocking::Client::builder().timeout(std::time::Duration::from_secs(15)).build()
        .map_err(|e| e.to_string())?;
    let body = client.get("https://api.github.com/repos/openvpi/vocoders/releases?per_page=100")
        .header(reqwest::header::USER_AGENT, "Easy2Sound-Studio")
        .send().map_err(|e| e.to_string())?.error_for_status().map_err(|e| e.to_string())?
        .text().map_err(|e| e.to_string())?;
    let releases: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let mut found = Vec::new();
    for release in releases.as_array().ok_or("GitHub 返回的发布列表格式错误")? {
        let Some(version) = release.get("tag_name").and_then(|v| v.as_str()).and_then(|tag| tag.strip_prefix(RELEASE_PREFIX)) else { continue; };
        let Some(assets) = release.get("assets").and_then(|v| v.as_array()) else { continue; };
        for asset in assets {
            let Some(name) = asset.get("name").and_then(|v| v.as_str()) else { continue; };
            if name != format!("{VOCODER_PREFIX}{version}.oudep") { continue; }
            let Some(url) = asset.get("browser_download_url").and_then(|v| v.as_str()) else { continue; };
            found.push(VocoderRelease { version: version.to_owned(), asset_url: url.to_owned(), asset_name: name.to_owned() });
        }
    }
    found.sort_by(|a, b| b.version.cmp(&a.version));
    Ok(found)
}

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
    download_vocoder_release(exe_dir, mirror, &VocoderRelease {
        version: "2025.02".into(), asset_url: VOCODER_URL.into(),
        asset_name: format!("{VOCODER_DIR}.oudep"),
    })
}

pub fn download_vocoder_release(exe_dir: &Path, mirror: &str, release: &VocoderRelease) -> Result<PathBuf, String> {
    let url = if mirror == "GitHub" { release.asset_url.clone() } else { format!("https://{mirror}/{}", release.asset_url) };
    let response = reqwest::blocking::Client::builder().timeout(std::time::Duration::from_secs(600)).build()
        .map_err(|e| e.to_string())?.get(url).send().map_err(|e| e.to_string())?
        .error_for_status().map_err(|e| e.to_string())?;
    let folder = release.asset_name.strip_suffix(".oudep").ok_or("模型包扩展名错误")?;
    if folder != format!("{VOCODER_PREFIX}{}", release.version) { return Err("模型包名称与版本不匹配".into()); }
    let target = exe_dir.join(folder);
    fs::create_dir_all(&target).map_err(|e| e.to_string())?;
    let mut zip = ZipArchive::new(std::io::Cursor::new(response.bytes().map_err(|e| e.to_string())?))
        .map_err(|e| format!("下载内容不是 ZIP：{e}"))?;
    let mut found = false;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().replace('\\', "/");
        let Some(base) = name.rsplit('/').next() else { continue; };
        if base != format!("{folder}.onnx") && !matches!(base, "vocoder.yaml" | "NOTICE.txt" | "NOTICE.zh-CN.txt" | "STATEMENTS.txt") { continue; }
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
        character |= name.ends_with("/character.txt") || name.ends_with("/character.yaml") || name.ends_with("/voicebank.yaml") || name == "character.txt" || name == "character.yaml" || name == "voicebank.yaml";
        acoustic |= name.ends_with("/model_meta.json") || name == "model_meta.json";
    }
    if oto { Ok("UTAU / OpenUtau (oto.ini)".into()) }
    else if acoustic { Ok("AI acoustic model (model_meta.json)".into()) }
    else if character { Ok("UTAU / OpenUtau (character file)".into()) }
    else { Err("未发现 oto.ini、character 文件或 model_meta.json".into()) }
}

pub fn archive_images(path: &Path, names: TextEncoding) -> Vec<String> {
    let Ok(file) = File::open(path) else { return Vec::new(); };
    let Ok(mut zip) = ZipArchive::new(file) else { return Vec::new(); };
    let mut root = String::new();
    let mut priority = 0;
    for i in 0..zip.len() {
        let Ok(entry) = zip.by_index(i) else { continue; };
        let name = names.decode(entry.name_raw()).replace('\\', "/");
        let base = name.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
        let p = if matches!(base.as_str(), "character.txt" | "character.yaml" | "voicebank.yaml") { 2 }
            else if base == "oto.ini" { 1 } else { 0 };
        if p > priority {
            let prefix = name.rsplit_once('/').map(|(a, _)| a).unwrap_or("");
            root = if prefix.is_empty() { String::new() } else { format!("{prefix}/") };
            priority = p;
        }
    }
    let mut images = Vec::new();
    for i in 0..zip.len() {
        let Ok(entry) = zip.by_index(i) else { continue; };
        if entry.is_dir() { continue; }
        let name = names.decode(entry.name_raw()).replace('\\', "/");
        let Some(rel) = name.strip_prefix(&root) else { continue; };
        let ext = Path::new(rel).extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "webp")
            && Path::new(rel).components().all(|c| matches!(c, Component::Normal(_))) {
            images.push(rel.to_owned());
        }
    }
    images.sort();
    images.dedup();
    images
}

pub fn install_voicebank(path: &Path, exe_dir: &Path, names: TextEncoding, content: TextEncoding, display_name: &str, avatar: &str, portrait: &str, mut progress: impl FnMut(u64, u64, &str)) -> Result<PathBuf, String> {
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
        let priority = if matches!(base.as_str(), "character.txt" | "character.yaml" | "voicebank.yaml" | "model_meta.json") { 2 }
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
    let mut total = 0u64;
    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let decoded = names.decode(entry.name_raw()).replace('\\', "/");
        if let Some(stripped) = decoded.strip_prefix(&archive_root) {
            if !entry.is_dir() && !stripped.is_empty()
                && Path::new(stripped).components().all(|c| matches!(c, Component::Normal(_))) {
                total = total.saturating_add(entry.size());
            }
        }
    }
    let mut done = 0u64;
    progress(done, total, "准备解压");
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
        let is_text = matches!(file_name.as_str(), "oto.ini" | "character.txt" | "character.yaml" | "voicebank.yaml" | "prefix.map" | "readme.txt");
        let label = output.file_name().and_then(|s| s.to_str()).unwrap_or("文件");
        if is_text {
            let mut bytes = Vec::new(); entry.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
            File::create(&output).and_then(|mut f| f.write_all(content.decode(&bytes).as_bytes())).map_err(|e| e.to_string())?;
            done = done.saturating_add(bytes.len() as u64);
            progress(done, total, label);
        } else {
            let mut out = File::create(&output).map_err(|e| e.to_string())?;
            let mut buffer = [0u8; 256 * 1024];
            let mut since_update = 0usize;
            loop {
                let read = entry.read(&mut buffer).map_err(|e| e.to_string())?;
                if read == 0 { break; }
                out.write_all(&buffer[..read]).map_err(|e| e.to_string())?;
                done = done.saturating_add(read as u64);
                since_update += read;
                if since_update >= 1024 * 1024 {
                    progress(done, total, label);
                    since_update = 0;
                }
            }
            progress(done, total, label);
        }
    }
    let config_path = dest.join("voicebank.yaml");
    if !config_path.exists() {
        let config = format!(
            "filename_encoding: {}\ncontent_encoding: {}\nname: {}\navatar: {}\nportrait: {}\n",
            serde_json::to_string(names.label()).unwrap_or_else(|_| "\"UTF-8\"".into()),
            serde_json::to_string(content.label()).unwrap_or_else(|_| "\"UTF-8\"".into()),
            serde_json::to_string(display_name.trim()).unwrap_or_else(|_| "\"Voicebank\"".into()),
            serde_json::to_string(avatar.trim()).unwrap_or_else(|_| "\"\"".into()),
            serde_json::to_string(portrait.trim()).unwrap_or_else(|_| "\"\"".into()),
        );
        fs::write(config_path, config).map_err(|e| format!("写入 voicebank.yaml 失败: {e}"))?;
    }
    Ok(dest)
}
