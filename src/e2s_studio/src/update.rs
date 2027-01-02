use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct AppRelease {
    pub version: String,
    pub url: String,
    pub asset_name: String,
}

const API: &str = "https://api.github.com/repos/QianSiqi/Easy2Sound/releases/latest";
const INSTALLER: &str = "Easy2Sound_Setup_Winx86-64.exe";

fn parse_version(value: &str) -> Option<(u64, u64, u64)> {
    let value = value.trim_start_matches('v');
    let mut parts = value.split('.').map(|v| v.parse::<u64>().ok());
    Some((parts.next()??, parts.next()??, parts.next().unwrap_or(Some(0))?))
}

pub fn check() -> Result<Option<AppRelease>, String> {
    let response = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(15)).build().map_err(|e| e.to_string())?
        .get(API).header(reqwest::header::USER_AGENT, "Easy2Sound-Studio")
        .send().map_err(|e| e.to_string())?.error_for_status().map_err(|e| e.to_string())?;
    let body = response.text().map_err(|e| e.to_string())?;
    let release: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let version = release.get("tag_name").and_then(|v| v.as_str()).ok_or("GitHub release has no tag_name")?.trim_start_matches('v').to_owned();
    let current = env!("CARGO_PKG_VERSION");
    if parse_version(&version).zip(parse_version(current)).is_some_and(|(latest, current)| latest <= current) {
        return Ok(None);
    }
    let assets = release.get("assets").and_then(|v| v.as_array()).ok_or("GitHub release has no assets")?;
    let asset = assets.iter().find(|a| a.get("name").and_then(|v| v.as_str()) == Some(INSTALLER))
        .ok_or_else(|| format!("Release {version} has no {INSTALLER}"))?;
    let url = asset.get("browser_download_url").and_then(|v| v.as_str()).ok_or("Installer asset has no download URL")?;
    Ok(Some(AppRelease { version, url: url.to_owned(), asset_name: INSTALLER.to_owned() }))
}

pub fn download_and_launch(release: &AppRelease, mirror: &str) -> Result<PathBuf, String> {
    let url = if mirror == "GitHub" { release.url.clone() } else { format!("https://{mirror}/{}", release.url) };
    let response = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(900)).build().map_err(|e| e.to_string())?
        .get(url).send().map_err(|e| e.to_string())?.error_for_status().map_err(|e| e.to_string())?;
    let root = std::env::temp_dir().join("Easy2Sound").join("updates").join(&release.version);
    std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let target = root.join(&release.asset_name);
    let temp = target.with_extension("download");
    let bytes = response.bytes().map_err(|e| e.to_string())?;
    std::fs::write(&temp, &bytes).map_err(|e| e.to_string())?;
    if bytes.len() < 1024 * 1024 { let _ = std::fs::remove_file(&temp); return Err("Downloaded installer is unexpectedly small".into()); }
    std::fs::rename(&temp, &target).map_err(|e| e.to_string())?;
    launch_installer(&target)?;
    Ok(target)
}

#[cfg(target_os = "windows")]
fn launch_installer(path: &Path) -> Result<(), String> {
    std::process::Command::new(path).spawn().map(|_| ()).map_err(|e| format!("启动安装程序失败: {e}"))
}

#[cfg(not(target_os = "windows"))]
fn launch_installer(_path: &Path) -> Result<(), String> {
    Err("Automatic installer launch is currently available on Windows only".into())
}
