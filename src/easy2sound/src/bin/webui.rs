#![windows_subsystem = "windows"]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Response, Server, StatusCode};

use easy2sound::e2s::{midi_to_note_name, note_name_to_midi, parse_e2s_file, write_e2s_file, E2sProject, Note};
use easy2sound::midi::parse_midi_to_e2s;
use easy2sound::ust::parse_ust_to_e2s;

use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    window::WindowBuilder,
};
use wry::WebViewBuilder;
#[cfg(target_os = "windows")]
use wry::WebViewBuilderExtWindows;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

fn create_silent_command<S: AsRef<std::ffi::OsStr>>(program: S) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

#[cfg(target_os = "windows")]
unsafe extern "system" {
    fn AttachConsole(dw_process_id: u32) -> i32;
}

fn run_webview_window(url: &str) -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Easy2Sound")
        .with_inner_size(LogicalSize::new(1400.0, 900.0))
        .with_min_inner_size(LogicalSize::new(900.0, 600.0))
        .build(&event_loop)?;

    #[cfg(target_os = "windows")]
    let builder = WebViewBuilder::new()
        .with_url(url)
        .with_default_context_menus(false)
        .with_browser_accelerator_keys(false);

    #[cfg(not(target_os = "windows"))]
    let builder = WebViewBuilder::new()
        .with_url(url);

    let _webview = builder.build(&window)?;

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            *control_flow = ControlFlow::Exit;
        }
    });
}

// ── 数据模型 ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteItem {
    #[serde(default = "random_id")]
    pub id: String,
    #[serde(default)]
    pub lyric: String,
    #[serde(default)]
    pub phoneme: String,
    #[serde(default = "default_pitch")]
    pub pitch: i32,
    #[serde(default = "default_length")]
    pub length: i32,
    #[serde(default = "default_velocity")]
    pub velocity: i32,
    #[serde(default)]
    pub start: i32,
    #[serde(default)]
    pub flags: String,
    #[serde(default)]
    pub offset: f64,
    #[serde(default)]
    pub consonant: f64,
    #[serde(default)]
    pub cutoff: f64,
    #[serde(default)]
    pub modulation: f64,
    #[serde(default)]
    pub pitch_string: String,
    #[serde(default = "default_intensity")]
    pub intensity: String,
    #[serde(default)]
    pub vib_start: String,
    #[serde(default)]
    pub vib_end: String,
    #[serde(default)]
    pub vib_hz: String,
    #[serde(default)]
    pub vib_hard: String,
    #[serde(default)]
    pub pt_x: String,
    #[serde(default)]
    pub pt_y: String,
}

fn default_pitch() -> i32 { 60 }
fn default_length() -> i32 { 480 }
fn default_velocity() -> i32 { 100 }
fn default_intensity() -> String { "100".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track {
    #[serde(default = "random_id")]
    pub id: String,
    #[serde(default = "default_track_name")]
    pub name: String,
    #[serde(default)]
    pub singer: String,
    #[serde(default)]
    pub phonemer: String,
    #[serde(default)]
    pub volume: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub notes: Vec<NoteItem>,
}

fn default_track_name() -> String { "Track 1".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    pub name: String,
    pub bpm: f64,
    pub beats_per_bar: i32,
    pub beat_unit: i32,
    pub tracks: Vec<Track>,
    pub file_path: Option<String>,
    pub modified: bool,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            name: "Untitled".to_string(),
            bpm: 120.0,
            beats_per_bar: 4,
            beat_unit: 4,
            tracks: vec![Track {
                id: random_id(),
                name: "Track 1".to_string(),
                singer: "teto_roma_vcv-TIFA".to_string(),
                phonemer: "".to_string(),
                volume: 0.0,
                pan: 0.0,
                muted: false,
                solo: false,
                notes: Vec::new(),
            }],
            file_path: None,
            modified: false,
        }
    }
}

pub struct AppState {
    pub project: Project,
    pub root_dir: PathBuf,
    pub webui_dir: PathBuf,
    pub tmp_dir: PathBuf,
    pub src_dir: PathBuf,
}

fn random_id() -> String {
    format!("{:08x}", rand::random::<u32>())
}

// ── 路径与目录工具 ─────────────────────────────────────────────────────

fn find_project_root() -> PathBuf {
    let candidates = [
        PathBuf::from("."),
        PathBuf::from(".."),
        PathBuf::from(r"..\.."),
    ];
    for c in &candidates {
        if c.join("src").exists() || c.join("webui").exists() {
            if let Ok(canon) = c.canonicalize() {
                return canon;
            }
            return c.clone();
        }
    }
    PathBuf::from(".")
}

fn find_webui_dir(root: &Path) -> PathBuf {
    let candidates = [
        root.join("webui"),
        root.join("src").join("webui"),
        root.join("python").join("webui"),
        PathBuf::from("webui"),
        PathBuf::from("python/webui"),
    ];
    for c in &candidates {
        if c.join("templates").join("index.html").exists() {
            return c.clone();
        }
    }
    root.join("webui")
}

// ── 响应辅助函数 ────────────────────────────────────────────────────────

fn json_response<T: Serialize>(val: &T) -> Response<std::io::Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(val).unwrap_or_default();
    Response::from_data(bytes).with_header(
        Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..]).unwrap(),
    )
}

fn error_response(msg: &str, status: u16) -> Response<std::io::Cursor<Vec<u8>>> {
    let json = serde_json::json!({ "ok": false, "error": msg });
    let bytes = serde_json::to_vec(&json).unwrap_or_default();
    Response::from_data(bytes)
        .with_status_code(StatusCode(status))
        .with_header(
            Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..]).unwrap(),
        )
}

fn mime_for_path(path: &Path) -> &'static str {
    match path.extension().and_then(|s| s.to_str()).unwrap_or("") {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "wav" => "audio/wav",
        "mid" | "midi" => "audio/midi",
        _ => "application/octet-stream",
    }
}

// ── Track <-> E2sProject 转换 ──────────────────────────────────────────

fn track_to_e2s(track: &Track, bpm: f64) -> E2sProject {
    let mut e2s = E2sProject {
        tempo: bpm as f32,
        resampler: "ai_default".to_string(),
        wavtool: "wavtool".to_string(),
        singer: if track.singer.is_empty() {
            "teto_roma_vcv-TIFA".to_string()
        } else {
            track.singer.clone()
        },
        phonemer: track.phonemer.clone(),
        notes: Vec::new(),
    };

    let mut raw_notes = track.notes.clone();
    raw_notes.sort_by_key(|n| n.start);

    let mut cur_tick = 0;
    for n in raw_notes {
        let length = n.length.max(1);
        if n.start > cur_tick {
            let gap = n.start - cur_tick;
            if gap > 10 {
                e2s.notes.push(Note {
                    pitch: "C4".to_string(),
                    note_num: Some(60),
                    length: gap,
                    tempo: Some(e2s.tempo),
                    lyric: "sil".to_string(),
                    phoneme: "sil".to_string(),
                    velocity: 100,
                    ..Default::default()
                });
            }
        }

        let p_name = midi_to_note_name(n.pitch);
        e2s.notes.push(Note {
            pitch: p_name,
            note_num: Some(n.pitch),
            length,
            tempo: Some(e2s.tempo),
            lyric: if n.lyric.is_empty() { "あ".to_string() } else { n.lyric.clone() },
            phoneme: if n.phoneme.is_empty() { n.lyric.clone() } else { n.phoneme.clone() },
            flags: n.flags,
            velocity: n.velocity,
            volume: n.intensity.parse().unwrap_or(100.0),
            modulation: n.modulation as f32,
            pt_x: n.pt_x,
            pt_y: n.pt_y,
            vib_start: n.vib_start,
            vib_end: n.vib_end,
            vib_hz: n.vib_hz,
            vib_hard: n.vib_hard,
            pitch_string: n.pitch_string,
            ..Default::default()
        });

        cur_tick = n.start + length;
    }

    e2s
}

fn e2s_to_track(project: &E2sProject, track_name: &str) -> Track {
    let mut notes = Vec::new();
    let mut cur_tick = 0;

    for n in &project.notes {
        let pitch = n.note_num.unwrap_or_else(|| note_name_to_midi(&n.pitch));
        notes.push(NoteItem {
            id: random_id(),
            lyric: n.lyric.clone(),
            phoneme: n.phoneme.clone(),
            pitch,
            length: n.length,
            velocity: n.velocity,
            start: cur_tick,
            flags: n.flags.clone(),
            offset: 0.0,
            consonant: 0.0,
            cutoff: 0.0,
            modulation: n.modulation as f64,
            pitch_string: n.pitch_string.clone(),
            intensity: format!("{}", n.volume),
            vib_start: n.vib_start.clone(),
            vib_end: n.vib_end.clone(),
            vib_hz: n.vib_hz.clone(),
            vib_hard: n.vib_hard.clone(),
            pt_x: n.pt_x.clone(),
            pt_y: n.pt_y.clone(),
        });
        cur_tick += n.length;
    }

    Track {
        id: random_id(),
        name: track_name.to_string(),
        singer: project.singer.clone(),
        phonemer: project.phonemer.clone(),
        volume: 0.0,
        pan: 0.0,
        muted: false,
        solo: false,
        notes,
    }
}

// ── MIDI 生成 ──────────────────────────────────────────────────────────

fn write_vlq(mut val: u32, buf: &mut Vec<u8>) {
    let mut buffer = [0u8; 4];
    let mut i = 0;
    buffer[i] = (val & 0x7F) as u8;
    while val > 0x7F {
        val >>= 7;
        i += 1;
        buffer[i] = ((val & 0x7F) | 0x80) as u8;
    }
    for b in buffer[..=i].iter().rev() {
        buf.push(*b);
    }
}

fn build_midi_file(notes: &[NoteItem], bpm: f64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&6u32.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // Format 0
    out.extend_from_slice(&1u16.to_be_bytes()); // 1 Track
    out.extend_from_slice(&480u16.to_be_bytes()); // 480 PPQ

    let mut track_bytes = Vec::new();
    let us_per_beat = (60_000_000.0 / bpm.max(1.0)).round() as u32;

    // Set tempo
    write_vlq(0, &mut track_bytes);
    track_bytes.push(0xFF);
    track_bytes.push(0x51);
    track_bytes.push(0x03);
    track_bytes.push(((us_per_beat >> 16) & 0xFF) as u8);
    track_bytes.push(((us_per_beat >> 8) & 0xFF) as u8);
    track_bytes.push((us_per_beat & 0xFF) as u8);

    let mut raw_events = Vec::new();
    for note in notes {
        let start = note.start.max(0) as u32;
        let end = (note.start + note.length).max(0) as u32;
        let pitch = note.pitch.clamp(0, 127) as u8;
        let vel = note.velocity.clamp(1, 127) as u8;
        raw_events.push((start, false, pitch, vel));
        raw_events.push((end, true, pitch, 0));
    }

    raw_events.sort_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| match (a.1, b.1) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => std::cmp::Ordering::Equal,
        })
    });

    let mut last_tick = 0u32;
    for (tick, is_off, pitch, vel) in raw_events {
        let delta = tick.saturating_sub(last_tick);
        write_vlq(delta, &mut track_bytes);
        if is_off {
            track_bytes.push(0x80);
            track_bytes.push(pitch);
            track_bytes.push(0);
        } else {
            track_bytes.push(0x90);
            track_bytes.push(pitch);
            track_bytes.push(vel);
        }
        last_tick = tick;
    }

    // End of track
    write_vlq(0, &mut track_bytes);
    track_bytes.push(0xFF);
    track_bytes.push(0x2F);
    track_bytes.push(0x00);

    out.extend_from_slice(b"MTrk");
    out.extend_from_slice(&(track_bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(&track_bytes);

    out
}

// ── Multipart 上传解析 ────────────────────────────────────────────────

fn extract_multipart(body: &[u8]) -> Option<(String, Vec<u8>)> {
    let marker = b"filename=\"";
    let pos = body.windows(marker.len()).position(|w| w == marker)?;
    let rest = &body[pos + marker.len()..];
    let quote_pos = rest.iter().position(|&b| b == b'"')?;
    let filename = String::from_utf8_lossy(&rest[..quote_pos]).to_string();

    let header_sep = b"\r\n\r\n";
    let data_start = rest.windows(header_sep.len()).position(|w| w == header_sep)? + header_sep.len();
    let file_data_rest = &rest[data_start..];

    let bound_sep = b"\r\n--";
    let data_len = if let Some(end_pos) = file_data_rest.windows(bound_sep.len()).position(|w| w == bound_sep) {
        end_pos
    } else {
        file_data_rest.len()
    };

    Some((filename, file_data_rest[..data_len].to_vec()))
}

// ── 渲染器调用 ────────────────────────────────────────────────────────

fn render_track_to_wav(
    state: &AppState,
    track: &Track,
    bpm: f64,
    output_wav: &Path,
) -> Result<f64, String> {
    fs::create_dir_all(&state.tmp_dir).map_err(|e| e.to_string())?;
    let temp_e2s = state.tmp_dir.join(format!("render_{}.e2s", random_id()));

    let e2s_proj = track_to_e2s(track, bpm);
    write_e2s_file(&temp_e2s, &e2s_proj).map_err(|e| e.to_string())?;

    let exe_candidates = [
        state.src_dir.join("read_e2s.exe"),
        state.src_dir.join("easy2sound").join("target").join("release").join("read_e2s.exe"),
        state.root_dir.join("read_e2s.exe"),
        PathBuf::from("read_e2s.exe"),
    ];

    let mut exe_path = None;
    for cand in &exe_candidates {
        if cand.exists() {
            exe_path = Some(cand.clone());
            break;
        }
    }

    let exe = exe_path.ok_or_else(|| "read_e2s.exe not found".to_string())?;

    let t0 = Instant::now();
    let out = create_silent_command(exe)
        .arg(&temp_e2s)
        .arg(output_wav)
        .current_dir(&state.root_dir)
        .output()
        .map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let _ = fs::remove_file(&temp_e2s);

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!("Render failed: {} {}", err, stdout));
    }

    if !output_wav.exists() {
        return Err("Render output wav file was not created".to_string());
    }

    Ok(elapsed)
}

// ── 主请求路由 ────────────────────────────────────────────────────────

fn handle_request(mut req: tiny_http::Request, state_arc: &Arc<Mutex<AppState>>) {
    let url = req.url().to_string();
    let path = url.split('?').next().unwrap_or("/").to_string();
    let method = req.method().clone();

    // 静态文件服务
    if method == Method::Get || method == Method::Head {
        if path == "/" {
            let state = state_arc.lock().unwrap();
            let index_path = state.webui_dir.join("templates").join("index.html");
            if let Ok(mut content_str) = fs::read_to_string(&index_path) {
                // 兼容旧模板语法
                content_str = content_str
                    .replace("{{ url_for('static', filename='css/style.css') }}", "/static/css/style.css")
                    .replace("{{ url_for('static', filename='js/pianoroll.js') }}", "/static/js/pianoroll.js")
                    .replace("{{ url_for('static', filename='js/app.js') }}", "/static/js/app.js");
                let resp = Response::from_string(content_str).with_header(
                    Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap(),
                );
                let _ = req.respond(resp);
                return;
            }
        } else if path.starts_with("/static/") {
            let rel = path.trim_start_matches("/static/");
            let state = state_arc.lock().unwrap();
            let file_path = state.webui_dir.join("static").join(rel);
            if file_path.exists() {
                if let Ok(file) = fs::File::open(&file_path) {
                    let mime = mime_for_path(&file_path);
                    let resp = Response::from_file(file).with_header(
                        Header::from_bytes(&b"Content-Type"[..], mime.as_bytes()).unwrap(),
                    );
                    let _ = req.respond(resp);
                    return;
                }
            }
        } else if path == "/favicon.ico" {
            let state = state_arc.lock().unwrap();
            let ico_path = state.webui_dir.join("static").join("favicon.ico");
            if let Ok(file) = fs::File::open(&ico_path) {
                let resp = Response::from_file(file).with_header(
                    Header::from_bytes(&b"Content-Type"[..], &b"image/x-icon"[..]).unwrap(),
                );
                let _ = req.respond(resp);
                return;
            }
        } else if path.starts_with("/api/audio/") {
            let filename = path.trim_start_matches("/api/audio/");
            let state = state_arc.lock().unwrap();
            let file_path = state.tmp_dir.join(filename);
            if file_path.exists() {
                if let Ok(file) = fs::File::open(&file_path) {
                    let resp = Response::from_file(file)
                        .with_header(Header::from_bytes(&b"Content-Type"[..], &b"audio/wav"[..]).unwrap())
                        .with_header(Header::from_bytes(&b"Accept-Ranges"[..], &b"bytes"[..]).unwrap());
                    let _ = req.respond(resp);
                    return;
                }
            }
            let _ = req.respond(error_response("Audio file not found", 404));
            return;
        }
    }

    // ── API 路由 ──

    // GET /api/project
    if method == Method::Get && path == "/api/project" {
        let state = state_arc.lock().unwrap();
        let _ = req.respond(json_response(&state.project));
        return;
    }

    // POST /api/project/new
    if method == Method::Post && path == "/api/project/new" {
        let mut state = state_arc.lock().unwrap();
        state.project = Project::default();
        let resp = json_response(&state.project);
        let _ = req.respond(resp);
        return;
    }

    // POST /api/project
    if method == Method::Post && path == "/api/project" {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        if let Ok(proj) = serde_json::from_str::<Project>(&body) {
            let mut state = state_arc.lock().unwrap();
            state.project = proj;
            let resp = json_response(&serde_json::json!({ "ok": true }));
            let _ = req.respond(resp);
            return;
        }
        let _ = req.respond(error_response("Invalid project json", 400));
        return;
    }

    // POST /api/tracks/add
    if method == Method::Post && path == "/api/tracks/add" {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        let mut state = state_arc.lock().unwrap();

        let track_to_add = if let Some(trk_val) = val.get("track") {
            serde_json::from_value::<Track>(trk_val.clone()).ok()
        } else {
            None
        }.unwrap_or_else(|| {
            let next_idx = state.project.tracks.len() + 1;
            Track {
                id: random_id(),
                name: format!("Track {}", next_idx),
                singer: "teto_roma_vcv-TIFA".to_string(),
                phonemer: "".to_string(),
                volume: 0.0,
                pan: 0.0,
                muted: false,
                solo: false,
                notes: Vec::new(),
            }
        });

        state.project.tracks.push(track_to_add);
        state.project.modified = true;
        let resp = json_response(&state.project);
        let _ = req.respond(resp);
        return;
    }

    // DELETE /api/tracks/<id>
    if method == Method::Delete && path.starts_with("/api/tracks/") {
        let tid = path.trim_start_matches("/api/tracks/");
        let mut state = state_arc.lock().unwrap();
        state.project.tracks.retain(|t| t.id != tid);
        state.project.modified = true;
        let resp = json_response(&state.project);
        let _ = req.respond(resp);
        return;
    }

    // POST /api/project/save
    if method == Method::Post && path == "/api/project/save" {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        let mut state = state_arc.lock().unwrap();

        if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
            state.project.name = name.to_string();
        }
        if let Some(bpm) = val.get("bpm").and_then(|v| v.as_f64()) {
            state.project.bpm = bpm;
        }
        if let Some(tracks) = val.get("tracks") {
            if let Ok(trks) = serde_json::from_value::<Vec<Track>>(tracks.clone()) {
                state.project.tracks = trks;
            }
        }

        let save_path = val.get("path").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| {
            state.tmp_dir.join(format!("{}.e2s", state.project.name)).to_string_lossy().into_owned()
        });

        if let Some(parent) = Path::new(&save_path).parent() {
            let _ = fs::create_dir_all(parent);
        }

        if save_path.to_lowercase().ends_with(".e2s") {
            if let Some(tr) = state.project.tracks.first() {
                let e2s = track_to_e2s(tr, state.project.bpm);
                if let Err(e) = write_e2s_file(&save_path, &e2s) {
                    let _ = req.respond(error_response(&e.to_string(), 500));
                    return;
                }
            }
        } else {
            let data = serde_json::to_string_pretty(&state.project).unwrap_or_default();
            if let Err(e) = fs::write(&save_path, data) {
                let _ = req.respond(error_response(&e.to_string(), 500));
                return;
            }
        }

        state.project.file_path = Some(save_path.clone());
        state.project.modified = false;
        let _ = req.respond(json_response(&serde_json::json!({ "ok": true, "path": save_path })));
        return;
    }

    // GET /api/singers
    if method == Method::Get && path == "/api/singers" {
        let state = state_arc.lock().unwrap();
        let mut singers = Vec::new();
        let mut seen = std::collections::HashSet::new();

        let scan_roots = [
            state.src_dir.clone(),
            state.root_dir.clone(),
            state.src_dir.join("checkpoints"),
        ];

        for root in &scan_roots {
            if let Ok(entries) = fs::read_dir(root) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        let name = p.file_name().unwrap_or_default().to_string_lossy().to_string();
                        let lname = name.to_lowercase();
                        if ["tmp", "test", "tests", "src", "python", "easy2sound", "build", "target", "export", "arpabet", "ch-ddy-ysq", "jp-ddy-ysq", "ipa-ysq-pack"].contains(&lname.as_str()) {
                            continue;
                        }
                        if seen.insert(name.clone()) {
                            let s_type = if p.join("onnx").join("model_meta.json").exists() || p.join("model_meta.json").exists() {
                                "ai"
                            } else if p.join("oto.ini").exists() {
                                "utau"
                            } else if p.join("TextGrid").is_dir() {
                                "corpus"
                            } else {
                                continue;
                            };
                            singers.push(serde_json::json!({
                                "name": name,
                                "path": p.to_string_lossy(),
                                "type": s_type
                            }));
                        }
                    }
                }
            }
        }

        // Ensure teto_roma_vcv-TIFA is included
        let tifa_path = state.src_dir.join("teto_roma_vcv-TIFA");
        if tifa_path.exists() && seen.insert("teto_roma_vcv-TIFA".to_string()) {
            singers.push(serde_json::json!({
                "name": "teto_roma_vcv-TIFA",
                "path": tifa_path.to_string_lossy(),
                "type": "ai"
            }));
        }

        let _ = req.respond(json_response(&singers));
        return;
    }

    // GET /api/phonemer/list
    if method == Method::Get && path == "/api/phonemer/list" {
        let state = state_arc.lock().unwrap();
        let mut phonemers = Vec::new();
        let mut seen = std::collections::HashSet::new();

        let scan_roots = [state.src_dir.clone(), state.root_dir.clone()];
        for root in &scan_roots {
            if let Ok(entries) = fs::read_dir(root) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() && p.extension().map(|s| s.eq_ignore_ascii_case("exe")).unwrap_or(false) {
                        let name = p.file_name().unwrap_or_default().to_string_lossy().to_string();
                        let lname = name.to_lowercase();
                        if (lname.contains("ysq") || lname.contains("dict")) && !lname.contains("resampler") {
                            if seen.insert(name.clone()) {
                                let label = if lname.contains("ch-ddy") {
                                    "中文音素 (ch-ddy-ysq)"
                                } else if lname.contains("jp-ddy") {
                                    "日文音素 (jp-ddy-ysq)"
                                } else if lname.contains("ipa") {
                                    "IPA 音素 (ipa-ysq)"
                                } else {
                                    &name
                                };
                                phonemers.push(serde_json::json!({
                                    "name": name,
                                    "label": label
                                }));
                            }
                        }
                    }
                }
            }
        }
        let _ = req.respond(json_response(&phonemers));
        return;
    }

    // POST /api/phonemer/run
    if method == Method::Post && path == "/api/phonemer/run" {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();

        let track_id = val.get("track_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let phonemer_name = val.get("phonemer").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if phonemer_name.is_empty() {
            let _ = req.respond(error_response("Phonemer not specified", 400));
            return;
        }

        let mut state = state_arc.lock().unwrap();
        let phonemer_path = state.src_dir.join(&phonemer_name);
        if !phonemer_path.exists() {
            let _ = req.respond(error_response("Phonemer executable not found", 404));
            return;
        }

        let tmp_dir = state.tmp_dir.clone();
        let src_dir = state.src_dir.clone();
        let bpm = state.project.bpm;
        let client_track = val.get("track").and_then(|v| serde_json::from_value::<Track>(v.clone()).ok());

        if let Some(tr) = state.project.tracks.iter_mut().find(|t| t.id == track_id) {
            if let Some(ct) = client_track {
                *tr = ct;
            }
            tr.phonemer = phonemer_name.clone();
            let tmp_e2s = tmp_dir.join(format!("phonemer_{}.e2s", track_id));
            let e2s_proj = track_to_e2s(tr, bpm);
            let _ = write_e2s_file(&tmp_e2s, &e2s_proj);

            let _ = create_silent_command(&phonemer_path)
                .arg(&tmp_e2s)
                .current_dir(&src_dir)
                .output();

            if let Ok(processed) = parse_e2s_file(&tmp_e2s) {
                for (orig_note, proc_note) in tr.notes.iter_mut().zip(processed.notes.iter()) {
                    orig_note.phoneme = proc_note.phoneme.clone();
                    orig_note.lyric = proc_note.lyric.clone();
                }
            }
            let _ = fs::remove_file(&tmp_e2s);
        }

        let resp = json_response(&state.project);
        let _ = req.respond(resp);
        return;
    }

    // POST /api/upload
    if method == Method::Post && path == "/api/upload" {
        let mut data = Vec::new();
        let _ = req.as_reader().read_to_end(&mut data);

        if let Some((filename, file_bytes)) = extract_multipart(&data) {
            let mut state = state_arc.lock().unwrap();
            let upload_path = state.tmp_dir.join("uploads").join(&filename);
            let _ = fs::create_dir_all(state.tmp_dir.join("uploads"));
            let _ = fs::write(&upload_path, &file_bytes);

            let ext = Path::new(&filename).extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
            let stem = Path::new(&filename).file_stem().and_then(|s| s.to_str()).unwrap_or("Untitled");

            if ext == "mid" || ext == "midi" {
                if let Ok(e2s_proj) = parse_midi_to_e2s(&upload_path, None) {
                    state.project.name = stem.to_string();
                    state.project.bpm = e2s_proj.tempo as f64;
                    state.project.tracks = vec![e2s_to_track(&e2s_proj, "Track 1")];
                    state.project.file_path = Some(upload_path.to_string_lossy().to_string());
                    let resp = json_response(&state.project);
                    let _ = req.respond(resp);
                    return;
                }
            } else if ext == "ust" {
                if let Ok(e2s_proj) = parse_ust_to_e2s(&upload_path) {
                    state.project.name = stem.to_string();
                    state.project.bpm = e2s_proj.tempo as f64;
                    state.project.tracks = vec![e2s_to_track(&e2s_proj, "Track 1")];
                    state.project.file_path = Some(upload_path.to_string_lossy().to_string());
                    let resp = json_response(&state.project);
                    let _ = req.respond(resp);
                    return;
                }
            } else if ext == "e2s" {
                if let Ok(e2s_proj) = parse_e2s_file(&upload_path) {
                    state.project.name = stem.to_string();
                    state.project.bpm = e2s_proj.tempo as f64;
                    state.project.tracks = vec![e2s_to_track(&e2s_proj, "Track 1")];
                    state.project.file_path = Some(upload_path.to_string_lossy().to_string());
                    let resp = json_response(&state.project);
                    let _ = req.respond(resp);
                    return;
                }
            } else if ext == "json" || ext == "e2sp" {
                if let Ok(p) = serde_json::from_slice::<Project>(&file_bytes) {
                    state.project = p;
                    state.project.file_path = Some(upload_path.to_string_lossy().to_string());
                    let resp = json_response(&state.project);
                    let _ = req.respond(resp);
                    return;
                }
            }

            let _ = req.respond(json_response(&serde_json::json!({ "ok": true, "path": upload_path.to_string_lossy() })));
            return;
        }

        let _ = req.respond(error_response("Failed to parse uploaded file", 400));
        return;
    }

    // POST /api/export/midi
    if method == Method::Post && path == "/api/export/midi" {
        let state = state_arc.lock().unwrap();
        let notes: Vec<NoteItem> = state.project.tracks.iter()
            .filter(|t| !t.muted)
            .flat_map(|t| t.notes.clone())
            .collect();

        let midi_bytes = build_midi_file(&notes, state.project.bpm);
        let filename = format!("{}.mid", state.project.name);
        let disp = format!("attachment; filename=\"{}\"", filename);

        let resp = Response::from_data(midi_bytes)
            .with_header(Header::from_bytes(&b"Content-Type"[..], &b"audio/midi"[..]).unwrap())
            .with_header(Header::from_bytes(&b"Content-Disposition"[..], disp.as_bytes()).unwrap());
        let _ = req.respond(resp);
        return;
    }

    // POST /api/export/e2s
    if method == Method::Post && path == "/api/export/e2s" {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        let state = state_arc.lock().unwrap();

        let out_path = val.get("path").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| {
            state.tmp_dir.join("exports").join(format!("{}.e2s", state.project.name)).to_string_lossy().into_owned()
        });

        if let Some(parent) = Path::new(&out_path).parent() {
            let _ = fs::create_dir_all(parent);
        }

        let track = state.project.tracks.iter().find(|t| !t.muted).unwrap_or(&state.project.tracks[0]);
        let e2s = track_to_e2s(track, state.project.bpm);
        if let Err(e) = write_e2s_file(&out_path, &e2s) {
            let _ = req.respond(error_response(&e.to_string(), 500));
            return;
        }

        let _ = req.respond(json_response(&serde_json::json!({ "ok": true, "path": out_path })));
        return;
    }

    // POST /api/render
    if method == Method::Post && path == "/api/render" {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();

        let state = state_arc.lock().unwrap();

        let track = if let Some(trk_val) = val.get("track") {
            serde_json::from_value::<Track>(trk_val.clone()).ok()
        } else if let Some(tid) = val.get("track_id").and_then(|v| v.as_str()) {
            state.project.tracks.iter().find(|t| t.id == tid).cloned()
        } else {
            state.project.tracks.first().cloned()
        };

        let target_track = match track {
            Some(t) if !t.notes.is_empty() => t,
            _ => {
                let _ = req.respond(error_response("没有可渲染的音符", 400));
                return;
            }
        };

        let bpm = val.get("bpm").and_then(|v| v.as_f64()).unwrap_or(state.project.bpm);
        let render_id = random_id();
        let wav_filename = format!("webui_render_{}.wav", render_id);
        let output_wav = state.tmp_dir.join(&wav_filename);

        // 异步/实时渲染缓存管理：保留最近生成的几个，防止磁盘占满
        if let Ok(entries) = fs::read_dir(&state.tmp_dir) {
            let mut wav_files: Vec<PathBuf> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("webui_render_") && n.ends_with(".wav"))
                        .unwrap_or(false)
                })
                .collect();
            if wav_files.len() > 8 {
                wav_files.sort_by_key(|p| fs::metadata(p).and_then(|m| m.modified()).ok());
                for old in wav_files.iter().take(wav_files.len() - 4) {
                    let _ = fs::remove_file(old);
                }
            }
        }

        match render_track_to_wav(&state, &target_track, bpm, &output_wav) {
            Ok(time_cost) => {
                let duration = hound::WavReader::open(&output_wav)
                    .map(|r| r.duration() as f64 / r.spec().sample_rate as f64)
                    .unwrap_or(0.0);

                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis();

                let _ = req.respond(json_response(&serde_json::json!({
                    "ok": true,
                    "audio_url": format!("/api/audio/{}?t={}", wav_filename, now_ms),
                    "duration": duration,
                    "time_cost": (time_cost * 1000.0).round() / 1000.0
                })));
            }
            Err(e) => {
                let _ = req.respond(error_response(&e, 500));
            }
        }
        return;
    }

    // POST /api/preview
    if method == Method::Post && path == "/api/preview" {
        let mut body = String::new();
        let _ = req.as_reader().read_to_string(&mut body);
        let val: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        let state = state_arc.lock().unwrap();

        let pitch = val.get("pitch").and_then(|v| v.as_i64()).unwrap_or(60) as i32;
        let lyric = val.get("lyric").and_then(|v| v.as_str()).unwrap_or("あ").to_string();
        let phoneme = val.get("phoneme").and_then(|v| v.as_str()).unwrap_or("a").to_string();
        let singer = val.get("singer").and_then(|v| v.as_str()).unwrap_or("teto_roma_vcv-TIFA").to_string();

        let preview_track = Track {
            id: "preview".to_string(),
            name: "Preview".to_string(),
            singer,
            phonemer: "".to_string(),
            volume: 0.0,
            pan: 0.0,
            muted: false,
            solo: false,
            notes: vec![NoteItem {
                id: "p1".to_string(),
                lyric: lyric.clone(),
                phoneme: phoneme.clone(),
                pitch,
                length: 480,
                velocity: 100,
                start: 0,
                flags: "".to_string(),
                offset: 0.0,
                consonant: 0.0,
                cutoff: 0.0,
                modulation: 0.0,
                pitch_string: "".to_string(),
                intensity: "100".to_string(),
                vib_start: "".to_string(),
                vib_end: "".to_string(),
                vib_hz: "".to_string(),
                vib_hard: "".to_string(),
                pt_x: "".to_string(),
                pt_y: "".to_string(),
            }],
        };

        let output_wav = state.tmp_dir.join(format!("preview_{}.wav", pitch));
        match render_track_to_wav(&state, &preview_track, state.project.bpm, &output_wav) {
            Ok(_) => {
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis();
                let _ = req.respond(json_response(&serde_json::json!({
                    "ok": true,
                    "audio_url": format!("/api/audio/{}?t={}", output_wav.file_name().unwrap().to_string_lossy(), now_ms)
                })));
            }
            Err(e) => {
                let _ = req.respond(error_response(&e, 500));
            }
        }
        return;
    }

    // POST /api/files/dialog
    if method == Method::Post && path == "/api/files/dialog" {
        let state = state_arc.lock().unwrap();
        let _ = req.respond(json_response(&serde_json::json!({
            "ok": false,
            "fallback": true,
            "current_dir": state.root_dir.to_string_lossy()
        })));
        return;
    }

    // 未匹配路由
    let _ = req.respond(error_response("Not found", 404));
}

// ── 主程序启动 ─────────────────────────────────────────────────────────

fn main() {
    #[cfg(target_os = "windows")]
    unsafe {
        // 如果是从已有控制台 (如 cmd 或 PowerShell) 启动，附着到父控制台输出日志；
        // 如果是双击 exe，AttachConsole 失败返回 0，Windows 不会创建任何黑色黑框窗口。
        AttachConsole(0xFFFF_FFFF);
    }

    let args: Vec<String> = std::env::args().collect();
    let host = "127.0.0.1";
    let mut server_opt = None;
    for p in 5000..5050 {
        let addr_candidate = format!("{}:{}", host, p);
        if let Ok(s) = Server::http(&addr_candidate) {
            server_opt = Some((s, p));
            break;
        }
    }

    let (server_raw, port) = match server_opt {
        Some(pair) => pair,
        None => {
            eprintln!("[ERROR] Could not bind to any port between 5000 and 5050");
            std::process::exit(1);
        }
    };

    let addr = format!("{}:{}", host, port);
    let url = format!("http://{}", addr);

    let root = find_project_root();
    let webui = find_webui_dir(&root);
    let tmp = root.join("tmp");
    let src = root.join("src");

    let _ = fs::create_dir_all(&tmp);

    println!("====================================================");
    println!(" Easy2Sound Native Rust WebUI Desktop");
    println!(" Listening on: {}", url);
    println!(" Project Root: {}", root.display());
    println!(" WebUI Assets: {}", webui.display());
    println!(" Src Dir:      {}", src.display());
    println!("====================================================");

    let server = Arc::new(server_raw);
    let state = Arc::new(Mutex::new(AppState {
        project: Project::default(),
        root_dir: root,
        webui_dir: webui,
        tmp_dir: tmp,
        src_dir: src,
    }));

    // 启动 8 个并发 HTTP 工作线程
    let num_threads = 8;
    for _ in 0..num_threads {
        let s = Arc::clone(&server);
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            for req in s.incoming_requests() {
                handle_request(req, &st);
            }
        });
    }

    let is_headless = args.iter().any(|a| a == "--no-browser" || a == "--headless" || a == "--server");
    let is_browser = args.iter().any(|a| a == "--browser");

    if is_headless {
        println!("[WebUI] Running in headless server mode (Press Ctrl+C to exit)...");
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    } else if is_browser {
        println!("[WebUI] Opening system default browser at {}...", url);
        #[cfg(target_os = "windows")]
        {
            let _ = std::process::Command::new("cmd").args(["/c", "start", &url]).spawn();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = std::process::Command::new("open").arg(&url).spawn();
        }
        #[cfg(target_os = "linux")]
        {
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        }
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    } else {
        println!("[WebUI] Opening native WebView window (wry/tao)...");
        match run_webview_window(&url) {
            Ok(_) => {
                println!("[WebUI] WebView window closed. Exiting.");
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("[WARN] Native WebView failed ({}), opening default browser...", e);
                #[cfg(target_os = "windows")]
                {
                    let _ = std::process::Command::new("cmd").args(["/c", "start", &url]).spawn();
                }
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(3600));
                }
            }
        }
    }
}
