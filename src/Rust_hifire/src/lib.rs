// e2s_engine — Easy2Sound 共享核心推理库（ONNX + DirectML）
pub mod config;
pub mod hnsep;
pub mod log;
pub mod mel;
pub mod pitch;
pub mod resampler;
pub mod wav;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use config::Config;
use hnsep::HnsepModel;
use mel::MelAnalysis;
use ort::session::Session;
use resampler::{save_wav, RenderArgs, Resampler};

pub struct Engine {
    config: Arc<RwLock<Config>>,
    config_dir: PathBuf,
    mel_analysis: Arc<MelAnalysis>,
    vocoder: Arc<Mutex<Session>>,
    hnsep: Option<Arc<HnsepModel>>,
    pub provider_name: String,
    pub vocoder_path: PathBuf,
    pub hnsep_loaded: bool,
}

fn search_bases(search_root: Option<&Path>) -> Vec<PathBuf> {
    let mut bases: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !bases.iter().any(|x| x == &p) {
            bases.push(p);
        }
    };

    if let Some(root) = search_root {
        push_unique(root.to_path_buf());
        push_unique(root.join("Rust_hifire"));
        if let Some(p) = root.parent() {
            push_unique(p.to_path_buf());
            push_unique(p.join("Rust_hifire"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        push_unique(cwd.clone());
        push_unique(cwd.join("Rust_hifire"));
        if let Some(p) = cwd.parent() {
            push_unique(p.to_path_buf());
            push_unique(p.join("Rust_hifire"));
        }
    }
    if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(|x| x.to_path_buf())) {
        push_unique(d.clone());
        let p1 = d.join("..");
        push_unique(p1.clone());
        push_unique(p1.join("Rust_hifire"));
        let p2 = d.join("..").join("..");
        push_unique(p2.clone());
        push_unique(p2.join("Rust_hifire"));
        let p3 = d.join("..").join("..").join("..");
        push_unique(p3.clone());
        push_unique(p3.join("Rust_hifire"));
    }
    bases
}

fn find_dll_path(bases: &[PathBuf]) -> String {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        if !p.is_empty() && Path::new(&p).exists() {
            return p;
        }
    }
    let runtime_name = format!("{}onnxruntime{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    for b in bases {
        let c = b.join(&runtime_name);
        if c.exists() {
            return c.to_string_lossy().into_owned();
        }
    }
    runtime_name
}

fn find_rel_file(bases: &[PathBuf], rel: &str) -> PathBuf {
    let normalized = rel.replace('\\', "/");
    for b in bases {
        let p = b.join(&normalized);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(normalized)
}

fn find_config_dir(bases: &[PathBuf]) -> PathBuf {
    let model_rel = PathBuf::from("pc_nsf_hifigan_44.1k_hop512_128bin_2025.02").join("model.onnx");
    // 优先选同时包含 config.yaml 与声码器模型的目录
    for b in bases {
        if b.join("config.yaml").exists() && b.join(&model_rel).exists() {
            return b.clone();
        }
    }
    for b in bases {
        if b.join("config.yaml").exists() {
            return b.clone();
        }
    }
    PathBuf::from(".")
}

/// 构建 ONNX session：优先 DirectML (GPU)，DirectML 不可用时自动回退 CPU。
fn build_session(model_path: &Path) -> Result<(Session, String), String> {
    let mut builder = Session::builder().map_err(|e| e.to_string())?;
    let mut provider = "CPU".to_string();

    if let Ok(n) = std::thread::available_parallelism() {
        let threads = (n.get() / 2).clamp(2, 8);
        builder = builder
            .with_intra_threads(threads)
            .map_err(|e| format!("failed to set intra threads: {e}"))?;
        log::info(&format!("intra_op threads: {threads}"));
    }

    #[cfg(target_os = "windows")]
    {
        use ort::ep::DirectML;
        match builder.clone().with_execution_providers([DirectML::default().build()]) {
            Ok(b) => {
                builder = b;
                provider = "DirectML (GPU)".to_string();
                log::info("execution provider: DirectML (GPU)");
            }
            Err(e) => {
                log::warn(&format!("DirectML EP unavailable, falling back to CPU: {e}"));
            }
        }
    }

    let session = builder.commit_from_file(model_path).map_err(|e| e.to_string())?;
    Ok((session, provider))
}

/// 读取 hnsep/vr/config.yaml 的 n_fft / hop_length / sr
fn load_hnsep_params(model_path: &Path) -> (usize, usize, usize) {
    let mut n_fft = 2048usize;
    let mut hop = 512usize;
    let mut sr = 44100usize;
    if let Some(dir) = model_path.parent() {
        let cfg_path = dir.join("config.yaml");
        if let Ok(text) = std::fs::read_to_string(&cfg_path) {
            if let Ok(docs) = yaml_rust2::YamlLoader::load_from_str(&text) {
                if let Some(root) = docs.first().and_then(|d| d.as_hash()) {
                    let get = |k: &str| root.get(&yaml_rust2::Yaml::String(k.into())).and_then(|v| v.as_i64());
                    if let Some(v) = get("n_fft") { n_fft = v as usize; }
                    if let Some(v) = get("hop_length") { hop = v as usize; }
                    if let Some(v) = get("sr") { sr = v as usize; }
                }
            }
        }
    }
    (n_fft, hop, sr)
}

impl Engine {
    pub fn init(search_root: Option<&Path>) -> Result<Arc<Engine>, String> {
        Self::init_with_vocoder(search_root, None)
    }

    pub fn init_with_vocoder(search_root: Option<&Path>, selected_vocoder: Option<&Path>) -> Result<Arc<Engine>, String> {
        log::info("e2s_engine initializing");
        let bases = search_bases(search_root);
        let config_dir = find_config_dir(&bases);
        let cfg = Config::load(&config_dir);
        log::info(&format!("config.yaml dir: {}", config_dir.display()));

        let dll = find_dll_path(&bases);
        unsafe { std::env::set_var("ORT_DYLIB_PATH", &dll); }
        log::info(&format!("onnxruntime DLL: {dll}"));

        let default_rel = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.onnx";
        let mut vocoder_path = selected_vocoder.filter(|p| p.is_file()).map(Path::to_path_buf)
            .unwrap_or_else(|| find_rel_file(&bases, &cfg.vocoder_path));
        if !vocoder_path.exists() {
            let fallback = find_rel_file(&bases, default_rel);
            if fallback.exists() {
                vocoder_path = fallback;
            } else {
                let msg = format!("vocoder model not found: {}", cfg.vocoder_path);
                log::error(&msg);
                return Err(msg);
            }
        }
        log::info(&format!("loading vocoder: {}", vocoder_path.display()));
        let (vocoder_session, provider_name) = build_session(&vocoder_path)
            .map_err(|e| {
                let msg = format!("failed to load vocoder: {e}");
                log::error(&msg);
                msg
            })?;
        log::info("vocoder loaded");

        let hnsep_path = find_rel_file(&bases, &cfg.hnsep_model_path);
        let hnsep = if hnsep_path.exists() {
            log::info(&format!("loading HN-SEP: {}", hnsep_path.display()));
            match build_session(&hnsep_path) {
                Ok((s, _)) => {
                    let (n_fft, hop, sr) = load_hnsep_params(&hnsep_path);
                    log::info(&format!("HN-SEP params: n_fft={n_fft} hop={hop} sr={sr}"));
                    log::info("HN-SEP loaded");
                    Some(Arc::new(HnsepModel::new(Arc::new(Mutex::new(s)), n_fft, hop, sr)))
                }
                Err(e) => {
                    log::warn(&format!("failed to load HN-SEP, Hb/Hv/Ht flags unavailable: {e}"));
                    None
                }
            }
        } else {
            log::warn(&format!("HN-SEP model not found: {}, Hb/Hv/Ht flags unavailable", cfg.hnsep_model_path));
            None
        };

        let mel_analysis = Arc::new(MelAnalysis::new(
            cfg.sample_rate,
            cfg.n_fft,
            cfg.win_size,
            cfg.origin_hop_size,
            cfg.mel_fmin,
            cfg.mel_fmax,
            cfg.n_mels,
        ));
        let hnsep_loaded = hnsep.is_some();

        Ok(Arc::new(Engine {
            config: Arc::new(RwLock::new(cfg)),
            config_dir,
            mel_analysis,
            vocoder: Arc::new(Mutex::new(vocoder_session)),
            hnsep,
            provider_name,
            vocoder_path,
            hnsep_loaded,
        }))
    }

    pub fn config(&self) -> Config {
        self.config.read().map(|c| c.clone()).unwrap_or_default()
    }

    pub fn set_config(&self, cfg: Config) {
        if let Ok(mut guard) = self.config.write() {
            *guard = cfg;
        }
    }

    pub fn save_config(&self) -> Result<(), String> {
        let cfg = self.config();
        cfg.save_processing_to_yaml(&self.config_dir)
    }

    pub fn config_path(&self) -> PathBuf {
        self.config_dir.join("config.yaml")
    }

    pub fn sample_rate(&self) -> usize {
        self.config().sample_rate
    }

    pub fn render_pcm(&self, args: &RenderArgs) -> Result<Vec<f32>, String> {
        let cfg = self.config();
        let resampler = Resampler::new(&cfg, &self.mel_analysis, &self.vocoder, self.hnsep.as_deref());
        resampler.render(args)
    }

    pub fn render_request(&self, input: &str) -> Result<String, String> {
        let args = RenderArgs::from_str(input)?;
        let out_name = args.out_file.clone();
        log::info(&format!(
            "render start: {} -> {} pitch={} velocity={} flags={} length={}ms",
            args.in_file.display(),
            args.out_file.display(),
            args.pitch,
            args.velocity,
            args.flags,
            args.length
        ));
        let cfg = self.config();
        let resampler = Resampler::new(&cfg, &self.mel_analysis, &self.vocoder, self.hnsep.as_deref());
        let render = resampler.render(&args)?;
        save_wav(&args.out_file, &render, cfg.sample_rate)?;
        Ok(format!(
            "'{}' -> '{}'",
            args.in_file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            out_name.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
        ))
    }
}

/// 可热启停的 OpenUtau 兼容 HTTP 服务桥接器（默认绑定 127.0.0.1:8572）
pub struct HttpBridge {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub addr: String,
}

impl HttpBridge {
    pub fn start(engine: Arc<Engine>, addr: &str) -> Result<Self, String> {
        let server = tiny_http::Server::http(addr)
            .map_err(|e| format!("绑定 {addr} 失败（可能已被 Rust_hifire.exe 占用）: {e}"))?;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let flag_bg = Arc::clone(&stop_flag);
        let addr_owned = addr.to_string();
        log::info(&format!("HTTP bridge listening on http://{addr_owned}"));

        let handle = std::thread::Builder::new()
            .name("e2s-http-bridge".into())
            .spawn(move || {
                while !flag_bg.load(Ordering::Relaxed) {
                    let req = match server.recv_timeout(Duration::from_millis(200)) {
                        Ok(Some(r)) => r,
                        Ok(None) => continue,
                        Err(e) => {
                            log::error(&format!("HTTP bridge recv error: {e}"));
                            break;
                        }
                    };
                    let result = match req.method() {
                        &tiny_http::Method::Get => {
                            req.respond(tiny_http::Response::from_string("Server Ready").with_status_code(200))
                        }
                        &tiny_http::Method::Post => {
                            let mut content = String::new();
                            let mut req = req;
                            if req.as_reader().read_to_string(&mut content).is_err() {
                                log::warn("failed to read request body");
                                req.respond(tiny_http::Response::from_string("Failed to read body").with_status_code(400))
                            } else {
                                log::info(&format!("received: {content}"));
                                let t0 = Instant::now();
                                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    engine.render_request(&content)
                                }));
                                let resp = match res {
                                    Ok(Ok(msg)) => {
                                        log::info(&format!("render OK in {:.1}s: {msg}", t0.elapsed().as_secs_f32()));
                                        tiny_http::Response::from_string(format!("Success: {msg}")).with_status_code(200)
                                    }
                                    Ok(Err(e)) => {
                                        log::error(&format!("render failed in {:.1}s: {e}", t0.elapsed().as_secs_f32()));
                                        tiny_http::Response::from_string(format!("Error: {e}")).with_status_code(500)
                                    }
                                    Err(_) => {
                                        log::error(&format!("render panicked in {:.1}s (internal bug)", t0.elapsed().as_secs_f32()));
                                        tiny_http::Response::from_string("Error: internal panic").with_status_code(500)
                                    }
                                };
                                req.respond(resp)
                            }
                        }
                        _ => req.respond(tiny_http::Response::from_string("Method not allowed").with_status_code(405)),
                    };
                    if let Err(e) = result {
                        log::error(&format!("respond failed: {e}"));
                    }
                }
                log::info("HTTP bridge stopped");
            })
            .map_err(|e| format!("无法启动 HTTP 线程: {e}"))?;

        Ok(HttpBridge {
            stop_flag,
            handle: Some(handle),
            addr: addr_owned,
        })
    }

    pub fn stop(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for HttpBridge {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}
