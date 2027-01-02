// 配置：与 server_onnx.py 的 Config 对齐，加载 config.yaml（缺失用默认值）
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub sample_rate: usize,
    pub win_size: usize,
    pub hop_size: usize,
    pub origin_hop_size: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub mel_fmin: f32,
    pub mel_fmax: f32,
    pub fill: usize,
    pub vocoder_path: String,
    pub hnsep_model_path: String,
    pub wave_norm: bool,
    pub loop_mode: bool,
    pub auto_loop: bool,
    pub auto_loop_ratio: f32,
    pub denoise_strength: f32,
    pub hpf_hz: f32,
    pub dyn_deharsh: f32,
    pub high_soft_start_midi: f32,
    pub high_soft_full_midi: f32,
    pub high_soft_harsh_db: f32,
    pub high_soft_gain_db: f32,
    pub high_bright_db: f32,
    pub peak_limit: f32,
    pub onnxruntime_dll: String,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            sample_rate: 44100,
            win_size: 2048,
            hop_size: 512,
            origin_hop_size: 128,
            n_mels: 128,
            n_fft: 2048,
            mel_fmin: 40.0,
            mel_fmax: 16000.0,
            fill: 6,
            vocoder_path: r"pc_nsf_hifigan_44.1k_hop512_128bin_2025.02\model.onnx".into(),
            hnsep_model_path: r"hnsep\vr\model.onnx".into(),
            wave_norm: false,
            loop_mode: false,
            auto_loop: true,
            auto_loop_ratio: 1.85,
            denoise_strength: 1.6,
            hpf_hz: 65.0,
            dyn_deharsh: 1.0,
            high_soft_start_midi: 69.0,
            high_soft_full_midi: 75.0,
            high_soft_harsh_db: 1.5,
            high_soft_gain_db: 1.5,
            high_bright_db: 2.0,
            peak_limit: 1.0,
            onnxruntime_dll: String::new(),
        }
    }
}

fn get_str(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<String> {
    map.get(&yaml_rust2::Yaml::String(key.into()))
        .and_then(|v| v.as_str())
        .map(String::from)
}

fn get_f64(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<f64> {
    map.get(&yaml_rust2::Yaml::String(key.into()))
        .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|n| n as f64)))
}

fn get_i64(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<i64> {
    map.get(&yaml_rust2::Yaml::String(key.into()))
        .and_then(|v| v.as_i64())
}

fn get_bool(map: &yaml_rust2::yaml::Hash, key: &str) -> Option<bool> {
    map.get(&yaml_rust2::Yaml::String(key.into()))
        .and_then(|v| v.as_bool())
}

impl Config {
    pub fn load(dir: &Path) -> Config {
        let mut cfg = Config::default();
        let path = dir.join("config.yaml");
        if !path.exists() {
            println!("config.yaml not found, using defaults");
            return cfg;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                println!("failed to read config.yaml: {e}, using defaults");
                return cfg;
            }
        };
        let doc = yaml_rust2::YamlLoader::load_from_str(&text);
        let doc = match doc {
            Ok(d) => d,
            Err(e) => {
                println!("failed to parse config.yaml: {e}, using defaults");
                return cfg;
            }
        };
        let root = doc.first().map(|d| d.as_hash()).flatten();
        let Some(root) = root else {
            return cfg;
        };

        if let Some(m) = root.get(&yaml_rust2::Yaml::String("model".into())).and_then(|v| v.as_hash()) {
            if let Some(p) = get_str(m, "vocoder_path") {
                cfg.vocoder_path = if p.ends_with(".ckpt") {
                    p.replace(".ckpt", ".onnx")
                } else {
                    p
                };
            }
            if let Some(p) = get_str(m, "hnsep_model_path") {
                cfg.hnsep_model_path = if p.ends_with(".pt") {
                    p.replace(".pt", ".onnx")
                } else {
                    p
                };
            }
        }
        if let Some(a) = root.get(&yaml_rust2::Yaml::String("audio".into())).and_then(|v| v.as_hash()) {
            if let Some(v) = get_i64(a, "sample_rate") { cfg.sample_rate = v as usize; }
            if let Some(v) = get_i64(a, "win_size") { cfg.win_size = v as usize; }
            if let Some(v) = get_i64(a, "hop_size") { cfg.hop_size = v as usize; }
            if let Some(v) = get_i64(a, "origin_hop_size") { cfg.origin_hop_size = v as usize; }
            if let Some(v) = get_i64(a, "n_fft") { cfg.n_fft = v as usize; }
            if let Some(v) = get_i64(a, "n_mels") { cfg.n_mels = v as usize; }
            if let Some(v) = get_f64(a, "mel_fmin") { cfg.mel_fmin = v as f32; }
            if let Some(v) = get_f64(a, "mel_fmax") { cfg.mel_fmax = v as f32; }
        }
        if let Some(p) = root.get(&yaml_rust2::Yaml::String("processing".into())).and_then(|v| v.as_hash()) {
            if let Some(v) = get_bool(p, "wave_norm") { cfg.wave_norm = v; }
            if let Some(v) = get_bool(p, "loop_mode") { cfg.loop_mode = v; }
            if let Some(v) = get_bool(p, "auto_loop") { cfg.auto_loop = v; }
            if let Some(v) = get_f64(p, "auto_loop_ratio") { cfg.auto_loop_ratio = v as f32; }
            if let Some(v) = get_f64(p, "denoise_strength") { cfg.denoise_strength = v as f32; }
            if let Some(v) = get_f64(p, "hpf_hz") { cfg.hpf_hz = v as f32; }
            if let Some(v) = get_f64(p, "dyn_deharsh") { cfg.dyn_deharsh = v as f32; }
            if let Some(v) = get_f64(p, "high_soft_start_midi") { cfg.high_soft_start_midi = v as f32; }
            if let Some(v) = get_f64(p, "high_soft_full_midi") { cfg.high_soft_full_midi = v as f32; }
            if let Some(v) = get_f64(p, "high_soft_harsh_db") { cfg.high_soft_harsh_db = v as f32; }
            if let Some(v) = get_f64(p, "high_soft_gain_db") { cfg.high_soft_gain_db = v as f32; }
            if let Some(v) = get_f64(p, "high_bright_db") { cfg.high_bright_db = v as f32; }
            if let Some(v) = get_f64(p, "peak_limit") { cfg.peak_limit = v as f32; }
            if let Some(v) = get_i64(p, "fill") { cfg.fill = v as usize; }
        }
        cfg
    }

    /// 计算所有影响 DSP 音频结果的字段签名，用于客户端自动失效单音符缓存
    pub fn dsp_signature(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.wave_norm.hash(&mut h);
        self.loop_mode.hash(&mut h);
        self.auto_loop.hash(&mut h);
        self.auto_loop_ratio.to_bits().hash(&mut h);
        self.denoise_strength.to_bits().hash(&mut h);
        self.hpf_hz.to_bits().hash(&mut h);
        self.dyn_deharsh.to_bits().hash(&mut h);
        self.high_soft_start_midi.to_bits().hash(&mut h);
        self.high_soft_full_midi.to_bits().hash(&mut h);
        self.high_soft_harsh_db.to_bits().hash(&mut h);
        self.high_soft_gain_db.to_bits().hash(&mut h);
        self.high_bright_db.to_bits().hash(&mut h);
        self.peak_limit.to_bits().hash(&mut h);
        self.fill.hash(&mut h);
        self.origin_hop_size.hash(&mut h);
        h.finish()
    }

    /// 将当前 processing 参数写回 config.yaml，保留其他段落与注释结构
    pub fn save_processing_to_yaml(&self, dir: &Path) -> Result<(), String> {
        let path = dir.join("config.yaml");
        let entries: Vec<(&str, String)> = vec![
            ("wave_norm", format!("{}", self.wave_norm)),
            ("loop_mode", format!("{}", self.loop_mode)),
            ("auto_loop", format!("{}", self.auto_loop)),
            ("auto_loop_ratio", format!("{:.3}", self.auto_loop_ratio)),
            ("denoise_strength", format!("{:.3}", self.denoise_strength)),
            ("hpf_hz", format!("{:.1}", self.hpf_hz)),
            ("dyn_deharsh", format!("{:.3}", self.dyn_deharsh)),
            ("high_soft_start_midi", format!("{:.1}", self.high_soft_start_midi)),
            ("high_soft_full_midi", format!("{:.1}", self.high_soft_full_midi)),
            ("high_soft_harsh_db", format!("{:.2}", self.high_soft_harsh_db)),
            ("high_soft_gain_db", format!("{:.2}", self.high_soft_gain_db)),
            ("high_bright_db", format!("{:.2}", self.high_bright_db)),
            ("peak_limit", format!("{:.3}", self.peak_limit)),
            ("fill", format!("{}", self.fill)),
        ];

        let existing = std::fs::read_to_string(&path).unwrap_or_default();
        if existing.trim().is_empty() {
            let mut out = String::from("processing:\n");
            for (k, v) in &entries {
                out.push_str(&format!("  {k}: {v}\n"));
            }
            return std::fs::write(&path, out).map_err(|e| format!("写入 config.yaml 失败: {e}"));
        }

        let newline = if existing.contains("\r\n") { "\r\n" } else { "\n" };
        let mut lines: Vec<String> = existing.lines().map(|l| l.to_string()).collect();
        let mut in_proc = false;
        let mut saw_proc = false;
        let mut updated: Vec<bool> = vec![false; entries.len()];
        let mut insert_idx = lines.len();

        for (idx, line) in lines.iter_mut().enumerate() {
            let trimmed = line.trim();
            if !line.starts_with(' ') && !line.starts_with('\t') && !trimmed.is_empty() && !trimmed.starts_with('#') {
                if in_proc {
                    insert_idx = idx;
                    in_proc = false;
                }
                if trimmed == "processing:" || trimmed.starts_with("processing:") {
                    in_proc = true;
                    saw_proc = true;
                    insert_idx = idx + 1;
                }
                continue;
            }
            if in_proc {
                insert_idx = idx + 1;
                if let Some((key_part, _)) = trimmed.split_once(':') {
                    let key = key_part.trim();
                    if let Some(pos) = entries.iter().position(|(ek, _)| *ek == key) {
                        let indent: String = line.chars().take_while(|c| *c == ' ' || *c == '\t').collect();
                        let indent = if indent.is_empty() { "  ".to_string() } else { indent };
                        *line = format!("{indent}{key}: {}", entries[pos].1);
                        updated[pos] = true;
                    }
                }
            }
        }

        if !saw_proc {
            lines.push("processing:".to_string());
            for (k, v) in &entries {
                lines.push(format!("  {k}: {v}"));
            }
        } else {
            let mut extra = Vec::new();
            for (i, (k, v)) in entries.iter().enumerate() {
                if !updated[i] {
                    extra.push(format!("  {k}: {v}"));
                }
            }
            if !extra.is_empty() {
                for (offset, nl) in extra.into_iter().enumerate() {
                    lines.insert(insert_idx + offset, nl);
                }
            }
        }

        let mut out = lines.join(newline);
        out.push_str(newline);
        std::fs::write(&path, out).map_err(|e| format!("写入 config.yaml 失败: {e}"))
    }
}
