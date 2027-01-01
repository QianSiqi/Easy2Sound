use std::path::{Path, PathBuf};
use std::time::Instant;

use easy2sound::audio::{save_wav_16, save_wav_stereo_16, load_wav_mono};
use easy2sound::e2s::parse_e2s_file;
use easy2sound::renderer::Renderer;

fn find_file<P: AsRef<Path>>(rel: P) -> Option<PathBuf> {
    let rel_p = rel.as_ref();
    let mut candidates = vec![
        PathBuf::from(rel_p),
        PathBuf::from("src").join(rel_p),
        PathBuf::from("..").join(rel_p),
        PathBuf::from("..").join("..").join(rel_p),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(rel_p));
            candidates.push(dir.join("..").join(rel_p));
        }
    }
    for c in &candidates {
        if c.exists() {
            return Some(c.clone());
        }
    }
    None
}

fn find_singer_dir(singer_name: &str) -> PathBuf {
    let clean_name = Path::new(singer_name)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "teto_roma_vcv-TIFA".to_string());

    let mut bases = vec![
        PathBuf::from("."),
        PathBuf::from("src"),
        PathBuf::from(".."),
        PathBuf::from("..").join(".."),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            bases.push(p.to_path_buf());
            bases.push(p.join(".."));
            bases.push(p.join("..").join(".."));
            bases.push(p.join("..").join("..").join(".."));
        }
    }

    for base in &bases {
        for name in &[singer_name, &clean_name, "teto_roma_vcv-TIFA", "teto_roma"] {
            let direct = base.join(name);
            if direct.join("onnx").join("model_meta.json").exists() || direct.join("model_meta.json").exists() {
                return direct;
            }
            let candidate_dirs = [
                base.join("Singers").join(name),
                base.join("checkpoints").join(name),
                base.join("ai").join("checkpoints").join(name),
                base.join("python").join("ai").join("checkpoints").join(name),
                base.join("python").join("checkpoints").join(name),
                base.join("src").join("checkpoints").join(name),
                base.join("src").join("ai").join("checkpoints").join(name),
                base.join("src").join("python").join("ai").join("checkpoints").join(name),
            ];
            for cand in &candidate_dirs {
                if cand.join("onnx").join("model_meta.json").exists() || cand.join("model_meta.json").exists() {
                    return cand.clone();
                }
            }
        }
    }
    PathBuf::from("checkpoints").join("teto_roma_vcv-TIFA")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Easy2Sound Native Rust Engine");
        eprintln!("Usage: read_e2s <path.e2s> [output.wav]");
        std::process::exit(1);
    }

    let input_path = &args[1];
    let output_path = if args.len() >= 3 {
        args[2].clone()
    } else {
        std::fs::create_dir_all("tmp").ok();
        "tmp/out.wav".to_string()
    };

    println!("----------------------------");
    println!("Reading e2s: {}", input_path);
    let project = match parse_e2s_file(input_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[ERROR] Failed to read e2s file {input_path}: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "[info] project loaded: {} notes, tempo={}, resampler={}, singer={}",
        project.notes.len(),
        project.tempo,
        project.resampler,
        project.singer
    );

    let singer_dir = find_singer_dir(&project.singer);
    println!("[ai] singer model path: {}", singer_dir.display());

    let vocoder_path = find_file(r"pc_nsf_hifigan_44.1k_hop512_128bin_2025.02\model.onnx")
        .or_else(|| find_file("model.onnx"))
        .unwrap_or_else(|| {
            PathBuf::from(r"src\pc_nsf_hifigan_44.1k_hop512_128bin_2025.02\model.onnx")
        });

    if !vocoder_path.exists() {
        eprintln!("[ERROR] Vocoder model not found at {}", vocoder_path.display());
        std::process::exit(1);
    }
    println!("[ai] vocoder model: {}", vocoder_path.display());

    let t0 = Instant::now();
    let renderer = match Renderer::new(&singer_dir, &vocoder_path, true) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[ERROR] Failed to initialize neural renderer: {e}");
            std::process::exit(1);
        }
    };

    println!("[ai] rendering {} notes across {} tracks...", project.notes.len(), project.tracks.len());
    let t_render = Instant::now();
    let (wav, channels) = match (|| -> Result<(Vec<f32>, u16), String> {
        if project.tracks.is_empty() { return Ok((renderer.render_notes(&project.notes, project.tempo)?, 1)); }
        let any_solo = project.tracks.iter().any(|t| t.solo);
        let mut rendered = Vec::new();
        let mut max_len = 0usize;
        for track in project.tracks.iter().filter(|t| !t.mute && (!any_solo || t.solo)) {
            let samples = if let Some(file) = &track.file {
                let path = if file.is_absolute() { file.clone() } else { std::path::Path::new(input_path).parent().unwrap_or(std::path::Path::new(".")).join(file) };
                let (audio, sr) = load_wav_mono(path).map_err(|e| e.to_string())?;
                if sr != renderer.neural.sample_rate as u32 { return Err(format!("audio track sample rate {sr} does not match renderer")); }
                audio
            } else { renderer.render_notes(&track.notes, project.tempo)? };
            let start = (track.offset_ms.max(0.0) * renderer.neural.sample_rate as f32 / 1000.0) as usize;
            max_len = max_len.max(start + samples.len());
            rendered.push((samples, start, track.volume, track.pan));
        }
        let mut stereo = vec![[0.0f32; 2]; max_len];
        for (samples, start, volume, pan) in rendered {
            let pan = pan.clamp(-1.0, 1.0);
            let left = volume * (1.0 - pan).sqrt() * 0.7071;
            let right = volume * (1.0 + pan).sqrt() * 0.7071;
            for (i, sample) in samples.into_iter().enumerate() { stereo[start + i][0] += sample * left; stereo[start + i][1] += sample * right; }
        }
        let peak = stereo.iter().flat_map(|f| f.iter()).fold(0.0f32, |p, s| p.max(s.abs()));
        if peak > 0.98 { let gain = 0.98 / peak; for frame in &mut stereo { frame[0] *= gain; frame[1] *= gain; } }
        Ok((stereo.into_iter().flatten().collect(), 2))
    })() {
        Ok(w) => w,
        Err(e) => {
            eprintln!("[ERROR] Synthesis failed: {e}");
            std::process::exit(1);
        }
    };

    let dur_s = wav.len() as f32 / renderer.neural.sample_rate as f32 / channels as f32;
    println!(
        "[ai] synthesis finished: {:.2}s audio in {:.2}s (RTF: {:.3})",
        dur_s,
        t_render.elapsed().as_secs_f32(),
        t_render.elapsed().as_secs_f32() / dur_s.max(0.01)
    );

    let save_result = if channels == 2 {
        let frames: Vec<[f32; 2]> = wav.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        save_wav_stereo_16(&output_path, &frames, renderer.neural.sample_rate as u32)
    } else { save_wav_16(&output_path, &wav, renderer.neural.sample_rate as u32) };
    if let Err(e) = save_result {
        eprintln!("[ERROR] Failed to save wav to {output_path}: {e}");
        std::process::exit(1);
    }

    println!("[ai] rendered -> {} (total time: {:.2}s)", output_path, t0.elapsed().as_secs_f32());
}
