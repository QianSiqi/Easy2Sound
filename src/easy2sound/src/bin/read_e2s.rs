use std::path::{Path, PathBuf};
use std::time::Instant;

use easy2sound::audio::save_wav_16;
use easy2sound::e2s::parse_e2s_file;
use easy2sound::renderer::Renderer;

fn find_file<P: AsRef<Path>>(rel: P) -> Option<PathBuf> {
    let rel_p = rel.as_ref();
    let candidates = [
        PathBuf::from(rel_p),
        PathBuf::from("src").join(rel_p),
        PathBuf::from("..").join(rel_p),
        PathBuf::from(r"..\..").join(rel_p),
    ];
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
        PathBuf::from(r"..\.."),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            bases.push(p.to_path_buf());
            bases.push(p.join(".."));
            bases.push(p.join(r"..\.."));
            bases.push(p.join(r"..\..\.."));
        }
    }

    for base in &bases {
        for name in &[singer_name, &clean_name, "teto_roma_vcv-TIFA", "teto_roma"] {
            let direct = base.join(name);
            if direct.join("onnx").join("model_meta.json").exists() || direct.join("model_meta.json").exists() {
                return direct;
            }
            let candidate_dirs = [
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

    println!("[ai] rendering {} notes...", project.notes.len());
    let t_render = Instant::now();
    let wav = match renderer.render_notes(&project.notes, project.tempo) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("[ERROR] Synthesis failed: {e}");
            std::process::exit(1);
        }
    };

    let dur_s = wav.len() as f32 / renderer.neural.sample_rate as f32;
    println!(
        "[ai] synthesis finished: {:.2}s audio in {:.2}s (RTF: {:.3})",
        dur_s,
        t_render.elapsed().as_secs_f32(),
        t_render.elapsed().as_secs_f32() / dur_s.max(0.01)
    );

    if let Err(e) = save_wav_16(&output_path, &wav, renderer.neural.sample_rate as u32) {
        eprintln!("[ERROR] Failed to save wav to {output_path}: {e}");
        std::process::exit(1);
    }

    println!("[ai] rendered -> {} (total time: {:.2}s)", output_path, t0.elapsed().as_secs_f32());
}
