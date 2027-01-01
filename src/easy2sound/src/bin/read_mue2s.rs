use std::path::{Path, PathBuf};
use easy2sound::mue2s::{mixdown_tracks, parse_mue2s};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Easy2Sound Multi-track Renderer");
        eprintln!("Usage: read_mue2s <project.mue2s> [output.wav]");
        std::process::exit(1);
    }

    let input_path = &args[1];
    let output_path = if args.len() >= 3 {
        args[2].clone()
    } else {
        std::fs::create_dir_all("tmp").ok();
        "tmp/out.wav".to_string()
    };

    println!("Reading mue2s: {}", input_path);
    let tracks = match parse_mue2s(input_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[ERROR] Failed to parse mue2s {input_path}: {e}");
            std::process::exit(1);
        }
    };

    println!("[mue2s] found {} tracks", tracks.len());

    let mut track_wavs: Vec<(PathBuf, f32)> = Vec::new();
    std::fs::create_dir_all("tmp").ok();

    for (i, trk) in tracks.iter().enumerate() {
        let track_out = PathBuf::from(format!("tmp/track_{}.wav", i));
        println!("[mue2s] rendering track {}/{} (vol={}): {}", i + 1, tracks.len(), trk.volume, trk.file.display());

        let read_e2s_name = format!("read_e2s{}", std::env::consts::EXE_SUFFIX);
        let status = std::process::Command::new(std::env::current_exe().unwrap().with_file_name(read_e2s_name))
            .arg(&trk.file)
            .arg(&track_out)
            .status();

        match status {
            Ok(s) if s.success() => {
                track_wavs.push((track_out, trk.volume));
            }
            _ => {
                eprintln!("[ERROR] Failed to render track: {}", trk.file.display());
            }
        }
    }

    println!("[mue2s] mixing down {} tracks -> {}", track_wavs.len(), output_path);
    if let Err(e) = mixdown_tracks(&track_wavs, Path::new(&output_path)) {
        eprintln!("[ERROR] Mixdown failed: {e}");
        std::process::exit(1);
    }
    println!("[mue2s] mixdown complete -> {}", output_path);
}
