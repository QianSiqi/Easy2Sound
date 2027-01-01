use std::path::Path;
use easy2sound::wavtool::concatenate_wavs;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Easy2Sound Wavtool");
        eprintln!("Usage: wavtool <out.wav> <in1.wav> <in2.wav> ... [crossfades...]");
        std::process::exit(1);
    }

    let out_file = &args[1];
    let mut in_files = Vec::new();
    let mut crossfades = Vec::new();

    for arg in &args[2..] {
        if let Ok(cf) = arg.parse::<f32>() {
            crossfades.push(cf);
        } else {
            in_files.push(Path::new(arg));
        }
    }

    println!("Concatenating {} audio files -> {}", in_files.len(), out_file);
    if let Err(e) = concatenate_wavs(&in_files, &crossfades, Path::new(out_file)) {
        eprintln!("[ERROR] wavtool failed: {e}");
        std::process::exit(1);
    }
    println!("wavtool finished -> {}", out_file);
}
