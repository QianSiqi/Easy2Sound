use std::path::Path;
use easy2sound::e2s::write_e2s_file;
use easy2sound::midi::parse_midi_to_e2s;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Easy2Sound MIDI to E2S Converter");
        eprintln!("Usage: midi2e2s <input.mid> [output.e2s] [--lyrics <text_or_file>]");
        std::process::exit(1);
    }

    let input_path = Path::new(&args[1]);
    let output_path = if args.len() >= 3 && !args[2].starts_with('-') {
        args[2].clone()
    } else {
        input_path.with_extension("e2s").to_string_lossy().into_owned()
    };

    let mut lyrics_override: Option<Vec<String>> = None;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--lyrics" && i + 1 < args.len() {
            let lyr_arg = &args[i + 1];
            if Path::new(lyr_arg).is_file() {
                if let Ok(content) = std::fs::read_to_string(lyr_arg) {
                    lyrics_override = Some(content.split_whitespace().map(|s| s.to_string()).collect());
                }
            } else {
                lyrics_override = Some(lyr_arg.split_whitespace().map(|s| s.to_string()).collect());
            }
            i += 1;
        }
        i += 1;
    }

    println!("Converting MIDI: {} -> {}", input_path.display(), output_path);
    match parse_midi_to_e2s(input_path, lyrics_override.as_deref()) {
        Ok(project) => {
            if let Err(e) = write_e2s_file(&output_path, &project) {
                eprintln!("[ERROR] Failed to write {output_path}: {e}");
                std::process::exit(1);
            }
            println!("Converted {} notes to {}", project.notes.len(), output_path);
        }
        Err(e) => {
            eprintln!("[ERROR] Failed to convert MIDI: {e}");
            std::process::exit(1);
        }
    }
}
