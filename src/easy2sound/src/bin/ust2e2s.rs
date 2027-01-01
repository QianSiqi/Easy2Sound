use std::path::Path;
use easy2sound::e2s::write_e2s_file;
use easy2sound::ust::parse_ust_to_e2s;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Easy2Sound UST to E2S Converter");
        eprintln!("Usage: ust2e2s <input.ust> [output.e2s]");
        std::process::exit(1);
    }

    let input_path = Path::new(&args[1]);
    let output_path = if args.len() >= 3 {
        args[2].clone()
    } else {
        input_path.with_extension("e2s").to_string_lossy().into_owned()
    };

    println!("Converting UST: {} -> {}", input_path.display(), output_path);
    match parse_ust_to_e2s(input_path) {
        Ok(project) => {
            if let Err(e) = write_e2s_file(&output_path, &project) {
                eprintln!("[ERROR] Failed to write {output_path}: {e}");
                std::process::exit(1);
            }
            println!("Converted {} notes to {}", project.notes.len(), output_path);
        }
        Err(e) => {
            eprintln!("[ERROR] Failed to convert UST: {e}");
            std::process::exit(1);
        }
    }
}
