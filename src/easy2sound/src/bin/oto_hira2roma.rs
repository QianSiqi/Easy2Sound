use std::path::{Path, PathBuf};
use easy2sound::hira2roma::{convert_oto_ini, RomaDict};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Easy2Sound Kana to Romaji OTO Converter");
        eprintln!("Usage: oto_hira2roma <oto.ini> [output_roma.ini] [--dict <dict_path>]");
        std::process::exit(1);
    }

    let input_path = Path::new(&args[1]);
    let output_path = if args.len() >= 3 && !args[2].starts_with('-') {
        PathBuf::from(&args[2])
    } else {
        input_path.with_file_name("oto_roma.ini")
    };

    let dict_candidates = [
        PathBuf::from("hira2roma_list.txt"),
        PathBuf::from("src").join("hira2roma_list.txt"),
        PathBuf::from("..").join("hira2roma_list.txt"),
    ];

    let dict_path = dict_candidates
        .iter()
        .find(|p| p.is_file())
        .cloned()
        .unwrap_or_else(|| PathBuf::from("hira2roma_list.txt"));

    println!("Loading dictionary: {}", dict_path.display());
    let dict = match RomaDict::load_from_file(&dict_path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[ERROR] Failed to load dictionary {}: {e}", dict_path.display());
            std::process::exit(1);
        }
    };

    println!("Converting: {} -> {}", input_path.display(), output_path.display());
    match convert_oto_ini(input_path, &output_path, &dict) {
        Ok(count) => {
            println!("Done! Converted {} entries to {}", count, output_path.display());
        }
        Err(e) => {
            eprintln!("[ERROR] Conversion failed: {e}");
            std::process::exit(1);
        }
    }
}
