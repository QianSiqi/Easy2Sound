use std::path::Path;
use easy2sound::oto2textgrid::{parse_oto_ini, write_textgrid_file};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Easy2Sound OTO to TextGrid Converter");
        eprintln!("Usage: oto2textgrid <oto.ini> <output_dir>");
        std::process::exit(1);
    }

    let input_path = Path::new(&args[1]);
    let output_dir = Path::new(&args[2]);
    std::fs::create_dir_all(output_dir).ok();

    println!("Parsing OTO: {}", input_path.display());
    let groups = match parse_oto_ini(input_path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[ERROR] Failed to parse {}: {e}", input_path.display());
            std::process::exit(1);
        }
    };

    let mut count = 0;
    for (filename, entries) in &groups {
        let stem = Path::new(filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(filename);
        let out_path = output_dir.join(format!("{}.TextGrid", stem));

        let mut intervals = Vec::new();
        let mut max_time = 0.0f32;

        for entry in entries {
            let start = entry.offset / 1000.0;
            let end = (entry.offset + entry.consonant.max(100.0)) / 1000.0;
            intervals.push((start, end, entry.alias.clone()));
            if end > max_time {
                max_time = end;
            }
        }

        if let Ok(_) = write_textgrid_file(&out_path, &intervals, max_time.max(0.5)) {
            count += 1;
        }
    }

    println!("Wrote {} TextGrid files into {}", count, output_dir.display());
}
