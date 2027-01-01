use std::path::Path;
use easy2sound::oto2textgrid::make_lab_for_dir;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Easy2Sound Lab Generator");
        eprintln!("Usage: make_lab <audio_dir> <output_dir>");
        std::process::exit(1);
    }

    let input_dir = Path::new(&args[1]);
    let output_dir = Path::new(&args[2]);

    match make_lab_for_dir(input_dir, output_dir) {
        Ok(count) => {
            println!("Created {} .lab files in {}", count, output_dir.display());
        }
        Err(e) => {
            eprintln!("[ERROR] make_lab failed: {e}");
            std::process::exit(1);
        }
    }
}
