fn print_usage() {
    println!("Easy2Sound CLI Toolkit (Rust Native Edition)");
    println!("Usage: e2s <subcommand> [options]");
    println!();
    println!("Subcommands:");
    println!("  render <path.e2s> [out.wav]             Render an .e2s score to wav");
    println!("  mue2s <project.mue2s> [out.wav]         Render multi-track mue2s project");
    println!("  ust2e2s <input.ust> [output.e2s]        Convert UTAU UST to E2S format");
    println!("  midi2e2s <input.mid> [output.e2s]       Convert MIDI to E2S format");
    println!("  oto2roma <oto.ini> [output_roma.ini]    Romanize Japanese oto.ini aliases");
    println!("  wavtool <out.wav> <in1> <in2>...        Concatenate wav files with crossfade");
    println!("  make-lab <audio_dir> <output_dir>       Generate .lab labels from audio filenames");
    println!("  oto2tg <oto.ini> <output_dir>           Convert oto.ini to Praat TextGrid files");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(0);
    }

    let subcmd = &args[1];
    let sub_args: Vec<String> = args[2..].to_vec();

    let exe_dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();

    let bin_name = match subcmd.as_str() {
        "render" | "read_e2s" => "read_e2s",
        "mue2s" | "read_mue2s" => "read_mue2s",
        "ust2e2s" => "ust2e2s",
        "midi2e2s" => "midi2e2s",
        "oto2roma" | "oto_hira2roma" => "oto_hira2roma",
        "wavtool" => "wavtool",
        "make-lab" | "make_lab" => "make_lab",
        "oto2tg" | "oto2textgrid" => "oto2textgrid",
        "-h" | "--help" | "help" => {
            print_usage();
            return;
        }
        _ => {
            eprintln!("[ERROR] Unknown subcommand: {subcmd}");
            print_usage();
            std::process::exit(1);
        }
    };

    let executable = format!("{}{}", bin_name, std::env::consts::EXE_SUFFIX);
    let target_bin = exe_dir.join(&executable);
    let status = std::process::Command::new(if target_bin.exists() {
        target_bin
    } else {
        std::path::PathBuf::from(executable)
    })
    .args(&sub_args)
    .status();

    match status {
        Ok(s) => std::process::exit(s.code().unwrap_or(0)),
        Err(e) => {
            eprintln!("[ERROR] Failed to execute {bin_name}: {e}");
            std::process::exit(1);
        }
    }
}
