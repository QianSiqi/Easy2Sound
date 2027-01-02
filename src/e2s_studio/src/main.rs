#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod audio;
mod audio_track;
mod autopitch;
mod i18n;
mod install;
mod midi;
mod paramlane;
mod phonemizer;
mod pianoroll;
mod project;
mod synth;
mod theme;
mod tracks_panel;
mod update;
mod voicebank;

use eframe::egui;

fn install_panic_logger() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = format!(
            "[Easy2Sound Studio PANIC] {:?}\ninfo: {info}\nbacktrace:\n{}\n---\n",
            std::time::SystemTime::now(),
            std::backtrace::Backtrace::force_capture()
        );
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let p = dir.join("e2s_crash.log");
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                    let _ = f.write_all(msg.as_bytes());
                }
            }
        }
        prev(info);
    }));
}

fn main() -> eframe::Result<()> {
    install_panic_logger();
    let icon_image = image::load_from_memory(include_bytes!("../assets/easy2sound_studio.png"))
        .expect("failed to load Studio window icon")
        .into_rgba8();
    let (icon_width, icon_height) = icon_image.dimensions();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Easy2Sound Studio")
            .with_icon(egui::IconData {
                rgba: icon_image.into_raw(),
                width: icon_width,
                height: icon_height,
            })
            .with_inner_size([1520.0, 920.0])
            .with_min_inner_size([1080.0, 680.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Easy2Sound Studio",
        options,
        Box::new(|cc| Ok(Box::new(app::StudioApp::new(cc)))),
    )
}
