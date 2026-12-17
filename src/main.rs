#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai;
mod cli;
mod i18n;
mod media;
mod models;
mod secrets;
mod theme;
mod types;
mod ui;
mod video;

use eframe::egui;
use std::path::PathBuf;
use std::process::ExitCode;
use ui::UtakiriApp;

fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some("--worker-identify") {
        return ai::run_identify_worker_stdio();
    }
    if let Some(code) = cli::maybe_run_cli() {
        return code;
    }

    if let Err(err) = run_gui() {
        eprintln!("Utakiri GUI error: {err}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

fn run_gui() -> eframe::Result<()> {
    // `winit` 0.30 only implements external file drag-and-drop on X11, not Wayland.
    // Removing `WAYLAND_DISPLAY` when XWayland `DISPLAY` is available enables DnD in KDE/GNOME.
    #[cfg(target_os = "linux")]
    if std::env::var_os("WAYLAND_DISPLAY").is_some() && std::env::var_os("DISPLAY").is_some() {
        unsafe { std::env::remove_var("WAYLAND_DISPLAY") };
    }

    // `rfd` with `xdg-portal` + `tokio` uses zbus on a Tokio 1.x reactor.
    #[cfg(target_os = "linux")]
    let _rt_guard = {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Failed starting Tokio runtime");
        Box::leak(Box::new(rt)).enter()
    };

    let initial_file = std::env::args_os().nth(1).map(PathBuf::from);

    let icon = std::sync::Arc::new(egui::IconData {
        rgba: include_bytes!("../packaging/utakiri-icon.rgba").to_vec(),
        width: 64,
        height: 64,
    });

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_app_id("utakiri")
            .with_title("Utakiri — by Malabi")
            .with_icon(icon)
            .with_inner_size([1240.0, 820.0])
            .with_min_inner_size([960.0, 660.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "utakiri",
        options,
        Box::new(move |cc| {
            let mut app = UtakiriApp::new(cc);
            if let Some(path) = initial_file.clone().filter(|p| p.exists()) {
                app.load_media_file(path);
            }
            Ok(Box::new(app))
        }),
    )
}
