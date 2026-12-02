use crate::i18n::Strings;
use crate::models::{is_model_installed, model_spec, models_root_dir, remove_model};
use crate::theme::{Palette, badge, card_frame};
use crate::types::{ModelId, UiLang};
use eframe::egui;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct ActiveDownload {
    pub model_id: ModelId,
    pub file_name: String,
    pub fraction: f32,
    pub mb_done: f32,
    pub mb_total: f32,
}

pub enum ModelManagerAction {
    None,
    StartDownload(ModelId),
    CancelDownload,
}

/// Render the local AI Model Manager modal window.
pub fn draw_model_manager(
    ctx: &egui::Context,
    open: &mut bool,
    ui_lang: UiLang,
    s: &Strings,
    active_download: Option<&ActiveDownload>,
    installed_cache: &mut HashMap<ModelId, bool>,
) -> ModelManagerAction {
    let mut action = ModelManagerAction::None;
    let mut keep_open = *open;

    egui::Window::new(s.model_manager_title)
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .default_width(600.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(models_root_dir().display().to_string())
                        .small()
                        .monospace()
                        .color(Palette::TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(s.open_models_folder).clicked() {
                        let root = models_root_dir();
                        let _ = std::fs::create_dir_all(&root);
                        crate::media::open_external(&root.to_string_lossy());
                    }
                });
            });
            ui.add_space(6.0);

            egui::ScrollArea::vertical()
                .max_height(460.0)
                .show(ui, |ui| {
                    for id in ModelId::ALL {
                        let spec = model_spec(id);
                        let installed = *installed_cache
                            .entry(id)
                            .or_insert_with(|| is_model_installed(id));
                        let is_downloading =
                            active_download.is_some_and(|d| d.model_id == id);

                        card_frame().show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(spec.name)
                                                .strong()
                                                .size(14.0)
                                                .color(Palette::TEXT_PRIMARY),
                                        );
                                        badge(ui, spec.size_label, Palette::ACCENT_INDIGO);
                                        if installed {
                                            badge(ui, s.installed, Palette::ACCENT_EMERALD);
                                        } else {
                                            badge(ui, s.not_installed, Palette::TEXT_MUTED);
                                        }
                                    });
                                    let desc = match ui_lang {
                                        UiLang::Es => spec.role_es,
                                        UiLang::En => spec.role_en,
                                    };
                                    ui.label(
                                        egui::RichText::new(desc)
                                            .size(12.0)
                                            .color(Palette::TEXT_MUTED),
                                    );
                                });

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if is_downloading {
                                            if ui.button(s.cancel).clicked() {
                                                action = ModelManagerAction::CancelDownload;
                                            }
                                        } else if installed {
                                            if ui.button(s.delete_model).clicked() {
                                                let _ = remove_model(id);
                                                installed_cache.insert(id, false);
                                            }
                                        } else {
                                            let busy = active_download.is_some();
                                            let btn = egui::Button::new(
                                                egui::RichText::new(s.download).strong(),
                                            )
                                            .fill(Palette::ACCENT_INDIGO);
                                            if ui.add_enabled(!busy, btn).clicked() {
                                                action = ModelManagerAction::StartDownload(id);
                                            }
                                        }
                                    },
                                );
                            });

                            if let Some(dl) = active_download.filter(|d| d.model_id == id) {
                                ui.add_space(4.0);
                                ui.add(
                                    egui::ProgressBar::new(dl.fraction)
                                        .text(format!(
                                            "{}: {} ({:.1} / {:.1} MB)",
                                            s.downloading, dl.file_name, dl.mb_done, dl.mb_total
                                        ))
                                        .animate(true),
                                );
                            }
                        });
                        ui.add_space(6.0);
                    }
                });
        });

    *open = keep_open;
    action
}
