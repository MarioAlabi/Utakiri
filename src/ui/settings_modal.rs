use crate::i18n::Strings;
use crate::secrets::{
    SecretKind, delete_secret, get_stored_secret, is_env_override, keyring_available, set_secret,
};
use crate::theme::{Palette, badge, card_frame};
use crate::types::{DetectionConfig, ModelId, UiLang, WebSearchProvider};
use eframe::egui;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    #[default]
    Detection,
    Homelab,
    Cloud,
}

#[derive(Default)]
pub struct SettingsModalState {
    pub active_tab: SettingsTab,
    pub gemini_key_draft: String,
    pub brave_key_draft: String,
    pub serper_key_draft: String,
    pub keyring_status: Option<Result<(), String>>,
    pub stored_flags: [bool; 3],
    pub secret_notice: Option<String>,
    pub conn_status: Option<Result<String, String>>,
    pub conn_testing: bool,
    pub ollama_models: Vec<String>,
    pub ollama_models_url: Option<String>,
    loaded: bool,
}

impl SettingsModalState {
    pub fn refresh_secrets(&mut self) {
        self.keyring_status = Some(keyring_available());
        for (idx, kind) in SecretKind::ALL.iter().enumerate() {
            self.stored_flags[idx] = get_stored_secret(*kind).ok().flatten().is_some();
        }
        self.loaded = true;
    }

    pub fn ensure_loaded(&mut self) {
        if !self.loaded {
            self.refresh_secrets();
        }
    }
}

pub enum SettingsModalAction {
    None,
    Changed,
    TestOllama { url: String, model: String },
    DetectOllamaModels { url: String },
    TestSearxng { url: String },
}

/// Draw the 3-tab Advanced Settings modal (`⚙ Ajustes / Settings`).
pub fn draw_settings_modal(
    ctx: &egui::Context,
    open: &mut bool,
    ui_lang: UiLang,
    s: &Strings,
    cfg: &mut DetectionConfig,
    state: &mut SettingsModalState,
) -> SettingsModalAction {
    state.ensure_loaded();
    let mut action = SettingsModalAction::None;
    let mut keep_open = *open;

    egui::Window::new(s.settings_modal_title)
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .default_width(640.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                for (tab, label) in [
                    (SettingsTab::Detection, s.tab_detection),
                    (SettingsTab::Homelab, s.tab_homelab),
                    (SettingsTab::Cloud, s.tab_cloud),
                ] {
                    ui.selectable_value(&mut state.active_tab, tab, egui::RichText::new(label).strong());
                }
            });
            ui.separator();
            ui.add_space(4.0);

            egui::ScrollArea::vertical()
                .max_height(460.0)
                .show(ui, |ui| match state.active_tab {
                    SettingsTab::Detection => {
                        if draw_detection_tab(ui, s, cfg) {
                            action = SettingsModalAction::Changed;
                        }
                    }
                    SettingsTab::Homelab => {
                        let tab_action = draw_homelab_tab(ui, ui_lang, s, cfg, state);
                        if !matches!(tab_action, SettingsModalAction::None) {
                            action = tab_action;
                        }
                    }
                    SettingsTab::Cloud => {
                        if draw_cloud_tab(ui, s, cfg, state) {
                            action = SettingsModalAction::Changed;
                        }
                    }
                });
        });

    *open = keep_open;
    action
}

fn draw_detection_tab(ui: &mut egui::Ui, s: &Strings, cfg: &mut DetectionConfig) -> bool {
    let mut changed = false;

    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(s.whisper_model).strong());
            egui::ComboBox::from_id_salt("modal_whisper_tier")
                .selected_text(match cfg.whisper_model {
                    ModelId::WhisperBase => "Base (148 MB)",
                    ModelId::WhisperSmall => "Small q5 (190 MB)",
                    ModelId::WhisperLargeV3Turbo => "Large-v3-Turbo q5 (574 MB)",
                    _ => "Small q5",
                })
                .show_ui(ui, |ui| {
                    for tier in ModelId::WHISPER_TIERS {
                        let lbl = match tier {
                            ModelId::WhisperBase => "Base (148 MB)",
                            ModelId::WhisperSmall => "Small q5 (190 MB)",
                            ModelId::WhisperLargeV3Turbo => "Large-v3-Turbo q5 (574 MB)",
                            _ => "",
                        };
                        changed |= ui.selectable_value(&mut cfg.whisper_model, tier, lbl).changed();
                    }
                });
        });

        ui.add_space(6.0);
        ui.label(egui::RichText::new(s.pass_mode_label).strong());
        if ui
            .radio(cfg.fast_pass, s.pass_fast_label)
            .clicked()
        {
            cfg.fast_pass = true;
            changed = true;
        }
        ui.label(egui::RichText::new(format!("   {}", s.pass_fast_desc)).small().color(Palette::TEXT_MUTED));

        if ui
            .radio(!cfg.fast_pass, s.pass_always_label)
            .clicked()
        {
            cfg.fast_pass = false;
            changed = true;
        }
        ui.label(egui::RichText::new(format!("   {}", s.pass_always_desc)).small().color(Palette::TEXT_MUTED));

        ui.add_space(6.0);
        changed |= ui.checkbox(&mut cfg.isolate_vocals, s.isolate_vocals).changed();
        changed |= ui.checkbox(&mut cfg.auto_identify, s.auto_identify).changed();
        changed |= ui.checkbox(&mut cfg.use_lrclib, s.use_lrclib).changed();
        changed |= ui.checkbox(&mut cfg.translate_titles, s.translate_titles).changed();
    });

    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        egui::Grid::new("modal_seg_sliders").num_columns(2).show(ui, |ui| {
            ui.label(s.music_threshold);
            changed |= ui
                .add(egui::Slider::new(&mut cfg.music_threshold, 0.15..=0.75))
                .changed();
            ui.end_row();

            ui.label(s.min_song_secs);
            changed |= ui
                .add(egui::Slider::new(&mut cfg.min_song_secs, 20.0..=120.0))
                .changed();
            ui.end_row();

            ui.label(s.max_gap_secs);
            changed |= ui
                .add(egui::Slider::new(&mut cfg.max_gap_secs, 3.0..=30.0))
                .changed();
            ui.end_row();

            ui.label(s.probe_offset);
            changed |= ui
                .add(egui::Slider::new(&mut cfg.lyric_probe_offset_secs, 0.0..=60.0))
                .changed();
            ui.end_row();
        });
    });

    changed
}

fn draw_homelab_tab(
    ui: &mut egui::Ui,
    ui_lang: UiLang,
    s: &Strings,
    cfg: &mut DetectionConfig,
    state: &mut SettingsModalState,
) -> SettingsModalAction {
    let mut changed = false;
    let mut action = SettingsModalAction::None;

    if state.ollama_models_url.is_none() && !state.conn_testing {
        state.ollama_models_url = Some(cfg.ollama_url.trim().to_string());
        state.conn_testing = true;
        action = SettingsModalAction::DetectOllamaModels {
            url: cfg.ollama_url.clone(),
        };
    }

    card_frame().show(ui, |ui| {
        changed |= ui.checkbox(&mut cfg.use_ollama, s.use_ollama).changed();
        ui.add_space(4.0);
        egui::Grid::new("ollama_grid").num_columns(2).show(ui, |ui| {
            ui.label(s.ollama_url_label);
            ui.horizontal(|ui| {
                let url_resp = ui.add(
                    egui::TextEdit::singleline(&mut cfg.ollama_url)
                        .hint_text("127.0.0.1:11434 / 192.168.110.200:11434")
                        .desired_width(240.0),
                );
                if url_resp.changed() {
                    changed = true;
                }
                if url_resp.lost_focus()
                    && state.ollama_models_url.as_deref() != Some(cfg.ollama_url.trim())
                    && !state.conn_testing
                {
                    state.ollama_models_url = Some(cfg.ollama_url.trim().to_string());
                    state.conn_testing = true;
                    action = SettingsModalAction::DetectOllamaModels {
                        url: cfg.ollama_url.clone(),
                    };
                }
                if ui
                    .add_enabled(!state.conn_testing, egui::Button::new(s.detect_models_btn))
                    .clicked()
                {
                    state.conn_testing = true;
                    state.conn_status = None;
                    action = SettingsModalAction::TestOllama {
                        url: cfg.ollama_url.clone(),
                        model: cfg.ollama_model.clone(),
                    };
                }
            });
            ui.end_row();

            ui.label(s.ollama_model_label);
            ui.horizontal(|ui| {
                let selected_label = if cfg.ollama_model == "qwen3.5:9b" {
                    format!("★ {} ({})", cfg.ollama_model, s.recommended_badge)
                } else {
                    cfg.ollama_model.clone()
                };

                egui::ComboBox::from_id_salt("ollama_model_select")
                    .selected_text(selected_label)
                    .width(240.0)
                    .show_ui(ui, |ui| {
                        let rec = "qwen3.5:9b".to_string();
                        if !state.ollama_models.iter().any(|m| m == &rec) {
                            let lbl = format!("★ qwen3.5:9b ({})", s.recommended_badge);
                            if ui
                                .selectable_value(&mut cfg.ollama_model, rec.clone(), lbl)
                                .changed()
                            {
                                changed = true;
                            }
                        }
                        for m in &state.ollama_models {
                            let lbl = if m == "qwen3.5:9b" {
                                format!("★ {m} ({})", s.recommended_badge)
                            } else {
                                m.clone()
                            };
                            if ui
                                .selectable_value(&mut cfg.ollama_model, m.clone(), lbl)
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });

                ui.add(
                    egui::TextEdit::singleline(&mut cfg.ollama_model)
                        .hint_text("qwen3.5:9b")
                        .desired_width(120.0),
                )
                .changed()
                .then(|| changed = true);
            });
            ui.end_row();
        });
    });

    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(s.web_provider_label).strong());
            egui::ComboBox::from_id_salt("web_search_provider")
                .selected_text(cfg.web_search_provider.label(ui_lang))
                .show_ui(ui, |ui| {
                    for prov in WebSearchProvider::ALL {
                        changed |= ui
                            .selectable_value(
                                &mut cfg.web_search_provider,
                                prov,
                                prov.label(ui_lang),
                            )
                            .changed();
                    }
                });
        });

        match cfg.web_search_provider {
            WebSearchProvider::Builtin => {}
            WebSearchProvider::Searxng => {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(s.searxng_url_label);
                    changed |= ui
                        .add(
                            egui::TextEdit::singleline(&mut cfg.searxng_url)
                                .hint_text("192.168.110.200:8888 / https://...")
                                .desired_width(250.0),
                        )
                        .changed();
                    if ui
                        .add_enabled(!state.conn_testing, egui::Button::new(s.test_conn_btn))
                        .clicked()
                    {
                        state.conn_testing = true;
                        state.conn_status = None;
                        action = SettingsModalAction::TestSearxng {
                            url: cfg.searxng_url.clone(),
                        };
                    }
                });
            }
            WebSearchProvider::Brave => {
                ui.add_space(4.0);
                draw_secret_editor(ui, s, SecretKind::BraveApiKey, state);
            }
            WebSearchProvider::Serper => {
                ui.add_space(4.0);
                draw_secret_editor(ui, s, SecretKind::SerperApiKey, state);
            }
        }
    });

    if let Some(res) = &state.conn_status {
        ui.add_space(6.0);
        match res {
            Ok(msg) => {
                ui.label(egui::RichText::new(msg).small().color(Palette::ACCENT_EMERALD));
            }
            Err(err) => {
                ui.label(egui::RichText::new(err).small().color(Palette::ACCENT_CORAL));
            }
        }
    }

    if matches!(action, SettingsModalAction::None) && changed {
        SettingsModalAction::Changed
    } else {
        action
    }
}

fn draw_cloud_tab(
    ui: &mut egui::Ui,
    s: &Strings,
    cfg: &mut DetectionConfig,
    state: &mut SettingsModalState,
) -> bool {
    let mut changed = false;

    card_frame().show(ui, |ui| {
        changed |= ui.checkbox(&mut cfg.use_gemini, s.gemini_enable_label).changed();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(s.gemini_model_label);
            changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut cfg.gemini_model)
                        .hint_text("gemini-2.5-flash")
                        .desired_width(240.0),
                )
                .changed();
        });
        changed |= ui
            .checkbox(&mut cfg.gemini_send_audio, s.gemini_audio_label)
            .changed();

        ui.add_space(6.0);
        match &state.keyring_status {
            Some(Ok(())) => {
                badge(ui, s.keyring_ok, Palette::ACCENT_EMERALD);
            }
            Some(Err(err)) => {
                badge(ui, &format!("{}: {err}", s.keyring_missing), Palette::ACCENT_AMBER);
            }
            None => {}
        }

        ui.add_space(6.0);
        draw_secret_editor(ui, s, SecretKind::GeminiApiKey, state);
        if let Some(note) = &state.secret_notice {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(note).small().color(Palette::ACCENT_CYAN));
        }
    });

    changed
}

fn draw_secret_editor(
    ui: &mut egui::Ui,
    s: &Strings,
    kind: SecretKind,
    state: &mut SettingsModalState,
) {
    let idx = match kind {
        SecretKind::GeminiApiKey => 0,
        SecretKind::BraveApiKey => 1,
        SecretKind::SerperApiKey => 2,
    };
    let stored = state.stored_flags[idx];
    let env_on = is_env_override(kind);

    ui.horizontal(|ui| {
        ui.label(format!("{} ({}):", s.api_key_label, kind.env_var()));
        if env_on {
            badge(ui, s.key_env_badge, Palette::ACCENT_CYAN);
        } else if stored {
            badge(ui, s.key_saved_badge, Palette::ACCENT_EMERALD);
        } else {
            badge(ui, s.key_not_set_badge, Palette::TEXT_MUTED);
        }
    });

    let draft = match kind {
        SecretKind::GeminiApiKey => &mut state.gemini_key_draft,
        SecretKind::BraveApiKey => &mut state.brave_key_draft,
        SecretKind::SerperApiKey => &mut state.serper_key_draft,
    };

    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(draft)
                .password(true)
                .hint_text("••••••••••••")
                .desired_width(260.0),
        );
        if ui
            .add_enabled(!draft.trim().is_empty(), egui::Button::new(s.save_keyring_btn))
            .clicked()
        {
            match set_secret(kind, draft) {
                Ok(()) => {
                    draft.clear();
                    state.stored_flags[idx] = true;
                    state.secret_notice = Some(format!("{} -> Keyring OK", kind.env_var()));
                }
                Err(err) => {
                    state.secret_notice = Some(format!("Keyring error: {err}"));
                }
            }
        }
        if ui
            .add_enabled(stored, egui::Button::new(s.clear_keyring_btn))
            .clicked()
        {
            match delete_secret(kind) {
                Ok(()) => {
                    state.stored_flags[idx] = false;
                    state.secret_notice = Some(format!("{} removed", kind.env_var()));
                }
                Err(err) => {
                    state.secret_notice = Some(format!("Keyring error: {err}"));
                }
            }
        }
    });
}
