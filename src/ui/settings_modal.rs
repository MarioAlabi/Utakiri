use crate::i18n::Strings;
use crate::secrets::{
    SecretKind, delete_secret, get_stored_secret, is_env_override, keyring_available, set_secret,
};
use crate::theme::{Palette, badge, card_frame};
use crate::types::{
    DetectionConfig, HardwareProbe, ModelId, PerformanceConfig, PerformanceProfile, UiLang,
    WebSearchProvider, probe_hardware, resolve_concurrency,
};
use eframe::egui;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    #[default]
    Detection,
    Performance,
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
    pub hw_probe: Option<HardwareProbe>,
    loaded: bool,
}

impl SettingsModalState {
    pub fn refresh_secrets(&mut self) {
        self.keyring_status = Some(keyring_available());
        for (idx, kind) in SecretKind::ALL.iter().enumerate() {
            self.stored_flags[idx] = get_stored_secret(*kind).ok().flatten().is_some();
        }
        self.hw_probe = Some(probe_hardware());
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
    ApplyRestartEngine,
    TestOllama { url: String, model: String },
    DetectOllamaModels { url: String },
    TestSearxng { url: String },
}

/// Draw the 4-tab Advanced Settings modal (`⚙ Ajustes / Settings`).
#[allow(clippy::too_many_arguments)]
pub fn draw_settings_modal(
    ctx: &egui::Context,
    open: &mut bool,
    ui_lang: UiLang,
    s: &Strings,
    cfg: &mut DetectionConfig,
    perf: &mut PerformanceConfig,
    state: &mut SettingsModalState,
    active_identify_gpu: Option<Option<i32>>,
) -> SettingsModalAction {
    state.ensure_loaded();
    let mut action = SettingsModalAction::None;
    let mut keep_open = *open;

    egui::Window::new(s.settings_modal_title)
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(true)
        .default_width(660.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                for (tab, label) in [
                    (SettingsTab::Detection, s.tab_detection),
                    (SettingsTab::Performance, s.tab_performance),
                    (SettingsTab::Homelab, s.tab_homelab),
                    (SettingsTab::Cloud, s.tab_cloud),
                ] {
                    ui.selectable_value(&mut state.active_tab, tab, egui::RichText::new(label).strong());
                }
            });
            ui.separator();
            ui.add_space(4.0);

            egui::ScrollArea::vertical()
                .max_height(470.0)
                .show(ui, |ui| match state.active_tab {
                    SettingsTab::Detection => {
                        if draw_detection_tab(ui, s, cfg) {
                            action = SettingsModalAction::Changed;
                        }
                    }
                    SettingsTab::Performance => {
                        let tab_action = draw_performance_tab(
                            ui,
                            ui_lang,
                            s,
                            cfg,
                            perf,
                            state,
                            active_identify_gpu,
                        );
                        if !matches!(tab_action, SettingsModalAction::None) {
                            action = tab_action;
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

fn draw_performance_tab(
    ui: &mut egui::Ui,
    ui_lang: UiLang,
    s: &Strings,
    det_cfg: &DetectionConfig,
    perf: &mut PerformanceConfig,
    state: &mut SettingsModalState,
    active_identify_gpu: Option<Option<i32>>,
) -> SettingsModalAction {
    let mut changed = false;
    let mut restart_engine = false;
    let hw = state.hw_probe.get_or_insert_with(probe_hardware).clone();

    // 1. Detected Hardware & Vulkan info
    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(s.perf_hw_title).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(s.perf_refresh_hw).clicked() {
                    state.hw_probe = Some(probe_hardware());
                }
            });
        });
        ui.add_space(4.0);

        let ram_txt = match (hw.avail_ram_mb, hw.total_ram_mb) {
            (Some(av), Some(tot)) => format!(
                "{:.1} / {:.1} GB free",
                av as f64 / 1024.0,
                tot as f64 / 1024.0
            ),
            _ => "RAM info N/A".to_string(),
        };
        ui.horizontal_wrapped(|ui| {
            badge(ui, &format!("CPU: {} threads", hw.cpu_threads), Palette::ACCENT_CYAN);
            badge(ui, &format!("RAM: {ram_txt}"), Palette::ACCENT_INDIGO);
        });

        if hw.gpus.is_empty() {
            ui.label(
                egui::RichText::new("Vulkan: no physical GPU found (CPU fallback)")
                    .small()
                    .color(Palette::ACCENT_AMBER),
            );
        } else {
            for gpu in &hw.gpus {
                ui.label(
                    egui::RichText::new(format!(
                        "Vulkan #{}: {} · VRAM {:.1} / {:.1} GB free",
                        gpu.id,
                        gpu.name,
                        gpu.free_vram_mb as f64 / 1024.0,
                        gpu.total_vram_mb as f64 / 1024.0
                    ))
                    .small()
                    .color(Palette::ACCENT_EMERALD),
                );
            }
        }
    });

    ui.add_space(6.0);

    // 2. Profile & Concurrency sliders
    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(s.perf_profile_label).strong());
            let mut chosen = perf.profile;
            egui::ComboBox::from_id_salt("perf_profile_combo")
                .selected_text(perf.profile.label(ui_lang))
                .show_ui(ui, |ui| {
                    for prof in PerformanceProfile::ALL {
                        ui.selectable_value(&mut chosen, prof, prof.label(ui_lang));
                    }
                });
            if chosen != perf.profile {
                perf.apply_profile(chosen, hw.cpu_threads);
                changed = true;
            }
        });

        ui.add_space(6.0);
        let max_cpu = hw.cpu_threads.max(1);
        egui::Grid::new("perf_sliders")
            .num_columns(2)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                if !hw.gpus.is_empty() {
                    ui.label(s.perf_vulkan_gpu);
                    let cur_lbl = match perf.vulkan_device_id {
                        None => s.perf_vulkan_auto.to_string(),
                        Some(id) => hw
                            .gpus
                            .iter()
                            .find(|g| g.id == id)
                            .map(|g| format!("#{} {}", g.id, g.name))
                            .unwrap_or_else(|| format!("#{id}")),
                    };
                    egui::ComboBox::from_id_salt("perf_gpu_combo")
                        .selected_text(cur_lbl)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_value(
                                    &mut perf.vulkan_device_id,
                                    None,
                                    s.perf_vulkan_auto,
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            for g in &hw.gpus {
                                if ui
                                    .selectable_value(
                                        &mut perf.vulkan_device_id,
                                        Some(g.id),
                                        format!("#{} {}", g.id, g.name),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                            }
                        });
                    ui.end_row();
                }

                ui.label(s.perf_cpu_prep);
                if ui
                    .add(egui::Slider::new(&mut perf.cpu_prep_threads, 1..=max_cpu))
                    .changed()
                {
                    perf.profile = PerformanceProfile::Custom;
                    changed = true;
                }
                ui.end_row();

                ui.label(s.perf_whisper_workers);
                if ui
                    .add(egui::Slider::new(&mut perf.whisper_workers, 1..=4))
                    .changed()
                {
                    perf.profile = PerformanceProfile::Custom;
                    changed = true;
                }
                ui.end_row();

                ui.label(s.perf_kim_sessions);
                let max_kim = if perf.kim_on_gpu { 2 } else { max_cpu.min(6) };
                if ui
                    .add(egui::Slider::new(&mut perf.kim_sessions, 1..=max_kim))
                    .changed()
                {
                    perf.profile = PerformanceProfile::Custom;
                    changed = true;
                }
                ui.end_row();

                ui.label(s.perf_web_workers);
                if ui
                    .add(egui::Slider::new(&mut perf.web_workers, 1..=6))
                    .changed()
                {
                    perf.profile = PerformanceProfile::Custom;
                    changed = true;
                }
                ui.end_row();

                ui.label(s.perf_export_workers);
                if ui
                    .add(egui::Slider::new(&mut perf.export_workers, 1..=max_cpu.min(8)))
                    .changed()
                {
                    perf.profile = PerformanceProfile::Custom;
                    changed = true;
                }
                ui.end_row();

                ui.label(s.perf_reserve_vram);
                if ui
                    .add(egui::Slider::new(&mut perf.min_free_vram_gb, 0.5..=6.0).step_by(0.5))
                    .changed()
                {
                    perf.profile = PerformanceProfile::Custom;
                    changed = true;
                }
                ui.end_row();

                ui.label(s.perf_reserve_ram);
                if ui
                    .add(egui::Slider::new(&mut perf.min_free_ram_gb, 1.0..=16.0).step_by(0.5))
                    .changed()
                {
                    perf.profile = PerformanceProfile::Custom;
                    changed = true;
                }
                ui.end_row();
            });

        ui.add_space(4.0);
        if ui.checkbox(&mut perf.kim_on_gpu, s.perf_kim_gpu).changed() {
            perf.profile = PerformanceProfile::Custom;
            if perf.kim_on_gpu && perf.kim_sessions > 2 {
                perf.kim_sessions = 2;
            }
            changed = true;
        }
        if ui
            .checkbox(&mut perf.cache_audio_locally, s.perf_cache_audio)
            .changed()
        {
            changed = true;
        }
        if !hw.gpus.is_empty() {
            ui.add_space(4.0);
            match active_identify_gpu {
                Some(running_gpu) => {
                    let gpu_differs = running_gpu != perf.vulkan_device_id;
                    if gpu_differs {
                        ui.label(
                            egui::RichText::new(s.perf_gpu_busy_note)
                                .small()
                                .color(Palette::ACCENT_AMBER),
                        );
                    }
                    let btn = egui::Button::new(
                        egui::RichText::new(s.perf_apply_restart_btn)
                            .strong()
                            .color(egui::Color32::WHITE),
                    )
                    .fill(if gpu_differs {
                        Palette::ACCENT_AMBER
                    } else {
                        Palette::ACCENT_INDIGO
                    });
                    if ui.add(btn).clicked() {
                        restart_engine = true;
                    }
                }
                None => {
                    ui.label(
                        egui::RichText::new(s.perf_gpu_auto_note)
                            .small()
                            .color(Palette::ACCENT_EMERALD),
                    );
                }
            }
        }
    });

    ui.add_space(6.0);

    // 3. Live Safety Budget Preview
    let plan = resolve_concurrency(perf, &hw, det_cfg.whisper_model, det_cfg.isolate_vocals);
    card_frame().show(ui, |ui| {
        let vram_col = if plan.clamped_by_vram {
            Palette::ACCENT_AMBER
        } else {
            Palette::ACCENT_EMERALD
        };
        let ram_col = if plan.clamped_by_ram {
            Palette::ACCENT_AMBER
        } else {
            Palette::ACCENT_EMERALD
        };
        let vram_budget_str = plan
            .vram_budget_mb
            .map(|b| format!("{:.1} GB", b as f64 / 1024.0))
            .unwrap_or_else(|| "N/A".to_string());
        let ram_budget_str = plan
            .ram_budget_mb
            .map(|b| format!("{:.1} GB", b as f64 / 1024.0))
            .unwrap_or_else(|| "N/A".to_string());

        ui.label(
            egui::RichText::new(format!(
                "VRAM est.: {:.1} GB / {vram_budget_str} · Whisper={} · Kim={} ({})",
                plan.est_vram_mb as f64 / 1024.0,
                plan.whisper_workers,
                plan.kim_sessions,
                if plan.kim_on_gpu { "GPU" } else { "CPU" }
            ))
            .small()
            .color(vram_col),
        );
        ui.label(
            egui::RichText::new(format!(
                "RAM est.: {:.1} GB / {ram_budget_str} · CPU prep={} · Export={}",
                plan.est_ram_mb as f64 / 1024.0,
                plan.cpu_prep_threads,
                plan.export_workers
            ))
            .small()
            .color(ram_col),
        );
        if plan.clamped_by_vram || plan.clamped_by_ram {
            let warn = if ui_lang == UiLang::Es {
                "⚠ Límite de seguridad activo: algunos hilos se ajustarán automáticamente para evitar OOM."
            } else {
                "⚠ Safety guard active: worker counts will be auto-clamped to prevent OOM."
            };
            ui.label(egui::RichText::new(warn).small().color(Palette::ACCENT_AMBER));
        }
    });

    if restart_engine {
        SettingsModalAction::ApplyRestartEngine
    } else if changed {
        SettingsModalAction::Changed
    } else {
        SettingsModalAction::None
    }
}
