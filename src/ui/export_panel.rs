use crate::i18n::Strings;
use crate::media::{build_youtube_chapters, format_song_label};
use crate::theme::{Palette, card_frame};
use crate::types::{
    AudioExportFormat, ExportConfig, ExportMode, ExportPreset, ExportResolution, NamingStyle,
    SongSegment, TargetFps, UiLang, VideoRotation, compute_target_size_plan, format_timestamp,
};
use eframe::egui;

pub enum ExportAction {
    None,
    PickOutputFolder,
    RunExport,
}

/// Draw YouTube Chapters preview + Platform Presets + Customizable Format & Export controls card.
pub fn draw_export_panel(
    ui: &mut egui::Ui,
    s: &Strings,
    ui_lang: UiLang,
    cfg: &mut ExportConfig,
    segments: &[SongSegment],
    selected_idx: Option<usize>,
    has_media: bool,
    is_busy: bool,
    copied_timer: &mut Option<std::time::Instant>,
) -> ExportAction {
    let mut action = ExportAction::None;

    card_frame().show(ui, |ui| {
        ui.label(
            egui::RichText::new(s.export_title)
                .strong()
                .size(14.5)
                .color(Palette::TEXT_PRIMARY),
        );

        ui.add_space(4.0);
        let mut chosen_preset = cfg.preset;
        egui::ComboBox::from_label(s.preset_label)
            .selected_text(cfg.preset.label(ui_lang))
            .show_ui(ui, |ui| {
                for preset in ExportPreset::ALL {
                    ui.selectable_value(&mut chosen_preset, preset, preset.label(ui_lang));
                }
            });
        if chosen_preset != cfg.preset {
            cfg.apply_preset(chosen_preset);
        }

        if cfg.preset == ExportPreset::DiscordNitro {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Nitro:")
                        .size(11.5)
                        .color(Palette::TEXT_MUTED),
                );
                let cur = cfg.target_size_mb.unwrap_or(500);
                for (lbl, mb) in [("50 MB (Basic)", 50_u32), ("500 MB (Full)", 500)] {
                    if ui.selectable_label(cur == mb, lbl).clicked() {
                        cfg.target_size_mb = Some(mb);
                    }
                }
            });
        }

        ui.add_space(4.0);
        egui::ComboBox::from_label(s.export_mode)
            .selected_text(match cfg.mode {
                ExportMode::IndividualVideoClips => s.mode_video_clips,
                ExportMode::IndividualAudioTracks => s.mode_audio_tracks,
                ExportMode::SingleSingingCutVideo => s.mode_singing_cut,
                ExportMode::ChaptersOnly => s.mode_chapters_only,
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut cfg.mode,
                    ExportMode::IndividualVideoClips,
                    s.mode_video_clips,
                );
                ui.selectable_value(
                    &mut cfg.mode,
                    ExportMode::IndividualAudioTracks,
                    s.mode_audio_tracks,
                );
                ui.selectable_value(
                    &mut cfg.mode,
                    ExportMode::SingleSingingCutVideo,
                    s.mode_singing_cut,
                );
                ui.selectable_value(
                    &mut cfg.mode,
                    ExportMode::ChaptersOnly,
                    s.mode_chapters_only,
                );
            });

        if matches!(
            cfg.mode,
            ExportMode::SingleSingingCutVideo | ExportMode::ChaptersOnly
        ) {
            ui.horizontal(|ui| {
                ui.label(s.bundle_name);
                ui.add(
                    egui::TextEdit::singleline(&mut cfg.custom_bundle_name)
                        .hint_text("Directo de X - Fecha")
                        .desired_width(f32::INFINITY),
                );
            });
        }

        match cfg.mode {
            ExportMode::IndividualVideoClips | ExportMode::SingleSingingCutVideo => {
                ui.add_space(4.0);
                egui::CollapsingHeader::new(
                    egui::RichText::new(s.custom_format_header)
                        .size(12.5)
                        .strong(),
                )
                .default_open(true)
                .show(ui, |ui| {
                    // Target file size (MB) for Discord / WhatsApp / custom ceiling
                    ui.horizontal(|ui| {
                        let mut use_target = cfg.target_size_mb.is_some();
                        if ui.checkbox(&mut use_target, s.target_size_enable).changed() {
                            cfg.target_size_mb = if use_target { Some(20) } else { None };
                            cfg.preset = ExportPreset::Custom;
                            if use_target {
                                cfg.fast_stream_copy = false;
                            }
                        }
                        if let Some(mb) = &mut cfg.target_size_mb {
                            if ui
                                .add(
                                    egui::DragValue::new(mb)
                                        .range(5..=2000)
                                        .speed(1.0)
                                        .suffix(" MB"),
                                )
                                .changed()
                                && !matches!(
                                    cfg.preset,
                                    ExportPreset::DiscordFree
                                        | ExportPreset::DiscordNitro
                                        | ExportPreset::WhatsApp
                                )
                            {
                                cfg.preset = ExportPreset::Custom;
                            }
                        }
                    });

                    egui::Grid::new("custom_video_grid")
                        .num_columns(2)
                        .spacing([8.0, 4.0])
                        .show(ui, |ui| {
                            ui.label(s.resolution_label);
                            egui::ComboBox::from_id_salt("export_res_combo")
                                .selected_text(cfg.max_resolution.label(ui_lang))
                                .show_ui(ui, |ui| {
                                    for res in ExportResolution::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut cfg.max_resolution,
                                                res,
                                                res.label(ui_lang),
                                            )
                                            .changed()
                                        {
                                            cfg.preset = ExportPreset::Custom;
                                            if res != ExportResolution::Original {
                                                cfg.fast_stream_copy = false;
                                            }
                                        }
                                    }
                                });
                            ui.end_row();

                            ui.label(s.fps_label);
                            ui.horizontal(|ui| {
                                for fps in TargetFps::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut cfg.target_fps,
                                            fps,
                                            fps.label(ui_lang),
                                        )
                                        .changed()
                                    {
                                        cfg.preset = ExportPreset::Custom;
                                        if fps != TargetFps::Original {
                                            cfg.fast_stream_copy = false;
                                        }
                                    }
                                }
                            });
                            ui.end_row();

                            if cfg.target_size_mb.is_none() {
                                ui.label(s.quality_crf_label);
                                let mut crf_u8 = cfg.crf;
                                if ui
                                    .add(egui::Slider::new(&mut crf_u8, 14..=30))
                                    .changed()
                                {
                                    cfg.crf = crf_u8;
                                    cfg.preset = ExportPreset::Custom;
                                }
                                ui.end_row();
                            }

                            ui.label(s.audio_bitrate_label);
                            ui.horizontal(|ui| {
                                for kbps in [96_u16, 128, 192, 320] {
                                    if ui
                                        .selectable_value(
                                            &mut cfg.audio_bitrate_kbps,
                                            kbps,
                                            format!("{kbps}k"),
                                        )
                                        .changed()
                                    {
                                        cfg.preset = ExportPreset::Custom;
                                    }
                                }
                            });
                            ui.end_row();

                            ui.label(s.video_rotation);
                            ui.horizontal(|ui| {
                                for rot in VideoRotation::ALL {
                                    ui.selectable_value(&mut cfg.video_rotation, rot, rot.label());
                                }
                            });
                            ui.end_row();
                        });

                    if ui
                        .checkbox(&mut cfg.normalize_audio, s.normalize_audio_label)
                        .changed()
                    {
                        cfg.preset = ExportPreset::Custom;
                        if cfg.normalize_audio {
                            cfg.fast_stream_copy = false;
                        }
                    }

                    let must_reencode = cfg.video_rotation != VideoRotation::Deg0
                        || !cfg.video_crop.is_full_frame()
                        || cfg.target_size_mb.is_some()
                        || cfg.max_resolution != ExportResolution::Original
                        || cfg.target_fps != TargetFps::Original
                        || cfg.normalize_audio;
                    if must_reencode {
                        cfg.fast_stream_copy = false;
                    }
                    ui.add_enabled(
                        !must_reencode,
                        egui::Checkbox::new(&mut cfg.fast_stream_copy, s.fast_copy),
                    );
                });

                // Live 2-pass target-size estimate for active or longest selected song
                if let Some(target_mb) = cfg.target_size_mb {
                    let ref_seg = selected_idx
                        .and_then(|i| segments.get(i))
                        .filter(|seg| seg.enabled)
                        .or_else(|| segments.iter().find(|seg| seg.enabled));
                    if let Some(seg) = ref_seg {
                        let dur = if cfg.mode == ExportMode::SingleSingingCutVideo {
                            segments
                                .iter()
                                .filter(|x| x.enabled)
                                .map(|x| x.duration_secs())
                                .sum::<f64>()
                        } else {
                            seg.duration_secs()
                        };
                        let plan = compute_target_size_plan(dur, target_mb, cfg.audio_bitrate_kbps);
                        let res_txt = plan
                            .auto_max_height
                            .map(|h| format!("≤{h}p"))
                            .unwrap_or_else(|| cfg.max_resolution.label(ui_lang).to_string());
                        let est_col = if plan.low_quality_warning {
                            Palette::ACCENT_AMBER
                        } else {
                            Palette::ACCENT_CYAN
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "📊 {} → {}k video + {}k audio · {} · ~{:.1} MB (2-pass)",
                                format_timestamp(dur),
                                plan.video_kbps,
                                plan.audio_kbps,
                                res_txt,
                                plan.estimated_mb
                            ))
                            .small()
                            .color(est_col),
                        );
                    }
                }
            }
            ExportMode::IndividualAudioTracks => {
                ui.horizontal(|ui| {
                    for fmt in [
                        AudioExportFormat::M4a,
                        AudioExportFormat::Flac,
                        AudioExportFormat::Mp3,
                    ] {
                        ui.selectable_value(&mut cfg.audio_format, fmt, fmt.label());
                    }
                });
            }
            ExportMode::ChaptersOnly => {}
        }

        ui.separator();
        ui.label(
            egui::RichText::new(s.chapters_title)
                .strong()
                .size(13.0)
                .color(Palette::TEXT_PRIMARY),
        );

        let mut chapters = build_youtube_chapters(segments, cfg, ui_lang);
        egui::ScrollArea::vertical()
            .id_salt("chapters_scroll")
            .max_height(88.0)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut chapters)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY)
                        .font(egui::TextStyle::Monospace)
                        .interactive(false),
                );
            });

        ui.horizontal(|ui| {
            let show_copied = copied_timer.is_some_and(|t| t.elapsed().as_secs_f32() < 2.0);
            let copy_lbl = if show_copied { s.copied } else { s.copy_chapters };
            if ui.button(copy_lbl).clicked() && !chapters.is_empty() {
                ui.ctx().copy_text(chapters);
                *copied_timer = Some(std::time::Instant::now());
            }
            ui.checkbox(&mut cfg.include_intro_chapter, "00:00 Intro");
        });

        ui.separator();
        egui::Grid::new("naming_fields").num_columns(2).show(ui, |ui| {
            ui.label(s.streamer_name);
            ui.add(
                egui::TextEdit::singleline(&mut cfg.streamer_name)
                    .hint_text("Ej: Suisei / Cantante")
                    .desired_width(160.0),
            );
            ui.end_row();

            ui.label(s.stream_date);
            ui.add(
                egui::TextEdit::singleline(&mut cfg.stream_date)
                    .hint_text("YYYY-MM-DD")
                    .desired_width(160.0),
            );
            ui.end_row();

            ui.label(s.naming_style);
            let style_lbl = match cfg.naming_style {
                NamingStyle::TitleArtist => s.style_title_artist,
                NamingStyle::TitleCoverBy => s.style_cover,
                NamingStyle::TitleArtistCoverBy => s.style_full_cover,
                NamingStyle::TitleOnly => s.style_title_only,
            };
            egui::ComboBox::from_id_salt("naming_style")
                .selected_text(style_lbl)
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut cfg.naming_style,
                        NamingStyle::TitleArtist,
                        s.style_title_artist,
                    );
                    ui.selectable_value(
                        &mut cfg.naming_style,
                        NamingStyle::TitleCoverBy,
                        s.style_cover,
                    );
                    ui.selectable_value(
                        &mut cfg.naming_style,
                        NamingStyle::TitleArtistCoverBy,
                        s.style_full_cover,
                    );
                    ui.selectable_value(
                        &mut cfg.naming_style,
                        NamingStyle::TitleOnly,
                        s.style_title_only,
                    );
                });
            ui.end_row();
        });

        if let Some(first) = segments.iter().find(|x| x.enabled) {
            let sample = format_song_label(first, cfg, ui_lang);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("Ej: {sample}"))
                        .small()
                        .color(Palette::ACCENT_CYAN),
                )
                .truncate(),
            );
        }

        let row_h = ui.spacing().interact_size.y + 2.0;
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), row_h),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                if ui.button(s.choose_folder).clicked() {
                    action = ExportAction::PickOutputFolder;
                }
                let left_w = ui.available_width().max(40.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(left_w, row_h),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.label(
                            egui::RichText::new(format!("{}:", s.output_folder))
                                .size(12.0)
                                .color(Palette::TEXT_MUTED),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(cfg.output_dir.display().to_string())
                                    .small()
                                    .monospace(),
                            )
                            .truncate(),
                        );
                    },
                );
            },
        );

        let can_export = has_media && !is_busy && segments.iter().any(|x| x.enabled);
        let export_btn = egui::Button::new(
            egui::RichText::new(s.export_now)
                .strong()
                .color(egui::Color32::WHITE),
        )
        .fill(Palette::ACCENT_CORAL)
        .min_size(egui::vec2(ui.available_width(), 34.0));
        if ui.add_enabled(can_export, export_btn).clicked() {
            action = ExportAction::RunExport;
        }
    });

    action
}
