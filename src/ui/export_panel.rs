use crate::i18n::Strings;
use crate::media::{build_youtube_chapters, format_song_label};
use crate::theme::{Palette, card_frame};
use crate::types::{
    AudioExportFormat, ExportConfig, ExportMode, NamingStyle, SongSegment, UiLang, VideoRotation,
};
use eframe::egui;

pub enum ExportAction {
    None,
    PickOutputFolder,
    RunExport,
}

/// Draw YouTube Chapters preview + simple cover/date naming + Export controls card.
pub fn draw_export_panel(
    ui: &mut egui::Ui,
    s: &Strings,
    ui_lang: UiLang,
    cfg: &mut ExportConfig,
    segments: &[SongSegment],
    has_media: bool,
    is_busy: bool,
    copied_timer: &mut Option<std::time::Instant>,
) -> ExportAction {
    let mut action = ExportAction::None;

    card_frame().show(ui, |ui| {
        ui.label(
            egui::RichText::new(s.chapters_title)
                .strong()
                .size(14.0)
                .color(Palette::TEXT_PRIMARY),
        );

        let mut chapters = build_youtube_chapters(segments, cfg, ui_lang);
        egui::ScrollArea::vertical()
            .id_salt("chapters_scroll")
            .max_height(115.0)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut chapters)
                        .desired_rows(5)
                        .desired_width(f32::INFINITY)
                        .font(egui::TextStyle::Monospace)
                        .interactive(false),
                );
            });

        ui.horizontal(|ui| {
            let show_copied = copied_timer
                .is_some_and(|t| t.elapsed().as_secs_f32() < 2.0);
            let copy_lbl = if show_copied { s.copied } else { s.copy_chapters };
            if ui.button(copy_lbl).clicked() && !chapters.is_empty() {
                ui.ctx().copy_text(chapters);
                *copied_timer = Some(std::time::Instant::now());
            }
            ui.checkbox(&mut cfg.include_intro_chapter, "00:00 Intro");
        });

        ui.separator();
        ui.label(
            egui::RichText::new(s.export_title)
                .strong()
                .size(14.0)
                .color(Palette::TEXT_PRIMARY),
        );

        egui::Grid::new("naming_fields").num_columns(2).show(ui, |ui| {
            ui.label(s.streamer_name);
            ui.add(
                egui::TextEdit::singleline(&mut cfg.streamer_name)
                    .hint_text("Ej: Suisei / Cantante")
                    .desired_width(170.0),
            );
            ui.end_row();

            ui.label(s.stream_date);
            ui.add(
                egui::TextEdit::singleline(&mut cfg.stream_date)
                    .hint_text("YYYY-MM-DD")
                    .desired_width(170.0),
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
            ui.label(
                egui::RichText::new(format!("Ej: {sample}"))
                    .small()
                    .color(Palette::ACCENT_CYAN),
            );
        }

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
                ui.horizontal(|ui| {
                    ui.label(s.video_rotation);
                    for rot in VideoRotation::ALL {
                        ui.selectable_value(&mut cfg.video_rotation, rot, rot.label());
                    }
                });
                let rotating = cfg.video_rotation != VideoRotation::Deg0;
                ui.add_enabled(
                    !rotating,
                    egui::Checkbox::new(&mut cfg.fast_stream_copy, s.fast_copy),
                );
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

        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!("{}:", s.output_folder))
                    .size(12.0)
                    .color(Palette::TEXT_MUTED),
            );
            ui.label(
                egui::RichText::new(cfg.output_dir.display().to_string())
                    .small()
                    .monospace(),
            );
            if ui.button(s.choose_folder).clicked() {
                action = ExportAction::PickOutputFolder;
            }
        });

        let can_export = has_media && !is_busy && segments.iter().any(|x| x.enabled);
        let export_btn = egui::Button::new(
            egui::RichText::new(s.export_now)
                .strong()
                .color(egui::Color32::WHITE),
        )
        .fill(Palette::ACCENT_CORAL)
        .min_size(egui::vec2(ui.available_width(), 32.0));
        if ui.add_enabled(can_export, export_btn).clicked() {
            action = ExportAction::RunExport;
        }
    });

    action
}
