pub mod export_panel;
pub mod model_manager;
pub mod settings_modal;
pub mod timeline;

use crate::ai::identifier::{
    build_browser_search_url, fetch_ollama_models, save_to_repertoire, test_ollama_connection,
    test_searxng_connection, translate_song_metadata,
};
use crate::ai::segmenter::detect_song_segments_from_cache;
use crate::ai::{
    IdentifyEvent, apply_identification_result, identify_segments_isolated,
};
use crate::i18n::strings;
use crate::media::{
    export_segments_with_workers, extract_mono_16k_cached, fetch_vod_with_ytdlp,
    format_song_label, guess_date_from_filename, probe_media,
};
use crate::models::{
    DownloadProgress, download_model, is_model_installed, load_settings, save_settings,
};
use crate::theme::{Palette, apply_studio_theme, badge, card_frame};
use crate::types::{
    AppSettings, IdStatus, MediaInfo, ModelId, SingingLanguageHint, SongSegment, UiLang,
    VideoCrop, VideoRotation, format_timestamp, format_timestamp_precise, parse_timestamp,
    probe_hardware, resolve_concurrency,
};
use crate::ui::export_panel::{ExportAction, draw_export_panel};
use crate::ui::model_manager::{ActiveDownload, ModelManagerAction, draw_model_manager};
use crate::ui::settings_modal::{SettingsModalAction, SettingsModalState, draw_settings_modal};
use crate::ui::timeline::{
    TimelineAction, TimelineState, draw_song_precision_timeline, draw_timeline,
};
use crate::video::{VideoPlayer, letterbox_content_rect, rotated_source_dims};
use eframe::egui;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

/// Messages sent from background worker threads back to the UI thread.
enum WorkerMsg {
    Progress { fraction: f32, text: String },
    MediaLoaded {
        info: MediaInfo,
        cache_path: PathBuf,
        peaks: Vec<(f32, f32)>,
    },
    SegmentsDetected {
        segments: Vec<SongSegment>,
        used_ai: bool,
    },
    SegmentIdentified {
        segment_id: u64,
        transcript: String,
        detected_lang: String,
        candidates: Vec<crate::types::TrackCandidate>,
        status: IdStatus,
        translated_title: Option<String>,
        translated_artist: Option<String>,
    },
    TitleTranslated {
        segment_id: u64,
        title: String,
        artist: String,
    },
    IdentifyBatchDone,
    DownloadProgress(DownloadProgress),
    DownloadDone { model_id: ModelId, result: Result<(), String> },
    ExportDone(Result<Vec<PathBuf>, String>),
    OllamaModelsLoaded(Result<Vec<String>, String>),
    ConnTestDone(Result<String, String>),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkspaceTab {
    Detect,
    EditAndExport,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum CropDrag {
    None,
    Move { start_pos: egui::Pos2, orig: VideoCrop },
    Left,
    Right,
    Top,
    Bottom,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

pub struct UtakiriApp {
    settings: AppSettings,
    theme_applied: bool,
    active_tab: WorkspaceTab,
    preview_cropped: bool,
    crop_drag: CropDrag,

    media: Option<MediaInfo>,
    pcm_cache_path: Option<PathBuf>,
    peaks: Vec<(f32, f32)>,
    segments: Vec<SongSegment>,
    selected_idx: Option<usize>,
    timeline: TimelineState,
    player: VideoPlayer,

    url_input: String,
    start_edit: String,
    end_edit: String,
    copied_timer: Option<std::time::Instant>,

    show_models_modal: bool,
    show_settings_modal: bool,
    show_close_confirm: bool,
    allow_close: bool,
    settings_modal: SettingsModalState,
    installed_cache: HashMap<ModelId, bool>,
    active_download: Option<ActiveDownload>,
    download_cancel: Arc<AtomicBool>,
    op_cancel: Arc<AtomicBool>,

    is_busy: bool,
    can_stop_op: bool,
    active_identify_gpu: Option<Option<i32>>,
    pending_reidentify_indices: Option<Vec<usize>>,
    busy_fraction: f32,
    status_text: String,

    tx: Sender<WorkerMsg>,
    rx: Receiver<WorkerMsg>,
}

impl UtakiriApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let settings = load_settings();
        let (tx, rx) = mpsc::channel();
        let status_text = strings(settings.ui_lang).status_ready.to_string();
        let mut player = VideoPlayer::default();
        player.rotation = settings.export.video_rotation;

        Self {
            settings,
            theme_applied: false,
            active_tab: WorkspaceTab::Detect,
            preview_cropped: false,
            crop_drag: CropDrag::None,
            media: None,
            pcm_cache_path: None,
            peaks: Vec::new(),
            segments: Vec::new(),
            selected_idx: None,
            timeline: TimelineState::default(),
            player,
            url_input: String::new(),
            start_edit: String::new(),
            end_edit: String::new(),
            copied_timer: None,
            show_models_modal: false,
            show_settings_modal: false,
            show_close_confirm: false,
            allow_close: false,
            settings_modal: SettingsModalState::default(),
            installed_cache: HashMap::new(),
            active_download: None,
            download_cancel: Arc::new(AtomicBool::new(false)),
            op_cancel: Arc::new(AtomicBool::new(false)),
            is_busy: false,
            can_stop_op: false,
            active_identify_gpu: None,
            pending_reidentify_indices: None,
            busy_fraction: 0.0,
            status_text,
            tx,
            rx,
        }
    }

    fn sync_time_inputs(&mut self) {
        if let Some(seg) = self.selected_idx.and_then(|i| self.segments.get(i)) {
            self.start_edit = format_timestamp_precise(seg.start_secs);
            self.end_edit = format_timestamp_precise(seg.end_secs);
        } else {
            self.start_edit.clear();
            self.end_edit.clear();
        }
    }

    fn refresh_model_cache(&mut self) {
        self.installed_cache.clear();
        for id in ModelId::ALL {
            self.installed_cache.insert(id, is_model_installed(id));
        }
    }

    pub fn load_media_file(&mut self, path: PathBuf) {
        if self.is_busy {
            return;
        }
        self.player.stop();
        self.is_busy = true;
        self.busy_fraction = 0.1;
        self.status_text = format!("Loading {}...", path.display());
        let tx = self.tx.clone();
        let cache_audio = self.settings.performance.cache_audio_locally;

        spawn_worker(tx, move |tx| {
            let info = match probe_media(&path) {
                Ok(i) => i,
                Err(e) => {
                    let _ = tx.send(WorkerMsg::Error(e));
                    return;
                }
            };
            let _ = tx.send(WorkerMsg::Progress {
                fraction: 0.45,
                text: "Caching 16 kHz audio to disk (low RAM mode)...".to_string(),
            });
            let (cache_path, peaks) =
                match extract_mono_16k_cached(&path, info.duration_secs, 2400, cache_audio) {
                Ok(res) => res,
                Err(e) => {
                    let _ = tx.send(WorkerMsg::Error(e));
                    return;
                }
            };
            let _ = tx.send(WorkerMsg::MediaLoaded {
                info,
                cache_path,
                peaks,
            });
        });
    }

    fn fetch_url_vod(&mut self) {
        let url = self.url_input.trim().to_string();
        if url.is_empty() || self.is_busy {
            return;
        }
        self.player.stop();
        self.is_busy = true;
        self.busy_fraction = 0.15;
        self.status_text = "Fetching VOD with yt-dlp...".to_string();
        let tx = self.tx.clone();
        let cache_audio = self.settings.performance.cache_audio_locally;

        spawn_worker(tx, move |tx| match fetch_vod_with_ytdlp(&url) {
            Ok(path) => {
                let info = match probe_media(&path) {
                    Ok(i) => i,
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Error(e));
                        return;
                    }
                };
                let _ = tx.send(WorkerMsg::Progress {
                    fraction: 0.55,
                    text: "Caching 16 kHz audio to disk...".to_string(),
                });
                match extract_mono_16k_cached(&path, info.duration_secs, 2400, cache_audio) {
                    Ok((cache_path, peaks)) => {
                        let _ = tx.send(WorkerMsg::MediaLoaded {
                            info,
                            cache_path,
                            peaks,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerMsg::Error(e));
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(WorkerMsg::Error(e));
            }
        });
    }

    fn run_song_detection(&mut self) {
        let (Some(media), Some(cache_path)) = (&self.media, &self.pcm_cache_path) else {
            return;
        };
        if self.is_busy {
            return;
        }
        self.is_busy = true;
        self.busy_fraction = 0.05;
        self.status_text = "Analyzing singing segments...".to_string();

        let cache = cache_path.clone();
        let dur = media.duration_secs;
        let cfg = self.settings.detection.clone();
        let tx = self.tx.clone();

        spawn_worker(tx, move |tx| {
            let res = detect_song_segments_from_cache(&cache, dur, &cfg, |frac, msg| {
                let _ = tx.send(WorkerMsg::Progress {
                    fraction: frac,
                    text: msg.to_string(),
                });
            });
            match res {
                Ok((segments, used_ai)) => {
                    let _ = tx.send(WorkerMsg::SegmentsDetected { segments, used_ai });
                }
                Err(e) => {
                    let _ = tx.send(WorkerMsg::Error(e));
                }
            }
        });
    }

    fn run_identification(&mut self, target_indices: Vec<usize>) {
        let (Some(media), Some(cache_path)) = (self.media.clone(), self.pcm_cache_path.clone())
        else {
            return;
        };
        if self.is_busy || target_indices.is_empty() {
            return;
        }

        let whisper_id = self.settings.detection.whisper_model;
        if !is_model_installed(whisper_id) {
            self.show_models_modal = true;
            self.status_text = "Download a Whisper model in AI Models first.".to_string();
            return;
        }

        let jobs: Vec<SongSegment> = target_indices
            .iter()
            .filter_map(|&idx| self.segments.get(idx).cloned())
            .collect();
        if jobs.is_empty() {
            return;
        }

        for &idx in &target_indices {
            if let Some(s) = self.segments.get_mut(idx) {
                s.id_status = IdStatus::Identifying;
            }
        }

        self.is_busy = true;
        self.can_stop_op = true;
        self.op_cancel.store(false, Ordering::Relaxed);
        self.busy_fraction = 0.05;
        self.status_text = "Loading Whisper model...".to_string();

        let cfg = self.settings.detection.clone();
        let perf = self.settings.performance.clone();
        self.active_identify_gpu = Some(perf.vulkan_device_id);
        let cancel = Arc::clone(&self.op_cancel);
        let tx = self.tx.clone();

        spawn_worker(tx, move |tx| {
            let tx_ev = tx.clone();
            let res = identify_segments_isolated(
                &media.path,
                &cache_path,
                &jobs,
                &cfg,
                &perf,
                cancel,
                move |ev| match ev {
                    IdentifyEvent::Progress { fraction, text } => {
                        let _ = tx_ev.send(WorkerMsg::Progress { fraction, text });
                    }
                    IdentifyEvent::SegmentIdentified {
                        segment_id,
                        transcript,
                        detected_lang,
                        candidates,
                        status,
                        translated_title,
                        translated_artist,
                    } => {
                        let _ = tx_ev.send(WorkerMsg::SegmentIdentified {
                            segment_id,
                            transcript,
                            detected_lang,
                            candidates,
                            status,
                            translated_title,
                            translated_artist,
                        });
                    }
                    IdentifyEvent::TitleTranslated {
                        segment_id,
                        title,
                        artist,
                    } => {
                        let _ = tx_ev.send(WorkerMsg::TitleTranslated {
                            segment_id,
                            title,
                            artist,
                        });
                    }
                },
            );
            if let Err(e) = res {
                let _ = tx.send(WorkerMsg::Error(e));
                return;
            }
            let _ = tx.send(WorkerMsg::IdentifyBatchDone);
        });
    }

    fn run_translate_titles(&mut self) {
        if self.is_busy || self.segments.is_empty() {
            return;
        }
        let jobs: Vec<(u64, String, String, String)> = self
            .segments
            .iter()
            .filter(|s| !s.title.trim().is_empty() || !s.artist.trim().is_empty())
            .map(|s| {
                (
                    s.id,
                    s.title.clone(),
                    s.artist.clone(),
                    s.detected_lang.clone(),
                )
            })
            .collect();
        if jobs.is_empty() {
            return;
        }

        self.is_busy = true;
        self.busy_fraction = 0.05;
        self.status_text = "Resolving English/international song titles...".to_string();

        let use_ollama = self.settings.detection.use_ollama;
        let ollama_url = self.settings.detection.ollama_url.clone();
        let ollama_model = self.settings.detection.ollama_model.clone();
        let tx = self.tx.clone();

        spawn_worker(tx, move |tx| {
            let total = jobs.len();
            for (idx, (id, title, artist, lang)) in jobs.into_iter().enumerate() {
                let (tt, ta) = translate_song_metadata(
                    &title,
                    &artist,
                    &lang,
                    use_ollama,
                    &ollama_url,
                    &ollama_model,
                );
                if tt != title || ta != artist {
                    let _ = tx.send(WorkerMsg::TitleTranslated {
                        segment_id: id,
                        title: tt,
                        artist: ta,
                    });
                }
                let _ = tx.send(WorkerMsg::Progress {
                    fraction: ((idx + 1) as f32 / total as f32).clamp(0.05, 1.0),
                    text: format!("Translated {}/{total} titles...", idx + 1),
                });
            }
            let _ = tx.send(WorkerMsg::IdentifyBatchDone);
        });
    }

    fn start_model_download(&mut self, id: ModelId) {
        if self.active_download.is_some() {
            return;
        }
        self.download_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.download_cancel);
        let tx = self.tx.clone();
        self.active_download = Some(ActiveDownload {
            model_id: id,
            file_name: String::new(),
            fraction: 0.0,
            mb_done: 0.0,
            mb_total: 0.0,
        });

        std::thread::spawn(move || {
            let res = download_model(id, cancel, |p| {
                let _ = tx.send(WorkerMsg::DownloadProgress(p));
            });
            let _ = tx.send(WorkerMsg::DownloadDone {
                model_id: id,
                result: res,
            });
        });
    }

    fn run_export(&mut self) {
        let Some(media) = self.media.clone() else {
            return;
        };
        if self.is_busy {
            return;
        }
        self.is_busy = true;
        self.busy_fraction = 0.05;
        self.status_text = "Exporting...".to_string();
        let segments = self.segments.clone();
        let cfg = self.settings.export.clone();
        let perf = self.settings.performance.clone();
        let whisper_model = self.settings.detection.whisper_model;
        let ui_lang = self.settings.ui_lang;
        let tx = self.tx.clone();

        spawn_worker(tx, move |tx| {
            let hw = probe_hardware();
            let plan = resolve_concurrency(&perf, &hw, whisper_model, false);
            let res = export_segments_with_workers(
                &media,
                &segments,
                &cfg,
                ui_lang,
                plan.export_workers,
                |done, total, label| {
                    let _ = tx.send(WorkerMsg::Progress {
                        fraction: done as f32 / total.max(1) as f32,
                        text: format!("Exporting ({done}/{total}): {label}"),
                    });
                },
            );
            let _ = tx.send(WorkerMsg::ExportDone(res));
        });
    }

    fn poll_worker(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                WorkerMsg::Progress { fraction, text } => {
                    self.busy_fraction = fraction;
                    self.status_text = text;
                }
                WorkerMsg::MediaLoaded {
                    info,
                    cache_path,
                    peaks,
                } => {
                    self.status_text = format!(
                        "{} ({}) ready",
                        info.file_name,
                        format_timestamp(info.duration_secs)
                    );
                    let dur = info.duration_secs;
                    let has_vid = info.has_video;
                    let path = info.path.clone();
                    if let Some(d) = guess_date_from_filename(&info.file_name) {
                        self.settings.export.stream_date = d;
                    }
                    self.media = Some(info);
                    self.pcm_cache_path = Some(cache_path);
                    self.peaks = peaks;
                    self.segments.clear();
                    self.selected_idx = None;
                    self.timeline = TimelineState::default();
                    self.player.reset(dur);
                    self.player.rotation = self.settings.export.video_rotation;
                    self.sync_player_preview_filters(false);
                    if has_vid {
                        self.player.request_scrub_frame(&path, 0.0);
                    }
                    self.is_busy = false;
                    self.busy_fraction = 0.0;
                }
                WorkerMsg::SegmentsDetected { segments, used_ai } => {
                    let count = segments.len();
                    self.segments = segments;
                    self.selected_idx = if count > 0 { Some(0) } else { None };
                    self.sync_time_inputs();
                    self.is_busy = false;
                    self.busy_fraction = 0.0;
                    self.status_text = if used_ai {
                        format!("Detected {count} song(s) using YAMNet AI.")
                    } else {
                        format!("Detected {count} song(s) (energy fallback — download YAMNet for best results).")
                    };
                    if self.settings.detection.auto_identify && count > 0 {
                        let all_idx: Vec<usize> = (0..count).collect();
                        self.run_identification(all_idx);
                    }
                }
                WorkerMsg::SegmentIdentified {
                    segment_id,
                    transcript,
                    detected_lang,
                    candidates,
                    status,
                    translated_title,
                    translated_artist,
                } => {
                    if let Some(seg) = self.segments.iter_mut().find(|s| s.id == segment_id) {
                        apply_identification_result(
                            seg,
                            transcript,
                            detected_lang,
                            candidates,
                            status,
                            translated_title,
                            translated_artist,
                        );
                    }
                }
                WorkerMsg::TitleTranslated {
                    segment_id,
                    title,
                    artist,
                } => {
                    if let Some(seg) = self.segments.iter_mut().find(|s| s.id == segment_id) {
                        seg.title = title;
                        seg.artist = artist;
                    }
                }
                WorkerMsg::IdentifyBatchDone => {
                    self.is_busy = false;
                    self.can_stop_op = false;
                    self.active_identify_gpu = None;
                    self.busy_fraction = 0.0;
                    let was_cancelled = self.op_cancel.swap(false, Ordering::Relaxed);
                    if let Some(restart_indices) = self
                        .pending_reidentify_indices
                        .take()
                        .filter(|v| !v.is_empty())
                    {
                        self.run_identification(restart_indices);
                        continue;
                    }
                    for seg in &mut self.segments {
                        if seg.id_status == IdStatus::Identifying {
                            seg.id_status = if seg.candidates.is_empty() {
                                IdStatus::Unidentified
                            } else {
                                IdStatus::LowConfidence
                            };
                        }
                    }
                    self.status_text = if was_cancelled {
                        if self.settings.ui_lang == UiLang::Es {
                            "Identificación detenida (se conservaron las canciones ya resueltas)."
                                .to_string()
                        } else {
                            "Identification stopped (completed songs kept).".to_string()
                        }
                    } else {
                        "Song identification finished.".to_string()
                    };
                }
                WorkerMsg::DownloadProgress(p) => {
                    if let Some(dl) = self.active_download.as_mut() {
                        dl.file_name = p.file_name;
                        dl.mb_done = p.downloaded_bytes as f32 / (1024.0 * 1024.0);
                        dl.mb_total = p.total_bytes.max(1) as f32 / (1024.0 * 1024.0);
                        dl.fraction =
                            (p.downloaded_bytes as f32 / p.total_bytes.max(1) as f32).clamp(0.0, 1.0);
                    }
                }
                WorkerMsg::DownloadDone { model_id, result } => {
                    self.active_download = None;
                    self.refresh_model_cache();
                    match result {
                        Ok(()) => {
                            self.status_text =
                                format!("Model {:?} downloaded successfully.", model_id);
                        }
                        Err(e) => {
                            self.status_text = format!("Download error: {e}");
                        }
                    }
                }
                WorkerMsg::ExportDone(res) => {
                    self.is_busy = false;
                    self.busy_fraction = 0.0;
                    match res {
                        Ok(paths) => {
                            self.status_text =
                                format!("Exported {} file(s) successfully.", paths.len());
                        }
                        Err(e) => {
                            self.status_text = format!("Export failed: {e}");
                        }
                    }
                }
                WorkerMsg::OllamaModelsLoaded(res) => {
                    self.settings_modal.conn_testing = false;
                    match res {
                        Ok(models) => {
                            let count = models.len();
                            self.settings_modal.ollama_models = models;
                            if self.settings_modal.conn_status.is_none() {
                                self.settings_modal.conn_status =
                                    Some(Ok(format!("Detected {count} Ollama model(s)")));
                            }
                        }
                        Err(e) => {
                            self.settings_modal.ollama_models.clear();
                            self.settings_modal.conn_status = Some(Err(e));
                        }
                    }
                }
                WorkerMsg::ConnTestDone(res) => {
                    self.settings_modal.conn_testing = false;
                    self.settings_modal.conn_status = Some(res);
                }
                WorkerMsg::Error(e) => {
                    self.is_busy = false;
                    self.can_stop_op = false;
                    self.active_identify_gpu = None;
                    self.pending_reidentify_indices = None;
                    self.op_cancel.store(false, Ordering::Relaxed);
                    for seg in &mut self.segments {
                        if seg.id_status == IdStatus::Identifying {
                            seg.id_status = if seg.candidates.is_empty() {
                                IdStatus::Unidentified
                            } else {
                                IdStatus::LowConfidence
                            };
                        }
                    }
                    self.busy_fraction = 0.0;
                    self.status_text = format!("Error: {e}");
                }
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if let Some(first) = dropped.first()
            && let Some(path) = &first.path
        {
            self.load_media_file(path.clone());
        }
    }
    fn handle_keyboard_transport(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let Some(media) = self.media.clone() else {
            return;
        };

        let (left, right, space, shift, ctrl) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::Space),
                i.modifiers.shift,
                i.modifiers.ctrl,
            )
        });

        let step = if ctrl {
            30.0
        } else if shift {
            1.0
        } else {
            5.0
        };

        if left {
            let target = (self.player.playhead_secs - step).max(0.0);
            self.player.seek(&media.path, media.has_video, target);
            self.timeline.playhead_secs = self.player.playhead_secs;
        } else if right {
            let target = (self.player.playhead_secs + step).min(media.duration_secs);
            self.player.seek(&media.path, media.has_video, target);
            self.timeline.playhead_secs = self.player.playhead_secs;
        } else if space {
            self.player.toggle_play_pause(&media.path, media.has_video);
        }
    }

    fn sync_player_preview_filters(&mut self, allow_crop_preview: bool) {
        let crop_px = if allow_crop_preview
            && self.preview_cropped
            && self.settings.export.video_crop.enabled
        {
            let (rw, rh) = rotated_source_dims(
                self.media.as_ref().and_then(|m| m.width),
                self.media.as_ref().and_then(|m| m.height),
                self.settings.export.video_rotation,
            );
            self.settings.export.video_crop.to_ffmpeg_pixels(rw, rh)
        } else {
            None
        };

        if let Some(media) = &self.media {
            self.player
                .set_preview_crop(&media.path, media.has_video, crop_px);
        } else {
            self.player.preview_crop_pixels = crop_px;
        }
    }

    fn draw_video_preview_box(
        &mut self,
        ctx: &egui::Context,
        ui: &mut egui::Ui,
        preview_size: egui::Vec2,
        interactive_crop: bool,
    ) {
        let sense = if interactive_crop
            && self.settings.export.video_crop.enabled
            && !self.preview_cropped
        {
            egui::Sense::click_and_drag()
        } else {
            egui::Sense::hover()
        };
        let (vid_rect, response) = ui.allocate_exact_size(preview_size, sense);
        ui.painter().rect(
            vid_rect,
            egui::CornerRadius::same(8),
            Palette::BG_BASE,
            egui::Stroke::new(1.0_f32, Palette::BORDER),
            egui::StrokeKind::Inside,
        );

        if let Some(tex) = self.player.update_and_texture(ctx) {
            ui.painter().image(
                tex.id(),
                vid_rect.shrink(1.0),
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        } else {
            let label = if self.media.as_ref().is_some_and(|m| !m.has_video) {
                "Audio only"
            } else {
                "Video Preview"
            };
            ui.painter().text(
                vid_rect.center(),
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(13.0),
                Palette::TEXT_MUTED,
            );
        }

        if interactive_crop
            && self.settings.export.video_crop.enabled
            && !self.preview_cropped
            && self.media.as_ref().is_some_and(|m| m.has_video)
        {
            let (rw, rh) = rotated_source_dims(
                self.media.as_ref().and_then(|m| m.width),
                self.media.as_ref().and_then(|m| m.height),
                self.settings.export.video_rotation,
            );
            let content = letterbox_content_rect(vid_rect.shrink(1.0), rw, rh);
            let mut crop = self.settings.export.video_crop;
            crop.clamp_valid();

            let crop_rect = egui::Rect::from_min_size(
                egui::pos2(
                    content.left() + crop.x * content.width(),
                    content.top() + crop.y * content.height(),
                ),
                egui::vec2(crop.w * content.width(), crop.h * content.height()),
            );

            // Dim cropped-out borders so user clearly sees what gets removed (e.g. taskbar)
            let mask = egui::Color32::from_rgba_unmultiplied(0, 0, 0, 145);
            let p = ui.painter_at(content);
            p.rect_filled(
                egui::Rect::from_min_max(
                    content.min,
                    egui::pos2(content.right(), crop_rect.top()),
                ),
                0.0,
                mask,
            );
            p.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(content.left(), crop_rect.bottom()),
                    content.max,
                ),
                0.0,
                mask,
            );
            p.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(content.left(), crop_rect.top()),
                    egui::pos2(crop_rect.left(), crop_rect.bottom()),
                ),
                0.0,
                mask,
            );
            p.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(crop_rect.right(), crop_rect.top()),
                    egui::pos2(content.right(), crop_rect.bottom()),
                ),
                0.0,
                mask,
            );

            p.rect_stroke(
                crop_rect,
                0.0,
                egui::Stroke::new(2.0_f32, Palette::ACCENT_CYAN),
                egui::StrokeKind::Inside,
            );

            let handles = [
                (CropDrag::TopLeft, crop_rect.left_top()),
                (CropDrag::TopRight, crop_rect.right_top()),
                (CropDrag::BottomLeft, crop_rect.left_bottom()),
                (CropDrag::BottomRight, crop_rect.right_bottom()),
                (CropDrag::Top, egui::pos2(crop_rect.center().x, crop_rect.top())),
                (CropDrag::Bottom, egui::pos2(crop_rect.center().x, crop_rect.bottom())),
                (CropDrag::Left, egui::pos2(crop_rect.left(), crop_rect.center().y)),
                (CropDrag::Right, egui::pos2(crop_rect.right(), crop_rect.center().y)),
            ];
            for (_, pt) in handles {
                p.rect_filled(
                    egui::Rect::from_center_size(pt, egui::vec2(9.0, 9.0)),
                    egui::CornerRadius::same(2),
                    Palette::ACCENT_CYAN,
                );
            }

            if let Some((pw, ph, px, py)) = crop.to_ffmpeg_pixels(rw, rh) {
                p.text(
                    crop_rect.left_top() + egui::vec2(6.0, 5.0),
                    egui::Align2::LEFT_TOP,
                    format!("{pw}×{ph} @ ({px},{py})"),
                    egui::FontId::monospace(11.0),
                    Palette::ACCENT_CYAN,
                );
            }

            if let Some(hover) = response.hover_pos() {
                let hit = handles
                    .iter()
                    .find(|(_, pt)| pt.distance(hover) <= 11.0)
                    .map(|(d, _)| *d);
                let icon = match hit {
                    Some(CropDrag::TopLeft | CropDrag::BottomRight) => {
                        egui::CursorIcon::ResizeNwSe
                    }
                    Some(CropDrag::TopRight | CropDrag::BottomLeft) => {
                        egui::CursorIcon::ResizeNeSw
                    }
                    Some(CropDrag::Left | CropDrag::Right) => egui::CursorIcon::ResizeHorizontal,
                    Some(CropDrag::Top | CropDrag::Bottom) => egui::CursorIcon::ResizeVertical,
                    _ if crop_rect.contains(hover) => egui::CursorIcon::Grab,
                    _ => egui::CursorIcon::Default,
                };
                if icon != egui::CursorIcon::Default {
                    ui.ctx().set_cursor_icon(icon);
                }
            }

            if let Some(pos) = response.interact_pointer_pos() {
                if response.drag_started() {
                    let hit = handles
                        .iter()
                        .find(|(_, pt)| pt.distance(pos) <= 12.0)
                        .map(|(d, _)| *d);
                    self.crop_drag = if let Some(d) = hit {
                        d
                    } else if crop_rect.contains(pos) {
                        CropDrag::Move {
                            start_pos: pos,
                            orig: crop,
                        }
                    } else {
                        CropDrag::None
                    };
                }

                if response.dragged() && self.crop_drag != CropDrag::None {
                    let nx = ((pos.x - content.left()) / content.width().max(1.0)).clamp(0.0, 1.0);
                    let ny = ((pos.y - content.top()) / content.height().max(1.0)).clamp(0.0, 1.0);
                    const MIN_D: f32 = 0.08;
                    let right = crop.x + crop.w;
                    let bottom = crop.y + crop.h;

                    match self.crop_drag {
                        CropDrag::Move { start_pos, orig } => {
                            let dx = (pos.x - start_pos.x) / content.width().max(1.0);
                            let dy = (pos.y - start_pos.y) / content.height().max(1.0);
                            crop.x = (orig.x + dx).clamp(0.0, 1.0 - orig.w);
                            crop.y = (orig.y + dy).clamp(0.0, 1.0 - orig.h);
                        }
                        CropDrag::Left => {
                            crop.x = nx.min(right - MIN_D);
                            crop.w = right - crop.x;
                        }
                        CropDrag::Right => {
                            crop.w = (nx - crop.x).clamp(MIN_D, 1.0 - crop.x);
                        }
                        CropDrag::Top => {
                            crop.y = ny.min(bottom - MIN_D);
                            crop.h = bottom - crop.y;
                        }
                        CropDrag::Bottom => {
                            crop.h = (ny - crop.y).clamp(MIN_D, 1.0 - crop.y);
                        }
                        CropDrag::TopLeft => {
                            crop.x = nx.min(right - MIN_D);
                            crop.w = right - crop.x;
                            crop.y = ny.min(bottom - MIN_D);
                            crop.h = bottom - crop.y;
                        }
                        CropDrag::TopRight => {
                            crop.w = (nx - crop.x).clamp(MIN_D, 1.0 - crop.x);
                            crop.y = ny.min(bottom - MIN_D);
                            crop.h = bottom - crop.y;
                        }
                        CropDrag::BottomLeft => {
                            crop.x = nx.min(right - MIN_D);
                            crop.w = right - crop.x;
                            crop.h = (ny - crop.y).clamp(MIN_D, 1.0 - crop.y);
                        }
                        CropDrag::BottomRight => {
                            crop.w = (nx - crop.x).clamp(MIN_D, 1.0 - crop.x);
                            crop.h = (ny - crop.y).clamp(MIN_D, 1.0 - crop.y);
                        }
                        CropDrag::None => {}
                    }
                    crop.clamp_valid();
                    self.settings.export.video_crop = crop;
                }
            }
            if response.drag_stopped() && self.crop_drag != CropDrag::None {
                self.crop_drag = CropDrag::None;
                save_settings(&self.settings);
            }
        }
    }

    fn draw_transport_controls(&mut self, ui: &mut egui::Ui, s: &crate::i18n::Strings) {
        let Some(media) = self.media.clone() else {
            return;
        };
        ui.horizontal_wrapped(|ui| {
            for (lbl, spd) in [("◀◀4x", -4.0_f32), ("◀2x", -2.0), ("◀1x", -1.0)] {
                let active = self.player.is_playing && (self.player.speed - spd).abs() < 0.05;
                let btn = egui::Button::new(egui::RichText::new(lbl).size(11.0).strong()).fill(
                    if active {
                        Palette::ACCENT_CORAL
                    } else {
                        Palette::BG_CARD_ALT
                    },
                );
                if ui.add(btn).clicked() {
                    self.player.start_playback(
                        &media.path,
                        media.has_video,
                        self.player.playhead_secs,
                        None,
                        spd,
                    );
                }
            }

            let play_lbl = if self.player.is_playing { "⏸" } else { "▶" };
            let play_btn =
                egui::Button::new(egui::RichText::new(play_lbl).size(13.0).strong())
                    .fill(Palette::ACCENT_INDIGO);
            if ui.add(play_btn).clicked() {
                self.player.toggle_play_pause(&media.path, media.has_video);
            }

            for (lbl, spd) in [("1x▶", 1.0_f32), ("2x▶", 2.0), ("4x▶▶", 4.0)] {
                let active = self.player.is_playing && (self.player.speed - spd).abs() < 0.05;
                let btn = egui::Button::new(egui::RichText::new(lbl).size(11.0).strong()).fill(
                    if active {
                        Palette::ACCENT_EMERALD
                    } else {
                        Palette::BG_CARD_ALT
                    },
                );
                if ui.add(btn).clicked() {
                    self.player.start_playback(
                        &media.path,
                        media.has_video,
                        self.player.playhead_secs,
                        None,
                        spd,
                    );
                }
            }

            let rot = self.settings.export.video_rotation;
            let rot_lbl = format!("↻ {}", rot.label());
            let rot_btn =
                egui::Button::new(egui::RichText::new(rot_lbl).size(11.0).strong()).fill(
                    if rot != VideoRotation::Deg0 {
                        Palette::ACCENT_INDIGO
                    } else {
                        Palette::BG_CARD_ALT
                    },
                );
            if ui
                .add_enabled(media.has_video, rot_btn)
                .on_hover_text(s.video_rotation)
                .clicked()
            {
                let next_rot = rot.next();
                self.settings.export.video_rotation = next_rot;
                save_settings(&self.settings);
                self.player.set_rotation(&media.path, media.has_video, next_rot);
                self.sync_player_preview_filters(self.active_tab == WorkspaceTab::EditAndExport);
            }
        });
        ui.label(
            egui::RichText::new(s.transport_hint)
                .size(10.5)
                .color(Palette::TEXT_MUTED),
        );
    }

    fn draw_crop_toolbar(&mut self, ui: &mut egui::Ui, s: &crate::i18n::Strings) {
        let has_video = self.media.as_ref().is_some_and(|m| m.has_video);
        let mut changed = false;
        let mut preview_toggled = false;

        ui.horizontal_wrapped(|ui| {
            let mut crop = self.settings.export.video_crop;
            if ui.add_enabled(has_video, egui::Checkbox::new(&mut crop.enabled, s.crop_enable)).changed() {
                changed = true;
                if !crop.enabled {
                    self.preview_cropped = false;
                    preview_toggled = true;
                }
            }

            if ui.add_enabled(has_video, egui::Button::new(s.crop_taskbar)).clicked() {
                crop = VideoCrop {
                    enabled: true,
                    x: 0.0,
                    y: 0.0,
                    w: 1.0,
                    h: 0.94,
                };
                changed = true;
            }

            let (rw, rh) = rotated_source_dims(
                self.media.as_ref().and_then(|m| m.width),
                self.media.as_ref().and_then(|m| m.height),
                self.settings.export.video_rotation,
            );
            let aspect = rw as f32 / rh.max(1) as f32;
            for (lbl, target_ratio) in [("9:16", 9.0_f32 / 16.0), ("1:1", 1.0_f32), ("16:9", 16.0 / 9.0)] {
                if ui.add_enabled(has_video, egui::Button::new(lbl)).clicked() {
                    // Desired w_px / h_px = target_ratio => (w * aspect) / h = target_ratio
                    let (w, h) = if aspect > target_ratio {
                        ((target_ratio / aspect).clamp(0.1, 1.0), 1.0)
                    } else {
                        (1.0, (aspect / target_ratio).clamp(0.1, 1.0))
                    };
                    crop = VideoCrop {
                        enabled: true,
                        x: (1.0 - w) * 0.5,
                        y: (1.0 - h) * 0.5,
                        w,
                        h,
                    };
                    changed = true;
                }
            }

            if ui.add_enabled(has_video, egui::Button::new(s.crop_reset)).clicked() {
                crop = VideoCrop::default();
                self.preview_cropped = false;
                changed = true;
                preview_toggled = true;
            }

            if crop.enabled
                && ui
                    .add_enabled(
                        has_video,
                        egui::Checkbox::new(&mut self.preview_cropped, s.crop_preview_toggle),
                    )
                    .changed()
            {
                preview_toggled = true;
            }

            if changed {
                crop.clamp_valid();
                self.settings.export.video_crop = crop;
                save_settings(&self.settings);
                if self.preview_cropped {
                    preview_toggled = true;
                }
            }
        });

        if preview_toggled {
            self.sync_player_preview_filters(true);
        }
    }

    fn draw_songs_card(
        &mut self,
        ui: &mut egui::Ui,
        s: &crate::i18n::Strings,
        max_scroll_height: f32,
        scroll_id: &str,
    ) {
        card_frame().show(ui, |ui| {
            ui.set_max_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!("{} ({})", s.tracks_title, self.segments.len()))
                        .strong()
                        .size(14.0),
                );
                if !self.segments.is_empty() {
                    let all_selected = self.segments.iter().all(|seg| seg.enabled);
                    let any_selected = self.segments.iter().any(|seg| seg.enabled);
                    let mut select_all = all_selected;
                    let cb = egui::Checkbox::new(&mut select_all, s.select_all)
                        .indeterminate(any_selected && !all_selected);
                    if ui.add(cb).on_hover_text(s.select_all_hint).changed() {
                        for seg in &mut self.segments {
                            seg.enabled = select_all;
                        }
                    }
                }
                if ui
                    .add_enabled(
                        !self.is_busy && !self.segments.is_empty(),
                        egui::Button::new(s.translate_btn),
                    )
                    .clicked()
                {
                    self.run_translate_titles();
                }
                if ui
                    .add_enabled(self.media.is_some(), egui::Button::new(s.add_manual))
                    .clicked()
                {
                    let dur = self
                        .media
                        .as_ref()
                        .map(|m| m.duration_secs)
                        .unwrap_or(60.0);
                    let start = self.timeline.playhead_secs.min(dur - 5.0).max(0.0);
                    let end = (start + 180.0).min(dur);
                    let next_id = self.segments.iter().map(|x| x.id).max().unwrap_or(0) + 1;
                    self.segments.push(SongSegment {
                        id: next_id,
                        start_secs: start,
                        end_secs: end,
                        enabled: true,
                        title: String::new(),
                        artist: String::new(),
                        detected_lang: String::new(),
                        music_confidence: 1.0,
                        id_confidence: 0.0,
                        id_status: IdStatus::Manual,
                        transcript: String::new(),
                        candidates: Vec::new(),
                    });
                    self.selected_idx = Some(self.segments.len() - 1);
                    self.sync_time_inputs();
                }
            });
            ui.add_space(4.0);

            let mut scroll = egui::ScrollArea::vertical()
                .id_salt(scroll_id)
                .auto_shrink([false, false]);
            if max_scroll_height.is_finite() {
                scroll = scroll.max_height(max_scroll_height);
            }
            scroll.show(ui, |ui| {
                if self.segments.is_empty() {
                    ui.label(
                        egui::RichText::new(s.no_segments).color(Palette::TEXT_MUTED),
                    );
                } else {
                    let mut clicked_idx = None;
                    for (idx, seg) in self.segments.iter_mut().enumerate() {
                        let is_sel = self.selected_idx == Some(idx);
                        let bg = if is_sel {
                            Palette::BG_CARD_ALT
                        } else {
                            Palette::BG_CARD
                        };
                        let stroke = if is_sel {
                            egui::Stroke::new(1.4_f32, Palette::ACCENT_INDIGO)
                        } else {
                            egui::Stroke::new(1.0_f32, Palette::BORDER)
                        };
                        let mut cb_right = 0.0_f32;
                        let resp = egui::Frame::new()
                            .fill(bg)
                            .stroke(stroke)
                            .corner_radius(egui::CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                let row_h = ui.spacing().interact_size.y + 2.0;
                                ui.allocate_ui_with_layout(
                                    egui::vec2(ui.available_width(), row_h),
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if seg.id_status == IdStatus::LowConfidence {
                                            badge(
                                                ui,
                                                &format!("⚠ {:.0}%", seg.id_confidence * 100.0),
                                                Palette::ACCENT_AMBER,
                                            );
                                        } else if seg.id_status == IdStatus::Unidentified
                                            && !seg.transcript.is_empty()
                                        {
                                            badge(ui, "?", Palette::ACCENT_CORAL);
                                        }
                                        if !seg.detected_lang.is_empty() {
                                            badge(ui, &seg.detected_lang, Palette::ACCENT_CYAN);
                                        }
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "{} - {}",
                                                format_timestamp(seg.start_secs),
                                                format_timestamp(seg.end_secs)
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(Palette::TEXT_MUTED),
                                        );
                                        let left_w = ui.available_width().max(40.0);
                                        ui.allocate_ui_with_layout(
                                            egui::vec2(left_w, ui.spacing().interact_size.y),
                                            egui::Layout::left_to_right(egui::Align::Center),
                                            |ui| {
                                                let cb = ui.checkbox(&mut seg.enabled, "");
                                                cb_right = cb.rect.right();
                                                let title_text = format_song_label(
                                                    seg,
                                                    &self.settings.export,
                                                    self.settings.ui_lang,
                                                );
                                                ui.add(
                                                    egui::Label::new(
                                                        egui::RichText::new(title_text).strong(),
                                                    )
                                                    .truncate(),
                                                );
                                            },
                                        );
                                    },
                                );
                            });
                        let click_rect = egui::Rect::from_min_max(
                            egui::pos2(cb_right + 4.0, resp.response.rect.top()),
                            resp.response.rect.max,
                        );
                        if ui
                            .interact(
                                click_rect,
                                ui.id().with((scroll_id, "track_row_click", seg.id)),
                                egui::Sense::click(),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            clicked_idx = Some(idx);
                        }
                        ui.add_space(4.0);
                    }
                    if let Some(i) = clicked_idx {
                        self.selected_idx = Some(i);
                        let target_t = self.segments[i].start_secs;
                        let target_end = self.segments[i].end_secs;
                        let total_dur = self
                            .media
                            .as_ref()
                            .map(|m| m.duration_secs)
                            .unwrap_or(0.0);
                        self.timeline.focus_segment(target_t, target_end, total_dur);
                        if let Some(media) = &self.media {
                            self.player.seek(&media.path, media.has_video, target_t);
                        }
                        self.sync_time_inputs();
                    }
                }
            });
        });
    }

    fn draw_precision_trim_card(&mut self, ui: &mut egui::Ui, s: &crate::i18n::Strings) {
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(s.song_trim_title)
                        .strong()
                        .size(14.0)
                        .color(Palette::TEXT_PRIMARY),
                );
                if let Some(idx) = self.selected_idx
                    && let Some(seg) = self.segments.get(idx)
                {
                    let title = format_song_label(seg, &self.settings.export, self.settings.ui_lang);
                    badge(ui, &title, Palette::ACCENT_INDIGO);
                    badge(
                        ui,
                        &format!(
                            "{} → {} ({})",
                            format_timestamp_precise(seg.start_secs),
                            format_timestamp_precise(seg.end_secs),
                            format_timestamp(seg.duration_secs())
                        ),
                        Palette::ACCENT_CYAN,
                    );
                }
            });

            let dur = self.media.as_ref().map(|m| m.duration_secs).unwrap_or(0.0);
            match draw_song_precision_timeline(
                ui,
                &mut self.timeline,
                &self.peaks,
                dur,
                &mut self.segments,
                self.selected_idx,
                s.song_trim_empty,
            ) {
                TimelineAction::Seek(t) => {
                    if let Some(media) = &self.media {
                        self.player.seek(&media.path, media.has_video, t);
                    }
                }
                TimelineAction::SegmentEdited(idx) => {
                    if self.selected_idx == Some(idx) {
                        self.sync_time_inputs();
                    }
                }
                TimelineAction::Select { .. } | TimelineAction::None => {}
            }

            if let Some(idx) = self.selected_idx
                && idx < self.segments.len()
            {
                let max_dur = self.media.as_ref().map(|m| m.duration_secs).unwrap_or(99999.0);
                let ph = self.player.playhead_secs;

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new(format!("{}:", s.start_label)).strong());
                    for (lbl, dt) in [
                        ("-1s", -1.0_f64),
                        ("-0.2s", -0.2),
                        ("-0.05s", -0.05),
                        ("+0.05s", 0.05),
                        ("+0.2s", 0.2),
                        ("+1s", 1.0),
                    ] {
                        if ui.small_button(lbl).clicked() {
                            let seg = &mut self.segments[idx];
                            seg.start_secs = (seg.start_secs + dt).clamp(0.0, seg.end_secs - 0.5);
                            self.sync_time_inputs();
                        }
                    }
                    if ui.small_button(s.snap_start).clicked() {
                        let seg = &mut self.segments[idx];
                        seg.start_secs = ph.clamp(0.0, seg.end_secs - 0.5);
                        self.sync_time_inputs();
                    }
                    if let Some(media) = &self.media
                        && ui.small_button(s.test_intro_btn).clicked()
                    {
                        let seg = &self.segments[idx];
                        self.player.start_playback(
                            &media.path,
                            media.has_video,
                            seg.start_secs,
                            Some((seg.start_secs + 4.0).min(seg.end_secs)),
                            1.0,
                        );
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new(format!("{}:", s.end_label)).strong());
                    for (lbl, dt) in [
                        ("-1s", -1.0_f64),
                        ("-0.2s", -0.2),
                        ("-0.05s", -0.05),
                        ("+0.05s", 0.05),
                        ("+0.2s", 0.2),
                        ("+1s", 1.0),
                    ] {
                        if ui.small_button(lbl).clicked() {
                            let seg = &mut self.segments[idx];
                            seg.end_secs = (seg.end_secs + dt).clamp(seg.start_secs + 0.5, max_dur);
                            self.sync_time_inputs();
                        }
                    }
                    if ui.small_button(s.snap_end).clicked() {
                        let seg = &mut self.segments[idx];
                        seg.end_secs = ph.clamp(seg.start_secs + 0.5, max_dur);
                        self.sync_time_inputs();
                    }
                    if let Some(media) = &self.media
                        && ui.small_button(s.test_outro_btn).clicked()
                    {
                        let seg = &self.segments[idx];
                        let from = (seg.end_secs - 4.0).max(seg.start_secs);
                        self.player.start_playback(
                            &media.path,
                            media.has_video,
                            from,
                            Some(seg.end_secs),
                            1.0,
                        );
                    }
                });
            }
        });
    }
}

impl eframe::App for UtakiriApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.theme_applied {
            apply_studio_theme(ctx);
            self.refresh_model_cache();
            self.theme_applied = true;
        }

        self.poll_worker();
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close && self.media.is_some()
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.show_close_confirm = true;
        }
        self.handle_dropped_files(ctx);
        self.handle_keyboard_transport(ctx);

        let _ = self.player.update_and_texture(ctx);
        self.timeline.playhead_secs = self.player.playhead_secs;
        if self.player.is_playing {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        } else if self.is_busy || self.active_download.is_some() || self.media.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }

        let s = strings(self.settings.ui_lang);

        // Top studio header bar
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(Palette::BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(14, 10)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("UTAKIRI")
                                    .size(19.0)
                                    .strong()
                                    .color(Palette::TEXT_PRIMARY),
                            );
                            badge(ui, "歌切り · Malabi", Palette::ACCENT_CORAL);
                        });
                        ui.label(
                            egui::RichText::new(s.subtitle)
                                .size(11.5)
                                .color(Palette::TEXT_MUTED),
                        );
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // ES / EN toggle
                        let lang_label = match self.settings.ui_lang {
                            UiLang::Es => "ES",
                            UiLang::En => "EN",
                        };
                        if ui.button(lang_label).clicked() {
                            self.settings.ui_lang = match self.settings.ui_lang {
                                UiLang::Es => UiLang::En,
                                UiLang::En => UiLang::Es,
                            };
                            save_settings(&self.settings);
                        }

                        if ui.button(s.settings_btn).clicked() {
                            self.settings_modal.refresh_secrets();
                            self.show_settings_modal = true;
                        }

                        let missing_core = !is_model_installed(ModelId::Yamnet)
                            || !is_model_installed(self.settings.detection.whisper_model);
                        let models_text = if missing_core {
                            format!("● {}", s.models_btn)
                        } else {
                            s.models_btn.to_string()
                        };
                        let m_btn = egui::Button::new(
                            egui::RichText::new(models_text).color(if missing_core {
                                Palette::ACCENT_AMBER
                            } else {
                                Palette::TEXT_PRIMARY
                            }),
                        );
                        if ui.add(m_btn).clicked() {
                            self.refresh_model_cache();
                            self.show_models_modal = true;
                        }

                        let has_media = self.media.is_some();
                        let has_enabled = self.segments.iter().any(|seg| seg.enabled);

                        let id_btn = egui::Button::new(
                            egui::RichText::new(s.identify_all_btn).strong(),
                        )
                        .fill(Palette::ACCENT_INDIGO);
                        if ui
                            .add_enabled(has_media && has_enabled && !self.is_busy, id_btn)
                            .clicked()
                        {
                            let enabled_idx: Vec<usize> = (0..self.segments.len())
                                .filter(|&i| self.segments[i].enabled)
                                .collect();
                            self.run_identification(enabled_idx);
                        }

                        let detect_btn = egui::Button::new(
                            egui::RichText::new(s.analyze_btn).strong(),
                        )
                        .fill(Palette::ACCENT_CORAL);
                        if ui
                            .add_enabled(has_media && !self.is_busy, detect_btn)
                            .clicked()
                        {
                            self.run_song_detection();
                        }

                        if ui.add_enabled(!self.is_busy, egui::Button::new(s.open_video)).clicked()
                            && let Some(path) = rfd::FileDialog::new()
                                .add_filter("Media", &["mkv", "mp4", "webm", "mov", "m4a", "mp3", "flac", "wav"])
                                .pick_file()
                        {
                            self.load_media_file(path);
                        }
                    });
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.url_input)
                            .hint_text(s.paste_url)
                            .desired_width(360.0),
                    );
                    if ui
                        .add_enabled(
                            !self.is_busy && !self.url_input.trim().is_empty(),
                            egui::Button::new(s.download_url),
                        )
                        .clicked()
                    {
                        self.fetch_url_vod();
                    }

                    if let Some(m) = &self.media {
                        ui.separator();
                        badge(ui, &m.file_name, Palette::ACCENT_CYAN);
                        badge(ui, &format_timestamp(m.duration_secs), Palette::ACCENT_INDIGO);
                    }
                });
            });

        // Bottom status bar (outermost bottom edge)
        egui::TopBottomPanel::bottom("status_bar")
            .frame(
                egui::Frame::new()
                    .fill(Palette::BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(14, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(&self.status_text)
                            .size(12.0)
                            .color(Palette::TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.is_busy {
                            if self.can_stop_op {
                                let stopping = self.op_cancel.load(Ordering::Relaxed);
                                let lbl = match (self.settings.ui_lang, stopping) {
                                    (UiLang::Es, true) => "Deteniendo...",
                                    (UiLang::Es, false) => "⏹ Detener",
                                    (UiLang::En, true) => "Stopping...",
                                    (UiLang::En, false) => "⏹ Stop",
                                };
                                let btn = egui::Button::new(
                                    egui::RichText::new(lbl)
                                        .size(11.5)
                                        .color(egui::Color32::WHITE),
                                )
                                .fill(Palette::ACCENT_CORAL);
                                if ui.add_enabled(!stopping, btn).clicked() {
                                    self.op_cancel.store(true, Ordering::Relaxed);
                                }
                            }
                            let bar_txt = format_progress_bar_text(
                                &self.status_text,
                                self.busy_fraction,
                                self.settings.ui_lang,
                            );
                            let bar_w = (ui.available_width() * 0.55).clamp(260.0, 420.0);
                            ui.add(
                                egui::ProgressBar::new(self.busy_fraction)
                                    .desired_width(bar_w)
                                    .text(
                                        egui::RichText::new(bar_txt)
                                            .size(12.0)
                                            .color(egui::Color32::WHITE),
                                    ),
                            );
                            ui.spinner();
                        }
                        let enabled_cnt = self.segments.iter().filter(|x| x.enabled).count();
                        if !self.segments.is_empty() {
                            badge(
                                ui,
                                &format!("{enabled_cnt}/{} selec.", self.segments.len()),
                                Palette::ACCENT_EMERALD,
                            );
                        }
                        if !self.settings.export.video_crop.is_full_frame() {
                            badge(ui, "✂ Crop", Palette::ACCENT_CYAN);
                        }
                        if self.settings.export.preset != crate::types::ExportPreset::Original {
                            badge(
                                ui,
                                self.settings.export.preset.label(self.settings.ui_lang),
                                Palette::ACCENT_AMBER,
                            );
                        }
                    });
                });
            });

        // DaVinci-style centered bottom workspace switcher bar (directly above status_bar)
        egui::TopBottomPanel::bottom("tabs_bar")
            .frame(
                egui::Frame::new()
                    .fill(Palette::BG_BASE)
                    .stroke(egui::Stroke::new(1.0_f32, Palette::BORDER))
                    .inner_margin(egui::Margin::symmetric(14, 7)),
            )
            .show(ctx, |ui| {
                let tab_w = 215.0_f32;
                let tab_h = 38.0_f32;
                let gap = 8.0_f32;
                let total_w = tab_w * 2.0 + gap + 12.0;
                let side_pad = ((ui.available_width() - total_w) * 0.5).max(0.0);

                ui.horizontal(|ui| {
                    ui.add_space(side_pad);
                    egui::Frame::new()
                        .fill(Palette::BG_PANEL)
                        .stroke(egui::Stroke::new(1.0_f32, Palette::BORDER))
                        .corner_radius(egui::CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(5, 4))
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for (tab, label) in [
                                (WorkspaceTab::Detect, s.workspace_tab_detect),
                                (WorkspaceTab::EditAndExport, s.workspace_tab_edit),
                            ] {
                                let active = self.active_tab == tab;
                                let btn = egui::Button::new(
                                    egui::RichText::new(label).size(13.5).strong().color(
                                        if active {
                                            egui::Color32::WHITE
                                        } else {
                                            Palette::TEXT_MUTED
                                        },
                                    ),
                                )
                                .fill(if active {
                                    Palette::BG_CARD_ALT
                                } else {
                                    egui::Color32::TRANSPARENT
                                })
                                .corner_radius(egui::CornerRadius::same(7))
                                .min_size(egui::vec2(tab_w, tab_h));

                                let resp = ui.add(btn);
                                if active {
                                    let bar = egui::Rect::from_min_max(
                                        egui::pos2(resp.rect.left() + 18.0, resp.rect.bottom() - 3.0),
                                        egui::pos2(resp.rect.right() - 18.0, resp.rect.bottom()),
                                    );
                                    ui.painter().rect_filled(
                                        bar,
                                        egui::CornerRadius::same(2),
                                        Palette::ACCENT_CORAL,
                                    );
                                }
                                if resp.clicked() && !active {
                                    self.active_tab = tab;
                                    self.sync_player_preview_filters(
                                        tab == WorkspaceTab::EditAndExport,
                                    );
                                }
                            }
                        });
                });
            });

        match self.active_tab {
            WorkspaceTab::Detect => {
        // Tab 1: Detection & Identification Workspace
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("workspace_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
            // 1. Video Preview + Transport + Waveform Timeline card
            card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    // LEFT: Embedded lightweight video preview + transport bar
                    ui.vertical(|ui| {
                        self.draw_video_preview_box(ctx, ui, egui::vec2(320.0, 180.0), false);
                        ui.add_space(4.0);
                        self.draw_transport_controls(ui, s);
                    });

                    ui.add_space(6.0);

                    // RIGHT: Interactive Waveform & Timeline
                    ui.vertical(|ui| {
                        ui.label(
                            egui::RichText::new(s.timeline_title)
                                .strong()
                                .size(14.0)
                                .color(Palette::TEXT_PRIMARY),
                        );

                        let dur = self.media.as_ref().map(|m| m.duration_secs).unwrap_or(0.0);
                        match draw_timeline(
                            ui,
                            &mut self.timeline,
                            &self.peaks,
                            dur,
                            &mut self.segments,
                            self.selected_idx,
                            s.drop_hint,
                        ) {
                            TimelineAction::Select { idx, seek_secs } => {
                                self.selected_idx = Some(idx);
                                self.sync_time_inputs();
                                if let Some(media) = &self.media {
                                    self.player.seek(&media.path, media.has_video, seek_secs);
                                }
                            }
                            TimelineAction::Seek(t) => {
                                if let Some(media) = &self.media {
                                    self.player.seek(&media.path, media.has_video, t);
                                }
                            }
                            TimelineAction::SegmentEdited(idx) => {
                                if self.selected_idx == Some(idx) {
                                    self.sync_time_inputs();
                                }
                            }
                            TimelineAction::None => {}
                        }
                    });
                });
            });

            ui.add_space(8.0);

            // 2. Lower Split: Tracks list (left) + Inspector (right)
            ui.columns(2, |cols| {
                // LEFT: Detected Songs List + AI Detection Settings
                cols[0].vertical(|ui| {
                    self.draw_songs_card(ui, s, 215.0, "tracks_scroll");

                    ui.add_space(8.0);

                    // Compact Quick Stream Controls card (full AI/Network/Detection settings live in ⚙ Settings modal)
                    card_frame().show(ui, |ui| {
                        let mut changed = false;
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(s.quick_controls_title)
                                    .strong()
                                    .size(13.5),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button(s.settings_btn).clicked() {
                                    self.settings_modal.refresh_secrets();
                                    self.show_settings_modal = true;
                                }
                                let mode_lbl = if self.settings.detection.fast_pass {
                                    "Fast-Pass"
                                } else {
                                    "Kim Vocal 2"
                                };
                                badge(ui, mode_lbl, Palette::ACCENT_CYAN);
                                if self.settings.detection.use_ollama {
                                    badge(ui, &self.settings.detection.ollama_model, Palette::ACCENT_INDIGO);
                                }
                                if self.settings.detection.use_gemini {
                                    badge(ui, "Gemini", Palette::ACCENT_AMBER);
                                }
                            });
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(s.singing_lang);
                            egui::ComboBox::from_id_salt("lang_hint")
                                .selected_text(self.settings.detection.language_hint.short_label())
                                .show_ui(ui, |ui| {
                                    for hint in SingingLanguageHint::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.settings.detection.language_hint,
                                                hint,
                                                hint.short_label(),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                    }
                                });

                            changed |= ui
                                .checkbox(
                                    &mut self.settings.detection.auto_identify,
                                    s.auto_identify,
                                )
                                .changed();
                            changed |= ui
                                .checkbox(&mut self.settings.detection.use_lrclib, s.use_lrclib)
                                .changed();
                        });

                        ui.horizontal(|ui| {
                            changed |= ui
                                .checkbox(
                                    &mut self.settings.detection.isolate_vocals,
                                    s.isolate_vocals,
                                )
                                .changed();
                            changed |= ui
                                .checkbox(
                                    &mut self.settings.detection.translate_titles,
                                    s.translate_titles,
                                )
                                .changed();
                        });

                        if changed {
                            save_settings(&self.settings);
                        }
                    });
                });

                // RIGHT: Song Inspector + YouTube Chapters & Export
                cols[1].vertical(|ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("right_scroll")
                        .show(ui, |ui| {
                            card_frame().show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(s.inspector_title)
                                        .strong()
                                        .size(14.0),
                                );

                                let mut reidentify_sel = None;
                                let mut delete_sel = None;
                                let mut merge_sel = None;
                                let mut split_sel = None;

                                if let Some(idx) = self.selected_idx
                                    && idx < self.segments.len()
                                {
                                    let max_dur = self
                                        .media
                                        .as_ref()
                                        .map(|m| m.duration_secs)
                                        .unwrap_or(99999.0);
                                    let can_merge = idx + 1 < self.segments.len();
                                    let ph = self.player.playhead_secs;
                                    let can_split = !self.is_busy
                                        && ph > self.segments[idx].start_secs + 5.0
                                        && ph < self.segments[idx].end_secs - 5.0;

                                    ui.horizontal(|ui| {
                                        if let Some(media) = &self.media {
                                            if ui.button(s.play_preview).clicked() {
                                                let seg = &self.segments[idx];
                                                self.player.start_playback(
                                                    &media.path,
                                                    media.has_video,
                                                    seg.start_secs,
                                                    Some(seg.end_secs),
                                                    1.0,
                                                );
                                            }
                                        }
                                        if ui
                                            .add_enabled(
                                                !self.is_busy,
                                                egui::Button::new(s.reidentify),
                                            )
                                            .clicked()
                                        {
                                            reidentify_sel = Some(idx);
                                        }
                                        if ui
                                            .add_enabled(can_merge, egui::Button::new(s.merge_next))
                                            .clicked()
                                        {
                                            merge_sel = Some(idx);
                                        }
                                        if ui
                                            .add_enabled(can_split, egui::Button::new(s.split_here))
                                            .clicked()
                                        {
                                            split_sel = Some((idx, ph));
                                        }
                                        if ui.button(s.delete_seg).clicked() {
                                            delete_sel = Some(idx);
                                        }
                                    });

                                    let seg = &mut self.segments[idx];

                                    // Shift entire song segment forward or backward
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(format!("{}:", s.shift_song))
                                                .size(12.0)
                                                .color(Palette::TEXT_MUTED),
                                        );
                                        for (lbl, delta) in [
                                            ("◀ -5s", -5.0_f64),
                                            ("◀ -1s", -1.0),
                                            ("+1s ▶", 1.0),
                                            ("+5s ▶", 5.0),
                                        ] {
                                            if ui.small_button(lbl).clicked() {
                                                let dur = seg.duration_secs();
                                                let max_s = (max_dur - dur).max(0.0);
                                                let ns = (seg.start_secs + delta).clamp(0.0, max_s);
                                                seg.start_secs = ns;
                                                seg.end_secs = (ns + dur).min(max_dur);
                                                self.start_edit =
                                                    format_timestamp_precise(seg.start_secs);
                                                self.end_edit =
                                                    format_timestamp_precise(seg.end_secs);
                                            }
                                        }
                                    });

                                    if seg.id_status == IdStatus::LowConfidence {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "⚠ {:.0}% · {}",
                                                seg.id_confidence * 100.0,
                                                s.low_conf_hint
                                            ))
                                            .small()
                                            .color(Palette::ACCENT_AMBER),
                                        );
                                    } else if seg.id_status == IdStatus::Unidentified
                                        && !seg.transcript.is_empty()
                                    {
                                        ui.label(
                                            egui::RichText::new(format!("⚠ {}", s.unidentified_hint))
                                                .small()
                                                .color(Palette::ACCENT_CORAL),
                                        );
                                    }

                                    egui::Grid::new("inspector_fields")
                                        .num_columns(2)
                                        .show(ui, |ui| {
                                            ui.label(s.title_label);
                                            ui.add(
                                                egui::TextEdit::singleline(&mut seg.title)
                                                    .desired_width(f32::INFINITY),
                                            );
                                            ui.end_row();

                                            ui.label(s.artist_label);
                                            ui.add(
                                                egui::TextEdit::singleline(&mut seg.artist)
                                                    .desired_width(f32::INFINITY),
                                            );
                                            ui.end_row();
                                        });

                                    ui.horizontal(|ui| {
                                        ui.label(s.start_label);
                                        if ui.small_button("-1s").clicked() {
                                            seg.start_secs = (seg.start_secs - 1.0).max(0.0);
                                            self.start_edit =
                                                format_timestamp_precise(seg.start_secs);
                                        }
                                        if ui
                                            .add(
                                                egui::TextEdit::singleline(&mut self.start_edit)
                                                    .desired_width(68.0),
                                            )
                                            .lost_focus()
                                            && let Some(t) = parse_timestamp(&self.start_edit)
                                        {
                                            seg.start_secs = t.min(seg.end_secs - 2.0).max(0.0);
                                        }
                                        if ui.small_button("+1s").clicked() {
                                            seg.start_secs =
                                                (seg.start_secs + 1.0).min(seg.end_secs - 2.0);
                                            self.start_edit =
                                                format_timestamp_precise(seg.start_secs);
                                        }
                                        if ui.small_button(s.snap_start).clicked() {
                                            let ph = self.player.playhead_secs;
                                            seg.start_secs = ph.min(seg.end_secs - 2.0).max(0.0);
                                            self.start_edit =
                                                format_timestamp_precise(seg.start_secs);
                                        }
                                    });

                                    ui.horizontal(|ui| {
                                        ui.label(s.end_label);
                                        if ui.small_button("-1s").clicked() {
                                            seg.end_secs =
                                                (seg.end_secs - 1.0).max(seg.start_secs + 2.0);
                                            self.end_edit = format_timestamp_precise(seg.end_secs);
                                        }
                                        if ui
                                            .add(
                                                egui::TextEdit::singleline(&mut self.end_edit)
                                                    .desired_width(68.0),
                                            )
                                            .lost_focus()
                                            && let Some(t) = parse_timestamp(&self.end_edit)
                                        {
                                            seg.end_secs =
                                                t.max(seg.start_secs + 2.0).min(max_dur);
                                        }
                                        if ui.small_button("+1s").clicked() {
                                            seg.end_secs = (seg.end_secs + 1.0).min(max_dur);
                                            self.end_edit = format_timestamp_precise(seg.end_secs);
                                        }
                                        if ui.small_button(s.snap_end).clicked() {
                                            let ph = self.player.playhead_secs;
                                            seg.end_secs =
                                                ph.max(seg.start_secs + 2.0).min(max_dur);
                                            self.end_edit = format_timestamp_precise(seg.end_secs);
                                        }
                                    });

                                    if !seg.transcript.is_empty() {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(s.transcript_label)
                                                    .size(12.0)
                                                    .color(Palette::TEXT_MUTED),
                                            );
                                            if ui.small_button(s.search_browser).clicked() {
                                                let url = build_browser_search_url(
                                                    &seg.transcript,
                                                    &seg.detected_lang,
                                                );
                                                crate::media::open_external(&url);
                                            }
                                        });
                                        ui.add(
                                            egui::TextEdit::multiline(&mut seg.transcript)
                                                .desired_rows(2)
                                                .desired_width(f32::INFINITY),
                                        );
                                    }

                                    ui.label(
                                        egui::RichText::new(s.candidates_label)
                                            .size(12.0)
                                            .color(Palette::TEXT_MUTED),
                                    );
                                    if seg.candidates.is_empty() {
                                        ui.label(
                                            egui::RichText::new(s.no_candidates)
                                                .small()
                                                .color(Palette::TEXT_MUTED),
                                        );
                                    } else {
                                        let mut apply_cand: Option<usize> = None;
                                        for (ci, cand) in seg.candidates.iter().enumerate() {
                                            ui.horizontal(|ui| {
                                                if ui.small_button("✓").clicked() {
                                                    apply_cand = Some(ci);
                                                }
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} - {} ({:.0}% · {})",
                                                        cand.title,
                                                        cand.artist,
                                                        cand.score * 100.0,
                                                        cand.source
                                                    ))
                                                    .small(),
                                                );
                                            });
                                        }
                                        if let Some(ci) = apply_cand {
                                            let chosen = seg.candidates[ci].clone();
                                            seg.title = chosen.title.clone();
                                            seg.artist = chosen.artist.clone();
                                            seg.id_confidence = chosen.score;
                                            seg.id_status = IdStatus::Manual;
                                            save_to_repertoire(
                                                &chosen.title,
                                                &chosen.artist,
                                                &seg.detected_lang,
                                                &seg.transcript,
                                            );
                                        }
                                    }
                                } else {
                                    ui.label(
                                        egui::RichText::new(s.no_segments)
                                            .color(Palette::TEXT_MUTED),
                                    );
                                }

                                if let Some(idx) = reidentify_sel {
                                    self.run_identification(vec![idx]);
                                }
                                if let Some(idx) = merge_sel
                                    && idx + 1 < self.segments.len()
                                {
                                    let next = self.segments.remove(idx + 1);
                                    self.segments[idx].end_secs = next.end_secs;
                                    self.sync_time_inputs();
                                }
                                if let Some((idx, ph)) = split_sel
                                    && idx < self.segments.len()
                                {
                                    let orig_end = self.segments[idx].end_secs;
                                    if ph > self.segments[idx].start_secs + 1.0
                                        && ph < orig_end - 1.0
                                    {
                                        let next_id = self
                                            .segments
                                            .iter()
                                            .map(|s| s.id)
                                            .max()
                                            .unwrap_or(0)
                                            + 1;
                                        self.segments[idx].end_secs = ph - 0.5;
                                        let second = SongSegment {
                                            id: next_id,
                                            start_secs: ph + 0.5,
                                            end_secs: orig_end,
                                            enabled: true,
                                            title: String::new(),
                                            artist: String::new(),
                                            detected_lang: self.segments[idx].detected_lang.clone(),
                                            music_confidence: self.segments[idx].music_confidence,
                                            id_confidence: 0.0,
                                            id_status: IdStatus::Unidentified,
                                            transcript: String::new(),
                                            candidates: Vec::new(),
                                        };
                                        self.segments.insert(idx + 1, second);
                                        self.sync_time_inputs();
                                    }
                                }
                                if let Some(idx) = delete_sel {
                                    self.segments.remove(idx);
                                    self.selected_idx = if self.segments.is_empty() {
                                        None
                                    } else {
                                        Some(idx.min(self.segments.len() - 1))
                                    };
                                    self.sync_time_inputs();
                                }
                            });

                            ui.add_space(8.0);

                            let go_btn = egui::Button::new(
                                egui::RichText::new(s.open_editor_btn)
                                    .strong()
                                    .color(egui::Color32::WHITE),
                            )
                            .fill(Palette::ACCENT_CORAL)
                            .min_size(egui::vec2(ui.available_width(), 34.0));
                            if ui.add(go_btn).clicked() {
                                self.active_tab = WorkspaceTab::EditAndExport;
                                self.sync_player_preview_filters(true);
                            }
                        });
                });
            });
                });
        });
            }
            WorkspaceTab::EditAndExport => {
                let screen_w = ctx.screen_rect().width().max(800.0);
                let left_max = (screen_w * 0.34).clamp(240.0, 410.0);
                let right_max = (screen_w * 0.38).clamp(300.0, 460.0);

                // LEFT SIDEBAR: Songs list
                egui::SidePanel::left("editor_songs_panel")
                    .resizable(true)
                    .default_width(290.0_f32.min(left_max))
                    .min_width(220.0)
                    .max_width(left_max)
                    .frame(
                        egui::Frame::new()
                            .fill(Palette::BG_BASE)
                            .inner_margin(egui::Margin::symmetric(8, 8)),
                    )
                    .show(ctx, |ui| {
                        self.draw_songs_card(ui, s, f32::INFINITY, "editor_tracks_scroll");
                    });

                // RIGHT SIDEBAR: Customizable Export Panel + Platform Presets
                egui::SidePanel::right("editor_export_panel")
                    .resizable(true)
                    .default_width(360.0_f32.min(right_max))
                    .min_width(290.0)
                    .max_width(right_max)
                    .frame(
                        egui::Frame::new()
                            .fill(Palette::BG_BASE)
                            .inner_margin(egui::Margin::symmetric(8, 8)),
                    )
                    .show(ctx, |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("editor_export_scroll")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.set_max_width(ui.available_width());
                                let prev_rot = self.settings.export.video_rotation;
                                match draw_export_panel(
                                    ui,
                                    s,
                                    self.settings.ui_lang,
                                    &mut self.settings.export,
                                    &self.segments,
                                    self.selected_idx,
                                    self.media.is_some(),
                                    self.is_busy,
                                    &mut self.copied_timer,
                                ) {
                                    ExportAction::PickOutputFolder => {
                                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                            self.settings.export.output_dir = dir;
                                            save_settings(&self.settings);
                                        }
                                    }
                                    ExportAction::RunExport => {
                                        save_settings(&self.settings);
                                        self.run_export();
                                    }
                                    ExportAction::None => {}
                                }
                                if self.settings.export.video_rotation != prev_rot {
                                    save_settings(&self.settings);
                                    if let Some(media) = &self.media {
                                        self.player.set_rotation(
                                            &media.path,
                                            media.has_video,
                                            self.settings.export.video_rotation,
                                        );
                                    } else {
                                        self.player.rotation = self.settings.export.video_rotation;
                                    }
                                    self.sync_player_preview_filters(true);
                                }
                            });
                    });

                // CENTER: Large Video Preview + Interactive Crop + Precision Song Trim
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("editor_center_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            card_frame().show(ui, |ui| {
                                let avail_w = (ui.available_width() - 8.0).clamp(200.0, 920.0);
                                let max_h = (ctx.screen_rect().height() * 0.46).clamp(240.0, 500.0);
                                let mut w = avail_w;
                                let mut h = w * 9.0 / 16.0;
                                if h > max_h {
                                    h = max_h;
                                    w = h * 16.0 / 9.0;
                                }
                                ui.vertical_centered(|ui| {
                                    self.draw_video_preview_box(
                                        ctx,
                                        ui,
                                        egui::vec2(w, h),
                                        true,
                                    );
                                });
                                ui.add_space(6.0);
                                self.draw_crop_toolbar(ui, s);
                                ui.add_space(4.0);
                                self.draw_transport_controls(ui, s);
                            });

                            ui.add_space(8.0);
                            self.draw_precision_trim_card(ui, s);
                        });
                });
            }
        }

        // Advanced Settings Modal
        if self.show_settings_modal {
            match draw_settings_modal(
                ctx,
                &mut self.show_settings_modal,
                self.settings.ui_lang,
                s,
                &mut self.settings.detection,
                &mut self.settings.performance,
                &mut self.settings_modal,
                self.active_identify_gpu,
            ) {
                SettingsModalAction::Changed => save_settings(&self.settings),
                SettingsModalAction::ApplyRestartEngine => {
                    save_settings(&self.settings);
                    let pending: Vec<usize> = (0..self.segments.len())
                        .filter(|&i| self.segments[i].id_status == IdStatus::Identifying)
                        .collect();
                    if self.is_busy && self.can_stop_op && !pending.is_empty() {
                        self.pending_reidentify_indices = Some(pending);
                        self.op_cancel.store(true, Ordering::Relaxed);
                        self.status_text = if self.settings.ui_lang == UiLang::Es {
                            "Reiniciando motor de IA con la nueva GPU...".to_string()
                        } else {
                            "Restarting AI engine with new GPU...".to_string()
                        };
                    }
                }
                SettingsModalAction::DetectOllamaModels { url } => {
                    save_settings(&self.settings);
                    let tx = self.tx.clone();
                    spawn_worker(tx, move |tx| {
                        let res = fetch_ollama_models(&url).map(|(_, m)| m);
                        let _ = tx.send(WorkerMsg::OllamaModelsLoaded(res));
                    });
                }
                SettingsModalAction::TestOllama { url, model } => {
                    save_settings(&self.settings);
                    let tx = self.tx.clone();
                    spawn_worker(tx, move |tx| {
                        let models_res = fetch_ollama_models(&url).map(|(_, m)| m);
                        let _ = tx.send(WorkerMsg::OllamaModelsLoaded(models_res));
                        let res = test_ollama_connection(&url, &model);
                        let _ = tx.send(WorkerMsg::ConnTestDone(res));
                    });
                }
                SettingsModalAction::TestSearxng { url } => {
                    save_settings(&self.settings);
                    let tx = self.tx.clone();
                    spawn_worker(tx, move |tx| {
                        let res = test_searxng_connection(&url);
                        let _ = tx.send(WorkerMsg::ConnTestDone(res));
                    });
                }
                SettingsModalAction::None => {}
            }
        }

        // Model Manager Modal
        if self.show_models_modal {
            match draw_model_manager(
                ctx,
                &mut self.show_models_modal,
                self.settings.ui_lang,
                s,
                self.active_download.as_ref(),
                &mut self.installed_cache,
            ) {
                ModelManagerAction::StartDownload(id) => self.start_model_download(id),
                ModelManagerAction::CancelDownload => {
                    self.download_cancel.store(true, Ordering::Relaxed);
                }
                ModelManagerAction::None => {}
            }
        }

        // Close Confirmation Modal
        if self.show_close_confirm {
            let (title, body, cancel_lbl, confirm_lbl) = match self.settings.ui_lang {
                UiLang::Es => (
                    "¿Cerrar Utakiri?",
                    "Hay un proyecto cargado. ¿Estás seguro de que quieres salir?",
                    "Cancelar",
                    "Salir",
                ),
                UiLang::En => (
                    "Close Utakiri?",
                    "A project is currently loaded. Are you sure you want to exit?",
                    "Cancel",
                    "Exit",
                ),
            };
            egui::Window::new(title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.add_space(4.0);
                    ui.label(body);
                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        if ui.button(cancel_lbl).clicked() {
                            self.show_close_confirm = false;
                        }
                        if ui
                            .button(egui::RichText::new(confirm_lbl).color(Palette::ACCENT_CORAL))
                            .clicked()
                        {
                            self.allow_close = true;
                            self.show_close_confirm = false;
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    });
                });
        }
    }
}

fn format_progress_bar_text(status_text: &str, fraction: f32, lang: UiLang) -> String {
    let pct = (fraction * 100.0).clamp(0.0, 100.0);
    let es = lang == UiLang::Es;
    let label: String = if status_text.starts_with("Loading ") {
        if es { "Cargando video" } else { "Loading video" }.to_string()
    } else if status_text.contains("Caching 16 kHz") {
        if es {
            "Cargando video · Audio 16 kHz"
        } else {
            "Loading video · 16 kHz audio"
        }
        .to_string()
    } else if status_text.starts_with("Fetching VOD") {
        if es { "Descargando VOD" } else { "Fetching VOD" }.to_string()
    } else if status_text.starts_with("Analyzing") {
        if es { "Detectando canciones" } else { "Detecting songs" }.to_string()
    } else if status_text.contains("Loading YAMNet") {
        if es {
            "Detectando · Cargando YAMNet"
        } else {
            "Detecting · Loading YAMNet"
        }
        .to_string()
    } else if status_text.contains("DSP fallback") {
        if es {
            "Detectando · Modo DSP"
        } else {
            "Detecting · DSP fallback"
        }
        .to_string()
    } else if status_text.contains("Classifying singing") {
        if es {
            "Detectando canciones (YAMNet)"
        } else {
            "Detecting songs (YAMNet)"
        }
        .to_string()
    } else if status_text.contains("Smoothing song boundaries") {
        if es {
            "Detectando · Suavizando cortes"
        } else {
            "Detecting · Smoothing edges"
        }
        .to_string()
    } else if status_text.contains("Refining edges with Silero VAD") {
        if es {
            "Detectando · Silero VAD"
        } else {
            "Detecting · Silero VAD"
        }
        .to_string()
    } else if status_text.starts_with("Loading Whisper") {
        if es {
            "Paso 1 · Cargando modelo"
        } else {
            "Step 1 · Loading model"
        }
        .to_string()
    } else if status_text.starts_with("Paso ") {
        let localized = if es {
            status_text.to_string()
        } else {
            status_text
                .replace("Paso ", "Step ")
                .replace("Lectura rápida", "Fast-Pass")
                .replace("Rescate", "Rescue")
                .replace("Desempate IA", "AI Tiebreak")
                .replace("listas ", "done ")
        };
        if let Some((prefix, suffix)) = localized.split_once(" (") {
            return format!("{prefix} · {pct:.0}% ({suffix}");
        }
        localized
    } else if let Some(rest) = status_text.strip_prefix("Exporting (") {
        let count_part = rest.split(')').next().unwrap_or("");
        if es {
            format!("Exportando ({count_part})")
        } else {
            format!("Exporting ({count_part})")
        }
    } else if status_text.starts_with("Exporting") {
        if es { "Exportando" } else { "Exporting" }.to_string()
    } else if status_text.starts_with("Resolving English") || status_text.starts_with("Translated ")
    {
        if es { "Traduciendo títulos" } else { "Translating titles" }.to_string()
    } else {
        let clean = status_text.trim_end_matches("...");
        let mut short: String = clean.chars().take(42).collect();
        if clean.chars().count() > 42 {
            short.push('…');
        }
        short
    };

    format!("{label} · {pct:.0}%")
}

fn spawn_worker<F>(tx: Sender<WorkerMsg>, f: F)
where
    F: FnOnce(&Sender<WorkerMsg>) + Send + 'static,
{
    std::thread::spawn(move || {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&tx))) {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("Unexpected worker panic");
            let _ = tx.send(WorkerMsg::Error(format!("Internal worker error: {msg}")));
        }
    });
}
