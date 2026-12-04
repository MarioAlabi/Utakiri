use crate::ai::segmenter::detect_song_segments_from_cache;
use crate::ai::{
    IdentifyEvent, apply_identification_result, identify_segments_batch_with_perf,
    identify_segments_stage1_only_with_perf,
};
use crate::media::{
    build_youtube_chapters, export_segments_with_workers, extract_mono_16k_cached,
    fetch_vod_with_ytdlp, format_song_label, guess_date_from_filename, probe_media,
};
use crate::models::{
    download_model, is_model_installed, load_settings, model_dir, model_spec,
};
use crate::types::{
    AudioExportFormat, DetectionConfig, ExportConfig, ExportMode, IdStatus, MediaInfo, ModelId,
    NamingStyle, PerformanceConfig, SingingLanguageHint, SongSegment, UiLang, VideoRotation,
    WebSearchProvider, format_timestamp, probe_hardware, resolve_concurrency,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

const CLI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// JSON manifest exchanged between `analyze` and `export` (designed for scripts and AI agents).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliManifest {
    pub schema_version: u32,
    pub utakiri_version: String,
    pub media: MediaInfo,
    pub segments: Vec<SongSegment>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Subcommand {
    Analyze,
    Export,
    Run,
    ModelsList,
    ModelsDownload(String),
}

#[derive(Debug, Clone)]
struct CliRequest {
    subcommand: Subcommand,
    input: Option<String>,
    manifest_path: Option<PathBuf>,
    json_output: bool,
    detect_only: bool,
    stage1_only: bool,
    quiet: bool,
    ui_lang: UiLang,
    detection: DetectionConfig,
    export: ExportConfig,
    performance: PerformanceConfig,
}

/// Inspect process arguments before GUI initialization.
/// Returns `Some(ExitCode)` when a CLI / help / version invocation was handled,
/// or `None` when the desktop GUI should start normally.
pub fn maybe_run_cli() -> Option<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let first = args.first()?.as_str();

    match first {
        "-h" | "--help" | "help" => {
            println!("{}", root_help_text());
            Some(ExitCode::SUCCESS)
        }
        "-V" | "--version" => {
            println!("utakiri {CLI_VERSION}");
            Some(ExitCode::SUCCESS)
        }
        "cli" => Some(run_cli(&args[1..])),
        _ => None,
    }
}

fn run_cli(args: &[String]) -> ExitCode {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("{}", cli_help_text());
        return ExitCode::SUCCESS;
    }

    let req = match parse_cli_args(args) {
        Ok(r) => r,
        Err(msg) => {
            eprintln!("Error: {msg}\n\n{}", cli_help_text());
            return ExitCode::from(2);
        }
    };

    match execute_cli(req) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::from(1)
        }
    }
}

fn parse_cli_args(args: &[String]) -> Result<CliRequest, String> {
    let settings = load_settings();
    let mut sub_str = args[0].as_str();
    let mut idx = 1;

    let subcommand = match sub_str {
        "analyze" => Subcommand::Analyze,
        "export" => Subcommand::Export,
        "run" => Subcommand::Run,
        "models" => {
            let action = args.get(1).map(|s| s.as_str()).unwrap_or("list");
            match action {
                "list" => {
                    idx = if args.len() > 1 { 2 } else { 1 };
                    Subcommand::ModelsList
                }
                "download" => {
                    let target = args
                        .get(2)
                        .filter(|s| !s.starts_with('-'))
                        .ok_or("Missing model id for `cli models download <id|recommended|all>`")?
                        .clone();
                    idx = 3;
                    Subcommand::ModelsDownload(target)
                }
                "-h" | "--help" => {
                    return Err(
                        "Usage: utakiri cli models <list|download <id|recommended|all>> [--json]"
                            .to_string(),
                    );
                }
                other => return Err(format!("Unknown models action: {other}")),
            }
        }
        other => return Err(format!("Unknown cli subcommand: {other}")),
    };
    sub_str = args[0].as_str();
    let _ = sub_str;

    let mut req = CliRequest {
        subcommand,
        input: None,
        manifest_path: None,
        json_output: false,
        detect_only: false,
        stage1_only: false,
        quiet: false,
        ui_lang: settings.ui_lang,
        detection: settings.detection,
        export: settings.export,
        performance: settings.performance,
    };

    while idx < args.len() {
        let flag = args[idx].as_str();
        match flag {
            "-h" | "--help" => return Err(cli_help_text()),
            "--json" => req.json_output = true,
            "--detect-only" => req.detect_only = true,
            "--stage1-only" => req.stage1_only = true,
            "-q" | "--quiet" => req.quiet = true,
            "--isolate-vocals" => req.detection.isolate_vocals = true,
            "--no-isolate" => req.detection.isolate_vocals = false,
            "--fast-pass" => req.detection.fast_pass = true,
            "--always-isolate" => {
                req.detection.fast_pass = false;
                req.detection.isolate_vocals = true;
            }
            "--offline" => req.detection.use_lrclib = false,
            "--translate-titles" => req.detection.translate_titles = true,
            "--no-translate-titles" => req.detection.translate_titles = false,
            "--ollama" => req.detection.use_ollama = true,
            "--ollama-url" => {
                req.detection.use_ollama = true;
                req.detection.ollama_url = next_val(args, &mut idx, flag)?.to_string();
            }
            "--ollama-model" => {
                req.detection.use_ollama = true;
                req.detection.ollama_model = next_val(args, &mut idx, flag)?.to_string();
            }
            "--web" => {
                req.detection.web_search_provider =
                    parse_web_provider(next_val(args, &mut idx, flag)?)?;
            }
            "--searxng-url" => {
                req.detection.web_search_provider = WebSearchProvider::Searxng;
                req.detection.searxng_url = next_val(args, &mut idx, flag)?.to_string();
            }
            "--gemini" => req.detection.use_gemini = true,
            "--gemini-model" => {
                req.detection.use_gemini = true;
                req.detection.gemini_model = next_val(args, &mut idx, flag)?.to_string();
            }
            "--no-gemini-audio" => req.detection.gemini_send_audio = false,
            "--manifest" | "--from-manifest" => {
                req.manifest_path = Some(PathBuf::from(next_val(args, &mut idx, flag)?));
            }
            "-o" | "--out" => {
                req.export.output_dir = PathBuf::from(next_val(args, &mut idx, flag)?);
            }
            "--model" => {
                let raw = next_val(args, &mut idx, flag)?;
                req.detection.whisper_model = parse_whisper_model(raw)?;
            }
            "--lang" => {
                let raw = next_val(args, &mut idx, flag)?;
                req.detection.language_hint = parse_lang_hint(raw)?;
            }
            "--threshold" => {
                req.detection.music_threshold =
                    next_f32(args, &mut idx, flag)?.clamp(0.05, 0.95);
            }
            "--min-secs" => {
                req.detection.min_song_secs = next_f64(args, &mut idx, flag)?.max(5.0);
            }
            "--max-gap" => {
                req.detection.max_gap_secs = next_f64(args, &mut idx, flag)?.max(1.0);
            }
            "--padding" => {
                req.detection.edge_padding_secs = next_f64(args, &mut idx, flag)?.max(0.0);
            }
            "--offset" => {
                req.detection.lyric_probe_offset_secs = next_f64(args, &mut idx, flag)?.max(0.0);
            }
            "--mode" => {
                req.export.mode = parse_export_mode(next_val(args, &mut idx, flag)?)?;
            }
            "--format" => {
                req.export.audio_format = parse_audio_format(next_val(args, &mut idx, flag)?)?;
            }
            "--naming" => {
                req.export.naming_style = parse_naming_style(next_val(args, &mut idx, flag)?)?;
            }
            "--singer" => {
                req.export.streamer_name = next_val(args, &mut idx, flag)?.to_string();
            }
            "--date" => {
                req.export.stream_date = next_val(args, &mut idx, flag)?.to_string();
            }
            "--name" => {
                req.export.custom_bundle_name = next_val(args, &mut idx, flag)?.to_string();
            }
            "--reencode" => req.export.fast_stream_copy = false,
            "--copy" => req.export.fast_stream_copy = true,
            "--rotate" => {
                let deg: i32 = next_val(args, &mut idx, flag)?
                    .parse()
                    .map_err(|_| "Invalid integer for --rotate (valid: 0, 90, 180, 270)")?;
                req.export.video_rotation = VideoRotation::from_degrees(deg)?;
            }
            "--no-intro" => req.export.include_intro_chapter = false,
            "--no-chapters" => req.export.also_write_chapters = false,
            "--ui-lang" => {
                req.ui_lang = match next_val(args, &mut idx, flag)?.to_lowercase().as_str() {
                    "es" => UiLang::Es,
                    "en" => UiLang::En,
                    other => return Err(format!("Invalid --ui-lang '{other}' (expected es|en)")),
                };
            }
            val if val.starts_with('-') => {
                return Err(format!("Unknown flag: {val}"));
            }
            pos => {
                if req.subcommand == Subcommand::Export && req.manifest_path.is_none() {
                    req.manifest_path = Some(PathBuf::from(pos));
                } else if req.input.is_none() {
                    req.input = Some(pos.to_string());
                } else {
                    return Err(format!("Unexpected extra argument: {pos}"));
                }
            }
        }
        idx += 1;
    }

    match req.subcommand {
        Subcommand::Analyze | Subcommand::Run => {
            if req.input.is_none() {
                return Err("Missing <INPUT_OR_URL>".to_string());
            }
        }
        Subcommand::Export => {
            if req.manifest_path.is_none() {
                return Err("Missing --manifest <MANIFEST.json>".to_string());
            }
        }
        Subcommand::ModelsList | Subcommand::ModelsDownload(_) => {}
    }

    Ok(req)
}

fn execute_cli(mut req: CliRequest) -> Result<(), String> {
    match req.subcommand.clone() {
        Subcommand::ModelsList => run_models_list(req.json_output),
        Subcommand::ModelsDownload(target) => {
            run_models_download(&target, req.json_output, req.quiet)
        }
        Subcommand::Analyze => {
            let input = req.input.clone().ok_or("Missing input")?;
            let manifest = analyze_input(
                &input,
                &req.detection,
                &req.performance,
                req.detect_only,
                req.stage1_only,
                req.quiet,
            )?;
            if let Some(ref path) = req.manifest_path {
                write_manifest(path, &manifest)?;
                log_info(req.quiet, &format!("Manifest saved: {}", path.display()));
            }
            if req.json_output {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&manifest)
                        .map_err(|e| format!("JSON serialize error: {e}"))?
                );
            } else {
                print_segments_table(&manifest, &req.export, req.ui_lang);
            }
            Ok(())
        }
        Subcommand::Export => {
            let mpath = req.manifest_path.clone().ok_or("Missing --manifest")?;
            let manifest = read_manifest(&mpath)?;
            run_export_step(
                &manifest,
                &mut req.export,
                &req.performance,
                req.ui_lang,
                req.json_output,
                req.quiet,
            )
        }
        Subcommand::Run => {
            let input = req.input.clone().ok_or("Missing input")?;
            let manifest = analyze_input(
                &input,
                &req.detection,
                &req.performance,
                req.detect_only,
                req.stage1_only,
                req.quiet,
            )?;
            if let Some(ref path) = req.manifest_path {
                write_manifest(path, &manifest)?;
                log_info(req.quiet, &format!("Manifest saved: {}", path.display()));
            }
            if !req.json_output && !req.quiet {
                print_segments_table(&manifest, &req.export, req.ui_lang);
            }
            run_export_step(
                &manifest,
                &mut req.export,
                &req.performance,
                req.ui_lang,
                req.json_output,
                req.quiet,
            )
        }
    }
}

fn analyze_input(
    input: &str,
    det_cfg: &DetectionConfig,
    perf_cfg: &PerformanceConfig,
    detect_only: bool,
    stage1_only: bool,
    quiet: bool,
) -> Result<CliManifest, String> {
    let media_path = if input.starts_with("http://") || input.starts_with("https://") {
        log_info(quiet, "Downloading VOD with yt-dlp...");
        fetch_vod_with_ytdlp(input)?
    } else {
        let p = PathBuf::from(input);
        if !p.exists() {
            return Err(format!("Input file does not exist: {}", p.display()));
        }
        p
    };

    log_info(quiet, &format!("Probing media: {}", media_path.display()));
    let media = probe_media(&media_path)?;

    log_info(quiet, "Extracting / reading audio cache...");
    let (cache_path, _) = extract_mono_16k_cached(
        &media.path,
        media.duration_secs,
        1200,
        perf_cfg.cache_audio_locally,
    )?;

    if !is_model_installed(ModelId::Yamnet) {
        log_info(
            quiet,
            "Warning: YAMNet not installed; using DSP energy fallback. Run `utakiri cli models download recommended` for best accuracy.",
        );
    }

    log_info(quiet, "Detecting song boundaries...");
    let (mut segments, _) =
        detect_song_segments_from_cache(&cache_path, media.duration_secs, det_cfg, |frac, msg| {
            if !quiet {
                eprintln!("[detect {:3.0}%] {msg}", frac * 100.0);
            }
        })?;

    if !detect_only && !segments.is_empty() {
        if !is_model_installed(det_cfg.whisper_model) {
            let id_name = model_cli_name(det_cfg.whisper_model);
            return Err(format!(
                "Whisper model '{id_name}' is not installed. Run: utakiri cli models download {id_name}"
            ));
        }

        let jobs = segments.clone();
        let collected = Arc::new(std::sync::Mutex::new(Vec::new()));
        let translated = Arc::new(std::sync::Mutex::new(Vec::new()));
        let col_cb = Arc::clone(&collected);
        let tr_cb = Arc::clone(&translated);

        let on_event = move |ev| match ev {
            IdentifyEvent::Progress { fraction, text } => {
                if !quiet {
                    eprintln!("[identify {:3.0}%] {text}", fraction * 100.0);
                }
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
                if let Ok(mut guard) = col_cb.lock() {
                    guard.push((
                        segment_id,
                        transcript,
                        detected_lang,
                        candidates,
                        status,
                        translated_title,
                        translated_artist,
                    ));
                }
            }
            IdentifyEvent::TitleTranslated {
                segment_id,
                title,
                artist,
            } => {
                if let Ok(mut guard) = tr_cb.lock() {
                    guard.push((segment_id, title, artist));
                }
            }
        };
        if stage1_only {
            identify_segments_stage1_only_with_perf(
                &media.path,
                &cache_path,
                &jobs,
                det_cfg,
                perf_cfg,
                on_event,
            )?;
        } else {
            identify_segments_batch_with_perf(
                &media.path,
                &cache_path,
                &jobs,
                det_cfg,
                perf_cfg,
                on_event,
            )?;
        }

        if let Ok(results) = collected.lock() {
            for (seg_id, transcript, lang, cands, status, tt, ta) in results.iter() {
                if let Some(seg) = segments.iter_mut().find(|s| s.id == *seg_id) {
                    apply_identification_result(
                        seg,
                        transcript.clone(),
                        lang.clone(),
                        cands.clone(),
                        *status,
                        tt.clone(),
                        ta.clone(),
                    );
                }
            }
        }
        if let Ok(trs) = translated.lock() {
            for (seg_id, title, artist) in trs.iter() {
                if let Some(seg) = segments.iter_mut().find(|s| s.id == *seg_id) {
                    seg.title = title.clone();
                    seg.artist = artist.clone();
                }
            }
        }
    }

    Ok(CliManifest {
        schema_version: 1,
        utakiri_version: CLI_VERSION.to_string(),
        media,
        segments,
    })
}

fn run_export_step(
    manifest: &CliManifest,
    exp_cfg: &mut ExportConfig,
    perf_cfg: &PerformanceConfig,
    ui_lang: UiLang,
    json_output: bool,
    quiet: bool,
) -> Result<(), String> {
    if exp_cfg.stream_date.trim().is_empty()
        && let Some(guessed) = guess_date_from_filename(&manifest.media.file_name)
    {
        exp_cfg.stream_date = guessed;
    }

    let enabled_count = manifest.segments.iter().filter(|s| s.enabled).count();
    if enabled_count == 0 {
        return Err("Manifest has 0 enabled segments to export.".to_string());
    }

    log_info(
        quiet,
        &format!(
            "Exporting {enabled_count} enabled segment(s) to {}...",
            exp_cfg.output_dir.display()
        ),
    );

    let chapters = build_youtube_chapters(&manifest.segments, exp_cfg, ui_lang);
    let plan = resolve_concurrency(perf_cfg, &probe_hardware(), ModelId::WhisperSmall, false);
    let exported = export_segments_with_workers(
        &manifest.media,
        &manifest.segments,
        exp_cfg,
        ui_lang,
        plan.export_workers,
        |i, tot, path| {
            if !quiet {
                eprintln!("[export {i}/{tot}] {path}");
            }
        },
    )?;

    if json_output {
        let out = serde_json::json!({
            "schema_version": 1,
            "output_dir": exp_cfg.output_dir,
            "exported_files": exported,
            "chapters": chapters,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out)
                .map_err(|e| format!("JSON serialize error: {e}"))?
        );
    } else {
        println!("\nExported {} file(s):", exported.len());
        for p in &exported {
            println!("  - {}", p.display());
        }
        if !chapters.is_empty() {
            println!("\nYouTube Chapters:\n{chapters}");
        }
    }
    Ok(())
}

fn run_models_list(json_output: bool) -> Result<(), String> {
    #[derive(Serialize)]
    struct ModelRow {
        id: &'static str,
        name: &'static str,
        size: &'static str,
        installed: bool,
        path: PathBuf,
    }

    let rows: Vec<ModelRow> = ModelId::ALL
        .iter()
        .map(|&id| {
            let spec = model_spec(id);
            ModelRow {
                id: model_cli_name(id),
                name: spec.name,
                size: spec.size_label,
                installed: is_model_installed(id),
                path: model_dir(id),
            }
        })
        .collect();

    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&rows)
                .map_err(|e| format!("JSON serialize error: {e}"))?
        );
    } else {
        println!("{:<22} {:<10} {:<9} {}", "ID", "INSTALLED", "SIZE", "PATH");
        for r in &rows {
            println!(
                "{:<22} {:<10} {:<9} {}",
                r.id,
                if r.installed { "yes" } else { "no" },
                r.size,
                r.path.display()
            );
        }
    }
    Ok(())
}

fn run_models_download(target: &str, json_output: bool, quiet: bool) -> Result<(), String> {
    let ids: Vec<ModelId> = match target.to_lowercase().as_str() {
        "recommended" => vec![ModelId::Yamnet, ModelId::SileroVad, ModelId::WhisperSmall],
        "all" => ModelId::ALL.to_vec(),
        other => vec![parse_any_model(other)?],
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let mut done_ids = Vec::new();

    for id in ids {
        let name = model_cli_name(id);
        log_info(quiet, &format!("Downloading {name}..."));
        let mut last_pct: i32 = -10;
        download_model(id, Arc::clone(&cancel), |p| {
            if !quiet && p.total_bytes > 0 {
                let pct = ((p.downloaded_bytes * 100) / p.total_bytes) as i32;
                if pct >= last_pct + 10 || pct == 100 {
                    last_pct = pct;
                    eprintln!("[{name}] {pct}% ({})", p.file_name);
                }
            }
        })?;
        done_ids.push(name);
    }

    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({ "downloaded": done_ids }))
                .map_err(|e| format!("JSON error: {e}"))?
        );
    } else {
        println!("Installed: {}", done_ids.join(", "));
    }
    Ok(())
}

fn print_segments_table(manifest: &CliManifest, exp_cfg: &ExportConfig, ui_lang: UiLang) {
    println!(
        "\nDetected {} segment(s) in {} ({}):",
        manifest.segments.len(),
        manifest.media.file_name,
        format_timestamp(manifest.media.duration_secs)
    );
    for seg in &manifest.segments {
        let label = format_song_label(seg, exp_cfg, ui_lang);
        let status = match seg.id_status {
            IdStatus::Matched => "MATCH",
            IdStatus::LowConfidence => "LOW",
            IdStatus::Manual => "MANUAL",
            IdStatus::Identifying => "ID...",
            IdStatus::Unidentified => "UNID",
        };
        let lang = if seg.detected_lang.is_empty() {
            "--"
        } else {
            &seg.detected_lang
        };
        println!(
            "  #{:<2} [{} - {}] {:<6} {:<4} {:>3.0}% | {}",
            seg.id,
            format_timestamp(seg.start_secs),
            format_timestamp(seg.end_secs),
            status,
            lang,
            seg.id_confidence * 100.0,
            label
        );
    }
}

fn write_manifest(path: &Path, manifest: &CliManifest) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create directory {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(manifest)
        .map_err(|e| format!("JSON serialize error: {e}"))?;
    fs::write(path, json).map_err(|e| format!("Failed writing {}: {e}", path.display()))
}

fn read_manifest(path: &Path) -> Result<CliManifest, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Cannot read manifest {}: {e}", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid manifest JSON in {}: {e}", path.display()))
}

fn log_info(quiet: bool, msg: &str) {
    if !quiet {
        eprintln!("{msg}");
    }
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Missing value for {flag}"))
}

fn next_f32(args: &[String], idx: &mut usize, flag: &str) -> Result<f32, String> {
    next_val(args, idx, flag)?
        .parse::<f32>()
        .map_err(|_| format!("Invalid number for {flag}"))
}

fn next_f64(args: &[String], idx: &mut usize, flag: &str) -> Result<f64, String> {
    next_val(args, idx, flag)?
        .parse::<f64>()
        .map_err(|_| format!("Invalid number for {flag}"))
}

fn model_cli_name(id: ModelId) -> &'static str {
    match id {
        ModelId::Yamnet => "yamnet",
        ModelId::SileroVad => "silero-vad",
        ModelId::WhisperBase => "whisper-base",
        ModelId::WhisperSmall => "whisper-small",
        ModelId::WhisperLargeV3Turbo => "whisper-large-v3-turbo",
        ModelId::KimVocal2 => "kim-vocal-2",
    }
}

fn parse_any_model(raw: &str) -> Result<ModelId, String> {
    match raw.trim().to_lowercase().as_str() {
        "yamnet" => Ok(ModelId::Yamnet),
        "silero" | "silero-vad" => Ok(ModelId::SileroVad),
        "base" | "whisper-base" => Ok(ModelId::WhisperBase),
        "small" | "whisper-small" => Ok(ModelId::WhisperSmall),
        "large" | "turbo" | "large-v3-turbo" | "whisper-large-v3-turbo" => {
            Ok(ModelId::WhisperLargeV3Turbo)
        }
        "kim" | "kim-vocal-2" => Ok(ModelId::KimVocal2),
        other => Err(format!(
            "Unknown model '{other}'. Valid: yamnet, silero-vad, whisper-base, whisper-small, whisper-large-v3-turbo, kim-vocal-2"
        )),
    }
}

fn parse_whisper_model(raw: &str) -> Result<ModelId, String> {
    match parse_any_model(raw)? {
        m @ (ModelId::WhisperBase | ModelId::WhisperSmall | ModelId::WhisperLargeV3Turbo) => Ok(m),
        _ => Err(format!(
            "Invalid Whisper tier '{raw}'. Valid: base, small, large-v3-turbo"
        )),
    }
}

fn parse_lang_hint(raw: &str) -> Result<SingingLanguageHint, String> {
    match raw.trim().to_lowercase().as_str() {
        "auto" => Ok(SingingLanguageHint::Auto),
        "ja" | "jp" | "japanese" => Ok(SingingLanguageHint::Japanese),
        "ko" | "kr" | "korean" => Ok(SingingLanguageHint::Korean),
        "en" | "english" => Ok(SingingLanguageHint::English),
        "es" | "spanish" => Ok(SingingLanguageHint::Spanish),
        other => Err(format!(
            "Invalid language '{other}'. Valid: auto, ja, ko, en, es"
        )),
    }
}

fn parse_export_mode(raw: &str) -> Result<ExportMode, String> {
    match raw.trim().to_lowercase().as_str() {
        "clips" | "video" => Ok(ExportMode::IndividualVideoClips),
        "audio" => Ok(ExportMode::IndividualAudioTracks),
        "singing-cut" | "cut" => Ok(ExportMode::SingleSingingCutVideo),
        "chapters" => Ok(ExportMode::ChaptersOnly),
        other => Err(format!(
            "Invalid --mode '{other}'. Valid: clips, audio, singing-cut, chapters"
        )),
    }
}

fn parse_audio_format(raw: &str) -> Result<AudioExportFormat, String> {
    match raw.trim().to_lowercase().as_str() {
        "m4a" | "aac" => Ok(AudioExportFormat::M4a),
        "flac" => Ok(AudioExportFormat::Flac),
        "mp3" => Ok(AudioExportFormat::Mp3),
        other => Err(format!(
            "Invalid --format '{other}'. Valid: m4a, flac, mp3"
        )),
    }
}

fn parse_naming_style(raw: &str) -> Result<NamingStyle, String> {
    match raw.trim().to_lowercase().as_str() {
        "title-artist" => Ok(NamingStyle::TitleArtist),
        "title-cover" => Ok(NamingStyle::TitleCoverBy),
        "title-artist-cover" => Ok(NamingStyle::TitleArtistCoverBy),
        "title" | "title-only" => Ok(NamingStyle::TitleOnly),
        other => Err(format!(
            "Invalid --naming '{other}'. Valid: title-artist, title-cover, title-artist-cover, title"
        )),
    }
}

fn parse_web_provider(raw: &str) -> Result<WebSearchProvider, String> {
    match raw.trim().to_lowercase().as_str() {
        "builtin" | "yahoo" | "default" => Ok(WebSearchProvider::Builtin),
        "searxng" => Ok(WebSearchProvider::Searxng),
        "brave" => Ok(WebSearchProvider::Brave),
        "serper" => Ok(WebSearchProvider::Serper),
        other => Err(format!(
            "Invalid --web '{other}'. Valid: builtin, searxng, brave, serper"
        )),
    }
}

fn root_help_text() -> String {
    format!(
        "utakiri {CLI_VERSION} — Local AI singing stream splitter & identifier

USAGE:
  utakiri [MEDIA_FILE]               Launch desktop GUI (optionally loading a file)
  utakiri cli <COMMAND> [OPTIONS]    Run headless CLI (for scripts & AI automation)
  utakiri --help | --version         Show this help or version

CLI COMMANDS:
  utakiri cli analyze <INPUT_OR_URL>   Detect songs + identify lyrics -> JSON manifest
  utakiri cli export  --manifest <F>   Export clips/audio/singing-cut from a manifest
  utakiri cli run     <INPUT_OR_URL>   Analyze + export in one step
  utakiri cli models  <list|download>  List or download AI models headlessly

Run `utakiri cli --help` for full flags and examples."
    )
}

fn cli_help_text() -> String {
    format!(
        "utakiri {CLI_VERSION} cli — Headless mode for scripts & AI agents

SUBCOMMANDS:
  analyze <INPUT_OR_URL>           Analyze local file or YouTube/Twitch URL
  export  --manifest <FILE.json>   Export enabled segments from a JSON manifest
  run     <INPUT_OR_URL>           Run analyze + export end-to-end
  models  list                     Show installed AI models
  models  download <TARGET>        Download: recommended | all | yamnet | silero-vad |
                                   whisper-base | whisper-small | whisper-large-v3-turbo | kim-vocal-2

DETECTION & ID OPTIONS (analyze, run):
  --manifest <PATH>      Save JSON manifest (schema_version=1) to file
  --detect-only          Skip Whisper + online identification (timestamps only)
  --stage1-only          Run only Fast-Pass Stage 1 (raw Whisper + fast online) without Kim/LLM
  --model <TIER>         Whisper model: base | small | large-v3-turbo
  --lang <CODE>          Language hint: auto | ja | ko | en | es
  --threshold <FLOAT>    Music threshold 0.05..0.95 (default 0.35)
  --min-secs <SECS>      Minimum song duration (default 45)
  --max-gap <SECS>       Max instrumental gap to merge (default 14)
  --padding <SECS>       Padding around segment edges (default 1.5)
  --offset <SECS>        Whisper probe offset into song (default 20)
  --fast-pass            Fast-Pass 2-stage pipeline (default: Kim Vocal 2 only on misses)
  --always-isolate       Force Kim Vocal 2 upfront on every song before Whisper
  --isolate-vocals       Allow Kim Vocal 2 vocal isolation (Pass 2 in Fast-Pass mode)
  --no-isolate           Disable Kim Vocal 2 completely
  --offline              Disable Genius/LRCLIB/iTunes/web online lookup
  --translate-titles     Prefer English/romaji JA/KO titles when available (default on)
  --no-translate-titles  Keep raw original JA/KO song titles
  --ollama               Enable Ollama fallback/refiner (local or --ollama-url)
  --ollama-url <URL>     Ollama base URL (implies --ollama, default http://127.0.0.1:11434)
  --ollama-model <NAME>  Ollama model name (implies --ollama, default qwen3.5:9b)
  --web <BACKEND>        Web rescue engine: builtin | searxng | brave | serper
  --searxng-url <URL>    SearXNG base URL (implies --web searxng)
  --gemini               Enable Gemini + Google Search final fallback (reads GEMINI_API_KEY / Keyring)
  --gemini-model <NAME>  Gemini model name (implies --gemini, default gemini-2.5-flash)
  --no-gemini-audio      Do not attach short audio clip to Gemini when Whisper gets <14 chars

EXPORT OPTIONS (export, run):
  -o, --out <DIR>        Output directory (default ~/Videos/Utakiri)
  --mode <MODE>          clips | audio | singing-cut | chapters (default clips)
  --format <FMT>         m4a | flac | mp3 (for --mode audio, default m4a)
  --naming <STYLE>       title-artist | title-cover | title-artist-cover | title
  --singer <NAME>        Streamer/singer name for cover labels
  --date <YYYY-MM-DD>    Stream date (auto-detected from filename if omitted)
  --name <STEM>          Custom output stem for singing-cut / chapters file
  --reencode             Accurate H.264/AAC re-encode instead of fast stream copy
  --copy                 Force fast -c copy mode
  --rotate <DEG>         Rotate video: 0 | 90 | 180 | 270 (re-encodes pixels)
  --no-intro             Omit `00:00 Intro / Chat` chapter
  --no-chapters          Do not write *_chapters.txt

OUTPUT OPTIONS (all commands):
  --json                 Emit structured JSON to stdout (logs go to stderr)
  -q, --quiet            Suppress progress logs on stderr

EXIT CODES:
  0  Success
  1  Runtime / I/O / FFmpeg / model error
  2  Invalid arguments"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_analyze_and_run_flags_cleanly() {
        let args: Vec<String> = vec![
            "analyze",
            "https://www.twitch.tv/videos/12345",
            "--manifest",
            "/tmp/out.json",
            "--model",
            "large-v3-turbo",
            "--lang",
            "ja",
            "--isolate-vocals",
            "--ollama-model",
            "qwen3:14b",
            "--json",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let req = parse_cli_args(&args).expect("analyze args should parse");
        assert_eq!(req.subcommand, Subcommand::Analyze);
        assert_eq!(
            req.input.as_deref(),
            Some("https://www.twitch.tv/videos/12345")
        );
        assert_eq!(req.manifest_path, Some(PathBuf::from("/tmp/out.json")));
        assert_eq!(req.detection.whisper_model, ModelId::WhisperLargeV3Turbo);
        assert_eq!(req.detection.language_hint, SingingLanguageHint::Japanese);
        assert!(req.detection.isolate_vocals);
        assert!(req.detection.use_ollama);
        assert_eq!(req.detection.ollama_model, "qwen3:14b");
        assert!(req.json_output);
    }

    #[test]
    fn parses_v013_homelab_and_gemini_flags() {
        let args: Vec<String> = vec![
            "analyze",
            "vod.mkv",
            "--always-isolate",
            "--ollama-url",
            "http://192.168.110.200:11434",
            "--ollama-model",
            "qwen3.5:9b",
            "--searxng-url",
            "http://192.168.110.200:8888",
            "--gemini",
            "--no-gemini-audio",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let req = parse_cli_args(&args).expect("v0.1.3 flags should parse");
        assert!(!req.detection.fast_pass);
        assert!(req.detection.isolate_vocals);
        assert!(req.detection.use_ollama);
        assert_eq!(req.detection.ollama_url, "http://192.168.110.200:11434");
        assert_eq!(req.detection.ollama_model, "qwen3.5:9b");
        assert_eq!(req.detection.web_search_provider, WebSearchProvider::Searxng);
        assert_eq!(req.detection.searxng_url, "http://192.168.110.200:8888");
        assert!(req.detection.use_gemini);
        assert!(!req.detection.gemini_send_audio);
    }

    #[test]
    fn parses_export_flags_and_rejects_missing_manifest() {
        let missing = parse_cli_args(&["export".to_string()]);
        assert!(missing.is_err());

        let args: Vec<String> = vec![
            "export",
            "--manifest",
            "/tmp/scan.json",
            "--out",
            "/tmp/clips",
            "--mode",
            "singing-cut",
            "--naming",
            "title-cover",
            "--singer",
            "Miku",
            "--date",
            "2026-12-02",
            "--name",
            "Directo Navideno",
            "--reencode",
            "--rotate",
            "90",
            "--no-intro",
            "--ui-lang",
            "es",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let req = parse_cli_args(&args).expect("export args should parse");
        assert_eq!(req.subcommand, Subcommand::Export);
        assert_eq!(req.manifest_path, Some(PathBuf::from("/tmp/scan.json")));
        assert_eq!(req.export.output_dir, PathBuf::from("/tmp/clips"));
        assert_eq!(req.export.mode, ExportMode::SingleSingingCutVideo);
        assert_eq!(req.export.naming_style, NamingStyle::TitleCoverBy);
        assert_eq!(req.export.streamer_name, "Miku");
        assert_eq!(req.export.stream_date, "2026-12-02");
        assert_eq!(req.export.custom_bundle_name, "Directo Navideno");
        assert!(!req.export.fast_stream_copy);
        assert_eq!(req.export.video_rotation, VideoRotation::Deg90);
        assert!(!req.export.include_intro_chapter);
        assert_eq!(req.ui_lang, UiLang::Es);
    }
}
