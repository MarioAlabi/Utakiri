pub mod identifier;
pub mod segmenter;
pub mod vocal_sep;
pub mod whisper;

use crate::ai::identifier::{
    IdentifyOptions, clean_transcript, has_cjk_or_hangul, has_substantial_lyrics,
    identify_from_lyrics_with_options, identify_from_spoken_intro, needs_title_translation,
    save_to_repertoire, translate_song_metadata,
};
use crate::ai::vocal_sep::{
    compute_mdx_spectrograms, kim_model_dims, load_kim_vocal_session_with_device,
    run_kim_on_spectrograms,
};
use crate::ai::whisper::{WhisperEngine, WhisperResult};
use crate::media::{
    ensure_cached_audio_source, extract_stereo_44k_window, read_pcm_16k_window,
};
use crate::models::is_model_installed;
use crate::types::{
    DetectionConfig, IdStatus, ModelId, PerformanceConfig, SongSegment, TrackCandidate,
    probe_hardware, resolve_concurrency,
};
use ndarray::Array4;
use ort::environment::Environment;
#[cfg(not(target_os = "windows"))]
use ort::ep::{ArbitrarilyConfigurableExecutionProvider, ExecutionProvider, WebGPU};
use ort::session::{Session, builder::GraphOptimizationLevel};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

static ORT_ENV: OnceLock<Result<Arc<Environment>, String>> = OnceLock::new();

/// Shared ONNX Runtime environment initialized once per process.
pub fn shared_ort_env() -> Result<Arc<Environment>, String> {
    ORT_ENV
        .get_or_init(|| {
            ort::init()
                .with_name("utakiri")
                .build()
                .map(Arc::new)
                .map_err(|e| format!("Failed initializing ONNX Runtime: {e}"))
        })
        .clone()
}

#[cfg(not(target_os = "windows"))]
fn resolve_hardware_vulkan_gpu_id(preferred_gpu_id: Option<i32>) -> Option<i32> {
    let phys_gpus: Vec<_> = whisper_rs::vulkan::list_devices()
        .into_iter()
        .filter(|d| !d.name.to_lowercase().contains("llvmpipe"))
        .collect();
    preferred_gpu_id
        .and_then(|id| phys_gpus.iter().find(|d| d.id == id).map(|d| d.id))
        .or_else(|| phys_gpus.first().map(|d| d.id))
}

/// Create an optimized CPU ONNX Runtime session from an `.onnx` file.
pub fn load_onnx_session(path: &Path) -> Result<Session, String> {
    load_onnx_session_with_gpu(path, false).map(|(s, _)| s)
}

/// Create an ONNX Runtime session, optionally trying `WebGPU` (`Vulkan` on Linux) with CPU fallback.
pub fn load_onnx_session_with_gpu(
    path: &Path,
    prefer_gpu: bool,
) -> Result<(Session, &'static str), String> {
    load_onnx_session_with_gpu_device(path, prefer_gpu, None)
}

/// Create an ONNX Runtime session targeting a specific Vulkan GPU index when `WebGPU` is enabled.
pub fn load_onnx_session_with_gpu_device(
    path: &Path,
    prefer_gpu: bool,
    preferred_gpu_id: Option<i32>,
) -> Result<(Session, &'static str), String> {
    let env = shared_ort_env()?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);

    #[cfg(not(target_os = "windows"))]
    if prefer_gpu
        && WebGPU::is_available().unwrap_or(false)
        && let Some(gpu_id) = resolve_hardware_vulkan_gpu_id(preferred_gpu_id)
    {
        #[cfg(target_os = "linux")]
        let ep = WebGPU::default()
            .with_dawn_backend_type(ort::ep::webgpu::DawnBackendType::Vulkan)
            .with_arbitrary_config("adapterIndex", gpu_id)
            .build()
            .error_on_failure();
        #[cfg(not(target_os = "linux"))]
        let ep = WebGPU::default()
            .with_arbitrary_config("adapterIndex", gpu_id)
            .build()
            .error_on_failure();

        let webgpu_res: ort::Result<Session> = (|| {
            let mut builder = Session::builder(&env)?;
            if std::env::var_os("UTAKIRI_ORT_VERBOSE").is_some() {
                builder = builder.with_log_level(ort::logging::LogLevel::Verbose)?;
            }
            let mut builder = builder
                .with_execution_providers([ep])?
                .with_optimization_level(GraphOptimizationLevel::Level3)?;
            builder.commit_from_file(path)
        })();
        match webgpu_res {
            Ok(sess) => {
                #[cfg(target_os = "linux")]
                return Ok((sess, "WebGPU Vulkan"));
                #[cfg(not(target_os = "linux"))]
                return Ok((sess, "WebGPU GPU"));
            }
            Err(e) => {
                eprintln!(
                    "[utakiri] WebGPU Vulkan init failed for gpu_id={gpu_id} ({e}); falling back to CPU"
                );
            }
        }
    }
    #[cfg(target_os = "windows")]
    let _ = (prefer_gpu, preferred_gpu_id);

    let sess = Session::builder(&env)
        .map_err(|e| format!("ORT session builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ORT optimization level error: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("ORT threads error: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("Failed loading ONNX model {}: {e}", path.display()))?;

    Ok((sess, "CPU"))
}

/// Progress and per-segment updates emitted during batch song identification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IdentifyEvent {
    Progress { fraction: f32, text: String },
    SegmentIdentified {
        segment_id: u64,
        transcript: String,
        detected_lang: String,
        candidates: Vec<TrackCandidate>,
        status: IdStatus,
        translated_title: Option<String>,
        translated_artist: Option<String>,
    },
    TitleTranslated {
        segment_id: u64,
        title: String,
        artist: String,
    },
}

/// Request payload passed over stdin to `--worker-identify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentifyWorkerRequest {
    pub media_path: PathBuf,
    pub cache_path: PathBuf,
    pub jobs: Vec<SongSegment>,
    pub detection: DetectionConfig,
    pub performance: PerformanceConfig,
}

/// Line-delimited JSON messages emitted over stdout by `--worker-identify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IdentifyWorkerMsg {
    Event(IdentifyEvent),
    Error(String),
    Done,
}

/// Apply identification results to a `SongSegment`, persist canonical high-confidence matches
/// to the local repertoire cache, and apply translated title/artist only when matched (`>= 0.50`).
pub fn apply_identification_result(
    seg: &mut SongSegment,
    transcript: String,
    detected_lang: String,
    candidates: Vec<TrackCandidate>,
    status: IdStatus,
    translated_title: Option<String>,
    translated_artist: Option<String>,
) {
    seg.transcript = transcript;
    seg.detected_lang = detected_lang.to_uppercase();
    seg.id_confidence = candidates.first().map(|c| c.score).unwrap_or(0.0);

    if status == IdStatus::Matched
        && let Some(top) = candidates.first()
    {
        seg.title = top.title.clone();
        seg.artist = top.artist.clone();
        if top.score >= 0.75
            && (top.source.contains("LRCLIB")
                || top.source.contains("VocaDB")
                || top.source.contains("UtaiteDB"))
        {
            save_to_repertoire(
                &top.title,
                &top.artist,
                &seg.detected_lang,
                &seg.transcript,
            );
        }
        if let Some(tt) = translated_title {
            seg.title = tt;
        }
        if let Some(ta) = translated_artist {
            seg.artist = ta;
        }
    } else if seg.id_status != IdStatus::Manual {
        // Do not confidently overwrite the neutral title with a <50% guess;
        // keep suggestions visible in `seg.candidates` for manual review.
        seg.title = format!("Song #{:02}", seg.id);
        seg.artist.clear();
    }

    seg.candidates = candidates;
    seg.id_status = status;
}

/// Encode mono 16 kHz f32 audio into a compact 16-bit RIFF WAV payload for optional Gemini audio rescue.
pub fn pcm_16k_to_wav_bytes(pcm: &[f32]) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1_u16.to_le_bytes());  // PCM format
    out.extend_from_slice(&1_u16.to_le_bytes());  // Mono
    out.extend_from_slice(&16_000_u32.to_le_bytes()); // Sample rate
    out.extend_from_slice(&32_000_u32.to_le_bytes()); // Byte rate
    out.extend_from_slice(&2_u16.to_le_bytes());  // Block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // Bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn probe_window_bounds(seg: &SongSegment, offset: f64, min_dur: f64) -> (f64, f64) {
    let start = (seg.start_secs + offset).min((seg.end_secs - 10.0).max(seg.start_secs));
    let dur = (seg.end_secs - start).clamp(min_dur, 30.0);
    (start, dur)
}

fn collect_rescue_windows(seg: &SongSegment, offset_secs: f64, s1_clean_len: usize) -> Vec<(f64, f64)> {
    let (p1_start, p1_dur) = probe_window_bounds(seg, offset_secs, 8.0);
    let mut windows = vec![(p1_start, p1_dur)];
    let dur = seg.duration_secs();
    if dur < 70.0 {
        return windows;
    }

    let mut try_push = |off: f64, min_sep: f64| {
        let (ws, wd) = probe_window_bounds(seg, off, 10.0);
        if windows.iter().all(|(prev_s, _)| (ws - *prev_s).abs() >= min_sep) {
            windows.push((ws, wd));
        }
    };

    try_push(55.0, 12.0);
    if dur >= 110.0 {
        let mid_offset = (dur * 0.45).clamp(72.0, (dur - 14.0).max(72.0));
        try_push(mid_offset, 14.0);
    }
    if dur >= 140.0 || s1_clean_len < 45 {
        let late_offset = (dur * 0.72).clamp(80.0, (dur - 12.0).max(80.0));
        try_push(late_offset, 14.0);
    }
    windows
}

fn merge_whisper_results(r1: WhisperResult, r2: WhisperResult) -> WhisperResult {
    let c1 = clean_transcript(&r1.text);
    let c2 = clean_transcript(&r2.text);
    if c2.is_empty() {
        return r1;
    }
    let combined_text = if c1.is_empty() {
        r2.text.clone()
    } else {
        format!("{}\n{}", r1.text.trim(), r2.text.trim())
    };
    let lang = if (has_cjk_or_hangul(&c2) && !has_cjk_or_hangul(&c1))
        || (has_cjk_or_hangul(&c2) == has_cjk_or_hangul(&c1)
            && c2.chars().count() > c1.chars().count())
    {
        r2.detected_lang
    } else {
        r1.detected_lang
    };
    WhisperResult {
        text: combined_text,
        detected_lang: lang,
    }
}

fn maybe_transcribe_intro(
    engine: &WhisperEngine,
    state: Option<&mut whisper_rs::WhisperState>,
    cache_path: &Path,
    seg: &SongSegment,
    transcript: &str,
    cfg: &DetectionConfig,
) -> Option<(String, String)> {
    if clean_transcript(transcript).chars().count() >= 14 || seg.start_secs < 4.0 {
        return None;
    }
    let st = state?;
    let intro_start = (seg.start_secs - 12.0).max(0.0);
    let intro_dur = seg.start_secs - intro_start;
    read_pcm_16k_window(cache_path, intro_start, intro_dur)
        .ok()
        .and_then(|pcm| {
            engine
                .transcribe_window_with_state(st, &pcm, cfg.language_hint)
                .ok()
        })
        .map(|ir| (ir.text, ir.detected_lang))
}

fn build_identify_options<'a>(
    cfg: &'a DetectionConfig,
    allow_heavy_rescue: bool,
    audio_wav_bytes: Option<&'a [u8]>,
) -> IdentifyOptions<'a> {
    IdentifyOptions {
        use_online: cfg.use_lrclib,
        allow_heavy_rescue,
        use_ollama: cfg.use_ollama,
        ollama_url: &cfg.ollama_url,
        ollama_model: &cfg.ollama_model,
        web_search_provider: cfg.web_search_provider,
        searxng_url: &cfg.searxng_url,
        use_gemini: cfg.use_gemini,
        gemini_model: &cfg.gemini_model,
        audio_wav_bytes,
    }
}

fn evaluate_segment_candidates(
    transcript: String,
    detected_lang: &str,
    intro_text: Option<(String, String)>,
    audio_wav_bytes: Option<&[u8]>,
    prior_candidates: Vec<TrackCandidate>,
    cfg: &DetectionConfig,
) -> (IdStatus, Vec<TrackCandidate>, String) {
    let opts = build_identify_options(cfg, true, audio_wav_bytes);
    let (mut candidates, mut status) =
        identify_from_lyrics_with_options(&transcript, detected_lang, &opts);
    if !prior_candidates.is_empty() {
        for p in prior_candidates {
            if !candidates
                .iter()
                .any(|c| c.title.eq_ignore_ascii_case(&p.title) && c.artist.eq_ignore_ascii_case(&p.artist))
            {
                candidates.push(p);
            }
        }
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        candidates.truncate(6);
        status = match candidates.first().map(|c| c.score) {
            Some(s) if s >= 0.50 => IdStatus::Matched,
            Some(_) => IdStatus::LowConfidence,
            None => IdStatus::Unidentified,
        };
    }

    let mut full_transcript = transcript;
    if status == IdStatus::Unidentified
        && let Some((intro_txt, intro_lang)) = intro_text
    {
        let (intro_cands, intro_status) =
            identify_from_spoken_intro(&intro_txt, &intro_lang, &opts);
        if !intro_txt.trim().is_empty() {
            full_transcript = format!("{full_transcript}\n[Intro]: {intro_txt}");
        }
        if !intro_cands.is_empty() {
            candidates = intro_cands;
            status = intro_status;
        }
    }

    (status, candidates, full_transcript)
}

fn resolve_and_emit_segment(
    seg: &SongSegment,
    transcript: String,
    detected_lang: String,
    intro_text: Option<(String, String)>,
    audio_wav_bytes: Option<&[u8]>,
    prior_candidates: Vec<TrackCandidate>,
    cfg: &DetectionConfig,
    allow_ollama_translate: bool,
    deferred_translations: Option<&Mutex<Vec<(u64, String, String, String)>>>,
    cb: &dyn Fn(IdentifyEvent),
) -> (IdStatus, Vec<TrackCandidate>, String) {
    let (status, candidates, full_transcript) = evaluate_segment_candidates(
        transcript,
        &detected_lang,
        intro_text,
        audio_wav_bytes,
        prior_candidates,
        cfg,
    );

    emit_identified_event(
        seg.id,
        full_transcript.clone(),
        detected_lang,
        candidates.clone(),
        status,
        cfg,
        allow_ollama_translate,
        deferred_translations,
        cb,
    );
    (status, candidates, full_transcript)
}

fn emit_identified_event(
    seg_id: u64,
    transcript: String,
    detected_lang: String,
    candidates: Vec<TrackCandidate>,
    status: IdStatus,
    cfg: &DetectionConfig,
    allow_ollama_translate: bool,
    deferred_translations: Option<&Mutex<Vec<(u64, String, String, String)>>>,
    cb: &dyn Fn(IdentifyEvent),
) {
    let (translated_title, translated_artist) = if cfg.translate_titles
        && status == IdStatus::Matched
        && let Some(top) = candidates.first()
    {
        let (tt, ta) = translate_song_metadata(
            &top.title,
            &top.artist,
            &detected_lang,
            cfg.use_ollama && allow_ollama_translate,
            &cfg.ollama_url,
            &cfg.ollama_model,
        );
        if cfg.use_ollama
            && !allow_ollama_translate
            && (needs_title_translation(&tt) || needs_title_translation(&ta))
            && let Some(def) = deferred_translations
            && let Ok(mut guard) = def.lock()
        {
            guard.push((seg_id, tt.clone(), ta.clone(), detected_lang.clone()));
        }
        (
            (tt != top.title).then_some(tt),
            (ta != top.artist).then_some(ta),
        )
    } else {
        (None, None)
    };

    cb(IdentifyEvent::SegmentIdentified {
        segment_id: seg_id,
        transcript,
        detected_lang,
        candidates,
        status,
        translated_title,
        translated_artist,
    });
}

fn is_local_ollama_url(url: &str) -> bool {
    let lower = url.to_lowercase();
    lower.is_empty() || lower.contains("127.0.0.1") || lower.contains("localhost")
}

/// Advance `max_frac_bits` atomically so concurrent threads never move the progress bar backwards.
fn emit_monotonic_progress(
    cb: &dyn Fn(IdentifyEvent),
    max_frac_bits: &AtomicU32,
    raw_fraction: f32,
    text: String,
) {
    let clamped = raw_fraction.clamp(0.0, 1.0);
    let mut cur = max_frac_bits.load(Ordering::Relaxed);
    let final_frac = loop {
        let cur_f = f32::from_bits(cur);
        let next_f = cur_f.max(clamped);
        let next_bits = next_f.to_bits();
        if next_bits == cur {
            break next_f;
        }
        match max_frac_bits.compare_exchange_weak(
            cur,
            next_bits,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break next_f,
            Err(actual) => cur = actual,
        }
    };
    cb(IdentifyEvent::Progress {
        fraction: final_frac,
        text,
    });
}

/// Shared GUI + CLI identification pipeline:
/// - **Fast-Pass (`cfg.fast_pass == true`, default):**
///   Stage 1 reads cached 16 kHz PCM windows directly, runs Whisper GPU, and verifies via
///   Repertoire / LRCLIB / Genius (`>= 0.74` & `>= 34` chars, or `>= 0.62` & `>= 42` chars).
///   Stage 2 runs Kim Vocal 2 (`WebGPU Vulkan` when available, CPU fallback) + 2nd window ONLY on
///   unresolved songs, streaming Web/SearXNG results live to the UI as each song finishes.
///   Stage 3 frees Whisper/Kim VRAM and runs local Ollama / Gemini on any still-unmatched songs.
/// - **Always Isolate (`cfg.fast_pass == false`):** runs Kim Vocal 2 upfront on every song.
pub fn identify_segments_batch_with_perf<F>(
    media_path: &Path,
    cache_path: &Path,
    jobs: &[SongSegment],
    cfg: &DetectionConfig,
    perf: &PerformanceConfig,
    on_event: F,
) -> Result<(), String>
where
    F: Fn(IdentifyEvent) + Send + Sync + 'static,
{
    identify_segments_batch_internal(
        media_path,
        cache_path,
        jobs,
        cfg,
        perf,
        false,
        None,
        on_event,
    )
}

/// Cancellable variant of batch song identification (stops queueing safely and keeps finished results).
pub fn identify_segments_batch_cancellable_with_perf<F>(
    media_path: &Path,
    cache_path: &Path,
    jobs: &[SongSegment],
    cfg: &DetectionConfig,
    perf: &PerformanceConfig,
    cancel: Arc<AtomicBool>,
    on_event: F,
) -> Result<(), String>
where
    F: Fn(IdentifyEvent) + Send + Sync + 'static,
{
    identify_segments_batch_internal(
        media_path,
        cache_path,
        jobs,
        cfg,
        perf,
        false,
        Some(cancel),
        on_event,
    )
}

/// Run `identify_segments_batch_cancellable_with_perf` inside an isolated child process
/// (`utakiri --worker-identify`) so Vulkan / WebGPU Dawn contexts are created fresh per job
/// and 100% of VRAM and driver state are released on job completion.
pub fn identify_segments_isolated<F>(
    media_path: &Path,
    cache_path: &Path,
    jobs: &[SongSegment],
    cfg: &DetectionConfig,
    perf: &PerformanceConfig,
    cancel: Arc<AtomicBool>,
    on_event: F,
) -> Result<(), String>
where
    F: Fn(IdentifyEvent) + Send + Sync + 'static,
{
    if jobs.is_empty() {
        return Ok(());
    }

    let exe = std::env::current_exe()
        .map_err(|e| format!("Failed resolving Utakiri executable for worker: {e}"))?;
    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("--worker-identify")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed launching AI identification worker: {e}"))?;

    let req = IdentifyWorkerRequest {
        media_path: media_path.to_path_buf(),
        cache_path: cache_path.to_path_buf(),
        jobs: jobs.to_vec(),
        detection: cfg.clone(),
        performance: perf.clone(),
    };
    let req_line = serde_json::to_string(&req)
        .map_err(|e| format!("Failed serializing worker request: {e}"))?;

    let mut child_stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Worker stdin pipe unavailable".to_string())?;
    if let Err(e) = writeln!(child_stdin, "{req_line}").and_then(|_| child_stdin.flush()) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("Failed sending request to AI worker: {e}"));
    }

    let child_stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Worker stdout pipe unavailable".to_string())?;
    let child_arc = Arc::new(Mutex::new(child));
    let worker_done = Arc::new(AtomicBool::new(false));

    let cancel_w = Arc::clone(&cancel);
    let done_w = Arc::clone(&worker_done);
    let child_w = Arc::clone(&child_arc);
    let cancel_thread = std::thread::spawn(move || {
        let mut stdin_opt = Some(child_stdin);
        let mut cancel_started: Option<Instant> = None;
        while !done_w.load(Ordering::Relaxed) {
            if cancel_w.load(Ordering::Relaxed) {
                if let Some(mut sin) = stdin_opt.take() {
                    let _ = writeln!(sin, "CANCEL");
                    let _ = sin.flush();
                    drop(sin);
                    cancel_started = Some(Instant::now());
                } else if let Some(t0) = cancel_started
                    && t0.elapsed() >= Duration::from_secs(6)
                {
                    if let Ok(mut ch) = child_w.lock() {
                        let _ = ch.kill();
                    }
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    });

    let mut saw_done = false;
    let mut worker_err: Option<String> = None;
    let reader = BufReader::new(child_stdout);
    for line in reader.lines() {
        let Ok(line) = line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<IdentifyWorkerMsg>(trimmed) {
            Ok(IdentifyWorkerMsg::Event(ev)) => on_event(ev),
            Ok(IdentifyWorkerMsg::Error(err)) => {
                worker_err = Some(err);
                break;
            }
            Ok(IdentifyWorkerMsg::Done) => {
                saw_done = true;
                break;
            }
            Err(e) => {
                eprintln!("[utakiri] Ignoring malformed worker line: {e}");
            }
        }
    }

    worker_done.store(true, Ordering::Relaxed);
    let _ = cancel_thread.join();

    let status = child_arc
        .lock()
        .ok()
        .and_then(|mut ch| ch.wait().ok());

    if let Some(err) = worker_err {
        return Err(err);
    }
    if saw_done || cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    match status {
        Some(st) if st.success() => Ok(()),
        Some(st) => Err(format!("AI worker exited unexpectedly ({st})")),
        None => Err("AI worker terminated unexpectedly".to_string()),
    }
}

/// Entrypoint for `utakiri --worker-identify`.
pub fn run_identify_worker_stdio() -> ExitCode {
    let stdin = std::io::stdin();
    let mut lines = BufReader::new(stdin).lines();
    let first_line = match lines.next() {
        Some(Ok(l)) => l,
        Some(Err(e)) => {
            eprintln!("[utakiri-worker] Failed reading stdin: {e}");
            return ExitCode::from(1);
        }
        None => {
            eprintln!("[utakiri-worker] Empty stdin request");
            return ExitCode::from(1);
        }
    };

    let req: IdentifyWorkerRequest = match serde_json::from_str(&first_line) {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("Invalid worker request JSON: {e}");
            eprintln!("[utakiri-worker] {msg}");
            emit_worker_msg(&IdentifyWorkerMsg::Error(msg));
            return ExitCode::from(1);
        }
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_rx = Arc::clone(&cancel);
    std::thread::spawn(move || {
        for line in lines {
            match line {
                Ok(txt) if txt.trim().eq_ignore_ascii_case("CANCEL") => {
                    cancel_rx.store(true, Ordering::Relaxed);
                    break;
                }
                Ok(_) => {}
                Err(_) => {
                    cancel_rx.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }
        cancel_rx.store(true, Ordering::Relaxed);
    });

    let out_lock = Arc::new(Mutex::new(BufWriter::new(std::io::stdout())));
    let out_cb = Arc::clone(&out_lock);
    let res = identify_segments_batch_cancellable_with_perf(
        &req.media_path,
        &req.cache_path,
        &req.jobs,
        &req.detection,
        &req.performance,
        cancel,
        move |ev| {
            if let Ok(mut w) = out_cb.lock()
                && let Ok(json) = serde_json::to_string(&IdentifyWorkerMsg::Event(ev))
            {
                let _ = writeln!(w, "{json}");
                let _ = w.flush();
            }
        },
    );

    let code = match res {
        Ok(()) => {
            if let Ok(mut w) = out_lock.lock()
                && let Ok(json) = serde_json::to_string(&IdentifyWorkerMsg::Done)
            {
                let _ = writeln!(w, "{json}");
                let _ = w.flush();
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            if let Ok(mut w) = out_lock.lock()
                && let Ok(json) = serde_json::to_string(&IdentifyWorkerMsg::Error(err))
            {
                let _ = writeln!(w, "{json}");
                let _ = w.flush();
            }
            ExitCode::from(1)
        }
    };
    let _ = std::io::stderr().flush();
    code
}

fn emit_worker_msg(msg: &IdentifyWorkerMsg) {
    if let Ok(json) = serde_json::to_string(msg) {
        println!("{json}");
        let _ = std::io::stdout().flush();
    }
}

/// Run only Stage 1 (raw 16 kHz Whisper + fast LRCLIB/Genius check) and return unresolved items without Kim Vocal 2 / LLM.
pub fn identify_segments_stage1_only_with_perf<F>(
    media_path: &Path,
    cache_path: &Path,
    jobs: &[SongSegment],
    cfg: &DetectionConfig,
    perf: &PerformanceConfig,
    on_event: F,
) -> Result<(), String>
where
    F: Fn(IdentifyEvent) + Send + Sync + 'static,
{
    identify_segments_batch_internal(
        media_path,
        cache_path,
        jobs,
        cfg,
        perf,
        true,
        None,
        on_event,
    )
}

#[allow(clippy::too_many_arguments)]
fn identify_segments_batch_internal<F>(
    media_path: &Path,
    cache_path: &Path,
    jobs: &[SongSegment],
    cfg: &DetectionConfig,
    perf: &PerformanceConfig,
    stop_after_stage1: bool,
    cancel: Option<Arc<AtomicBool>>,
    on_event: F,
) -> Result<(), String>
where
    F: Fn(IdentifyEvent) + Send + Sync + 'static,
{
    if jobs.is_empty() {
        return Ok(());
    }
    let batch_start = Instant::now();
    let is_cancelled = |c: &Option<Arc<AtomicBool>>| {
        c.as_ref()
            .map(|flag| flag.load(Ordering::Relaxed))
            .unwrap_or(false)
    };

    let total = jobs.len();
    let use_kim = cfg.isolate_vocals && is_model_installed(ModelId::KimVocal2);
    let hw = probe_hardware();
    let plan = resolve_concurrency(perf, &hw, cfg.whisper_model, use_kim);
    let whisper_count = plan.whisper_workers.min(total).max(1);
    let whisper_cpu_threads = (hw.cpu_threads / whisper_count).clamp(2, 6);

    let mut whisper_engines = Vec::with_capacity(whisper_count);
    for _ in 0..whisper_count {
        whisper_engines.push(WhisperEngine::load_with_device_threads(
            cfg.whisper_model,
            perf.vulkan_device_id,
            whisper_cpu_threads,
        )?);
    }
    eprintln!(
        "[utakiri] Whisper backend: {} x{} ({} CPU threads/worker) | CPU prep={} | Kim={} ({}) | Web={} (clamped vram={} ram={})",
        whisper_engines[0].backend_label,
        whisper_engines.len(),
        whisper_cpu_threads,
        plan.cpu_prep_threads,
        plan.kim_sessions,
        if plan.kim_on_gpu { "GPU" } else { "CPU" },
        plan.web_workers,
        plan.clamped_by_vram,
        plan.clamped_by_ram
    );

    let cb: Arc<dyn Fn(IdentifyEvent) + Send + Sync> = Arc::new(on_event);
    let defer_local_ollama = cfg.use_ollama && is_local_ollama_url(&cfg.ollama_url);
    let has_stage3_llm = cfg.use_gemini || defer_local_ollama;
    let deferred_translations: Arc<Mutex<Vec<(u64, String, String, String)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let total_steps: u8 = if cfg.fast_pass {
        if has_stage3_llm { 3 } else { 2 }
    } else if has_stage3_llm && defer_local_ollama {
        2
    } else {
        1
    };
    let max_frac_bits = Arc::new(AtomicU32::new(0.02_f32.to_bits()));

    #[derive(Clone)]
    struct HeavyJob {
        seg: SongSegment,
        transcript: String,
        detected_lang: String,
        intro_text: Option<(String, String)>,
        prior_candidates: Vec<TrackCandidate>,
        has_extra_windows: bool,
    }

    enum PreparedWin {
        Specs {
            specs: Vec<Array4<f32>>,
            raw_len: usize,
            fallback_16k: Vec<f32>,
        },
        Raw16k(Vec<f32>),
    }

    struct PreparedRescueSong {
        job: HeavyJob,
        windows: Vec<PreparedWin>,
    }

    struct IsolatedRescueSong {
        job: HeavyJob,
        pcm_windows: Vec<Vec<f32>>,
    }

    let run_stage3_llm = |llm_jobs: Vec<HeavyJob>,
                          done_count: Arc<AtomicUsize>,
                          max_fb: Arc<AtomicU32>| {
        let pending_tr = deferred_translations
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default();
        if (llm_jobs.is_empty() && pending_tr.is_empty()) || is_cancelled(&cancel) {
            return;
        }
        let s3_start = Instant::now();
        let llm_total = llm_jobs.len();
        if llm_total > 0 {
            eprintln!("[utakiri][Stage {total_steps}] Starting IA tie-breaker on {llm_total} songs...");
            let llm_queue: Arc<Mutex<VecDeque<HeavyJob>>> =
                Arc::new(Mutex::new(llm_jobs.into_iter().collect()));
            let llm_done = Arc::new(AtomicUsize::new(0));
            let workers = if cfg.use_gemini && !defer_local_ollama {
                3_usize
            } else {
                2_usize
            }
            .min(llm_total.max(1));
            let mut handles = Vec::with_capacity(workers);

            emit_monotonic_progress(
                cb.as_ref(),
                &max_fb,
                0.85,
                format!(
                    "Paso {total_steps}/{total_steps} · Desempate IA (listas {}/{total})",
                    done_count.load(Ordering::Relaxed)
                ),
            );

            for _ in 0..workers {
                let q = Arc::clone(&llm_queue);
                let d_cnt = Arc::clone(&done_count);
                let l_cnt = Arc::clone(&llm_done);
                let m_fb = Arc::clone(&max_fb);
                let cfg_w = cfg.clone();
                let cb_w = Arc::clone(&cb);
                let cp = cache_path.to_path_buf();
                let cancel_w = cancel.clone();

                handles.push(std::thread::spawn(move || loop {
                    if is_cancelled(&cancel_w) {
                        break;
                    }
                    let next_item = q.lock().ok().and_then(|mut l| l.pop_front());
                    let Some(item) = next_item else {
                        break;
                    };
                    let wav = maybe_gemini_audio(&item.seg, &item.transcript, &cp, &cfg_w);
                    let _ = resolve_and_emit_segment(
                        &item.seg,
                        item.transcript,
                        item.detected_lang,
                        item.intro_text,
                        wav.as_deref(),
                        item.prior_candidates,
                        &cfg_w,
                        true,
                        None,
                        cb_w.as_ref(),
                    );
                    let ld = l_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                    let td = d_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                    emit_monotonic_progress(
                        cb_w.as_ref(),
                        &m_fb,
                        (0.85 + 0.15 * (ld as f32 / llm_total as f32)).clamp(0.85, 1.0),
                        format!("Paso {total_steps}/{total_steps} · Desempate IA (listas {td}/{total})"),
                    );
                }));
            }
            for h in handles {
                let _ = h.join();
            }
            eprintln!(
                "[utakiri][Stage {total_steps}] IA tie-breaker finished in {:.1}s ({llm_total} processed)",
                s3_start.elapsed().as_secs_f64()
            );
        }

        if !pending_tr.is_empty() && !is_cancelled(&cancel) {
            eprintln!(
                "[utakiri][Stage {total_steps}] Running deferred Ollama title translation on {} songs...",
                pending_tr.len()
            );
            for (seg_id, orig_t, orig_a, lang) in pending_tr {
                if is_cancelled(&cancel) {
                    break;
                }
                let (tt, ta) = translate_song_metadata(
                    &orig_t,
                    &orig_a,
                    &lang,
                    cfg.use_ollama,
                    &cfg.ollama_url,
                    &cfg.ollama_model,
                );
                if tt != orig_t || ta != orig_a {
                    cb(IdentifyEvent::TitleTranslated {
                        segment_id: seg_id,
                        title: tt,
                        artist: ta,
                    });
                }
            }
        }
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RescuePassMode {
        FirstWindowOnly,
        ExtraWindowsOnly,
    }

    // Shared bounded multithreaded rescue pipeline:
    // Pass 2A: win1 + Kim -> Whisper -> Web; Pass 2B: extra windows 2..4 only on misses.
    let run_one_rescue_pass = |pass_jobs: Vec<HeavyJob>,
                               kim_sessions: Vec<Session>,
                               mut engines: Vec<WhisperEngine>,
                               rescue_media_path: &Path,
                               done_count: Arc<AtomicUsize>,
                               max_fb: Arc<AtomicU32>,
                               mode: RescuePassMode,
                               step_num: u8,
                               base_frac: f32,
                               cap_frac: f32|
     -> (Vec<HeavyJob>, Vec<HeavyJob>, Vec<Session>, Vec<WhisperEngine>) {
        let r_total = pass_jobs.len();
        if r_total == 0 {
            return (Vec::new(), Vec::new(), kim_sessions, engines);
        }
        let kim_dims = kim_sessions.first().and_then(|s| kim_model_dims(s).ok());
        let prep_queue: Arc<Mutex<VecDeque<HeavyJob>>> =
            Arc::new(Mutex::new(pass_jobs.into_iter().collect()));
        let s2_queue: Arc<Mutex<VecDeque<HeavyJob>>> = Arc::new(Mutex::new(VecDeque::new()));
        let s2_producer_done = Arc::new(AtomicBool::new(false));
        let pass2b_pending: Arc<Mutex<Vec<HeavyJob>>> = Arc::new(Mutex::new(Vec::new()));
        let stage3_pending: Arc<Mutex<Vec<HeavyJob>>> = Arc::new(Mutex::new(Vec::new()));
        let s2_gpu_done = Arc::new(AtomicUsize::new(0));
        let s2_web_done = Arc::new(AtomicUsize::new(0));

        // 1. Spawn Web/SearXNG lookup pool
        let web_workers = plan.web_workers.min(r_total).max(1);
        let mut web_handles = Vec::with_capacity(web_workers);
        for _ in 0..web_workers {
            let q = Arc::clone(&s2_queue);
            let p_done = Arc::clone(&s2_producer_done);
            let p2b_pend = Arc::clone(&pass2b_pending);
            let s3_pend = Arc::clone(&stage3_pending);
            let d_cnt = Arc::clone(&done_count);
            let g_cnt = Arc::clone(&s2_gpu_done);
            let w_cnt = Arc::clone(&s2_web_done);
            let m_fb = Arc::clone(&max_fb);
            let cfg_w = cfg.clone();
            let cb_w = Arc::clone(&cb);
            let cp = cache_path.to_path_buf();
            let cancel_w = cancel.clone();
            let def_tr = Arc::clone(&deferred_translations);

            web_handles.push(std::thread::spawn(move || loop {
                if is_cancelled(&cancel_w) {
                    break;
                }
                let next_item = q.lock().ok().and_then(|mut l| l.pop_front());
                let Some(item) = next_item else {
                    if p_done.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    continue;
                };

                let mut immediate_cfg = cfg_w.clone();
                if defer_local_ollama {
                    immediate_cfg.use_ollama = false;
                    immediate_cfg.use_gemini = false;
                }
                let wav = (!defer_local_ollama)
                    .then(|| maybe_gemini_audio(&item.seg, &item.transcript, &cp, &cfg_w))
                    .flatten();

                let td = match mode {
                    RescuePassMode::FirstWindowOnly => {
                        let (st, cands, full_tr) = evaluate_segment_candidates(
                            item.transcript,
                            &item.detected_lang,
                            item.intro_text.clone(),
                            wav.as_deref(),
                            item.prior_candidates,
                            &immediate_cfg,
                        );
                        if st == IdStatus::Matched || !item.has_extra_windows {
                            emit_identified_event(
                                item.seg.id,
                                full_tr.clone(),
                                item.detected_lang.clone(),
                                cands.clone(),
                                st,
                                &immediate_cfg,
                                !defer_local_ollama,
                                Some(def_tr.as_ref()),
                                cb_w.as_ref(),
                            );
                            if has_stage3_llm && defer_local_ollama && st != IdStatus::Matched {
                                if let Ok(mut sp) = s3_pend.lock() {
                                    sp.push(HeavyJob {
                                        seg: item.seg,
                                        transcript: full_tr,
                                        detected_lang: item.detected_lang,
                                        intro_text: item.intro_text,
                                        prior_candidates: cands,
                                        has_extra_windows: false,
                                    });
                                }
                                d_cnt.load(Ordering::Relaxed)
                            } else {
                                d_cnt.fetch_add(1, Ordering::Relaxed) + 1
                            }
                        } else {
                            if let Ok(mut p2b) = p2b_pend.lock() {
                                p2b.push(HeavyJob {
                                    seg: item.seg,
                                    transcript: full_tr,
                                    detected_lang: item.detected_lang,
                                    intro_text: item.intro_text,
                                    prior_candidates: cands,
                                    has_extra_windows: false,
                                });
                            }
                            d_cnt.load(Ordering::Relaxed)
                        }
                    }
                    RescuePassMode::ExtraWindowsOnly => {
                        let (st, cands, full_tr) = resolve_and_emit_segment(
                            &item.seg,
                            item.transcript,
                            item.detected_lang.clone(),
                            item.intro_text.clone(),
                            wav.as_deref(),
                            item.prior_candidates,
                            &immediate_cfg,
                            !defer_local_ollama,
                            Some(def_tr.as_ref()),
                            cb_w.as_ref(),
                        );
                        if has_stage3_llm && defer_local_ollama && st != IdStatus::Matched {
                            if let Ok(mut sp) = s3_pend.lock() {
                                sp.push(HeavyJob {
                                    seg: item.seg,
                                    transcript: full_tr,
                                    detected_lang: item.detected_lang,
                                    intro_text: item.intro_text,
                                    prior_candidates: cands,
                                    has_extra_windows: false,
                                });
                            }
                            d_cnt.load(Ordering::Relaxed)
                        } else {
                            d_cnt.fetch_add(1, Ordering::Relaxed) + 1
                        }
                    }
                };

                let wd = w_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                let gd = g_cnt.load(Ordering::Relaxed);
                let frac = base_frac
                    + (cap_frac - base_frac) * ((gd + wd) as f32 / (2.0 * r_total as f32));
                emit_monotonic_progress(
                    cb_w.as_ref(),
                    &m_fb,
                    frac,
                    format!("Paso {step_num}/{total_steps} · Rescate (listas {td}/{total})"),
                );
            }));
        }

        // Bounded channel from Kim (or CPU Prep) -> Whisper
        let (tx_iso, rx_iso) = mpsc::sync_channel::<IsolatedRescueSong>(4);
        let rx_iso = Arc::new(Mutex::new(rx_iso));

        let cpu_workers = plan.cpu_prep_threads.min(r_total).max(1);
        let mut prep_handles = Vec::with_capacity(cpu_workers);
        let mut kim_handles = Vec::with_capacity(kim_sessions.len());

        if let Some((dim_f, dim_t)) = kim_dims
            && !kim_sessions.is_empty()
        {
            let cap = (cpu_workers + 2).min(6);
            let (tx_prep, rx_prep) = mpsc::sync_channel::<PreparedRescueSong>(cap);
            let rx_prep = Arc::new(Mutex::new(rx_prep));

            // 2A. CPU Prep pool: parallel ffmpeg 44.1 kHz extraction + rustfft STFT
            for _ in 0..cpu_workers {
                let pq = Arc::clone(&prep_queue);
                let tx_p = tx_prep.clone();
                let mp = rescue_media_path.to_path_buf();
                let cp = cache_path.to_path_buf();
                let off = cfg.lyric_probe_offset_secs;
                let cancel_w = cancel.clone();

                prep_handles.push(std::thread::spawn(move || loop {
                    if is_cancelled(&cancel_w) {
                        break;
                    }
                    let next_job = pq.lock().ok().and_then(|mut l| l.pop_front());
                    let Some(mut job) = next_job else {
                        break;
                    };
                    let s1_clean_len = clean_transcript(&job.transcript).chars().count();
                    let all_bounds = collect_rescue_windows(&job.seg, off, s1_clean_len);
                    let bounds: Vec<(f64, f64)> = match mode {
                        RescuePassMode::FirstWindowOnly => {
                            job.has_extra_windows = all_bounds.len() > 1;
                            all_bounds.into_iter().take(1).collect()
                        }
                        RescuePassMode::ExtraWindowsOnly => all_bounds.into_iter().skip(1).collect(),
                    };
                    let mut windows = Vec::with_capacity(bounds.len());
                    for (ws, wd) in bounds {
                        let fb = read_pcm_16k_window(&cp, ws, wd).unwrap_or_default();
                        match extract_stereo_44k_window(&mp, ws, wd) {
                            Ok((l, r)) => {
                                let (specs, raw_len) =
                                    compute_mdx_spectrograms(&l, &r, dim_f, dim_t);
                                windows.push(PreparedWin::Specs {
                                    specs,
                                    raw_len,
                                    fallback_16k: fb,
                                });
                            }
                            Err(_) => windows.push(PreparedWin::Raw16k(fb)),
                        }
                    }
                    if tx_p.send(PreparedRescueSong { job, windows }).is_err() {
                        break;
                    }
                }));
            }
            drop(tx_prep);

            // 2B. Kim Vocal 2 ONNX inference pool (returns sessions for Pass 2B reuse)
            for mut sess in kim_sessions {
                let rx_p = Arc::clone(&rx_prep);
                let tx_i = tx_iso.clone();
                let cancel_w = cancel.clone();
                kim_handles.push(std::thread::spawn(move || {
                    loop {
                        if is_cancelled(&cancel_w) {
                            break;
                        }
                        let next_prep = rx_p.lock().ok().and_then(|r| r.recv().ok());
                        let Some(prep) = next_prep else {
                            break;
                        };
                        let mut pcm_windows = Vec::with_capacity(prep.windows.len());
                        for win in prep.windows {
                            let pcm = match win {
                                PreparedWin::Specs {
                                    specs,
                                    raw_len,
                                    fallback_16k,
                                } => match run_kim_on_spectrograms(
                                    &mut sess,
                                    &specs,
                                    raw_len,
                                    dim_f,
                                    dim_t,
                                ) {
                                    Ok(v) if !v.is_empty() => v,
                                    _ => fallback_16k,
                                },
                                PreparedWin::Raw16k(v) => v,
                            };
                            pcm_windows.push(pcm);
                        }
                        if tx_i
                            .send(IsolatedRescueSong {
                                job: prep.job,
                                pcm_windows,
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                    sess
                }));
            }
        } else {
            // No Kim Vocal 2 available/used: CPU prep reads cached 16 kHz PCM windows directly
            for _ in 0..cpu_workers.min(2) {
                let pq = Arc::clone(&prep_queue);
                let tx_i = tx_iso.clone();
                let cp = cache_path.to_path_buf();
                let off = cfg.lyric_probe_offset_secs;
                let cancel_w = cancel.clone();

                prep_handles.push(std::thread::spawn(move || loop {
                    if is_cancelled(&cancel_w) {
                        break;
                    }
                    let next_job = pq.lock().ok().and_then(|mut l| l.pop_front());
                    let Some(mut job) = next_job else {
                        break;
                    };
                    let s1_clean_len = clean_transcript(&job.transcript).chars().count();
                    let all_bounds = collect_rescue_windows(&job.seg, off, s1_clean_len);
                    let bounds: Vec<(f64, f64)> = match mode {
                        RescuePassMode::FirstWindowOnly => {
                            job.has_extra_windows = all_bounds.len() > 1;
                            all_bounds.into_iter().take(1).collect()
                        }
                        RescuePassMode::ExtraWindowsOnly => all_bounds.into_iter().skip(1).collect(),
                    };
                    let pcm_windows = bounds
                        .into_iter()
                        .map(|(ws, wd)| read_pcm_16k_window(&cp, ws, wd).unwrap_or_default())
                        .collect();
                    if tx_i.send(IsolatedRescueSong { job, pcm_windows }).is_err() {
                        break;
                    }
                }));
            }
        }
        drop(tx_iso);

        // 2C. Whisper transcription pool (reusing loaded Vulkan engines + single WhisperState per worker)
        let wh_count = engines.len().min(r_total).max(1);
        let mut idle_engines: Vec<WhisperEngine> = engines.drain(wh_count..).collect();
        let mut wh_handles = Vec::with_capacity(wh_count);
        for engine in engines.drain(..wh_count) {
            let rx_i = Arc::clone(&rx_iso);
            let sq = Arc::clone(&s2_queue);
            let g_cnt = Arc::clone(&s2_gpu_done);
            let w_cnt = Arc::clone(&s2_web_done);
            let d_cnt = Arc::clone(&done_count);
            let m_fb = Arc::clone(&max_fb);
            let cb_w = Arc::clone(&cb);
            let cp = cache_path.to_path_buf();
            let cfg_w = cfg.clone();
            let cancel_w = cancel.clone();

            wh_handles.push(std::thread::spawn(move || {
                let mut wh_state = engine.create_state().ok();
                loop {
                    if is_cancelled(&cancel_w) {
                        break;
                    }
                    let next_iso = rx_i.lock().ok().and_then(|r| r.recv().ok());
                    let Some(iso) = next_iso else {
                        break;
                    };
                    let Some(ref mut st) = wh_state else {
                        break;
                    };
                    let mut job = iso.job;
                    let base_res = WhisperResult {
                        text: job.transcript.clone(),
                        detected_lang: job.detected_lang.clone(),
                    };
                    let mut best_res = base_res;
                    let mut iter = iso.pcm_windows.into_iter();
                    match mode {
                        RescuePassMode::FirstWindowOnly => {
                            if let Some(win1) = iter.next()
                                && let Ok(k_res) =
                                    engine.transcribe_window_with_state(st, &win1, cfg_w.language_hint)
                                && clean_transcript(&k_res.text).chars().count()
                                    >= clean_transcript(&best_res.text).chars().count()
                            {
                                best_res = k_res;
                            }
                            job.transcript = best_res.text;
                            job.detected_lang = best_res.detected_lang;
                            if !job.has_extra_windows {
                                job.intro_text = maybe_transcribe_intro(
                                    &engine,
                                    Some(st),
                                    &cp,
                                    &job.seg,
                                    &job.transcript,
                                    &cfg_w,
                                );
                            }
                        }
                        RescuePassMode::ExtraWindowsOnly => {
                            for chorus_pcm in iter {
                                if is_cancelled(&cancel_w) {
                                    break;
                                }
                                if let Ok(c_res) = engine.transcribe_window_with_state(
                                    st,
                                    &chorus_pcm,
                                    cfg_w.language_hint,
                                ) {
                                    best_res = merge_whisper_results(best_res, c_res);
                                }
                            }
                            job.transcript = best_res.text;
                            job.detected_lang = best_res.detected_lang;
                            job.intro_text = maybe_transcribe_intro(
                                &engine,
                                Some(st),
                                &cp,
                                &job.seg,
                                &job.transcript,
                                &cfg_w,
                            );
                        }
                    }
                    if let Ok(mut q) = sq.lock() {
                        q.push_back(job);
                    }
                    let gd = g_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                    let wd = w_cnt.load(Ordering::Relaxed);
                    let td = d_cnt.load(Ordering::Relaxed);
                    let frac = base_frac
                        + (cap_frac - base_frac) * ((gd + wd) as f32 / (2.0 * r_total as f32));
                    emit_monotonic_progress(
                        cb_w.as_ref(),
                        &m_fb,
                        frac,
                        format!("Paso {step_num}/{total_steps} · Rescate (listas {td}/{total})"),
                    );
                }
                drop(wh_state);
                engine
            }));
        }

        for h in prep_handles {
            let _ = h.join();
        }
        let mut returned_kim = Vec::with_capacity(kim_handles.len());
        for h in kim_handles {
            if let Ok(sess) = h.join() {
                returned_kim.push(sess);
            }
        }
        let mut returned_engines = Vec::with_capacity(wh_handles.len() + idle_engines.len());
        for h in wh_handles {
            if let Ok(eng) = h.join() {
                returned_engines.push(eng);
            }
        }
        returned_engines.append(&mut idle_engines);
        s2_producer_done.store(true, Ordering::Relaxed);
        for h in web_handles {
            let _ = h.join();
        }

        let p2b = pass2b_pending
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default();
        let s3 = stage3_pending
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default();
        (p2b, s3, returned_kim, returned_engines)
    };

    let run_rescue_pipeline = |rescue_jobs: Vec<HeavyJob>,
                               engines: Vec<WhisperEngine>,
                               done_count: Arc<AtomicUsize>,
                               max_fb: Arc<AtomicU32>,
                               step_num: u8,
                               base_frac: f32,
                               cap_frac: f32|
     -> Vec<HeavyJob> {
        let r_total = rescue_jobs.len();
        if r_total == 0 {
            return Vec::new();
        }
        let rescue_start = Instant::now();
        eprintln!(
            "[utakiri][Stage {step_num}] Starting two-tier rescue pipeline on {r_total} songs (kim={}, whisper={}, web={})...",
            if use_kim { plan.kim_sessions } else { 0 },
            engines.len().min(r_total).max(1),
            plan.web_workers.min(r_total).max(1)
        );

        let mut kim_sessions: Vec<Session> = Vec::new();
        let rescue_media_path = if use_kim && perf.cache_audio_locally {
            ensure_cached_audio_source(media_path).unwrap_or_else(|| media_path.to_path_buf())
        } else {
            media_path.to_path_buf()
        };
        if use_kim {
            eprintln!(
                "[utakiri][Stage {step_num}] Kim audio source: {}",
                if rescue_media_path != media_path {
                    "local cache (audio_src.mka)"
                } else {
                    "original media"
                }
            );
            let done_now = done_count.load(Ordering::Relaxed);
            emit_monotonic_progress(
                cb.as_ref(),
                &max_fb,
                base_frac,
                format!("Paso {step_num}/{total_steps} · Rescate (listas {done_now}/{total})"),
            );
            let target_kim = plan.kim_sessions.min(r_total).max(1);
            let mut kim_backend = "CPU";
            for _ in 0..target_kim {
                if let Ok((sess, backend)) =
                    load_kim_vocal_session_with_device(plan.kim_on_gpu, perf.vulkan_device_id)
                {
                    kim_backend = backend;
                    kim_sessions.push(sess);
                } else {
                    break;
                }
            }
            eprintln!(
                "[utakiri][Stage {step_num}] Kim Vocal 2 backend: {kim_backend} x{} (vulkan_device_id={:?})",
                kim_sessions.len(),
                perf.vulkan_device_id
            );
        }

        let mid_frac = base_frac + (cap_frac - base_frac) * 0.75;
        let pass2a_start = Instant::now();
        let (pass2b_jobs, mut stage3_jobs, returned_kim, returned_engines) = run_one_rescue_pass(
            rescue_jobs,
            kim_sessions,
            engines,
            &rescue_media_path,
            Arc::clone(&done_count),
            Arc::clone(&max_fb),
            RescuePassMode::FirstWindowOnly,
            step_num,
            base_frac,
            mid_frac,
        );
        let matched_2a = r_total.saturating_sub(pass2b_jobs.len() + stage3_jobs.len());
        eprintln!(
            "[utakiri][Stage {step_num}A] Win1 finished in {:.1}s: {matched_2a}/{r_total} matched, {} queued for extra windows",
            pass2a_start.elapsed().as_secs_f64(),
            pass2b_jobs.len()
        );

        if !pass2b_jobs.is_empty() && !is_cancelled(&cancel) {
            let p2b_total = pass2b_jobs.len();
            let pass2b_start = Instant::now();
            let (_, more_s3, rk, re) = run_one_rescue_pass(
                pass2b_jobs,
                returned_kim,
                returned_engines,
                &rescue_media_path,
                Arc::clone(&done_count),
                Arc::clone(&max_fb),
                RescuePassMode::ExtraWindowsOnly,
                step_num,
                mid_frac,
                cap_frac,
            );
            drop(rk);
            drop(re);
            let p2b_resolved = p2b_total.saturating_sub(more_s3.len());
            eprintln!(
                "[utakiri][Stage {step_num}B] Extra windows finished in {:.1}s: {p2b_resolved}/{p2b_total} resolved (<50% queued for IA: {})",
                pass2b_start.elapsed().as_secs_f64(),
                more_s3.len()
            );
            stage3_jobs.extend(more_s3);
        } else {
            drop(returned_kim);
            drop(returned_engines);
        }

        eprintln!(
            "[utakiri][Stage {step_num}] Rescue finished in {:.1}s: {}/{} resolved (<50% queued for IA: {})",
            rescue_start.elapsed().as_secs_f64(),
            r_total.saturating_sub(stage3_jobs.len()),
            r_total,
            stage3_jobs.len()
        );
        stage3_jobs
    };

    if !cfg.fast_pass {
        let done_count = Arc::new(AtomicUsize::new(0));
        let legacy_jobs: Vec<HeavyJob> = jobs
            .iter()
            .map(|seg| HeavyJob {
                seg: seg.clone(),
                transcript: String::new(),
                detected_lang: String::new(),
                intro_text: None,
                prior_candidates: Vec::new(),
                has_extra_windows: false,
            })
            .collect();
        let cap = if has_stage3_llm && defer_local_ollama {
            0.84
        } else {
            1.0
        };
        let llm_jobs = run_rescue_pipeline(
            legacy_jobs,
            whisper_engines,
            Arc::clone(&done_count),
            Arc::clone(&max_frac_bits),
            1,
            0.05,
            cap,
        );
        run_stage3_llm(llm_jobs, done_count, max_frac_bits);
        return Ok(());
    }

    // === FAST-PASS STAGE 1: raw 16 kHz cache + Whisper GPU pool + Web lookup pool ===
    let s1_start = Instant::now();
    eprintln!(
        "[utakiri][Stage 1] Starting fast-pass on {total} songs (whisper={}, web={})...",
        whisper_engines.len(),
        plan.web_workers.min(total).max(1)
    );
    struct Stage1Job {
        seg: SongSegment,
        transcript: String,
        detected_lang: String,
    }

    let s1_jobs_queue: Arc<Mutex<VecDeque<SongSegment>>> =
        Arc::new(Mutex::new(jobs.iter().cloned().collect()));
    let s1_queue: Arc<Mutex<VecDeque<Stage1Job>>> = Arc::new(Mutex::new(VecDeque::new()));
    let s1_producer_done = Arc::new(AtomicBool::new(false));
    let stage2_pending: Arc<Mutex<Vec<HeavyJob>>> = Arc::new(Mutex::new(Vec::new()));
    let done_count = Arc::new(AtomicUsize::new(0));
    let s1_whisper_done = Arc::new(AtomicUsize::new(0));
    let s1_web_done = Arc::new(AtomicUsize::new(0));

    let s1_web_workers = plan.web_workers.min(total).max(1);
    let mut s1_web_handles = Vec::with_capacity(s1_web_workers);
    for _ in 0..s1_web_workers {
        let q = Arc::clone(&s1_queue);
        let p_done = Arc::clone(&s1_producer_done);
        let s2_list = Arc::clone(&stage2_pending);
        let d_cnt = Arc::clone(&done_count);
        let w_cnt = Arc::clone(&s1_whisper_done);
        let web_cnt = Arc::clone(&s1_web_done);
        let m_fb = Arc::clone(&max_frac_bits);
        let cfg_w = cfg.clone();
        let cb_w = Arc::clone(&cb);
        let cancel_w = cancel.clone();
        let def_tr = Arc::clone(&deferred_translations);
        s1_web_handles.push(std::thread::spawn(move || loop {
            if is_cancelled(&cancel_w) {
                break;
            }
            let next_item = q.lock().ok().and_then(|mut l| l.pop_front());
            let Some(item) = next_item else {
                if p_done.load(Ordering::Relaxed) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                continue;
            };

            let cleaned_s1 = clean_transcript(&item.transcript);
            let clean_len = cleaned_s1.chars().count();
            let opts = build_identify_options(&cfg_w, false, None);
            let (cands, _) =
                identify_from_lyrics_with_options(&item.transcript, &item.detected_lang, &opts);
            let top_score = cands.first().map(|c| c.score).unwrap_or(0.0);

            let fast_resolved = has_substantial_lyrics(&cleaned_s1)
                && ((top_score >= 0.74 && clean_len >= 34)
                    || (top_score >= 0.62 && clean_len >= 42));
            let done = if fast_resolved {
                if let Some(top) = cands.first() {
                    eprintln!(
                        "[utakiri][Stage 1] PASS Seg #{:02} | {:.0}% | {} chars | {} - {} ({})",
                        item.seg.id,
                        top.score * 100.0,
                        clean_len,
                        top.title,
                        top.artist,
                        top.source
                    );
                }
                emit_identified_event(
                    item.seg.id,
                    item.transcript,
                    item.detected_lang,
                    cands,
                    IdStatus::Matched,
                    &cfg_w,
                    !defer_local_ollama,
                    Some(def_tr.as_ref()),
                    cb_w.as_ref(),
                );
                d_cnt.fetch_add(1, Ordering::Relaxed) + 1
            } else {
                eprintln!(
                    "[utakiri][Stage 1] MISS Seg #{:02} | {:.0}% | {} chars -> Stage 2",
                    item.seg.id,
                    top_score * 100.0,
                    clean_len
                );
                if let Ok(mut pending) = s2_list.lock() {
                    pending.push(HeavyJob {
                        seg: item.seg,
                        transcript: item.transcript,
                        detected_lang: item.detected_lang,
                        intro_text: None,
                        prior_candidates: cands,
                        has_extra_windows: false,
                    });
                }
                d_cnt.load(Ordering::Relaxed)
            };
            let web_n = web_cnt.fetch_add(1, Ordering::Relaxed) + 1;
            let wh_n = w_cnt.load(Ordering::Relaxed);
            let frac = 0.02 + 0.43 * ((wh_n + web_n) as f32 / (2.0 * total as f32));
            emit_monotonic_progress(
                cb_w.as_ref(),
                &m_fb,
                frac,
                format!("Paso 1/{total_steps} · Lectura rápida (listas {done}/{total})"),
            );
        }));
    }

    emit_monotonic_progress(
        cb.as_ref(),
        &max_frac_bits,
        0.02,
        format!("Paso 1/{total_steps} · Lectura rápida (listas 0/{total})"),
    );

    let mut s1_wh_handles = Vec::with_capacity(whisper_engines.len());
    for engine in whisper_engines {
        let jq = Arc::clone(&s1_jobs_queue);
        let sq = Arc::clone(&s1_queue);
        let d_cnt = Arc::clone(&done_count);
        let w_cnt = Arc::clone(&s1_whisper_done);
        let web_cnt = Arc::clone(&s1_web_done);
        let m_fb = Arc::clone(&max_frac_bits);
        let cb_w = Arc::clone(&cb);
        let cp = cache_path.to_path_buf();
        let cfg_w = cfg.clone();
        let cancel_w = cancel.clone();

        s1_wh_handles.push(std::thread::spawn(move || {
            let mut wh_state = engine.create_state().ok();
            loop {
                if is_cancelled(&cancel_w) {
                    break;
                }
                let next_seg = jq.lock().ok().and_then(|mut l| l.pop_front());
                let Some(seg) = next_seg else {
                    break;
                };
                let (p1_start, p1_dur) =
                    probe_window_bounds(&seg, cfg_w.lyric_probe_offset_secs, 8.0);
                let win1 = read_pcm_16k_window(&cp, p1_start, p1_dur).unwrap_or_default();
                let res = match wh_state.as_mut() {
                    Some(st) => engine.transcribe_window_with_state(st, &win1, cfg_w.language_hint),
                    None => Err("Whisper state unavailable".to_string()),
                };
                match res {
                    Ok(res) => {
                        if let Ok(mut q) = sq.lock() {
                            q.push_back(Stage1Job {
                                seg,
                                transcript: res.text,
                                detected_lang: res.detected_lang,
                            });
                        }
                    }
                    Err(e) => {
                        cb_w(IdentifyEvent::SegmentIdentified {
                            segment_id: seg.id,
                            transcript: format!("[Error: {e}]"),
                            detected_lang: String::new(),
                            candidates: Vec::new(),
                            status: IdStatus::Unidentified,
                            translated_title: None,
                            translated_artist: None,
                        });
                        d_cnt.fetch_add(1, Ordering::Relaxed);
                        web_cnt.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let wh_after = w_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                let web_now = web_cnt.load(Ordering::Relaxed);
                let done_now = d_cnt.load(Ordering::Relaxed);
                let frac_after =
                    0.02 + 0.43 * ((wh_after + web_now) as f32 / (2.0 * total as f32));
                emit_monotonic_progress(
                    cb_w.as_ref(),
                    &m_fb,
                    frac_after,
                    format!("Paso 1/{total_steps} · Lectura rápida (listas {done_now}/{total})"),
                );
            }
            drop(wh_state);
            engine
        }));
    }

    let mut reused_engines = Vec::with_capacity(s1_wh_handles.len());
    for h in s1_wh_handles {
        if let Ok(eng) = h.join() {
            reused_engines.push(eng);
        }
    }
    s1_producer_done.store(true, Ordering::Relaxed);
    for h in s1_web_handles {
        let _ = h.join();
    }

    // === FAST-PASS STAGE 2: CPU Prep (ffmpeg+STFT) -> Kim Vocal 2 -> Whisper -> Web ===
    let rescue_jobs = stage2_pending
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default();
    let passed_s1 = total.saturating_sub(rescue_jobs.len());
    eprintln!(
        "[utakiri][Stage 1] Finished in {:.1}s: {passed_s1}/{total} passed ({:.0}%), {} pending for Stage 2",
        s1_start.elapsed().as_secs_f64(),
        (passed_s1 as f64 / total.max(1) as f64) * 100.0,
        rescue_jobs.len()
    );
    if stop_after_stage1 {
        for job in rescue_jobs {
            let status = if !job.prior_candidates.is_empty() {
                IdStatus::LowConfidence
            } else {
                IdStatus::Unidentified
            };
            cb(IdentifyEvent::SegmentIdentified {
                segment_id: job.seg.id,
                transcript: job.transcript,
                detected_lang: job.detected_lang,
                candidates: job.prior_candidates,
                status,
                translated_title: None,
                translated_artist: None,
            });
        }
        eprintln!(
            "[utakiri] Batch stopped after Stage 1 (--stage1-only) in {:.1}s",
            batch_start.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    if is_cancelled(&cancel) {
        eprintln!(
            "[utakiri] Batch cancelled after Stage 1 in {:.1}s",
            batch_start.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    if rescue_jobs.is_empty() {
        drop(reused_engines);
        run_stage3_llm(Vec::new(), done_count, max_frac_bits);
        eprintln!(
            "[utakiri] Batch finished in {:.1}s (all resolved in Stage 1!)",
            batch_start.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    let s2_cap = if has_stage3_llm && defer_local_ollama {
        0.84
    } else {
        1.0
    };
    let s3_jobs = run_rescue_pipeline(
        rescue_jobs,
        reused_engines,
        Arc::clone(&done_count),
        Arc::clone(&max_frac_bits),
        2,
        0.46,
        s2_cap,
    );
    run_stage3_llm(s3_jobs, done_count, max_frac_bits);
    eprintln!(
        "[utakiri] Batch finished in {:.1}s",
        batch_start.elapsed().as_secs_f64()
    );

    Ok(())
}

fn maybe_gemini_audio(
    seg: &SongSegment,
    transcript: &str,
    cache_path: &Path,
    cfg: &DetectionConfig,
) -> Option<Vec<u8>> {
    if !cfg.use_gemini || !cfg.gemini_send_audio {
        return None;
    }
    if clean_transcript(transcript).chars().count() >= 14 {
        return None;
    }
    let (start, _) = probe_window_bounds(seg, cfg.lyric_probe_offset_secs, 10.0);
    let pcm = read_pcm_16k_window(cache_path, start, 18.0).ok()?;
    if pcm.is_empty() {
        return None;
    }
    Some(pcm_16k_to_wav_bytes(&pcm))
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::models::{is_model_installed, model_dir};
    use crate::types::{DetectionConfig, ModelId, SingingLanguageHint};

    #[test]
    #[ignore]
    fn verify_installed_onnx_models_end_to_end() {
        for id in [ModelId::Yamnet, ModelId::SileroVad, ModelId::WhisperSmall, ModelId::KimVocal2] {
            if !is_model_installed(id) {
                println!("SKIP {:?}: not installed", id);
                continue;
            }
            let dir = model_dir(id);
            for entry in std::fs::read_dir(&dir).unwrap() {
                let p = entry.unwrap().path();
                if p.extension().and_then(|s| s.to_str()) == Some("onnx") {
                    let s = load_onnx_session(&p).unwrap();
                    println!("Model {:?} ({}):", id, p.file_name().unwrap().to_string_lossy());
                    for i in s.inputs() {
                        println!("  in:  {} {:?}", i.name(), i.dtype());
                    }
                    for o in s.outputs() {
                        println!("  out: {} {:?}", o.name(), o.dtype());
                    }
                }
            }
        }

        if is_model_installed(ModelId::Yamnet) && is_model_installed(ModelId::SileroVad) {
            let pcm = vec![0.02_f32; 16_000 * 65];
            let cfg = DetectionConfig::default();
            let res = segmenter::detect_song_segments(&pcm, 65.0, &cfg, |_, _| {});
            println!("Segmenter+VAD result: {:?}", res.as_ref().map(|(v, b)| (v.len(), *b)));
            res.unwrap();

            // Directly exercise Silero VAD edge refinement to ensure no shape/index panic
            let mut intervals = vec![(5.0_f64, 55.0_f64, 0.8_f32)];
            segmenter::refine_edges_with_vad(&pcm, &mut intervals, 65.0).unwrap();
            println!("Silero VAD edge refinement ok: {:?}", intervals);
        }

        if is_model_installed(ModelId::WhisperLargeV3Turbo) {
            let mut eng = whisper::WhisperEngine::load(ModelId::WhisperLargeV3Turbo).unwrap();
            let pcm = vec![0.001_f32; 16_000 * 3];
            let res = eng.transcribe_window(&pcm, SingingLanguageHint::Auto);
            println!("WhisperLargeV3Turbo result: {:?}", res);
            res.unwrap();
        }

        if is_model_installed(ModelId::WhisperSmall) {
            let mut eng = whisper::WhisperEngine::load(ModelId::WhisperSmall).unwrap();
            let pcm = vec![0.001_f32; 16_000 * 3];
            let res = eng.transcribe_window(&pcm, SingingLanguageHint::Auto);
            println!("WhisperSmall result: {:?}", res);
            res.unwrap();
        }
    }

    #[test]
    #[ignore]
    fn diagnose_cached_stream_pipeline() {
        let cache = crate::models::app_cache_dir().join("audio_16k.f32");
        if !cache.exists() {
            println!("No cached audio at {:?}", cache);
            return;
        }
        let bytes = std::fs::metadata(&cache).unwrap().len();
        let dur = (bytes as f64 / 4.0) / 16_000.0;
        println!("Cached stream duration: {:.1}s ({} bytes)", dur, bytes);

        let cfg = DetectionConfig::default();
        let (segs, used_ai) = segmenter::detect_song_segments_from_cache(&cache, dur, &cfg, |_, _| {}).unwrap();
        println!("Detected {} segments (used_ai={}):", segs.len(), used_ai);
        for s in &segs {
            println!("  Seg #{:02}: {:.1}s .. {:.1}s (dur {:.1}s, conf {:.2})", s.id, s.start_secs, s.end_secs, s.duration_secs(), s.music_confidence);
        }

        if let Some(first) = segs.first() {
            let probe_s = (first.start_secs + 20.0).min(first.end_secs - 10.0);
            let win = crate::media::read_pcm_16k_window(&cache, probe_s, 30.0).unwrap();
            let rms: f32 = (win.iter().map(|x| x * x).sum::<f32>() / win.len().max(1) as f32).sqrt();
            println!("First song probe RMS: {:.4}", rms);

            if is_model_installed(ModelId::WhisperSmall) {
                let mut eng = whisper::WhisperEngine::load(ModelId::WhisperSmall).unwrap();
                let r = eng.transcribe_window(&win, SingingLanguageHint::Auto).unwrap();
                println!("WhisperSmall Auto: lang={} text={:?}", r.detected_lang, r.text);
                let (cands, st) = identifier::identify_from_lyrics(&r.text, &r.detected_lang, true, false, "");
                println!("  ID Small: {:?} -> {:?}", st, cands.iter().take(3).map(|c| (&c.title, &c.artist, c.score, &c.source)).collect::<Vec<_>>());
            }
            if is_model_installed(ModelId::WhisperLargeV3Turbo) {
                let mut eng = whisper::WhisperEngine::load(ModelId::WhisperLargeV3Turbo).unwrap();
                let r = eng.transcribe_window(&win, SingingLanguageHint::Auto).unwrap();
                println!("WhisperLargeV3Turbo Auto: lang={} text={:?}", r.detected_lang, r.text);
                let (cands, st) = identifier::identify_from_lyrics(&r.text, &r.detected_lang, true, false, "");
                println!("  ID Turbo: {:?} -> {:?}", st, cands.iter().take(3).map(|c| (&c.title, &c.artist, c.score, &c.source)).collect::<Vec<_>>());
            }
        }

        let mp3 = dirs::download_dir().unwrap().join("Cartoon, Jéja - On & On (feat. Daniel Levi) [NCS Release].mp3");
        if mp3.exists() && is_model_installed(ModelId::KimVocal2) && is_model_installed(ModelId::WhisperSmall) {
            let (l, r) = crate::media::extract_stereo_44k_window(&mp3, 45.0, 20.0).unwrap();
            let raw_rms: f32 = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
            let voc = vocal_sep::isolate_vocals_to_16k(&l, &r).unwrap();
            let voc_rms: f32 = (voc.iter().map(|x| x * x).sum::<f32>() / voc.len().max(1) as f32).sqrt();
            println!("KimVocal2 test: raw_rms={:.4} voc_rms={:.4} samples={}", raw_rms, voc_rms, voc.len());
            let mut eng = whisper::WhisperEngine::load(ModelId::WhisperSmall).unwrap();
            let res = eng.transcribe_window(&voc, SingingLanguageHint::English).unwrap();
            println!("KimVocal2 -> WhisperSmall: {:?}", res);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{IdStatus, SongSegment, TrackCandidate};

    #[test]
    fn low_confidence_result_keeps_neutral_title_and_exposes_candidates() {
        let mut seg = SongSegment {
            id: 3,
            start_secs: 10.0,
            end_secs: 90.0,
            title: "Song #03".into(),
            artist: String::new(),
            transcript: String::new(),
            detected_lang: String::new(),
            music_confidence: 0.9,
            id_confidence: 0.0,
            id_status: IdStatus::Identifying,
            candidates: Vec::new(),
            enabled: true,
        };
        let cands = vec![TrackCandidate {
            title: "Random Guess".into(),
            artist: "Wrong Artist".into(),
            album: None,
            score: 0.42,
            source: "Ollama (qwen2.5:14b)+iTunes (unverified)".into(),
            snippet: "some lyrics".into(),
        }];

        apply_identification_result(
            &mut seg,
            "some lyrics".into(),
            "ja".into(),
            cands,
            IdStatus::LowConfidence,
            Some("Translated Guess".into()),
            Some("Translated Artist".into()),
        );

        assert_eq!(seg.title, "Song #03");
        assert!(seg.artist.is_empty());
        assert_eq!(seg.id_status, IdStatus::LowConfidence);
        assert!((seg.id_confidence - 0.42).abs() < 1e-4);
        assert_eq!(seg.candidates.len(), 1);
    }

    #[test]
    #[ignore]
    fn gpu_isolation_device_selection() {
        fn nvidia_used_mib() -> i64 {
            let out = std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .expect("nvidia-smi");
            String::from_utf8_lossy(&out.stdout)
                .trim()
                .lines()
                .next()
                .unwrap_or("0")
                .trim()
                .parse::<i64>()
                .unwrap_or(0)
        }

        fn amd_used_mib() -> i64 {
            let bytes = std::fs::read_to_string("/sys/class/drm/card1/device/mem_info_vram_used")
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
                .unwrap_or(0);
            bytes / (1024 * 1024)
        }

        let nv0 = nvidia_used_mib();
        let amd0 = amd_used_mib();
        println!("Baseline VRAM -> NVIDIA: {nv0} MiB | AMD: {amd0} MiB");

        let engine = WhisperEngine::load_with_device_threads(
            ModelId::WhisperLargeV3Turbo,
            Some(1),
            4,
        )
        .expect("load WhisperEngine on GPU #1");
        let _state = engine.create_state().expect("create WhisperState");

        let nv1 = nvidia_used_mib();
        let amd1 = amd_used_mib();
        println!(
            "After Whisper ({}) -> NVIDIA: {nv1} MiB ({:+} MiB) | AMD: {amd1} MiB ({:+} MiB)",
            engine.backend_label,
            nv1 - nv0,
            amd1 - amd0
        );
        assert!(
            engine.backend_label.contains("NVIDIA"),
            "Expected NVIDIA backend, got {}",
            engine.backend_label
        );
        assert!(
            nv1 - nv0 > 100,
            "Expected Whisper to allocate >100 MiB on NVIDIA, delta was {} MiB",
            nv1 - nv0
        );

        let (mut kim_sess, kim_backend) =
            load_kim_vocal_session_with_device(true, Some(1)).expect("load Kim Vocal 2 on GPU #1");
        assert_eq!(kim_backend, "WebGPU Vulkan");
        let (dim_f, dim_t) = kim_model_dims(&kim_sess).expect("kim dims");
        let dummy = Array4::<f32>::zeros((1, 4, dim_f, dim_t));
        let tensor = ort::value::TensorRef::from_array_view(dummy.view()).expect("tensor");
        let _outputs = kim_sess.run(ort::inputs![tensor]).expect("kim dummy run");

        let nv2 = nvidia_used_mib();
        let amd2 = amd_used_mib();
        println!(
            "After Kim Vocal 2 ({kim_backend}) -> NVIDIA: {nv2} MiB ({:+} MiB) | AMD: {amd2} MiB ({:+} MiB)",
            nv2 - nv1,
            amd2 - amd1
        );
        assert!(
            nv2 - nv1 > 50,
            "Expected Kim Vocal 2 to allocate >50 MiB on NVIDIA, delta was {} MiB",
            nv2 - nv1
        );
    }

    #[test]
    fn worker_ipc_messages_roundtrip_json() {
        let req = IdentifyWorkerRequest {
            media_path: PathBuf::from("/tmp/test.mkv"),
            cache_path: PathBuf::from("/tmp/audio_16k.f32"),
            jobs: vec![SongSegment {
                id: 7,
                start_secs: 10.0,
                end_secs: 70.0,
                enabled: true,
                title: String::new(),
                artist: String::new(),
                detected_lang: String::new(),
                music_confidence: 0.9,
                id_confidence: 0.0,
                id_status: IdStatus::Unidentified,
                transcript: String::new(),
                candidates: Vec::new(),
            }],
            detection: DetectionConfig::default(),
            performance: PerformanceConfig {
                vulkan_device_id: Some(1),
                ..PerformanceConfig::default()
            },
        };
        let req_json = serde_json::to_string(&req).expect("serialize request");
        let parsed_req: IdentifyWorkerRequest =
            serde_json::from_str(&req_json).expect("deserialize request");
        assert_eq!(parsed_req.jobs.len(), 1);
        assert_eq!(parsed_req.performance.vulkan_device_id, Some(1));

        let msg = IdentifyWorkerMsg::Event(IdentifyEvent::Progress {
            fraction: 0.5,
            text: "Paso 1/2".to_string(),
        });
        let msg_json = serde_json::to_string(&msg).expect("serialize msg");
        let parsed_msg: IdentifyWorkerMsg =
            serde_json::from_str(&msg_json).expect("deserialize msg");
        assert!(matches!(
            parsed_msg,
            IdentifyWorkerMsg::Event(IdentifyEvent::Progress { .. })
        ));
    }
}
