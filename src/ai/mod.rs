pub mod identifier;
pub mod segmenter;
pub mod vocal_sep;
pub mod whisper;

use crate::ai::identifier::{
    IdentifyOptions, clean_transcript, has_cjk_or_hangul, has_substantial_lyrics,
    identify_from_lyrics_with_options, identify_from_spoken_intro, save_to_repertoire,
    translate_song_metadata,
};
use crate::ai::vocal_sep::{isolate_vocals_with_session, load_kim_vocal_session};
use crate::ai::whisper::{WhisperEngine, WhisperResult};
use crate::media::{extract_stereo_44k_window, read_pcm_16k_window};
use crate::models::is_model_installed;
use crate::types::{DetectionConfig, IdStatus, ModelId, SongSegment, TrackCandidate};
use ort::environment::Environment;
#[cfg(not(target_os = "windows"))]
use ort::ep::{ExecutionProvider, WebGPU};
use ort::session::{Session, builder::GraphOptimizationLevel};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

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
fn has_hardware_vulkan_gpu() -> bool {
    whisper_rs::vulkan::list_devices()
        .into_iter()
        .any(|d| !d.name.to_lowercase().contains("llvmpipe"))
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
    let env = shared_ort_env()?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);

    #[cfg(not(target_os = "windows"))]
    if prefer_gpu
        && WebGPU::is_available().unwrap_or(false)
        && has_hardware_vulkan_gpu()
    {
        #[cfg(target_os = "linux")]
        let ep = WebGPU::default()
            .with_dawn_backend_type(ort::ep::webgpu::DawnBackendType::Vulkan)
            .build();
        #[cfg(not(target_os = "linux"))]
        let ep = WebGPU::default().build();

        if let Ok(builder) = Session::builder(&env)
            && let Ok(builder) = builder.with_execution_providers([ep])
            && let Ok(mut builder) = builder.with_optimization_level(GraphOptimizationLevel::Level3)
            && let Ok(sess) = builder.commit_from_file(path)
        {
            #[cfg(target_os = "linux")]
            return Ok((sess, "WebGPU Vulkan"));
            #[cfg(not(target_os = "linux"))]
            return Ok((sess, "WebGPU GPU"));
        }
    }
    #[cfg(target_os = "windows")]
    let _ = prefer_gpu;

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
#[derive(Debug, Clone)]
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

fn load_window(
    media_path: &Path,
    cache_path: &Path,
    start: f64,
    dur: f64,
    kim_session: Option<&mut Session>,
) -> Vec<f32> {
    if let Some(session) = kim_session {
        match extract_stereo_44k_window(media_path, start, dur)
            .and_then(|(l, r)| isolate_vocals_with_session(session, &l, &r))
        {
            Ok(vocals) if !vocals.is_empty() => vocals,
            _ => read_pcm_16k_window(cache_path, start, dur).unwrap_or_default(),
        }
    } else {
        read_pcm_16k_window(cache_path, start, dur).unwrap_or_default()
    }
}

fn probe_window_bounds(seg: &SongSegment, offset: f64, min_dur: f64) -> (f64, f64) {
    let start = (seg.start_secs + offset).min((seg.end_secs - 10.0).max(seg.start_secs));
    let dur = (seg.end_secs - start).clamp(min_dur, 30.0);
    (start, dur)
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

fn enrich_with_chorus_windows(
    engine: &mut WhisperEngine,
    media_path: &Path,
    cache_path: &Path,
    seg: &SongSegment,
    p1_start: f64,
    hint: crate::types::SingingLanguageHint,
    mut best_res: WhisperResult,
    mut kim_sess: Option<&mut Session>,
) -> WhisperResult {
    let dur = seg.duration_secs();
    if dur < 70.0 {
        return best_res;
    }

    let mut probed_starts = vec![p1_start];
    let mut try_probe = |offset_secs: f64, min_sep: f64, acc: WhisperResult| -> WhisperResult {
        let (p_start, p_dur) = probe_window_bounds(seg, offset_secs, 10.0);
        if probed_starts.iter().any(|s| (p_start - *s).abs() < min_sep) {
            return acc;
        }
        probed_starts.push(p_start);
        let win = load_window(media_path, cache_path, p_start, p_dur, kim_sess.as_deref_mut());
        if let Ok(res) = engine.transcribe_window(&win, hint) {
            merge_whisper_results(acc, res)
        } else {
            acc
        }
    };

    // Always probe +55s (typical first chorus) on >=70s segments, and ~45% mid-chorus on >=110s.
    best_res = try_probe(55.0, 12.0, best_res);
    if dur >= 110.0 {
        let mid_offset = (dur * 0.45).clamp(72.0, (dur - 14.0).max(72.0));
        best_res = try_probe(mid_offset, 14.0, best_res);
    }

    // On long songs (>=140s) or short merged text (<45 chars), also sample late chorus (~72%).
    let clean_len = clean_transcript(&best_res.text).chars().count();
    if dur >= 140.0 || clean_len < 45 {
        let late_offset = (dur * 0.72).clamp(80.0, (dur - 12.0).max(80.0));
        best_res = try_probe(late_offset, 14.0, best_res);
    }

    best_res
}

fn maybe_transcribe_intro(
    engine: &mut WhisperEngine,
    cache_path: &Path,
    seg: &SongSegment,
    transcript: &str,
    cfg: &DetectionConfig,
) -> Option<(String, String)> {
    if clean_transcript(transcript).chars().count() >= 14 || seg.start_secs < 4.0 {
        return None;
    }
    let intro_start = (seg.start_secs - 12.0).max(0.0);
    let intro_dur = seg.start_secs - intro_start;
    read_pcm_16k_window(cache_path, intro_start, intro_dur)
        .ok()
        .and_then(|pcm| engine.transcribe_window(&pcm, cfg.language_hint).ok())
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

fn resolve_and_emit_segment(
    seg: &SongSegment,
    transcript: String,
    detected_lang: String,
    intro_text: Option<(String, String)>,
    audio_wav_bytes: Option<&[u8]>,
    prior_candidates: Vec<TrackCandidate>,
    cfg: &DetectionConfig,
    cb: &dyn Fn(IdentifyEvent),
) -> (IdStatus, Vec<TrackCandidate>, String) {
    let opts = build_identify_options(cfg, true, audio_wav_bytes);
    let (mut candidates, mut status) =
        identify_from_lyrics_with_options(&transcript, &detected_lang, &opts);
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

    emit_identified_event(
        seg.id,
        full_transcript.clone(),
        detected_lang,
        candidates.clone(),
        status,
        cfg,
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
            cfg.use_ollama,
            &cfg.ollama_url,
            &cfg.ollama_model,
        );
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

/// Shared GUI + CLI identification pipeline:
/// - **Fast-Pass (`cfg.fast_pass == true`, default):**
///   Stage 1 reads cached 16 kHz PCM windows directly, runs Whisper GPU, and verifies via
///   Repertoire / LRCLIB / Genius (`>= 0.58` & `>= 40` chars, or `>= 0.65` & `>= 22` chars).
///   Stage 2 runs Kim Vocal 2 (`WebGPU Vulkan` when available, CPU fallback) + 2nd window ONLY on
///   unresolved songs, streaming Web/SearXNG results live to the UI as each song finishes.
///   Stage 3 frees Whisper/Kim VRAM and runs local Ollama / Gemini on any still-unmatched songs.
/// - **Always Isolate (`cfg.fast_pass == false`):** runs Kim Vocal 2 upfront on every song.
pub fn identify_segments_batch<F>(
    media_path: &Path,
    cache_path: &Path,
    jobs: &[SongSegment],
    cfg: &DetectionConfig,
    on_event: F,
) -> Result<(), String>
where
    F: Fn(IdentifyEvent) + Send + Sync + 'static,
{
    if jobs.is_empty() {
        return Ok(());
    }

    let mut engine = WhisperEngine::load(cfg.whisper_model)?;
    let total = jobs.len();
    let use_kim = cfg.isolate_vocals && is_model_installed(ModelId::KimVocal2);
    let cb: Arc<dyn Fn(IdentifyEvent) + Send + Sync> = Arc::new(on_event);
    let defer_local_ollama = cfg.use_ollama && is_local_ollama_url(&cfg.ollama_url);
    let has_stage3_llm = cfg.use_gemini || defer_local_ollama;

    let mut kim_bundle: Option<(Session, &'static str)> = if use_kim && !cfg.fast_pass {
        load_kim_vocal_session().ok()
    } else {
        None
    };

    #[derive(Clone)]
    struct HeavyJob {
        seg: SongSegment,
        transcript: String,
        detected_lang: String,
        intro_text: Option<(String, String)>,
        prior_candidates: Vec<TrackCandidate>,
    }

    let run_stage3_llm = |llm_jobs: Vec<HeavyJob>, done_count: Arc<AtomicUsize>| {
        if llm_jobs.is_empty() {
            return;
        }
        let llm_total = llm_jobs.len();
        let llm_queue: Arc<Mutex<VecDeque<HeavyJob>>> =
            Arc::new(Mutex::new(llm_jobs.into_iter().collect()));
        let llm_done = Arc::new(AtomicUsize::new(0));
        let workers = 2_usize.min(llm_total.max(1));
        let mut handles = Vec::with_capacity(workers);
        let stage_tag = if cfg.use_ollama && cfg.use_gemini {
            format!("{} + Gemini", cfg.ollama_model)
        } else if cfg.use_ollama {
            cfg.ollama_model.clone()
        } else {
            cfg.gemini_model.clone()
        };

        for _ in 0..workers {
            let q = Arc::clone(&llm_queue);
            let d_cnt = Arc::clone(&done_count);
            let l_cnt = Arc::clone(&llm_done);
            let cfg_w = cfg.clone();
            let cb_w = Arc::clone(&cb);
            let cp = cache_path.to_path_buf();
            let tag = stage_tag.clone();

            handles.push(std::thread::spawn(move || loop {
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
                    cb_w.as_ref(),
                );
                let ld = l_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                let td = d_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                cb_w(IdentifyEvent::Progress {
                    fraction: (0.85 + 0.15 * (ld as f32 / llm_total as f32)).clamp(0.85, 1.0),
                    text: format!(
                        "Paso 3/3 · Desempate IA {tag}: {ld}/{llm_total} ({td}/{total} total)..."
                    ),
                });
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    };

    if !cfg.fast_pass {
        // Legacy / Maximum-Cleanliness path: Kim Vocal 2 upfront on every segment, streaming web live
        let queue: Arc<Mutex<VecDeque<HeavyJob>>> = Arc::new(Mutex::new(VecDeque::new()));
        let llm_pending: Arc<Mutex<Vec<HeavyJob>>> = Arc::new(Mutex::new(Vec::new()));
        let producer_done = Arc::new(AtomicBool::new(false));
        let done_count = Arc::new(AtomicUsize::new(0));
        let workers = 3_usize.min(total.max(1));
        let mut handles = Vec::with_capacity(workers);

        for _ in 0..workers {
            let q = Arc::clone(&queue);
            let p_done = Arc::clone(&producer_done);
            let l_pend = Arc::clone(&llm_pending);
            let d_cnt = Arc::clone(&done_count);
            let cfg_w = cfg.clone();
            let cb_w = Arc::clone(&cb);
            let cp = cache_path.to_path_buf();

            handles.push(std::thread::spawn(move || loop {
                let next_item = q.lock().ok().and_then(|mut l| l.pop_front());
                let Some(item) = next_item else {
                    if p_done.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    continue;
                };

                // Run Web/LRCLIB/Genius immediately so UI fills live; defer local Ollama to Step 3
                let mut immediate_cfg = cfg_w.clone();
                if defer_local_ollama {
                    immediate_cfg.use_ollama = false;
                    immediate_cfg.use_gemini = false;
                }
                let wav = (!defer_local_ollama)
                    .then(|| maybe_gemini_audio(&item.seg, &item.transcript, &cp, &cfg_w))
                    .flatten();
                let (st, cands, full_tr) = resolve_and_emit_segment(
                    &item.seg,
                    item.transcript,
                    item.detected_lang.clone(),
                    item.intro_text.clone(),
                    wav.as_deref(),
                    item.prior_candidates,
                    &immediate_cfg,
                    cb_w.as_ref(),
                );

                if has_stage3_llm && defer_local_ollama && st != IdStatus::Matched {
                    if let Ok(mut lp) = l_pend.lock() {
                        lp.push(HeavyJob {
                            seg: item.seg,
                            transcript: full_tr,
                            detected_lang: item.detected_lang,
                            intro_text: item.intro_text,
                            prior_candidates: cands,
                        });
                    }
                } else {
                    let done = d_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                    cb_w(IdentifyEvent::Progress {
                        fraction: (done as f32 / total as f32).clamp(0.05, if has_stage3_llm { 0.85 } else { 1.0 }),
                        text: format!("Identificando letras: {done}/{total} canciones..."),
                    });
                }
            }));
        }

        let kim_label = kim_bundle.as_ref().map(|(_, lbl)| *lbl).unwrap_or("Directo");
        for (i, seg) in jobs.iter().enumerate() {
            cb(IdentifyEvent::Progress {
                fraction: ((i as f32 + 0.1) / total as f32).min(0.85),
                text: format!(
                    "Transcribiendo {}/{total} [Kim: {kim_label} · {}]...",
                    i + 1,
                    engine.backend_label
                ),
            });
            let (p1_start, p1_dur) = probe_window_bounds(seg, cfg.lyric_probe_offset_secs, 8.0);
            let win1 = load_window(
                media_path,
                cache_path,
                p1_start,
                p1_dur,
                kim_bundle.as_mut().map(|(s, _)| s),
            );
            let chosen = engine.transcribe_window(&win1, cfg.language_hint).map(|res1| {
                enrich_with_chorus_windows(
                    &mut engine,
                    media_path,
                    cache_path,
                    seg,
                    p1_start,
                    cfg.language_hint,
                    res1,
                    kim_bundle.as_mut().map(|(s, _)| s),
                )
            });

            match chosen {
                Ok(res) => {
                    let intro_text =
                        maybe_transcribe_intro(&mut engine, cache_path, seg, &res.text, cfg);
                    if let Ok(mut q) = queue.lock() {
                        q.push_back(HeavyJob {
                            seg: seg.clone(),
                            transcript: res.text,
                            detected_lang: res.detected_lang,
                            intro_text,
                            prior_candidates: Vec::new(),
                        });
                    }
                }
                Err(e) => {
                    cb(IdentifyEvent::SegmentIdentified {
                        segment_id: seg.id,
                        transcript: format!("[Error: {e}]"),
                        detected_lang: String::new(),
                        candidates: Vec::new(),
                        status: IdStatus::Unidentified,
                        translated_title: None,
                        translated_artist: None,
                    });
                    done_count.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        producer_done.store(true, Ordering::Relaxed);
        for h in handles {
            let _ = h.join();
        }
        drop(kim_bundle);
        drop(engine); // Free GPU VRAM before local Ollama runs

        let llm_jobs = llm_pending
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default();
        run_stage3_llm(llm_jobs, done_count);
        return Ok(());
    }

    // === FAST-PASS STAGE 1: raw 16 kHz cache + Whisper GPU + fast metadata lookup ===
    struct Stage1Job {
        seg: SongSegment,
        transcript: String,
        detected_lang: String,
    }

    let s1_queue: Arc<Mutex<VecDeque<Stage1Job>>> = Arc::new(Mutex::new(VecDeque::new()));
    let s1_producer_done = Arc::new(AtomicBool::new(false));
    let stage2_pending: Arc<Mutex<Vec<HeavyJob>>> = Arc::new(Mutex::new(Vec::new()));
    let done_count = Arc::new(AtomicUsize::new(0));

    let s1_workers = 3_usize.min(total.max(1));
    let mut s1_handles = Vec::with_capacity(s1_workers);
    for _ in 0..s1_workers {
        let q = Arc::clone(&s1_queue);
        let p_done = Arc::clone(&s1_producer_done);
        let s2_list = Arc::clone(&stage2_pending);
        let d_cnt = Arc::clone(&done_count);
        let cfg_w = cfg.clone();
        let cb_w = Arc::clone(&cb);
        s1_handles.push(std::thread::spawn(move || loop {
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
            if fast_resolved {
                emit_identified_event(
                    item.seg.id,
                    item.transcript,
                    item.detected_lang,
                    cands,
                    IdStatus::Matched,
                    &cfg_w,
                    cb_w.as_ref(),
                );
                let done = d_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                cb_w(IdentifyEvent::Progress {
                    fraction: (0.45 * (done as f32 / total as f32)).clamp(0.05, 0.45),
                    text: format!("Paso 1/2 · Fast-Pass resueltas {done}/{total}..."),
                });
            } else if let Ok(mut pending) = s2_list.lock() {
                pending.push(HeavyJob {
                    seg: item.seg,
                    transcript: item.transcript,
                    detected_lang: item.detected_lang,
                    intro_text: None,
                    prior_candidates: cands,
                });
            }
        }));
    }

    for (i, seg) in jobs.iter().enumerate() {
        cb(IdentifyEvent::Progress {
            fraction: (0.42 * ((i as f32 + 0.2) / total as f32)).clamp(0.02, 0.44),
            text: format!(
                "Paso 1/2 · Fast-Pass GPU {}/{total} [{}]...",
                i + 1,
                engine.backend_label
            ),
        });
        let (p1_start, p1_dur) = probe_window_bounds(seg, cfg.lyric_probe_offset_secs, 8.0);
        let win1 = read_pcm_16k_window(cache_path, p1_start, p1_dur).unwrap_or_default();
        match engine.transcribe_window(&win1, cfg.language_hint) {
            Ok(res) => {
                if let Ok(mut q) = s1_queue.lock() {
                    q.push_back(Stage1Job {
                        seg: seg.clone(),
                        transcript: res.text,
                        detected_lang: res.detected_lang,
                    });
                }
            }
            Err(e) => {
                cb(IdentifyEvent::SegmentIdentified {
                    segment_id: seg.id,
                    transcript: format!("[Error: {e}]"),
                    detected_lang: String::new(),
                    candidates: Vec::new(),
                    status: IdStatus::Unidentified,
                    translated_title: None,
                    translated_artist: None,
                });
                done_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    s1_producer_done.store(true, Ordering::Relaxed);
    for h in s1_handles {
        let _ = h.join();
    }

    // === FAST-PASS STAGE 2: Kim Vocal 2 (WebGPU Vulkan / CPU) + Live Web/SearXNG Rescue ===
    let rescue_jobs = stage2_pending
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default();
    if rescue_jobs.is_empty() {
        return Ok(());
    }

    if use_kim {
        kim_bundle = load_kim_vocal_session().ok();
    }
    let kim_label = kim_bundle.as_ref().map(|(_, lbl)| *lbl).unwrap_or("Chorus");
    let r_total = rescue_jobs.len();

    let s2_queue: Arc<Mutex<VecDeque<HeavyJob>>> = Arc::new(Mutex::new(VecDeque::new()));
    let s2_producer_done = Arc::new(AtomicBool::new(false));
    let stage3_pending: Arc<Mutex<Vec<HeavyJob>>> = Arc::new(Mutex::new(Vec::new()));
    let s2_web_done = Arc::new(AtomicUsize::new(0));
    let s2_workers = 3_usize.min(r_total.max(1));
    let mut s2_handles = Vec::with_capacity(s2_workers);

    for _ in 0..s2_workers {
        let q = Arc::clone(&s2_queue);
        let p_done = Arc::clone(&s2_producer_done);
        let s3_pend = Arc::clone(&stage3_pending);
        let d_cnt = Arc::clone(&done_count);
        let w_cnt = Arc::clone(&s2_web_done);
        let cfg_w = cfg.clone();
        let cb_w = Arc::clone(&cb);
        let cp = cache_path.to_path_buf();

        s2_handles.push(std::thread::spawn(move || loop {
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

            let (st, cands, full_tr) = resolve_and_emit_segment(
                &item.seg,
                item.transcript,
                item.detected_lang.clone(),
                item.intro_text.clone(),
                wav.as_deref(),
                item.prior_candidates,
                &immediate_cfg,
                cb_w.as_ref(),
            );

            let wd = w_cnt.fetch_add(1, Ordering::Relaxed) + 1;
            if has_stage3_llm && defer_local_ollama && st != IdStatus::Matched {
                if let Ok(mut sp) = s3_pend.lock() {
                    sp.push(HeavyJob {
                        seg: item.seg,
                        transcript: full_tr,
                        detected_lang: item.detected_lang,
                        intro_text: item.intro_text,
                        prior_candidates: cands,
                    });
                }
                cb_w(IdentifyEvent::Progress {
                    fraction: (0.48 + 0.36 * (wd as f32 / r_total as f32)).min(0.84),
                    text: format!(
                        "Paso 2/2 · Web/SearXNG ({wd}/{r_total}) · en espera de IA..."
                    ),
                });
            } else {
                let td = d_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                cb_w(IdentifyEvent::Progress {
                    fraction: (0.48 + 0.36 * (wd as f32 / r_total as f32))
                        .min(if defer_local_ollama { 0.84 } else { 1.0 }),
                    text: format!("Paso 2/2 · Rescatadas {wd}/{r_total} ({td}/{total} total)..."),
                });
            }
        }));
    }

    for (ri, mut job) in rescue_jobs.into_iter().enumerate() {
        cb(IdentifyEvent::Progress {
            fraction: (0.46 + 0.36 * ((ri as f32 + 0.2) / r_total as f32)).min(0.83),
            text: format!(
                "Paso 2/2 · Rescate {}/{r_total}: Kim Vocal 2 [{kim_label}] + Whisper...",
                ri + 1
            ),
        });

        let base_res = WhisperResult {
            text: job.transcript.clone(),
            detected_lang: job.detected_lang.clone(),
        };

        let mut best_res = if kim_bundle.is_some() {
            let (p1_start, p1_dur) =
                probe_window_bounds(&job.seg, cfg.lyric_probe_offset_secs, 8.0);
            let kim_win1 = load_window(
                media_path,
                cache_path,
                p1_start,
                p1_dur,
                kim_bundle.as_mut().map(|(s, _)| s),
            );
            match engine.transcribe_window(&kim_win1, cfg.language_hint) {
                Ok(k_res)
                    if clean_transcript(&k_res.text).chars().count()
                        >= clean_transcript(&base_res.text).chars().count() =>
                {
                    k_res
                }
                _ => base_res,
            }
        } else {
            base_res
        };

        let (p1_start, _) = probe_window_bounds(&job.seg, cfg.lyric_probe_offset_secs, 8.0);
        best_res = enrich_with_chorus_windows(
            &mut engine,
            media_path,
            cache_path,
            &job.seg,
            p1_start,
            cfg.language_hint,
            best_res,
            kim_bundle.as_mut().map(|(s, _)| s),
        );

        job.transcript = best_res.text;
        job.detected_lang = best_res.detected_lang;
        job.intro_text =
            maybe_transcribe_intro(&mut engine, cache_path, &job.seg, &job.transcript, cfg);
        if let Ok(mut q) = s2_queue.lock() {
            q.push_back(job);
        }
    }

    s2_producer_done.store(true, Ordering::Relaxed);
    for h in s2_handles {
        let _ = h.join();
    }

    // Release Whisper + Kim Vocal 2 GPU VRAM before launching local Ollama / Gemini
    drop(kim_bundle);
    drop(engine);

    let s3_jobs = stage3_pending
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default();
    run_stage3_llm(s3_jobs, done_count);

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
}
