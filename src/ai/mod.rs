pub mod identifier;
pub mod segmenter;
pub mod vocal_sep;
pub mod whisper;

use crate::ai::identifier::{
    clean_transcript, has_cjk_or_hangul, identify_from_lyrics, identify_from_spoken_intro,
    save_to_repertoire, translate_song_metadata,
};
use crate::ai::vocal_sep::isolate_vocals_to_16k;
use crate::ai::whisper::{WhisperEngine, WhisperResult};
use crate::media::{extract_stereo_44k_window, read_pcm_16k_window};
use crate::models::is_model_installed;
use crate::types::{DetectionConfig, IdStatus, ModelId, SongSegment, TrackCandidate};
use ort::environment::Environment;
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

/// Create an optimized ONNX Runtime session from an `.onnx` file.
pub fn load_onnx_session(path: &Path) -> Result<Session, String> {
    let env = shared_ort_env()?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);

    Session::builder(&env)
        .map_err(|e| format!("ORT session builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ORT optimization level error: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("ORT threads error: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("Failed loading ONNX model {}: {e}", path.display()))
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

/// Shared GUI + CLI identification pipeline:
/// 1) Runs Whisper (`Vulkan`/`CPU`) sequentially on each segment (with optional Kim Vocal 2
///    isolation, 2nd chorus enrichment window, and 12s pre-song intro fallback).
/// 2) Fans out Genius + LRCLIB + iTunes + optional Ollama lookups (+ title translation) across 3 worker threads.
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

    struct NetJob {
        seg_id: u64,
        transcript: String,
        detected_lang: String,
        intro_text: Option<(String, String)>,
    }

    let queue: Arc<Mutex<VecDeque<NetJob>>> = Arc::new(Mutex::new(VecDeque::new()));
    let producer_done = Arc::new(AtomicBool::new(false));
    let net_done_count = Arc::new(AtomicUsize::new(0));
    let net_workers = 3_usize.min(total.max(1));
    let mut handles = Vec::with_capacity(net_workers);

    for _ in 0..net_workers {
        let q = Arc::clone(&queue);
        let p_done = Arc::clone(&producer_done);
        let done_cnt = Arc::clone(&net_done_count);
        let cfg_w = cfg.clone();
        let cb_w = Arc::clone(&cb);

        handles.push(std::thread::spawn(move || {
            loop {
                let next_item = q.lock().ok().and_then(|mut l| l.pop_front());
                let Some(item) = next_item else {
                    if p_done.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    continue;
                };

                let (mut candidates, mut status) = identify_from_lyrics(
                    &item.transcript,
                    &item.detected_lang,
                    cfg_w.use_lrclib,
                    cfg_w.use_ollama,
                    &cfg_w.ollama_model,
                );
                let mut full_transcript = item.transcript;

                if status == IdStatus::Unidentified
                    && let Some((intro_txt, intro_lang)) = item.intro_text
                {
                    let (intro_cands, intro_status) = identify_from_spoken_intro(
                        &intro_txt,
                        &intro_lang,
                        cfg_w.use_lrclib,
                        cfg_w.use_ollama,
                        &cfg_w.ollama_model,
                    );
                    if !intro_txt.trim().is_empty() {
                        full_transcript = format!("{full_transcript}\n[Intro]: {intro_txt}");
                    }
                    if !intro_cands.is_empty() {
                        candidates = intro_cands;
                        status = intro_status;
                    }
                }

                let (translated_title, translated_artist) = if cfg_w.translate_titles
                    && status == IdStatus::Matched
                    && let Some(top) = candidates.first()
                {
                    let (tt, ta) = translate_song_metadata(
                        &top.title,
                        &top.artist,
                        &item.detected_lang,
                        cfg_w.use_ollama,
                        &cfg_w.ollama_model,
                    );
                    (
                        (tt != top.title).then_some(tt),
                        (ta != top.artist).then_some(ta),
                    )
                } else {
                    (None, None)
                };

                cb_w(IdentifyEvent::SegmentIdentified {
                    segment_id: item.seg_id,
                    transcript: full_transcript,
                    detected_lang: item.detected_lang,
                    candidates,
                    status,
                    translated_title,
                    translated_artist,
                });

                let completed = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                cb_w(IdentifyEvent::Progress {
                    fraction: (completed as f32 / total as f32).clamp(0.05, 1.0),
                    text: format!("Identified {completed}/{total} songs..."),
                });
            }
        }));
    }

    let load_window = |start: f64, dur: f64| -> Vec<f32> {
        if use_kim {
            match extract_stereo_44k_window(media_path, start, dur)
                .and_then(|(l, r)| isolate_vocals_to_16k(&l, &r))
            {
                Ok(vocals) if !vocals.is_empty() => vocals,
                _ => read_pcm_16k_window(cache_path, start, dur).unwrap_or_default(),
            }
        } else {
            read_pcm_16k_window(cache_path, start, dur).unwrap_or_default()
        }
    };

    for (i, seg) in jobs.iter().enumerate() {
        cb(IdentifyEvent::Progress {
            fraction: ((i as f32 + 0.1) / total as f32).min(0.95),
            text: format!(
                "Transcribing song {}/{} [{}]...",
                i + 1,
                total,
                engine.backend_label
            ),
        });

        let probe_start = (seg.start_secs + cfg.lyric_probe_offset_secs)
            .min((seg.end_secs - 10.0).max(seg.start_secs));
        let probe_dur = (seg.end_secs - probe_start).clamp(8.0, 30.0);
        let win1 = load_window(probe_start, probe_dur);

        let mut chosen = engine.transcribe_window(&win1, cfg.language_hint);

        if let Ok(res1) = chosen.as_ref().cloned() {
            let c1 = clean_transcript(&res1.text);
            if seg.duration_secs() >= 85.0 && (c1.chars().count() < 50 || cfg.use_lrclib) {
                let probe2_start =
                    (seg.start_secs + 55.0).min((seg.end_secs - 12.0).max(seg.start_secs));
                if (probe2_start - probe_start).abs() >= 12.0 {
                    let probe2_dur = (seg.end_secs - probe2_start).clamp(10.0, 30.0);
                    let win2 = load_window(probe2_start, probe2_dur);
                    if let Ok(res2) = engine.transcribe_window(&win2, cfg.language_hint) {
                        let c2 = clean_transcript(&res2.text);
                        if !c2.is_empty() {
                            let combined_text = if c1.is_empty() {
                                res2.text.clone()
                            } else {
                                format!("{}\n{}", res1.text.trim(), res2.text.trim())
                            };
                            let lang = if (has_cjk_or_hangul(&c2) && !has_cjk_or_hangul(&c1))
                                || (has_cjk_or_hangul(&c2) == has_cjk_or_hangul(&c1)
                                    && c2.chars().count() > c1.chars().count())
                            {
                                res2.detected_lang
                            } else {
                                res1.detected_lang
                            };
                            chosen = Ok(WhisperResult {
                                text: combined_text,
                                detected_lang: lang,
                            });
                        }
                    }
                }
            }
        }

        match chosen {
            Ok(res) => {
                let intro_text = if clean_transcript(&res.text).chars().count() < 14
                    && seg.start_secs >= 4.0
                {
                    let intro_start = (seg.start_secs - 12.0).max(0.0);
                    let intro_dur = seg.start_secs - intro_start;
                    read_pcm_16k_window(cache_path, intro_start, intro_dur)
                        .ok()
                        .and_then(|pcm| engine.transcribe_window(&pcm, cfg.language_hint).ok())
                        .map(|ir| (ir.text, ir.detected_lang))
                } else {
                    None
                };

                if let Ok(mut q) = queue.lock() {
                    q.push_back(NetJob {
                        seg_id: seg.id,
                        transcript: res.text,
                        detected_lang: res.detected_lang,
                        intro_text,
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
                net_done_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    producer_done.store(true, Ordering::Relaxed);
    for h in handles {
        let _ = h.join();
    }
    Ok(())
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
