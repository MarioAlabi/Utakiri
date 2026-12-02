pub mod identifier;
pub mod segmenter;
pub mod vocal_sep;
pub mod whisper;

use ort::environment::Environment;
use ort::session::{Session, builder::GraphOptimizationLevel};
use std::path::Path;
use std::sync::{Arc, OnceLock};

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
