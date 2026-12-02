use crate::models::model_dir;
use crate::types::{ModelId, SingingLanguageHint};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, get_lang_str, vulkan,
};

/// Result of transcribing a 30-second audio window with Whisper (Vulkan GPU or CPU fallback).
#[derive(Debug, Clone)]
pub struct WhisperResult {
    pub text: String,
    pub detected_lang: String,
}

/// Loaded `whisper.cpp` context using Vulkan GPU by default and falling back to CPU.
pub struct WhisperEngine {
    ctx: WhisperContext,
    pub backend_label: String,
}

impl WhisperEngine {
    pub fn load(model: ModelId) -> Result<Self, String> {
        let model_path = model_dir(model).join("model.bin");

        // Find first real hardware Vulkan GPU (skip Mesa llvmpipe software rasterizer)
        let hw_gpu = vulkan::list_devices()
            .into_iter()
            .find(|d| !d.name.to_lowercase().contains("llvmpipe"));

        if let Some(gpu) = hw_gpu {
            let mut params = WhisperContextParameters::default();
            params.use_gpu(true).gpu_device(gpu.id);
            if let Ok(ctx) = WhisperContext::new_with_params(&model_path, params) {
                return Ok(Self {
                    ctx,
                    backend_label: format!("Vulkan ({})", gpu.name),
                });
            }
        }

        // Automatic fallback to CPU if no physical Vulkan GPU is available or init failed
        let mut cpu_params = WhisperContextParameters::default();
        cpu_params.use_gpu(false);
        let ctx = WhisperContext::new_with_params(&model_path, cpu_params)
            .map_err(|e| format!("Failed loading Whisper model {}: {e}", model_path.display()))?;

        Ok(Self {
            ctx,
            backend_label: "CPU".to_string(),
        })
    }

    /// Transcribe up to ~30 seconds of 16 kHz mono audio into text + detected language code.
    pub fn transcribe_window(
        &mut self,
        pcm_16k: &[f32],
        hint: SingingLanguageHint,
    ) -> Result<WhisperResult, String> {
        if pcm_16k.is_empty() {
            return Ok(WhisperResult {
                text: String::new(),
                detected_lang: hint.whisper_code().unwrap_or("ja").to_string(),
            });
        }

        let mut state = self
            .ctx
            .create_state()
            .map_err(|e| format!("Whisper state error: {e}"))?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8) as i32)
            .unwrap_or(4);

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(threads);
        params.set_language(hint.whisper_code());
        params.set_translate(false);
        params.set_no_context(true);
        params.set_single_segment(false);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        state
            .full(params, pcm_16k)
            .map_err(|e| format!("Whisper inference error: {e}"))?;

        let mut text = String::new();
        for seg in state.as_iter() {
            // Skip high-probability silence segments when Whisper emits hallucinated filler
            if seg.no_speech_probability() > 0.82 && state.full_n_segments() > 1 {
                continue;
            }
            if let Ok(bytes) = seg.to_bytes() {
                let s = String::from_utf8_lossy(bytes);
                let trimmed = s.trim();
                if trimmed.is_empty() || is_whisper_hallucination(trimmed) {
                    continue;
                }
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(trimmed);
            }
        }

        let detected_lang = if let Some(code) = hint.whisper_code() {
            code.to_string()
        } else {
            let lang_id = state.full_lang_id_from_state();
            get_lang_str(lang_id).unwrap_or("ja").to_string()
        };

        Ok(WhisperResult {
            text: text.trim().to_string(),
            detected_lang,
        })
    }
}

fn is_whisper_hallucination(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    for phrase in [
        "thanks for watching",
        "thank you for watching",
        "subscribe",
        "ご視聴ありがとうございました",
        "チャンネル登録",
        "[ silence ]",
        "[music]",
        "(music)",
        "♪",
    ] {
        if lower == phrase || lower.trim_matches(|c: char| !c.is_alphanumeric()) == phrase {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_enumeration_does_not_panic() {
        let devs = vulkan::list_devices();
        for d in devs {
            assert!(!d.name.is_empty());
        }
    }
}
