use crate::types::{AppSettings, ModelId};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Single downloadable file belonging to an AI model package.
#[derive(Debug, Clone, Copy)]
pub struct ModelFileSpec {
    pub file_name: &'static str,
    pub url: &'static str,
    pub approx_bytes: u64,
}

/// Complete specification of a managed local AI model.
#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub name: &'static str,
    pub role_es: &'static str,
    pub role_en: &'static str,
    pub size_label: &'static str,
    pub files: &'static [ModelFileSpec],
}

const YAMNET_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    file_name: "yamnet.onnx",
    url: "https://huggingface.co/andrelgomes/yamnet-onnx/resolve/main/yamnet.onnx",
    approx_bytes: 16_093_603,
}];

const SILERO_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    file_name: "silero_vad.onnx",
    url: "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
    approx_bytes: 2_330_000,
}];

const WHISPER_BASE_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    file_name: "model.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    approx_bytes: 147_951_465,
}];

const WHISPER_SMALL_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    file_name: "model.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
    approx_bytes: 190_085_487,
}];

const WHISPER_TURBO_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    file_name: "model.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
    approx_bytes: 574_041_195,
}];

const KIM_VOCAL_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    file_name: "Kim_Vocal_2.onnx",
    url: "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/Kim_Vocal_2.onnx",
    approx_bytes: 67_000_000,
}];

pub fn model_spec(id: ModelId) -> ModelSpec {
    match id {
        ModelId::Yamnet => ModelSpec {
            name: "YAMNet Audio Classifier",
            role_es: "Detecta música y canto frente a charla/silencio",
            role_en: "Detects music & singing vs speech/silence",
            size_label: "16 MB",
            files: YAMNET_FILES,
        },
        ModelId::SileroVad => ModelSpec {
            name: "Silero VAD v5",
            role_es: "Refina bordes exactos de voz y pausas",
            role_en: "Refines exact voice & pause boundaries",
            size_label: "2 MB",
            files: SILERO_FILES,
        },
        ModelId::WhisperBase => ModelSpec {
            name: "Whisper Base (Vulkan/CPU)",
            role_es: "Transcripción rápida multi-idioma (ligero)",
            role_en: "Fast lightweight multilingual ASR",
            size_label: "148 MB",
            files: WHISPER_BASE_FILES,
        },
        ModelId::WhisperSmall => ModelSpec {
            name: "Whisper Small q5 (Vulkan/CPU)",
            role_es: "Balanceado JA / KO / EN / ES (recomendado)",
            role_en: "Balanced JA / KO / EN / ES (recommended)",
            size_label: "190 MB",
            files: WHISPER_SMALL_FILES,
        },
        ModelId::WhisperLargeV3Turbo => ModelSpec {
            name: "Whisper Large-v3-Turbo q5 (Vulkan/CPU)",
            role_es: "Máxima precisión en canto JA / KO / EN / ES",
            role_en: "Highest accuracy for JA / KO / EN / ES singing",
            size_label: "574 MB",
            files: WHISPER_TURBO_FILES,
        },
        ModelId::KimVocal2 => ModelSpec {
            name: "Kim Vocal 2 (MDX-Net)",
            role_es: "Opcional: separa la voz del karaoke ruidoso",
            role_en: "Optional: isolates singing vocals from loud BGM",
            size_label: "67 MB",
            files: KIM_VOCAL_FILES,
        },
    }
}

/// Base directory where Utakiri stores downloaded ONNX models (`$XDG_DATA_HOME/utakiri/models`).
pub fn models_root_dir() -> PathBuf {
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("utakiri")
        .join("models")
}

/// Directory containing a specific model's files.
pub fn model_dir(id: ModelId) -> PathBuf {
    models_root_dir().join(id.dir_name())
}

/// Check whether all files of `id` are present and non-empty locally.
pub fn is_model_installed(id: ModelId) -> bool {
    let dir = model_dir(id);
    model_spec(id).files.iter().all(|f| {
        let p = dir.join(f.file_name);
        fs::metadata(&p).map(|m| m.len() > 128).unwrap_or(false)
    })
}

/// Delete a downloaded model directory from disk.
pub fn remove_model(id: ModelId) -> Result<(), String> {
    let dir = model_dir(id);
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| format!("Failed to remove {}: {e}", dir.display()))?;
    }
    Ok(())
}

/// Progress update emitted during model downloads.
#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub file_name: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

/// Download all files for `id` into `$XDG_DATA_HOME/utakiri/models/<dir>`.
pub fn download_model<F>(
    id: ModelId,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(DownloadProgress),
{
    let spec = model_spec(id);
    let dir = model_dir(id);
    fs::create_dir_all(&dir).map_err(|e| format!("Cannot create {}: {e}", dir.display()))?;

    let total_expected: u64 = spec.files.iter().map(|f| f.approx_bytes).sum();
    let mut completed_prefix: u64 = 0;

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(1800)))
        .build()
        .into();

    for file_spec in spec.files {
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".to_string());
        }

        let target = dir.join(file_spec.file_name);
        if fs::metadata(&target).map(|m| m.len() > 128).unwrap_or(false) {
            completed_prefix += file_spec.approx_bytes;
            on_progress(DownloadProgress {
                file_name: file_spec.file_name.to_string(),
                downloaded_bytes: completed_prefix,
                total_bytes: total_expected.max(completed_prefix),
            });
            continue;
        }

        let part = dir.join(format!("{}.part", file_spec.file_name));
        let resp = agent
            .get(file_spec.url)
            .header("User-Agent", "Utakiri/0.1 (Malabi)")
            .call()
            .map_err(|e| format!("HTTP request failed for {}: {e}", file_spec.file_name))?;

        let content_len = resp
            .headers()
            .get("Content-Length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(file_spec.approx_bytes);

        let mut reader = resp.into_body().into_reader();
        let mut out = File::create(&part)
            .map_err(|e| format!("Cannot write {}: {e}", part.display()))?;

        let mut buf = [0u8; 64 * 1024];
        let mut file_bytes: u64 = 0;

        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = fs::remove_file(&part);
                return Err("Download cancelled".to_string());
            }
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("Stream read error on {}: {e}", file_spec.file_name))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("Disk write error: {e}"))?;
            file_bytes += n as u64;

            on_progress(DownloadProgress {
                file_name: file_spec.file_name.to_string(),
                downloaded_bytes: completed_prefix + file_bytes,
                total_bytes: (completed_prefix + content_len).max(total_expected),
            });
        }

        out.flush().map_err(|e| format!("Flush error: {e}"))?;
        drop(out);
        fs::rename(&part, &target)
            .map_err(|e| format!("Failed finalizing {}: {e}", target.display()))?;

        completed_prefix += file_bytes.max(file_spec.approx_bytes);
    }

    Ok(())
}

/// Config persistence paths.
pub fn settings_path() -> PathBuf {
    dirs::config_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("utakiri")
        .join("settings.json")
}

pub fn load_settings() -> AppSettings {
    let path = settings_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_settings(settings: &AppSettings) {
    let path = settings_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(settings) {
        let _ = fs::write(&path, json);
    }
}

/// Path to local repertoire cache (`$XDG_DATA_HOME/utakiri/repertoire.json`).
pub fn repertoire_path() -> PathBuf {
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("utakiri")
        .join("repertoire.json")
}

pub fn app_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("utakiri")
}

pub fn ensure_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))
}
