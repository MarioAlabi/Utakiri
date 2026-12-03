use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Supported UI languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum UiLang {
    #[default]
    Es,
    En,
}

/// Hint for Whisper transcription / song identification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SingingLanguageHint {
    #[default]
    Auto,
    Japanese,
    Korean,
    English,
    Spanish,
}

impl SingingLanguageHint {
    /// Whisper language token string, or `None` for automatic detection.
    pub fn whisper_code(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Japanese => Some("ja"),
            Self::Korean => Some("ko"),
            Self::English => Some("en"),
            Self::Spanish => Some("es"),
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Japanese => "JA",
            Self::Korean => "KO",
            Self::English => "EN",
            Self::Spanish => "ES",
        }
    }

    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::Japanese,
        Self::Korean,
        Self::English,
        Self::Spanish,
    ];
}

/// Downloadable AI model identifiers managed by Utakiri.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelId {
    Yamnet,
    SileroVad,
    WhisperBase,
    WhisperSmall,
    WhisperLargeV3Turbo,
    KimVocal2,
}

impl ModelId {
    pub const ALL: [Self; 6] = [
        Self::Yamnet,
        Self::SileroVad,
        Self::WhisperBase,
        Self::WhisperSmall,
        Self::WhisperLargeV3Turbo,
        Self::KimVocal2,
    ];

    pub const WHISPER_TIERS: [Self; 3] = [
        Self::WhisperBase,
        Self::WhisperSmall,
        Self::WhisperLargeV3Turbo,
    ];

    pub fn dir_name(self) -> &'static str {
        match self {
            Self::Yamnet => "yamnet",
            Self::SileroVad => "silero-vad",
            Self::WhisperBase => "whisper-base-ggml",
            Self::WhisperSmall => "whisper-small-ggml",
            Self::WhisperLargeV3Turbo => "whisper-large-v3-turbo-ggml",
            Self::KimVocal2 => "kim-vocal-2",
        }
    }
}

/// Basic metadata about the loaded stream VOD / media file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub duration_secs: f64,
    pub has_video: bool,
    pub video_codec: Option<String>,
    pub audio_codec: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
}

/// Candidate track returned by lyrics/repertoire identification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackCandidate {
    pub title: String,
    pub artist: String,
    pub album: Option<String>,
    pub score: f32,
    pub source: String,
    pub snippet: String,
}

/// Confidence level for a detected song segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum IdStatus {
    #[default]
    Unidentified,
    Identifying,
    Matched,
    LowConfidence,
    Manual,
}

/// A single song segment detected or manually placed on the VOD timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SongSegment {
    pub id: u64,
    pub start_secs: f64,
    pub end_secs: f64,
    pub enabled: bool,
    pub title: String,
    pub artist: String,
    pub detected_lang: String,
    pub music_confidence: f32,
    pub id_confidence: f32,
    pub id_status: IdStatus,
    pub transcript: String,
    pub candidates: Vec<TrackCandidate>,
}

impl SongSegment {
    pub fn duration_secs(&self) -> f64 {
        (self.end_secs - self.start_secs).max(0.0)
    }
}

/// Web search backend used for AI-assisted rescue and multi-language lyric fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WebSearchProvider {
    #[default]
    Builtin,
    Searxng,
    Brave,
    Serper,
}

impl WebSearchProvider {
    pub const ALL: [Self; 4] = [Self::Builtin, Self::Searxng, Self::Brave, Self::Serper];

    pub fn label(self, lang: UiLang) -> &'static str {
        match (self, lang) {
            (Self::Builtin, UiLang::Es) => "Integrado (Yahoo JP + YouTube)",
            (Self::Builtin, UiLang::En) => "Built-in (Yahoo JP + YouTube)",
            (Self::Searxng, _) => "SearXNG (JSON)",
            (Self::Brave, _) => "Brave Search API",
            (Self::Serper, _) => "Serper.dev (Google API)",
        }
    }
}

/// Parameters controlling singing-vs-speech segmentation & song identification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectionConfig {
    /// Automatically run Whisper + online song identification right after detection.
    pub auto_identify: bool,
    /// Minimum music/singing probability threshold [0.0..1.0].
    pub music_threshold: f32,
    /// Minimum duration (seconds) to keep a segment as a song.
    pub min_song_secs: f64,
    /// Maximum gap (seconds) between singing windows to merge into one song.
    pub max_gap_secs: f64,
    /// Padding added around segment edges (seconds).
    pub edge_padding_secs: f64,
    /// Allow Kim Vocal 2 vocal isolation (used on Pass 2 in Fast-Pass mode, or upfront when `fast_pass == false`).
    pub isolate_vocals: bool,
    /// Fast-Pass two-stage pipeline: run Whisper GPU directly first; run Kim Vocal 2 + 2nd window only on unresolved segments.
    pub fast_pass: bool,
    /// Which Whisper model tier to use for lyrics transcription.
    pub whisper_model: ModelId,
    /// Language hint for Whisper (Auto supports JA/KO/EN/ES switching).
    pub language_hint: SingingLanguageHint,
    /// Offset into the song (seconds) where the 30s identification window begins.
    pub lyric_probe_offset_secs: f64,
    /// Whether to query LRCLIB + Genius + web sources online for lyric matching.
    pub use_lrclib: bool,
    /// Whether to use Ollama (local or LAN host) + Web rescue as fallback/refiner.
    pub use_ollama: bool,
    /// Base URL for Ollama server (default `http://127.0.0.1:11434`).
    pub ollama_url: String,
    /// Ollama model name if enabled.
    pub ollama_model: String,
    /// Search engine backend used for AI web rescue & cross-language lyrics lookup.
    pub web_search_provider: WebSearchProvider,
    /// SearXNG base URL (e.g. `http://192.168.110.200:8888`).
    pub searxng_url: String,
    /// Final fallback: call Gemini with Google Search Grounding (and optional short audio clip) if still < 50%.
    pub use_gemini: bool,
    /// Gemini model id (default `gemini-2.5-flash`).
    pub gemini_model: String,
    /// Send a short ~18s WAV clip to Gemini when Whisper produced too little text (< 14 chars).
    pub gemini_send_audio: bool,
    /// Translate / annotate Japanese & Korean song titles into UI language (ES/EN).
    pub translate_titles: bool,
}

impl Default for DetectionConfig {
    fn default() -> Self {
        Self {
            auto_identify: false,
            music_threshold: 0.35,
            min_song_secs: 45.0,
            max_gap_secs: 14.0,
            edge_padding_secs: 1.5,
            isolate_vocals: true,
            fast_pass: true,
            whisper_model: ModelId::WhisperSmall,
            language_hint: SingingLanguageHint::Auto,
            lyric_probe_offset_secs: 20.0,
            use_lrclib: true,
            use_ollama: false,
            ollama_url: "http://127.0.0.1:11434".to_string(),
            ollama_model: "qwen3.5:9b".to_string(),
            web_search_provider: WebSearchProvider::Builtin,
            searxng_url: String::new(),
            use_gemini: false,
            gemini_model: "gemini-2.5-flash".to_string(),
            gemini_send_audio: true,
            translate_titles: true,
        }
    }
}

/// Simple preset naming styles for exported songs and chapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum NamingStyle {
    /// `Title - Original Artist`
    #[default]
    TitleArtist,
    /// `Title - Cover de Streamer`
    TitleCoverBy,
    /// `Title (Original Artist) - Cover de Streamer`
    TitleArtistCoverBy,
    /// `Title` only
    TitleOnly,
}

/// Video orientation / clockwise rotation applied to live preview & exported video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VideoRotation {
    #[default]
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl VideoRotation {
    pub const ALL: [Self; 4] = [Self::Deg0, Self::Deg90, Self::Deg180, Self::Deg270];

    pub fn next(self) -> Self {
        match self {
            Self::Deg0 => Self::Deg90,
            Self::Deg90 => Self::Deg180,
            Self::Deg180 => Self::Deg270,
            Self::Deg270 => Self::Deg0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Deg0 => "0°",
            Self::Deg90 => "90° ↻",
            Self::Deg180 => "180°",
            Self::Deg270 => "90° ↺",
        }
    }

    pub fn ffmpeg_filter(self) -> Option<&'static str> {
        match self {
            Self::Deg0 => None,
            Self::Deg90 => Some("transpose=1"),
            Self::Deg180 => Some("hflip,vflip"),
            Self::Deg270 => Some("transpose=2"),
        }
    }

    pub fn from_degrees(deg: i32) -> Result<Self, String> {
        match ((deg % 360) + 360) % 360 {
            0 => Ok(Self::Deg0),
            90 => Ok(Self::Deg90),
            180 => Ok(Self::Deg180),
            270 => Ok(Self::Deg270),
            _ => Err(format!("Invalid rotation '{deg}'. Valid: 0, 90, 180, 270")),
        }
    }
}

/// Output packaging mode for Utakiri exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExportMode {
    /// Individual video clips (.mp4 / .mkv) per song.
    #[default]
    IndividualVideoClips,
    /// Individual tagged audio tracks (.m4a / .flac / .mp3).
    IndividualAudioTracks,
    /// One continuous "Singing Cut" video with talking cut out + YouTube chapters.
    SingleSingingCutVideo,
    /// Only generate YouTube chapters text file for the original VOD.
    ChaptersOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AudioExportFormat {
    #[default]
    M4a,
    Flac,
    Mp3,
}

impl AudioExportFormat {
    pub fn ext(self) -> &'static str {
        match self {
            Self::M4a => "m4a",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::M4a => "AAC (.m4a)",
            Self::Flac => "FLAC (.flac)",
            Self::Mp3 => "MP3 (.mp3)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportConfig {
    pub mode: ExportMode,
    pub output_dir: PathBuf,
    pub audio_format: AudioExportFormat,
    /// Use `-c copy` (fast, keyframe-aligned) vs accurate H.264/AAC re-encode on clips.
    pub fast_stream_copy: bool,
    /// Include `00:00 Intro` if first song starts later.
    pub include_intro_chapter: bool,
    /// Also write `<name>_chapters.txt` next to exported media.
    pub also_write_chapters: bool,
    /// Optional streamer / singer name for cover labeling.
    pub streamer_name: String,
    /// Optional stream date (e.g. `2026-12-02`).
    pub stream_date: String,
    /// Optional custom filename for Single Singing Cut / chapters file.
    pub custom_bundle_name: String,
    /// How individual tracks and chapters are formatted.
    pub naming_style: NamingStyle,
    /// Optional pixel rotation for portrait/sideways TikTok/phone recordings.
    pub video_rotation: VideoRotation,
}

impl Default for ExportConfig {
    fn default() -> Self {
        let output_dir = dirs::video_dir()
            .or_else(dirs::home_dir)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Utakiri");
        Self {
            mode: ExportMode::IndividualVideoClips,
            output_dir,
            audio_format: AudioExportFormat::M4a,
            fast_stream_copy: true,
            include_intro_chapter: true,
            also_write_chapters: true,
            streamer_name: String::new(),
            stream_date: String::new(),
            custom_bundle_name: String::new(),
            naming_style: NamingStyle::TitleArtist,
            video_rotation: VideoRotation::Deg0,
        }
    }
}

/// Persistent application settings saved in `$XDG_CONFIG_HOME/utakiri/settings.json`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AppSettings {
    pub ui_lang: UiLang,
    pub detection: DetectionConfig,
    pub export: ExportConfig,
}

/// Format seconds as `MM:SS` or `HH:MM:SS` for YouTube chapters and UI labels.
pub fn format_timestamp(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

/// Format seconds with tenths (`MM:SS.d`) for precise timeline inspection.
pub fn format_timestamp_precise(secs: f64) -> String {
    let clamped = secs.max(0.0);
    let total = clamped.floor() as u64;
    let tenths = ((clamped - total as f64) * 10.0).floor() as u64 % 10;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}.{tenths}")
    } else {
        format!("{m:02}:{s:02}.{tenths}")
    }
}

/// Parse `HH:MM:SS` or `MM:SS` (with optional `.d`) back into seconds.
pub fn parse_timestamp(raw: &str) -> Option<f64> {
    let parts: Vec<&str> = raw.trim().split(':').collect();
    match parts.as_slice() {
        [m, s] => {
            let mins: f64 = m.parse().ok()?;
            let secs: f64 = s.parse().ok()?;
            Some(mins * 60.0 + secs)
        }
        [h, m, s] => {
            let hrs: f64 = h.parse().ok()?;
            let mins: f64 = m.parse().ok()?;
            let secs: f64 = s.parse().ok()?;
            Some(hrs * 3600.0 + mins * 60.0 + secs)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_roundtrip() {
        assert_eq!(format_timestamp(0.0), "00:00");
        assert_eq!(format_timestamp(195.8), "03:15");
        assert_eq!(format_timestamp(3725.0), "01:02:05");
        assert_eq!(parse_timestamp("03:15"), Some(195.0));
        assert_eq!(parse_timestamp("01:02:05"), Some(3725.0));
    }

    #[test]
    fn detection_config_deserializes_v012_payloads_with_v013_defaults() {
        let legacy = r#"{
            "auto_identify": true,
            "music_threshold": 0.4,
            "min_song_secs": 45.0,
            "max_gap_secs": 14.0,
            "edge_padding_secs": 1.5,
            "isolate_vocals": false,
            "whisper_model": "WhisperSmall",
            "language_hint": "Auto",
            "lyric_probe_offset_secs": 20.0,
            "use_lrclib": true,
            "use_ollama": false,
            "ollama_model": "qwen2.5:14b",
            "translate_titles": true
        }"#;
        let cfg: DetectionConfig = serde_json::from_str(legacy).expect("legacy JSON should load");
        assert!(cfg.auto_identify);
        assert!(!cfg.isolate_vocals);
        assert!(cfg.fast_pass);
        assert_eq!(cfg.ollama_url, "http://127.0.0.1:11434");
        assert_eq!(cfg.ollama_model, "qwen2.5:14b");
        assert_eq!(cfg.web_search_provider, WebSearchProvider::Builtin);
        assert!(!cfg.use_gemini);
        assert_eq!(cfg.gemini_model, "gemini-2.5-flash");
        assert!(cfg.gemini_send_audio);
    }
}
