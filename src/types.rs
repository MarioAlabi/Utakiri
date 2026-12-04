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

/// Normalized crop rectangle (`0.0..=1.0`) applied after video rotation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoCrop {
    pub enabled: bool,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Default for VideoCrop {
    fn default() -> Self {
        Self {
            enabled: false,
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
        }
    }
}

impl VideoCrop {
    /// Ensure normalized coordinates remain a valid non-empty rectangle inside `[0, 1]`.
    pub fn clamp_valid(&mut self) {
        const MIN_DIM: f32 = 0.05;
        self.x = self.x.clamp(0.0, 1.0 - MIN_DIM);
        self.y = self.y.clamp(0.0, 1.0 - MIN_DIM);
        self.w = self.w.clamp(MIN_DIM, 1.0 - self.x);
        self.h = self.h.clamp(MIN_DIM, 1.0 - self.y);
    }

    pub fn is_full_frame(&self) -> bool {
        !self.enabled
            || (self.x <= 0.001 && self.y <= 0.001 && self.w >= 0.998 && self.h >= 0.998)
    }

    /// Convert normalized crop into even pixel `(w, h, x, y)` for FFmpeg's `crop=` filter.
    pub fn to_ffmpeg_pixels(&self, frame_w: u32, frame_h: u32) -> Option<(u32, u32, u32, u32)> {
        if self.is_full_frame() || frame_w < 16 || frame_h < 16 {
            return None;
        }
        let mut c = *self;
        c.clamp_valid();
        let px_x = ((c.x * frame_w as f32).round() as u32 & !1).min(frame_w.saturating_sub(16));
        let px_y = ((c.y * frame_h as f32).round() as u32 & !1).min(frame_h.saturating_sub(16));
        let max_w = (frame_w - px_x) & !1;
        let max_h = (frame_h - px_y) & !1;
        let px_w = ((c.w * frame_w as f32).round() as u32 & !1).clamp(16, max_w.max(16));
        let px_h = ((c.h * frame_h as f32).round() as u32 & !1).clamp(16, max_h.max(16));
        if px_x == 0 && px_y == 0 && px_w >= frame_w.saturating_sub(2) && px_h >= frame_h.saturating_sub(2) {
            return None;
        }
        Some((px_w, px_h, px_x, px_y))
    }
}

/// Platform export presets that configure encoding, resolution, and file-size targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExportPreset {
    #[default]
    Original,
    YouTube,
    TikTok,
    DiscordFree,
    DiscordNitro,
    WhatsApp,
    Custom,
}

impl ExportPreset {
    pub const ALL: [Self; 7] = [
        Self::Original,
        Self::YouTube,
        Self::TikTok,
        Self::DiscordFree,
        Self::DiscordNitro,
        Self::WhatsApp,
        Self::Custom,
    ];

    pub fn label(self, lang: UiLang) -> &'static str {
        match (self, lang) {
            (Self::Original, UiLang::Es) => "Original",
            (Self::Original, UiLang::En) => "Original",
            (Self::YouTube, _) => "YouTube",
            (Self::TikTok, _) => "TikTok 9:16",
            (Self::DiscordFree, _) => "Discord Free (20 MB)",
            (Self::DiscordNitro, _) => "Discord Nitro",
            (Self::WhatsApp, _) => "WhatsApp (64 MB)",
            (Self::Custom, UiLang::Es) => "Personalizado",
            (Self::Custom, UiLang::En) => "Custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExportResolution {
    #[default]
    Original,
    P1080,
    P720,
    P480,
    Vertical1080x1920,
}

impl ExportResolution {
    pub const ALL: [Self; 5] = [
        Self::Original,
        Self::P1080,
        Self::P720,
        Self::P480,
        Self::Vertical1080x1920,
    ];

    pub fn label(self, lang: UiLang) -> &'static str {
        match (self, lang) {
            (Self::Original, UiLang::Es) => "Original",
            (Self::Original, UiLang::En) => "Original",
            (Self::P1080, _) => "1080p max",
            (Self::P720, _) => "720p max",
            (Self::P480, _) => "480p max",
            (Self::Vertical1080x1920, _) => "1080×1920 (9:16)",
        }
    }

    pub fn max_height(self) -> Option<u32> {
        match self {
            Self::Original | Self::Vertical1080x1920 => None,
            Self::P1080 => Some(1080),
            Self::P720 => Some(720),
            Self::P480 => Some(480),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TargetFps {
    #[default]
    Original,
    Fps30,
    Fps60,
}

impl TargetFps {
    pub const ALL: [Self; 3] = [Self::Original, Self::Fps30, Self::Fps60];

    pub fn label(self, lang: UiLang) -> &'static str {
        match (self, lang) {
            (Self::Original, UiLang::Es) => "Original",
            (Self::Original, UiLang::En) => "Original",
            (Self::Fps30, _) => "30 fps",
            (Self::Fps60, _) => "60 fps",
        }
    }

    pub fn fps_value(self) -> Option<u32> {
        match self {
            Self::Original => None,
            Self::Fps30 => Some(30),
            Self::Fps60 => Some(60),
        }
    }
}

/// Bitrate and resolution plan for fitting a clip into a target MB budget.
#[derive(Debug, Clone, Copy)]
pub struct TargetSizePlan {
    pub video_kbps: u32,
    pub audio_kbps: u16,
    pub auto_max_height: Option<u32>,
    pub estimated_mb: f64,
    pub low_quality_warning: bool,
}

pub fn compute_target_size_plan(
    duration_secs: f64,
    target_mb: u32,
    requested_audio_kbps: u16,
) -> TargetSizePlan {
    let dur = duration_secs.max(1.0);
    // Reserve 5% headroom for MP4 container overhead & metadata atoms.
    let target_bits = (target_mb.max(1) as f64) * 1024.0 * 1024.0 * 8.0 * 0.95;
    let total_kbps = target_bits / dur / 1000.0;

    let audio_kbps = if total_kbps < 260.0 {
        64
    } else if total_kbps < 550.0 {
        requested_audio_kbps.min(96)
    } else if total_kbps < 900.0 {
        requested_audio_kbps.min(128)
    } else {
        requested_audio_kbps.clamp(96, 320)
    };

    let video_kbps = (total_kbps - audio_kbps as f64).round().clamp(120.0, 50_000.0) as u32;
    let auto_max_height = if video_kbps < 350 {
        Some(360)
    } else if video_kbps < 750 {
        Some(480)
    } else if video_kbps < 1800 {
        Some(720)
    } else {
        None
    };

    let estimated_mb = ((video_kbps as f64 + audio_kbps as f64) * 1000.0 * dur)
        / 8.0
        / (1024.0 * 1024.0)
        / 0.95;

    TargetSizePlan {
        video_kbps,
        audio_kbps,
        auto_max_height,
        estimated_mb,
        low_quality_warning: video_kbps < 350,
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
    /// Platform preset (Original, YouTube, TikTok, Discord Free, Discord Nitro, WhatsApp, Custom).
    pub preset: ExportPreset,
    /// Optional interactive crop rectangle applied globally during export.
    pub video_crop: VideoCrop,
    /// Optional target file size ceiling in MB (uses 2-pass encoding to fit each exported video).
    pub target_size_mb: Option<u32>,
    /// Maximum output height or vertical 9:16 framing.
    pub max_resolution: ExportResolution,
    /// Optional constant frame rate target.
    pub target_fps: TargetFps,
    /// H.264 CRF quality (14..=30) when not targeting a fixed MB limit.
    pub crf: u8,
    /// Target AAC bitrate in kbps when encoding video clips.
    pub audio_bitrate_kbps: u16,
    /// Apply EBU R128 loudness normalization (`-14 LUFS`) to exported audio.
    pub normalize_audio: bool,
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
            preset: ExportPreset::Original,
            video_crop: VideoCrop::default(),
            target_size_mb: None,
            max_resolution: ExportResolution::Original,
            target_fps: TargetFps::Original,
            crf: 18,
            audio_bitrate_kbps: 192,
            normalize_audio: false,
        }
    }
}

impl ExportConfig {
    /// Apply recommended defaults for a target platform while keeping user customization open.
    pub fn apply_preset(&mut self, preset: ExportPreset) {
        self.preset = preset;
        match preset {
            ExportPreset::Original => {
                self.target_size_mb = None;
                self.max_resolution = ExportResolution::Original;
                self.target_fps = TargetFps::Original;
                self.crf = 18;
                self.audio_bitrate_kbps = 192;
                self.normalize_audio = false;
                self.fast_stream_copy = true;
            }
            ExportPreset::YouTube => {
                self.target_size_mb = None;
                self.max_resolution = ExportResolution::Original;
                self.target_fps = TargetFps::Original;
                self.crf = 18;
                self.audio_bitrate_kbps = 320;
                self.normalize_audio = false;
                self.fast_stream_copy = false;
            }
            ExportPreset::TikTok => {
                self.target_size_mb = None;
                self.max_resolution = ExportResolution::Vertical1080x1920;
                self.target_fps = TargetFps::Fps60;
                self.crf = 18;
                self.audio_bitrate_kbps = 192;
                self.normalize_audio = true;
                self.fast_stream_copy = false;
            }
            ExportPreset::DiscordFree => {
                self.target_size_mb = Some(20);
                self.max_resolution = ExportResolution::P1080;
                self.target_fps = TargetFps::Fps30;
                self.crf = 22;
                self.audio_bitrate_kbps = 128;
                self.normalize_audio = false;
                self.fast_stream_copy = false;
            }
            ExportPreset::DiscordNitro => {
                self.target_size_mb = Some(500);
                self.max_resolution = ExportResolution::P1080;
                self.target_fps = TargetFps::Original;
                self.crf = 19;
                self.audio_bitrate_kbps = 192;
                self.normalize_audio = false;
                self.fast_stream_copy = false;
            }
            ExportPreset::WhatsApp => {
                self.target_size_mb = Some(64);
                self.max_resolution = ExportResolution::P720;
                self.target_fps = TargetFps::Fps30;
                self.crf = 23;
                self.audio_bitrate_kbps = 128;
                self.normalize_audio = false;
                self.fast_stream_copy = false;
            }
            ExportPreset::Custom => {
                self.fast_stream_copy = false;
            }
        }
    }

    /// True if any visual/audio transform or size target requires re-encoding instead of `-c copy`.
    pub fn requires_reencode(&self) -> bool {
        self.video_rotation != VideoRotation::Deg0
            || !self.video_crop.is_full_frame()
            || self.target_size_mb.is_some()
            || self.max_resolution != ExportResolution::Original
            || self.target_fps != TargetFps::Original
            || self.normalize_audio
            || !self.fast_stream_copy
    }
}

/// Performance preset profiles controlling CPU/GPU parallelism and memory safety margins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PerformanceProfile {
    Conservative,
    #[default]
    Balanced,
    Turbo,
    Custom,
}

impl PerformanceProfile {
    pub const ALL: [Self; 4] = [
        Self::Conservative,
        Self::Balanced,
        Self::Turbo,
        Self::Custom,
    ];

    pub fn label(self, lang: UiLang) -> &'static str {
        match (self, lang) {
            (Self::Conservative, UiLang::Es) => "Ligero (Ahorro)",
            (Self::Conservative, UiLang::En) => "Light (Power-save)",
            (Self::Balanced, UiLang::Es) => "Balanceado (Recomendado)",
            (Self::Balanced, UiLang::En) => "Balanced (Recommended)",
            (Self::Turbo, UiLang::Es) => "Turbo (Máximo hardware)",
            (Self::Turbo, UiLang::En) => "Turbo (Max hardware)",
            (Self::Custom, UiLang::Es) => "Personalizado",
            (Self::Custom, UiLang::En) => "Custom",
        }
    }
}

/// Persistent performance & concurrency limits with RAM/VRAM safety reserves.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PerformanceConfig {
    pub profile: PerformanceProfile,
    /// CPU worker threads for `ffmpeg` decode + STFT preprocessing in Stage 2.
    pub cpu_prep_threads: usize,
    /// Concurrent Whisper GPU instances (automatically clamped by available VRAM).
    pub whisper_workers: usize,
    /// Concurrent Kim Vocal 2 ONNX sessions (1-2 on GPU, or more if offloaded to CPU).
    pub kim_sessions: usize,
    /// Run Kim Vocal 2 on GPU (`WebGPU/Vulkan`); disable to offload Kim to multi-thread CPU.
    pub kim_on_gpu: bool,
    /// Concurrent online lyric lookup workers (LRCLIB / Genius / SearXNG).
    pub web_workers: usize,
    /// Concurrent `ffmpeg` processes during batch clip/audio export.
    pub export_workers: usize,
    /// Minimum VRAM (GB) kept free for desktop/games/compositor before clamping workers.
    pub min_free_vram_gb: f32,
    /// Minimum system RAM (GB) kept free before clamping CPU/export workers.
    pub min_free_ram_gb: f32,
    /// Optional explicit Vulkan device ID (`None` = first physical GPU).
    pub vulkan_device_id: Option<i32>,
    /// Cache the source audio track locally (`~/.cache/utakiri/audio_src.mka`, `-c:a copy`) so Stage 2 Kim Vocal 2 never re-reads NAS/slow storage.
    pub cache_audio_locally: bool,
}

impl Default for PerformanceConfig {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let mut cfg = Self {
            profile: PerformanceProfile::Balanced,
            cpu_prep_threads: (cpus / 2).clamp(2, 6),
            whisper_workers: 1,
            kim_sessions: 1,
            kim_on_gpu: true,
            web_workers: 3,
            export_workers: (cpus / 4).clamp(2, 4),
            min_free_vram_gb: 1.5,
            min_free_ram_gb: 2.0,
            vulkan_device_id: None,
            cache_audio_locally: true,
        };
        cfg.apply_profile(PerformanceProfile::Balanced, cpus);
        cfg
    }
}

impl PerformanceConfig {
    pub fn apply_profile(&mut self, profile: PerformanceProfile, cpu_threads: usize) {
        self.profile = profile;
        let cpus = cpu_threads.max(1);
        match profile {
            PerformanceProfile::Conservative => {
                self.cpu_prep_threads = (cpus / 4).clamp(1, 2);
                self.whisper_workers = 1;
                self.kim_sessions = 1;
                self.kim_on_gpu = true;
                self.web_workers = 2;
                self.export_workers = 1;
                self.min_free_vram_gb = 2.0;
                self.min_free_ram_gb = 3.0;
            }
            PerformanceProfile::Balanced => {
                self.cpu_prep_threads = (cpus / 2).clamp(2, 6);
                self.whisper_workers = 1;
                self.kim_sessions = 1;
                self.kim_on_gpu = true;
                self.web_workers = 3;
                self.export_workers = (cpus / 4).clamp(2, 4);
                self.min_free_vram_gb = 1.5;
                self.min_free_ram_gb = 2.0;
            }
            PerformanceProfile::Turbo => {
                self.cpu_prep_threads = (cpus / 2).clamp(3, 8);
                self.whisper_workers = 2;
                self.kim_sessions = 1;
                self.kim_on_gpu = true;
                self.web_workers = 4;
                self.export_workers = (cpus / 2).clamp(2, 6);
                self.min_free_vram_gb = 1.0;
                self.min_free_ram_gb = 1.5;
            }
            PerformanceProfile::Custom => {}
        }
    }
}

#[derive(Debug, Clone)]
pub struct VulkanGpuInfo {
    pub id: i32,
    pub name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
}

#[derive(Debug, Clone)]
pub struct HardwareProbe {
    pub cpu_threads: usize,
    pub total_ram_mb: Option<u64>,
    pub avail_ram_mb: Option<u64>,
    pub gpus: Vec<VulkanGpuInfo>,
}

impl HardwareProbe {
    pub fn selected_gpu(&self, preferred_id: Option<i32>) -> Option<&VulkanGpuInfo> {
        if let Some(id) = preferred_id
            && let Some(found) = self.gpus.iter().find(|g| g.id == id)
        {
            return Some(found);
        }
        self.gpus.first()
    }
}

/// Probe CPU cores, available OS RAM, and physical Vulkan GPUs.
pub fn probe_hardware() -> HardwareProbe {
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let (total_ram_mb, avail_ram_mb) = read_system_ram_mb();
    let gpus = whisper_rs::vulkan::list_devices()
        .into_iter()
        .filter(|d| !d.name.to_lowercase().contains("llvmpipe"))
        .map(|d| VulkanGpuInfo {
            id: d.id,
            name: d.name,
            total_vram_mb: (d.vram.total / (1024 * 1024)) as u64,
            free_vram_mb: (d.vram.free / (1024 * 1024)) as u64,
        })
        .collect();
    HardwareProbe {
        cpu_threads,
        total_ram_mb,
        avail_ram_mb,
        gpus,
    }
}

fn read_system_ram_mb() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kb = None;
            let mut avail_kb = None;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kb = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kb = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
                }
            }
            return (total_kb.map(|k| k / 1024), avail_kb.map(|k| k / 1024));
        }
    }
    (None, None)
}

#[derive(Debug, Clone)]
pub struct ResolvedConcurrency {
    pub cpu_prep_threads: usize,
    pub whisper_workers: usize,
    pub kim_sessions: usize,
    pub kim_on_gpu: bool,
    pub web_workers: usize,
    pub export_workers: usize,
    pub est_vram_mb: u64,
    pub est_ram_mb: u64,
    pub vram_budget_mb: Option<u64>,
    pub ram_budget_mb: Option<u64>,
    pub clamped_by_vram: bool,
    pub clamped_by_ram: bool,
}

pub fn whisper_vram_estimate_mb(model: ModelId) -> u64 {
    match model {
        ModelId::WhisperBase => 450,
        ModelId::WhisperSmall => 650,
        ModelId::WhisperLargeV3Turbo => 1850,
        _ => 650,
    }
}

/// Clamp requested worker counts against available VRAM and RAM reserves so OOM crashes cannot occur.
pub fn resolve_concurrency(
    perf: &PerformanceConfig,
    hw: &HardwareProbe,
    whisper_model: ModelId,
    use_kim: bool,
) -> ResolvedConcurrency {
    let max_cpu = hw.cpu_threads.max(1);
    let mut cpu_prep = perf.cpu_prep_threads.clamp(1, max_cpu);
    let mut whisper = perf.whisper_workers.clamp(1, 4);
    let mut kim = if use_kim {
        if perf.kim_on_gpu {
            perf.kim_sessions.clamp(1, 2)
        } else {
            perf.kim_sessions.clamp(1, max_cpu)
        }
    } else {
        0
    };
    let web = perf.web_workers.clamp(1, 6);
    let mut export = perf.export_workers.clamp(1, max_cpu.min(8));
    let mut kim_on_gpu = perf.kim_on_gpu;

    let vram_per_whisper = whisper_vram_estimate_mb(whisper_model);
    let vram_per_kim_gpu = 450_u64;
    let ram_per_prep = 200_u64;
    let ram_per_kim_cpu = 350_u64;
    let ram_per_export = 450_u64;

    let mut clamped_by_vram = false;
    let mut clamped_by_ram = false;

    let vram_budget_mb = hw.selected_gpu(perf.vulkan_device_id).map(|g| {
        let reserve_mb = (perf.min_free_vram_gb.max(0.25) * 1024.0) as u64;
        g.free_vram_mb.saturating_sub(reserve_mb)
    });

    if let Some(budget) = vram_budget_mb {
        let kim_gpu_need = if use_kim && kim_on_gpu {
            kim as u64 * vram_per_kim_gpu
        } else {
            0
        };
        if whisper as u64 * vram_per_whisper + kim_gpu_need > budget {
            clamped_by_vram = true;
            // Prioritize fitting at least 1 Whisper + Kim; reduce Whisper workers first, then Kim sessions
            while whisper > 1 && whisper as u64 * vram_per_whisper + kim_gpu_need > budget {
                whisper -= 1;
            }
            while kim > 1
                && use_kim
                && kim_on_gpu
                && whisper as u64 * vram_per_whisper + kim as u64 * vram_per_kim_gpu > budget
            {
                kim -= 1;
            }
            if use_kim
                && kim_on_gpu
                && whisper as u64 * vram_per_whisper + kim as u64 * vram_per_kim_gpu > budget
            {
                // Still tight on VRAM: offload Kim Vocal 2 to CPU rather than crashing Vulkan
                kim_on_gpu = false;
            }
        }
    }

    let ram_budget_mb = hw.avail_ram_mb.map(|avail| {
        let reserve_mb = (perf.min_free_ram_gb.max(0.5) * 1024.0) as u64;
        avail.saturating_sub(reserve_mb)
    });

    if let Some(budget) = ram_budget_mb {
        let calc_ram = |cp: usize, k: usize, k_gpu: bool| -> u64 {
            let k_ram = if use_kim && !k_gpu {
                k as u64 * ram_per_kim_cpu
            } else {
                0
            };
            cp as u64 * ram_per_prep + k_ram + 600
        };
        if calc_ram(cpu_prep, kim, kim_on_gpu) > budget {
            clamped_by_ram = true;
            while cpu_prep > 1 && calc_ram(cpu_prep, kim, kim_on_gpu) > budget {
                cpu_prep -= 1;
            }
            while kim > 1 && !kim_on_gpu && calc_ram(cpu_prep, kim, kim_on_gpu) > budget {
                kim -= 1;
            }
        }
        while export > 1 && (export as u64 * ram_per_export + 400) > budget {
            clamped_by_ram = true;
            export -= 1;
        }
    }

    let est_vram_mb = whisper as u64 * vram_per_whisper
        + if use_kim && kim_on_gpu {
            kim as u64 * vram_per_kim_gpu
        } else {
            0
        };
    let est_ram_mb = cpu_prep as u64 * ram_per_prep
        + if use_kim && !kim_on_gpu {
            kim as u64 * ram_per_kim_cpu
        } else {
            0
        }
        + 600;

    ResolvedConcurrency {
        cpu_prep_threads: cpu_prep,
        whisper_workers: whisper,
        kim_sessions: kim,
        kim_on_gpu,
        web_workers: web,
        export_workers: export,
        est_vram_mb,
        est_ram_mb,
        vram_budget_mb,
        ram_budget_mb,
        clamped_by_vram,
        clamped_by_ram,
    }
}

/// Persistent application settings saved in `$XDG_CONFIG_HOME/utakiri/settings.json`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppSettings {
    pub ui_lang: UiLang,
    pub detection: DetectionConfig,
    pub export: ExportConfig,
    pub performance: PerformanceConfig,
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

    #[test]
    fn crop_and_target_size_plan_compute_even_pixels_and_safe_budget() {
        let mut crop = VideoCrop {
            enabled: true,
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 0.94,
        };
        crop.clamp_valid();
        let (w, h, x, y) = crop.to_ffmpeg_pixels(1920, 1080).expect("crop pixels");
        assert_eq!(x, 0);
        assert_eq!(y, 0);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
        assert!(h < 1080 && h >= 1000);

        let plan = compute_target_size_plan(240.0, 20, 128);
        assert!(plan.estimated_mb <= 20.1);
        assert!(plan.video_kbps >= 400);
        assert_eq!(plan.auto_max_height, Some(480));
    }

    #[test]
    fn concurrency_planner_clamps_workers_within_vram_and_ram_budget() {
        let hw = HardwareProbe {
            cpu_threads: 16,
            total_ram_mb: Some(16_384),
            avail_ram_mb: Some(4_000),
            gpus: vec![VulkanGpuInfo {
                id: 0,
                name: "Test GPU".into(),
                total_vram_mb: 8_192,
                free_vram_mb: 3_500,
            }],
        };
        let perf = PerformanceConfig {
            profile: PerformanceProfile::Custom,
            cpu_prep_threads: 12,
            whisper_workers: 4,
            kim_sessions: 2,
            kim_on_gpu: true,
            web_workers: 4,
            export_workers: 8,
            min_free_vram_gb: 1.5,
            min_free_ram_gb: 2.0,
            vulkan_device_id: None,
            cache_audio_locally: true,
        };
        // Free VRAM 3500 - 1536 reserve = ~1964 MB -> fits 1 Turbo (1850 MB), offloads Kim to CPU
        let res = resolve_concurrency(&perf, &hw, ModelId::WhisperLargeV3Turbo, true);
        assert_eq!(res.whisper_workers, 1);
        assert!(res.clamped_by_vram);
        assert!(!res.kim_on_gpu);
        // Free RAM 4000 - 2048 reserve = 1952 MB -> export_workers clamped <= 3
        assert!(res.clamped_by_ram);
        assert!(res.export_workers <= 3);
    }
}
