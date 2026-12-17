use crate::models::{app_cache_dir, ensure_dir};
use crate::types::{
    ExportConfig, ExportMode, ExportResolution, MediaInfo, NamingStyle, SongSegment, UiLang,
    compute_target_size_plan, format_timestamp,
};
use crate::video::rotated_source_dims;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Probe video/audio container streams and duration using `ffprobe`.
pub fn probe_media(path: &Path) -> Result<MediaInfo, String> {
    let output = bg_command("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("Cannot run ffprobe (is ffmpeg installed?): {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let val: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Invalid ffprobe JSON output: {e}"))?;

    let duration_secs = val["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);

    let mut has_video = false;
    let mut video_codec = None;
    let mut audio_codec = None;
    let mut width = None;
    let mut height = None;

    if let Some(streams) = val["streams"].as_array() {
        for s in streams {
            match s["codec_type"].as_str() {
                Some("video") if !has_video => {
                    // Ignore attached album cover streams
                    let is_cover = s["disposition"]["attached_pic"].as_i64() == Some(1);
                    if !is_cover {
                        has_video = true;
                        video_codec = s["codec_name"].as_str().map(str::to_string);
                        width = s["width"].as_u64().map(|v| v as u32);
                        height = s["height"].as_u64().map(|v| v as u32);
                    }
                }
                Some("audio") if audio_codec.is_none() => {
                    audio_codec = s["codec_name"].as_str().map(str::to_string);
                }
                _ => {}
            }
        }
    }

    if audio_codec.is_none() {
        return Err("No audio stream found in media file.".to_string());
    }

    Ok(MediaInfo {
        path: path.to_path_buf(),
        file_name: path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("stream")
            .to_string(),
        duration_secs,
        has_video,
        video_codec,
        audio_codec,
        width,
        height,
    })
}

fn media_cache_fingerprint(path: &Path) -> String {
    let len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    format!("{}|{len}", path.to_string_lossy())
}

fn compute_peaks_from_cache(
    cache_path: &Path,
    duration_secs: f64,
    target_buckets: usize,
) -> Result<Vec<(f32, f32)>, String> {
    let mut f = File::open(cache_path)
        .map_err(|e| format!("Cannot open audio cache {}: {e}", cache_path.display()))?;
    let est_samples = (duration_secs.max(1.0) * 16_000.0) as usize;
    let samples_per_bucket = (est_samples / target_buckets.max(1)).max(1);
    let mut peaks = Vec::with_capacity(target_buckets + 16);
    let mut cur_min = 0.0_f32;
    let mut cur_max = 0.0_f32;
    let mut cur_count = 0_usize;
    let mut buf = vec![0u8; 64 * 1024];

    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Failed reading cached audio peaks: {e}"))?;
        if n == 0 {
            break;
        }
        for b in buf[..n].chunks_exact(4) {
            let s = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            update_peak(&mut peaks, &mut cur_min, &mut cur_max, &mut cur_count, samples_per_bucket, s);
        }
    }
    if cur_count > 0 {
        peaks.push((cur_min, cur_max));
    }
    Ok(peaks)
}

/// Return the cached local `.mka` audio source path if it matches `media_path` and is non-empty.
pub fn cached_audio_source_for_media(media_path: &Path) -> Option<PathBuf> {
    let cache_dir = app_cache_dir();
    let meta_path = cache_dir.join("audio_cache.meta");
    let src_path = cache_dir.join("audio_src.mka");
    let meta = fs::read_to_string(&meta_path).ok()?;
    if meta.trim() != media_cache_fingerprint(media_path) {
        return None;
    }
    let len = fs::metadata(&src_path).ok()?.len();
    (len > 0).then_some(src_path)
}

/// Copy only the source audio track (`-c:a copy`) into local cache if missing for `media_path`.
pub fn ensure_cached_audio_source(media_path: &Path) -> Option<PathBuf> {
    if let Some(existing) = cached_audio_source_for_media(media_path) {
        return Some(existing);
    }
    let cache_dir = app_cache_dir();
    if ensure_dir(&cache_dir).is_err() {
        return None;
    }
    let src_path = cache_dir.join("audio_src.mka");
    let src_tmp = cache_dir.join("audio_src.mka.tmp");
    let meta_path = cache_dir.join("audio_cache.meta");
    let status = bg_command("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(media_path)
        .args(["-map", "0:a:0", "-vn", "-c:a", "copy", "-f", "matroska", "-y"])
        .arg(&src_tmp)
        .output()
        .ok()?;
    if !status.status.success() {
        let _ = fs::remove_file(&src_tmp);
        return None;
    }
    if fs::rename(&src_tmp, &src_path).is_err() {
        let _ = fs::remove_file(&src_tmp);
        return None;
    }
    let _ = fs::write(&meta_path, media_cache_fingerprint(media_path));
    Some(src_path)
}

/// Stream 16 kHz mono float32 PCM (and optionally `-c:a copy` source audio track) into local cache
/// while computing waveform peaks in one pass (keeps RAM flat and reuses valid cache hits).
pub fn extract_mono_16k_cached(
    path: &Path,
    duration_secs: f64,
    target_buckets: usize,
    cache_source_audio: bool,
) -> Result<(PathBuf, Vec<(f32, f32)>), String> {
    let cache_dir = app_cache_dir();
    ensure_dir(&cache_dir)?;
    let cache_path = cache_dir.join("audio_16k.f32");
    let src_path = cache_dir.join("audio_src.mka");
    let src_tmp = cache_dir.join("audio_src.mka.tmp");
    let meta_path = cache_dir.join("audio_cache.meta");
    let fp = media_cache_fingerprint(path);

    let meta_matches = fs::read_to_string(&meta_path)
        .map(|m| m.trim() == fp)
        .unwrap_or(false);
    let pcm_ok = fs::metadata(&cache_path).map(|m| m.len() > 0).unwrap_or(false);
    let src_ok = !cache_source_audio
        || fs::metadata(&src_path).map(|m| m.len() > 0).unwrap_or(false);
    if meta_matches && pcm_ok && src_ok {
        if let Ok(peaks) = compute_peaks_from_cache(&cache_path, duration_secs, target_buckets) {
            return Ok((cache_path, peaks));
        }
    }

    let mut cmd = bg_command("ffmpeg");
    cmd.args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]);
    if cache_source_audio {
        cmd.args(["-map", "0:a:0", "-vn", "-c:a", "copy", "-f", "matroska", "-y"])
            .arg(&src_tmp);
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed spawning ffmpeg: {e}"))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Missing ffmpeg stdout".to_string())?;
    let out_file = File::create(&cache_path)
        .map_err(|e| format!("Cannot create audio cache {}: {e}", cache_path.display()))?;
    let mut writer = BufWriter::new(out_file);

    let est_samples = (duration_secs.max(1.0) * 16_000.0) as usize;
    let samples_per_bucket = (est_samples / target_buckets.max(1)).max(1);
    let mut peaks = Vec::with_capacity(target_buckets + 16);
    let mut cur_min = 0.0_f32;
    let mut cur_max = 0.0_f32;
    let mut cur_count = 0_usize;

    let mut buf = vec![0u8; 64 * 1024];
    let mut leftover = [0u8; 4];
    let mut leftover_len = 0_usize;

    loop {
        let n = stdout
            .read(&mut buf)
            .map_err(|e| format!("Failed reading ffmpeg audio stream: {e}"))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("Failed writing audio cache: {e}"))?;

        let mut idx = 0_usize;
        if leftover_len > 0 {
            let need = 4 - leftover_len;
            if n >= need {
                leftover[leftover_len..4].copy_from_slice(&buf[..need]);
                let s = f32::from_le_bytes(leftover);
                update_peak(&mut peaks, &mut cur_min, &mut cur_max, &mut cur_count, samples_per_bucket, s);
                leftover_len = 0;
                idx = need;
            } else {
                leftover[leftover_len..leftover_len + n].copy_from_slice(&buf[..n]);
                leftover_len += n;
                continue;
            }
        }

        let chunks = buf[idx..n].chunks_exact(4);
        let rem = chunks.remainder();
        for b in chunks {
            let s = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            update_peak(&mut peaks, &mut cur_min, &mut cur_max, &mut cur_count, samples_per_bucket, s);
        }
        if !rem.is_empty() {
            leftover[..rem.len()].copy_from_slice(rem);
            leftover_len = rem.len();
        }
    }

    if cur_count > 0 {
        peaks.push((cur_min, cur_max));
    }
    writer
        .flush()
        .map_err(|e| format!("Failed flushing audio cache: {e}"))?;

    let status = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for ffmpeg: {e}"))?;
    if !status.status.success() {
        let _ = fs::remove_file(&src_tmp);
        return Err(format!(
            "ffmpeg audio decode failed: {}",
            String::from_utf8_lossy(&status.stderr)
        ));
    }
    if cache_source_audio {
        if let Err(e) = fs::rename(&src_tmp, &src_path) {
            let _ = fs::remove_file(&src_tmp);
            eprintln!("[utakiri] Warning: failed saving audio track cache: {e}");
        }
    } else {
        let _ = fs::remove_file(&src_path);
    }
    let _ = fs::write(&meta_path, fp);

    Ok((cache_path, peaks))
}

fn update_peak(
    peaks: &mut Vec<(f32, f32)>,
    cur_min: &mut f32,
    cur_max: &mut f32,
    cur_count: &mut usize,
    samples_per_bucket: usize,
    sample: f32,
) {
    if sample < *cur_min {
        *cur_min = sample;
    }
    if sample > *cur_max {
        *cur_max = sample;
    }
    *cur_count += 1;
    if *cur_count >= samples_per_bucket {
        peaks.push((*cur_min, *cur_max));
        *cur_min = 0.0;
        *cur_max = 0.0;
        *cur_count = 0;
    }
}

/// Read a `[start_secs, start_secs + dur_secs]` window of 16 kHz mono f32 samples from disk cache.
pub fn read_pcm_16k_window(
    cache_path: &Path,
    start_secs: f64,
    dur_secs: f64,
) -> Result<Vec<f32>, String> {
    let mut f = File::open(cache_path)
        .map_err(|e| format!("Cannot open audio cache {}: {e}", cache_path.display()))?;
    let total_bytes = f.metadata().map(|m| m.len()).unwrap_or(0);
    let start_sample = (start_secs.max(0.0) * 16_000.0).floor() as u64;
    let byte_offset = (start_sample * 4).min(total_bytes);
    let wanted_bytes = ((dur_secs.max(0.0) * 16_000.0).ceil() as u64) * 4;
    let read_bytes = wanted_bytes.min(total_bytes.saturating_sub(byte_offset)) as usize;

    f.seek(SeekFrom::Start(byte_offset))
        .map_err(|e| format!("Seek failed on audio cache: {e}"))?;
    let mut raw = vec![0u8; read_bytes];
    f.read_exact(&mut raw)
        .map_err(|e| format!("Read failed on audio cache: {e}"))?;

    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// Extract a short stereo 44.1 kHz window `[start_secs, start_secs + dur_secs]` for Kim Vocal 2 separation.
pub fn extract_stereo_44k_window(
    path: &Path,
    start_secs: f64,
    dur_secs: f64,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let output = bg_command("ffmpeg")
        .args(["-v", "error", "-ss", &format!("{start_secs:.3}"), "-t", &format!("{dur_secs:.3}"), "-i"])
        .arg(path)
        .args(["-vn", "-ac", "2", "-ar", "44100", "-f", "f32le", "pipe:1"])
        .output()
        .map_err(|e| format!("Failed spawning ffmpeg for stereo window: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "ffmpeg stereo extraction failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let n_frames = output.stdout.len() / 8;
    let mut left = Vec::with_capacity(n_frames);
    let mut right = Vec::with_capacity(n_frames);
    for frame in output.stdout.chunks_exact(8) {
        left.push(f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]));
        right.push(f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]));
    }
    Ok((left, right))
}

/// Download a VOD from YouTube/Twitch/etc. using `yt-dlp`.
pub fn fetch_vod_with_ytdlp(url: &str) -> Result<PathBuf, String> {
    let dl_dir = dirs::video_dir()
        .or_else(dirs::download_dir)
        .unwrap_or_else(app_cache_dir)
        .join("Utakiri_VODs");
    ensure_dir(&dl_dir)?;

    let out_template = dl_dir.join("%(title).80B [%(id)s].%(ext)s");
    let output = bg_command("yt-dlp")
        .args([
            "--no-playlist",
            "--merge-output-format",
            "mkv",
            "-f",
            "bv*[height<=1080]+ba/b[height<=1080]/b",
            "--print",
            "after_move:filepath",
            "-o",
        ])
        .arg(&out_template)
        .arg(url.trim())
        .output()
        .map_err(|e| format!("Failed launching yt-dlp (is it installed?): {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "yt-dlp failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let path_str = String::from_utf8_lossy(&output.stdout)
        .lines()
        .last()
        .unwrap_or("")
        .trim()
        .to_string();

    let path = PathBuf::from(path_str);
    if !path.exists() {
        return Err("yt-dlp finished but downloaded file path was not found.".to_string());
    }
    Ok(path)
}

/// Lightweight audio preview player backed by `ffplay` (no ALSA build deps).
pub struct AudioPreview {
    child: Option<Child>,
    pub started_at: Option<std::time::Instant>,
    pub base_offset_secs: f64,
    pub stop_at_secs: Option<f64>,
}

impl Default for AudioPreview {
    fn default() -> Self {
        Self {
            child: None,
            started_at: None,
            base_offset_secs: 0.0,
            stop_at_secs: None,
        }
    }
}

impl AudioPreview {
    pub fn play_with_speed(
        &mut self,
        path: &Path,
        start_secs: f64,
        end_secs: Option<f64>,
        speed: f32,
    ) -> Result<(), String> {
        self.stop();
        if speed <= 0.0 {
            return Ok(());
        }
        let mut cmd = bg_command("ffplay");
        cmd.args([
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-ss",
            &format!("{start_secs:.2}"),
        ]);
        if let Some(end) = end_secs {
            let dur = (end - start_secs).max(0.5);
            cmd.args(["-t", &format!("{dur:.2}")]);
        }
        if (speed - 1.0).abs() > 0.05 {
            let filter = if (speed - 4.0).abs() < 0.1 {
                "atempo=2.0,atempo=2.0".to_string()
            } else {
                format!("atempo={:.2}", speed.clamp(0.5, 2.0))
            };
            cmd.args(["-af", &filter]);
        }
        cmd.arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let child = cmd
            .spawn()
            .map_err(|e| format!("Cannot launch ffplay for preview: {e}"))?;
        self.child = Some(child);
        self.started_at = Some(std::time::Instant::now());
        self.base_offset_secs = start_secs;
        self.stop_at_secs = end_secs;
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.started_at = None;
        self.stop_at_secs = None;
    }
}

impl Drop for AudioPreview {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Format a single song display label according to the chosen `NamingStyle` and streamer name.
pub fn format_song_label(seg: &SongSegment, cfg: &ExportConfig, ui_lang: UiLang) -> String {
    let title = if seg.title.trim().is_empty() {
        format!("Song #{:02}", seg.id)
    } else {
        seg.title.trim().to_string()
    };
    let artist = seg.artist.trim();
    let streamer = cfg.streamer_name.trim();
    let cover_word = match ui_lang {
        UiLang::Es => "Cover de",
        UiLang::En => "Cover by",
    };

    match cfg.naming_style {
        NamingStyle::TitleArtist => {
            if artist.is_empty() {
                title
            } else {
                format!("{title} - {artist}")
            }
        }
        NamingStyle::TitleCoverBy => {
            if streamer.is_empty() {
                title
            } else {
                format!("{title} - {cover_word} {streamer}")
            }
        }
        NamingStyle::TitleArtistCoverBy => {
            let base = if artist.is_empty() {
                title
            } else {
                format!("{title} ({artist})")
            };
            if streamer.is_empty() {
                base
            } else {
                format!("{base} - {cover_word} {streamer}")
            }
        }
        NamingStyle::TitleOnly => title,
    }
}

/// Resolve the base filename for the whole Singing Cut video / chapters file.
pub fn resolve_bundle_stem(media_path: &Path, cfg: &ExportConfig) -> String {
    let custom = sanitize_filename(&cfg.custom_bundle_name);
    if !custom.is_empty() {
        return custom;
    }
    let streamer = sanitize_filename(&cfg.streamer_name);
    let date = sanitize_filename(&cfg.stream_date);
    match (streamer.is_empty(), date.is_empty()) {
        (false, false) => format!("Directo de {streamer} - {date}"),
        (false, true) => format!("Directo de {streamer}"),
        (true, false) => {
            let s = media_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(sanitize_filename)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "utakiri_stream".to_string());
            format!("{s} ({date})")
        }
        (true, true) => media_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(sanitize_filename)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "utakiri_stream".to_string()),
    }
}

/// Extract a leading `YYYY-MM-DD` date from a filename if present.
pub fn guess_date_from_filename(name: &str) -> Option<String> {
    let bytes = name.as_bytes();
    if bytes.len() >= 10
        && bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(|b| b.is_ascii_digit())
    {
        return Some(name[..10].to_string());
    }
    None
}

/// Build YouTube chapter text (`00:00 ...`) from enabled segments.
pub fn build_youtube_chapters(
    segments: &[SongSegment],
    cfg: &ExportConfig,
    ui_lang: UiLang,
) -> String {
    let enabled: Vec<&SongSegment> = segments.iter().filter(|s| s.enabled).collect();
    if enabled.is_empty() {
        return String::new();
    }

    let mut lines = Vec::new();
    if cfg.mode == ExportMode::SingleSingingCutVideo {
        let mut cursor = 0.0_f64;
        for seg in enabled {
            lines.push(format!(
                "{} {}",
                format_timestamp(cursor),
                format_song_label(seg, cfg, ui_lang)
            ));
            cursor += seg.duration_secs();
        }
    } else {
        if cfg.include_intro_chapter && enabled[0].start_secs >= 5.0 {
            lines.push("00:00 Intro / Chat".to_string());
        }
        for seg in enabled {
            lines.push(format!(
                "{} {}",
                format_timestamp(seg.start_secs),
                format_song_label(seg, cfg, ui_lang)
            ));
        }
    }

    lines.join("\n")
}

/// Sanitize song title/artist for safe Linux/Windows filenames.
pub fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => ' ',
            other => other,
        })
        .collect();
    cleaned.trim().trim_matches('.').to_string()
}

/// Export selected song segments using up to `max_workers` parallel `ffmpeg` processes.
pub fn export_segments_with_workers<F>(
    media: &MediaInfo,
    segments: &[SongSegment],
    cfg: &ExportConfig,
    ui_lang: UiLang,
    max_workers: usize,
    mut on_progress: F,
) -> Result<Vec<PathBuf>, String>
where
    F: FnMut(usize, usize, String) + Send,
{
    let selected: Vec<&SongSegment> = segments.iter().filter(|s| s.enabled).collect();
    if selected.is_empty() {
        return Err("No segments selected for export.".to_string());
    }

    ensure_dir(&cfg.output_dir)?;
    let stem = resolve_bundle_stem(&media.path, cfg);

    let mut created = Vec::new();

    if cfg.also_write_chapters || cfg.mode == ExportMode::ChaptersOnly {
        let chapters = build_youtube_chapters(segments, cfg, ui_lang);
        let chap_path = cfg.output_dir.join(format!("{stem}_chapters.txt"));
        fs::write(&chap_path, chapters)
            .map_err(|e| format!("Failed writing chapters file: {e}"))?;
        created.push(chap_path);
    }

    let workers = max_workers.clamp(1, 8).min(selected.len().max(1));
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let ff_threads = if workers > 1 {
        Some((cpus / workers).max(2))
    } else {
        None
    };

    match cfg.mode {
        ExportMode::ChaptersOnly => {
            on_progress(1, 1, "Chapters exported".to_string());
        }
        ExportMode::IndividualVideoClips => {
            let reencode = cfg.requires_reencode();
            let ext = if reencode && media.has_video {
                "mp4"
            } else {
                media
                    .path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mp4")
            };
            let total = selected.len();
            let done_cnt = AtomicUsize::new(0);
            let prog_lock = Mutex::new(&mut on_progress);

            let files = run_parallel_indexed(total, workers, |idx| {
                let seg = selected[idx];
                let label = sanitize_filename(&format_song_label(seg, cfg, ui_lang));
                let out_file = cfg
                    .output_dir
                    .join(format!("{:02}_{}.{}", idx + 1, label, ext));

                if media.has_video
                    && let Some(target_mb) = cfg.target_size_mb
                {
                    export_video_two_pass(
                        &media.path,
                        media,
                        Some((seg.start_secs, seg.end_secs)),
                        seg.duration_secs(),
                        target_mb,
                        cfg,
                        Some((seg, ui_lang, idx + 1)),
                        ff_threads,
                        &out_file,
                    )?;
                } else {
                    let mut cmd = bg_command("ffmpeg");
                    cmd.args([
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        &format!("{:.3}", seg.start_secs),
                        "-to",
                        &format!("{:.3}", seg.end_secs),
                        "-i",
                    ])
                    .arg(&media.path);
                    append_video_clip_args(&mut cmd, media, cfg, ext == "mp4", ff_threads);
                    add_metadata_args(&mut cmd, seg, cfg, ui_lang, idx + 1);
                    cmd.arg(&out_file);

                    run_ffmpeg(cmd, &out_file)?;
                }
                let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if let Ok(mut cb) = prog_lock.lock() {
                    cb(done, total, out_file.display().to_string());
                }
                Ok(out_file)
            })?;
            created.extend(files);
        }
        ExportMode::IndividualAudioTracks => {
            let ext = cfg.audio_format.ext();
            let total = selected.len();
            let done_cnt = AtomicUsize::new(0);
            let prog_lock = Mutex::new(&mut on_progress);

            let files = run_parallel_indexed(total, workers, |idx| {
                let seg = selected[idx];
                let label = sanitize_filename(&format_song_label(seg, cfg, ui_lang));
                let out_file = cfg
                    .output_dir
                    .join(format!("{:02}_{}.{}", idx + 1, label, ext));

                let mut cmd = bg_command("ffmpeg");
                cmd.args([
                    "-v",
                    "error",
                    "-y",
                    "-ss",
                    &format!("{:.3}", seg.start_secs),
                    "-to",
                    &format!("{:.3}", seg.end_secs),
                    "-i",
                ])
                .arg(&media.path)
                .args(["-vn"]);

                match ext {
                    "m4a" => {
                        cmd.args(["-c:a", "aac", "-b:a", "256k"]);
                    }
                    "flac" => {
                        cmd.args(["-c:a", "flac"]);
                    }
                    _ => {
                        cmd.args(["-c:a", "libmp3lame", "-q:a", "1"]);
                    }
                }
                add_metadata_args(&mut cmd, seg, cfg, ui_lang, idx + 1);
                cmd.arg(&out_file);

                run_ffmpeg(cmd, &out_file)?;
                let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if let Ok(mut cb) = prog_lock.lock() {
                    cb(done, total, out_file.display().to_string());
                }
                Ok(out_file)
            })?;
            created.extend(files);
        }
        ExportMode::SingleSingingCutVideo => {
            let tmp_dir = app_cache_dir().join("singing_cut_tmp");
            let _ = fs::remove_dir_all(&tmp_dir);
            ensure_dir(&tmp_dir)?;

            let reencode = cfg.requires_reencode();
            let ext = if media.has_video {
                if reencode {
                    "mp4"
                } else {
                    media
                        .path
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("mp4")
                }
            } else {
                "m4a"
            };

            let total = selected.len() + 1;
            let mut part_cfg = cfg.clone();
            // For Singing Cut with target_size_mb, encode lossless/high-quality parts first,
            // then run 2-pass size fitting on the concatenated video.
            if cfg.target_size_mb.is_some() {
                part_cfg.target_size_mb = None;
                part_cfg.crf = 16;
            }

            let done_cnt = AtomicUsize::new(0);
            let prog_lock = Mutex::new(&mut on_progress);
            let parts = run_parallel_indexed(selected.len(), workers, |idx| {
                let seg = selected[idx];
                let part = tmp_dir.join(format!("part_{idx:03}.{ext}"));

                let mut cmd = bg_command("ffmpeg");
                cmd.args([
                    "-v",
                    "error",
                    "-y",
                    "-ss",
                    &format!("{:.3}", seg.start_secs),
                    "-to",
                    &format!("{:.3}", seg.end_secs),
                    "-i",
                ])
                .arg(&media.path);
                append_video_clip_args(&mut cmd, media, &part_cfg, ext == "mp4", ff_threads);
                cmd.arg(&part);
                run_ffmpeg(cmd, &part)?;

                let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if let Ok(mut cb) = prog_lock.lock() {
                    cb(done, total, format!("Segment {done}/{}", selected.len()));
                }
                Ok(part)
            })?;
            drop(prog_lock);

            let mut concat_list = String::new();
            for part in parts {
                let escaped = part.to_string_lossy().replace('\'', "'\\''");
                concat_list.push_str(&format!("file '{escaped}'\n"));
            }

            let list_path = tmp_dir.join("concat.txt");
            fs::write(&list_path, concat_list)
                .map_err(|e| format!("Failed writing concat list: {e}"))?;

            let ffmeta_path = tmp_dir.join("chapters.ffmeta");
            fs::write(&ffmeta_path, build_ffmetadata(&selected, cfg, ui_lang))
                .map_err(|e| format!("Failed writing ffmetadata: {e}"))?;

            let out_file = cfg.output_dir.join(format!("{stem}.{}", ext));
            on_progress(total, total, out_file.display().to_string());

            if media.has_video && let Some(target_mb) = cfg.target_size_mb {
                let joined_tmp = tmp_dir.join(format!("joined.{ext}"));
                let mut cmd = bg_command("ffmpeg");
                cmd.args(["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i"])
                    .arg(&list_path)
                    .args(["-i"])
                    .arg(&ffmeta_path)
                    .args(["-map", "0", "-map_metadata", "1", "-c", "copy"]);
                if ext == "mp4" {
                    cmd.args(["-video_track_timescale", "90000"]);
                }
                cmd.arg(&joined_tmp);
                run_ffmpeg(cmd, &joined_tmp)?;

                let total_dur: f64 = selected.iter().map(|s| s.duration_secs()).sum();
                let mut pass_cfg = cfg.clone();
                // Crop/rotation were already applied to the parts, avoid double-cropping.
                pass_cfg.video_rotation = crate::types::VideoRotation::Deg0;
                pass_cfg.video_crop = crate::types::VideoCrop::default();
                pass_cfg.normalize_audio = false;
                export_video_two_pass(
                    &joined_tmp,
                    media,
                    None,
                    total_dur,
                    target_mb,
                    &pass_cfg,
                    None,
                    None,
                    &out_file,
                )?;
            } else {
                let mut cmd = bg_command("ffmpeg");
                cmd.args(["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i"])
                    .arg(&list_path)
                    .args(["-i"])
                    .arg(&ffmeta_path)
                    .args(["-map", "0", "-map_metadata", "1", "-c", "copy"]);
                if ext == "mp4" {
                    if media.has_video {
                        cmd.args(["-video_track_timescale", "90000"]);
                    }
                    cmd.args(["-movflags", "+faststart"]);
                }
                cmd.arg(&out_file);
                run_ffmpeg(cmd, &out_file)?;
            }

            let _ = fs::remove_dir_all(&tmp_dir);
            created.push(out_file);
        }
    }

    Ok(created)
}

fn run_parallel_indexed<T, F>(count: usize, workers: usize, task: F) -> Result<Vec<T>, String>
where
    T: Send,
    F: Fn(usize) -> Result<T, String> + Sync,
{
    if count == 0 {
        return Ok(Vec::new());
    }
    if workers <= 1 || count == 1 {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(task(i)?);
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<T>>> = Mutex::new((0..count).map(|_| None).collect());
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..workers.min(count) {
            s.spawn(|| loop {
                if first_err.lock().ok().is_some_and(|e| e.is_some()) {
                    break;
                }
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= count {
                    break;
                }
                match task(idx) {
                    Ok(val) => {
                        if let Ok(mut slots) = results.lock() {
                            slots[idx] = Some(val);
                        }
                    }
                    Err(err) => {
                        if let Ok(mut e) = first_err.lock()
                            && e.is_none()
                        {
                            *e = Some(err);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().ok().flatten() {
        return Err(err);
    }
    let slots = results
        .into_inner()
        .map_err(|_| "Parallel export lock poisoned".to_string())?;
    Ok(slots.into_iter().flatten().collect())
}

fn build_video_filter_chain(
    media: &MediaInfo,
    cfg: &ExportConfig,
    auto_max_h: Option<u32>,
) -> Option<String> {
    let mut filters = Vec::new();
    let (rw, rh) = rotated_source_dims(media.width, media.height, cfg.video_rotation);

    if let Some(rot) = cfg.video_rotation.ffmpeg_filter() {
        filters.push(rot.to_string());
    }

    let (_cw, ch) = if let Some((w, h, x, y)) = cfg.video_crop.to_ffmpeg_pixels(rw, rh) {
        filters.push(format!("crop={w}:{h}:{x}:{y}"));
        (w, h)
    } else {
        (rw, rh)
    };

    match cfg.max_resolution {
        ExportResolution::Vertical1080x1920 => {
            filters.push(
                "scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black"
                    .to_string(),
            );
        }
        other => {
            let cap = match (other.max_height(), auto_max_h) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(max_h) = cap
                && ch > max_h
            {
                filters.push(format!("scale=-2:{max_h}"));
            }
        }
    }

    if filters.is_empty() {
        None
    } else {
        Some(filters.join(","))
    }
}

fn append_video_clip_args(
    cmd: &mut Command,
    media: &MediaInfo,
    cfg: &ExportConfig,
    is_mp4: bool,
    ff_threads: Option<usize>,
) {
    if !cfg.requires_reencode() {
        cmd.args(["-c", "copy", "-avoid_negative_ts", "make_zero"]);
        return;
    }

    if media.has_video {
        if let Some(vf) = build_video_filter_chain(media, cfg, None) {
            cmd.args(["-vf", &vf]);
        }
        if let Some(fps) = cfg.target_fps.fps_value() {
            cmd.args(["-r", &fps.to_string(), "-fps_mode", "cfr"]);
        } else {
            // Preserve VFR timestamps cleanly on a standard 90 kHz timebase so huge
            // fractional avg_frame_rate numerators from phone/screen recordings never
            // overflow the MP4 32-bit stts/ctts delta limit.
            cmd.args(["-fps_mode", "vfr", "-enc_time_base:v", "1:90000"]);
        }
        if cfg.normalize_audio {
            cmd.args(["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]);
        }
        if let Some(th) = ff_threads {
            cmd.args(["-threads", &th.to_string()]);
        }
        let crf = cfg.crf.clamp(14, 30).to_string();
        let ab = format!("{}k", cfg.audio_bitrate_kbps.clamp(64, 320));
        cmd.args([
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-crf",
            &crf,
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            &ab,
            "-ar",
            "48000",
        ]);
        if is_mp4 {
            cmd.args(["-video_track_timescale", "90000", "-movflags", "+faststart"]);
        }
    } else {
        let ab = format!("{}k", cfg.audio_bitrate_kbps.clamp(96, 320));
        cmd.args(["-vn", "-c:a", "aac", "-b:a", &ab]);
    }
}

#[allow(clippy::too_many_arguments)]
fn export_video_two_pass(
    input_path: &Path,
    media: &MediaInfo,
    trim_range: Option<(f64, f64)>,
    duration_secs: f64,
    target_mb: u32,
    cfg: &ExportConfig,
    seg_meta: Option<(&SongSegment, UiLang, usize)>,
    ff_threads: Option<usize>,
    out_file: &Path,
) -> Result<(), String> {
    static PASS_SEQ: AtomicUsize = AtomicUsize::new(1);
    let plan = compute_target_size_plan(duration_secs, target_mb, cfg.audio_bitrate_kbps);
    let vf = build_video_filter_chain(media, cfg, plan.auto_max_height);

    let pass_dir = app_cache_dir().join("ffmpeg_2pass");
    ensure_dir(&pass_dir)?;
    let seq = PASS_SEQ.fetch_add(1, Ordering::Relaxed);
    let log_prefix = format!("pass_{}_{seq}", std::process::id());
    let pass_log = pass_dir.join(&log_prefix);

    let vk = format!("{}k", plan.video_kbps);
    let maxrate = format!("{}k", (plan.video_kbps as f64 * 1.25).round() as u32);
    let bufsize = format!("{}k", (plan.video_kbps as f64 * 2.0).round() as u32);
    let ak = format!("{}k", plan.audio_kbps);

    #[cfg(windows)]
    let null_sink = "NUL";
    #[cfg(not(windows))]
    let null_sink = "/dev/null";

    for pass in [1_u8, 2] {
        let mut cmd = bg_command("ffmpeg");
        cmd.args(["-v", "error", "-y"]);
        if let Some((start, end)) = trim_range {
            cmd.args([
                "-ss",
                &format!("{start:.3}"),
                "-to",
                &format!("{end:.3}"),
            ]);
        }
        cmd.args(["-i"]).arg(input_path);

        if let Some(ref f) = vf {
            cmd.args(["-vf", f]);
        }
        if let Some(fps) = cfg.target_fps.fps_value() {
            cmd.args(["-r", &fps.to_string(), "-fps_mode", "cfr"]);
        } else {
            cmd.args(["-fps_mode", "vfr", "-enc_time_base:v", "1:90000"]);
        }
        if let Some(th) = ff_threads {
            cmd.args(["-threads", &th.to_string()]);
        }
        cmd.args([
            "-c:v",
            "libx264",
            "-b:v",
            &vk,
            "-maxrate",
            &maxrate,
            "-bufsize",
            &bufsize,
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-pass",
            if pass == 1 { "1" } else { "2" },
            "-passlogfile",
        ])
        .arg(&pass_log);

        if pass == 1 {
            cmd.args(["-an", "-video_track_timescale", "90000", "-f", "mp4", null_sink]);
            run_ffmpeg(cmd, out_file)?;
        } else {
            if cfg.normalize_audio {
                cmd.args(["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]);
            }
            cmd.args([
                "-c:a",
                "aac",
                "-b:a",
                &ak,
                "-ar",
                "48000",
                "-video_track_timescale",
                "90000",
                "-movflags",
                "+faststart",
            ]);
            if let Some((seg, ui_lang, idx)) = seg_meta {
                add_metadata_args(&mut cmd, seg, cfg, ui_lang, idx);
            }
            cmd.arg(out_file);
            run_ffmpeg(cmd, out_file)?;
        }
    }

    if let Ok(entries) = fs::read_dir(&pass_dir) {
        for entry in entries.flatten() {
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with(&log_prefix)
            {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    Ok(())
}

fn add_metadata_args(
    cmd: &mut Command,
    seg: &SongSegment,
    cfg: &ExportConfig,
    ui_lang: UiLang,
    track_num: usize,
) {
    let title = format_song_label(seg, cfg, ui_lang);
    cmd.args(["-metadata", &format!("title={title}")]);
    let artist_tag = if !cfg.streamer_name.trim().is_empty()
        && matches!(
            cfg.naming_style,
            NamingStyle::TitleCoverBy | NamingStyle::TitleArtistCoverBy
        )
    {
        cfg.streamer_name.trim()
    } else {
        seg.artist.trim()
    };
    if !artist_tag.is_empty() {
        cmd.args(["-metadata", &format!("artist={artist_tag}")]);
    }
    if !cfg.streamer_name.trim().is_empty() {
        let album = if cfg.stream_date.trim().is_empty() {
            format!("Directo de {}", cfg.streamer_name.trim())
        } else {
            format!(
                "Directo de {} ({})",
                cfg.streamer_name.trim(),
                cfg.stream_date.trim()
            )
        };
        cmd.args(["-metadata", &format!("album={album}")]);
    }
    cmd.args(["-metadata", &format!("track={track_num}")]);
}

fn build_ffmetadata(segments: &[&SongSegment], cfg: &ExportConfig, ui_lang: UiLang) -> String {
    let mut out = String::from(";FFMETADATA1\n");
    let mut cursor_ms: u64 = 0;
    for seg in segments {
        let dur_ms = (seg.duration_secs() * 1000.0).round() as u64;
        let end_ms = cursor_ms + dur_ms.max(1);
        let title = format_song_label(seg, cfg, ui_lang)
            .replace('\\', "\\\\")
            .replace('=', "\\=")
            .replace(';', "\\;")
            .replace('#', "\\#")
            .replace('\n', " ");
        out.push_str(&format!(
            "[CHAPTER]\nTIMEBASE=1/1000\nSTART={cursor_ms}\nEND={end_ms}\ntitle={title}\n"
        ));
        cursor_ms = end_ms;
    }
    out
}

fn run_ffmpeg(mut cmd: Command, target: &Path) -> Result<(), String> {
    let out = cmd
        .output()
        .map_err(|e| format!("Failed launching ffmpeg for {}: {e}", target.display()))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg export error for {}: {}",
            target.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

/// Create a `Command` that hides transient console windows on Windows when spawning
/// background tools (`ffmpeg`, `ffprobe`, `ffplay`, `yt-dlp`).
pub(crate) fn bg_command(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Open a local folder, file, or web URL in the desktop file manager or default browser.
pub fn open_external(target: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = bg_command("cmd").args(["/C", "start", "", target]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(target).spawn();
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(target).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IdStatus;

    #[test]
    fn chapters_format_for_vod_and_singing_cut() {
        let segs = vec![
            SongSegment {
                id: 1,
                start_secs: 75.0,
                end_secs: 275.0,
                enabled: true,
                title: "Yoru ni Kakeru".into(),
                artist: "YOASOBI".into(),
                detected_lang: "ja".into(),
                music_confidence: 0.9,
                id_confidence: 0.88,
                id_status: IdStatus::Matched,
                transcript: String::new(),
                candidates: vec![],
            },
            SongSegment {
                id: 2,
                start_secs: 400.0,
                end_secs: 580.0,
                enabled: true,
                title: "Hype Boy".into(),
                artist: "NewJeans".into(),
                detected_lang: "ko".into(),
                music_confidence: 0.85,
                id_confidence: 0.8,
                id_status: IdStatus::Matched,
                transcript: String::new(),
                candidates: vec![],
            },
        ];

        let mut cfg = ExportConfig::default();
        cfg.mode = ExportMode::IndividualVideoClips;
        cfg.include_intro_chapter = true;
        let vod = build_youtube_chapters(&segs, &cfg, UiLang::Es);
        assert!(vod.contains("00:00 Intro / Chat"));
        assert!(vod.contains("01:15 Yoru ni Kakeru - YOASOBI"));
        assert!(vod.contains("06:40 Hype Boy - NewJeans"));

        cfg.mode = ExportMode::SingleSingingCutVideo;
        cfg.streamer_name = "Suisei".into();
        cfg.naming_style = NamingStyle::TitleCoverBy;
        let cut = build_youtube_chapters(&segs, &cfg, UiLang::Es);
        assert_eq!(
            cut,
            "00:00 Yoru ni Kakeru - Cover de Suisei\n03:20 Hype Boy - Cover de Suisei"
        );
    }

    #[test]
    fn video_clip_args_set_safe_mp4_timescale_for_vfr_and_cfr() {
        use crate::types::{TargetFps, VideoRotation};

        let media = MediaInfo {
            path: PathBuf::from("test.mp4"),
            file_name: "test.mp4".into(),
            duration_secs: 60.0,
            has_video: true,
            video_codec: Some("h264".into()),
            audio_codec: Some("aac".into()),
            width: Some(576),
            height: Some(1280),
        };

        let mut cfg = ExportConfig::default();
        cfg.fast_stream_copy = false;
        cfg.video_rotation = VideoRotation::Deg270;
        cfg.target_fps = TargetFps::Original;

        let mut cmd_vfr = Command::new("ffmpeg");
        append_video_clip_args(&mut cmd_vfr, &media, &cfg, true, None);
        let args_vfr: Vec<String> = cmd_vfr
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args_vfr.windows(2).any(|w| w == ["-fps_mode", "vfr"]));
        assert!(args_vfr.windows(2).any(|w| w == ["-enc_time_base:v", "1:90000"]));
        assert!(args_vfr.windows(2).any(|w| w == ["-video_track_timescale", "90000"]));

        cfg.target_fps = TargetFps::Fps30;
        let mut cmd_cfr = Command::new("ffmpeg");
        append_video_clip_args(&mut cmd_cfr, &media, &cfg, true, None);
        let args_cfr: Vec<String> = cmd_cfr
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args_cfr.windows(2).any(|w| w == ["-r", "30"]));
        assert!(args_cfr.windows(2).any(|w| w == ["-fps_mode", "cfr"]));
        assert!(args_cfr.windows(2).any(|w| w == ["-video_track_timescale", "90000"]));
        assert!(!args_cfr.iter().any(|a| a == "-enc_time_base:v"));
    }
}
