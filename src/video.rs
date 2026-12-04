use crate::media::{AudioPreview, bg_command};
use crate::types::VideoRotation;
use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PREVIEW_W: usize = 960;
pub const PREVIEW_H: usize = 540;
const FRAME_BYTES: usize = PREVIEW_W * PREVIEW_H * 4;
const STREAM_FPS: f64 = 24.0;

#[derive(Clone)]
struct DecodedFrame {
    rgba: Vec<u8>,
}

/// Return source dimensions after applying clockwise `VideoRotation`.
pub fn rotated_source_dims(
    width: Option<u32>,
    height: Option<u32>,
    rot: VideoRotation,
) -> (u32, u32) {
    let w = width.unwrap_or(1920).max(2);
    let h = height.unwrap_or(1080).max(2);
    match rot {
        VideoRotation::Deg90 | VideoRotation::Deg270 => (h, w),
        VideoRotation::Deg0 | VideoRotation::Deg180 => (w, h),
    }
}

/// Exact sub-rectangle inside a 16:9 preview `outer` rect occupied by the actual video pixels.
pub fn letterbox_content_rect(outer: egui::Rect, src_w: u32, src_h: u32) -> egui::Rect {
    let tex_aspect = PREVIEW_W as f32 / PREVIEW_H as f32;
    let src_aspect = (src_w.max(1) as f32) / (src_h.max(1) as f32);
    if src_aspect > tex_aspect {
        let h = outer.width() / src_aspect;
        let y = outer.center().y - 0.5 * h;
        egui::Rect::from_min_size(egui::pos2(outer.left(), y), egui::vec2(outer.width(), h))
    } else {
        let w = outer.height() * src_aspect;
        let x = outer.center().x - 0.5 * w;
        egui::Rect::from_min_size(egui::pos2(x, outer.top()), egui::vec2(w, outer.height()))
    }
}

/// Embedded lightweight video preview + variable-speed transport player backed by `ffmpeg` + `ffplay`.
pub struct VideoPlayer {
    texture: Option<TextureHandle>,
    audio: AudioPreview,
    latest_frame: Arc<Mutex<Option<DecodedFrame>>>,
    pending_scrub: Arc<Mutex<Option<(PathBuf, f64, u64, VideoRotation, Option<(u32, u32, u32, u32)>)>>>,
    scrub_worker_started: bool,

    playback_stop: Arc<AtomicBool>,
    playback_child: Arc<Mutex<Option<Child>>>,
    gen_counter: Arc<AtomicU64>,

    pub is_playing: bool,
    pub speed: f32, // -4.0, -2.0, -1.0, 1.0, 2.0, 4.0
    pub rotation: VideoRotation,
    pub preview_crop_pixels: Option<(u32, u32, u32, u32)>,
    pub playhead_secs: f64,
    play_anchor_secs: f64,
    play_anchor_time: Option<Instant>,
    stop_at_secs: Option<f64>,
    duration_secs: f64,
}

impl Default for VideoPlayer {
    fn default() -> Self {
        Self {
            texture: None,
            audio: AudioPreview::default(),
            latest_frame: Arc::new(Mutex::new(None)),
            pending_scrub: Arc::new(Mutex::new(None)),
            scrub_worker_started: false,
            playback_stop: Arc::new(AtomicBool::new(false)),
            playback_child: Arc::new(Mutex::new(None)),
            gen_counter: Arc::new(AtomicU64::new(0)),
            is_playing: false,
            speed: 1.0,
            rotation: VideoRotation::Deg0,
            preview_crop_pixels: None,
            playhead_secs: 0.0,
            play_anchor_secs: 0.0,
            play_anchor_time: None,
            stop_at_secs: None,
            duration_secs: 0.0,
        }
    }
}

impl VideoPlayer {
    pub fn reset(&mut self, duration_secs: f64) {
        self.stop();
        self.texture = None;
        self.playhead_secs = 0.0;
        self.speed = 1.0;
        self.duration_secs = duration_secs;
        if let Ok(mut lock) = self.latest_frame.lock() {
            *lock = None;
        }
    }

    /// Stop active video+audio playback while keeping current frame visible.
    pub fn stop(&mut self) {
        self.is_playing = false;
        self.play_anchor_time = None;
        self.stop_at_secs = None;
        self.playback_stop.store(true, Ordering::Relaxed);
        self.gen_counter.fetch_add(1, Ordering::Relaxed);
        self.audio.stop();
        if let Ok(mut ch) = self.playback_child.lock()
            && let Some(mut child) = ch.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Change preview rotation and refresh the video frame or playback immediately.
    pub fn set_rotation(&mut self, path: &Path, has_video: bool, rotation: VideoRotation) {
        if self.rotation == rotation {
            return;
        }
        self.rotation = rotation;
        self.refresh_video_after_filter_change(path, has_video);
    }

    /// Update optional live preview crop `(w, h, x, y)` and refresh current frame.
    pub fn set_preview_crop(
        &mut self,
        path: &Path,
        has_video: bool,
        crop_pixels: Option<(u32, u32, u32, u32)>,
    ) {
        if self.preview_crop_pixels == crop_pixels {
            return;
        }
        self.preview_crop_pixels = crop_pixels;
        self.refresh_video_after_filter_change(path, has_video);
    }

    fn refresh_video_after_filter_change(&mut self, path: &Path, has_video: bool) {
        if !has_video {
            return;
        }
        if self.is_playing {
            let spd = self.speed;
            let stop_at = self.stop_at_secs;
            self.start_playback(path, has_video, self.playhead_secs, stop_at, spd);
        } else {
            self.request_scrub_frame(path, self.playhead_secs);
        }
    }

    /// Seek to `secs` (snapping video frame, and restarting playback if already playing).
    pub fn seek(&mut self, path: &Path, has_video: bool, secs: f64) {
        let clamped = secs.clamp(0.0, self.duration_secs.max(0.0));
        self.playhead_secs = clamped;
        if self.is_playing {
            let spd = self.speed;
            let stop_at = self.stop_at_secs;
            self.start_playback(path, has_video, clamped, stop_at, spd);
        } else if has_video {
            self.request_scrub_frame(path, clamped);
        }
    }

    /// Start or change playback speed (`-4.0`, `-2.0`, `-1.0`, `1.0`, `2.0`, `4.0`).
    pub fn start_playback(
        &mut self,
        path: &Path,
        has_video: bool,
        start_secs: f64,
        end_secs: Option<f64>,
        speed: f32,
    ) {
        self.stop();
        let clamped = start_secs.clamp(0.0, self.duration_secs.max(0.0));
        self.speed = speed;
        self.playhead_secs = clamped;
        self.play_anchor_secs = clamped;
        self.play_anchor_time = Some(Instant::now());
        self.stop_at_secs = end_secs;
        self.is_playing = true;
        self.playback_stop.store(false, Ordering::Relaxed);

        let epoch = self.gen_counter.fetch_add(1, Ordering::Relaxed) + 1;

        if speed > 0.0 {
            let _ = self.audio.play_with_speed(path, clamped, end_secs, speed);
            if has_video {
                self.spawn_forward_video(path.to_path_buf(), clamped, speed, epoch);
            }
        } else if has_video {
            self.spawn_backward_video(path.to_path_buf(), clamped, speed, epoch);
        }
    }

    pub fn toggle_play_pause(&mut self, path: &Path, has_video: bool) {
        if self.is_playing {
            self.stop();
            if has_video {
                self.request_scrub_frame(path, self.playhead_secs);
            }
        } else {
            let spd = if self.speed == 0.0 { 1.0 } else { self.speed };
            self.start_playback(path, has_video, self.playhead_secs, None, spd);
        }
    }

    /// Advance playhead clock & upload any newly decoded RGBA frame into `egui::TextureHandle`.
    pub fn update_and_texture(&mut self, ctx: &egui::Context) -> Option<&TextureHandle> {
        if self.is_playing
            && let Some(anchor) = self.play_anchor_time
        {
            let elapsed = anchor.elapsed().as_secs_f64();
            let pos = self.play_anchor_secs + elapsed * self.speed as f64;
            if pos <= 0.0 && self.speed < 0.0 {
                self.playhead_secs = 0.0;
                self.stop();
            } else if self.duration_secs > 0.0 && pos >= self.duration_secs && self.speed > 0.0 {
                self.playhead_secs = self.duration_secs;
                self.stop();
            } else if let Some(stop_at) = self.stop_at_secs
                && self.speed > 0.0
                && pos >= stop_at
            {
                self.playhead_secs = stop_at;
                self.stop();
            } else {
                self.playhead_secs = pos;
            }
        }

        if let Ok(mut lock) = self.latest_frame.lock()
            && let Some(frame) = lock.take()
        {
            let img = ColorImage::from_rgba_unmultiplied([PREVIEW_W, PREVIEW_H], &frame.rgba);
            match &mut self.texture {
                Some(tex) => tex.set(img, TextureOptions::LINEAR),
                None => {
                    self.texture = Some(ctx.load_texture(
                        "utakiri_video_preview",
                        img,
                        TextureOptions::LINEAR,
                    ));
                }
            }
        }

        self.texture.as_ref()
    }

    pub fn request_scrub_frame(&mut self, path: &Path, secs: f64) {
        self.ensure_scrub_worker();
        let epoch = self.gen_counter.load(Ordering::Relaxed);
        if let Ok(mut lock) = self.pending_scrub.lock() {
            *lock = Some((
                path.to_path_buf(),
                secs.max(0.0),
                epoch,
                self.rotation,
                self.preview_crop_pixels,
            ));
        }
    }

    fn ensure_scrub_worker(&mut self) {
        if self.scrub_worker_started {
            return;
        }
        self.scrub_worker_started = true;
        let pending = Arc::clone(&self.pending_scrub);
        let latest = Arc::clone(&self.latest_frame);
        let gen_counter = Arc::clone(&self.gen_counter);

        std::thread::spawn(move || loop {
            let job = pending.lock().ok().and_then(|mut l| l.take());
            if let Some((path, secs, epoch, rot, crop)) = job {
                if let Some(rgba) = decode_single_frame(&path, secs, rot, crop)
                    && epoch == gen_counter.load(Ordering::Relaxed)
                    && let Ok(mut out) = latest.lock()
                {
                    *out = Some(DecodedFrame { rgba });
                }
            } else {
                std::thread::sleep(Duration::from_millis(18));
            }
        });
    }

    fn spawn_forward_video(&self, path: PathBuf, start_secs: f64, speed: f32, epoch: u64) {
        let stop_flag = Arc::clone(&self.playback_stop);
        let latest = Arc::clone(&self.latest_frame);
        let child_slot = Arc::clone(&self.playback_child);
        let gen_counter = Arc::clone(&self.gen_counter);
        let rot = self.rotation;
        let crop = self.preview_crop_pixels;

        std::thread::spawn(move || {
            let filter_prefix = build_preview_prefix(rot, crop);
            let vf = format!(
                "{filter_prefix}setpts=PTS/{speed:.3},fps={STREAM_FPS:.1},scale={PREVIEW_W}:{PREVIEW_H}:force_original_aspect_ratio=decrease,pad={PREVIEW_W}:{PREVIEW_H}:(ow-iw)/2:(oh-ih)/2:color=#0D0F16"
            );
            let Ok(mut child) = bg_command("ffmpeg")
                .args(["-v", "error", "-ss", &format!("{start_secs:.3}"), "-i"])
                .arg(&path)
                .args(["-an", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            else {
                return;
            };

            let Some(mut stdout) = child.stdout.take() else {
                let _ = child.kill();
                return;
            };
            if let Ok(mut slot) = child_slot.lock() {
                *slot = Some(child);
            }

            let frame_period = Duration::from_secs_f64(1.0 / STREAM_FPS);
            let started = Instant::now();
            let mut frame_idx = 0_u64;
            let mut buf = vec![0u8; FRAME_BYTES];

            while !stop_flag.load(Ordering::Relaxed)
                && epoch == gen_counter.load(Ordering::Relaxed)
            {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                let target_t = frame_period.mul_f64(frame_idx as f64);
                let elapsed = started.elapsed();
                if target_t > elapsed {
                    std::thread::sleep(target_t - elapsed);
                }
                if stop_flag.load(Ordering::Relaxed)
                    || epoch != gen_counter.load(Ordering::Relaxed)
                {
                    break;
                }
                if let Ok(mut out) = latest.lock() {
                    *out = Some(DecodedFrame {
                        rgba: buf.clone(),
                    });
                }
                frame_idx += 1;
            }

            if let Ok(mut slot) = child_slot.lock()
                && let Some(mut c) = slot.take()
            {
                let _ = c.kill();
                let _ = c.wait();
            }
        });
    }

    fn spawn_backward_video(&self, path: PathBuf, start_secs: f64, speed: f32, epoch: u64) {
        let stop_flag = Arc::clone(&self.playback_stop);
        let latest = Arc::clone(&self.latest_frame);
        let gen_counter = Arc::clone(&self.gen_counter);
        let rot = self.rotation;
        let crop = self.preview_crop_pixels;

        std::thread::spawn(move || {
            let started = Instant::now();
            while !stop_flag.load(Ordering::Relaxed)
                && epoch == gen_counter.load(Ordering::Relaxed)
            {
                let t = (start_secs + started.elapsed().as_secs_f64() * speed as f64).max(0.0);
                if let Some(rgba) = decode_single_frame(&path, t, rot, crop)
                    && epoch == gen_counter.load(Ordering::Relaxed)
                    && let Ok(mut out) = latest.lock()
                {
                    *out = Some(DecodedFrame { rgba });
                }
                if t <= 0.0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(90));
            }
        });
    }
}

impl Drop for VideoPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn build_preview_prefix(rot: VideoRotation, crop: Option<(u32, u32, u32, u32)>) -> String {
    let mut parts = Vec::new();
    if let Some(r) = rot.ffmpeg_filter() {
        parts.push(r.to_string());
    }
    if let Some((w, h, x, y)) = crop {
        parts.push(format!("crop={w}:{h}:{x}:{y}"));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("{},", parts.join(","))
    }
}

fn decode_single_frame(
    path: &Path,
    secs: f64,
    rot: VideoRotation,
    crop: Option<(u32, u32, u32, u32)>,
) -> Option<Vec<u8>> {
    let filter_prefix = build_preview_prefix(rot, crop);
    let vf = format!(
        "{filter_prefix}scale={PREVIEW_W}:{PREVIEW_H}:force_original_aspect_ratio=decrease,pad={PREVIEW_W}:{PREVIEW_H}:(ow-iw)/2:(oh-ih)/2:color=#0D0F16"
    );
    let out = bg_command("ffmpeg")
        .args(["-v", "error", "-ss", &format!("{secs:.3}"), "-i"])
        .arg(path)
        .args([
            "-an",
            "-frames:v",
            "1",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .output()
        .ok()?;

    if out.status.success() && out.stdout.len() == FRAME_BYTES {
        Some(out.stdout)
    } else {
        None
    }
}
