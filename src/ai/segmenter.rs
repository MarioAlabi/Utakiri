use crate::ai::load_onnx_session;
use crate::media::read_pcm_16k_window;
use crate::models::{is_model_installed, model_dir};
use crate::types::{DetectionConfig, IdStatus, ModelId, SongSegment};
use ndarray::{Array1, Array2, Array3};
use ort::value::TensorRef;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const YAMNET_HOP_SECS: f64 = 0.48;
const YAMNET_HOP_SAMPLES: usize = 7_680;
const YAMNET_WIN_SAMPLES: usize = 15_600;
const YAMNET_CHUNK_SAMPLES: usize = 16_000 * 30;
const YAMNET_SPEECH_IDX: usize = 0;
const YAMNET_SINGING_IDX: usize = 27;
const YAMNET_MUSIC_IDX: usize = 132;

#[derive(Clone, Copy)]
struct FrameScore {
    score: f32,
    pure_speech: bool,
}

/// Stream 16 kHz mono f32 audio from disk cache in 30s chunks so even 3-6h VODs use minimal RAM.
pub fn detect_song_segments_from_cache<F>(
    cache_path: &Path,
    total_duration_secs: f64,
    cfg: &DetectionConfig,
    mut on_progress: F,
) -> Result<(Vec<SongSegment>, bool), String>
where
    F: FnMut(f32, &str),
{
    let total_bytes = std::fs::metadata(cache_path).map(|m| m.len()).unwrap_or(0);
    if total_bytes < 16_000 * 4 || total_duration_secs <= 1.0 {
        return Ok((Vec::new(), false));
    }

    let (frames, frame_dt, used_ai) = if is_model_installed(ModelId::Yamnet) {
        on_progress(0.05, "Loading YAMNet...");
        let frames = run_yamnet_scores_from_cache(cache_path, total_bytes, &mut on_progress)?;
        (frames, YAMNET_HOP_SECS, true)
    } else {
        on_progress(0.15, "YAMNet missing — running DSP fallback...");
        let probs = fallback_energy_scores_from_cache(cache_path)?;
        let frames = probs
            .into_iter()
            .map(|score| FrameScore {
                score,
                pure_speech: false,
            })
            .collect();
        (frames, 0.5, false)
    };

    on_progress(0.82, "Smoothing song boundaries...");
    let raw_probs: Vec<f32> = frames.iter().map(|f| f.score).collect();
    let smoothed = smooth_probs(&raw_probs, 5);
    let speech_flags: Vec<bool> = frames.iter().map(|f| f.pure_speech).collect();
    let mut intervals = extract_intervals_with_speech(
        &smoothed,
        Some(&raw_probs),
        Some(&speech_flags),
        frame_dt,
        cfg,
        total_duration_secs,
    );

    if is_model_installed(ModelId::SileroVad) && !intervals.is_empty() {
        on_progress(0.90, "Refining edges with Silero VAD...");
        let _ = refine_edges_with_vad_cache(cache_path, &mut intervals, total_duration_secs);
    }

    let segments = intervals
        .into_iter()
        .enumerate()
        .map(|(i, (start, end, conf))| SongSegment {
            id: (i + 1) as u64,
            start_secs: start,
            end_secs: end,
            enabled: true,
            title: String::new(),
            artist: String::new(),
            detected_lang: String::new(),
            music_confidence: conf,
            id_confidence: 0.0,
            id_status: IdStatus::Unidentified,
            transcript: String::new(),
            candidates: Vec::new(),
        })
        .collect();

    on_progress(1.0, "Done");
    Ok((segments, used_ai))
}

fn run_yamnet_scores_from_cache<F>(
    cache_path: &Path,
    total_bytes: u64,
    on_progress: &mut F,
) -> Result<Vec<FrameScore>, String>
where
    F: FnMut(f32, &str),
{
    let model_path = model_dir(ModelId::Yamnet).join("yamnet.onnx");
    let mut session = load_onnx_session(&model_path)?;
    let mut f = File::open(cache_path)
        .map_err(|e| format!("Cannot open audio cache {}: {e}", cache_path.display()))?;

    let total_samples = (total_bytes as usize) / 4;
    let total_chunks = total_samples.div_ceil(YAMNET_CHUNK_SAMPLES).max(1);
    let mut sample_buf: Vec<f32> = Vec::with_capacity(YAMNET_CHUNK_SAMPLES);
    let mut byte_buf = vec![0u8; YAMNET_CHUNK_SAMPLES * 4];
    let mut frames = Vec::new();
    let mut processed_samples = 0_usize;
    let mut reached_eof = false;

    loop {
        while sample_buf.len() < YAMNET_CHUNK_SAMPLES && !reached_eof {
            let need_bytes = (YAMNET_CHUNK_SAMPLES - sample_buf.len()) * 4;
            let n = f
                .read(&mut byte_buf[..need_bytes])
                .map_err(|e| format!("Audio cache read error: {e}"))?;
            if n == 0 {
                reached_eof = true;
                break;
            }
            // Keep byte reads aligned to 4-byte f32 samples
            let mut valid = n;
            while valid % 4 != 0 {
                let extra = f
                    .read(&mut byte_buf[valid..valid + (4 - valid % 4)])
                    .map_err(|e| format!("Audio cache read error: {e}"))?;
                if extra == 0 {
                    reached_eof = true;
                    break;
                }
                valid += extra;
            }
            for b in byte_buf[..valid].chunks_exact(4) {
                sample_buf.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
        }

        if sample_buf.len() < YAMNET_WIN_SAMPLES {
            break;
        }

        // Only emit frames backed by full 15,600-sample windows mid-stream so every frame
        // aligns to exact `processed_samples + j * 7_680` with 0.000s cumulative drift.
        let keep_limit = if reached_eof {
            None
        } else {
            Some((sample_buf.len() - YAMNET_WIN_SAMPLES) / YAMNET_HOP_SAMPLES + 1)
        };
        let pushed = push_yamnet_chunk(&mut session, &sample_buf, keep_limit, &mut frames)?;
        if pushed == 0 || reached_eof {
            break;
        }
        let consumed = (pushed * YAMNET_HOP_SAMPLES).min(sample_buf.len());
        sample_buf.drain(..consumed);
        processed_samples += consumed;

        let frac = 0.08 + 0.72 * (processed_samples as f32 / total_samples.max(1) as f32).min(1.0);
        let _ = total_chunks;
        on_progress(frac, "Classifying singing vs speech (YAMNet)...");
    }

    Ok(frames)
}

fn fallback_energy_scores_from_cache(cache_path: &Path) -> Result<Vec<f32>, String> {
    let mut f = File::open(cache_path)
        .map_err(|e| format!("Cannot open audio cache {}: {e}", cache_path.display()))?;
    let win_bytes = 8_000 * 4;
    let mut buf = vec![0u8; win_bytes];
    let mut rms_list = Vec::new();
    loop {
        let mut filled = 0_usize;
        while filled < win_bytes {
            let n = f
                .read(&mut buf[filled..])
                .map_err(|e| format!("Audio cache read error: {e}"))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled < 4 {
            break;
        }
        let n_samples = filled / 4;
        let sum_sq: f32 = buf[..filled]
            .chunks_exact(4)
            .map(|b| {
                let s = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                s * s
            })
            .sum();
        rms_list.push((sum_sq / n_samples.max(1) as f32).sqrt());
    }
    if rms_list.is_empty() {
        return Ok(rms_list);
    }
    let mut sorted = rms_list.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p85 = sorted[(sorted.len() * 85) / 100].max(1e-4);
    for v in &mut rms_list {
        *v = (*v / p85).clamp(0.0, 1.0);
    }
    Ok(rms_list)
}

fn refine_edges_with_vad_cache(
    cache_path: &Path,
    intervals: &mut [(f64, f64, f32)],
    total_duration_secs: f64,
) -> Result<(), String> {
    let vad_path = model_dir(ModelId::SileroVad).join("silero_vad.onnx");
    let mut session = load_onnx_session(&vad_path)?;
    let input_names: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let is_v5 = input_names.iter().any(|n| n == "state");

    // Only extend song tails when Silero VAD catches soft singing past the music fadeout;
    // never trim ends backwards (that cuts off instrumental outros) or pull starts into chat.
    for (start, end, _) in intervals.iter_mut() {
        let e_win_start = (*end - 1.5).max(*start);
        let e_win_dur = ((*end + 2.5).min(total_duration_secs) - e_win_start).max(0.0);
        if let Ok(win_pcm) = read_pcm_16k_window(cache_path, e_win_start, e_win_dur)
            && let Some(last_active) =
                scan_vad_window(&mut session, is_v5, &win_pcm, e_win_start, 0.0, win_pcm.len(), false)
        {
            *end = (*end).max((last_active + 0.8).min(total_duration_secs));
        }
    }
    Ok(())
}

fn push_yamnet_chunk(
    session: &mut ort::session::Session,
    chunk: &[f32],
    keep_limit: Option<usize>,
    frames: &mut Vec<FrameScore>,
) -> Result<usize, String> {
    let arr = Array1::from_vec(chunk.to_vec());
    let tensor =
        TensorRef::from_array_view(arr.view()).map_err(|e| format!("YAMNet tensor error: {e}"))?;
    let outputs = session
        .run(ort::inputs![tensor])
        .map_err(|e| format!("YAMNet inference error: {e}"))?;
    let view = outputs[0]
        .try_extract_array::<f32>()
        .map_err(|e| format!("YAMNet output extract error: {e}"))?;
    let rows = view.shape().first().copied().unwrap_or(0);
    let cols = view.shape().get(1).copied().unwrap_or(0);
    let emit_rows = keep_limit.map_or(rows, |lim| rows.min(lim));
    if cols > YAMNET_MUSIC_IDX {
        for r in 0..emit_rows {
            let speech = view[[r, YAMNET_SPEECH_IDX]];
            let singing = view[[r, YAMNET_SINGING_IDX]];
            let music = view[[r, YAMNET_MUSIC_IDX]];
            let score =
                (music + singing * 1.15 - (speech - music).max(0.0) * 0.45).clamp(0.0, 1.0);
            let pure_speech = speech > 0.65 && music < 0.10;
            frames.push(FrameScore { score, pure_speech });
        }
    }
    Ok(emit_rows)
}

/// Detect song segments from 16 kHz mono audio using YAMNet (+ optional Silero VAD),
/// falling back to RMS energy segmentation if YAMNet is not installed yet.
#[cfg(test)]
pub fn detect_song_segments<F>(
    pcm_16k: &[f32],
    total_duration_secs: f64,
    cfg: &DetectionConfig,
    mut on_progress: F,
) -> Result<(Vec<SongSegment>, bool), String>
where
    F: FnMut(f32, &str),
{
    if pcm_16k.is_empty() || total_duration_secs <= 1.0 {
        return Ok((Vec::new(), false));
    }

    let (frames, frame_dt, used_ai) = if is_model_installed(ModelId::Yamnet) {
        on_progress(0.05, "Loading YAMNet...");
        let frames = run_yamnet_scores(pcm_16k, &mut on_progress)?;
        (frames, YAMNET_HOP_SECS, true)
    } else {
        on_progress(0.15, "YAMNet missing — running DSP fallback...");
        let probs = fallback_energy_scores(pcm_16k);
        let frames = probs
            .into_iter()
            .map(|score| FrameScore {
                score,
                pure_speech: false,
            })
            .collect();
        (frames, 0.5, false)
    };

    on_progress(0.82, "Smoothing song boundaries...");
    let raw_probs: Vec<f32> = frames.iter().map(|f| f.score).collect();
    let smoothed = smooth_probs(&raw_probs, 5);
    let speech_flags: Vec<bool> = frames.iter().map(|f| f.pure_speech).collect();
    let mut intervals = extract_intervals_with_speech(
        &smoothed,
        Some(&raw_probs),
        Some(&speech_flags),
        frame_dt,
        cfg,
        total_duration_secs,
    );

    if is_model_installed(ModelId::SileroVad) && !intervals.is_empty() {
        on_progress(0.90, "Refining edges with Silero VAD...");
        if let Ok(()) = refine_edges_with_vad(pcm_16k, &mut intervals, total_duration_secs) {
            // Best-effort edge refinement; keep intervals even if VAD fails
        }
    }

    let segments = intervals
        .into_iter()
        .enumerate()
        .map(|(i, (start, end, conf))| SongSegment {
            id: (i + 1) as u64,
            start_secs: start,
            end_secs: end,
            enabled: true,
            title: String::new(),
            artist: String::new(),
            detected_lang: String::new(),
            music_confidence: conf,
            id_confidence: 0.0,
            id_status: IdStatus::Unidentified,
            transcript: String::new(),
            candidates: Vec::new(),
        })
        .collect();

    on_progress(1.0, "Done");
    Ok((segments, used_ai))
}

#[cfg(test)]
fn run_yamnet_scores<F>(pcm_16k: &[f32], on_progress: &mut F) -> Result<Vec<FrameScore>, String>
where
    F: FnMut(f32, &str),
{
    let model_path = model_dir(ModelId::Yamnet).join("yamnet.onnx");
    let mut session = load_onnx_session(&model_path)?;

    let mut frames = Vec::new();
    let mut pos = 0_usize;

    while pos + YAMNET_WIN_SAMPLES <= pcm_16k.len() {
        let end = (pos + YAMNET_CHUNK_SAMPLES).min(pcm_16k.len());
        let chunk = &pcm_16k[pos..end];
        let is_last = end >= pcm_16k.len();
        let keep_limit = if is_last {
            None
        } else {
            Some((chunk.len() - YAMNET_WIN_SAMPLES) / YAMNET_HOP_SAMPLES + 1)
        };
        let pushed = push_yamnet_chunk(&mut session, chunk, keep_limit, &mut frames)?;
        if pushed == 0 || is_last {
            break;
        }
        pos += pushed * YAMNET_HOP_SAMPLES;

        let frac = 0.08 + 0.72 * (pos as f32 / pcm_16k.len().max(1) as f32).min(1.0);
        on_progress(frac, "Classifying singing vs speech (YAMNet)...");
    }

    Ok(frames)
}

#[cfg(test)]
fn fallback_energy_scores(pcm_16k: &[f32]) -> Vec<f32> {
    let win = 8_000; // 0.5s at 16 kHz
    let mut rms_list: Vec<f32> = pcm_16k
        .chunks(win)
        .map(|c| {
            let sum_sq: f32 = c.iter().map(|&x| x * x).sum();
            (sum_sq / c.len().max(1) as f32).sqrt()
        })
        .collect();

    if rms_list.is_empty() {
        return rms_list;
    }
    let mut sorted = rms_list.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p85 = sorted[(sorted.len() * 85) / 100].max(1e-4);
    for v in &mut rms_list {
        *v = (*v / p85).clamp(0.0, 1.0);
    }
    rms_list
}

fn smooth_probs(probs: &[f32], radius_half: usize) -> Vec<f32> {
    let half = radius_half / 2;
    (0..probs.len())
        .map(|i| {
            let start = i.saturating_sub(half);
            let end = (i + half + 1).min(probs.len());
            let sum: f32 = probs[start..end].iter().sum();
            sum / (end - start) as f32
        })
        .collect()
}

#[cfg(test)]
fn extract_intervals(
    probs: &[f32],
    dt: f64,
    cfg: &DetectionConfig,
    total_duration_secs: f64,
) -> Vec<(f64, f64, f32)> {
    extract_intervals_with_speech(probs, None, None, dt, cfg, total_duration_secs)
}

fn extract_intervals_with_speech(
    probs: &[f32],
    raw_probs: Option<&[f32]>,
    pure_speech: Option<&[bool]>,
    dt: f64,
    cfg: &DetectionConfig,
    total_duration_secs: f64,
) -> Vec<(f64, f64, f32)> {
    struct Span {
        start_idx: usize,
        end_idx: usize,
        start_t: f64,
        end_t: f64,
        conf: f32,
    }

    // Hysteresis prevents soft bridges/outros from cutting songs short while keeping
    // the entry threshold strict enough to reject chat false positives.
    let enter_th = cfg.music_threshold;
    let exit_th = (cfg.music_threshold * 0.40).min(0.16);
    let exit_hold_frames = if dt > 0.0 {
        (4.0 / dt).round().max(1.0) as usize
    } else {
        1
    };

    let mut raw: Vec<Span> = Vec::new();
    let mut active_start: Option<usize> = None;
    let mut low_run = 0_usize;
    let mut sum_p = 0.0_f32;
    let mut count = 0_usize;

    for (i, &p) in probs.iter().enumerate() {
        if let Some(s) = active_start {
            if p >= exit_th {
                low_run = 0;
                sum_p += p;
                count += 1;
            } else {
                low_run += 1;
                if low_run >= exit_hold_frames {
                    let end_idx = i.saturating_sub(low_run);
                    let end_t = ((end_idx + 1) as f64 * dt).min(total_duration_secs);
                    raw.push(Span {
                        start_idx: s,
                        end_idx,
                        start_t: s as f64 * dt,
                        end_t,
                        conf: sum_p / count.max(1) as f32,
                    });
                    active_start = None;
                    low_run = 0;
                }
            }
        } else if p >= enter_th {
            active_start = Some(i);
            low_run = 0;
            sum_p = p;
            count = 1;
        }
    }
    if let Some(s) = active_start {
        let end_idx = probs.len().saturating_sub(1 + low_run);
        let end_t = ((end_idx + 1) as f64 * dt).min(total_duration_secs);
        raw.push(Span {
            start_idx: s,
            end_idx,
            start_t: s as f64 * dt,
            end_t,
            conf: sum_p / count.max(1) as f32,
        });
    }

    // Merge spans separated by instrumental/breath gaps, but refuse to merge across
    // gaps dominated by pure talking (>= 2.8s of speech with no music).
    let mut merged: Vec<Span> = Vec::new();
    for seg in raw {
        if let Some(last) = merged.last_mut()
            && seg.start_t - last.end_t <= cfg.max_gap_secs
        {
            let blocked_by_speech = if let Some(flags) = pure_speech {
                let gap_start = (last.end_idx + 1).min(flags.len());
                let gap_end = seg.start_idx.min(flags.len());
                let speech_frames = flags[gap_start..gap_end].iter().filter(|&&x| x).count();
                speech_frames as f64 * dt >= 2.8
            } else {
                false
            };
            if !blocked_by_speech {
                let d1 = (last.end_t - last.start_t).max(0.1) as f32;
                let d2 = (seg.end_t - seg.start_t).max(0.1) as f32;
                last.conf = (last.conf * d1 + seg.conf * d2) / (d1 + d2);
                last.end_idx = seg.end_idx;
                last.end_t = seg.end_t;
                continue;
            }
        }
        merged.push(seg);
    }

    // Split unusually long fused blocks (> 420s) at their deepest internal valley
    let mut split_intervals: Vec<(f64, f64, f32)> = Vec::new();
    for seg in merged {
        split_long_block(probs, dt, cfg, (seg.start_t, seg.end_t, seg.conf), &mut split_intervals);
    }

    // Filter out brief fragments and apply smart edge padding (clamp start padding before pure speech)
    split_intervals
        .into_iter()
        .filter(|(s, e, _)| (e - s) >= cfg.min_song_secs)
        .map(|(s, e, c)| {
            let mut pad_s = cfg.edge_padding_secs;
            if let (Some(flags), Some(raw)) = (pure_speech, raw_probs)
                && dt > 0.0
            {
                let s_idx = (s / dt).round() as usize;
                let lo = ((s - cfg.edge_padding_secs).max(0.0) / dt).floor() as usize;
                for k in lo..s_idx.min(flags.len()) {
                    if flags[k] && raw[k] < 0.10 {
                        let speech_end = (k + 1) as f64 * dt;
                        pad_s = pad_s.min((s - speech_end).max(0.3));
                    }
                }
            }
            let padded_s = (s - pad_s).max(0.0);
            let padded_e = (e + cfg.edge_padding_secs).min(total_duration_secs);
            (padded_s, padded_e, c)
        })
        .collect()
}

/// Recursively split blocks longer than 420s (~7m) if there is a clear dip in music/singing
/// near the interior (e.g. two songs sung back-to-back without enough pure speech to separate them).
fn split_long_block(
    probs: &[f32],
    dt: f64,
    cfg: &DetectionConfig,
    seg: (f64, f64, f32),
    out: &mut Vec<(f64, f64, f32)>,
) {
    const MAX_SINGLE_SONG_SECS: f64 = 420.0;
    let dur = seg.1 - seg.0;
    if dur <= MAX_SINGLE_SONG_SECS || dt <= 0.0 {
        out.push(seg);
        return;
    }

    let min_margin = cfg.min_song_secs.max(70.0);
    let search_start = ((seg.0 + min_margin) / dt).ceil() as usize;
    let search_end = ((seg.1 - min_margin) / dt).floor() as usize;
    if search_end <= search_start + 4 || search_end >= probs.len() {
        out.push(seg);
        return;
    }

    // Look for lowest 4-second (~8-frame) moving average inside the middle region
    let win = (4.0 / dt).round().max(3.0) as usize;
    let mut best_idx = None;
    let mut best_avg = f32::INFINITY;
    for i in search_start..=(search_end.saturating_sub(win)) {
        let avg: f32 = probs[i..i + win].iter().sum::<f32>() / win as f32;
        if avg < best_avg {
            best_avg = avg;
            best_idx = Some(i + win / 2);
        }
    }

    // Only split if there is a noticeable valley relative to the block's average music confidence
    if let Some(mid_idx) = best_idx
        && best_avg < (seg.2 - 0.25).max(0.22)
    {
        let split_t = mid_idx as f64 * dt;
        split_long_block(probs, dt, cfg, (seg.0, split_t - 0.5, seg.2), out);
        split_long_block(probs, dt, cfg, (split_t + 0.5, seg.1, seg.2), out);
    } else {
        out.push(seg);
    }
}

#[cfg(test)]
pub fn refine_edges_with_vad(
    pcm_16k: &[f32],
    intervals: &mut [(f64, f64, f32)],
    total_duration_secs: f64,
) -> Result<(), String> {
    let vad_path = model_dir(ModelId::SileroVad).join("silero_vad.onnx");
    let mut session = load_onnx_session(&vad_path)?;
    let input_names: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let is_v5 = input_names.iter().any(|n| n == "state");

    // Only extend song tails if Silero VAD catches soft singing past the music fadeout
    for (start, end, _) in intervals.iter_mut() {
        let e_win_start = (*end - 1.5).max(*start);
        let e_win_end = (*end + 2.5).min(total_duration_secs);
        let s2 = ((e_win_start * 16_000.0) as usize).min(pcm_16k.len());
        let e2 = ((e_win_end * 16_000.0) as usize).min(pcm_16k.len());
        if e2 > s2 + 512
            && let Some(last_active) = scan_vad_window(
                &mut session,
                is_v5,
                &pcm_16k[s2..e2],
                e_win_start,
                0.0,
                e2 - s2,
                false,
            )
        {
            *end = (*end).max((last_active + 0.8).min(total_duration_secs));
        }
    }
    Ok(())
}

fn scan_vad_window(
    session: &mut ort::session::Session,
    is_v5: bool,
    pcm_slice: &[f32],
    base_time_secs: f64,
    _unused: f64,
    sample_len: usize,
    find_first: bool,
) -> Option<f64> {
    let e_idx = sample_len.min(pcm_slice.len());
    if e_idx <= 512 {
        return None;
    }

    let step = 512;
    let mut state = Array3::<f32>::zeros((2, 1, 128));
    let mut h = Array3::<f32>::zeros((2, 1, 64));
    let mut c = Array3::<f32>::zeros((2, 1, 64));
    let sr = Array1::from_vec(vec![16_000_i64]);

    let mut result_time: Option<f64> = None;

    for (k, frame) in pcm_slice[..e_idx].chunks_exact(step).enumerate() {
        let input = Array2::from_shape_vec((1, step), frame.to_vec()).ok()?;
        let t_in = TensorRef::from_array_view(input.view()).ok()?;
        let t_sr = TensorRef::from_array_view(sr.view()).ok()?;

        let prob = if is_v5 {
            let t_state = TensorRef::from_array_view(state.view()).ok()?;
            let out = session
                .run(ort::inputs!["input" => t_in, "state" => t_state, "sr" => t_sr])
                .ok()?;
            let p = out[0]
                .try_extract_array::<f32>()
                .ok()?
                .iter()
                .next()
                .copied()?;
            if let Ok(next_s) = out[1].try_extract_array::<f32>()
                && next_s.shape() == [2, 1, 128]
            {
                state = next_s.to_owned().into_dimensionality().ok()?;
            }
            p
        } else {
            let t_h = TensorRef::from_array_view(h.view()).ok()?;
            let t_c = TensorRef::from_array_view(c.view()).ok()?;
            let out = session
                .run(ort::inputs!["input" => t_in, "sr" => t_sr, "h" => t_h, "c" => t_c])
                .ok()?;
            let p = out[0]
                .try_extract_array::<f32>()
                .ok()?
                .iter()
                .next()
                .copied()?;
            if let Ok(nh) = out[1].try_extract_array::<f32>()
                && let Ok(nc) = out[2].try_extract_array::<f32>()
            {
                h = nh.to_owned().into_dimensionality().ok()?;
                c = nc.to_owned().into_dimensionality().ok()?;
            }
            p
        };

        if prob >= 0.35 {
            let t = base_time_secs + (k * step) as f64 / 16_000.0;
            if find_first {
                return Some(t);
            }
            result_time = Some(t + step as f64 / 16_000.0);
        }
    }
    result_time
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_short_gaps_and_drops_tiny_clips() {
        let mut probs = vec![0.05; 300]; // 150s at 0.5s
        // Song 1: 10s..40s, brief 5s instrumental gap, 45s..95s
        for p in &mut probs[20..80] {
            *p = 0.85;
        }
        for p in &mut probs[90..190] {
            *p = 0.80;
        }
        // Tiny alert: 110s..120s (10s < 45s)
        for p in &mut probs[220..240] {
            *p = 0.90;
        }

        let cfg = DetectionConfig::default();
        let intervals = extract_intervals(&probs, 0.5, &cfg, 150.0);
        assert_eq!(intervals.len(), 1);
        assert!(intervals[0].0 <= 10.0);
        assert!(intervals[0].1 >= 95.0);
    }

    #[test]
    fn hysteresis_keeps_soft_bridges_and_speech_blocks_cross_song_merge() {
        // 300s at 0.5s = 600 frames
        let mut probs = vec![0.02; 600];
        let mut flags = vec![false; 600];
        // Song 1: 10s..110s with a soft 2.5s bridge at 55..57.5s holding >= exit_th (0.20)
        for p in &mut probs[20..220] {
            *p = 0.80;
        }
        for p in &mut probs[110..115] {
            *p = 0.20;
        }
        // Talking gap: 112s..118s (6s <= max_gap 14s, but pure speech!)
        for f in &mut flags[224..236] {
            *f = true;
        }
        // Song 2: 120s..200s
        for p in &mut probs[240..400] {
            *p = 0.85;
        }

        let cfg = DetectionConfig::default();
        let intervals = extract_intervals_with_speech(&probs, Some(&probs), Some(&flags), 0.5, &cfg, 300.0);
        assert_eq!(intervals.len(), 2, "speech gap should separate Song 1 and Song 2");
        assert!(intervals[0].1 >= 109.0 && intervals[0].1 <= 113.0);
        assert!(intervals[1].0 >= 118.0 && intervals[1].0 <= 120.5);
    }
}
