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
const YAMNET_SPEECH_IDX: usize = 0;
const YAMNET_SINGING_IDX: usize = 27;
const YAMNET_MUSIC_IDX: usize = 132;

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

    let (frame_probs, frame_dt, used_ai) = if is_model_installed(ModelId::Yamnet) {
        on_progress(0.05, "Loading YAMNet...");
        let probs = run_yamnet_scores_from_cache(cache_path, total_bytes, &mut on_progress)?;
        (probs, YAMNET_HOP_SECS, true)
    } else {
        on_progress(0.15, "YAMNet missing — running DSP fallback...");
        let probs = fallback_energy_scores_from_cache(cache_path)?;
        (probs, 0.5, false)
    };

    on_progress(0.82, "Smoothing song boundaries...");
    let smoothed = smooth_probs(&frame_probs, 5);
    let mut intervals = extract_intervals(&smoothed, frame_dt, cfg, total_duration_secs);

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
) -> Result<Vec<f32>, String>
where
    F: FnMut(f32, &str),
{
    let model_path = model_dir(ModelId::Yamnet).join("yamnet.onnx");
    let mut session = load_onnx_session(&model_path)?;
    let mut f = File::open(cache_path)
        .map_err(|e| format!("Cannot open audio cache {}: {e}", cache_path.display()))?;

    let chunk_samples = 16_000 * 30;
    let chunk_bytes = chunk_samples * 4;
    let total_chunks = (total_bytes as usize).div_ceil(chunk_bytes).max(1);
    let mut raw = vec![0u8; chunk_bytes];
    let mut scores = Vec::new();
    let mut idx = 0_usize;

    loop {
        let mut filled = 0_usize;
        while filled < chunk_bytes {
            let n = f
                .read(&mut raw[filled..])
                .map_err(|e| format!("Audio cache read error: {e}"))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled < 16_000 * 4 {
            break;
        }
        let chunk: Vec<f32> = raw[..filled]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        push_yamnet_chunk(&mut session, &chunk, &mut scores)?;
        idx += 1;
        let frac = 0.08 + 0.72 * (idx as f32 / total_chunks as f32).min(1.0);
        on_progress(frac, "Classifying singing vs speech (YAMNet)...");
    }

    Ok(scores)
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

    for (start, end, _) in intervals.iter_mut() {
        let s_win_start = (*start - 2.0).max(0.0);
        let s_win_dur = ((*start + 6.0).min(*end) - s_win_start).max(0.0);
        if let Ok(win_pcm) = read_pcm_16k_window(cache_path, s_win_start, s_win_dur)
            && let Some(first_active) =
                scan_vad_window(&mut session, is_v5, &win_pcm, s_win_start, 0.0, win_pcm.len(), true)
        {
            *start = (first_active - 0.5).max(0.0);
        }

        let e_win_start = (*end - 6.0).max(*start);
        let e_win_dur = ((*end + 2.0).min(total_duration_secs) - e_win_start).max(0.0);
        if let Ok(win_pcm) = read_pcm_16k_window(cache_path, e_win_start, e_win_dur)
            && let Some(last_active) =
                scan_vad_window(&mut session, is_v5, &win_pcm, e_win_start, 0.0, win_pcm.len(), false)
        {
            *end = (last_active + 0.8).min(total_duration_secs);
        }
    }
    Ok(())
}

fn push_yamnet_chunk(
    session: &mut ort::session::Session,
    chunk: &[f32],
    scores: &mut Vec<f32>,
) -> Result<(), String> {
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
    if cols > YAMNET_MUSIC_IDX {
        for r in 0..rows {
            let speech = view[[r, YAMNET_SPEECH_IDX]];
            let singing = view[[r, YAMNET_SINGING_IDX]];
            let music = view[[r, YAMNET_MUSIC_IDX]];
            let combined =
                (music + singing * 1.15 - (speech - music).max(0.0) * 0.45).clamp(0.0, 1.0);
            scores.push(combined);
        }
    }
    Ok(())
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

    let (frame_probs, frame_dt, used_ai) = if is_model_installed(ModelId::Yamnet) {
        on_progress(0.05, "Loading YAMNet...");
        let probs = run_yamnet_scores(pcm_16k, &mut on_progress)?;
        (probs, YAMNET_HOP_SECS, true)
    } else {
        on_progress(0.15, "YAMNet missing — running DSP fallback...");
        let probs = fallback_energy_scores(pcm_16k);
        (probs, 0.5, false)
    };

    on_progress(0.82, "Smoothing song boundaries...");
    let smoothed = smooth_probs(&frame_probs, 5);
    let mut intervals = extract_intervals(&smoothed, frame_dt, cfg, total_duration_secs);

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
fn run_yamnet_scores<F>(pcm_16k: &[f32], on_progress: &mut F) -> Result<Vec<f32>, String>
where
    F: FnMut(f32, &str),
{
    let model_path = model_dir(ModelId::Yamnet).join("yamnet.onnx");
    let mut session = load_onnx_session(&model_path)?;

    // Process in 30-second chunks so memory stays bounded even on 5-hour streams
    let chunk_samples = 16_000 * 30;
    let total_chunks = pcm_16k.len().div_ceil(chunk_samples).max(1);
    let mut scores = Vec::new();

    for (idx, chunk) in pcm_16k.chunks(chunk_samples).enumerate() {
        if chunk.len() < 16_000 {
            break;
        }
        push_yamnet_chunk(&mut session, chunk, &mut scores)?;

        let frac = 0.08 + 0.72 * ((idx + 1) as f32 / total_chunks as f32);
        on_progress(frac, "Classifying singing vs speech (YAMNet)...");
    }

    Ok(scores)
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

fn extract_intervals(
    probs: &[f32],
    dt: f64,
    cfg: &DetectionConfig,
    total_duration_secs: f64,
) -> Vec<(f64, f64, f32)> {
    let mut raw: Vec<(f64, f64, f32)> = Vec::new();
    let mut active_start: Option<usize> = None;
    let mut sum_p = 0.0_f32;
    let mut count = 0_usize;

    for (i, &p) in probs.iter().enumerate() {
        if p >= cfg.music_threshold {
            if active_start.is_none() {
                active_start = Some(i);
                sum_p = 0.0;
                count = 0;
            }
            sum_p += p;
            count += 1;
        } else if let Some(s) = active_start.take() {
            raw.push((s as f64 * dt, i as f64 * dt, sum_p / count.max(1) as f32));
        }
    }
    if let Some(s) = active_start {
        raw.push((
            s as f64 * dt,
            (probs.len() as f64 * dt).min(total_duration_secs),
            sum_p / count.max(1) as f32,
        ));
    }

    // Merge spans separated by short instrumental/breath gaps
    let mut merged: Vec<(f64, f64, f32)> = Vec::new();
    for seg in raw {
        if let Some(last) = merged.last_mut()
            && seg.0 - last.1 <= cfg.max_gap_secs
        {
            let d1 = (last.1 - last.0).max(0.1) as f32;
            let d2 = (seg.1 - seg.0).max(0.1) as f32;
            last.2 = (last.2 * d1 + seg.2 * d2) / (d1 + d2);
            last.1 = seg.1;
            continue;
        }
        merged.push(seg);
    }

    // Split unusually long fused blocks (> 290s) at their deepest internal singing/music valley
    let mut split_intervals: Vec<(f64, f64, f32)> = Vec::new();
    for seg in merged {
        split_long_block(probs, dt, cfg, seg, &mut split_intervals);
    }

    // Filter out brief fragments and apply edge padding
    split_intervals
        .into_iter()
        .filter(|(s, e, _)| (e - s) >= cfg.min_song_secs)
        .map(|(s, e, c)| {
            let padded_s = (s - cfg.edge_padding_secs).max(0.0);
            let padded_e = (e + cfg.edge_padding_secs).min(total_duration_secs);
            (padded_s, padded_e, c)
        })
        .collect()
}

/// Recursively split blocks longer than 290s (~4m50s) if there is a clear dip in music/singing
/// near the interior (e.g. two songs sung back-to-back with only a short ~15s chat between them).
fn split_long_block(
    probs: &[f32],
    dt: f64,
    cfg: &DetectionConfig,
    seg: (f64, f64, f32),
    out: &mut Vec<(f64, f64, f32)>,
) {
    const MAX_SINGLE_SONG_SECS: f64 = 290.0;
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
        && best_avg < (seg.2 - 0.18).max(cfg.music_threshold + 0.14)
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

    // Trim silence within +/- 4 seconds around each detected edge
    for (start, end, _) in intervals.iter_mut() {
        let s_win_start = (*start - 2.0).max(0.0);
        let s_win_end = (*start + 6.0).min(*end);
        let s_idx = ((s_win_start * 16_000.0) as usize).min(pcm_16k.len());
        let e_idx = ((s_win_end * 16_000.0) as usize).min(pcm_16k.len());
        if e_idx > s_idx + 512
            && let Some(first_active) = scan_vad_window(
                &mut session,
                is_v5,
                &pcm_16k[s_idx..e_idx],
                s_win_start,
                0.0,
                e_idx - s_idx,
                true,
            )
        {
            *start = (first_active - 0.5).max(0.0);
        }

        let e_win_start = (*end - 6.0).max(*start);
        let e_win_end = (*end + 2.0).min(total_duration_secs);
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
            *end = (last_active + 0.8).min(total_duration_secs);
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
}
