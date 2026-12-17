use crate::ai::load_onnx_session_with_gpu_device;
use crate::models::model_dir;
use crate::types::ModelId;
use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;
use rustfft::{FftPlanner, num_complex::Complex};
use std::f32::consts::PI;

/// Open a Kim Vocal 2 ONNX session once for batch reuse, preferring GPU (`WebGPU/Vulkan`) when `use_gpu` is true.
#[cfg(test)]
pub fn load_kim_vocal_session() -> Result<(Session, &'static str), String> {
    load_kim_vocal_session_with_mode(true)
}

pub fn load_kim_vocal_session_with_mode(use_gpu: bool) -> Result<(Session, &'static str), String> {
    load_kim_vocal_session_with_device(use_gpu, None)
}

/// Open a Kim Vocal 2 ONNX session targeting a specific Vulkan GPU index when `use_gpu` is true.
pub fn load_kim_vocal_session_with_device(
    use_gpu: bool,
    preferred_gpu_id: Option<i32>,
) -> Result<(Session, &'static str), String> {
    let model_path = model_dir(ModelId::KimVocal2).join("Kim_Vocal_2.onnx");
    load_onnx_session_with_gpu_device(&model_path, use_gpu, preferred_gpu_id)
}

/// Inspect Kim Vocal 2 ONNX tensor `(dim_f, dim_t)` dimensions.
pub fn kim_model_dims(session: &Session) -> Result<(usize, usize), String> {
    let input = session
        .inputs()
        .first()
        .ok_or_else(|| "Kim Vocal 2 model has no inputs".to_string())?;
    Ok(match input.dtype().tensor_shape() {
        Some(shape) if shape.len() == 4 => {
            let f = usize::try_from(shape[2]).unwrap_or(3072);
            let t = usize::try_from(shape[3]).unwrap_or(256);
            (f, t)
        }
        _ => (3072, 256),
    })
}

/// Compute MDX-Net STFT spectrogram chunks on CPU (thread-safe, zero GPU dependency).
pub fn compute_mdx_spectrograms(
    left_44k: &[f32],
    right_44k: &[f32],
    dim_f: usize,
    dim_t: usize,
) -> (Vec<Array4<f32>>, usize) {
    let n_fft = dim_f * 2;
    let hop = 1024_usize;
    let chunk_samples = hop * (dim_t - 1);
    let len = left_44k.len().min(right_44k.len());
    if len == 0 {
        return (Vec::new(), 0);
    }

    let window = hann_window(n_fft);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);

    let mut specs = Vec::new();
    let mut pos = 0_usize;
    while pos < len {
        let end = (pos + chunk_samples + n_fft).min(len);
        let l_slice = &left_44k[pos..end];
        let r_slice = &right_44k[pos..end];

        let mut spec = Array4::<f32>::zeros((1, 4, dim_f, dim_t));
        for t in 0..dim_t {
            let frame_start = t * hop;
            stft_frame(l_slice, frame_start, n_fft, &window, &*fft, |f, c| {
                if f < dim_f {
                    spec[[0, 0, f, t]] = c.re;
                    spec[[0, 1, f, t]] = c.im;
                }
            });
            stft_frame(r_slice, frame_start, n_fft, &window, &*fft, |f, c| {
                if f < dim_f {
                    spec[[0, 2, f, t]] = c.re;
                    spec[[0, 3, f, t]] = c.im;
                }
            });
        }
        specs.push(spec);
        pos += chunk_samples;
    }
    (specs, len)
}

/// Run Kim Vocal 2 ONNX inference on precomputed STFT spectrograms, iSTFT, and downsample to 16 kHz mono.
pub fn run_kim_on_spectrograms(
    session: &mut Session,
    specs: &[Array4<f32>],
    raw_len: usize,
    dim_f: usize,
    dim_t: usize,
) -> Result<Vec<f32>, String> {
    if raw_len == 0 || specs.is_empty() {
        return Ok(Vec::new());
    }
    let n_fft = dim_f * 2;
    let hop = 1024_usize;
    let chunk_samples = hop * (dim_t - 1);

    let window = hann_window(n_fft);
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(n_fft);

    let total_out_len = raw_len + chunk_samples + n_fft;
    let mut out_left = vec![0.0_f32; total_out_len];
    let mut out_right = vec![0.0_f32; total_out_len];
    let mut norm = vec![0.0_f32; total_out_len];

    for (chunk_idx, spec) in specs.iter().enumerate() {
        let pos = chunk_idx * chunk_samples;
        let tensor = TensorRef::from_array_view(spec.view())
            .map_err(|e| format!("MDX-Net tensor error: {e}"))?;
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| format!("MDX-Net inference error: {e}"))?;
        let out_spec = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| format!("MDX-Net output extract error: {e}"))?;

        for t in 0..dim_t {
            let out_pos = pos + t * hop;
            istft_add(
                n_fft,
                dim_f,
                &window,
                &*ifft,
                |f| Complex::new(out_spec[[0, 0, f, t]], out_spec[[0, 1, f, t]]),
                &mut out_left[out_pos..out_pos + n_fft],
            );
            istft_add(
                n_fft,
                dim_f,
                &window,
                &*ifft,
                |f| Complex::new(out_spec[[0, 2, f, t]], out_spec[[0, 3, f, t]]),
                &mut out_right[out_pos..out_pos + n_fft],
            );
            for i in 0..n_fft {
                norm[out_pos + i] += window[i] * window[i];
            }
        }
    }

    // Mix isolated stereo vocals to mono 44.1 kHz, then linear-resample to 16 kHz
    let mut mono_44k = Vec::with_capacity(raw_len);
    for i in 0..raw_len {
        let w = norm[i].max(1e-6);
        let l = out_left[i] / w;
        let r = out_right[i] / w;
        mono_44k.push(0.5 * (l + r));
    }

    Ok(resample_linear(&mono_44k, 44_100, 16_000))
}

/// Isolate vocals from a 44.1 kHz stereo window using Kim Vocal 2 (MDX-Net ONNX),
/// then downsample to 16 kHz mono for Whisper transcription.
#[cfg(test)]
pub fn isolate_vocals_to_16k(left_44k: &[f32], right_44k: &[f32]) -> Result<Vec<f32>, String> {
    let (mut session, _) = load_kim_vocal_session()?;
    isolate_vocals_with_session(&mut session, left_44k, right_44k)
}

/// Isolate vocals using an already-loaded `Kim_Vocal_2.onnx` session (avoids reloading ONNX graph per window).
#[cfg(test)]
pub fn isolate_vocals_with_session(
    session: &mut Session,
    left_44k: &[f32],
    right_44k: &[f32],
) -> Result<Vec<f32>, String> {
    let (dim_f, dim_t) = kim_model_dims(session)?;
    let (specs, len) = compute_mdx_spectrograms(left_44k, right_44k, dim_f, dim_t);
    run_kim_on_spectrograms(session, &specs, len, dim_f, dim_t)
}

fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n as f32).cos()))
        .collect()
}

fn stft_frame<F>(
    samples: &[f32],
    offset: usize,
    n_fft: usize,
    window: &[f32],
    fft: &dyn rustfft::Fft<f32>,
    mut emit: F,
) where
    F: FnMut(usize, Complex<f32>),
{
    let mut buf = vec![Complex::new(0.0_f32, 0.0); n_fft];
    for i in 0..n_fft {
        let s = samples.get(offset + i).copied().unwrap_or(0.0);
        buf[i].re = s * window[i];
    }
    fft.process(&mut buf);
    for (f, &c) in buf.iter().take(n_fft / 2).enumerate() {
        emit(f, c);
    }
}

fn istft_add<G>(
    n_fft: usize,
    dim_f: usize,
    window: &[f32],
    ifft: &dyn rustfft::Fft<f32>,
    get_bin: G,
    dest: &mut [f32],
) where
    G: Fn(usize) -> Complex<f32>,
{
    let mut buf = vec![Complex::new(0.0_f32, 0.0); n_fft];
    for f in 0..dim_f.min(n_fft / 2) {
        let c = get_bin(f);
        buf[f] = c;
        if f > 0 {
            buf[n_fft - f] = c.conj();
        }
    }
    ifft.process(&mut buf);
    let scale = 1.0 / n_fft as f32;
    for i in 0..n_fft {
        dest[i] += buf[i].re * scale * window[i];
    }
}

fn resample_linear(input: &[f32], from_hz: usize, to_hz: usize) -> Vec<f32> {
    if input.is_empty() || from_hz == to_hz {
        return input.to_vec();
    }
    let ratio = from_hz as f64 / to_hz as f64;
    let out_len = ((input.len() as f64) / ratio).floor() as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos.floor() as usize;
            let frac = (pos - idx as f64) as f32;
            let a = input[idx];
            let b = input.get(idx + 1).copied().unwrap_or(a);
            a + (b - a) * frac
        })
        .collect()
}
