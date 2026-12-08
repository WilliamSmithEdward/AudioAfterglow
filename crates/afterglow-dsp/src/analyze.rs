use crate::error::DspResult;
use crate::io::{fingerprint_buffer, load_audio};
use afterglow_core::{SourceStems, SourceTrack, SourceTrackMeta, StereoBuffer};
use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::TAU;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct AnalyzeConfig {
    pub snip_secs: f32,
    pub snip_start_secs: Option<f32>,
}

impl Default for AnalyzeConfig {
    fn default() -> Self {
        Self {
            snip_secs: 14.0,
            snip_start_secs: None,
        }
    }
}

pub fn analyze_file(id: usize, path: &Path, cfg: &AnalyzeConfig) -> DspResult<SourceTrack> {
    let full_audio = load_audio(path)?;
    Ok(analyze_buffer(id, full_audio, cfg))
}

pub fn analyze_buffer(id: usize, mut full_audio: StereoBuffer, cfg: &AnalyzeConfig) -> SourceTrack {
    // Normalize input gently to a clean reference headroom without coloring dynamics.
    let pk = full_audio.peak();
    if pk > 1e-6 && (pk > 0.99 || pk < 0.25) {
        let scale = 0.94 / pk;
        for s in &mut full_audio.left {
            *s *= scale;
        }
        for s in &mut full_audio.right {
            *s *= scale;
        }
    }

    let sr = full_audio.sample_rate;
    let total_frames = full_audio.len();
    let fingerprint = fingerprint_buffer(&full_audio);

    let snip_len_frames = ((cfg.snip_secs * sr as f32).round() as usize)
        .min(total_frames)
        .max(sr.min(total_frames as u32) as usize);

    let mono_full = full_audio.mono_mix();
    let snip_start_frame = if let Some(start_s) = cfg.snip_start_secs {
        let f = (start_s.max(0.0) * sr as f32).round() as usize;
        f.min(total_frames.saturating_sub(snip_len_frames))
    } else {
        select_most_active_snip(&mono_full, sr, snip_len_frames)
    };

    let mut snip_buf = full_audio.slice(snip_start_frame, snip_len_frames);
    snip_buf.apply_edge_fades(12.0);

    // Analyze rhythmic DNA (onsets + BPM) and harmonic DNA (chroma + key + scale) on the active snip
    // (or full track for BPM stability when track is long).
    let mono_snip = snip_buf.mono_mix();
    let (bpm, onset_frames, beat_frames) = estimate_rhythm(&mono_snip, sr);
    let (chroma_profile, key_root, dominant_scale) = estimate_chroma_and_scale(&mono_snip, sr);

    // Precompute HPSS harmonic & percussive stems for the snip (and half-rate fast stems for Tier-1 fuzzing).
    let snip_stems = compute_hpss_stems(&snip_buf);
    let fast_stems = snip_stems.downsample_half();

    let meta = SourceTrackMeta {
        id,
        fingerprint,
        sample_rate: sr,
        total_frames,
        duration_secs: full_audio.duration_secs(),
        bpm,
        beat_frames,
        onset_frames,
        chroma_profile,
        key_root,
        dominant_scale,
        snip_start_frame,
        snip_len_frames,
    };

    SourceTrack {
        meta,
        full_audio,
        snip_stems,
        fast_stems,
    }
}

/// Choose the most musically energetic + dynamic window (avoiding silent intros/outros).
fn select_most_active_snip(mono: &[f32], sr: u32, snip_len: usize) -> usize {
    if mono.len() <= snip_len {
        return 0;
    }
    let step = (sr as usize / 2).max(1);
    let mut best_start = 0usize;
    let mut best_score = -1.0f32;

    // Avoid starting right at t=0 or very end if track is long enough.
    let margin = if mono.len() > snip_len * 3 {
        mono.len() / 12
    } else {
        0
    };
    let max_start = mono.len().saturating_sub(snip_len).saturating_sub(margin);
    let start_lo = margin.min(max_start);

    let mut pos = start_lo;
    while pos <= max_start {
        let seg = &mono[pos..pos + snip_len];
        // Compute energy and short-window energy variance (rewards active musical sections over static pads/silence).
        let block = (sr as usize / 10).max(1);
        let mut block_rms = Vec::new();
        let mut idx = 0;
        while idx + block <= seg.len() {
            let mut sum = 0.0f64;
            for &s in &seg[idx..idx + block] {
                sum += (s as f64) * (s as f64);
            }
            block_rms.push((sum / block as f64).sqrt() as f32);
            idx += block;
        }
        if !block_rms.is_empty() {
            let mean = block_rms.iter().sum::<f32>() / block_rms.len() as f32;
            let var = block_rms
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f32>()
                / block_rms.len() as f32;
            let std = var.sqrt();
            // Reward strong presence + rhythmic movement.
            let score = mean * 0.75 + std * 1.1;
            if score > best_score {
                best_score = score;
                best_start = pos;
            }
        }
        pos += step;
    }
    best_start
}

/// Estimate BPM, onset frames, and beat grid using half-wave spectral flux + comb autocorrelation.
fn estimate_rhythm(mono: &[f32], sr: u32) -> (f32, Vec<usize>, Vec<usize>) {
    let fft_size = 1024usize;
    let hop = 256usize;
    if mono.len() < fft_size * 2 {
        return (110.0, vec![0], vec![0]);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let window: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / fft_size as f32).cos())
        .collect();

    let num_frames = (mono.len() - fft_size) / hop + 1;
    let mut prev_mag = vec![0.0f32; fft_size / 2 + 1];
    let mut flux = Vec::with_capacity(num_frames);
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];

    for f in 0..num_frames {
        let start = f * hop;
        for i in 0..fft_size {
            buf[i] = Complex::new(mono[start + i] * window[i], 0.0);
        }
        fft.process(&mut buf);
        let mut frame_flux = 0.0f32;
        for k in 1..=fft_size / 2 {
            let mag = (buf[k].re * buf[k].re + buf[k].im * buf[k].im).sqrt().ln_1p();
            let diff = mag - prev_mag[k];
            if diff > 0.0 {
                frame_flux += diff;
            }
            prev_mag[k] = mag;
        }
        flux.push(frame_flux);
    }

    // Normalize flux & pick local onset peaks.
    let mean_flux = flux.iter().sum::<f32>() / flux.len().max(1) as f32;
    let mut centered: Vec<f32> = flux.iter().map(|&v| (v - mean_flux).max(0.0)).collect();
    let max_c = centered.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    for v in &mut centered {
        *v /= max_c;
    }

    let min_gap_frames = ((0.09 * sr as f32) / hop as f32).round() as usize;
    let mut onset_frames = Vec::new();
    let mut last_onset = 0usize;
    for i in 2..centered.len().saturating_sub(2) {
        let v = centered[i];
        if v > 0.16
            && v >= centered[i - 1]
            && v >= centered[i + 1]
            && v >= centered[i - 2]
            && v >= centered[i + 2]
            && (onset_frames.is_empty() || i - last_onset >= min_gap_frames)
        {
            onset_frames.push(i * hop);
            last_onset = i;
        }
    }
    if onset_frames.is_empty() {
        onset_frames.push(0);
    }

    // Autocorrelation over BPM 68..168 with soft Gaussian prior centered at 112 BPM.
    let fps = sr as f32 / hop as f32;
    let mut best_bpm = 110.0f32;
    let mut best_score = -1.0f32;
    let mut bpm_cand = 68.0f32;
    while bpm_cand <= 168.0 {
        let lag = (60.0 * fps / bpm_cand).round() as usize;
        if lag > 0 && lag < centered.len() / 2 {
            let mut acc = 0.0f32;
            let count = centered.len() - lag;
            for i in 0..count {
                acc += centered[i] * centered[i + lag];
            }
            // Also check 2x lag (half-time bar coherence) for stronger beat lock.
            let mut acc2 = 0.0f32;
            if lag * 2 < centered.len() {
                let c2 = centered.len() - lag * 2;
                for i in 0..c2 {
                    acc2 += centered[i] * centered[i + lag * 2];
                }
                acc2 /= c2 as f32;
            }
            let prior = (-((bpm_cand - 112.0) / 42.0).powi(2)).exp();
            let score = (acc / count as f32 + 0.5 * acc2) * (0.65 + 0.35 * prior);
            if score > best_score {
                best_score = score;
                best_bpm = bpm_cand;
            }
        }
        bpm_cand += 0.5;
    }

    // Generate phase-aligned beat grid anchored to strongest onset phase.
    let beat_samples = ((60.0 / best_bpm) * sr as f32).round() as usize;
    let best_phase = if beat_samples > 0 {
        let mut best_p = 0usize;
        let mut best_hits = -1.0f32;
        let step_p = (beat_samples / 16).max(1);
        let mut p = 0;
        while p < beat_samples {
            let mut score = 0.0f32;
            let mut pos = p;
            while pos < mono.len() {
                let fi = (pos / hop).min(centered.len().saturating_sub(1));
                score += centered[fi];
                pos += beat_samples;
            }
            if score > best_hits {
                best_hits = score;
                best_p = p;
            }
            p += step_p;
        }
        best_p
    } else {
        0
    };

    let mut beat_frames = Vec::new();
    let mut pos = best_phase;
    while pos < mono.len() && beat_samples > 0 {
        beat_frames.push(pos);
        pos += beat_samples;
    }
    if beat_frames.is_empty() {
        beat_frames.push(0);
    }

    (best_bpm, onset_frames, beat_frames)
}

/// Extract 12-bin pitch-class chroma profile, key root, and dominant musical scale.
fn estimate_chroma_and_scale(mono: &[f32], sr: u32) -> ([f32; 12], u8, Vec<u8>) {
    let fft_size = 4096usize;
    let hop = 2048usize;
    let mut chroma = [0.0f32; 12];
    if mono.len() < fft_size {
        return ([1.0 / 12.0; 12], 0, vec![0, 2, 3, 5, 7, 8, 10]);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let window: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / fft_size as f32).cos())
        .collect();
    let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_size];

    let num_frames = (mono.len() - fft_size) / hop + 1;
    for f in 0..num_frames {
        let start = f * hop;
        for i in 0..fft_size {
            buf[i] = Complex::new(mono[start + i] * window[i], 0.0);
        }
        fft.process(&mut buf);

        for k in 1..fft_size / 2 {
            let freq = k as f32 * sr as f32 / fft_size as f32;
            if !(55.0..=4200.0).contains(&freq) {
                continue;
            }
            let mag = buf[k].re * buf[k].re + buf[k].im * buf[k].im;
            let midi = 69.0 + 12.0 * (freq / 440.0).log2();
            let pc = (midi.round() as i32).rem_euclid(12) as usize;
            chroma[pc] += mag.sqrt();
        }
    }

    let sum: f32 = chroma.iter().sum::<f32>().max(1e-9);
    for c in &mut chroma {
        *c /= sum;
    }

    // Match against major and natural minor templates across all 12 roots (Krumhansl-inspired).
    const MINOR_TEMPLATE: [f32; 12] = [
        6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
    ];
    const MAJOR_TEMPLATE: [f32; 12] = [
        6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
    ];

    let mut best_root = 0u8;
    let mut best_is_minor = true;
    let mut best_corr = -1e9f32;

    for root in 0..12 {
        let mut corr_min = 0.0f32;
        let mut corr_maj = 0.0f32;
        for i in 0..12 {
            let c = chroma[(root + i) % 12];
            corr_min += c * MINOR_TEMPLATE[i];
            corr_maj += c * MAJOR_TEMPLATE[i];
        }
        if corr_min > best_corr {
            best_corr = corr_min;
            best_root = root as u8;
            best_is_minor = true;
        }
        if corr_maj > best_corr {
            best_corr = corr_maj;
            best_root = root as u8;
            best_is_minor = false;
        }
    }

    let intervals: &[u8] = if best_is_minor {
        &[0, 2, 3, 5, 7, 8, 10]
    } else {
        &[0, 2, 4, 5, 7, 9, 11]
    };
    let dominant_scale: Vec<u8> = intervals.iter().map(|&iv| (best_root + iv) % 12).collect();

    (chroma, best_root, dominant_scale)
}

/// Real STFT median-filtered Harmonic-Percussive Source Separation (HPSS).
/// Runs left & right channels concurrently via Rayon.
pub fn compute_hpss_stems(buf: &StereoBuffer) -> SourceStems {
    let ((hl, pl), (hr, pr)) = rayon::join(
        || hpss_channel(&buf.left),
        || hpss_channel(&buf.right),
    );
    SourceStems {
        full: buf.clone(),
        harmonic: StereoBuffer::from_channels(buf.sample_rate, hl, hr),
        percussive: StereoBuffer::from_channels(buf.sample_rate, pl, pr),
    }
}

fn hpss_channel(input: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = input.len();
    let fft_size = 1024usize;
    let hop = 256usize;
    if n < fft_size {
        return (input.to_vec(), vec![0.0; n]);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let ifft = planner.plan_fft_inverse(fft_size);

    let window: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / fft_size as f32).cos())
        .collect();

    let num_frames = (n - fft_size) / hop + 1;
    let bins = fft_size / 2 + 1;

    let mut spectra: Vec<Vec<Complex<f32>>> = Vec::with_capacity(num_frames);
    let mut mags = vec![0.0f32; num_frames * bins];
    let mut work = vec![Complex::new(0.0f32, 0.0f32); fft_size];

    for f in 0..num_frames {
        let start = f * hop;
        for i in 0..fft_size {
            work[i] = Complex::new(input[start + i] * window[i], 0.0);
        }
        fft.process(&mut work);
        let row_off = f * bins;
        for k in 0..bins {
            mags[row_off + k] = (work[k].re * work[k].re + work[k].im * work[k].im).sqrt();
        }
        spectra.push(work[..bins].to_vec());
    }

    // Horizontal (time) median -> harmonic; Vertical (freq) median -> percussive.
    let half_t = 6usize;
    let half_f = 6usize;
    let mut harm_out = vec![0.0f32; n];
    let mut perc_out = vec![0.0f32; n];
    let mut norm = vec![0.0f32; n];

    let mut scratch_t = Vec::with_capacity(half_t * 2 + 1);
    let mut scratch_f = Vec::with_capacity(half_f * 2 + 1);
    let mut ifft_h = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut ifft_p = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let inv_n = 1.0 / fft_size as f32;

    for f in 0..num_frames {
        let t_lo = f.saturating_sub(half_t);
        let t_hi = (f + half_t).min(num_frames - 1);

        for k in 0..bins {
            scratch_t.clear();
            for tf in t_lo..=t_hi {
                scratch_t.push(mags[tf * bins + k]);
            }
            let h_med = fast_median(&mut scratch_t);

            let f_lo = k.saturating_sub(half_f);
            let f_hi = (k + half_f).min(bins - 1);
            scratch_f.clear();
            let row_off = f * bins;
            for kf in f_lo..=f_hi {
                scratch_f.push(mags[row_off + kf]);
            }
            let p_med = fast_median(&mut scratch_f);

            let h2 = h_med * h_med;
            let p2 = p_med * p_med;
            let denom = h2 + p2 + 1e-12;
            let mh = h2 / denom;
            let mp = p2 / denom;

            let c = spectra[f][k];
            ifft_h[k] = Complex::new(c.re * mh, c.im * mh);
            ifft_p[k] = Complex::new(c.re * mp, c.im * mp);
            if k > 0 && k < bins - 1 {
                ifft_h[fft_size - k] = ifft_h[k].conj();
                ifft_p[fft_size - k] = ifft_p[k].conj();
            }
        }

        ifft.process(&mut ifft_h);
        ifft.process(&mut ifft_p);

        let start = f * hop;
        for i in 0..fft_size {
            let w = window[i];
            harm_out[start + i] += ifft_h[i].re * inv_n * w;
            perc_out[start + i] += ifft_p[i].re * inv_n * w;
            norm[start + i] += w * w;
        }
    }

    for i in 0..n {
        let d = norm[i].max(1e-4);
        harm_out[i] /= d;
        perc_out[i] /= d;
    }

    (harm_out, perc_out)
}

#[inline]
fn fast_median(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mid = vals.len() / 2;
    vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    vals[mid]
}
