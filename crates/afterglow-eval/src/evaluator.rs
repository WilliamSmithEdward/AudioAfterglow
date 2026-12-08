use crate::reference::SourceReference;
use afterglow_core::audio::lin_to_db;
use afterglow_core::{
    EvaluationResult, FeatureVector, GravityCoords, Invariant, RejectReason, SanitizerReport,
    StereoBuffer, TasteProfile,
};
use afterglow_gpu::{GpuEvaluator, GpuFrameStats, GPU_FFT_SIZE};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::TAU;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Auto,
    Cpu,
    Gpu,
}

pub struct BatchEvaluator {
    gpu: Option<GpuEvaluator>,
    backend_label: String,
    hop_size: usize,
    min_gpu_batch: usize,
}

impl BatchEvaluator {
    pub fn new(requested: ComputeBackend) -> Self {
        let min_gpu_batch = match requested {
            ComputeBackend::Gpu => 4,
            ComputeBackend::Auto => 512,
            ComputeBackend::Cpu => usize::MAX,
        };
        match requested {
            ComputeBackend::Cpu => Self {
                gpu: None,
                backend_label: format!("CPU Rayon ({} threads)", rayon::current_num_threads()),
                hop_size: 512,
                min_gpu_batch,
            },
            ComputeBackend::Auto | ComputeBackend::Gpu => match GpuEvaluator::try_new() {
                Ok(gpu) => {
                    let info = gpu.adapter_info();
                    Self {
                        gpu: Some(gpu),
                        backend_label: format!(
                            "Hybrid CPU ({} threads) + GPU [{}]",
                            rayon::current_num_threads(),
                            info
                        ),
                        hop_size: 512,
                        min_gpu_batch,
                    }
                }
                Err(err) => Self {
                    gpu: None,
                    backend_label: format!(
                        "CPU Rayon ({} threads; GPU fallback: {})",
                        rayon::current_num_threads(),
                        err
                    ),
                    hop_size: 512,
                    min_gpu_batch,
                },
            },
        }
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn has_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Evaluate a batch of rendered candidates in parallel without corridor constraints.
    pub fn evaluate_batch(
        &self,
        buffers: &[StereoBuffer],
        reference: &SourceReference,
        taste: &TasteProfile,
    ) -> Vec<EvaluationResult> {
        self.evaluate_batch_with_invariants(buffers, reference, taste, &[])
    }

    /// Evaluate a batch of rendered candidates in parallel (using Metal/WebGPU compute shaders
    /// for batched STFT spectral analysis when GPU is enabled), honoring any pinned perceptual
    /// `Invariant::Corridor` vibe constraints.
    pub fn evaluate_batch_with_invariants(
        &self,
        buffers: &[StereoBuffer],
        reference: &SourceReference,
        taste: &TasteProfile,
        invariants: &[Invariant],
    ) -> Vec<EvaluationResult> {
        if buffers.is_empty() {
            return Vec::new();
        }

        let same_shape = buffers.iter().all(|b| {
            b.len() == buffers[0].len()
                && b.sample_rate == buffers[0].sample_rate
                && b.len() >= GPU_FFT_SIZE
        });

        if let (Some(gpu), true) = (&self.gpu, same_shape && buffers.len() >= self.min_gpu_batch) {
            let samples_per_cand = buffers[0].len();
            let sr = buffers[0].sample_rate;
            let mut packed_mono = vec![0.0f32; buffers.len() * samples_per_cand];
            packed_mono
                .par_chunks_mut(samples_per_cand)
                .enumerate()
                .for_each(|(idx, dst)| {
                    let b = &buffers[idx];
                    for i in 0..samples_per_cand {
                        let l = if b.left[i].is_finite() { b.left[i] } else { 0.0 };
                        let r = if b.right[i].is_finite() { b.right[i] } else { 0.0 };
                        dst[i] = 0.5 * (l + r);
                    }
                });

            if let Ok((frames_per_cand, all_stats)) = gpu.evaluate_batch_stft(
                &packed_mono,
                buffers.len(),
                samples_per_cand,
                self.hop_size,
                sr,
            ) {
                return buffers
                    .par_iter()
                    .enumerate()
                    .map(|(i, buf)| {
                        let start = i * frames_per_cand;
                        let frame_slice = &all_stats[start..start + frames_per_cand];
                        reduce_and_score(
                            buf,
                            frame_slice,
                            self.hop_size,
                            reference,
                            taste,
                            invariants,
                        )
                    })
                    .collect();
            }
        }

        buffers
            .par_iter()
            .map_init(
                || {
                    let mut planner = FftPlanner::<f32>::new();
                    let fft = planner.plan_fft_forward(GPU_FFT_SIZE);
                    let window: Vec<f32> = (0..GPU_FFT_SIZE)
                        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / GPU_FFT_SIZE as f32).cos())
                        .collect();
                    let work = vec![Complex::new(0.0f32, 0.0f32); GPU_FFT_SIZE];
                    (fft, window, work)
                },
                |(fft, window, work), buf| {
                    let stats =
                        cpu_compute_frame_stats(buf, self.hop_size, fft.as_ref(), window, work);
                    reduce_and_score(buf, &stats, self.hop_size, reference, taste, invariants)
                },
            )
            .collect()
    }

    pub fn evaluate_one(
        &self,
        buf: &StereoBuffer,
        reference: &SourceReference,
        taste: &TasteProfile,
    ) -> EvaluationResult {
        self.evaluate_one_with_invariants(buf, reference, taste, &[])
    }

    pub fn evaluate_one_with_invariants(
        &self,
        buf: &StereoBuffer,
        reference: &SourceReference,
        taste: &TasteProfile,
        invariants: &[Invariant],
    ) -> EvaluationResult {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(GPU_FFT_SIZE);
        let window: Vec<f32> = (0..GPU_FFT_SIZE)
            .map(|i| 0.5 - 0.5 * (TAU * i as f32 / GPU_FFT_SIZE as f32).cos())
            .collect();
        let mut work = vec![Complex::new(0.0f32, 0.0f32); GPU_FFT_SIZE];
        let stats = cpu_compute_frame_stats(buf, self.hop_size, fft.as_ref(), &window, &mut work);
        reduce_and_score(buf, &stats, self.hop_size, reference, taste, invariants)
    }
}

/// CPU twin of `batch_stft.wgsl` ensuring exact numerical parity between CPU and GPU backends.
fn cpu_compute_frame_stats(
    buf: &StereoBuffer,
    hop_size: usize,
    fft: &dyn rustfft::Fft<f32>,
    window: &[f32],
    work: &mut [Complex<f32>],
) -> Vec<GpuFrameStats> {
    if buf.len() < GPU_FFT_SIZE {
        return Vec::new();
    }
    let frames = (buf.len() - GPU_FFT_SIZE) / hop_size + 1;
    let bin_hz = buf.sample_rate as f32 / GPU_FFT_SIZE as f32;
    let mut out = Vec::with_capacity(frames);
    let mut mags = [0.0f32; 256];

    for f in 0..frames {
        let start = f * hop_size;
        for i in 0..GPU_FFT_SIZE {
            let l = buf.left[start + i];
            let r = buf.right[start + i];
            let m = if l.is_finite() && r.is_finite() {
                0.5 * (l + r)
            } else {
                0.0
            };
            work[i] = Complex::new(m * window[i], 0.0);
        }
        fft.process(work);
        for k in 0..256 {
            mags[k] = (work[k].re * work[k].re + work[k].im * work[k].im).sqrt();
        }

        let mut st = GpuFrameStats::default();
        let mut low_slope_e = 0.0f32;
        let mut high_slope_e = 0.0f32;
        let mut max_screech = 0.0f32;
        let mut pk_hz = [0.0f32; 8];
        let mut pk_mag = [0.0f32; 8];

        for k in 1..256 {
            let m = mags[k];
            let e = m * m;
            let hz = k as f32 * bin_hz;

            st.sum_mag += m;
            st.weighted_freq += m * hz;
            st.sum_log_mag += m.max(1e-7).ln();
            st.sum_energy += e;

            if hz < 80.0 {
                st.band_sub += e;
            } else if hz < 300.0 {
                st.band_low += e;
            } else if hz < 1500.0 {
                st.band_mid += e;
            } else if hz < 5000.0 {
                st.band_presence += e;
            } else {
                st.band_air += e;
            }

            if (2200.0..=6000.0).contains(&hz) {
                st.fatigue_energy += e;
            }
            if (100.0..=600.0).contains(&hz) {
                low_slope_e += e;
            }
            if (1600.0..=6400.0).contains(&hz) {
                high_slope_e += e;
            }
            if (120.0..=4000.0).contains(&hz) {
                st.onset_energy += m;
            }

            if (2..254).contains(&k) {
                let nb = 0.25 * (mags[k - 2] + mags[k - 1] + mags[k + 1] + mags[k + 2]);
                if m > mags[k - 1] && m > mags[k + 1] {
                    if m > nb * 2.05 {
                        st.harmonic_peak_energy += e;
                    }
                    if (60.0..=5000.0).contains(&hz) {
                        let mut min_idx = 0usize;
                        let mut min_val = pk_mag[0];
                        for p in 1..8 {
                            if pk_mag[p] < min_val {
                                min_val = pk_mag[p];
                                min_idx = p;
                            }
                        }
                        if m > min_val {
                            pk_hz[min_idx] = hz;
                            pk_mag[min_idx] = m;
                        }
                    }
                }
                if (1100.0..=9500.0).contains(&hz) && m > 0.15 {
                    let ratio = m / nb.max(1e-4);
                    if ratio > max_screech {
                        max_screech = ratio;
                    }
                }
            }

            if (65.0..=4200.0).contains(&hz) {
                let midi = 69.0 + 12.0 * (hz / 440.0).log2();
                let pc = (midi.round() as i32).rem_euclid(12) as usize;
                st.chroma[pc] += m;
            }
        }

        let target_e = st.sum_energy * 0.85;
        let mut acc_e = 0.0f32;
        st.rolloff_freq = buf.sample_rate as f32 * 0.45;
        for k in 1..256 {
            acc_e += mags[k] * mags[k];
            if acc_e >= target_e {
                st.rolloff_freq = k as f32 * bin_hz;
                break;
            }
        }

        // Plomp-Levelt (1965) / Sethares analytical critical-band sensory roughness over top 8 peaks.
        let max_pk = pk_mag.iter().copied().fold(0.0f32, f32::max);
        let pk_thresh = (max_pk * 0.08).max(1e-4);
        let mut rough_acc = 0.0f32;
        let mut sum_pk_mag = 0.0f32;
        for p in 0..8 {
            if pk_mag[p] < pk_thresh {
                continue;
            }
            sum_pk_mag += pk_mag[p];
            for q in (p + 1)..8 {
                if pk_mag[q] < pk_thresh {
                    continue;
                }
                let f_lo = pk_hz[p].min(pk_hz[q]);
                let df = (pk_hz[p] - pk_hz[q]).abs();
                let s = 0.24 / (0.021 * f_lo + 19.0);
                let x = s * df;
                let d = ((-3.5 * x).exp() - (-5.75 * x).exp()).max(0.0) * 5.5;
                let w_pq = pk_mag[p].min(pk_mag[q]);
                rough_acc += w_pq * d;
            }
        }
        st.sensory_roughness = ((rough_acc * 1.6) / sum_pk_mag.max(1e-5)).clamp(0.0, 1.0);

        st.screech_ratio_db = if max_screech > 1.0 {
            20.0 * max_screech.log10()
        } else {
            0.0
        };
        st.slope_val = (10.0 * (high_slope_e.max(1e-9) / low_slope_e.max(1e-9)).log10()) / 3.5;
        out.push(st);
    }

    out
}

/// Time-domain stereo/dynamics extraction + spectral frame reduction + ear sanitizers +
/// melodic/mix/thematic-return scoring + corridor invariant shaping.
fn reduce_and_score(
    buf: &StereoBuffer,
    frames: &[GpuFrameStats],
    hop_size: usize,
    reference: &SourceReference,
    taste: &TasteProfile,
    invariants: &[Invariant],
) -> EvaluationResult {
    let mut reasons = Vec::new();
    let n = buf.len();
    if n == 0 || buf.has_non_finite() {
        reasons.push(RejectReason::NonFiniteSamples);
        return rejected_result(reasons);
    }

    let mut sum_l = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sq_l = 0.0f64;
    let mut sq_r = 0.0f64;
    let mut cross_lr = 0.0f64;
    let mut sq_mid = 0.0f64;
    let mut sq_side = 0.0f64;
    let mut peak = 0.0f32;
    let mut clipped = 0usize;

    for i in 0..n {
        let l = buf.left[i];
        let r = buf.right[i];
        let a = l.abs().max(r.abs());
        if a > peak {
            peak = a;
        }
        if a > 0.992 {
            clipped += 1;
        }
        sum_l += l as f64;
        sum_r += r as f64;
        sq_l += (l as f64) * (l as f64);
        sq_r += (r as f64) * (r as f64);
        cross_lr += (l as f64) * (r as f64);
        let mid = 0.5 * (l + r) as f64;
        let side = 0.5 * (l - r) as f64;
        sq_mid += mid * mid;
        sq_side += side * side;
    }

    let dc_l = (sum_l / n as f64).abs() as f32;
    let dc_r = (sum_r / n as f64).abs() as f32;
    let rms = ((sq_l + sq_r) / (2.0 * n as f64)).sqrt() as f32;
    let rms_db = lin_to_db(rms);
    let peak_db = lin_to_db(peak);
    let crest_db = (peak_db - rms_db).max(0.0);
    let clip_ratio = clipped as f32 / n as f32;

    let corr_denom = (sq_l * sq_r).sqrt().max(1e-12);
    let stereo_corr = (cross_lr / corr_denom).clamp(-1.0, 1.0) as f32;
    let stereo_width = (sq_side.sqrt() / (sq_mid.sqrt() + sq_side.sqrt()).max(1e-9)) as f32;

    let block = (buf.sample_rate as usize / 10).max(128);
    let mut block_dbs = Vec::new();
    let mut idx = 0;
    while idx + block <= n {
        let mut s = 0.0f64;
        for i in idx..idx + block {
            s += (buf.left[i] as f64).powi(2) + (buf.right[i] as f64).powi(2);
        }
        let b_rms = (s / (2.0 * block as f64)).sqrt() as f32;
        if b_rms > 1e-5 {
            block_dbs.push(lin_to_db(b_rms));
        }
        idx += block;
    }
    let dynamic_spread_db = if block_dbs.len() >= 4 {
        block_dbs.sort_by(|a, b| a.total_cmp(b));
        let p15 = block_dbs[block_dbs.len() * 15 / 100];
        let p85 = block_dbs[block_dbs.len() * 85 / 100];
        (p85 - p15).max(0.0)
    } else {
        0.0
    };

    // Reduce per-frame spectral stats + 16-slice melodic motion + 4-quarter thematic return.
    let nf = frames.len().max(1) as f32;
    let mut centroid_acc = 0.0f32;
    let mut rolloff_acc = 0.0f32;
    let mut flatness_acc = 0.0f32;
    let mut slope_acc = 0.0f32;
    let mut rough_acc = 0.0f32;
    let mut bands_acc = [0.0f64; 5];
    let mut total_e_acc = 0.0f64;
    let mut fatigue_e_acc = 0.0f64;
    let mut harm_e_acc = 0.0f64;
    let mut chroma_acc = [0.0f64; 12];
    let mut screech_vals = Vec::with_capacity(frames.len());
    let mut onset_env = Vec::with_capacity(frames.len());
    let mut hf_vals = Vec::with_capacity(frames.len());
    let mut hf_jumps = Vec::with_capacity(frames.len());
    let mut prev_hf = 0.0f32;
    let mut q_total_e = [0.0f64; 4];
    let mut s8_total_e = [0.0f64; 8];
    let mut s8_chroma = [[0.0f64; 12]; 8];

    let mut half1_bands = [0.0f64; 5];
    let mut half2_bands = [0.0f64; 5];
    let mid_f = frames.len() / 2;

    // 16 time slices for melodic contour motion & 4 quarters for A-A'-B-A thematic return.
    const MEL_SLICES: usize = 16;
    let mut slice_chroma = [[0.0f64; 12]; MEL_SLICES];
    let mut q_chroma = [[0.0f64; 12]; 4];
    let mut q_bands = [[0.0f64; 5]; 4];

    let mut prev_onset = 0.0f32;
    let mut flux_acc = 0.0f32;

    for (fi, st) in frames.iter().enumerate() {
        let sm = st.sum_mag.max(1e-7);
        centroid_acc += st.weighted_freq / sm;
        rolloff_acc += st.rolloff_freq;
        let geom = (st.sum_log_mag / 255.0).exp();
        let arith = (sm / 255.0).max(1e-7);
        flatness_acc += (geom / arith).clamp(0.0, 1.0);
        slope_acc += st.slope_val;
        rough_acc += st.sensory_roughness;

        bands_acc[0] += st.band_sub as f64;
        bands_acc[1] += st.band_low as f64;
        bands_acc[2] += st.band_mid as f64;
        bands_acc[3] += st.band_presence as f64;
        bands_acc[4] += st.band_air as f64;

        let target_half = if fi < mid_f {
            &mut half1_bands
        } else {
            &mut half2_bands
        };
        target_half[0] += st.band_sub as f64;
        target_half[1] += st.band_low as f64;
        target_half[2] += st.band_mid as f64;
        target_half[3] += st.band_presence as f64;
        target_half[4] += st.band_air as f64;

        let sl_idx = ((fi * MEL_SLICES) / frames.len().max(1)).min(MEL_SLICES - 1);
        let q_idx = ((fi * 4) / frames.len().max(1)).min(3);
        let s8_idx = ((fi * 8) / frames.len().max(1)).min(7);
        q_bands[q_idx][0] += st.band_sub as f64;
        q_bands[q_idx][1] += st.band_low as f64;
        q_bands[q_idx][2] += st.band_mid as f64;
        q_bands[q_idx][3] += st.band_presence as f64;
        q_bands[q_idx][4] += st.band_air as f64;
        q_total_e[q_idx] += st.sum_energy as f64;
        s8_total_e[s8_idx] += st.sum_energy as f64;

        let hf_e = st.band_presence + st.band_air;
        hf_vals.push(hf_e);
        hf_jumps.push((hf_e - prev_hf).max(0.0));
        prev_hf = hf_e;

        total_e_acc += st.sum_energy as f64;
        fatigue_e_acc += st.fatigue_energy as f64;
        harm_e_acc += st.harmonic_peak_energy as f64;

        for c in 0..12 {
            let v = st.chroma[c] as f64;
            chroma_acc[c] += v;
            slice_chroma[sl_idx][c] += v;
            q_chroma[q_idx][c] += v;
            s8_chroma[s8_idx][c] += v;
        }
        screech_vals.push(st.screech_ratio_db);

        let diff = (st.onset_energy - prev_onset).max(0.0);
        onset_env.push(diff);
        flux_acc += diff / (st.onset_energy + 1.0);
        prev_onset = st.onset_energy;
    }

    let spectral_centroid_hz = centroid_acc / nf;
    let spectral_rolloff_hz = rolloff_acc / nf;
    let spectral_flatness = (flatness_acc / nf).clamp(0.0, 1.0);
    let spectral_slope = slope_acc / nf;
    let sensory_roughness = (rough_acc / nf).clamp(0.0, 1.0);
    let spectral_flux = (flux_acc / nf).clamp(0.0, 1.0);

    let te = total_e_acc.max(1e-9);
    let mut band_energies = [0.0f32; 5];
    for b in 0..5 {
        band_energies[b] = (bands_acc[b] / te) as f32;
    }
    let mud_ratio = band_energies[1].clamp(0.0, 1.0);
    let fatigue_ratio = (fatigue_e_acc / te) as f32;
    let harmonic_ratio = (harm_e_acc / te).clamp(0.0, 1.0) as f32;

    let p90_screech_db = if !screech_vals.is_empty() {
        screech_vals.sort_by(|a, b| a.total_cmp(b));
        screech_vals[screech_vals.len() * 90 / 100]
    } else {
        0.0
    };

    let c_sum: f64 = chroma_acc.iter().sum::<f64>().max(1e-9);
    let mut chroma = [0.0f32; 12];
    let mut entropy = 0.0f32;
    for c in 0..12 {
        let p = (chroma_acc[c] / c_sum) as f32;
        chroma[c] = p;
        if p > 1e-6 {
            entropy -= p * p.ln();
        }
    }
    let chroma_entropy = (entropy / 12.0f32.ln()).clamp(0.0, 1.0);

    const CONSONANCE_WEIGHT: [f32; 12] = [
        1.0, 0.10, 0.45, 0.80, 0.85, 0.90, 0.15, 0.98, 0.78, 0.75, 0.55, 0.15,
    ];
    let mut cons_acc = 0.0f32;
    for i in 0..12 {
        for j in 0..12 {
            let iv = (j + 12 - i) % 12;
            cons_acc += chroma[i] * chroma[j] * CONSONANCE_WEIGHT[iv];
        }
    }
    let chroma_consonance = cons_acc.clamp(0.0, 1.0);

    // === Melodic Motion: pitched contour & polyphonic chord movement over time ===
    // Uses top-3 chroma mass per slice (rewarding lush full-band chords + melody + bass instead of thin solos!)
    let mut norm_slices = [[0.0f32; 12]; MEL_SLICES];
    let mut slice_focus_acc = 0.0f32;
    let mut distinct_dom_mask = 0u16;
    for s in 0..MEL_SLICES {
        let ss: f64 = slice_chroma[s].iter().sum::<f64>().max(1e-9);
        let mut max_p = 0.0f32;
        let mut dom_pc = 0usize;
        let mut top3 = [0.0f32; 3];
        for c in 0..12 {
            let p = (slice_chroma[s][c] / ss) as f32;
            norm_slices[s][c] = p;
            if p > max_p {
                max_p = p;
                dom_pc = c;
            }
            if p > top3[0] {
                top3[2] = top3[1];
                top3[1] = top3[0];
                top3[0] = p;
            } else if p > top3[1] {
                top3[2] = top3[1];
                top3[1] = p;
            } else if p > top3[2] {
                top3[2] = p;
            }
        }
        distinct_dom_mask |= 1u16 << dom_pc;
        // Flat noise has top3 ~ 0.25; lush voice-led chords + singing melody have top3 ~ 0.48..0.78!
        let top3_mass = top3[0] + top3[1] + top3[2];
        let focus = ((top3_mass - 0.30) / 0.30).clamp(0.0, 1.0);
        slice_focus_acc += focus;
    }
    let mut step_dist_acc = 0.0f32;
    for s in 0..(MEL_SLICES - 1) {
        step_dist_acc += 1.0 - cosine_sim_12(&norm_slices[s], &norm_slices[s + 1]);
    }
    let avg_step_move = step_dist_acc / (MEL_SLICES - 1) as f32;
    let avg_slice_focus = slice_focus_acc / MEL_SLICES as f32;
    let distinct_pitch_centers = distinct_dom_mask.count_ones() as f32;
    let pitch_variety = ((distinct_pitch_centers - 1.0) / 4.0).clamp(0.0, 1.0);
    // Sweet spot for full-ensemble melodic + chord movement (0.05..0.34) with lush tonal harmony!
    let move_bell = (-((avg_step_move - 0.12) / 0.20).powi(2)).exp();
    let melodic_motion = ((0.48 * move_bell + 0.26 * pitch_variety + 0.26 * avg_slice_focus)
        * (0.36 + 0.64 * harmonic_ratio.sqrt())
        * (1.0 - spectral_flatness * 0.65))
        .clamp(0.0, 1.0);

    // === Phrase Return (A - A' - B - A Thematic Evolution + Home Return) ===
    let mut norm_q_chroma = [[0.0f32; 12]; 4];
    let mut norm_q_bands = [[0.0f32; 5]; 4];
    for q in 0..4 {
        let cs: f64 = q_chroma[q].iter().sum::<f64>().max(1e-9);
        for c in 0..12 {
            norm_q_chroma[q][c] = (q_chroma[q][c] / cs) as f32;
        }
        let bs: f64 = q_bands[q].iter().sum::<f64>().max(1e-9);
        for b in 0..5 {
            norm_q_bands[q][b] = (q_bands[q][b] / bs) as f32;
        }
    }
    let sim_01 = cosine_sim_12(&norm_q_chroma[0], &norm_q_chroma[1]);
    let sim_02 = cosine_sim_12(&norm_q_chroma[0], &norm_q_chroma[2]);
    let sim_03 = cosine_sim_12(&norm_q_chroma[0], &norm_q_chroma[3]);
    let mut band_dep_02 = 0.0f32;
    for b in 0..5 {
        band_dep_02 += (norm_q_bands[0][b] - norm_q_bands[2][b]).abs();
    }
    let b_departure = ((1.0 - sim_02) * 0.68 + (band_dep_02 * 0.5) * 0.32).clamp(0.0, 1.0);
    // Reward genuine evolution in Q2 (sweet spot ~0.12..0.38) AND strong thematic return in Q3 or Q1!
    let dep_bell = (-((b_departure - 0.16) / 0.16).powi(2)).exp();
    let return_home = ((sim_03.max(sim_01) - 0.60) / 0.36).clamp(0.0, 1.0);
    let arch_bonus = if sim_03 > sim_02 + 0.02 { 0.15 } else { 0.0 };
    let phrase_return = ((0.44 * dep_bell + 0.44 * return_home + arch_bonus)
        * (0.35 + 0.65 * harmonic_ratio.sqrt()))
        .clamp(0.0, 1.0);

    let fps = buf.sample_rate as f32 / hop_size.max(1) as f32;
    let (full_groove, full_onset_density) = compute_groove_metrics(&onset_env, fps);
    // On 60s+ full songs with dreamy drumless Intros, Bridges & Outros, also measure the active
    // groove core (22%..68% Verse/PreChorus/Chorus) so genuine song dynamics don't damp groove score!
    let (groove_periodicity, onset_density_hz) =
        if buf.duration_secs() >= 30.0 && onset_env.len() >= 64 {
            let lo = onset_env.len() * 22 / 100;
            let hi = onset_env.len() * 68 / 100;
            let (core_groove, core_density) = compute_groove_metrics(&onset_env[lo..hi], fps);
            (
                full_groove.max(core_groove),
                full_onset_density.max(core_density * 0.85),
            )
        } else {
            (full_groove, full_onset_density)
        };

    let h1_sum: f64 = half1_bands.iter().sum::<f64>().max(1e-9);
    let h2_sum: f64 = half2_bands.iter().sum::<f64>().max(1e-9);
    let mut half_diff = 0.0f32;
    for b in 0..5 {
        let a = (half1_bands[b] / h1_sum) as f32;
        let b_v = (half2_bands[b] / h2_sum) as f32;
        half_diff += (a - b_v).abs();
    }
    let macro_evolution = (half_diff * 1.4 + (dynamic_spread_db / 24.0)).clamp(0.0, 1.0);

    // DNA retention vs. escape-velocity divergence relative to SourceReference.
    let dna_chroma_sim = cosine_sim_12(&chroma, &reference.chroma);
    let mut band_l2 = 0.0f32;
    for b in 0..5 {
        let d = band_energies[b] - reference.band_energies[b];
        band_l2 += d * d;
    }
    let cent_diff = ((spectral_centroid_hz.max(80.0).ln()
        - reference.spectral_centroid_hz.max(80.0).ln())
    .abs()
        / 1.8)
        .min(1.0);
    let dna_timbre_dist = (band_l2.sqrt() * 1.9 + cent_diff * 0.55).clamp(0.0, 1.0);
    let dna_rhythm_dist = (((onset_density_hz - reference.onset_density_hz).abs() / 4.5) * 0.6
        + (groove_periodicity - reference.groove_periodicity).abs() * 0.8)
        .clamp(0.0, 1.0);

    let overall_div = (0.58 * dna_timbre_dist + 0.42 * dna_rhythm_dist).clamp(0.0, 1.0);
    let div_bell = (-((overall_div - 0.58) / 0.34).powi(2)).exp();
    let tether_bell = (-((dna_chroma_sim - 0.74) / 0.34).powi(2)).exp();
    let dna_sweet_spot = (0.52 * div_bell + 0.48 * tether_bell).clamp(0.0, 1.0);

    // === Hard Ear Sanitizers ("Void Walls") ===
    if rms_db < -42.0 || peak < 0.02 {
        reasons.push(RejectReason::SilentOutput);
    }
    if clip_ratio > 0.025 {
        reasons.push(RejectReason::SevereClipping);
    }
    if dc_l > 0.08 || dc_r > 0.08 {
        reasons.push(RejectReason::ExcessiveDcOffset);
    }
    if stereo_corr < -0.25 {
        reasons.push(RejectReason::PhaseCollapse);
    }
    if p90_screech_db > 20.5 {
        reasons.push(RejectReason::ResonantScreech);
    }
    if fatigue_ratio > 0.42 && spectral_slope > -1.2 {
        reasons.push(RejectReason::HarshFatigue);
    }
    if crest_db < 3.0 && dynamic_spread_db < 0.6 {
        reasons.push(RejectReason::DeadDynamics);
    }
    if spectral_flatness > 0.60 || (spectral_flatness > 0.46 && harmonic_ratio < 0.18) {
        reasons.push(RejectReason::BroadbandNoise);
    }
    if mud_ratio > 0.64 && spectral_centroid_hz < 320.0 {
        reasons.push(RejectReason::ExcessiveMudBoom);
    }

    let sanitizer = SanitizerReport {
        passed: reasons.is_empty(),
        reasons,
        peak_screech_ratio_db: p90_screech_db,
        fatigue_band_ratio: fatigue_ratio,
    };

    let features = FeatureVector {
        rms_db,
        peak_db,
        crest_factor_db: crest_db,
        dynamic_spread_db,
        spectral_centroid_hz,
        spectral_rolloff_hz,
        spectral_flatness,
        spectral_slope_db_per_oct: spectral_slope,
        spectral_flux,
        band_energies,
        harmonic_ratio,
        chroma_entropy,
        chroma_consonance,
        groove_periodicity,
        onset_density_hz,
        macro_evolution,
        mud_ratio,
        melodic_motion,
        phrase_return,
        sensory_roughness,
        stereo_width,
        stereo_correlation: stereo_corr,
        dna_chroma_sim,
        dna_timbre_dist,
        dna_rhythm_dist,
        dna_sweet_spot,
    };

    // Calibrate 4D MAP-Elites coordinates across the real acoustic span of clean full-band songs
    // so warm analog synth chords, crystalline modal harps, chill downtempo & kinetic grooves each
    // occupy their own dedicated gravity wells instead of colliding in 2 crowded center cells!
    let warmth_brightness = ((spectral_centroid_hz.max(220.0).ln() - 220.0f32.ln())
        / (1900.0f32.ln() - 220.0f32.ln()))
    .clamp(0.0, 1.0);
    let groove_pulse = (groove_periodicity * 0.78 + (onset_density_hz / 4.5).min(1.0) * 0.22)
        .clamp(0.0, 1.0);
    let raw_clarity = harmonic_ratio * 0.44
        + melodic_motion * 0.28
        + (1.0 - spectral_flatness) * 0.16
        + (1.0 - mud_ratio) * 0.12;
    let harmonic_clarity = ((raw_clarity - 0.36) / 0.44).clamp(0.0, 1.0);
    let raw_div = 0.60 * overall_div + 0.40 * (1.0 - dna_chroma_sim).max(0.0);
    let dna_divergence = ((raw_div - 0.24) / 0.48).clamp(0.0, 1.0);

    let coords = GravityCoords {
        warmth_brightness,
        groove_pulse,
        harmonic_clarity,
        dna_divergence,
    };

    if !sanitizer.passed {
        return EvaluationResult {
            sanitizer,
            features,
            coords,
            musicality_score: 0.0,
            taste_bonus: 0.0,
            total_fitness: 0.0,
        };
    }

    // === Musicality Gravity-Well Score [0.0 .. 1.0] (Studio-clean, melodic, consonant, evolving!) ===
    // 1. Clean warm mastering spectral balance (~ -5.1 dB/oct curve, low mud, smooth lush mids!)
    let slope_score = (-((spectral_slope + 5.1) / 3.4).powi(2)).exp();
    let fatigue_penalty = ((fatigue_ratio - 0.22).max(0.0) * 2.2).min(0.42);
    let mud_penalty = ((mud_ratio - 0.28).max(0.0) * 1.85).min(0.48);
    let grime_penalty = ((spectral_flatness - 0.26).max(0.0) * 1.35).min(0.35);
    let mid_sweet = (-((band_energies[2] - 0.40) / 0.24).powi(2)).exp();
    let low_sweet = (-(((band_energies[0] + band_energies[1]) - 0.27) / 0.19).powi(2)).exp();
    let balance_score = (0.38 * slope_score
        + 0.34 * mid_sweet
        + 0.28 * low_sweet
        - fatigue_penalty
        - mud_penalty
        - grime_penalty)
        .clamp(0.0, 1.0);

    // 2. Tonal & harmonic beauty (Plomp-Levelt sensory consonance + harmonic clarity + chroma harmony)
    let sensory_consonance = (1.0 - sensory_roughness).clamp(0.0, 1.0);
    let entropy_bell = (-((chroma_entropy - 0.64) / 0.26).powi(2)).exp();
    let harmonic_score = (0.35 * harmonic_ratio.sqrt()
        + 0.28 * chroma_consonance
        + 0.22 * sensory_consonance
        + 0.15 * entropy_bell)
        .clamp(0.0, 1.0);

    // 3. Temporal & rhythmic cohesion
    let rhythm_or_ambient = groove_periodicity
        .max(0.40 + 0.42 * macro_evolution * (1.0 - spectral_flatness))
        .clamp(0.0, 1.0);
    let dynamics_score = (-((crest_db - 10.5) / 5.0).powi(2)).exp() * 0.62
        + (dynamic_spread_db / 8.5).min(1.0) * 0.38;

    // 4. Ensemble fullness, 8-chapter song evolution arc & anti-pop transient smoothness!
    // Rewards full-band warmth + genuine multi-chapter evolution (Intro -> Build -> Chorus Peak ->
    // Bridge contrast -> Triumphant Final Chorus Return) while penalizing isolated popping spikes.
    let low_foundation = ((band_energies[0] + band_energies[1]) / 0.16).clamp(0.0, 1.0);
    let harmonic_body = (band_energies[2] / 0.28).clamp(0.0, 1.0);
    let singing_clarity = ((band_energies[3] + band_energies[4]) / 0.07).clamp(0.0, 1.0);

    let dur_secs = buf.duration_secs();
    let song_arc_score = if dur_secs >= 36.0 {
        // 8-chapter full-song arc scoring (60s+ compositions)
        let e_intro = s8_total_e[0].max(1e-9);
        let e_peak = s8_total_e[4].max(s8_total_e[3]).max(1e-9);
        let e_bridge = s8_total_e[5].max(1e-9);
        let e_return = s8_total_e[6].max(1e-9);
        let build_ratio = (e_peak / e_intro) as f32;
        let build_sc = (-((build_ratio - 1.55) / 0.72).powi(2)).exp();
        let bridge_ratio = (e_bridge / e_peak) as f32;
        let bridge_sc = (-((bridge_ratio - 0.72) / 0.34).powi(2)).exp();
        let return_ratio = (e_return / e_bridge) as f32;
        let return_sc = ((return_ratio - 0.95) / 0.45).clamp(0.0, 1.0);

        let mut c_v = [0.0f32; 12];
        let mut c_f = [0.0f32; 12];
        let sv: f64 = s8_chroma[2].iter().sum::<f64>().max(1e-9);
        let sf: f64 = s8_chroma[6].iter().sum::<f64>().max(1e-9);
        for c in 0..12 {
            c_v[c] = (s8_chroma[2][c] / sv) as f32;
            c_f[c] = (s8_chroma[6][c] / sf) as f32;
        }
        let recall = ((cosine_sim_12(&c_v, &c_f) - 0.60) / 0.36).clamp(0.0, 1.0);
        (0.32 * build_sc + 0.24 * bridge_sc + 0.24 * return_sc + 0.20 * recall).clamp(0.0, 1.0)
    } else {
        let q0_e = q_total_e[0].max(1e-9);
        let q2_e = q_total_e[2].max(1e-9);
        let q3_e = q_total_e[3].max(1e-9);
        let chorus_energy_ratio = (q2_e / q0_e) as f32;
        let swell_score = (-((chorus_energy_ratio - 1.32) / 0.55).powi(2)).exp();
        let rich_return = ((q3_e / q0_e) as f32).clamp(0.85, 1.35);
        let return_richness = ((rich_return - 0.85) / 0.45).clamp(0.0, 1.0);
        0.62 * swell_score + 0.38 * return_richness
    };
    let fullness_score = (0.28 * low_foundation
        + 0.28 * harmonic_body
        + 0.12 * singing_clarity
        + 0.32 * song_arc_score)
        .clamp(0.0, 1.0);

    // Anti-pop / anti-grating transient detector: sharp isolated high-frequency impulse spikes
    let hf_pop_penalty = if hf_vals.len() >= 16 {
        hf_vals.sort_by(|a, b| a.total_cmp(b));
        hf_jumps.sort_by(|a, b| a.total_cmp(b));
        let med_hf = hf_vals[hf_vals.len() / 2].max(1e-6);
        let p95_jump = hf_jumps[hf_jumps.len() * 95 / 100];
        let spike_ratio = p95_jump / (med_hf * 2.5 + 1e-4);
        ((spike_ratio - 1.4).max(0.0) * 0.16).min(0.45)
    } else {
        0.0
    };

    // 5. Stereo elegance & anti-screech / anti-pop smoothness
    let stereo_score = (-((stereo_width - 0.36) / 0.26).powi(2)).exp() * 0.6
        + (-((stereo_corr - 0.62) / 0.40).powi(2)).exp() * 0.4;
    let smoothness =
        (1.0 - ((p90_screech_db - 9.0).max(0.0) / 11.5) - hf_pop_penalty).clamp(0.0, 1.0);

    let musicality_score = (0.20 * balance_score
        + 0.16 * harmonic_score
        + 0.14 * melodic_motion
        + 0.12 * phrase_return
        + 0.11 * fullness_score
        + 0.08 * rhythm_or_ambient
        + 0.05 * dynamics_score
        + 0.03 * stereo_score
        + 0.05 * smoothness
        + 0.06 * dna_sweet_spot)
        .clamp(0.0, 1.0);

    let novelty_gate = if overall_div < 0.14 {
        0.55 + 0.45 * (overall_div / 0.14)
    } else {
        1.0
    };
    let musicality_score = musicality_score * novelty_gate;
    let taste_bonus = taste.score_features(&features);

    // Apply any pinned perceptual Corridor Invariants (softly rewards inside corridor, penalizes outside!)
    let mut corridor_mult = 1.0f32;
    let mut corridor_bonus = 0.0f32;
    let mut corridor_count = 0u32;
    for inv in invariants {
        if let Invariant::Corridor {
            metric, min, max, ..
        } = inv
        {
            corridor_count += 1;
            let val = metric.extract_parts(&features, &coords);
            let lo = min.min(*max);
            let hi = min.max(*max);
            if val < lo {
                let d = lo - val;
                corridor_mult *= (-d * 4.5).exp();
            } else if val > hi {
                let d = val - hi;
                corridor_mult *= (-d * 4.5).exp();
            } else {
                corridor_bonus += 0.04;
            }
        }
    }
    let corridor_bonus = if corridor_count > 0 {
        (corridor_bonus / corridor_count as f32).min(0.06)
    } else {
        0.0
    };

    let total_fitness = ((musicality_score + taste_bonus + corridor_bonus) * corridor_mult).max(0.0);

    EvaluationResult {
        sanitizer,
        features,
        coords,
        musicality_score,
        taste_bonus,
        total_fitness,
    }
}

fn rejected_result(reasons: Vec<RejectReason>) -> EvaluationResult {
    EvaluationResult {
        sanitizer: SanitizerReport {
            passed: false,
            reasons,
            peak_screech_ratio_db: 0.0,
            fatigue_band_ratio: 0.0,
        },
        features: FeatureVector::default(),
        coords: GravityCoords {
            warmth_brightness: 0.5,
            groove_pulse: 0.0,
            harmonic_clarity: 0.0,
            dna_divergence: 1.0,
        },
        musicality_score: 0.0,
        taste_bonus: 0.0,
        total_fitness: 0.0,
    }
}

fn compute_groove_metrics(onset_env: &[f32], fps: f32) -> (f32, f32) {
    if onset_env.len() < 16 || fps <= 1.0 {
        return (0.0, 0.0);
    }
    let mean = onset_env.iter().sum::<f32>() / onset_env.len() as f32;
    let mut centered: Vec<f32> = onset_env.iter().map(|&v| v - mean).collect();
    let var: f32 = centered.iter().map(|&v| v * v).sum::<f32>();
    if var < 1e-8 {
        return (0.0, 0.0);
    }

    let std = (var / onset_env.len() as f32).sqrt();
    let thresh = mean + 0.65 * std;
    let mut peaks = 0usize;
    let mut last_p = 0usize;
    let min_gap = (0.08 * fps).round() as usize;
    for i in 1..onset_env.len() - 1 {
        if onset_env[i] > thresh
            && onset_env[i] >= onset_env[i - 1]
            && onset_env[i] >= onset_env[i + 1]
            && (peaks == 0 || i - last_p >= min_gap)
        {
            peaks += 1;
            last_p = i;
        }
    }
    let dur_secs = (onset_env.len() as f32 / fps).max(0.5);
    let onset_density = peaks as f32 / dur_secs;

    let lag_lo = ((0.24 * fps).round() as usize).max(2);
    let lag_hi = ((1.05 * fps).round() as usize).min(centered.len() / 2);
    let mut best_ac = 0.0f32;
    for lag in lag_lo..=lag_hi {
        let mut dot = 0.0f32;
        let mut e0 = 0.0f32;
        let mut e1 = 0.0f32;
        let len = centered.len() - lag;
        for i in 0..len {
            let a = centered[i];
            let b = centered[i + lag];
            dot += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        let norm = (e0 * e1).sqrt().max(1e-8);
        let ac = (dot / norm).max(0.0);
        if ac > best_ac {
            best_ac = ac;
        }
    }
    centered.clear();
    (best_ac.clamp(0.0, 1.0), onset_density)
}

fn cosine_sim_12(a: &[f32; 12], b: &[f32; 12]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..12 {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-8 {
        0.0
    } else {
        (dot / denom).clamp(0.0, 1.0)
    }
}
