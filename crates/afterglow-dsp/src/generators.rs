use crate::synth_fixture::midi_to_hz;
use afterglow_core::{
    DeterministicRng, GeneratorNode, ScaleMode, SourceBank, SourceStems, SourceTrack, StemKind,
    StereoBuffer,
};
use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::{PI, TAU};

#[inline]
pub fn pick_stem<'a>(stems: &'a SourceStems, kind: StemKind) -> &'a StereoBuffer {
    match kind {
        StemKind::Full => &stems.full,
        StemKind::Harmonic => &stems.harmonic,
        StemKind::Percussive => &stems.percussive,
    }
}

/// Cubic Hermite interpolation for clean, alias-minimized fractional resampling.
#[inline]
pub fn sample_hermite(buf: &[f32], pos: f32) -> f32 {
    let len = buf.len();
    if len == 0 {
        return 0.0;
    }
    let wrapped = pos.rem_euclid(len as f32);
    let i1 = wrapped.floor() as usize % len;
    let frac = wrapped - wrapped.floor();
    let i0 = (i1 + len - 1) % len;
    let i2 = (i1 + 1) % len;
    let i3 = (i1 + 2) % len;

    let y0 = buf[i0];
    let y1 = buf[i1];
    let y2 = buf[i2];
    let y3 = buf[i3];

    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * frac + c2) * frac + c1) * frac + c0
}

#[allow(clippy::too_many_arguments)]
pub fn render_generator<'a>(
    gen: &GeneratorNode,
    source_id: usize,
    stem_kind: StemKind,
    bank: &SourceBank,
    stems_for_track: &dyn Fn(usize) -> &'a SourceStems,
    target_frames: usize,
    sample_rate: u32,
    tempo_mult: f32,
    global_transpose_st: f32,
    scale_mode: ScaleMode,
    rng: &mut DeterministicRng,
    planner: &mut FftPlanner<f32>,
) -> StereoBuffer {
    let track = bank.get(source_id);
    let stems = stems_for_track(source_id);
    let src = pick_stem(stems, stem_kind);
    if src.is_empty() || target_frames == 0 {
        return StereoBuffer::silence(sample_rate, target_frames);
    }

    let global_pitch_ratio = 2.0f32.powf(global_transpose_st / 12.0);
    let eff_bpm = (track.meta.bpm * tempo_mult).clamp(45.0, 220.0);
    let beat_samples = ((60.0 / eff_bpm) * sample_rate as f32).max(64.0);

    match *gen {
        GeneratorNode::DirectVarispeed {
            rate,
            offset_beats,
            reverse,
        } => render_varispeed(
            src,
            target_frames,
            sample_rate,
            (rate * global_pitch_ratio).clamp(0.25, 2.5),
            offset_beats * beat_samples,
            reverse,
        ),

        GeneratorNode::BeatSlicer {
            steps,
            subdivision_beats,
            euclidean_pulses,
            pattern_seed,
            reverse_chance,
            pitch_jitter_semitones,
            slice_fade_ms,
            stutter_chance,
        } => render_beat_slicer(
            src,
            track,
            target_frames,
            sample_rate,
            beat_samples,
            steps.clamp(4, 32),
            subdivision_beats.clamp(0.125, 2.0),
            euclidean_pulses,
            pattern_seed,
            reverse_chance,
            pitch_jitter_semitones,
            global_pitch_ratio,
            slice_fade_ms,
            stutter_chance,
        ),

        GeneratorNode::GranularCloud {
            grain_ms,
            density_hz,
            scatter,
            pitch_semitones,
            harmonic_snap,
            reverse_chance,
            stereo_spread,
            drift_speed,
        } => render_granular_cloud(
            src,
            track,
            scale_mode,
            target_frames,
            sample_rate,
            grain_ms,
            density_hz,
            scatter,
            pitch_semitones + global_transpose_st,
            harmonic_snap,
            reverse_chance,
            stereo_spread,
            drift_speed,
            rng,
        ),

        GeneratorNode::SpectralStretch {
            stretch,
            phase_randomness,
            shimmer_octave_mix,
            bin_smear,
            offset_ratio,
        } => render_spectral_stretch(
            src,
            target_frames,
            sample_rate,
            stretch,
            phase_randomness,
            shimmer_octave_mix,
            bin_smear,
            offset_ratio,
            rng,
            planner,
        ),

        GeneratorNode::ModalResonator {
            num_modes,
            base_octave,
            decay_secs,
            brightness,
            strike_drive,
            detune_cents,
            dry_exciter_mix,
        } => render_modal_resonator(
            src,
            track,
            scale_mode,
            target_frames,
            sample_rate,
            num_modes,
            base_octave,
            decay_secs,
            brightness,
            strike_drive,
            detune_cents,
            dry_exciter_mix,
            global_transpose_st,
        ),

        GeneratorNode::SpectralVocoder {
            carrier_source_id,
            carrier_stem,
            carrier_offset_beats,
            carrier_rate,
            bands,
            env_smooth_ms,
        } => {
            let c_stems = stems_for_track(carrier_source_id);
            let carrier_raw = pick_stem(c_stems, carrier_stem);
            let carrier = render_varispeed(
                carrier_raw,
                target_frames,
                sample_rate,
                (carrier_rate * global_pitch_ratio).clamp(0.25, 2.5),
                carrier_offset_beats * beat_samples,
                false,
            );
            render_spectral_vocoder(
                src,
                &carrier,
                target_frames,
                sample_rate,
                bands.clamp(8, 32),
                env_smooth_ms,
                planner,
            )
        }

        GeneratorNode::SubHarmonicPulse {
            octave,
            follow_transients,
            drive,
            cutoff_hz,
            glide_ms,
            fifth_mix,
        } => render_sub_harmonic_pulse(
            src,
            track,
            scale_mode,
            target_frames,
            sample_rate,
            beat_samples,
            octave,
            follow_transients,
            drive,
            cutoff_hz,
            glide_ms,
            fifth_mix,
            global_transpose_st,
        ),
    }
}

fn render_varispeed(
    src: &StereoBuffer,
    target_frames: usize,
    sample_rate: u32,
    rate: f32,
    offset_samples: f32,
    reverse: bool,
) -> StereoBuffer {
    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];
    let src_len = src.len() as f32;
    let dir = if reverse { -1.0 } else { 1.0 };
    let step = rate * dir;
    let mut pos = offset_samples.rem_euclid(src_len);

    // Smooth crossfade near wraparound point to prevent clicks.
    let fade = (sample_rate as f32 * 0.015).min(src_len * 0.1);
    for i in 0..target_frames {
        let p = pos.rem_euclid(src_len);
        let mut l = sample_hermite(&src.left, p);
        let mut r = sample_hermite(&src.right, p);
        if p < fade {
            let g = p / fade.max(1.0);
            l *= g;
            r *= g;
        } else if p > src_len - fade {
            let g = (src_len - p) / fade.max(1.0);
            l *= g;
            r *= g;
        }
        left[i] = l;
        right[i] = r;
        pos += step;
    }
    StereoBuffer::from_channels(sample_rate, left, right)
}

/// Bjorklund Euclidean rhythm generator returning a boolean trigger pattern of length `steps`.
fn euclidean_pattern(steps: usize, pulses: usize) -> Vec<bool> {
    let s = steps.max(1);
    let p = pulses.clamp(1, s);
    let mut pat = vec![false; s];
    for i in 0..s {
        let prev = ((i * p) / s) as isize;
        let curr = (((i + 1) * p) / s) as isize;
        if curr > prev {
            pat[i] = true;
        }
    }
    pat
}

#[allow(clippy::too_many_arguments)]
fn render_beat_slicer(
    src: &StereoBuffer,
    track: &SourceTrack,
    target_frames: usize,
    sample_rate: u32,
    beat_samples: f32,
    steps: usize,
    subdivision_beats: f32,
    euclidean_pulses: usize,
    pattern_seed: u64,
    reverse_chance: f32,
    pitch_jitter_semitones: f32,
    global_pitch_ratio: f32,
    slice_fade_ms: f32,
    stutter_chance: f32,
) -> StereoBuffer {
    let mut out = StereoBuffer::silence(sample_rate, target_frames);
    let mut pat_rng = DeterministicRng::from_seed(pattern_seed, "beat_slicer", &[steps as u64]);

    let step_len = ((beat_samples * subdivision_beats).round() as usize).max(128);
    let pulses = euclidean_pulses.clamp((steps / 3).max(2), steps);
    let euclid = euclidean_pattern(steps, pulses);

    // Map track onset anchors into the current buffer coordinate space.
    let sr_ratio = sample_rate as f32 / track.meta.sample_rate.max(1) as f32;
    let mut anchors: Vec<usize> = track
        .meta
        .onset_frames
        .iter()
        .map(|&f| ((f as f32 * sr_ratio) as usize) % src.len().max(1))
        .collect();
    if anchors.len() < 4 {
        anchors = (0..8).map(|k| (k * src.len()) / 8).collect();
    }

    // Build a repeating bar-length slice sequence (so the result has a catchy, memorable groove!).
    let mut step_sources = Vec::with_capacity(steps);
    let mut step_revs = Vec::with_capacity(steps);
    let mut step_rates = Vec::with_capacity(steps);
    let mut step_stutters = Vec::with_capacity(steps);

    let musical_shifts = [-12.0f32, -7.0, -5.0, 0.0, 0.0, 0.0, 5.0, 7.0, 12.0];
    let mut cur_anchor_idx = pat_rng.range_usize(0, anchors.len());

    for _ in 0..steps {
        // Markov-like hop: 55% advance nearby, 45% jump to another onset.
        if pat_rng.chance(0.55) {
            cur_anchor_idx = (cur_anchor_idx + 1) % anchors.len();
        } else {
            cur_anchor_idx = pat_rng.range_usize(0, anchors.len());
        }
        step_sources.push(anchors[cur_anchor_idx]);
        step_revs.push(pat_rng.chance(reverse_chance.clamp(0.0, 0.75)));
        let jitter = if pitch_jitter_semitones > 0.25 && pat_rng.chance(0.35) {
            let pick = *pat_rng.choose(&musical_shifts).unwrap_or(&0.0);
            pick.clamp(-pitch_jitter_semitones, pitch_jitter_semitones)
        } else {
            0.0
        };
        step_rates.push((global_pitch_ratio * 2.0f32.powf(jitter / 12.0)).clamp(0.4, 2.2));
        step_stutters.push(pat_rng.chance(stutter_chance.clamp(0.0, 0.45)));
    }

    let fade_samples = ((slice_fade_ms.clamp(2.0, 30.0) * 0.001 * sample_rate as f32) as usize)
        .min(step_len / 3)
        .max(8);

    let mut write_pos = 0usize;
    let mut step_idx = 0usize;
    while write_pos < target_frames {
        let s_idx = step_idx % steps;
        let len = step_len.min(target_frames - write_pos);
        if euclid[s_idx] {
            let base_src = step_sources[s_idx] as f32;
            let rev = step_revs[s_idx];
            let rate = step_rates[s_idx];
            let stutter = step_stutters[s_idx];
            let sub_len = if stutter { (len / 2).max(64) } else { len };

            for i in 0..len {
                let local_i = i % sub_len;
                let read_offset = if rev {
                    (sub_len - 1 - local_i) as f32 * rate
                } else {
                    local_i as f32 * rate
                };
                let pos = base_src + read_offset;

                // Smooth Hann-like edge fade on each sub-slice.
                let mut env = 1.0f32;
                let f_len = fade_samples.min(sub_len / 2).max(1);
                if local_i < f_len {
                    env = 0.5 - 0.5 * (PI * local_i as f32 / f_len as f32).cos();
                } else if local_i + f_len >= sub_len {
                    let rem = sub_len - 1 - local_i;
                    env = 0.5 - 0.5 * (PI * rem as f32 / f_len as f32).cos();
                }

                out.left[write_pos + i] = sample_hermite(&src.left, pos) * env;
                out.right[write_pos + i] = sample_hermite(&src.right, pos) * env;
            }
        }
        write_pos += step_len;
        step_idx += 1;
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn render_granular_cloud(
    src: &StereoBuffer,
    track: &SourceTrack,
    scale_mode: ScaleMode,
    target_frames: usize,
    sample_rate: u32,
    grain_ms: f32,
    density_hz: f32,
    scatter: f32,
    pitch_semitones: f32,
    harmonic_snap: bool,
    reverse_chance: f32,
    stereo_spread: f32,
    drift_speed: f32,
    rng: &mut DeterministicRng,
) -> StereoBuffer {
    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];

    let grain_len = ((grain_ms.clamp(35.0, 320.0) * 0.001 * sample_rate as f32) as usize)
        .clamp(256, target_frames.max(256));
    let density = density_hz.clamp(4.0, 42.0);
    let hop = ((sample_rate as f32 / density) as usize).max(128);
    let overlap = (grain_len as f32 / hop as f32).max(1.0);
    let norm_gain = 1.0 / overlap.sqrt();

    // Scale-friendly pitch offsets if harmonic_snap is enabled.
    let scale = scale_mode.intervals(&track.meta.dominant_scale, track.meta.key_root);
    let mut allowed_ratios = vec![0.5f32, 1.0, 1.5, 2.0];
    if harmonic_snap && !scale.is_empty() {
        allowed_ratios.clear();
        let root = track.meta.key_root as i32;
        for &pc in &scale {
            let diff = ((pc as i32 - root).rem_euclid(12)) as f32;
            // Favor consonant octave/fifth/fourth/third ratios.
            if [0.0, 3.0, 4.0, 5.0, 7.0, 10.0].contains(&diff) {
                allowed_ratios.push(2.0f32.powf((diff - 12.0) / 12.0));
                allowed_ratios.push(2.0f32.powf(diff / 12.0));
            }
        }
        if allowed_ratios.is_empty() {
            allowed_ratios.push(1.0);
        }
    }

    let base_ratio = 2.0f32.powf(pitch_semitones.clamp(-14.0, 14.0) / 12.0);
    let src_len = src.len() as f32;
    let start_cursor = rng.f32() * src_len;

    // Precompute Hann grain window.
    let win: Vec<f32> = (0..grain_len)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / grain_len as f32).cos())
        .collect();

    let mut out_pos = 0usize;
    while out_pos < target_frames {
        let progress = out_pos as f32 / target_frames.max(1) as f32;
        let jitter = (rng.f32() * 2.0 - 1.0) * scatter.clamp(0.0, 1.0) * src_len * 0.45;
        let read_start = (start_cursor + progress * src_len * drift_speed.clamp(0.05, 1.5) + jitter)
            .rem_euclid(src_len);

        let rev = rng.chance(reverse_chance.clamp(0.0, 0.7));
        let extra_ratio = if harmonic_snap && rng.chance(0.45) {
            *rng.choose(&allowed_ratios).unwrap_or(&1.0)
        } else {
            1.0
        };
        let step = (base_ratio * extra_ratio).clamp(0.35, 2.4) * if rev { -1.0 } else { 1.0 };

        let pan = ((rng.f32() * 2.0 - 1.0) * stereo_spread.clamp(0.0, 1.0)).clamp(-0.95, 0.95);
        let angle = (pan + 1.0) * 0.25 * PI;
        let gl = angle.cos() * norm_gain;
        let gr = angle.sin() * norm_gain;

        let end = (out_pos + grain_len).min(target_frames);
        let mut p = read_start;
        for i in out_pos..end {
            let w = win[i - out_pos];
            let sl = sample_hermite(&src.left, p);
            let sr_s = sample_hermite(&src.right, p);
            left[i] += sl * w * gl;
            right[i] += sr_s * w * gr;
            p += step;
        }

        let hop_jitter = ((rng.f32() * 0.35 + 0.82) * hop as f32) as usize;
        out_pos += hop_jitter.max(96);
    }

    StereoBuffer::from_channels(sample_rate, left, right)
}

#[allow(clippy::too_many_arguments)]
fn render_spectral_stretch(
    src: &StereoBuffer,
    target_frames: usize,
    sample_rate: u32,
    stretch: f32,
    phase_randomness: f32,
    shimmer_octave_mix: f32,
    bin_smear: usize,
    offset_ratio: f32,
    rng: &mut DeterministicRng,
    planner: &mut FftPlanner<f32>,
) -> StereoBuffer {
    let fft_size = if sample_rate <= 24000 { 1024usize } else { 2048usize };
    let hop = fft_size / 4;
    if src.len() < fft_size {
        return render_varispeed(src, target_frames, sample_rate, 1.0, 0.0, false);
    }

    let fft = planner.plan_fft_forward(fft_size);
    let ifft = planner.plan_fft_inverse(fft_size);
    let win: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / fft_size as f32).cos())
        .collect();

    let stretch_c = stretch.clamp(1.2, 10.0);
    let phase_rand = phase_randomness.clamp(0.15, 1.0);
    let shimmer = shimmer_octave_mix.clamp(0.0, 0.55);
    let smear = bin_smear.min(4);
    let bins = fft_size / 2 + 1;
    let inv_n = 1.0 / fft_size as f32;

    let mut out_l = vec![0.0f32; target_frames + fft_size];
    let mut out_r = vec![0.0f32; target_frames + fft_size];
    let mut norm = vec![0.0f32; target_frames + fft_size];

    let mut work_l = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut work_r = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut mag_l = vec![0.0f32; bins];
    let mut mag_r = vec![0.0f32; bins];
    let mut tmp_m = vec![0.0f32; bins];

    let src_usable = (src.len() - fft_size).max(1) as f32;
    let mut read_pos = (offset_ratio.clamp(0.0, 0.95) * src_usable).rem_euclid(src_usable);
    let read_step = hop as f32 / stretch_c;

    let mut write_pos = 0usize;
    while write_pos < target_frames {
        let r_idx = (read_pos.floor() as usize).min(src.len() - fft_size);
        for i in 0..fft_size {
            let w = win[i];
            work_l[i] = Complex::new(src.left[r_idx + i] * w, 0.0);
            work_r[i] = Complex::new(src.right[r_idx + i] * w, 0.0);
        }
        fft.process(&mut work_l);
        fft.process(&mut work_r);

        for k in 0..bins {
            mag_l[k] = (work_l[k].re * work_l[k].re + work_l[k].im * work_l[k].im).sqrt();
            mag_r[k] = (work_r[k].re * work_r[k].re + work_r[k].im * work_r[k].im).sqrt();
        }

        // Optional local bin blur for velvety spectral smoothing.
        if smear > 0 {
            for arr in [&mut mag_l, &mut mag_r] {
                for k in 0..bins {
                    let lo = k.saturating_sub(smear);
                    let hi = (k + smear).min(bins - 1);
                    let mut acc = 0.0f32;
                    for j in lo..=hi {
                        acc += arr[j];
                    }
                    tmp_m[k] = acc / (hi - lo + 1) as f32;
                }
                arr.copy_from_slice(&tmp_m);
            }
        }

        // Optional octave-up shimmer harmonics (softly rolled off above 6 kHz).
        if shimmer > 0.01 {
            let max_k = bins / 2;
            for k in (1..max_k).rev() {
                let roll = 1.0 - (k as f32 / max_k as f32) * 0.65;
                mag_l[k * 2] += mag_l[k] * shimmer * roll;
                mag_r[k * 2] += mag_r[k] * shimmer * roll;
            }
        }

        // Reconstruct with randomized / partially coherent stereo phase.
        work_l[0] = Complex::new(mag_l[0], 0.0);
        work_r[0] = Complex::new(mag_r[0], 0.0);
        work_l[bins - 1] = Complex::new(mag_l[bins - 1], 0.0);
        work_r[bins - 1] = Complex::new(mag_r[bins - 1], 0.0);

        for k in 1..bins - 1 {
            let orig_pl = work_l[k].im.atan2(work_l[k].re);
            let orig_pr = work_r[k].im.atan2(work_r[k].re);
            let rp_l = rng.f32() * TAU;
            // Keep low frequencies (<160 Hz) phase-coherent between L & R to prevent mono bass cancellation!
            let freq = k as f32 * sample_rate as f32 / fft_size as f32;
            let rp_r = if freq < 160.0 {
                rp_l
            } else {
                rp_l + (rng.f32() * 2.0 - 1.0) * 1.1
            };
            let pl = orig_pl * (1.0 - phase_rand) + rp_l * phase_rand;
            let pr = orig_pr * (1.0 - phase_rand) + rp_r * phase_rand;

            work_l[k] = Complex::new(mag_l[k] * pl.cos(), mag_l[k] * pl.sin());
            work_r[k] = Complex::new(mag_r[k] * pr.cos(), mag_r[k] * pr.sin());
            work_l[fft_size - k] = work_l[k].conj();
            work_r[fft_size - k] = work_r[k].conj();
        }

        ifft.process(&mut work_l);
        ifft.process(&mut work_r);

        for i in 0..fft_size {
            let w = win[i];
            out_l[write_pos + i] += work_l[i].re * inv_n * w;
            out_r[write_pos + i] += work_r[i].re * inv_n * w;
            norm[write_pos + i] += w * w;
        }

        write_pos += hop;
        read_pos = (read_pos + read_step).rem_euclid(src_usable);
    }

    let mut final_l = Vec::with_capacity(target_frames);
    let mut final_r = Vec::with_capacity(target_frames);
    for i in 0..target_frames {
        let d = norm[i].max(1e-4);
        final_l.push(out_l[i] / d);
        final_r.push(out_r[i] / d);
    }
    StereoBuffer::from_channels(sample_rate, final_l, final_r)
}

#[allow(clippy::too_many_arguments)]
fn render_modal_resonator(
    src: &StereoBuffer,
    track: &SourceTrack,
    scale_mode: ScaleMode,
    target_frames: usize,
    sample_rate: u32,
    num_modes: usize,
    base_octave: i8,
    decay_secs: f32,
    brightness: f32,
    strike_drive: f32,
    detune_cents: f32,
    dry_exciter_mix: f32,
    global_transpose_st: f32,
) -> StereoBuffer {
    let scale = scale_mode.intervals(&track.meta.dominant_scale, track.meta.key_root);
    let modes_count = num_modes.clamp(4, 12);
    let oct_base = (base_octave.clamp(-1, 2) as i32 + 4) * 12; // MIDI ~36..72

    struct Mode {
        c_re_l: f32,
        c_im_l: f32,
        c_re_r: f32,
        c_im_r: f32,
        z_re_l: f32,
        z_im_l: f32,
        z_re_r: f32,
        z_im_r: f32,
        gain: f32,
    }

    let sr = sample_rate as f32;
    let base_decay = decay_secs.clamp(0.12, 2.6);
    let bright = brightness.clamp(0.15, 1.0);
    let detune_ratio = 2.0f32.powf(detune_cents.clamp(0.0, 22.0) / 1200.0);

    let mut modes = Vec::with_capacity(modes_count);
    for m in 0..modes_count {
        let pc = scale[m % scale.len()] as i32;
        let oct_step = (m / scale.len()) as i32 * 12;
        let midi = (oct_base + pc + oct_step) as f32 + global_transpose_st;
        let freq = midi_to_hz(midi).clamp(65.0, sr * 0.36);

        // Higher modes decay slightly faster (natural acoustic wood/metal/string physics).
        let mode_decay = (base_decay / (1.0 + 0.25 * m as f32)).max(0.06);
        let r = (-1.0 / (mode_decay * sr)).exp().min(0.9996);
        let w_l = TAU * freq / sr;
        let w_r = TAU * (freq * detune_ratio).min(sr * 0.42) / sr;
        let tilt = (1.0 / (1.0 + m as f32 * (1.2 - bright))).max(0.08);
        // Scale excitation gain proportionally to (1 - r) so resonant gain stays well-behaved.
        let gain = (1.0 - r) * 5.2 * tilt;

        modes.push(Mode {
            c_re_l: r * w_l.cos(),
            c_im_l: r * w_l.sin(),
            c_re_r: r * w_r.cos(),
            c_im_r: r * w_r.sin(),
            z_re_l: 0.0,
            z_im_l: 0.0,
            z_re_r: 0.0,
            z_im_r: 0.0,
            gain,
        });
    }

    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];
    let drive = strike_drive.clamp(0.5, 4.0);
    let dry = dry_exciter_mix.clamp(0.0, 0.45);
    let src_len = src.len();
    let inv_modes = 1.0 / (modes_count as f32).sqrt();

    for i in 0..target_frames {
        let si = i % src_len;
        let xl = (src.left[si] * drive).tanh();
        let xr = (src.right[si] * drive).tanh();

        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for md in &mut modes {
            let n_re_l = md.c_re_l * md.z_re_l - md.c_im_l * md.z_im_l + xl * md.gain;
            let n_im_l = md.c_re_l * md.z_im_l + md.c_im_l * md.z_re_l;
            md.z_re_l = n_re_l;
            md.z_im_l = n_im_l;

            let n_re_r = md.c_re_r * md.z_re_r - md.c_im_r * md.z_im_r + xr * md.gain;
            let n_im_r = md.c_re_r * md.z_im_r + md.c_im_r * md.z_re_r;
            md.z_re_r = n_re_r;
            md.z_im_r = n_im_r;

            acc_l += n_re_l;
            acc_r += n_re_r;
        }
        left[i] = (acc_l * inv_modes).tanh() * 0.85 + src.left[si] * dry;
        right[i] = (acc_r * inv_modes).tanh() * 0.85 + src.right[si] * dry;
    }

    StereoBuffer::from_channels(sample_rate, left, right)
}

fn render_spectral_vocoder(
    modulator: &StereoBuffer,
    carrier: &StereoBuffer,
    target_frames: usize,
    sample_rate: u32,
    bands: usize,
    env_smooth_ms: f32,
    planner: &mut FftPlanner<f32>,
) -> StereoBuffer {
    let fft_size = 1024usize;
    let hop = 256usize;
    if modulator.len() < fft_size || carrier.len() < fft_size {
        return carrier.slice(0, target_frames);
    }

    let fft = planner.plan_fft_forward(fft_size);
    let ifft = planner.plan_fft_inverse(fft_size);
    let win: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / fft_size as f32).cos())
        .collect();
    let bins = fft_size / 2 + 1;

    // Precompute log-spaced bin edges for vocoder bands.
    let mut edges = Vec::with_capacity(bands + 1);
    let f_min = 60.0f32;
    let f_max = (sample_rate as f32 * 0.45).max(2000.0);
    for b in 0..=bands {
        let frac = b as f32 / bands as f32;
        let hz = f_min * (f_max / f_min).powf(frac);
        let bin = ((hz * fft_size as f32 / sample_rate as f32).round() as usize).clamp(1, bins - 1);
        edges.push(bin);
    }
    edges[0] = 1;
    edges[bands] = bins;

    let frame_dt = hop as f32 / sample_rate as f32;
    let smooth_sec = (env_smooth_ms.clamp(8.0, 180.0) * 0.001).max(frame_dt);
    let alpha = (-frame_dt / smooth_sec).exp().clamp(0.0, 0.96);

    let mut out_l = vec![0.0f32; target_frames + fft_size];
    let mut out_r = vec![0.0f32; target_frames + fft_size];
    let mut norm = vec![0.0f32; target_frames + fft_size];

    let mut mod_fft = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut car_l = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut car_r = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut band_env = vec![0.0f32; bands];
    let inv_n = 1.0 / fft_size as f32;

    let mut pos = 0usize;
    while pos < target_frames {
        for i in 0..fft_size {
            let mi = (pos + i) % modulator.len();
            let ci = (pos + i) % carrier.len();
            let w = win[i];
            let m_mono = 0.5 * (modulator.left[mi] + modulator.right[mi]);
            mod_fft[i] = Complex::new(m_mono * w, 0.0);
            car_l[i] = Complex::new(carrier.left[ci] * w, 0.0);
            car_r[i] = Complex::new(carrier.right[ci] * w, 0.0);
        }
        fft.process(&mut mod_fft);
        fft.process(&mut car_l);
        fft.process(&mut car_r);

        for b in 0..bands {
            let lo = edges[b];
            let hi = edges[b + 1].max(lo + 1).min(bins);
            let mut m_e = 0.0f32;
            let mut c_e = 0.0f32;
            for k in lo..hi {
                m_e += (mod_fft[k].re * mod_fft[k].re + mod_fft[k].im * mod_fft[k].im).sqrt();
                let cl = (car_l[k].re * car_l[k].re + car_l[k].im * car_l[k].im).sqrt();
                let cr = (car_r[k].re * car_r[k].re + car_r[k].im * car_r[k].im).sqrt();
                c_e += 0.5 * (cl + cr);
            }
            let cnt = (hi - lo) as f32;
            let m_avg = m_e / cnt;
            let c_avg = (c_e / cnt).max(1e-4);
            band_env[b] = alpha * band_env[b] + (1.0 - alpha) * m_avg;
            let gain = (band_env[b] / (c_avg + 0.02)).clamp(0.0, 4.5);

            for k in lo..hi {
                car_l[k] *= gain;
                car_r[k] *= gain;
                if k > 0 && k < bins - 1 {
                    car_l[fft_size - k] = car_l[k].conj();
                    car_r[fft_size - k] = car_r[k].conj();
                }
            }
        }

        ifft.process(&mut car_l);
        ifft.process(&mut car_r);

        for i in 0..fft_size {
            let w = win[i];
            out_l[pos + i] += car_l[i].re * inv_n * w;
            out_r[pos + i] += car_r[i].re * inv_n * w;
            norm[pos + i] += w * w;
        }
        pos += hop;
    }

    let mut fl = Vec::with_capacity(target_frames);
    let mut fr = Vec::with_capacity(target_frames);
    for i in 0..target_frames {
        let d = norm[i].max(1e-4);
        fl.push(out_l[i] / d);
        fr.push(out_r[i] / d);
    }
    StereoBuffer::from_channels(sample_rate, fl, fr)
}

#[allow(clippy::too_many_arguments)]
fn render_sub_harmonic_pulse(
    src: &StereoBuffer,
    track: &SourceTrack,
    scale_mode: ScaleMode,
    target_frames: usize,
    sample_rate: u32,
    beat_samples: f32,
    octave: i8,
    follow_transients: bool,
    drive: f32,
    cutoff_hz: f32,
    glide_ms: f32,
    fifth_mix: f32,
    global_transpose_st: f32,
) -> StereoBuffer {
    let scale = scale_mode.intervals(&track.meta.dominant_scale, track.meta.key_root);
    let oct_midi = (octave.clamp(1, 3) as i32 + 1) * 12; // ~24..48 (C1..C3)
    // Build a simple 4-bar bass movement locked strictly to the track's detected scale.
    let prog_indices = [0usize, 0, 3.min(scale.len() - 1), 4.min(scale.len() - 1)];
    let notes_hz: [f32; 4] = std::array::from_fn(|i| {
        let pc = scale[prog_indices[i] % scale.len()] as i32;
        midi_to_hz((oct_midi + pc) as f32 + global_transpose_st).clamp(32.0, 140.0)
    });

    let sr = sample_rate as f32;
    let bar_samples = (beat_samples * 4.0).max(1024.0);
    let glide_coeff = (-1.0 / ((glide_ms.clamp(5.0, 220.0) * 0.001) * sr)).exp();
    let atk = (-1.0 / (0.008 * sr)).exp();
    let rel = (-1.0 / ((if follow_transients { 0.14 } else { 0.35 }) * sr)).exp();
    let fc = cutoff_hz.clamp(65.0, 420.0);
    let lp_a = 1.0 - (-TAU * fc / sr).exp();

    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];

    let mut cur_hz = notes_hz[0];
    let mut phase1 = 0.0f32;
    let mut phase5 = 0.0f32;
    let mut env = 0.0f32;
    let mut lp1 = 0.0f32;
    let mut lp2 = 0.0f32;
    let drv = drive.clamp(0.8, 3.5);
    let fifth = fifth_mix.clamp(0.0, 0.5);

    for i in 0..target_frames {
        let si = i % src.len();
        let x = 0.5 * (src.left[si].abs() + src.right[si].abs());
        env = if x > env {
            atk * env + (1.0 - atk) * x
        } else {
            rel * env + (1.0 - rel) * x
        };

        let bar = ((i as f32 / bar_samples).floor() as usize) % 4;
        let target_hz = notes_hz[bar];
        cur_hz = glide_coeff * cur_hz + (1.0 - glide_coeff) * target_hz;

        phase1 = (phase1 + cur_hz / sr).fract();
        phase5 = (phase5 + (cur_hz * 1.4983) / sr).fract();

        // Warm analog sine + soft sawtooth blend + optional fifth overtone.
        let saw = 2.0 * phase1 - 1.0;
        let osc = (TAU * phase1).sin() * 0.72 + saw * 0.28 + (TAU * phase5).sin() * fifth;
        let shaped = (osc * drv).tanh();

        // 2-pole gentle warm lowpass
        lp1 += lp_a * (shaped - lp1);
        lp2 += lp_a * (lp1 - lp2);

        let amp = (env * 2.8).min(1.0);
        let s = lp2 * amp * 0.85;
        left[i] = s;
        right[i] = s;
    }

    StereoBuffer::from_channels(sample_rate, left, right)
}
