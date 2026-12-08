use crate::synth_fixture::midi_to_hz;
use afterglow_core::{EffectNode, FilterMode, ScaleMode, SourceTrackMeta, StereoBuffer};
use rustfft::{num_complex::Complex, FftPlanner};
use std::f32::consts::{PI, TAU};

pub fn apply_effect(
    buf: &mut StereoBuffer,
    fx: &EffectNode,
    meta: &SourceTrackMeta,
    tempo_mult: f32,
    global_transpose_st: f32,
    scale_mode: ScaleMode,
    planner: &mut FftPlanner<f32>,
) {
    if buf.is_empty() {
        return;
    }
    let sr = buf.sample_rate as f32;
    let eff_bpm = (meta.bpm * tempo_mult).clamp(45.0, 220.0);
    let beat_secs = 60.0 / eff_bpm;

    match *fx {
        EffectNode::SvfFilter {
            mode,
            cutoff_hz,
            resonance,
            lfo_rate_beats,
            lfo_depth,
            env_follow,
            ..
        } => apply_svf(
            buf,
            mode,
            cutoff_hz,
            resonance,
            lfo_rate_beats,
            lfo_depth,
            env_follow,
            beat_secs,
        ),

        EffectNode::TapeWarmth {
            drive,
            wow_hz,
            wow_depth_ms,
            flutter_hz,
            flutter_depth_ms,
            hf_rolloff_hz,
            asymmetry,
            ..
        } => apply_tape_warmth(
            buf,
            drive,
            wow_hz,
            wow_depth_ms,
            flutter_hz,
            flutter_depth_ms,
            hf_rolloff_hz,
            asymmetry,
        ),

        EffectNode::TunedComb {
            pitch_offset_semitones,
            feedback,
            damping_hz,
            mix,
            ..
        } => {
            let scale = scale_mode.intervals(&meta.dominant_scale, meta.key_root);
            let raw_midi = 48.0 + meta.key_root as f32 + pitch_offset_semitones + global_transpose_st;
            let snapped = snap_midi_to_scale(raw_midi, &scale);
            let freq = midi_to_hz(snapped).clamp(55.0, 900.0);
            apply_tuned_comb(buf, freq, feedback, damping_hz, mix);
        }

        EffectNode::TempoDelay {
            delay_beats_l,
            delay_beats_r,
            feedback,
            damping_hz,
            ping_pong,
            mix,
            ..
        } => apply_tempo_delay(
            buf,
            delay_beats_l * beat_secs,
            delay_beats_r * beat_secs,
            feedback,
            damping_hz,
            ping_pong,
            mix,
        ),

        EffectNode::FdnReverb {
            room_size,
            decay,
            damping_hz,
            shimmer_mix,
            modulation,
            mix,
            ..
        } => apply_fdn_reverb(buf, room_size, decay, damping_hz, shimmer_mix, modulation, mix),

        EffectNode::ChorusPhaser {
            rate_hz,
            depth_ms,
            feedback,
            mix,
            ..
        } => apply_chorus_phaser(buf, rate_hz, depth_ms, feedback, mix),

        EffectNode::LoFiDecimate {
            sample_rate_div,
            bit_depth,
            post_lpf_hz,
            mix,
            ..
        } => apply_lofi_decimate(buf, sample_rate_div, bit_depth, post_lpf_hz, mix),

        EffectNode::SpectralTiltShift {
            shift_bins,
            tilt_db,
            smear,
            gate_floor,
            mix,
            ..
        } => apply_spectral_tilt_shift(buf, shift_bins, tilt_db, smear, gate_floor, mix, planner),

        EffectNode::StereoSculpt {
            width,
            pan,
            haas_ms,
            mono_bass_hz,
            ..
        } => apply_stereo_sculpt(buf, width, pan, haas_ms, mono_bass_hz),

        EffectNode::DynamicPump {
            rate_beats,
            depth,
            shape,
            swing,
            ..
        } => apply_dynamic_pump(buf, rate_beats * beat_secs, depth, shape, swing),

        EffectNode::IterativeDrift {
            iterations,
            smear,
            tape_drive,
            pitch_drift_cents,
            dna_reinject,
            ..
        } => apply_iterative_drift(
            buf,
            iterations,
            smear,
            tape_drive,
            pitch_drift_cents,
            dna_reinject,
            sr,
        ),
    }
}

fn snap_midi_to_scale(midi: f32, scale: &[u8]) -> f32 {
    if scale.is_empty() {
        return midi.round();
    }
    let rounded = midi.round() as i32;
    let mut best = rounded;
    let mut best_dist = 99;
    for delta in -6..=6 {
        let cand = rounded + delta;
        let pc = cand.rem_euclid(12) as u8;
        if scale.contains(&pc) && delta.abs() < best_dist {
            best_dist = delta.abs();
            best = cand;
        }
    }
    best as f32
}

/// Cytomic / trapezoidal-integrated State Variable Filter — unconditionally stable under modulation.
#[allow(clippy::too_many_arguments)]
fn apply_svf(
    buf: &mut StereoBuffer,
    mode: FilterMode,
    cutoff_hz: f32,
    resonance: f32,
    lfo_rate_beats: f32,
    lfo_depth: f32,
    env_follow: f32,
    beat_secs: f32,
) {
    let sr = buf.sample_rate as f32;
    let base_fc = cutoff_hz.clamp(50.0, sr * 0.42);
    let q = (0.55 + resonance.clamp(0.0, 0.82) * 5.2).clamp(0.55, 6.0);
    let k = 1.0 / q;
    let lfo_hz = 1.0 / (lfo_rate_beats.clamp(0.25, 16.0) * beat_secs).max(0.08);
    let depth = lfo_depth.clamp(0.0, 1.5);
    let env_amt = env_follow.clamp(-1.0, 1.5);

    let mut ic1_l = 0.0f32;
    let mut ic2_l = 0.0f32;
    let mut ic1_r = 0.0f32;
    let mut ic2_r = 0.0f32;
    let mut env = 0.0f32;
    let env_rel = (-1.0 / (0.045 * sr)).exp();

    for i in 0..buf.len() {
        let xl = buf.left[i];
        let xr = buf.right[i];
        let level = 0.5 * (xl.abs() + xr.abs());
        env = if level > env {
            0.85 * env + 0.15 * level
        } else {
            env_rel * env + (1.0 - env_rel) * level
        };

        let lfo = (TAU * lfo_hz * (i as f32 / sr)).sin();
        let mod_oct = lfo * depth + env * env_amt * 2.2;
        let fc = (base_fc * 2.0f32.powf(mod_oct)).clamp(45.0, sr * 0.43);

        let g = (PI * fc / sr).tan();
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        // Left
        let v3_l = xl - ic2_l;
        let v1_l = a1 * ic1_l + a2 * v3_l;
        let v2_l = ic2_l + a2 * ic1_l + a3 * v3_l;
        ic1_l = 2.0 * v1_l - ic1_l;
        ic2_l = 2.0 * v2_l - ic2_l;

        // Right
        let v3_r = xr - ic2_r;
        let v1_r = a1 * ic1_r + a2 * v3_r;
        let v2_r = ic2_r + a2 * ic1_r + a3 * v3_r;
        ic1_r = 2.0 * v1_r - ic1_r;
        ic2_r = 2.0 * v2_r - ic2_r;

        let (yl, yr) = match mode {
            FilterMode::LowPass => (v2_l, v2_r),
            FilterMode::BandPass => (v1_l, v1_r),
            FilterMode::HighPass => (xl - k * v1_l - v2_l, xr - k * v1_r - v2_r),
            FilterMode::Notch => (xl - k * v1_l, xr - k * v1_r),
        };
        buf.left[i] = yl;
        buf.right[i] = yr;
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_tape_warmth(
    buf: &mut StereoBuffer,
    drive: f32,
    wow_hz: f32,
    wow_depth_ms: f32,
    flutter_hz: f32,
    flutter_depth_ms: f32,
    hf_rolloff_hz: f32,
    asymmetry: f32,
) {
    let sr = buf.sample_rate as f32;
    let drv = drive.clamp(0.8, 3.8);
    let asym = asymmetry.clamp(-0.22, 0.22);
    let wow_s = wow_depth_ms.clamp(0.0, 4.5) * 0.001 * sr;
    let flt_s = flutter_depth_ms.clamp(0.0, 1.5) * 0.001 * sr;
    let max_delay = ((wow_s + flt_s) * 2.0).ceil() as usize + 16;

    let mut dl = vec![0.0f32; max_delay];
    let mut dr = vec![0.0f32; max_delay];
    let mut write_idx = 0usize;

    let fc = hf_rolloff_hz.clamp(2200.0, sr * 0.44);
    let lp_a = 1.0 - (-TAU * fc / sr).exp();
    let mut lp_l = 0.0f32;
    let mut lp_r = 0.0f32;
    let norm = 1.0 / drv.tanh().max(0.5);
    let dc_comp = (asym * drv).tanh();

    for i in 0..buf.len() {
        dl[write_idx] = buf.left[i];
        dr[write_idx] = buf.right[i];

        let t = i as f32 / sr;
        let mod_l = (wow_s * (0.5 + 0.5 * (TAU * wow_hz.clamp(0.1, 2.5) * t).sin())
            + flt_s * (0.5 + 0.5 * (TAU * flutter_hz.clamp(3.0, 18.0) * t).sin()))
        .clamp(1.0, (max_delay - 3) as f32);
        let mod_r = (wow_s * (0.5 + 0.5 * (TAU * wow_hz.clamp(0.1, 2.5) * t + 0.4).sin())
            + flt_s * (0.5 + 0.5 * (TAU * flutter_hz.clamp(3.0, 18.0) * t + 0.7).sin()))
        .clamp(1.0, (max_delay - 3) as f32);

        let rl = read_delay_linear(&dl, write_idx, mod_l);
        let rr = read_delay_linear(&dr, write_idx, mod_r);

        // Warm asymmetric soft saturation (adds even + odd harmonics like magnetic tape).
        let sl = ((rl + asym) * drv).tanh() - dc_comp;
        let sr_v = ((rr + asym) * drv).tanh() - dc_comp;

        lp_l += lp_a * (sl * norm - lp_l);
        lp_r += lp_a * (sr_v * norm - lp_r);

        buf.left[i] = lp_l;
        buf.right[i] = lp_r;
        write_idx = (write_idx + 1) % max_delay;
    }
}

#[inline]
fn read_delay_linear(ring: &[f32], write_idx: usize, delay_samples: f32) -> f32 {
    let len = ring.len();
    let d_int = delay_samples.floor() as usize;
    let frac = delay_samples - delay_samples.floor();
    let i0 = (write_idx + len - (d_int % len)) % len;
    let i1 = (i0 + len - 1) % len;
    ring[i0] * (1.0 - frac) + ring[i1] * frac
}

fn apply_tuned_comb(
    buf: &mut StereoBuffer,
    freq_hz: f32,
    feedback: f32,
    damping_hz: f32,
    mix: f32,
) {
    let sr = buf.sample_rate as f32;
    let delay_l = (sr / freq_hz.clamp(110.0, 1200.0)).clamp(16.0, sr * 0.04);
    // Slight stereo detune for lush width without phase cancellation.
    let delay_r = (delay_l * 1.0045).min(sr * 0.04);
    let cap = (delay_r.ceil() as usize + 8).max(32);

    let mut rl = vec![0.0f32; cap];
    let mut rr = vec![0.0f32; cap];
    let mut w = 0usize;
    let fb = feedback.clamp(-0.68, 0.68);
    let wet = mix.clamp(0.0, 0.60);
    let dry = 1.0 - wet * 0.45;
    let lp_a = 1.0 - (-TAU * damping_hz.clamp(800.0, sr * 0.40) / sr).exp();
    // Clean 195 Hz 1-pole HPF in comb feedback loop so resonances sing clearly without mud!
    let hp_a = (-TAU * 195.0 / sr).exp();
    let mut damp_l = 0.0f32;
    let mut damp_r = 0.0f32;
    let mut hp_prev_l = 0.0f32;
    let mut hp_prev_r = 0.0f32;
    let mut hp_l = 0.0f32;
    let mut hp_r = 0.0f32;

    for i in 0..buf.len() {
        let xl = buf.left[i];
        let xr = buf.right[i];
        let yl = read_delay_linear(&rl, w, delay_l);
        let yr = read_delay_linear(&rr, w, delay_r);

        damp_l += lp_a * (yl - damp_l);
        damp_r += lp_a * (yr - damp_r);

        hp_l = hp_a * (hp_l + damp_l - hp_prev_l);
        hp_r = hp_a * (hp_r + damp_r - hp_prev_r);
        hp_prev_l = damp_l;
        hp_prev_r = damp_r;

        rl[w] = (xl + hp_l * fb).tanh();
        rr[w] = (xr + hp_r * fb).tanh();

        buf.left[i] = xl * dry + hp_l * wet;
        buf.right[i] = xr * dry + hp_r * wet;
        w = (w + 1) % cap;
    }
}

fn apply_tempo_delay(
    buf: &mut StereoBuffer,
    delay_l_secs: f32,
    delay_r_secs: f32,
    feedback: f32,
    damping_hz: f32,
    ping_pong: bool,
    mix: f32,
) {
    let sr = buf.sample_rate as f32;
    let dl_s = (delay_l_secs.clamp(0.04, 1.8) * sr).round() as usize;
    let dr_s = (delay_r_secs.clamp(0.04, 1.8) * sr).round() as usize;
    let cap = dl_s.max(dr_s) + 8;

    let mut ring_l = vec![0.0f32; cap];
    let mut ring_r = vec![0.0f32; cap];
    let mut w = 0usize;
    let fb = feedback.clamp(0.0, 0.68);
    let wet = mix.clamp(0.0, 0.58);
    let lp_a = 1.0 - (-TAU * damping_hz.clamp(900.0, sr * 0.40) / sr).exp();
    // Classic studio dub-delay 210 Hz high-pass on echoes keeps delays airy and never muddy!
    let hp_a = (-TAU * 210.0 / sr).exp();
    let mut fl = 0.0f32;
    let mut fr = 0.0f32;
    let mut hp_pl = 0.0f32;
    let mut hp_pr = 0.0f32;
    let mut hp_l = 0.0f32;
    let mut hp_r = 0.0f32;

    for i in 0..buf.len() {
        let xl = buf.left[i];
        let xr = buf.right[i];

        let yl = ring_l[(w + cap - dl_s) % cap];
        let yr = ring_r[(w + cap - dr_s) % cap];

        fl += lp_a * (yl - fl);
        fr += lp_a * (yr - fr);

        hp_l = hp_a * (hp_l + fl - hp_pl);
        hp_r = hp_a * (hp_r + fr - hp_pr);
        hp_pl = fl;
        hp_pr = fr;

        if ping_pong {
            ring_l[w] = (xl + hp_r * fb).tanh();
            ring_r[w] = (xr + hp_l * fb).tanh();
        } else {
            ring_l[w] = (xl + hp_l * fb).tanh();
            ring_r[w] = (xr + hp_r * fb).tanh();
        }

        buf.left[i] = xl + hp_l * wet;
        buf.right[i] = xr + hp_r * wet;
        w = (w + 1) % cap;
    }
}

/// 4x4 Hadamard Feedback Delay Network reverb with LFO modulation, 210 Hz de-mud HPF & optional shimmer.
fn apply_fdn_reverb(
    buf: &mut StereoBuffer,
    room_size: f32,
    decay: f32,
    damping_hz: f32,
    shimmer_mix: f32,
    modulation: f32,
    mix: f32,
) {
    let sr = buf.sample_rate as f32;
    let scale = (sr / 44100.0) * room_size.clamp(0.45, 2.0);
    let base_delays = [1187.0f32, 1559.0, 1987.0, 2411.0];
    let delays: [f32; 4] = std::array::from_fn(|k| (base_delays[k] * scale).clamp(64.0, sr * 0.25));
    let cap = (delays[3].ceil() as usize) + 64;

    let mut lines: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; cap]);
    let mut lp = [0.0f32; 4];
    let mut hp_prev = [0.0f32; 4];
    let mut hp_out = [0.0f32; 4];
    let mut w = 0usize;

    let fb = decay.clamp(0.2, 0.84);
    let wet = mix.clamp(0.0, 0.68);
    let dry = 1.0 - wet * 0.38;
    let lp_a = 1.0 - (-TAU * damping_hz.clamp(1200.0, sr * 0.42) / sr).exp();
    // Clean 220 Hz in-loop HPF eliminates boomy reverb mud buildup completely!
    let hp_a = (-TAU * 220.0 / sr).exp();
    let mod_depth = modulation.clamp(0.0, 1.0) * 14.0 * (sr / 44100.0);
    let shim = shimmer_mix.clamp(0.0, 0.30);
    let lfo_rates = [0.43f32, 0.61, 0.79, 0.97];

    let shim_cap = ((sr * 0.08) as usize).max(256);
    let mut shim_ring = vec![0.0f32; shim_cap];
    let mut shim_w = 0usize;
    let mut shim_r = 0.0f32;

    for i in 0..buf.len() {
        let xl = buf.left[i];
        let xr = buf.right[i];
        let t = i as f32 / sr;

        let mut tapped = [0.0f32; 4];
        for k in 0..4 {
            let d = (delays[k] + mod_depth * (TAU * lfo_rates[k] * t).sin())
                .clamp(8.0, (cap - 4) as f32);
            let s = read_delay_linear(&lines[k], w, d);
            lp[k] += lp_a * (s - lp[k]);
            hp_out[k] = hp_a * (hp_out[k] + lp[k] - hp_prev[k]);
            hp_prev[k] = lp[k];
            tapped[k] = hp_out[k];
        }

        let shim_sample = if shim > 0.01 {
            let avg = 0.25 * (tapped[0] + tapped[1] + tapped[2] + tapped[3]);
            shim_ring[shim_w] = avg;
            shim_w = (shim_w + 1) % shim_cap;
            shim_r = (shim_r + 2.0).rem_euclid(shim_cap as f32);
            let idx = shim_r as usize;
            let idx2 = (idx + shim_cap / 2) % shim_cap;
            let dist = ((shim_r - shim_w as f32).rem_euclid(shim_cap as f32)) / shim_cap as f32;
            let g1 = (PI * dist).sin();
            let g2 = (PI * ((dist + 0.5).fract())).sin();
            (shim_ring[idx] * g1 + shim_ring[idx2] * g2) * shim
        } else {
            0.0
        };

        let a = tapped[0];
        let b = tapped[1];
        let c = tapped[2];
        let d = tapped[3];
        let m0 = 0.5 * (a + b + c + d);
        let m1 = 0.5 * (a - b + c - d);
        let m2 = 0.5 * (a + b - c - d);
        let m3 = 0.5 * (a - b - c + d);

        let inj_l = xl * 0.55;
        let inj_r = xr * 0.55;
        lines[0][w] = (inj_l + m0 * fb + shim_sample).tanh();
        lines[1][w] = (inj_r + m1 * fb - shim_sample).tanh();
        lines[2][w] = (inj_l * 0.7 - inj_r * 0.3 + m2 * fb).tanh();
        lines[3][w] = (inj_r * 0.7 - inj_l * 0.3 + m3 * fb).tanh();

        let rev_l = 0.55 * (tapped[0] + tapped[2]) + 0.25 * (tapped[1] - tapped[3]);
        let rev_r = 0.55 * (tapped[1] + tapped[3]) + 0.25 * (tapped[2] - tapped[0]);

        buf.left[i] = xl * dry + rev_l * wet;
        buf.right[i] = xr * dry + rev_r * wet;
        w = (w + 1) % cap;
    }
}

fn apply_chorus_phaser(
    buf: &mut StereoBuffer,
    rate_hz: f32,
    depth_ms: f32,
    feedback: f32,
    mix: f32,
) {
    let sr = buf.sample_rate as f32;
    let base_s = 0.011 * sr;
    let depth_s = depth_ms.clamp(1.0, 9.0) * 0.001 * sr;
    let cap = ((base_s + depth_s * 2.0).ceil() as usize) + 16;
    let mut rl = vec![0.0f32; cap];
    let mut rr = vec![0.0f32; cap];
    let mut w = 0usize;
    let rate = rate_hz.clamp(0.08, 4.5);
    let fb = feedback.clamp(-0.55, 0.55);
    let wet = mix.clamp(0.0, 0.7);
    let dry = 1.0 - wet * 0.35;

    for i in 0..buf.len() {
        let t = i as f32 / sr;
        let d_l = (base_s + depth_s * (TAU * rate * t).sin()).clamp(2.0, (cap - 3) as f32);
        let d_r = (base_s + depth_s * (TAU * rate * t + PI * 0.65).sin()).clamp(2.0, (cap - 3) as f32);

        let yl = read_delay_linear(&rl, w, d_l);
        let yr = read_delay_linear(&rr, w, d_r);
        let xl = buf.left[i];
        let xr = buf.right[i];

        rl[w] = (xl + yl * fb).tanh();
        rr[w] = (xr + yr * fb).tanh();

        buf.left[i] = xl * dry + yl * wet;
        buf.right[i] = xr * dry + yr * wet;
        w = (w + 1) % cap;
    }
}

fn apply_lofi_decimate(
    buf: &mut StereoBuffer,
    sample_rate_div: f32,
    bit_depth: f32,
    post_lpf_hz: f32,
    mix: f32,
) {
    let sr = buf.sample_rate as f32;
    let div = sample_rate_div.clamp(1.0, 12.0);
    let levels = 2.0f32.powf(bit_depth.clamp(5.0, 14.0));
    let wet = mix.clamp(0.0, 0.85);
    let lp_a = 1.0 - (-TAU * post_lpf_hz.clamp(1200.0, sr * 0.42) / sr).exp();

    let mut phase = 0.0f32;
    let mut hold_l = 0.0f32;
    let mut hold_r = 0.0f32;
    let mut lp_l = 0.0f32;
    let mut lp_r = 0.0f32;

    for i in 0..buf.len() {
        phase += 1.0;
        if phase >= div {
            phase -= div;
            hold_l = (buf.left[i] * levels).round() / levels;
            hold_r = (buf.right[i] * levels).round() / levels;
        }
        lp_l += lp_a * (hold_l - lp_l);
        lp_r += lp_a * (hold_r - lp_r);

        buf.left[i] = buf.left[i] * (1.0 - wet) + lp_l * wet;
        buf.right[i] = buf.right[i] * (1.0 - wet) + lp_r * wet;
    }
}

fn apply_spectral_tilt_shift(
    buf: &mut StereoBuffer,
    shift_bins: i32,
    tilt_db: f32,
    smear: f32,
    gate_floor: f32,
    mix: f32,
    planner: &mut FftPlanner<f32>,
) {
    let fft_size = 1024usize;
    let hop = 256usize;
    let n = buf.len();
    if n < fft_size {
        return;
    }

    let fft = planner.plan_fft_forward(fft_size);
    let ifft = planner.plan_fft_inverse(fft_size);
    let win: Vec<f32> = (0..fft_size)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / fft_size as f32).cos())
        .collect();
    let bins = fft_size / 2 + 1;
    let inv_n = 1.0 / fft_size as f32;

    let shift = shift_bins.clamp(-4, 4);
    let tilt = tilt_db.clamp(-6.0, 5.0);
    let sm = smear.clamp(0.0, 0.82);
    let gate = gate_floor.clamp(0.0, 0.14);
    let wet = mix.clamp(0.0, 0.65);

    // Precompute spectral tilt gain curve anchored at 1 kHz.
    let tilt_curve: Vec<f32> = (0..bins)
        .map(|k| {
            let hz = (k as f32 * buf.sample_rate as f32 / fft_size as f32).max(40.0);
            let oct = (hz / 1000.0).log2();
            10.0f32.powf((tilt * oct / 3.0).clamp(-14.0, 10.0) / 20.0)
        })
        .collect();

    let mut out_l = vec![0.0f32; n];
    let mut out_r = vec![0.0f32; n];
    let mut norm = vec![0.0f32; n];

    let mut wl = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut wr = vec![Complex::new(0.0f32, 0.0f32); fft_size];
    let mut prev_ml = vec![0.0f32; bins];
    let mut prev_mr = vec![0.0f32; bins];
    let mut shifted_l = vec![Complex::new(0.0f32, 0.0f32); bins];
    let mut shifted_r = vec![Complex::new(0.0f32, 0.0f32); bins];

    let num_frames = (n - fft_size) / hop + 1;
    for f in 0..num_frames {
        let start = f * hop;
        for i in 0..fft_size {
            let w = win[i];
            wl[i] = Complex::new(buf.left[start + i] * w, 0.0);
            wr[i] = Complex::new(buf.right[start + i] * w, 0.0);
        }
        fft.process(&mut wl);
        fft.process(&mut wr);

        let mut max_m = 1e-6f32;
        for k in 1..bins {
            let m = (wl[k].re * wl[k].re + wl[k].im * wl[k].im).sqrt();
            if m > max_m {
                max_m = m;
            }
        }
        let thresh = max_m * gate;

        for k in 0..bins {
            shifted_l[k] = Complex::new(0.0, 0.0);
            shifted_r[k] = Complex::new(0.0, 0.0);
        }

        for k in 1..bins - 1 {
            let dst = (k as i32 + shift) as usize;
            if dst >= 1 && dst < bins - 1 {
                let ml_raw = (wl[k].re * wl[k].re + wl[k].im * wl[k].im).sqrt();
                let mr_raw = (wr[k].re * wr[k].re + wr[k].im * wr[k].im).sqrt();

                let ml = prev_ml[k] * sm + ml_raw * (1.0 - sm);
                let mr = prev_mr[k] * sm + mr_raw * (1.0 - sm);
                prev_ml[k] = ml;
                prev_mr[k] = mr;

                let gl = if ml < thresh { ml / thresh.max(1e-6) } else { 1.0 } * tilt_curve[dst];
                let gr = if mr < thresh { mr / thresh.max(1e-6) } else { 1.0 } * tilt_curve[dst];

                let pl = wl[k].im.atan2(wl[k].re);
                let pr = wr[k].im.atan2(wr[k].re);
                shifted_l[dst] = Complex::new(ml * gl * pl.cos(), ml * gl * pl.sin());
                shifted_r[dst] = Complex::new(mr * gr * pr.cos(), mr * gr * pr.sin());
            }
        }

        wl[0] = Complex::new(0.0, 0.0);
        wr[0] = Complex::new(0.0, 0.0);
        wl[bins - 1] = Complex::new(0.0, 0.0);
        wr[bins - 1] = Complex::new(0.0, 0.0);
        for k in 1..bins - 1 {
            wl[k] = shifted_l[k];
            wr[k] = shifted_r[k];
            wl[fft_size - k] = shifted_l[k].conj();
            wr[fft_size - k] = shifted_r[k].conj();
        }

        ifft.process(&mut wl);
        ifft.process(&mut wr);

        for i in 0..fft_size {
            let w = win[i];
            out_l[start + i] += wl[i].re * inv_n * w;
            out_r[start + i] += wr[i].re * inv_n * w;
            norm[start + i] += w * w;
        }
    }

    for i in 0..n {
        if norm[i] > 1e-4 {
            let yl = out_l[i] / norm[i];
            let yr = out_r[i] / norm[i];
            buf.left[i] = buf.left[i] * (1.0 - wet) + yl * wet;
            buf.right[i] = buf.right[i] * (1.0 - wet) + yr * wet;
        }
    }
}

fn apply_stereo_sculpt(
    buf: &mut StereoBuffer,
    width: f32,
    pan: f32,
    haas_ms: f32,
    mono_bass_hz: f32,
) {
    let sr = buf.sample_rate as f32;
    let w_amt = width.clamp(0.2, 1.8);
    let pan_c = pan.clamp(-0.85, 0.85);
    let angle = (pan_c + 1.0) * 0.25 * PI;
    let pan_l = angle.cos() * 1.4142;
    let pan_r = angle.sin() * 1.4142;

    // Mono-bass crossover (1-pole lowpass separates low end cleanly to mono!)
    let fc = mono_bass_hz.clamp(60.0, 260.0);
    let lp_a = 1.0 - (-TAU * fc / sr).exp();
    let mut low_m = 0.0f32;
    let mut low_s = 0.0f32;

    let haas_samples = ((haas_ms.abs().clamp(0.0, 14.0) * 0.001 * sr).round() as usize).min(700);
    let haas_right = haas_ms >= 0.0;
    let mut h_ring = vec![0.0f32; haas_samples.max(1) + 2];
    let mut hw = 0usize;

    for i in 0..buf.len() {
        let mut l = buf.left[i];
        let mut r = buf.right[i];

        if haas_samples > 0 {
            let cap = h_ring.len();
            let delayed = h_ring[(hw + cap - haas_samples) % cap];
            if haas_right {
                h_ring[hw] = r;
                r = delayed;
            } else {
                h_ring[hw] = l;
                l = delayed;
            }
            hw = (hw + 1) % cap;
        }

        let mid = 0.5 * (l + r);
        let side = 0.5 * (l - r);
        low_m += lp_a * (mid - low_m);
        low_s += lp_a * (side - low_s);

        // Keep sub/low-bass strictly mono while widening mids/highs!
        let high_side = (side - low_s) * w_amt;
        let out_mid = mid;
        buf.left[i] = (out_mid + high_side) * pan_l;
        buf.right[i] = (out_mid - high_side) * pan_r;
    }
}

fn apply_dynamic_pump(
    buf: &mut StereoBuffer,
    period_secs: f32,
    depth: f32,
    shape: f32,
    swing: f32,
) {
    let sr = buf.sample_rate as f32;
    let period = (period_secs.clamp(0.12, 2.5) * sr).max(64.0);
    let d = depth.clamp(0.0, 0.82);
    let sh = shape.clamp(0.4, 3.0);
    let sw = swing.clamp(-0.18, 0.18);

    for i in 0..buf.len() {
        let cycle = i as f32 / period;
        let idx = cycle.floor() as usize;
        let mut p = cycle.fract();
        if idx % 2 == 1 {
            p = (p + sw).rem_euclid(1.0);
        }
        // Smooth attack ducking curve (fast dip at start of beat, smooth swell back to 1.0)
        let duck = if p < 0.04 {
            1.0 - (p / 0.04)
        } else {
            ((p - 0.04) / 0.96).powf(sh)
        };
        let gain = (1.0 - d) + d * duck;
        buf.left[i] *= gain;
        buf.right[i] *= gain;
    }
}

/// True controlled generational mutation inside the DSP graph:
/// runs `iterations` passes of tape drift + spectral softening + saturation,
/// stabilizing RMS energy and re-injecting `dna_reinject` of the original signal each step.
fn apply_iterative_drift(
    buf: &mut StereoBuffer,
    iterations: u8,
    smear: f32,
    tape_drive: f32,
    pitch_drift_cents: f32,
    dna_reinject: f32,
    sr: f32,
) {
    let iters = iterations.clamp(1, 5);
    let orig = buf.clone();
    let orig_rms = orig.rms().max(1e-4);
    let reinj = dna_reinject.clamp(0.08, 0.45);
    let drv = tape_drive.clamp(1.05, 2.6);
    let lp_hz = (9000.0 - smear.clamp(0.0, 1.0) * 6200.0).clamp(1800.0, sr * 0.4);
    let lp_a = 1.0 - (-TAU * lp_hz / sr).exp();
    let drift_ratio = 2.0f32.powf(pitch_drift_cents.clamp(-25.0, 25.0) / 1200.0);

    for it in 0..iters {
        let n = buf.len();
        let prev_l = buf.left.clone();
        let prev_r = buf.right.clone();
        let mut fl = 0.0f32;
        let mut fr = 0.0f32;
        let rate = if it % 2 == 0 { drift_ratio } else { 1.0 / drift_ratio };
        let wob_hz = 0.35 + 0.17 * it as f32;

        for i in 0..n {
            let wob = 1.0 + 0.0018 * (TAU * wob_hz * (i as f32 / sr)).sin();
            let pos = (i as f32 * rate * wob).rem_euclid(n as f32);
            let idx = pos as usize;
            let nxt = (idx + 1) % n;
            let frac = pos - pos.floor();
            let sl = prev_l[idx] * (1.0 - frac) + prev_l[nxt] * frac;
            let sr_s = prev_r[idx] * (1.0 - frac) + prev_r[nxt] * frac;

            fl += lp_a * ((sl * drv).tanh() - fl);
            fr += lp_a * ((sr_s * drv).tanh() - fr);
            buf.left[i] = fl;
            buf.right[i] = fr;
        }

        // Energy stabilization + source DNA anchor re-injection!
        let cur_rms = buf.rms().max(1e-5);
        let gain = (orig_rms / cur_rms).clamp(0.3, 3.0);
        for i in 0..n {
            buf.left[i] = buf.left[i] * gain * (1.0 - reinj) + orig.left[i] * reinj;
            buf.right[i] = buf.right[i] * gain * (1.0 - reinj) + orig.right[i] * reinj;
        }
    }
}
