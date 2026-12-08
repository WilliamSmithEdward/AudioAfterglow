use crate::analyze::compute_hpss_stems;
use crate::effects::apply_effect;
use crate::generators::render_generator;
use afterglow_core::audio::db_to_lin;
use afterglow_core::{
    DeterministicRng, Genome, SharedGroove, SongChapter, SourceBank, SourceStems, StereoBuffer,
    VoiceRole,
};
use rustfft::FftPlanner;
use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderMode {
    /// Half-rate snip for blazing-fast Tier-1 evolutionary search.
    FastSnip,
    /// Full sample-rate snip for crisp audition & Tier-2 evaluation.
    FullSnip,
    /// Full-length track render at original sample rate.
    FullTrack,
}

/// Reusable per-thread DSP context (avoids rebuilding FFT plans across thousands of candidates).
pub struct DspContext {
    pub planner: FftPlanner<f32>,
}

impl DspContext {
    pub fn new() -> Self {
        Self {
            planner: FftPlanner::new(),
        }
    }
}

impl Default for DspContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Clean 2nd-order Butterworth stereo filter (HPF or LPF) for studio frequency-pocket carving.
fn apply_biquad_butterworth(buf: &mut StereoBuffer, cutoff_hz: f32, highpass: bool) {
    let sr = buf.sample_rate as f32;
    let fc = cutoff_hz.clamp(24.0, sr * 0.44);
    let w0 = TAU * fc / sr;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / std::f32::consts::SQRT_2;

    let (b0, b1, b2) = if highpass {
        (
            (1.0 + cos_w0) * 0.5,
            -(1.0 + cos_w0),
            (1.0 + cos_w0) * 0.5,
        )
    } else {
        (
            (1.0 - cos_w0) * 0.5,
            1.0 - cos_w0,
            (1.0 - cos_w0) * 0.5,
        )
    };
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha;

    let (b0, b1, b2, a1, a2) = (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);

    for ch in [&mut buf.left, &mut buf.right] {
        let mut x1 = 0.0f32;
        let mut x2 = 0.0f32;
        let mut y1 = 0.0f32;
        let mut y2 = 0.0f32;
        for s in ch.iter_mut() {
            let x0 = *s;
            let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            *s = y0;
        }
    }
}

/// Peaking EQ (e.g., gentle 180 Hz de-mudding dip when low-mids pile up on the master bus).
fn apply_peaking_eq(buf: &mut StereoBuffer, center_hz: f32, q: f32, gain_db: f32) {
    if gain_db.abs() < 0.05 {
        return;
    }
    let sr = buf.sample_rate as f32;
    let fc = center_hz.clamp(40.0, sr * 0.42);
    let a = 10.0f32.powf(gain_db / 40.0);
    let w0 = TAU * fc / sr;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(0.3));

    let b0 = 1.0 + alpha * a;
    let b1 = -2.0 * cos_w0;
    let b2 = 1.0 - alpha * a;
    let a0 = 1.0 + alpha / a;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha / a;
    let (b0, b1, b2, a1, a2) = (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);

    for ch in [&mut buf.left, &mut buf.right] {
        let mut x1 = 0.0f32;
        let mut x2 = 0.0f32;
        let mut y1 = 0.0f32;
        let mut y2 = 0.0f32;
        for s in ch.iter_mut() {
            let x0 = *s;
            let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            *s = y0;
        }
    }
}

/// Role-based studio frequency carving so voices occupy clean, non-colliding spectral pockets.
fn sculpt_voice_pocket(buf: &mut StereoBuffer, role: VoiceRole) {
    match role {
        VoiceRole::Melody => {
            apply_biquad_butterworth(buf, 190.0, true);
            // Smooth velvet top-end & gentle 2.6 kHz presence tuck so melody sits inside the mix cleanly!
            apply_biquad_butterworth(buf, 5800.0, false);
            apply_peaking_eq(buf, 2600.0, 1.05, -2.0);
        }
        VoiceRole::Harmony => {
            // Warm 155 Hz HPF keeps SATB chords full-bodied and lush without fighting bass/kick!
            apply_biquad_butterworth(buf, 155.0, true);
            apply_biquad_butterworth(buf, 7600.0, false);
        }
        VoiceRole::Atmosphere => {
            apply_biquad_butterworth(buf, 220.0, true);
            apply_biquad_butterworth(buf, 7000.0, false);
        }
        VoiceRole::Rhythm => {
            apply_biquad_butterworth(buf, 42.0, true);
            // Silky top rolloff + gentle 3.2 kHz tuck keeps organic drums airy yet non-grating!
            apply_biquad_butterworth(buf, 7800.0, false);
            apply_peaking_eq(buf, 3200.0, 1.05, -1.8);
            apply_peaking_eq(buf, 185.0, 1.1, -2.2);
        }
        VoiceRole::Bass => {
            apply_biquad_butterworth(buf, 34.0, true);
            apply_biquad_butterworth(buf, 480.0, false);
            // Gentle 210 Hz carve gives chords and snare breathing room above deep sub/bass!
            apply_peaking_eq(buf, 210.0, 1.1, -2.0);
            // Keep bass cleanly centered so low end never smears stereo phase.
            for i in 0..buf.len() {
                let m = 0.5 * (buf.left[i] + buf.right[i]);
                buf.left[i] = m;
                buf.right[i] = m;
            }
        }
    }
}

/// Compute role-aware perceptual loudness proxy so low-passed Bass/Kick voices are leveled by
/// true full-band RMS (preventing +6..9 dB bass overboost!) while bright foreground leads use
/// midrange presence weighting to sit cleanly inside the full-band mix.
fn perceptual_voice_level(buf: &StereoBuffer, role: VoiceRole) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let sr = buf.sample_rate as f32;
    let hp_a = (-TAU * 420.0 / sr).exp();
    let mut hp_prev = 0.0f32;
    let mut hp_out = 0.0f32;

    let mut sq_raw = 0.0f64;
    let mut sq_mid = 0.0f64;
    let mut active_peak = 0.0f32;
    for i in 0..buf.len() {
        let m = 0.5 * (buf.left[i] + buf.right[i]);
        let a = buf.left[i].abs().max(buf.right[i].abs());
        if a > active_peak {
            active_peak = a;
        }
        hp_out = hp_a * (hp_out + m - hp_prev);
        hp_prev = m;
        sq_raw += (buf.left[i] as f64).powi(2) + (buf.right[i] as f64).powi(2);
        sq_mid += (hp_out as f64).powi(2);
    }
    let n = buf.len() as f64;
    let raw_rms = (sq_raw / (2.0 * n)).sqrt() as f32;
    let mid_rms = (sq_mid / n).sqrt() as f32;

    match role {
        VoiceRole::Bass => 0.88 * raw_rms + 0.12 * (active_peak * 0.42),
        VoiceRole::Rhythm => 0.78 * raw_rms + 0.10 * mid_rms + 0.12 * (active_peak * 0.40),
        VoiceRole::Harmony => 0.60 * raw_rms + 0.30 * mid_rms + 0.10 * (active_peak * 0.42),
        VoiceRole::Melody => 0.48 * raw_rms + 0.40 * mid_rms + 0.12 * (active_peak * 0.42),
        VoiceRole::Atmosphere => 0.55 * raw_rms + 0.35 * mid_rms + 0.10 * (active_peak * 0.42),
    }
}

/// Gentle transparent per-voice peak tamer preventing spiky transients from overpowering the mix.
fn apply_soft_voice_tamer(buf: &mut StereoBuffer, threshold: f32) {
    let sr = buf.sample_rate as f32;
    let atk = (-1.0 / (0.004 * sr)).exp();
    let rel = (-1.0 / (0.065 * sr)).exp();
    let mut env = 0.0f32;
    for i in 0..buf.len() {
        let a = buf.left[i].abs().max(buf.right[i].abs());
        env = if a > env {
            atk * env + (1.0 - atk) * a
        } else {
            rel * env + (1.0 - rel) * a
        };
        if env > threshold {
            let over = env / threshold;
            // Smooth 2.8:1 soft-knee reduction
            let gain = over.powf(-0.64);
            buf.left[i] *= gain;
            buf.right[i] *= gain;
        }
    }
}

/// Mastering Mid/Side elliptical mono-bass maker: high-passes the Side (L-R) channel below `cutoff_hz`
/// while leaving Mid (L+R) untouched, guaranteeing strict mono phase coherence in sub/bass (< 140 Hz).
fn apply_mono_bass_maker(buf: &mut StereoBuffer, cutoff_hz: f32) {
    let sr = buf.sample_rate as f32;
    let fc = cutoff_hz.clamp(60.0, 240.0);
    let w0 = TAU * fc / sr;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / std::f32::consts::SQRT_2;

    let b0 = (1.0 + cos_w0) * 0.5;
    let b1 = -(1.0 + cos_w0);
    let b2 = (1.0 + cos_w0) * 0.5;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha;
    let (b0, b1, b2, a1, a2) = (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);

    let mut x1 = 0.0f32;
    let mut x2 = 0.0f32;
    let mut y1 = 0.0f32;
    let mut y2 = 0.0f32;
    for i in 0..buf.len() {
        let mid = 0.5 * (buf.left[i] + buf.right[i]);
        let side = 0.5 * (buf.left[i] - buf.right[i]);
        let side_hp = b0 * side + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = side;
        y2 = y1;
        y1 = side_hp;
        buf.left[i] = mid + side_hp;
        buf.right[i] = mid - side_hp;
    }
}

/// Shared warm analog studio room send (high-passed at 280 Hz so sub-bass & kick stay laser-tight
/// while melody, chords, brushed snare, and source DNA all sit inside ONE cohesive acoustic space!).
fn apply_shared_studio_room(buf: &mut StereoBuffer, mix: f32) {
    let n = buf.len();
    if n < 256 || mix <= 0.001 {
        return;
    }
    let sr = buf.sample_rate as f32;
    let d_lens = [
        ((0.0297 * sr) as usize).max(64),
        ((0.0371 * sr) as usize).max(79),
        ((0.0439 * sr) as usize).max(97),
        ((0.0533 * sr) as usize).max(113),
    ];
    let mut lines: [Vec<f32>; 4] = [
        vec![0.0; d_lens[0]],
        vec![0.0; d_lens[1]],
        vec![0.0; d_lens[2]],
        vec![0.0; d_lens[3]],
    ];
    let mut ptrs = [0usize; 4];
    let mut damp = [0.0f32; 4];
    let damp_a = 1.0 - (-TAU * 4200.0_f32.min(sr * 0.40) / sr).exp();
    let hp_a = (-TAU * 280.0 / sr).exp();
    let mut hp_pl = 0.0f32;
    let mut hp_pr = 0.0f32;
    let mut hp_ol = 0.0f32;
    let mut hp_or = 0.0f32;
    let fb = 0.56f32;
    let m = mix.clamp(0.0, 0.28);

    for i in 0..n {
        let in_l = buf.left[i];
        let in_r = buf.right[i];
        hp_ol = hp_a * (hp_ol + in_l - hp_pl);
        hp_or = hp_a * (hp_or + in_r - hp_pr);
        hp_pl = in_l;
        hp_pr = in_r;

        let mut r = [0.0f32; 4];
        for c in 0..4 {
            let v = lines[c][ptrs[c]];
            damp[c] += damp_a * (v - damp[c]);
            r[c] = damp[c];
        }
        // Hadamard 4x4 orthogonal mixing matrix for silky, non-metallic studio room diffusion
        let s0 = 0.5 * (r[0] + r[1] + r[2] + r[3]);
        let s1 = 0.5 * (r[0] - r[1] + r[2] - r[3]);
        let s2 = 0.5 * (r[0] + r[1] - r[2] - r[3]);
        let s3 = 0.5 * (r[0] - r[1] - r[2] + r[3]);

        let inj = [hp_ol * 0.45, hp_or * 0.45, (hp_ol - hp_or) * 0.30, (hp_ol + hp_or) * 0.30];
        let next = [s0 * fb + inj[0], s1 * fb + inj[1], s2 * fb + inj[2], s3 * fb + inj[3]];
        for c in 0..4 {
            lines[c][ptrs[c]] = next[c];
            ptrs[c] += 1;
            if ptrs[c] >= d_lens[c] {
                ptrs[c] = 0;
            }
        }

        let wet_l = (r[0] + r[2] * 0.75 + r[3] * 0.45) * 0.55;
        let wet_r = (r[1] - r[2] * 0.75 + r[3] * 0.45) * 0.55;
        buf.left[i] = in_l * (1.0 - m * 0.25) + wet_l * m;
        buf.right[i] = in_r * (1.0 - m * 0.25) + wet_r * m;
    }
}

/// Master bus studio polish:
/// 1. Sub-sonic rumble HPF (30 Hz)
/// 2. Elliptical Mid/Side mono-bass below 140 Hz (mono-compatible punchy low end)
/// 3. Dynamic anti-mud dip (175 Hz) when low-mids pile up
/// 4. Fletcher-Munson ear-canal presence guard (3.4 kHz) keeping high-mids velvety along the -4.5 dB/oct curve.
fn apply_master_studio_polish(buf: &mut StereoBuffer) {
    apply_biquad_butterworth(buf, 30.0, true);
    apply_mono_bass_maker(buf, 140.0);

    // Measure mud (~95-260 Hz), core mid (~350-2200 Hz), and Fletcher-Munson presence (~2200-5200 Hz)
    let sr = buf.sample_rate as f32;
    let lp5200 = 1.0 - (-TAU * 5200.0_f32.min(sr * 0.42) / sr).exp();
    let lp2200 = 1.0 - (-TAU * 2200.0 / sr).exp();
    let lp350 = 1.0 - (-TAU * 350.0 / sr).exp();
    let lp260 = 1.0 - (-TAU * 260.0 / sr).exp();
    let lp95 = 1.0 - (-TAU * 95.0 / sr).exp();

    let mut s5200 = 0.0f32;
    let mut s2200 = 0.0f32;
    let mut s350 = 0.0f32;
    let mut s260 = 0.0f32;
    let mut s95 = 0.0f32;
    let mut mud_e = 0.0f64;
    let mut mid_e = 0.0f64;
    let mut pres_e = 0.0f64;

    for i in 0..buf.len() {
        let m = 0.5 * (buf.left[i] + buf.right[i]);
        s5200 += lp5200 * (m - s5200);
        s2200 += lp2200 * (m - s2200);
        s350 += lp350 * (m - s350);
        s260 += lp260 * (m - s260);
        s95 += lp95 * (m - s95);
        let mud = s260 - s95;
        let mid = s2200 - s350;
        let pres = s5200 - s2200;
        mud_e += (mud as f64) * (mud as f64);
        mid_e += (mid as f64) * (mid as f64);
        pres_e += (pres as f64) * (pres as f64);
    }

    let mud_ratio = (mud_e / mid_e.max(1e-9)).sqrt() as f32;
    if mud_ratio > 0.85 {
        // Gentle automatic studio de-mudding dip (-0.6 to -4.2 dB at 175 Hz)
        let cut_db = -((mud_ratio - 0.85) * 4.5).clamp(0.6, 4.2);
        apply_peaking_eq(buf, 175.0, 1.05, cut_db);
    }

    let pres_ratio = (pres_e / mid_e.max(1e-9)).sqrt() as f32;
    if pres_ratio > 0.58 {
        // Fletcher-Munson 3.4 kHz ear-sensitivity guard preventing upper-mid glare/fatigue
        let cut_db = -((pres_ratio - 0.58) * 5.2).clamp(0.5, 2.6);
        apply_peaking_eq(buf, 3400.0, 1.0, cut_db);
    }

    // Transparent 1.65:1 studio bus glue compressor (22 ms attack, 130 ms release) so all
    // ensemble layers (melody, chords, bass, organic groove, atmosphere) gel cohesively!
    let atk = (-1.0 / (0.022 * sr)).exp();
    let rel = (-1.0 / (0.130 * sr)).exp();
    let thresh = 0.36f32;
    let mut env = 0.0f32;
    for i in 0..buf.len() {
        let lvl = buf.left[i].abs().max(buf.right[i].abs());
        env = if lvl > env {
            atk * env + (1.0 - atk) * lvl
        } else {
            rel * env + (1.0 - rel) * lvl
        };
        if env > thresh {
            let over = env / thresh;
            let gain = over.powf(-0.39); // Smooth ~1.64:1 glue ratio
            buf.left[i] *= gain;
            buf.right[i] *= gain;
        }
    }
}

/// Deterministically execute a multi-voice Genome graph against a SourceBank.
pub fn render_genome(
    genome: &Genome,
    bank: &SourceBank,
    mode: RenderMode,
    ctx: &mut DspContext,
) -> StereoBuffer {
    let primary = bank.get(0);

    let full_stems_owned: Option<Vec<SourceStems>> = if mode == RenderMode::FullTrack {
        Some(
            bank.tracks
                .iter()
                .map(|t| compute_hpss_stems(&t.full_audio))
                .collect(),
        )
    } else {
        None
    };

    let stems_lookup = |source_id: usize| -> &SourceStems {
        let idx = source_id % bank.len();
        match mode {
            RenderMode::FastSnip => &bank.tracks[idx].fast_stems,
            RenderMode::FullSnip => &bank.tracks[idx].snip_stems,
            RenderMode::FullTrack => &full_stems_owned.as_ref().unwrap()[idx],
        }
    };

    let ref_stem = &stems_lookup(0).full;
    let target_frames = ref_stem.len();
    let sample_rate = ref_stem.sample_rate;

    if genome.voices.is_empty() || target_frames == 0 {
        return StereoBuffer::silence(sample_rate, target_frames);
    }

    let eff_bpm = (primary.meta.bpm * genome.tempo_mult).clamp(50.0, 210.0);
    let beat_samples = ((60.0 / eff_bpm) * sample_rate as f32).max(64.0);
    // Universal 4/4 bar grid shared 1:1 across every voice & the 8-chapter SongTimeline!
    let bar_frames = ((beat_samples * 4.0).round() as usize).max(1024);
    let total_bars = (target_frames / bar_frames).max(1);
    let groove = SharedGroove::from_seed(genome.master_seed);

    // Step 1: Render every parallel voice deterministically with unified groove, role carving & leveling.
    let mut voice_buffers: Vec<StereoBuffer> = Vec::with_capacity(genome.voices.len());
    for (v_idx, voice) in genome.voices.iter().enumerate() {
        let mut v_rng = DeterministicRng::from_seed(
            genome.master_seed,
            "voice_render",
            &[genome.generation as u64, v_idx as u64],
        );

        let mut vbuf = render_generator(
            &voice.generator,
            voice.source_id,
            voice.stem,
            bank,
            &stems_lookup,
            target_frames,
            sample_rate,
            genome.tempo_mult,
            genome.pitch_transpose_semitones,
            genome.scale_mode,
            &genome.arrangement,
            &groove,
            &mut v_rng,
            &mut ctx.planner,
        );

        let track_meta = &bank.get(voice.source_id).meta;
        for fx in &voice.chain {
            apply_effect(
                &mut vbuf,
                fx,
                track_meta,
                genome.tempo_mult,
                genome.pitch_transpose_semitones,
                genome.scale_mode,
                &mut ctx.planner,
            );
        }

        let role = voice.effective_role();
        // Carve clean frequency pockets so bass, chords, melody, and atmosphere never clash into mud!
        sculpt_voice_pocket(&mut vbuf, role);

        // Role-aware perceptual loudness leveling matched to balanced full-band studio mix targets!
        let p_level = perceptual_voice_level(&vbuf, role);
        if p_level > 1e-5 {
            let role_target = match role {
                VoiceRole::Melody => 0.178,
                VoiceRole::Harmony => 0.212,
                VoiceRole::Bass => 0.118,
                VoiceRole::Rhythm => 0.142,
                VoiceRole::Atmosphere => 0.142,
            };
            let gain = (role_target / p_level).clamp(0.15, 4.5);
            for i in 0..vbuf.len() {
                vbuf.left[i] *= gain;
                vbuf.right[i] *= gain;
            }
        }
        let tamer_thresh = if role == VoiceRole::Melody { 0.34 } else { 0.42 };
        apply_soft_voice_tamer(&mut vbuf, tamer_thresh);

        voice_buffers.push(vbuf);
    }

    // Step 2: Precompute smooth amplitude envelopes for cross-voice sidechain ducking.
    let sr_f = sample_rate as f32;
    let env_atk = (-1.0 / (0.006 * sr_f)).exp();
    let env_rel = (-1.0 / (0.12 * sr_f)).exp();
    let voice_envs: Vec<Vec<f32>> = voice_buffers
        .iter()
        .map(|vb| {
            let mut env = vec![0.0f32; vb.len()];
            let mut e = 0.0f32;
            for i in 0..vb.len() {
                let x = 0.5 * (vb.left[i].abs() + vb.right[i].abs());
                e = if x > e {
                    env_atk * e + (1.0 - env_atk) * x
                } else {
                    env_rel * e + (1.0 - env_rel) * x
                };
                env[i] = e;
            }
            env
        })
        .collect();

    // Step 3: Mix voices with coordinated 8-chapter SongChapter staging, groove-glue ducking & panning.
    let mut master = StereoBuffer::silence(sample_rate, target_frames);
    let voice_headroom = 1.0 / (genome.voices.len() as f32).sqrt();
    // Silky 420 ms musical chapter-transition crossfade so drops, builds & breakdowns feel studio-mixed!
    let sec_smooth_a = (-1.0 / (0.42 * sr_f)).exp();
    let rhythm_idx = genome
        .voices
        .iter()
        .position(|v| v.effective_role() == VoiceRole::Rhythm);

    for (v_idx, voice) in genome.voices.iter().enumerate() {
        let vb = &voice_buffers[v_idx];
        let role = voice.effective_role();
        let max_db = if role == VoiceRole::Melody { 0.0 } else { 1.5 };
        let base_gain = db_to_lin(voice.gain_db.clamp(-7.5, max_db)) * voice_headroom;
        let pan_c = if role == VoiceRole::Bass {
            0.0
        } else {
            voice.pan.clamp(-0.75, 0.75)
        };
        let angle = (pan_c + 1.0) * 0.25 * PI;
        let gl = angle.cos() * 1.4142 * base_gain;
        let gr = angle.sin() * 1.4142 * base_gain;

        // Automatic subtle groove-glue breathing sidechain from Rhythm onto Harmony/Atmosphere!
        let (sc_src, sc_depth) = if let Some(s) = voice
            .sidechain_from
            .filter(|&s| s < voice_envs.len() && s != v_idx)
        {
            (Some(s), voice.sidechain_depth.clamp(0.0, 0.55))
        } else if matches!(role, VoiceRole::Harmony | VoiceRole::Atmosphere) {
            if let Some(r_idx) = rhythm_idx.filter(|&r| r != v_idx) {
                (Some(r_idx), 0.14)
            } else {
                (None, 0.0)
            }
        } else {
            (None, 0.0)
        };

        let inv_len = 1.0 / target_frames.max(1) as f32;
        let mut sec_gain_cur = genome.arrangement.form.chapter_role_gain(
            role,
            SongChapter::Intro,
            genome.arrangement.evolution_depth,
        );

        for i in 0..target_frames {
            let bar_idx = i / bar_frames;
            let chapter = genome.arrangement.chapter_at(bar_idx, total_bars);
            let sec_target = genome.arrangement.form.chapter_role_gain(
                role,
                chapter,
                genome.arrangement.evolution_depth,
            );
            sec_gain_cur = sec_smooth_a * sec_gain_cur + (1.0 - sec_smooth_a) * sec_target;

            // Keep MacroCurve musical on long 60s tracks (never silences a voice mid-chorus!)
            let macro_raw = voice.macro_curve.eval(i as f32 * inv_len);
            let macro_g = 0.68 + 0.32 * macro_raw;

            let duck = if let Some(src_idx) = sc_src {
                let e = (voice_envs[src_idx][i] * 3.0).min(1.0);
                1.0 - sc_depth * e
            } else {
                1.0
            };
            let g = macro_g * sec_gain_cur * duck;
            master.left[i] += vb.left[i] * gl * g;
            master.right[i] += vb.right[i] * gr * g;
        }
    }

    // Step 4: Master bus glue chain + Shared Warm Studio Room Send (unifies all instruments into ONE space!).
    for fx in &genome.master_chain {
        apply_effect(
            &mut master,
            fx,
            &primary.meta,
            genome.tempo_mult,
            genome.pitch_transpose_semitones,
            genome.scale_mode,
            &mut ctx.planner,
        );
    }
    apply_shared_studio_room(&mut master, 0.14);

    // Step 5: Master studio polish (sub-rumble cleanup + mono-bass + anti-mud + 1.64:1 bus glue) + graceful outro.
    apply_master_studio_polish(&mut master);
    master.normalize_and_soft_limit(0.92);
    if total_bars >= 16 {
        // Gentle 1.8s studio outro fade-out on long full-song renders so the ending feels finished!
        let fade_out_frames = ((1.8 * sr_f) as usize).min(target_frames / 10);
        let fade_in_frames = ((0.035 * sr_f) as usize).min(target_frames / 20);
        for i in 0..fade_in_frames {
            let g = 0.5 - 0.5 * (PI * i as f32 / fade_in_frames.max(1) as f32).cos();
            master.left[i] *= g;
            master.right[i] *= g;
        }
        let start = target_frames.saturating_sub(fade_out_frames);
        for i in 0..fade_out_frames {
            let g = 0.5 + 0.5 * (PI * i as f32 / fade_out_frames.max(1) as f32).cos();
            master.left[start + i] *= g;
            master.right[start + i] *= g;
        }
    } else {
        master.apply_edge_fades(22.0);
    }
    master
}
