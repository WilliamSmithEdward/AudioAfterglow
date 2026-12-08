use crate::analyze::compute_hpss_stems;
use crate::effects::apply_effect;
use crate::generators::render_generator;
use afterglow_core::audio::db_to_lin;
use afterglow_core::{DeterministicRng, Genome, SourceBank, SourceStems, StereoBuffer};
use rustfft::FftPlanner;
use std::f32::consts::PI;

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

/// Deterministically execute a multi-voice Genome graph against a SourceBank.
pub fn render_genome(
    genome: &Genome,
    bank: &SourceBank,
    mode: RenderMode,
    ctx: &mut DspContext,
) -> StereoBuffer {
    let primary = bank.get(0);

    // For FullTrack mode we compute full-track HPSS stems once (only used on final renders).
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

    // Step 1: Render every parallel voice deterministically.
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

        // Normalize individual voice gently if it became extreme so voices balance musically.
        let v_rms = vbuf.rms();
        if v_rms > 1e-5 {
            let target_rms = 0.22;
            let gain = (target_rms / v_rms).clamp(0.15, 6.0);
            for i in 0..vbuf.len() {
                vbuf.left[i] *= gain;
                vbuf.right[i] *= gain;
            }
        }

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

    // Step 3: Mix voices with sidechain ducking, macro phrase envelopes, equal-power pan & gain.
    let mut master = StereoBuffer::silence(sample_rate, target_frames);
    let voice_headroom = 1.0 / (genome.voices.len() as f32).sqrt();

    for (v_idx, voice) in genome.voices.iter().enumerate() {
        let vb = &voice_buffers[v_idx];
        let base_gain = db_to_lin(voice.gain_db.clamp(-18.0, 6.0)) * voice_headroom;
        let pan_c = voice.pan.clamp(-0.85, 0.85);
        let angle = (pan_c + 1.0) * 0.25 * PI;
        let gl = angle.cos() * 1.4142 * base_gain;
        let gr = angle.sin() * 1.4142 * base_gain;

        let sc_src = voice
            .sidechain_from
            .filter(|&s| s < voice_envs.len() && s != v_idx);
        let sc_depth = voice.sidechain_depth.clamp(0.0, 0.85);

        let inv_len = 1.0 / target_frames.max(1) as f32;
        for i in 0..target_frames {
            let macro_g = voice.macro_curve.eval(i as f32 * inv_len);
            let duck = if let Some(src_idx) = sc_src {
                let e = (voice_envs[src_idx][i] * 3.8).min(1.0);
                1.0 - sc_depth * e
            } else {
                1.0
            };
            let g = macro_g * duck;
            master.left[i] += vb.left[i] * gl * g;
            master.right[i] += vb.right[i] * gr * g;
        }
    }

    // Step 4: Master bus glue chain.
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

    // Step 5: Safe peak normalization, DC removal, gentle soft ceiling, and click-free edges.
    master.normalize_and_soft_limit(0.93);
    master.apply_edge_fades(18.0);
    master
}
