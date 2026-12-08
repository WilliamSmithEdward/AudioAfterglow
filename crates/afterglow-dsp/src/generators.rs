use crate::synth_fixture::midi_to_hz;
use afterglow_core::{
    Arrangement, DeterministicRng, GeneratorNode, PhraseForm, ScaleMode, SourceBank, SourceStems,
    SourceTrack, StemKind, StereoBuffer,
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
    arrangement: &Arrangement,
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
    let eff_bpm = (track.meta.bpm * tempo_mult).clamp(50.0, 210.0);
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
            (rate * global_pitch_ratio).clamp(0.35, 2.2),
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
            arrangement,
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
            arrangement,
            target_frames,
            sample_rate,
            beat_samples,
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
                (carrier_rate * global_pitch_ratio).clamp(0.35, 2.2),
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
            arrangement,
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

        GeneratorNode::MelodicMotif {
            steps,
            density,
            octave,
            motif_seed,
            source_timbre_blend,
            note_decay_secs,
            tone_hz,
            glide_ms,
        } => render_melodic_motif(
            &stems.harmonic,
            src,
            track,
            scale_mode,
            arrangement,
            target_frames,
            sample_rate,
            beat_samples,
            steps,
            density,
            octave,
            motif_seed,
            source_timbre_blend,
            note_decay_secs,
            tone_hz,
            glide_ms,
            global_transpose_st,
            planner,
        ),

        GeneratorNode::ChordWeaver {
            voicing_notes,
            octave,
            source_blend,
            warmth_hz,
            detune_cents,
            swell_ms,
            pulse_depth,
        } => render_chord_weaver(
            &stems.harmonic,
            track,
            scale_mode,
            arrangement,
            target_frames,
            sample_rate,
            beat_samples,
            voicing_notes,
            octave,
            source_blend,
            warmth_hz,
            detune_cents,
            swell_ms,
            pulse_depth,
            global_transpose_st,
            planner,
        ),

        GeneratorNode::BassGroove {
            octave,
            pattern_seed,
            cutoff_hz,
            decay_secs,
            melodic_walk,
            warmth,
        } => render_bass_groove(
            &stems.harmonic,
            track,
            scale_mode,
            arrangement,
            target_frames,
            sample_rate,
            beat_samples,
            octave,
            pattern_seed,
            cutoff_hz,
            decay_secs,
            melodic_walk,
            warmth,
            global_transpose_st,
            planner,
        ),
    }
}

/// Extract a warm, bandlimited 512-sample single-cycle wavetable colored by the source audio's
/// real harmonic overtone DNA (smoothly tapered so it sings richly without harsh metallic aliasing).
fn build_source_dna_wavetable(
    harm_src: &StereoBuffer,
    sample_rate: u32,
    planner: &mut FftPlanner<f32>,
    warmth_rolloff: f32,
) -> [f32; 512] {
    let mut weights = [1.0f32, 0.48, 0.30, 0.18, 0.12, 0.08, 0.05, 0.03];
    let fft_n = 1024usize;
    if harm_src.len() >= fft_n {
        let fft = planner.plan_fft_forward(fft_n);
        let mid_start = (harm_src.len() / 3).min(harm_src.len() - fft_n);
        let mut work = vec![Complex::new(0.0f32, 0.0f32); fft_n];
        for i in 0..fft_n {
            let w = 0.5 - 0.5 * (TAU * i as f32 / fft_n as f32).cos();
            let s = 0.5 * (harm_src.left[mid_start + i] + harm_src.right[mid_start + i]);
            work[i] = Complex::new(s * w, 0.0);
        }
        fft.process(&mut work);

        // Project 8 octave/harmonic bands of source harmonic spectrum onto our 8 additive partials.
        let bin_hz = sample_rate as f32 / fft_n as f32;
        let band_edges = [140.0f32, 280.0, 480.0, 760.0, 1150.0, 1650.0, 2300.0, 3200.0, 4600.0];
        let mut raw = [0.0f32; 8];
        let mut max_raw = 1e-5f32;
        for h in 0..8 {
            let lo = ((band_edges[h] / bin_hz).round() as usize).clamp(1, fft_n / 2 - 1);
            let hi = ((band_edges[h + 1] / bin_hz).round() as usize).clamp(lo + 1, fft_n / 2);
            let mut acc = 0.0f32;
            for k in lo..hi {
                acc += (work[k].re * work[k].re + work[k].im * work[k].im).sqrt();
            }
            raw[h] = acc / (hi - lo) as f32;
            if raw[h] > max_raw {
                max_raw = raw[h];
            }
        }
        for h in 0..8 {
            let src_color = (raw[h] / max_raw).clamp(0.15, 1.0);
            let taper = 1.0 / ((h + 1) as f32).powf(warmth_rolloff.clamp(1.15, 1.85));
            weights[h] = if h == 0 {
                1.0
            } else {
                (0.42 + 0.58 * src_color) * taper
            };
        }
    }

    let mut table = [0.0f32; 512];
    let mut peak = 1e-5f32;
    for (i, slot) in table.iter_mut().enumerate() {
        let ph = TAU * i as f32 / 512.0;
        let mut v = 0.0f32;
        for (h, &w) in weights.iter().enumerate() {
            // Subtle phase spread creates warm organic electric-piano/analog richness.
            let phase_off = (h as f32) * 0.17;
            v += w * ((h + 1) as f32 * ph + phase_off).sin();
        }
        *slot = v;
        if v.abs() > peak {
            peak = v.abs();
        }
    }
    let inv = 1.0 / peak;
    for slot in &mut table {
        *slot *= inv;
    }
    table
}

#[inline]
fn sample_wavetable(table: &[f32; 512], phase01: f32) -> f32 {
    let p = phase01.rem_euclid(1.0) * 512.0;
    let i0 = (p as usize) & 511;
    let i1 = (i0 + 1) & 511;
    let frac = p - p.floor();
    table[i0] * (1.0 - frac) + table[i1] * frac
}

/// Solve classical parsimonious voice leading + Plomp-Levelt Low-Interval-Limit voicing
/// for a chord progression: retains common tones, minimizes total semitone motion, avoids
/// muddy close intervals below A3 (MIDI 57), and discourages outer-voice parallel 5ths/8ves.
fn voice_lead_chord_progression(
    arrangement: &Arrangement,
    rel_scale: &[u8],
    n_tones: usize,
    base_midi: i32,
    global_transpose_st: f32,
) -> Vec<[f32; 4]> {
    let prog_len = arrangement.chord_progression.len().max(1);
    let tones = n_tones.clamp(3, 4);
    let mut voiced_midi = vec![[60.0f32; 4]; prog_len];

    // Helper: generate all candidate MIDI pitches within [52..78] matching a chord's pitch classes.
    let chord_pitches = |step: usize| -> Vec<i32> {
        let root_deg = arrangement.chord_degree_at(step) as i32;
        // Use warm add9 color on contrast section (step % 4 == 2) when 4 tones are active!
        let offsets: [i32; 4] = if tones == 4 && step % 4 == 2 {
            [0, 2, 4, 8] // root, 3rd, 5th, 9th
        } else {
            [0, 2, 4, 6] // root, 3rd, 5th, 7th
        };
        let mut pcs = Vec::with_capacity(tones);
        for &off in offsets.iter().take(tones) {
            let semi = Arrangement::degree_to_semitones(rel_scale, root_deg + off);
            let m = (base_midi + semi) + global_transpose_st.round() as i32;
            let pc = m.rem_euclid(12);
            if !pcs.contains(&pc) {
                pcs.push(pc);
            }
        }
        // Fallback if scale is very small (e.g. fifths)
        while pcs.len() < tones {
            let extra = (pcs[0] + 7 * pcs.len() as i32).rem_euclid(12);
            pcs.push(extra);
        }
        pcs
    };

    // Build all candidate ascending voicings for a given set of pitch classes within [52..78].
    let enumerate_voicings = |pcs: &[i32]| -> Vec<[i32; 4]> {
        let mut per_pc: Vec<Vec<i32>> = Vec::with_capacity(tones);
        for &pc in pcs.iter().take(tones) {
            let mut opts = Vec::new();
            for oct in 4..=6 {
                let m = oct * 12 + pc;
                if (52..=78).contains(&m) {
                    opts.push(m);
                }
            }
            if opts.is_empty() {
                opts.push(60 + pc);
            }
            per_pc.push(opts);
        }
        let mut out = Vec::new();
        if tones == 3 {
            for &a in &per_pc[0] {
                for &b in &per_pc[1] {
                    for &c in &per_pc[2] {
                        let mut v = [a, b, c, c + 12];
                        v[..3].sort_unstable();
                        if v[0] < v[1] && v[1] < v[2] {
                            out.push(v);
                        }
                    }
                }
            }
        } else {
            for &a in &per_pc[0] {
                for &b in &per_pc[1] {
                    for &c in &per_pc[2] {
                        for &d in &per_pc[3] {
                            let mut v = [a, b, c, d];
                            v.sort_unstable();
                            if v[0] < v[1] && v[1] < v[2] && v[2] < v[3] {
                                out.push(v);
                            }
                        }
                    }
                }
            }
        }
        out
    };

    // Evaluate Plomp-Levelt Low-Interval-Limit + classical SATB spacing cost for a single chord.
    let spacing_cost = |v: &[i32; 4]| -> f32 {
        let mut cost = 0.0f32;
        // Low Interval Limit: below A3 (MIDI 57, 220 Hz), avoid tight intervals (< 5 semitones) that create roughness/mud!
        let low_gap = v[1] - v[0];
        if v[0] < 57 && low_gap < 5 {
            cost += 24.0 + (5 - low_gap) as f32 * 4.0;
        }
        // Avoid harsh minor-2nd clashes in mid-low register (< MIDI 67)
        for t in 0..(tones - 1) {
            let gap = v[t + 1] - v[t];
            if gap <= 1 && v[t] < 67 {
                cost += 18.0;
            }
            // Classical SATB upper-voice cohesion: upper voices ideally within an octave
            if t >= 1 && gap > 12 {
                cost += (gap - 12) as f32 * 1.6;
            }
        }
        // Keep center of gravity comfortably around warm middle register (~MIDI 63)
        let avg = (0..tones).map(|t| v[t] as f32).sum::<f32>() / tones as f32;
        cost += (avg - 63.5).abs() * 0.55;
        cost
    };

    let mut prev: Option<[i32; 4]> = None;
    for step in 0..prog_len {
        let pcs = chord_pitches(step);
        let candidates = enumerate_voicings(&pcs);
        let mut best = [55, 60, 64, 67];
        let mut best_cost = f32::MAX;

        for cand in &candidates {
            let mut cost = spacing_cost(cand);
            if let Some(p) = prev {
                // Law of Retention & Parsimonious Voice Leading: reward common tones, minimize total motion.
                let mut motion = 0.0f32;
                for t in 0..tones {
                    let d = (cand[t] - p[t]).abs();
                    if d == 0 {
                        motion -= 1.4; // Bonus for keeping common tone steady!
                    } else {
                        motion += d as f32 + if d > 4 { (d - 4) as f32 * 0.9 } else { 0.0 };
                    }
                }
                cost += motion * 1.45;

                // Discourage parallel perfect 5ths or octaves in outer voices (classical counterpoint rule).
                let top = tones - 1;
                let prev_outer = (p[top] - p[0]).rem_euclid(12);
                let cand_outer = (cand[top] - cand[0]).rem_euclid(12);
                let move_low = cand[0] - p[0];
                let move_top = cand[top] - p[top];
                if (prev_outer == 0 || prev_outer == 7)
                    && prev_outer == cand_outer
                    && move_low != 0
                    && move_low.signum() == move_top.signum()
                {
                    cost += 7.5;
                }
                // Reward gentle contrary motion between bass voice and top voice!
                if move_low != 0 && move_top != 0 && move_low.signum() != move_top.signum() {
                    cost -= 1.2;
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best = *cand;
            }
        }
        prev = Some(best);
        for t in 0..4 {
            voiced_midi[step][t] = best[t] as f32;
        }
    }

    voiced_midi
        .into_iter()
        .map(|m| [midi_to_hz(m[0]), midi_to_hz(m[1]), midi_to_hz(m[2]), midi_to_hz(m[3])])
        .collect()
}

/// Evolving A (Antecedent) - A' (Consequent) - B (Contrast) - A (Return) melodic lead / keys
/// using classical arch contour, Meyer/Huron gap-fill, GTTM metric hierarchy, human swing,
/// delayed vibrato, and warm electromechanical tine/felt attack physics from source harmonic DNA.
#[allow(clippy::too_many_arguments)]
fn render_melodic_motif(
    harm_src: &StereoBuffer,
    env_src: &StereoBuffer,
    track: &SourceTrack,
    scale_mode: ScaleMode,
    arrangement: &Arrangement,
    target_frames: usize,
    sample_rate: u32,
    beat_samples: f32,
    steps: usize,
    density: f32,
    octave: i8,
    motif_seed: u64,
    source_timbre_blend: f32,
    note_decay_secs: f32,
    tone_hz: f32,
    glide_ms: f32,
    global_transpose_st: f32,
    planner: &mut FftPlanner<f32>,
) -> StereoBuffer {
    let sr = sample_rate as f32;
    let rel_scale = scale_mode.relative_intervals(&track.meta.dominant_scale, track.meta.key_root);
    let scale_len = rel_scale.len().max(1) as i32;
    let steps_per_bar = if steps >= 12 { 16usize } else { 8usize };
    let beats_per_bar = arrangement.beats_per_chord.clamp(2.0, 8.0);
    let bar_frames = ((beat_samples * beats_per_bar).round() as usize).max(1024);
    let step_frames = (bar_frames / steps_per_bar).max(128);
    // Subtle human swing offset on odd steps (~7.5% of step duration, clamped to <= 12 ms)
    let swing_frames = ((step_frames as f32 * 0.075).min(0.012 * sr).round() as usize)
        .min(step_frames / 4);

    let wt = build_source_dna_wavetable(harm_src, sample_rate, planner, 1.85);
    let mut mrng = DeterministicRng::from_seed(motif_seed, "melodic_motif", &[steps_per_bar as u64]);

    // Extract rhythmic accent contour from source audio DNA so phrasing relates to the source track!
    let mut step_energy = vec![0.0f32; steps_per_bar];
    let mut max_se = 1e-5f32;
    for s in 0..steps_per_bar {
        let lo = (s * env_src.len()) / steps_per_bar;
        let hi = (((s + 1) * env_src.len()) / steps_per_bar).max(lo + 1).min(env_src.len());
        let mut acc = 0.0f32;
        for i in lo..hi {
            acc += 0.5 * (env_src.left[i].abs() + env_src.right[i].abs());
        }
        step_energy[s] = acc / (hi - lo) as f32;
        if step_energy[s] > max_se {
            max_se = step_energy[s];
        }
    }

    // === Phrase A (Antecedent / Question): Arch contour + Gap-Fill + Metric Hierarchy + Breathing Rests ===
    let dens = density.clamp(0.32, 0.78);
    let mut motif_a: Vec<Option<(i32, f32)>> = vec![None; steps_per_bar];
    let chord_tones = [0i32, 2, 4, 7];
    let mut cur_deg = *mrng.choose(&[0i32, 2, 4]).unwrap_or(&0);
    let mut last_delta = 0i32;
    let climax_step = (steps_per_bar * 5) / 8; // Emotional peak ~62% through phrase
    let cadence_step = steps_per_bar.saturating_sub(2); // Open cadence leaves final step to breathe!

    for s in 0..steps_per_bar {
        // Leave last step airy as natural phrase breathing space (negative space!)
        if s == steps_per_bar - 1 && mrng.chance(0.78) {
            continue;
        }
        let is_downbeat = s == 0;
        let is_strong = s == 0 || s == steps_per_bar / 2 || (steps_per_bar == 16 && s % 4 == 0);
        let dna_boost = (step_energy[s] / max_se) * 0.24;
        let prob = if is_downbeat {
            0.96
        } else if s == cadence_step {
            0.88
        } else if is_strong {
            (dens + 0.14 + dna_boost).min(0.88)
        } else {
            (dens * 0.64 + dna_boost).min(0.76)
        };

        if mrng.chance(prob) {
            let prev_deg = cur_deg;
            if is_downbeat {
                cur_deg = *mrng.choose(&[0i32, 2, 4]).unwrap_or(&0);
            } else if s == cadence_step {
                // Antecedent ends on an OPEN Half-Cadence (dominant 5th = 4, supertonic = 1, or leading = 6)
                // creating musical tension ("question") awaiting Phrase A's answer!
                let hc_target = *mrng.choose(&[4i32, 4, 1, scale_len - 1]).unwrap_or(&4);
                cur_deg = hc_target.clamp(0, scale_len + 1);
            } else if last_delta.abs() >= 3 {
                // Meyer / Huron Gap-Fill Principle: after a wide leap (>= 3 scale degrees),
                // step back in the OPPOSITE direction to fill the melodic gap!
                let recover = -last_delta.signum() * *mrng.choose(&[1i32, 1, 2]).unwrap_or(&1);
                cur_deg = (cur_deg + recover).clamp(-1, scale_len + 2);
            } else if is_strong {
                // GTTM Metric Hierarchy: gravitate toward stable chord tones following gentle arch contour
                let arch_bias = if s <= climax_step { 1 } else { -1 };
                let target = if s == climax_step {
                    *mrng.choose(&[4i32, 5, 7]).unwrap_or(&4)
                } else {
                    *mrng.choose(&chord_tones).unwrap_or(&2)
                };
                let step_move = (target - cur_deg).clamp(-3, 3);
                cur_deg = (cur_deg + if step_move == 0 { arch_bias } else { step_move })
                    .clamp(-1, scale_len + 2);
            } else {
                // Passing tone / neighbor tone / occasional expressive leap on weak beats
                let arch_dir = if s < climax_step { 1i32 } else { -1i32 };
                let delta = if mrng.chance(0.16) {
                    arch_dir * 3 // expressive leap (will trigger Gap-Fill recovery on next note!)
                } else if mrng.chance(0.58) {
                    arch_dir * *mrng.choose(&[1i32, 1, 2]).unwrap_or(&1)
                } else {
                    *mrng.choose(&[-1i32, 0, 1]).unwrap_or(&0)
                };
                cur_deg = (cur_deg + delta).clamp(-1, scale_len + 2);
            }
            last_delta = cur_deg - prev_deg;

            // Metric hierarchy velocity: downbeat strongest, strong beats warm, weak beats delicate
            let vel = if is_downbeat {
                mrng.range_f32(0.88, 1.0)
            } else if is_strong || s == climax_step {
                mrng.range_f32(0.76, 0.92)
            } else {
                mrng.range_f32(0.52, 0.74)
            };
            motif_a[s] = Some((cur_deg, vel));
        }
    }

    // === Phrase A' (Consequent / Answer): keeps first ~55% of A verbatim, resolves to Authentic Cadence! ===
    let mut motif_ap = motif_a.clone();
    let tail_start = (steps_per_bar * 9) / 16;
    let resolve_target = *mrng.choose(&[0i32, 0, 2]).unwrap_or(&0); // Tonic (Do) or warm 3rd (Mi)
    let mut prev_tail = motif_ap[..tail_start]
        .iter()
        .rev()
        .find_map(|o| o.map(|(d, _)| d))
        .unwrap_or(2);
    for s in tail_start..steps_per_bar {
        if s == cadence_step {
            // Closed Authentic Cadence answering Phrase A's question!
            motif_ap[s] = Some((resolve_target, 0.90));
            prev_tail = resolve_target;
        } else if s == steps_per_bar - 1 {
            // Let the resolved tonic ring cleanly into breathing space
            motif_ap[s] = None;
        } else if let Some((_, vel)) = motif_ap[s] {
            // Stepwise descent/approach guiding smoothly into the authentic cadence tone
            let dir = (resolve_target - prev_tail).signum();
            let stepped = (prev_tail + dir).clamp(-1, scale_len + 2);
            motif_ap[s] = Some((stepped, (vel * 0.96).clamp(0.55, 0.92)));
            prev_tail = stepped;
        }
    }

    // === Phrase B (Development / Climax): elevated lyrical contour + leading suspension back home ===
    let mut motif_b: Vec<Option<(i32, f32)>> = vec![None; steps_per_bar];
    for s in 0..steps_per_bar {
        if s == cadence_step {
            // Tendency tone (leading/subtonic or dominant) pulling smoothly back to returning Phrase A!
            motif_b[s] = Some((*mrng.choose(&[scale_len - 1, 4]).unwrap_or(&4), 0.82));
        } else if s == steps_per_bar - 1 {
            motif_b[s] = None;
        } else if let Some((deg, vel)) = motif_a[s] {
            if s % 2 == 0 || mrng.chance(0.68) {
                let lifted = (deg + 2).clamp(0, scale_len + 3);
                motif_b[s] = Some((lifted, (vel * 1.03).min(0.98)));
            }
        }
    }

    let base_midi = (octave.clamp(-1, 1) as i32 + 5) * 12 + (track.meta.key_root as i32); // ~MIDI 48..84
    let micro_glide = (-1.0 / (glide_ms.clamp(1.5, 14.0) * 0.001 * sr)).exp();
    let atk_secs = 0.013f32; // Smooth 13 ms cosine attack -> mathematically zero digital clicks/pops!
    let decay_coeff = (-1.0 / (note_decay_secs.clamp(0.24, 0.82) * sr)).exp();
    let release_coeff = (-1.0 / (0.19 * sr)).exp(); // Silky piano/Rhodes overlapping release tail!
    let base_tone = tone_hz.clamp(680.0, 2350.0);
    let timbre_blend = source_timbre_blend.clamp(0.28, 0.65);

    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];

    let tonic_hz = midi_to_hz(60.0 + track.meta.key_root as f32 + global_transpose_st).clamp(220.0, 520.0);
    let total_bars = (target_frames / bar_frames).max(1);
    let bars_per_sec = arrangement.bars_per_macro_section(total_bars);

    // 6-voice polyphonic zero-click Rhodes / felt-keys voice pool (natural sustain overlap + chorus harmony!)
    #[derive(Clone, Copy, Default)]
    struct MelVoice {
        active: bool,
        releasing: bool,
        hz: f32,
        target_hz: f32,
        phase_a: f32,
        phase_b: f32,
        phase_tine: f32,
        vib_phase: f32,
        src_pos: f32,
        src_rate: f32,
        age_secs: f32,
        vel: f32,
        amp_env: f32,
        pan: f32,
    }

    let mut voices = [MelVoice::default(); 6];
    let mut filt_env = 0.0f32;

    // 2-pole Butterworth-smooth Cytomic LPF (Q = 0.68 — zero nasal peak, warm vintage rolloff!)
    let mut ic1_l = 0.0f32;
    let mut ic2_l = 0.0f32;
    let mut ic1_r = 0.0f32;
    let mut ic2_r = 0.0f32;
    // Clean 210 Hz 1-pole HPF on pitch-tracked harmonic source DNA so it stays airy and un-muddy
    let src_hp_a = (-TAU * 210.0 / sr).exp();
    let mut hp_prev_l = 0.0f32;
    let mut hp_prev_r = 0.0f32;
    let mut hp_out_l = 0.0f32;
    let mut hp_out_r = 0.0f32;

    let mut last_global_step = usize::MAX;
    let inv_sr = 1.0 / sr;
    let harm_len = harm_src.len().max(1);

    let spawn_note = |voices: &mut [MelVoice; 6],
                      hz: f32,
                      vel: f32,
                      pan: f32,
                      anchor: usize,
                      is_lead: bool| {
        if is_lead {
            // Smoothly release active voices instead of hard-chopping amplitude (eliminates clicks!)
            for v in voices.iter_mut() {
                if v.active {
                    v.releasing = true;
                }
            }
        }
        // Pick an inactive slot, or the quietest releasing slot
        let mut slot = 0usize;
        let mut best_score = f32::MAX;
        for (idx, v) in voices.iter().enumerate() {
            if !v.active {
                slot = idx;
                break;
            }
            let sc = v.amp_env + if v.releasing { 0.0 } else { 1.0 };
            if sc < best_score {
                best_score = sc;
                slot = idx;
            }
        }
        let mut sr_ratio = hz / tonic_hz;
        while sr_ratio > 1.42 {
            sr_ratio *= 0.5;
        }
        while sr_ratio < 0.72 {
            sr_ratio *= 2.0;
        }
        voices[slot] = MelVoice {
            active: true,
            releasing: false,
            hz: hz * 0.9965, // Subtle organic pitch bloom into center pitch
            target_hz: hz,
            phase_a: 0.0, // Starts at zero-crossing -> mathematically click-free!
            phase_b: 0.0,
            phase_tine: 0.0,
            vib_phase: 0.0,
            src_pos: (anchor % harm_len) as f32,
            src_rate: sr_ratio,
            age_secs: 0.0,
            vel,
            amp_env: 0.0,
            pan,
        };
    };

    for i in 0..target_frames {
        // Apply subtle human groove swing to odd subdivisions (matched 1:1 with bass & organic groove!)
        let raw_step = i / step_frames;
        let in_step = i % step_frames;
        let global_step = if raw_step % 2 == 1 && in_step < swing_frames {
            raw_step.saturating_sub(1)
        } else {
            raw_step
        };
        let bar_idx = global_step / steps_per_bar;
        let step_in_bar = global_step % steps_per_bar;
        let section = (bar_idx / bars_per_sec) % 4;
        let bright_mult = arrangement.form.section_brightness(section, arrangement.evolution_depth);

        if global_step != last_global_step {
            last_global_step = global_step;
            let variant = arrangement.form.section_theme_variant(section);
            let pattern = match variant {
                0 => &motif_a,
                1 => &motif_ap,
                _ => &motif_b,
            };
            if let Some((deg_off, vel)) = pattern[step_in_bar] {
                let chord_deg = arrangement.chord_degree_at(bar_idx) as i32;
                let total_deg = chord_deg + deg_off;
                let semi = Arrangement::degree_to_semitones(&rel_scale, total_deg);
                // Warm singing register (MIDI 56..79 => ~208..784 Hz, never shrill!)
                let mut midi = (base_midi + semi) as f32 + global_transpose_st;
                while midi < 56.0 {
                    midi += 12.0;
                }
                while midi > 79.0 {
                    midi -= 12.0;
                }
                let hz = midi_to_hz(midi).clamp(205.0, 820.0);
                let anchor = ((bar_idx * steps_per_bar + step_in_bar) * (harm_len / 32).max(64)) % harm_len;
                let pan = ((step_in_bar as f32 * 0.85).sin() * 0.20).clamp(-0.26, 0.26);
                spawn_note(&mut voices, hz, vel, pan, anchor, true);
                filt_env = (filt_env * 0.35 + 0.55 + 0.45 * vel).min(1.0);

                // Emotional Chorus Blossom: on strong beats in Climax Section B (variant == 2),
                // gently harmonize with a warm diatonic 3rd below for lush polyphonic lift!
                let is_chorus_accent = variant == 2
                    && (step_in_bar == 0
                        || step_in_bar == steps_per_bar / 2
                        || step_in_bar == climax_step);
                if is_chorus_accent {
                    let harm_semi = Arrangement::degree_to_semitones(&rel_scale, total_deg - 2);
                    let mut h_midi = (base_midi + harm_semi) as f32 + global_transpose_st;
                    while h_midi < 53.0 {
                        h_midi += 12.0;
                    }
                    while h_midi > 76.0 {
                        h_midi -= 12.0;
                    }
                    let h_hz = midi_to_hz(h_midi).clamp(175.0, 680.0);
                    spawn_note(
                        &mut voices,
                        h_hz,
                        vel * 0.44,
                        (-pan * 1.15).clamp(-0.34, 0.34),
                        (anchor + harm_len / 7) % harm_len,
                        false,
                    );
                }
            }
        }

        filt_env *= (-1.0 / (0.16 * sr)).exp();

        let mut osc_sum_l = 0.0f32;
        let mut osc_sum_r = 0.0f32;
        let mut src_sum_l = 0.0f32;
        let mut src_sum_r = 0.0f32;
        let mut max_active_vel = 0.0f32;

        for v in &mut voices {
            if !v.active {
                continue;
            }
            v.age_secs += inv_sr;
            v.hz = micro_glide * v.hz + (1.0 - micro_glide) * v.target_hz;

            // Smooth cosine-curved attack (zero-slope start & end -> zero click!) into natural decay/release
            if v.age_secs < atk_secs && !v.releasing {
                let u = (v.age_secs / atk_secs).clamp(0.0, 1.0);
                v.amp_env = v.vel * (0.5 - 0.5 * (PI * u).cos());
            } else {
                v.amp_env *= if v.releasing { release_coeff } else { decay_coeff };
                if v.amp_env < 1.2e-4 {
                    v.active = false;
                    continue;
                }
            }
            if v.amp_env > max_active_vel {
                max_active_vel = v.amp_env;
            }

            // Delayed singing vibrato (~5.1 Hz) blooms smoothly after 120 ms on sustained tones (~+/-6 cents)
            let vib_ramp = ((v.age_secs - 0.12) / 0.20).clamp(0.0, 1.0);
            v.vib_phase = (v.vib_phase + 5.1 * inv_sr).fract();
            let vib_mult = 1.0 + 0.0035 * vib_ramp * (TAU * v.vib_phase).sin();
            let inst_hz = v.hz * vib_mult;

            v.phase_a = (v.phase_a + inst_hz * inv_sr).fract();
            v.phase_b = (v.phase_b + (inst_hz * 1.0024) * inv_sr).fract();
            v.phase_tine = (v.phase_tine + (inst_hz * 2.756).min(sr * 0.36) * inv_sr).fract();

            // Smooth cosine-ramped Rhodes tine bell (8 ms smooth rise into 36 ms decay -> warm shimmer, zero click!)
            let tine_rise = (v.age_secs / 0.008).clamp(0.0, 1.0);
            let tine_env = (0.5 - 0.5 * (PI * tine_rise).cos()) * (-v.age_secs / 0.036).exp() * v.vel * v.vel;
            let sine_core = (TAU * v.phase_a).sin();
            let tine_chime = (TAU * v.phase_tine).sin() * tine_env * 0.062;

            let vl = (sample_wavetable(&wt, v.phase_a) * 0.42
                + sample_wavetable(&wt, v.phase_b) * 0.18
                + sine_core * 0.38
                + tine_chime)
                * v.amp_env;
            let vr = (sample_wavetable(&wt, v.phase_b) * 0.42
                + sample_wavetable(&wt, v.phase_a) * 0.18
                + sine_core * 0.38
                + tine_chime)
                * v.amp_env;

            let pan_a = (v.pan + 1.0) * 0.25 * PI;
            let pl = pan_a.cos() * 1.32;
            let pr = pan_a.sin() * 1.32;
            osc_sum_l += vl * pl;
            osc_sum_r += vr * pr;

            // Smoothly faded pitch-tracked harmonic source grain (18 ms cosine entry -> zero sample-jump pop!)
            let src_fade = if v.age_secs < 0.018 {
                0.5 - 0.5 * (PI * (v.age_secs / 0.018)).cos()
            } else {
                1.0
            };
            let sl = sample_hermite(&harm_src.left, v.src_pos) * v.amp_env * src_fade;
            let sr_s = sample_hermite(&harm_src.right, v.src_pos) * v.amp_env * src_fade;
            v.src_pos += v.src_rate;
            src_sum_l += sl * pl;
            src_sum_r += sr_s * pr;
        }

        hp_out_l = src_hp_a * (hp_out_l + src_sum_l - hp_prev_l);
        hp_out_r = src_hp_a * (hp_out_r + src_sum_r - hp_prev_r);
        hp_prev_l = src_sum_l;
        hp_prev_r = src_sum_r;

        let raw_mix_l = osc_sum_l * (1.0 - timbre_blend * 0.44) + hp_out_l * timbre_blend * 1.05;
        let raw_mix_r = osc_sum_r * (1.0 - timbre_blend * 0.44) + hp_out_r * timbre_blend * 1.05;
        // Velocity-sensitive asymmetric pickup/tube warmth (even harmonics bloom on accents, pure on soft notes)
        let asym = 0.075 * max_active_vel.min(1.0);
        let mix_l = (raw_mix_l + asym * raw_mix_l * raw_mix_l).tanh();
        let mix_r = (raw_mix_r + asym * raw_mix_r * raw_mix_r).tanh();

        // Velvety Butterworth Cytomic 2-pole LPF (Q = 0.68 — zero nasal peak, warm vintage rolloff!)
        let fc = (base_tone * bright_mult * (0.60 + 0.80 * filt_env)).clamp(340.0, 3100.0_f32.min(sr * 0.34));
        let g = (PI * fc / sr).tan();
        let k = 1.0 / 0.68;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3_l = mix_l - ic2_l;
        let v1_l = a1 * ic1_l + a2 * v3_l;
        let v2_l = ic2_l + a2 * ic1_l + a3 * v3_l;
        ic1_l = 2.0 * v1_l - ic1_l;
        ic2_l = 2.0 * v2_l - ic2_l;

        let v3_r = mix_r - ic2_r;
        let v1_r = a1 * ic1_r + a2 * v3_r;
        let v2_r = ic2_r + a2 * ic1_r + a3 * v3_r;
        ic1_r = 2.0 * v1_r - ic1_r;
        ic2_r = 2.0 * v2_r - ic2_r;

        left[i] = v2_l * 0.92;
        right[i] = v2_r * 0.92;
    }

    StereoBuffer::from_channels(sample_rate, left, right)
}

/// Lush, parsimoniously voice-led evolving chord pad/keys respecting the Plomp-Levelt Low Interval Limit.
#[allow(clippy::too_many_arguments)]
fn render_chord_weaver(
    harm_src: &StereoBuffer,
    track: &SourceTrack,
    scale_mode: ScaleMode,
    arrangement: &Arrangement,
    target_frames: usize,
    sample_rate: u32,
    beat_samples: f32,
    voicing_notes: usize,
    octave: i8,
    source_blend: f32,
    warmth_hz: f32,
    detune_cents: f32,
    swell_ms: f32,
    pulse_depth: f32,
    global_transpose_st: f32,
    planner: &mut FftPlanner<f32>,
) -> StereoBuffer {
    let sr = sample_rate as f32;
    let rel_scale = scale_mode.relative_intervals(&track.meta.dominant_scale, track.meta.key_root);
    let wt = build_source_dna_wavetable(harm_src, sample_rate, planner, 1.78);

    let n_tones = voicing_notes.clamp(3, 4);
    let beats_per_chord = arrangement.beats_per_chord.clamp(2.0, 8.0);
    let chord_frames = ((beat_samples * beats_per_chord).round() as usize).max(1024);
    let base_midi = (octave.clamp(-1, 1) as i32 + 4) * 12 + (track.meta.key_root as i32); // ~MIDI 48..72

    let detune_ratio = 2.0f32.powf(detune_cents.clamp(2.0, 9.5) / 1200.0);
    let glide_coeff = (-1.0 / (swell_ms.clamp(25.0, 260.0) * 0.001 * sr)).exp();
    let base_fc = warmth_hz.clamp(720.0, 3200.0);
    let src_mix = source_blend.clamp(0.18, 0.62);
    let pulse = pulse_depth.clamp(0.0, 0.40);

    // Solve true parsimonious voice-led chord frequencies respecting Low-Interval-Limit spacing!
    let chord_freqs = voice_lead_chord_progression(
        arrangement,
        &rel_scale,
        n_tones,
        base_midi,
        global_transpose_st,
    );
    let prog_len = chord_freqs.len().max(1);
    let total_bars = (target_frames / chord_frames).max(1);
    let bars_per_sec = arrangement.bars_per_macro_section(total_bars);
    // Subtle 11 ms rolled-chord micro-arpeggiation stagger across chord tones on transitions
    let roll_step_frames = ((0.011 * sr).round() as usize).max(1);

    let mut cur_hz = chord_freqs[0];
    let mut ph_l = [0.0f32; 4];
    let mut ph_r = [0.0f32; 4];
    let inv_tones = 1.0 / (n_tones as f32).sqrt();

    let mut ic1_l = 0.0f32;
    let mut ic2_l = 0.0f32;
    let mut ic1_r = 0.0f32;
    let mut ic2_r = 0.0f32;

    // 1-pole 130 Hz HPF on harmonic source texture so chords carry warm full-bodied glue without sub mud!
    let hp_a = (-TAU * 130.0 / sr).exp();
    let mut hp_pl = 0.0f32;
    let mut hp_pr = 0.0f32;
    let mut hp_ol = 0.0f32;
    let mut hp_or = 0.0f32;
    let src_len = harm_src.len().max(1);
    let wrap_fade = ((0.040 * sr) as usize).min(src_len / 6).max(16);

    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];

    for i in 0..target_frames {
        let bar_idx = i / chord_frames;
        let frame_in_bar = i % chord_frames;
        let prog_step = bar_idx % prog_len;
        let prev_step = (bar_idx + prog_len - 1) % prog_len;
        let local_in_bar = frame_in_bar as f32 / chord_frames as f32;
        let section = (bar_idx / bars_per_sec) % 4;
        let bright_mult = arrangement.form.section_brightness(section, arrangement.evolution_depth);

        // Living keyboardist chord-bloom: gentle re-swell on chord changes + warm filter bloom!
        let swell = if local_in_bar < 0.06 {
            0.76 + 0.24 * (0.5 - 0.5 * (PI * (local_in_bar / 0.06)).cos())
        } else {
            1.0
        };
        let chord_bloom = (-local_in_bar * 3.8).exp() * 0.30;
        let beat_phase = (i as f32 / beat_samples).fract();
        let pulse_env = 1.0 - pulse * 0.45 * (1.0 - (TAU * beat_phase).cos());

        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for t in 0..n_tones {
            // Rolled-chord stagger: lower voices settle first, upper extensions bloom 11..33 ms later
            let target_f = if bar_idx > 0 && frame_in_bar < t * roll_step_frames {
                chord_freqs[prev_step][t]
            } else {
                chord_freqs[prog_step][t]
            };
            cur_hz[t] = glide_coeff * cur_hz[t] + (1.0 - glide_coeff) * target_f;
            let det = if t % 2 == 0 { detune_ratio } else { 1.0 / detune_ratio };
            ph_l[t] = (ph_l[t] + cur_hz[t] / sr).fract();
            ph_r[t] = (ph_r[t] + (cur_hz[t] * det) / sr).fract();
            // Spread chord voices gently across stereo panorama (wider in chorus B, centered bottom!)
            let spread: f32 = if section == 2 { 1.15 } else { 1.0 };
            let w_l: f32 = match t {
                0 => 0.52,
                1 => (0.5f32 + 0.14 * spread).min(0.72),
                2 => (0.5f32 - 0.14 * spread).max(0.28),
                _ => (0.5f32 + 0.11 * spread).min(0.68),
            };
            let w_r = 1.0 - w_l;
            // Warm Rhodes/Juno blend: silky wavetable + warm sine body so chords sit richly under melody!
            let vl = sample_wavetable(&wt, ph_l[t]) * 0.62 + (TAU * ph_l[t]).sin() * 0.38;
            let vr = sample_wavetable(&wt, ph_r[t]) * 0.62 + (TAU * ph_r[t]).sin() * 0.38;
            acc_l += vl * w_l + vr * w_r;
            acc_r += vr * w_l + vl * w_r;
        }
        acc_l *= inv_tones * swell * pulse_env;
        acc_r *= inv_tones * swell * pulse_env;

        // Weave clean crossfaded high-passed harmonic source audio softly underneath the chords (zero wrap click!)
        let si = i % src_len;
        let wrap_g = if si < wrap_fade {
            0.5 - 0.5 * (PI * si as f32 / wrap_fade as f32).cos()
        } else if si + wrap_fade > src_len {
            let rem = src_len - si;
            0.5 - 0.5 * (PI * rem as f32 / wrap_fade as f32).cos()
        } else {
            1.0
        };
        let sl = harm_src.left[si] * wrap_g;
        let sr_s = harm_src.right[si] * wrap_g;
        hp_ol = hp_a * (hp_ol + sl - hp_pl);
        hp_or = hp_a * (hp_or + sr_s - hp_pr);
        hp_pl = sl;
        hp_pr = sr_s;

        let xl = (acc_l * (1.0 - src_mix * 0.32) + hp_ol * src_mix * 0.65 * pulse_env) * 1.12;
        let xr = (acc_r * (1.0 - src_mix * 0.32) + hp_or * src_mix * 0.65 * pulse_env) * 1.12;

        // Slow warm filter animation + chord-bloom + lush chorus openness
        let lfo = (TAU * (i as f32 / (chord_frames as f32 * 2.0))).sin();
        let fc = (base_fc * bright_mult * (1.0 + chord_bloom + 0.16 * lfo)).clamp(420.0, sr * 0.36);
        let g = (PI * fc / sr).tan();
        let k = 1.0 / 0.72;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3_l = xl - ic2_l;
        let v1_l = a1 * ic1_l + a2 * v3_l;
        let v2_l = ic2_l + a2 * ic1_l + a3 * v3_l;
        ic1_l = 2.0 * v1_l - ic1_l;
        ic2_l = 2.0 * v2_l - ic2_l;

        let v3_r = xr - ic2_r;
        let v1_r = a1 * ic1_r + a2 * v3_r;
        let v2_r = ic2_r + a2 * ic1_r + a3 * v3_r;
        ic1_r = 2.0 * v1_r - ic1_r;
        ic2_r = 2.0 * v2_r - ic2_r;

        left[i] = v2_l;
        right[i] = v2_r;
    }

    StereoBuffer::from_channels(sample_rate, left, right)
}

/// Clean, tight, melodic chord-following bassline (sculpted to avoid boomy 100-250 Hz mud!).
#[allow(clippy::too_many_arguments)]
fn render_bass_groove(
    harm_src: &StereoBuffer,
    track: &SourceTrack,
    scale_mode: ScaleMode,
    arrangement: &Arrangement,
    target_frames: usize,
    sample_rate: u32,
    beat_samples: f32,
    octave: i8,
    pattern_seed: u64,
    cutoff_hz: f32,
    decay_secs: f32,
    melodic_walk: f32,
    warmth: f32,
    global_transpose_st: f32,
    planner: &mut FftPlanner<f32>,
) -> StereoBuffer {
    let sr = sample_rate as f32;
    let rel_scale = scale_mode.relative_intervals(&track.meta.dominant_scale, track.meta.key_root);
    let wt = build_source_dna_wavetable(harm_src, sample_rate, planner, 1.45);
    let mut brng = DeterministicRng::from_seed(pattern_seed, "bass_groove", &[16]);

    let beats_per_bar = arrangement.beats_per_chord.clamp(2.0, 8.0);
    let bar_frames = ((beat_samples * beats_per_bar).round() as usize).max(1024);
    let step_frames = (bar_frames / 16).max(128);

    // Musical 16-step bass pattern: solid root on step 0, tasteful syncopated pockets, airy rests!
    let mut pat_a: [Option<(i32, f32)>; 16] = [None; 16];
    let walk = melodic_walk.clamp(0.0, 0.70);
    pat_a[0] = Some((0, 1.0));
    let candidate_slots = [3usize, 4, 6, 8, 10, 11, 12, 14];
    for &slot in &candidate_slots {
        let base_p = if slot == 8 || slot == 6 { 0.70 } else { 0.35 };
        if brng.chance(base_p) {
            let deg_off = if brng.chance(walk) {
                *brng.choose(&[0i32, 0, 2, 4, -1]).unwrap_or(&0)
            } else {
                0
            };
            let vel = if slot % 4 == 0 { 0.90 } else { 0.72 };
            pat_a[slot] = Some((deg_off, vel));
        }
    }

    // Turnaround bar 4 adds a melodic passing note on step 14 leading back into bar 1 tonic!
    let mut pat_turn = pat_a;
    pat_turn[14] = Some((*brng.choose(&[4i32, -1, 2]).unwrap_or(&4), 0.80));

    let base_midi = (octave.clamp(1, 2) as i32 + 1) * 12 + (track.meta.key_root as i32); // ~36..55
    let atk_coeff = (-1.0 / (0.009 * sr)).exp(); // Smooth 9 ms warm attack -> zero bass onset pop!
    let dec_coeff = (-1.0 / (decay_secs.clamp(0.18, 0.52) * sr)).exp();
    let glide = (-1.0 / (0.022 * sr)).exp();
    let base_fc = cutoff_hz.clamp(140.0, 460.0);
    let drv = warmth.clamp(1.0, 1.75);
    // Match exact human groove swing of MelodicMotif & OrganicGroove so rhythm section locks 1:1!
    let swing_frames = ((step_frames as f32 * 0.075).min(0.012 * sr).round() as usize)
        .min(step_frames / 4);

    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];

    let mut cur_hz = 65.0f32;
    let mut target_hz = 65.0f32;
    let mut ph_sub = 0.0f32;
    let mut ph_body = 0.0f32;
    let mut env = 0.0f32;
    let mut filt_env = 0.0f32;
    let mut in_atk = false;
    let mut cur_vel = 1.0f32;
    let mut last_step = usize::MAX;
    let mut lp1 = 0.0f32;
    let mut lp2 = 0.0f32;

    for i in 0..target_frames {
        let raw_step = i / step_frames;
        let in_step = i % step_frames;
        let gstep = if raw_step % 2 == 1 && in_step < swing_frames {
            raw_step.saturating_sub(1)
        } else {
            raw_step
        };
        let bar_idx = gstep / 16;
        let step_in_bar = gstep % 16;
        if gstep != last_step {
            last_step = gstep;
            let pat = if bar_idx % 4 == 3 { &pat_turn } else { &pat_a };
            if let Some((deg_off, vel)) = pat[step_in_bar] {
                let chord_deg = arrangement.chord_degree_at(bar_idx) as i32;
                let next_chord_deg = arrangement.chord_degree_at(bar_idx + 1) as i32;
                // Counterpoint passing-tone approach: on turnaround step 14 before a chord change,
                // step smoothly 1 scale degree above or below the upcoming root!
                let target_deg = if step_in_bar == 14 && next_chord_deg != chord_deg {
                    let dir = (next_chord_deg - chord_deg).signum();
                    next_chord_deg - dir
                } else {
                    chord_deg + deg_off
                };
                let semi = Arrangement::degree_to_semitones(&rel_scale, target_deg);
                let mut midi = (base_midi + semi) as f32 + global_transpose_st;
                // Low Interval Limit: keep deep bass clean (MIDI 32..48 => ~52..131 Hz),
                // avoiding muddy 3rds in the deepest sub octave (< MIDI 41)
                if deg_off == 2 && midi < 41.0 {
                    midi = (base_midi + Arrangement::degree_to_semitones(&rel_scale, chord_deg)) as f32
                        + global_transpose_st;
                }
                while midi < 32.0 {
                    midi += 12.0;
                }
                while midi > 48.0 {
                    midi -= 12.0;
                }
                target_hz = midi_to_hz(midi);
                cur_vel = vel;
                in_atk = true;
                filt_env = (filt_env * 0.35 + 0.60 + 0.35 * vel).min(1.0);
            }
        }

        cur_hz = glide * cur_hz + (1.0 - glide) * target_hz;
        if in_atk {
            env = atk_coeff * env + (1.0 - atk_coeff) * cur_vel;
            if env >= cur_vel * 0.96 {
                in_atk = false;
            }
        } else {
            env *= dec_coeff;
        }
        filt_env *= (-1.0 / (0.12 * sr)).exp();

        ph_sub = (ph_sub + cur_hz / sr).fract();
        ph_body = (ph_body + (cur_hz * 2.0) / sr).fract();
        // Clean sub fundamental + defined 2nd-harmonic melodic body so bass reads clearly on headphones!
        let osc = (TAU * ph_sub).sin() * 0.64 + sample_wavetable(&wt, ph_body) * 0.36;
        let sat = (osc * drv).tanh() / drv.tanh().max(0.5);

        let fc = (base_fc * (0.75 + 0.95 * filt_env)).clamp(100.0, 720.0);
        let lp_a = 1.0 - (-TAU * fc / sr).exp();
        lp1 += lp_a * (sat - lp1);
        lp2 += lp_a * (lp1 - lp2);

        let s = lp2 * env * 0.92;
        left[i] = s;
        right[i] = s;
    }

    StereoBuffer::from_channels(sample_rate, left, right)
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
    let sr = sample_rate as f32;
    let src_len = src.len() as f32;
    let dir = if reverse { -1.0 } else { 1.0 };
    let step = rate * dir;
    let mut pos = offset_samples.rem_euclid(src_len);

    // Smooth 35 ms cosine wraparound + gentle transient tamer so background source-DNA texture
    // glides smoothly like warm tape without off-grid percussive pops clashing against the groove!
    let fade = (sr * 0.035).min(src_len * 0.12).max(16.0);
    let fast_a = (-1.0 / (0.005 * sr)).exp();
    let slow_a = (-1.0 / (0.085 * sr)).exp();
    let lp_a = 1.0 - (-TAU * 4800.0_f32.min(sr * 0.42) / sr).exp();
    let mut env_fast = 0.01f32;
    let mut env_slow = 0.01f32;
    let mut lp_l = 0.0f32;
    let mut lp_r = 0.0f32;

    for i in 0..target_frames {
        let p = pos.rem_euclid(src_len);
        let mut l = sample_hermite(&src.left, p);
        let mut r = sample_hermite(&src.right, p);
        if p < fade {
            let g = 0.5 - 0.5 * (PI * (p / fade)).cos();
            l *= g;
            r *= g;
        } else if p > src_len - fade {
            let g = 0.5 - 0.5 * (PI * ((src_len - p) / fade)).cos();
            l *= g;
            r *= g;
        }

        let mag = 0.5 * (l.abs() + r.abs());
        env_fast = fast_a * env_fast + (1.0 - fast_a) * mag;
        env_slow = slow_a * env_slow + (1.0 - slow_a) * mag;
        let spike_ratio = env_fast / (env_slow * 1.65 + 0.015);
        let tame = if spike_ratio > 1.0 {
            spike_ratio.powf(-0.55)
        } else {
            1.0
        };

        lp_l += lp_a * (l * tame - lp_l);
        lp_r += lp_a * (r * tame - lp_r);
        left[i] = lp_l;
        right[i] = lp_r;
        pos += step;
    }
    StereoBuffer::from_channels(sample_rate, left, right)
}

/// Cohesive, zero-click, melody-locked organic groove engine:
/// Locks 1:1 to the Arrangement bar grid and human swing of MelodicMotif & BassGroove,
/// blending warm analog downtempo kick + tape-filtered source-DNA backbeat snare/rim (beats 2 & 4)
/// + silky brushed swung shaker/hat air with true song-arc entrance & chorus lift.
#[allow(clippy::too_many_arguments)]
fn render_beat_slicer(
    src: &StereoBuffer,
    track: &SourceTrack,
    arrangement: &Arrangement,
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
    let sr = sample_rate as f32;
    let inv_sr = 1.0 / sr;
    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];
    let mut pat_rng = DeterministicRng::from_seed(
        pattern_seed,
        "organic_groove",
        &[steps as u64, euclidean_pulses as u64],
    );

    // Exact 16-step per bar grid & identical human swing (~7.5%, <= 12 ms) as MelodicMotif & BassGroove!
    let beats_per_bar = arrangement.beats_per_chord.clamp(2.0, 8.0);
    let bar_frames = ((beat_samples * beats_per_bar).round() as usize).max(1024);
    let step_frames = (bar_frames / 16).max(128);
    let swing_frames = ((step_frames as f32 * 0.075).min(0.012 * sr).round() as usize)
        .min(step_frames / 4);
    let total_bars = (target_frames / bar_frames).max(1);
    let bars_per_sec = arrangement.bars_per_macro_section(total_bars);

    // Collect onset anchors from source track to color the brushed snare/shaker with authentic source DNA
    let sr_ratio = sr / track.meta.sample_rate.max(1) as f32;
    let src_len = src.len().max(1);
    let mut anchors: Vec<usize> = track
        .meta
        .onset_frames
        .iter()
        .map(|&f| ((f as f32 * sr_ratio) as usize) % src_len)
        .collect();
    if anchors.len() < 4 {
        anchors = (0..8).map(|k| (k * src_len) / 8).collect();
    }

    // Choose a warm, cohesive, melody-friendly downtempo kick pocket (never random chaotic pops!)
    let kick_pockets: [&[usize]; 4] = [
        &[0, 10],        // Spacious chillwave / downtempo classic
        &[0, 6, 10],     // Warm syncopated head-nod pocket
        &[0, 8, 10],     // Grounded melodic four-floor-lite pulse
        &[0, 3, 8, 14],  // Rolling organic downtempo pocket
    ];
    let pocket_idx = ((pattern_seed as usize) + euclidean_pulses) % kick_pockets.len();
    let mut kick_mask = [false; 16];
    for &st in kick_pockets[pocket_idx] {
        kick_mask[st] = true;
    }
    if euclidean_pulses >= 10 && subdivision_beats <= 0.35 {
        kick_mask[10] = true;
    }

    // Subtle harmonic tuning of the warm drum body to key root (stays deeply musical, ~46..58 Hz!)
    let root_kick_hz = midi_to_hz(30.0 + (track.meta.key_root % 12) as f32).clamp(45.0, 62.0);
    let snare_tone_hz = (root_kick_hz * 3.45).clamp(165.0, 225.0);
    let src_rate_base = (global_pitch_ratio
        * 2.0f32.powf((pitch_jitter_semitones.clamp(-4.0, 4.0) * 0.15) / 12.0))
    .clamp(0.70, 1.35);
    let brush_softness = (slice_fade_ms.clamp(8.0, 26.0) * 0.001).clamp(0.008, 0.024);
    let ghost_prob = (stutter_chance.clamp(0.0, 0.35) + 0.25).clamp(0.20, 0.60);
    let rev_swell_prob = reverse_chance.clamp(0.0, 0.35);

    // Warm kit voice states (smooth continuous synthesis -> mathematically zero clicks!)
    let mut kick_age = 10.0f32;
    let mut kick_phase = 0.0f32;
    let mut kick_vel = 0.0f32;

    let mut snare_age = 10.0f32;
    let mut snare_phase = 0.0f32;
    let mut snare_vel = 0.0f32;
    let mut snare_src_pos = 0.0f32;
    let mut snare_rev = false;

    let mut hat_age = 10.0f32;
    let mut hat_vel = 0.0f32;
    let mut hat_src_pos = 0.0f32;
    let mut hat_pan = 0.0f32;

    // Warm tape tone shapers for snare source DNA (260 Hz .. 3.1 kHz) and silky brush air (3.0 .. 6.2 kHz)
    let sn_hp_a = (-TAU * 260.0 / sr).exp();
    let sn_lp_a = 1.0 - (-TAU * 3050.0_f32.min(sr * 0.38) / sr).exp();
    let mut sn_hp_prev = 0.0f32;
    let mut sn_hp_out = 0.0f32;
    let mut sn_lp1 = 0.0f32;
    let mut sn_lp2 = 0.0f32;

    let hat_hp_a = (-TAU * 3100.0_f32.min(sr * 0.36) / sr).exp();
    let hat_lp_a = 1.0 - (-TAU * 6200.0_f32.min(sr * 0.42) / sr).exp();
    let mut hat_hp_prev = 0.0f32;
    let mut hat_hp_out = 0.0f32;
    let mut hat_lp = 0.0f32;

    // Deterministic gentle pink/vinyl brush noise generator (zero harsh metallic ringing)
    let mut noise_state: u64 = pattern_seed ^ 0xA5A5_5A5A_1234_5678;
    let mut last_gstep = usize::MAX;

    for i in 0..target_frames {
        let raw_step = i / step_frames;
        let in_step = i % step_frames;
        let gstep = if raw_step % 2 == 1 && in_step < swing_frames {
            raw_step.saturating_sub(1)
        } else {
            raw_step
        };
        let bar_idx = gstep / 16;
        let step_in_bar = gstep % 16;
        let section = (bar_idx / bars_per_sec) % 4;

        if gstep != last_gstep {
            last_gstep = gstep;
            let is_intro_build = arrangement.form == PhraseForm::BuildReturn && section == 0;
            let is_chorus = section == 2;
            let is_turnaround_bar = bar_idx % 4 == 3;

            // 1. Kick trigger (warm downbeat anchor + cohesive pocket; softer heartbeat in BuildReturn intro)
            let kick_hit = if is_intro_build {
                step_in_bar == 0 || step_in_bar == 8
            } else {
                kick_mask[step_in_bar]
                    || (is_turnaround_bar && step_in_bar == 14)
                    || (is_chorus && step_in_bar == 6 && pat_rng.chance(0.45))
            };
            if kick_hit {
                kick_age = 0.0;
                kick_phase = 0.0; // Zero-crossing start -> zero click!
                kick_vel = if is_intro_build {
                    0.58
                } else if step_in_bar == 0 {
                    0.96
                } else if step_in_bar == 8 {
                    0.82
                } else {
                    0.74
                };
            }

            // 2. Backbeat Snare / Brushed Rim strictly on beats 2 & 4 (steps 4 & 12) + gentle bar-4 ghost
            let is_backbeat = step_in_bar == 4 || step_in_bar == 12;
            let is_ghost = !is_intro_build
                && ((is_turnaround_bar && step_in_bar == 15)
                    || (step_in_bar == 15 && pat_rng.chance(ghost_prob * 0.45)));
            if (!is_intro_build && is_backbeat) || is_ghost {
                snare_age = 0.0;
                snare_phase = 0.0;
                snare_vel = if is_backbeat {
                    if step_in_bar == 12 && is_chorus {
                        0.88
                    } else {
                        0.78
                    }
                } else {
                    0.34
                };
                let anc = anchors[(bar_idx * 4 + step_in_bar) % anchors.len()];
                snare_src_pos = anc as f32;
                snare_rev = is_ghost && pat_rng.chance(rev_swell_prob);
            }

            // 3. Silky Swung Hi-Hat / Brushed Vinyl Shaker Air (8ths + soft swung offbeat whispers)
            let is_eighth = step_in_bar % 2 == 0;
            let is_whisper = step_in_bar % 4 == 3 && (is_chorus || pat_rng.chance(0.45));
            if is_eighth || is_whisper {
                hat_age = 0.0;
                hat_vel = if is_whisper {
                    0.26
                } else if step_in_bar % 4 == 2 {
                    if is_chorus { 0.62 } else { 0.50 } // Soft offbeat groove lift
                } else if step_in_bar == 0 {
                    0.46
                } else {
                    0.38
                };
                if is_intro_build {
                    hat_vel *= 0.85;
                }
                let anc = anchors[(bar_idx * 7 + step_in_bar * 3) % anchors.len()];
                hat_src_pos = anc as f32;
                hat_pan = if step_in_bar % 4 == 2 { 0.22 } else { -0.18 };
            }
        }

        // Advance lightweight deterministic white/brush noise
        noise_state = noise_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let white = ((noise_state >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;

        // --- Render Kick (warm zero-click analog thump: 5.5 ms cosine attack, smooth pitch drop) ---
        let mut kick_out = 0.0f32;
        if kick_age < 0.34 {
            kick_age += inv_sr;
            let atk = if kick_age < 0.0055 {
                0.5 - 0.5 * (PI * (kick_age / 0.0055)).cos()
            } else {
                1.0
            };
            let env = atk * (-kick_age / 0.125).exp() * kick_vel;
            let pitch_env = (-kick_age / 0.032).exp();
            let k_hz = root_kick_hz + 68.0 * pitch_env;
            kick_phase = (kick_phase + k_hz * inv_sr).fract();
            let body = (TAU * kick_phase).sin() * 0.84 + (TAU * kick_phase * 2.0).sin() * 0.16 * pitch_env;
            kick_out = (body * 1.25).tanh() * env * 0.92;
        }

        // --- Render Backbeat Snare/Rim (warm body + de-clicked warm-filtered source-DNA texture) ---
        let mut snare_out = 0.0f32;
        if snare_age < 0.28 {
            snare_age += inv_sr;
            let atk_t = brush_softness.clamp(0.008, 0.016);
            let atk = if snare_age < atk_t {
                0.5 - 0.5 * (PI * (snare_age / atk_t)).cos()
            } else {
                1.0
            };
            let body_env = atk * (-snare_age / 0.068).exp();
            let brush_env = atk * (-snare_age / 0.095).exp();
            let s_hz = snare_tone_hz * (0.72 + 0.28 * (-snare_age / 0.025).exp());
            snare_phase = (snare_phase + s_hz * inv_sr).fract();
            let body = (TAU * snare_phase).sin() * body_env * 0.42;

            // Source percussive DNA woven gently into the snare brush (filtered smooth 260 Hz..3.05 kHz!)
            let src_m = 0.5
                * (sample_hermite(&src.left, snare_src_pos)
                    + sample_hermite(&src.right, snare_src_pos));
            snare_src_pos += if snare_rev { -src_rate_base } else { src_rate_base };
            let raw_tex = src_m * 0.62 + white * 0.38;
            sn_hp_out = sn_hp_a * (sn_hp_out + raw_tex - sn_hp_prev);
            sn_hp_prev = raw_tex;
            sn_lp1 += sn_lp_a * (sn_hp_out - sn_lp1);
            sn_lp2 += sn_lp_a * (sn_lp1 - sn_lp2);
            let brush = sn_lp2 * brush_env * 0.62;

            snare_out = ((body + brush) * 1.15).tanh() * snare_vel * 0.72;
        }

        // --- Render Silky Swung Hi-Hat / Brushed Shaker Air (soft 12 ms brush -> ZERO harsh tick!) ---
        let mut hat_l = 0.0f32;
        let mut hat_r = 0.0f32;
        if hat_age < 0.14 {
            hat_age += inv_sr;
            let atk_t = (brush_softness * 0.9).clamp(0.009, 0.018);
            let atk = if hat_age < atk_t {
                0.5 - 0.5 * (PI * (hat_age / atk_t)).cos()
            } else {
                1.0
            };
            let h_env = atk * (-hat_age / 0.036).exp() * hat_vel;
            let src_h = 0.5
                * (sample_hermite(&src.left, hat_src_pos) + sample_hermite(&src.right, hat_src_pos));
            hat_src_pos += src_rate_base;
            let tex = white * 0.65 + src_h * 0.35;
            hat_hp_out = hat_hp_a * (hat_hp_out + tex - hat_hp_prev);
            hat_hp_prev = tex;
            hat_lp += hat_lp_a * (hat_hp_out - hat_lp);
            let h_sig = hat_lp * h_env * 0.30;
            let pa = (hat_pan + 1.0) * 0.25 * PI;
            hat_l = h_sig * pa.cos() * 1.2;
            hat_r = h_sig * pa.sin() * 1.2;
        }

        // Center kick & snare for tight mono cohesion; softly widen brushed shaker air
        left[i] = kick_out + snare_out + hat_l;
        right[i] = kick_out + snare_out + hat_r;
    }

    StereoBuffer::from_channels(sample_rate, left, right)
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

    let grain_len = ((grain_ms.clamp(85.0, 320.0) * 0.001 * sample_rate as f32) as usize)
        .clamp(512, target_frames.max(512));
    let density = density_hz.clamp(4.0, 34.0);
    let hop = ((sample_rate as f32 / density) as usize).max(128);
    let overlap = (grain_len as f32 / hop as f32).max(1.0);
    let norm_gain = 1.0 / overlap.sqrt();

    let scale = scale_mode.intervals(&track.meta.dominant_scale, track.meta.key_root);
    let mut allowed_ratios = vec![0.5f32, 1.0, 1.5, 2.0];
    if harmonic_snap && !scale.is_empty() {
        allowed_ratios.clear();
        let root = track.meta.key_root as i32;
        for &pc in &scale {
            let diff = ((pc as i32 - root).rem_euclid(12)) as f32;
            if [0.0, 3.0, 4.0, 5.0, 7.0].contains(&diff) {
                allowed_ratios.push(2.0f32.powf((diff - 12.0) / 12.0));
                allowed_ratios.push(2.0f32.powf(diff / 12.0));
            }
        }
        if allowed_ratios.is_empty() {
            allowed_ratios.push(1.0);
        }
    }

    let base_ratio = 2.0f32.powf(pitch_semitones.clamp(-12.0, 12.0) / 12.0);
    let src_len = src.len() as f32;
    let start_cursor = rng.f32() * src_len;

    let win: Vec<f32> = (0..grain_len)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / grain_len as f32).cos())
        .collect();

    let mut out_pos = 0usize;
    while out_pos < target_frames {
        let progress = out_pos as f32 / target_frames.max(1) as f32;
        let jitter = (rng.f32() * 2.0 - 1.0) * scatter.clamp(0.0, 0.85) * src_len * 0.35;
        let read_start = (start_cursor + progress * src_len * drift_speed.clamp(0.05, 1.3) + jitter)
            .rem_euclid(src_len);

        let rev = rng.chance(reverse_chance.clamp(0.0, 0.45));
        let extra_ratio = if harmonic_snap && rng.chance(0.42) {
            *rng.choose(&allowed_ratios).unwrap_or(&1.0)
        } else {
            1.0
        };
        let step = (base_ratio * extra_ratio).clamp(0.45, 2.1) * if rev { -1.0 } else { 1.0 };

        let pan = ((rng.f32() * 2.0 - 1.0) * stereo_spread.clamp(0.0, 0.9)).clamp(-0.9, 0.9);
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

        let hop_jitter = ((rng.f32() * 0.30 + 0.85) * hop as f32) as usize;
        out_pos += hop_jitter.max(96);
    }

    // Silky velvet 3.6 kHz low-pass + soft warmth so overlapping grains never pop or grit!
    let sr = sample_rate as f32;
    let lp_a = 1.0 - (-TAU * 3600.0_f32.min(sr * 0.40) / sr).exp();
    let mut lp_l = 0.0f32;
    let mut lp_r = 0.0f32;
    for i in 0..target_frames {
        lp_l += lp_a * (left[i].tanh() - lp_l);
        lp_r += lp_a * (right[i].tanh() - lp_r);
        left[i] = lp_l;
        right[i] = lp_r;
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

    let stretch_c = stretch.clamp(1.3, 9.0);
    let phase_rand = phase_randomness.clamp(0.2, 1.0);
    let shimmer = shimmer_octave_mix.clamp(0.0, 0.48);
    let smear = bin_smear.min(3);
    let bins = fft_size / 2 + 1;
    let inv_n = 1.0 / fft_size as f32;
    let bin_hz = sample_rate as f32 / fft_size as f32;

    // Smooth anti-boom low-end cleanup curve (gently rolls off < 175 Hz so ambient stretches never boom!)
    let anti_boom: Vec<f32> = (0..bins)
        .map(|k| {
            let hz = k as f32 * bin_hz;
            if hz < 185.0 {
                (hz / 185.0).powi(2)
            } else {
                1.0
            }
        })
        .collect();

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
            let ab = anti_boom[k];
            mag_l[k] = (work_l[k].re * work_l[k].re + work_l[k].im * work_l[k].im).sqrt() * ab;
            mag_r[k] = (work_r[k].re * work_r[k].re + work_r[k].im * work_r[k].im).sqrt() * ab;
        }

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

        if shimmer > 0.01 {
            let max_k = bins / 2;
            for k in (1..max_k).rev() {
                let roll = 1.0 - (k as f32 / max_k as f32) * 0.65;
                mag_l[k * 2] += mag_l[k] * shimmer * roll;
                mag_r[k * 2] += mag_r[k] * shimmer * roll;
            }
        }

        work_l[0] = Complex::new(0.0, 0.0);
        work_r[0] = Complex::new(0.0, 0.0);
        work_l[bins - 1] = Complex::new(0.0, 0.0);
        work_r[bins - 1] = Complex::new(0.0, 0.0);

        for k in 1..bins - 1 {
            let orig_pl = work_l[k].im.atan2(work_l[k].re);
            let orig_pr = work_r[k].im.atan2(work_r[k].re);
            let rp_l = rng.f32() * TAU;
            let freq = k as f32 * bin_hz;
            let rp_r = if freq < 220.0 {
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

/// Chord-tracking modal resonator (warm rhodes/marimba/harp resonances following Arrangement chords!).
#[allow(clippy::too_many_arguments)]
fn render_modal_resonator(
    src: &StereoBuffer,
    track: &SourceTrack,
    scale_mode: ScaleMode,
    arrangement: &Arrangement,
    target_frames: usize,
    sample_rate: u32,
    beat_samples: f32,
    num_modes: usize,
    base_octave: i8,
    decay_secs: f32,
    brightness: f32,
    strike_drive: f32,
    detune_cents: f32,
    dry_exciter_mix: f32,
    global_transpose_st: f32,
) -> StereoBuffer {
    let rel_scale = scale_mode.relative_intervals(&track.meta.dominant_scale, track.meta.key_root);
    let modes_count = num_modes.clamp(4, 10);
    let oct_base = (base_octave.clamp(0, 1) as i32 + 4) * 12 + (track.meta.key_root as i32); // MIDI ~48..72

    struct Mode {
        r: f32,
        w_l: f32,
        w_r: f32,
        target_w_l: f32,
        target_w_r: f32,
        z_re_l: f32,
        z_im_l: f32,
        z_re_r: f32,
        z_im_r: f32,
        gain: f32,
    }

    let sr = sample_rate as f32;
    let base_decay = decay_secs.clamp(0.14, 1.85);
    let bright = brightness.clamp(0.20, 0.85);
    let detune_ratio = 2.0f32.powf(detune_cents.clamp(1.0, 16.0) / 1200.0);
    let chord_frames = ((beat_samples * arrangement.beats_per_chord.clamp(2.0, 8.0)).round() as usize).max(1024);

    // Chord tone degree offsets (root, 3rd, 5th, 7th, 9th, octaves)
    let mode_degrees = [0i32, 2, 4, 6, 7, 9, 11, 14, 16, 18];
    let compute_mode_hz = |chord_deg: i32, m: usize| -> f32 {
        let deg = chord_deg + mode_degrees[m % mode_degrees.len()];
        let semi = Arrangement::degree_to_semitones(&rel_scale, deg);
        let mut midi = (oct_base + semi) as f32 + global_transpose_st;
        while midi < 53.0 {
            midi += 12.0;
        }
        while midi > 86.0 {
            midi -= 12.0;
        }
        midi_to_hz(midi).clamp(175.0, sr * 0.34)
    };

    let init_chord = arrangement.chord_degree_at(0) as i32;
    let mut modes = Vec::with_capacity(modes_count);
    for m in 0..modes_count {
        let freq = compute_mode_hz(init_chord, m);
        let mode_decay = (base_decay / (1.0 + 0.32 * m as f32)).max(0.06);
        let r = (-1.0 / (mode_decay * sr)).exp().min(0.9994);
        let w_l = TAU * freq / sr;
        let w_r = TAU * (freq * detune_ratio).min(sr * 0.40) / sr;
        let tilt = (1.0 / (1.0 + m as f32 * (1.28 - bright))).max(0.08);
        let gain = (1.0 - r) * 4.4 * tilt;

        modes.push(Mode {
            r,
            w_l,
            w_r,
            target_w_l: w_l,
            target_w_r: w_r,
            z_re_l: 0.0,
            z_im_l: 0.0,
            z_re_r: 0.0,
            z_im_r: 0.0,
            gain,
        });
    }

    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];
    let drive = strike_drive.clamp(0.6, 1.9);
    // Cap dry exciter leak tightly to <= 2.5% so raw percussive pops never bleed past the resonator!
    let dry = dry_exciter_mix.clamp(0.0, 0.025);
    let src_len = src.len().max(1);
    let wrap_fade = ((0.035 * sr) as usize).min(src_len / 6).max(16);
    let exc_lp_a = 1.0 - (-TAU * 2900.0_f32.min(sr * 0.38) / sr).exp();
    let mut exc_l = 0.0f32;
    let mut exc_r = 0.0f32;
    let inv_modes = 1.0 / (modes_count as f32).sqrt();
    let glide = (-1.0 / (0.045 * sr)).exp();
    let mut last_bar = 0usize;

    for i in 0..target_frames {
        let bar = i / chord_frames;
        if bar != last_bar {
            last_bar = bar;
            let chord_deg = arrangement.chord_degree_at(bar) as i32;
            for (m, md) in modes.iter_mut().enumerate() {
                let freq = compute_mode_hz(chord_deg, m);
                md.target_w_l = TAU * freq / sr;
                md.target_w_r = TAU * (freq * detune_ratio).min(sr * 0.40) / sr;
            }
        }

        let si = i % src_len;
        let wrap_g = if si < wrap_fade {
            0.5 - 0.5 * (PI * si as f32 / wrap_fade as f32).cos()
        } else if si + wrap_fade > src_len {
            let rem = src_len - si;
            0.5 - 0.5 * (PI * rem as f32 / wrap_fade as f32).cos()
        } else {
            1.0
        };
        exc_l += exc_lp_a * (src.left[si] * wrap_g - exc_l);
        exc_r += exc_lp_a * (src.right[si] * wrap_g - exc_r);
        let xl = (exc_l * drive).tanh();
        let xr = (exc_r * drive).tanh();

        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for md in &mut modes {
            md.w_l = glide * md.w_l + (1.0 - glide) * md.target_w_l;
            md.w_r = glide * md.w_r + (1.0 - glide) * md.target_w_r;
            let c_re_l = md.r * md.w_l.cos();
            let c_im_l = md.r * md.w_l.sin();
            let c_re_r = md.r * md.w_r.cos();
            let c_im_r = md.r * md.w_r.sin();

            let n_re_l = c_re_l * md.z_re_l - c_im_l * md.z_im_l + xl * md.gain;
            let n_im_l = c_re_l * md.z_im_l + c_im_l * md.z_re_l;
            md.z_re_l = n_re_l;
            md.z_im_l = n_im_l;

            let n_re_r = c_re_r * md.z_re_r - c_im_r * md.z_im_r + xr * md.gain;
            let n_im_r = c_re_r * md.z_im_r + c_im_r * md.z_re_r;
            md.z_re_r = n_re_r;
            md.z_im_r = n_im_r;

            acc_l += n_re_l;
            acc_r += n_re_r;
        }
        left[i] = (acc_l * inv_modes).tanh() * 0.82 + exc_l * dry;
        right[i] = (acc_r * inv_modes).tanh() * 0.82 + exc_r * dry;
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

    let mut edges = Vec::with_capacity(bands + 1);
    let f_min = 140.0f32; // start vocoder cleanly above mud zone!
    let f_max = (sample_rate as f32 * 0.42).max(2000.0);
    for b in 0..=bands {
        let frac = b as f32 / bands as f32;
        let hz = f_min * (f_max / f_min).powf(frac);
        let bin = ((hz * fft_size as f32 / sample_rate as f32).round() as usize).clamp(1, bins - 1);
        edges.push(bin);
    }
    edges[0] = edges[0].max(3);
    edges[bands] = bins;

    let frame_dt = hop as f32 / sample_rate as f32;
    let smooth_sec = (env_smooth_ms.clamp(8.0, 160.0) * 0.001).max(frame_dt);
    let alpha = (-frame_dt / smooth_sec).exp().clamp(0.0, 0.95);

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

        // Gently attenuate sub/mud bins below f_min so vocoded layers stay crystal clear.
        for k in 0..edges[0].min(bins) {
            car_l[k] *= 0.15;
            car_r[k] *= 0.15;
            if k > 0 && k < bins - 1 {
                car_l[fft_size - k] = car_l[k].conj();
                car_r[fft_size - k] = car_r[k].conj();
            }
        }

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
            let gain = (band_env[b] / (c_avg + 0.02)).clamp(0.0, 4.0);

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
    arrangement: &Arrangement,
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
    let rel_scale = scale_mode.relative_intervals(&track.meta.dominant_scale, track.meta.key_root);
    let oct_midi = (octave.clamp(1, 2) as i32 + 1) * 12 + (track.meta.key_root as i32);

    let prog_len = arrangement.chord_progression.len().max(1);
    let notes_hz: Vec<f32> = (0..prog_len)
        .map(|i| {
            let deg = arrangement.chord_degree_at(i) as i32;
            let semi = Arrangement::degree_to_semitones(&rel_scale, deg);
            let mut midi = (oct_midi + semi) as f32 + global_transpose_st;
            while midi < 30.0 {
                midi += 12.0;
            }
            while midi > 46.0 {
                midi -= 12.0;
            }
            midi_to_hz(midi)
        })
        .collect();

    let sr = sample_rate as f32;
    let bar_samples = (beat_samples * arrangement.beats_per_chord.clamp(2.0, 8.0)).max(1024.0);
    let glide_coeff = (-1.0 / ((glide_ms.clamp(6.0, 180.0) * 0.001) * sr)).exp();
    let atk = (-1.0 / (0.008 * sr)).exp();
    let rel = (-1.0 / ((if follow_transients { 0.11 } else { 0.24 }) * sr)).exp();
    let fc = cutoff_hz.clamp(85.0, 320.0);
    let lp_a = 1.0 - (-TAU * fc / sr).exp();

    let mut left = vec![0.0f32; target_frames];
    let mut right = vec![0.0f32; target_frames];

    let mut cur_hz = notes_hz[0];
    let mut phase1 = 0.0f32;
    let mut phase5 = 0.0f32;
    let mut env = 0.0f32;
    let mut slow_env = 0.05f32;
    let slow_a = (-1.0 / (0.35 * sr)).exp();
    let mut lp1 = 0.0f32;
    let mut lp2 = 0.0f32;
    let drv = drive.clamp(0.9, 2.2);
    let fifth = fifth_mix.clamp(0.0, 0.40);

    for i in 0..target_frames {
        let si = i % src.len();
        let x = 0.5 * (src.left[si].abs() + src.right[si].abs());
        env = if x > env {
            atk * env + (1.0 - atk) * x
        } else {
            rel * env + (1.0 - rel) * x
        };
        slow_env = slow_a * slow_env + (1.0 - slow_a) * x;

        let bar = ((i as f32 / bar_samples).floor() as usize) % notes_hz.len();
        cur_hz = glide_coeff * cur_hz + (1.0 - glide_coeff) * notes_hz[bar];

        phase1 = (phase1 + cur_hz / sr).fract();
        phase5 = (phase5 + (cur_hz * 1.4983) / sr).fract();

        let osc = (TAU * phase1).sin() * 0.78
            + (2.0 * phase1 - 1.0) * 0.16
            + (TAU * phase5).sin() * fifth;
        let shaped = (osc * drv).tanh() / drv.tanh().max(0.5);

        lp1 += lp_a * (shaped - lp1);
        lp2 += lp_a * (lp1 - lp2);

        // Sculpted dynamic envelope relative to moving average prevents monotonous continuous boom!
        let dyn_gate = (env / (slow_env * 1.35 + 0.02)).clamp(0.0, 1.0);
        let s = lp2 * dyn_gate * 0.85;
        left[i] = s;
        right[i] = s;
    }

    StereoBuffer::from_channels(sample_rate, left, right)
}
