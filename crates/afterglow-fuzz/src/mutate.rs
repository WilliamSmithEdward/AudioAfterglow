use afterglow_core::{
    DeterministicRng, EffectNode, FilterMode, GeneratorNode, Genome, MacroCurve, MacroPlugin,
    ScaleMode, StemKind, TasteProfile, VoiceSpec,
};

const TEMPO_MULTS: &[f32] = &[0.5, 0.75, 0.875, 1.0, 1.0, 1.125, 1.25, 1.5];
const TRANSPOSE_STEPS: &[f32] = &[-7.0, -5.0, -3.0, -2.0, 0.0, 0.0, 0.0, 2.0, 3.0, 5.0, 7.0];
const SCALE_MODES: &[ScaleMode] = &[
    ScaleMode::SourceDetected,
    ScaleMode::SourceDetected,
    ScaleMode::MinorPentatonic,
    ScaleMode::Dorian,
    ScaleMode::NaturalMinor,
    ScaleMode::Major,
    ScaleMode::Lydian,
    ScaleMode::FifthsAndOctaves,
];

/// Generate an exploratory multi-voice musical Genome, optionally seeding from TOML MacroPlugins.
pub fn random_genome(
    master_seed: u64,
    generation: u32,
    cand_idx: u64,
    num_sources: usize,
    fingerprints: &[String],
    plugins: &[MacroPlugin],
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) -> Genome {
    let n_src = num_sources.max(1);

    // 32% chance to spawn from a declarative MacroPlugin template (when available) + jitter!
    if !plugins.is_empty() && rng.chance(0.32) {
        let total_w: f32 = plugins.iter().map(|p| p.spawn_weight.max(0.05)).sum();
        let mut pick = rng.f32() * total_w;
        let mut chosen = &plugins[0];
        for p in plugins {
            pick -= p.spawn_weight.max(0.05);
            if pick <= 0.0 {
                chosen = p;
                break;
            }
        }
        let tempo_mult = if !chosen.tempo_mult_choices.is_empty() {
            *rng.choose(&chosen.tempo_mult_choices).unwrap_or(&1.0)
        } else {
            *rng.choose(TEMPO_MULTS).unwrap_or(&1.0)
        };
        let scale_mode = chosen
            .preferred_scale
            .unwrap_or_else(|| *rng.choose(SCALE_MODES).unwrap_or(&ScaleMode::SourceDetected));
        let mut voices = chosen.voices.clone();
        for v in &mut voices {
            v.source_id %= n_src;
        }
        let mut g = Genome {
            schema_version: 1,
            id: String::new(),
            master_seed: rng.next_u64(),
            generation,
            mutation_count: 1,
            parent_ids: vec![format!("plugin:{}", chosen.name)],
            source_fingerprints: fingerprints.to_vec(),
            global_locked: false,
            tempo_mult,
            pitch_transpose_semitones: *rng.choose(TRANSPOSE_STEPS).unwrap_or(&0.0),
            scale_mode,
            voices,
            master_chain: chosen.master_chain.clone(),
            plugins_used: vec![chosen.name.clone()],
        };
        // Immediately personalize parameters slightly so repeated spawns explore distinct basins.
        g = mutate_genome(&g, generation, cand_idx, n_src, plugins, 0.35, taste, rng);
        g.master_seed = DeterministicRng::from_seed(master_seed, "genome_seed", &[generation as u64, cand_idx]).next_u64();
        g.assign_deterministic_id();
        return g;
    }

    let tempo_mult = *rng.choose(TEMPO_MULTS).unwrap_or(&1.0);
    let pitch_transpose_semitones = *rng.choose(TRANSPOSE_STEPS).unwrap_or(&0.0);
    let scale_mode = *rng.choose(SCALE_MODES).unwrap_or(&ScaleMode::SourceDetected);

    // Choose 2 to 4 complementary musical voices (e.g. rhythm + harmonic texture + resonator/sub).
    let num_voices = rng.range_usize(2, 5);
    let mut voices = Vec::with_capacity(num_voices);
    for v_idx in 0..num_voices {
        let mut v = random_voice(v_idx, n_src, taste, rng);
        // Optional cross-voice sidechain pumping from voice 0 to later pad/texture voices!
        if v_idx > 0 && rng.chance(0.30) {
            v.sidechain_from = Some(0);
            v.sidechain_depth = rng.range_f32(0.22, 0.65);
        }
        voices.push(v);
    }

    // 1 to 2 tasteful master glue effects.
    let mut master_chain = Vec::new();
    if rng.chance(0.75) {
        master_chain.push(EffectNode::TapeWarmth {
            drive: rng.range_f32(1.05, 1.85),
            wow_hz: rng.range_f32(0.18, 0.75),
            wow_depth_ms: rng.range_f32(0.15, 1.2),
            flutter_hz: rng.range_f32(4.0, 9.5),
            flutter_depth_ms: rng.range_f32(0.05, 0.35),
            hf_rolloff_hz: rng.range_f32(6500.0, 14500.0),
            asymmetry: rng.range_f32(-0.08, 0.10),
            locked: false,
        });
    }
    if rng.chance(0.60) {
        master_chain.push(EffectNode::StereoSculpt {
            width: rng.range_f32(0.85, 1.45),
            pan: 0.0,
            haas_ms: rng.range_f32(-3.0, 3.0),
            mono_bass_hz: rng.range_f32(100.0, 180.0),
            locked: false,
        });
    }
    if rng.chance(0.45) {
        master_chain.push(EffectNode::FdnReverb {
            room_size: rng.range_f32(0.65, 1.55),
            decay: rng.range_f32(0.32, 0.68),
            damping_hz: rng.range_f32(2800.0, 7500.0),
            shimmer_mix: rng.range_f32(0.0, 0.18),
            modulation: rng.range_f32(0.15, 0.65),
            mix: rng.range_f32(0.12, 0.38),
            locked: false,
        });
    }

    let mut g = Genome {
        schema_version: 1,
        id: String::new(),
        master_seed: DeterministicRng::from_seed(master_seed, "genome_seed", &[generation as u64, cand_idx]).next_u64(),
        generation,
        mutation_count: 0,
        parent_ids: Vec::new(),
        source_fingerprints: fingerprints.to_vec(),
        global_locked: false,
        tempo_mult,
        pitch_transpose_semitones,
        scale_mode,
        voices,
        master_chain,
        plugins_used: Vec::new(),
    };
    g.assign_deterministic_id();
    g
}

fn random_voice(
    v_idx: usize,
    num_sources: usize,
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) -> VoiceSpec {
    let source_id = rng.range_usize(0, num_sources.max(1));
    let generator = random_generator(v_idx, num_sources, taste, rng);
    let stem = match generator {
        GeneratorNode::BeatSlicer { .. } | GeneratorNode::ModalResonator { .. } => {
            *rng.choose(&[StemKind::Percussive, StemKind::Full, StemKind::Harmonic])
                .unwrap_or(&StemKind::Percussive)
        }
        GeneratorNode::SpectralStretch { .. } | GeneratorNode::GranularCloud { .. } => {
            *rng.choose(&[StemKind::Harmonic, StemKind::Harmonic, StemKind::Full])
                .unwrap_or(&StemKind::Harmonic)
        }
        GeneratorNode::SubHarmonicPulse { .. } => StemKind::Full,
        _ => *rng
            .choose(&[StemKind::Full, StemKind::Harmonic, StemKind::Percussive])
            .unwrap_or(&StemKind::Full),
    };

    let fx_count = rng.range_usize(1, 4);
    let mut chain = Vec::with_capacity(fx_count);
    for _ in 0..fx_count {
        chain.push(random_effect(taste, rng));
    }

    let macro_curve = random_macro_curve(rng);
    let pan = if matches!(generator, GeneratorNode::SubHarmonicPulse { .. }) {
        0.0
    } else {
        rng.range_f32(-0.55, 0.55)
    };

    VoiceSpec {
        name: format!("voice_{v_idx}"),
        locked: false,
        source_id,
        stem,
        generator,
        chain,
        gain_db: rng.range_f32(-7.0, 1.5),
        pan,
        sidechain_from: None,
        sidechain_depth: 0.0,
        macro_curve,
    }
}

fn weighted_pick_idx(weights: &[f32], rng: &mut DeterministicRng) -> usize {
    let sum: f32 = weights.iter().map(|&w| w.max(0.05)).sum();
    let mut t = rng.f32() * sum;
    for (i, &w) in weights.iter().enumerate() {
        t -= w.max(0.05);
        if t <= 0.0 {
            return i;
        }
    }
    weights.len().saturating_sub(1)
}

fn random_generator(
    v_idx: usize,
    num_sources: usize,
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) -> GeneratorNode {
    // Encourage diverse roles across voice slots while biasing by learned taste!
    let base_names = [
        "direct_varispeed",
        "beat_slicer",
        "granular_cloud",
        "spectral_stretch",
        "modal_resonator",
        "spectral_vocoder",
        "sub_harmonic_pulse",
    ];
    let mut weights = [0.7f32, 1.4, 1.35, 1.25, 1.25, 1.05, 0.9];
    if v_idx == 0 {
        weights[1] *= 1.4; // Anchor groove/rhythm often in slot 0
        weights[2] *= 1.1;
    } else if v_idx == 1 {
        weights[3] *= 1.3; // Lush harmonic cloud/stretch in slot 1
        weights[4] *= 1.3;
    }
    for (i, name) in base_names.iter().enumerate() {
        if let Some(&bias) = taste.operator_biases.get(*name) {
            weights[i] *= bias;
        }
    }

    match weighted_pick_idx(&weights, rng) {
        0 => {
            let rates = [0.5f32, 0.6667, 0.75, 0.8909, 1.0, 1.1225, 1.3348, 1.5];
            GeneratorNode::DirectVarispeed {
                rate: *rng.choose(&rates).unwrap_or(&0.75),
                offset_beats: rng.range_usize(0, 16) as f32 * 0.5,
                reverse: rng.chance(0.32),
            }
        }
        1 => {
            let steps = *rng.choose(&[8usize, 12, 16, 16, 24]).unwrap_or(&16);
            let subdiv = *rng.choose(&[0.25f32, 0.5, 0.5, 0.75, 1.0]).unwrap_or(&0.5);
            let pulses = rng.range_usize((steps * 3 / 8).max(3), steps + 1);
            GeneratorNode::BeatSlicer {
                steps,
                subdivision_beats: subdiv,
                euclidean_pulses: pulses,
                pattern_seed: rng.next_u64(),
                reverse_chance: rng.range_f32(0.0, 0.45),
                pitch_jitter_semitones: *rng.choose(&[0.0f32, 5.0, 7.0, 12.0]).unwrap_or(&7.0),
                slice_fade_ms: rng.range_f32(4.0, 18.0),
                stutter_chance: rng.range_f32(0.0, 0.30),
            }
        }
        2 => GeneratorNode::GranularCloud {
            grain_ms: rng.range_f32(55.0, 240.0),
            density_hz: rng.range_f32(7.0, 28.0),
            scatter: rng.range_f32(0.15, 0.85),
            pitch_semitones: *rng.choose(&[-12.0f32, -5.0, 0.0, 0.0, 7.0, 12.0]).unwrap_or(&0.0),
            harmonic_snap: rng.chance(0.75),
            reverse_chance: rng.range_f32(0.05, 0.50),
            stereo_spread: rng.range_f32(0.3, 0.9),
            drift_speed: rng.range_f32(0.15, 1.0),
        },
        3 => GeneratorNode::SpectralStretch {
            stretch: rng.range_f32(1.8, 7.5),
            phase_randomness: rng.range_f32(0.45, 0.95),
            shimmer_octave_mix: rng.range_f32(0.0, 0.40),
            bin_smear: rng.range_usize(0, 4),
            offset_ratio: rng.range_f32(0.0, 0.75),
        },
        4 => GeneratorNode::ModalResonator {
            num_modes: rng.range_usize(5, 11),
            base_octave: *rng.choose(&[-1i8, 0, 0, 1]).unwrap_or(&0),
            decay_secs: rng.range_f32(0.28, 1.8),
            brightness: rng.range_f32(0.3, 0.9),
            strike_drive: rng.range_f32(1.0, 2.8),
            detune_cents: rng.range_f32(2.0, 15.0),
            dry_exciter_mix: rng.range_f32(0.0, 0.25),
        },
        5 => {
            let carrier_rates = [0.5f32, 0.75, 1.0, 1.25, 1.5];
            GeneratorNode::SpectralVocoder {
                carrier_source_id: rng.range_usize(0, num_sources.max(1)),
                carrier_stem: *rng
                    .choose(&[StemKind::Harmonic, StemKind::Full])
                    .unwrap_or(&StemKind::Harmonic),
                carrier_offset_beats: rng.range_usize(1, 16) as f32 * 0.5,
                carrier_rate: *rng.choose(&carrier_rates).unwrap_or(&0.75),
                bands: *rng.choose(&[12usize, 16, 20, 24]).unwrap_or(&16),
                env_smooth_ms: rng.range_f32(18.0, 110.0),
            }
        }
        _ => GeneratorNode::SubHarmonicPulse {
            octave: *rng.choose(&[1i8, 2, 2]).unwrap_or(&2),
            follow_transients: rng.chance(0.6),
            drive: rng.range_f32(1.0, 2.4),
            cutoff_hz: rng.range_f32(90.0, 260.0),
            glide_ms: rng.range_f32(18.0, 120.0),
            fifth_mix: rng.range_f32(0.0, 0.35),
        },
    }
}

fn random_effect(taste: &TasteProfile, rng: &mut DeterministicRng) -> EffectNode {
    let names = [
        "svf_filter",
        "tape_warmth",
        "tuned_comb",
        "tempo_delay",
        "fdn_reverb",
        "chorus_phaser",
        "lofi_decimate",
        "spectral_tilt_shift",
        "stereo_sculpt",
        "dynamic_pump",
        "iterative_drift",
    ];
    let mut weights = [1.3f32, 1.35, 0.9, 1.25, 1.25, 1.0, 0.75, 1.0, 0.9, 1.0, 1.05];
    for (i, name) in names.iter().enumerate() {
        if let Some(&b) = taste.operator_biases.get(*name) {
            weights[i] *= b;
        }
    }

    match weighted_pick_idx(&weights, rng) {
        0 => EffectNode::SvfFilter {
            mode: *rng
                .choose(&[
                    FilterMode::LowPass,
                    FilterMode::LowPass,
                    FilterMode::BandPass,
                    FilterMode::HighPass,
                    FilterMode::Notch,
                ])
                .unwrap_or(&FilterMode::LowPass),
            cutoff_hz: rng.log_range_f32(240.0, 5200.0),
            resonance: rng.range_f32(0.10, 0.62),
            lfo_rate_beats: *rng.choose(&[0.5f32, 1.0, 2.0, 4.0, 8.0]).unwrap_or(&4.0),
            lfo_depth: rng.range_f32(0.15, 1.0),
            env_follow: rng.range_f32(-0.3, 0.8),
            locked: false,
        },
        1 => EffectNode::TapeWarmth {
            drive: rng.range_f32(1.15, 2.8),
            wow_hz: rng.range_f32(0.2, 1.4),
            wow_depth_ms: rng.range_f32(0.25, 2.8),
            flutter_hz: rng.range_f32(4.5, 14.0),
            flutter_depth_ms: rng.range_f32(0.08, 0.8),
            hf_rolloff_hz: rng.log_range_f32(3200.0, 12000.0),
            asymmetry: rng.range_f32(-0.14, 0.14),
            locked: false,
        },
        2 => EffectNode::TunedComb {
            pitch_offset_semitones: *rng.choose(&[-12.0f32, -5.0, 0.0, 7.0, 12.0]).unwrap_or(&0.0),
            feedback: rng.range_f32(0.32, 0.72),
            damping_hz: rng.log_range_f32(1200.0, 5500.0),
            mix: rng.range_f32(0.18, 0.55),
            locked: false,
        },
        3 => {
            let beats = [0.25f32, 0.375, 0.5, 0.75, 1.0, 1.5];
            EffectNode::TempoDelay {
                delay_beats_l: *rng.choose(&beats).unwrap_or(&0.5),
                delay_beats_r: *rng.choose(&beats).unwrap_or(&0.75),
                feedback: rng.range_f32(0.22, 0.66),
                damping_hz: rng.log_range_f32(1400.0, 6200.0),
                ping_pong: rng.chance(0.6),
                mix: rng.range_f32(0.18, 0.52),
                locked: false,
            }
        }
        4 => EffectNode::FdnReverb {
            room_size: rng.range_f32(0.65, 1.85),
            decay: rng.range_f32(0.38, 0.82),
            damping_hz: rng.log_range_f32(1800.0, 7500.0),
            shimmer_mix: rng.range_f32(0.0, 0.28),
            modulation: rng.range_f32(0.2, 0.85),
            mix: rng.range_f32(0.20, 0.62),
            locked: false,
        },
        5 => EffectNode::ChorusPhaser {
            rate_hz: rng.range_f32(0.15, 2.2),
            depth_ms: rng.range_f32(1.5, 6.5),
            feedback: rng.range_f32(-0.35, 0.42),
            mix: rng.range_f32(0.22, 0.58),
            locked: false,
        },
        6 => EffectNode::LoFiDecimate {
            sample_rate_div: rng.range_f32(1.5, 6.5),
            bit_depth: rng.range_f32(7.0, 12.5),
            post_lpf_hz: rng.log_range_f32(2200.0, 7800.0),
            mix: rng.range_f32(0.18, 0.65),
            locked: false,
        },
        7 => EffectNode::SpectralTiltShift {
            shift_bins: rng.range_usize(0, 11) as i32 - 5,
            tilt_db: rng.range_f32(-5.5, 3.0),
            smear: rng.range_f32(0.15, 0.78),
            gate_floor: rng.range_f32(0.0, 0.12),
            mix: rng.range_f32(0.22, 0.68),
            locked: false,
        },
        8 => EffectNode::StereoSculpt {
            width: rng.range_f32(0.55, 1.65),
            pan: rng.range_f32(-0.35, 0.35),
            haas_ms: rng.range_f32(-8.0, 8.0),
            mono_bass_hz: rng.range_f32(90.0, 200.0),
            locked: false,
        },
        9 => EffectNode::DynamicPump {
            rate_beats: *rng.choose(&[0.5f32, 1.0, 1.0, 2.0]).unwrap_or(&1.0),
            depth: rng.range_f32(0.22, 0.72),
            shape: rng.range_f32(0.65, 2.2),
            swing: rng.range_f32(-0.10, 0.12),
            locked: false,
        },
        _ => EffectNode::IterativeDrift {
            iterations: rng.range_usize(2, 5) as u8,
            smear: rng.range_f32(0.2, 0.8),
            tape_drive: rng.range_f32(1.15, 2.1),
            pitch_drift_cents: rng.range_f32(-14.0, 14.0),
            dna_reinject: rng.range_f32(0.12, 0.36),
            locked: false,
        },
    }
}

fn random_macro_curve(rng: &mut DeterministicRng) -> MacroCurve {
    match rng.range_usize(0, 5) {
        0 => MacroCurve::Steady,
        1 => MacroCurve::SlowBreathe {
            cycles: rng.range_f32(0.5, 2.5),
            depth: rng.range_f32(0.18, 0.58),
            phase: rng.f32(),
        },
        2 => MacroCurve::RiseIn {
            curve: rng.range_f32(0.7, 2.0),
        },
        3 => MacroCurve::DropAndReturn {
            dip_pos: rng.range_f32(0.3, 0.75),
            dip_depth: rng.range_f32(0.25, 0.65),
        },
        _ => MacroCurve::PhrasePulse {
            bars: *rng.choose(&[1.0f32, 2.0, 4.0]).unwrap_or(&2.0),
            depth: rng.range_f32(0.18, 0.52),
        },
    }
}

/// Mutate a parent Genome while strictly respecting all locked invariants.
#[allow(clippy::too_many_arguments)]
pub fn mutate_genome(
    parent: &Genome,
    generation: u32,
    cand_idx: u64,
    num_sources: usize,
    plugins: &[MacroPlugin],
    intensity: f32,
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) -> Genome {
    let mut g = parent.clone();
    g.generation = generation;
    g.parent_ids = vec![parent.id.clone()];
    g.master_seed = DeterministicRng::from_seed(
        parent.master_seed ^ 0x9E37_79B9_7F4A_7C15,
        "mutate_seed",
        &[generation as u64, cand_idx],
    )
    .next_u64();

    let s = intensity.clamp(0.10, 1.0);
    let num_ops = 1 + (rng.f32() * (2.0 + s * 4.0)) as usize;

    for _ in 0..num_ops {
        g.mutation_count += 1;
        let roll = rng.f32();

        if roll < 0.12 && !g.global_locked {
            // Mutate global tempo/pitch/scale invariants
            match rng.range_usize(0, 3) {
                0 => g.tempo_mult = *rng.choose(TEMPO_MULTS).unwrap_or(&g.tempo_mult),
                1 => {
                    g.pitch_transpose_semitones =
                        *rng.choose(TRANSPOSE_STEPS).unwrap_or(&g.pitch_transpose_semitones)
                }
                _ => g.scale_mode = *rng.choose(SCALE_MODES).unwrap_or(&g.scale_mode),
            }
        } else if roll < 0.62 {
            // Jitter parameters on an unlocked voice
            let unlocked: Vec<usize> = g
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.locked)
                .map(|(i, _)| i)
                .collect();
            if let Some(&vi) = rng.choose(&unlocked) {
                jitter_voice(&mut g.voices[vi], num_sources, s, rng);
            }
        } else if roll < 0.80 {
            // Structural effect chain mutation on an unlocked voice or master bus
            let unlocked: Vec<usize> = g
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.locked)
                .map(|(i, _)| i)
                .collect();
            if !unlocked.is_empty() && rng.chance(0.78) {
                let vi = *rng.choose(&unlocked).unwrap();
                mutate_effect_chain(&mut g.voices[vi].chain, 4, taste, rng);
            } else {
                mutate_effect_chain(&mut g.master_chain, 3, taste, rng);
            }
        } else if roll < 0.92 {
            // Swap generator or macro curve on an unlocked voice (or inject a plugin voice)
            let unlocked: Vec<usize> = g
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.locked)
                .map(|(i, _)| i)
                .collect();
            if let Some(&vi) = rng.choose(&unlocked) {
                if !plugins.is_empty() && rng.chance(0.25) {
                    if let Some(p) = rng.choose(plugins) {
                        if let Some(pv) = rng.choose(&p.voices) {
                            let mut nv = pv.clone();
                            nv.locked = false;
                            nv.source_id %= num_sources.max(1);
                            g.voices[vi] = nv;
                            if !g.plugins_used.contains(&p.name) {
                                g.plugins_used.push(p.name.clone());
                            }
                        }
                    }
                } else if rng.chance(0.65) {
                    g.voices[vi].generator = random_generator(vi, num_sources, taste, rng);
                } else {
                    g.voices[vi].macro_curve = random_macro_curve(rng);
                }
            }
        } else {
            // Add or prune a voice (staying within 2..=4 voices, never pruning locked voices!)
            if g.voices.len() < 4 && rng.chance(0.55) {
                let nv = random_voice(g.voices.len(), num_sources, taste, rng);
                g.voices.push(nv);
            } else if g.voices.len() > 2 {
                let unlocked: Vec<usize> = g
                    .voices
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| !v.locked)
                    .map(|(i, _)| i)
                    .collect();
                if let Some(&vi) = rng.choose(&unlocked) {
                    g.voices.remove(vi);
                    // Clean up any stale sidechain pointers.
                    let vlen = g.voices.len();
                    for v in &mut g.voices {
                        if let Some(sc) = v.sidechain_from {
                            if sc >= vlen {
                                v.sidechain_from = None;
                            }
                        }
                    }
                }
            }
        }
    }

    g.assign_deterministic_id();
    g
}

fn mutate_effect_chain(
    chain: &mut Vec<EffectNode>,
    max_len: usize,
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) {
    let action = rng.range_usize(0, 3);
    if action == 0 && chain.len() < max_len {
        let pos = rng.range_usize(0, chain.len() + 1);
        chain.insert(pos, random_effect(taste, rng));
    } else if action == 1 && !chain.is_empty() {
        let unlocked: Vec<usize> = chain
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.is_locked())
            .map(|(i, _)| i)
            .collect();
        if let Some(&idx) = rng.choose(&unlocked) {
            chain[idx] = random_effect(taste, rng);
        }
    } else if chain.len() > 1 {
        let unlocked: Vec<usize> = chain
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.is_locked())
            .map(|(i, _)| i)
            .collect();
        if let Some(&idx) = rng.choose(&unlocked) {
            chain.remove(idx);
        }
    }
}

fn jitter_f32(val: f32, lo: f32, hi: f32, scale: f32, rng: &mut DeterministicRng) -> f32 {
    let span = hi - lo;
    (val + rng.normal(0.0, span * 0.16 * scale)).clamp(lo, hi)
}

fn jitter_voice(v: &mut VoiceSpec, num_sources: usize, s: f32, rng: &mut DeterministicRng) {
    if rng.chance(0.45) {
        v.gain_db = jitter_f32(v.gain_db, -12.0, 3.0, s, rng);
    }
    if rng.chance(0.35) {
        v.pan = jitter_f32(v.pan, -0.75, 0.75, s, rng);
    }
    if rng.chance(0.20) {
        v.stem = *rng
            .choose(&[StemKind::Full, StemKind::Harmonic, StemKind::Percussive])
            .unwrap_or(&v.stem);
    }
    if num_sources > 1 && rng.chance(0.25) {
        v.source_id = rng.range_usize(0, num_sources);
    }
    if rng.chance(0.18) {
        if v.sidechain_from.is_some() && rng.chance(0.4) {
            v.sidechain_from = None;
        } else {
            v.sidechain_depth = jitter_f32(v.sidechain_depth, 0.15, 0.72, s, rng);
        }
    }

    match &mut v.generator {
        GeneratorNode::DirectVarispeed {
            rate,
            offset_beats,
            reverse,
        } => {
            if rng.chance(0.4) {
                let rates = [0.5f32, 0.6667, 0.75, 0.8909, 1.0, 1.1225, 1.3348, 1.5];
                *rate = *rng.choose(&rates).unwrap_or(rate);
            }
            *offset_beats = jitter_f32(*offset_beats, 0.0, 16.0, s, rng);
            if rng.chance(0.2) {
                *reverse = !*reverse;
            }
        }
        GeneratorNode::BeatSlicer {
            euclidean_pulses,
            steps,
            pattern_seed,
            reverse_chance,
            stutter_chance,
            slice_fade_ms,
            ..
        } => {
            if rng.chance(0.45) {
                *pattern_seed = rng.next_u64();
            }
            if rng.chance(0.4) {
                *euclidean_pulses = rng.range_usize((*steps / 3).max(2), *steps + 1);
            }
            *reverse_chance = jitter_f32(*reverse_chance, 0.0, 0.6, s, rng);
            *stutter_chance = jitter_f32(*stutter_chance, 0.0, 0.35, s, rng);
            *slice_fade_ms = jitter_f32(*slice_fade_ms, 3.0, 22.0, s, rng);
        }
        GeneratorNode::GranularCloud {
            grain_ms,
            density_hz,
            scatter,
            reverse_chance,
            stereo_spread,
            drift_speed,
            ..
        } => {
            *grain_ms = jitter_f32(*grain_ms, 45.0, 260.0, s, rng);
            *density_hz = jitter_f32(*density_hz, 6.0, 32.0, s, rng);
            *scatter = jitter_f32(*scatter, 0.05, 0.95, s, rng);
            *reverse_chance = jitter_f32(*reverse_chance, 0.0, 0.6, s, rng);
            *stereo_spread = jitter_f32(*stereo_spread, 0.15, 0.95, s, rng);
            *drift_speed = jitter_f32(*drift_speed, 0.1, 1.2, s, rng);
        }
        GeneratorNode::SpectralStretch {
            stretch,
            phase_randomness,
            shimmer_octave_mix,
            offset_ratio,
            ..
        } => {
            *stretch = jitter_f32(*stretch, 1.4, 8.5, s, rng);
            *phase_randomness = jitter_f32(*phase_randomness, 0.35, 1.0, s, rng);
            *shimmer_octave_mix = jitter_f32(*shimmer_octave_mix, 0.0, 0.45, s, rng);
            *offset_ratio = jitter_f32(*offset_ratio, 0.0, 0.85, s, rng);
        }
        GeneratorNode::ModalResonator {
            decay_secs,
            brightness,
            strike_drive,
            detune_cents,
            dry_exciter_mix,
            ..
        } => {
            *decay_secs = jitter_f32(*decay_secs, 0.2, 2.2, s, rng);
            *brightness = jitter_f32(*brightness, 0.2, 0.95, s, rng);
            *strike_drive = jitter_f32(*strike_drive, 0.8, 3.2, s, rng);
            *detune_cents = jitter_f32(*detune_cents, 1.0, 18.0, s, rng);
            *dry_exciter_mix = jitter_f32(*dry_exciter_mix, 0.0, 0.35, s, rng);
        }
        GeneratorNode::SpectralVocoder {
            carrier_offset_beats,
            env_smooth_ms,
            ..
        } => {
            *carrier_offset_beats = jitter_f32(*carrier_offset_beats, 0.0, 16.0, s, rng);
            *env_smooth_ms = jitter_f32(*env_smooth_ms, 12.0, 140.0, s, rng);
        }
        GeneratorNode::SubHarmonicPulse {
            drive,
            cutoff_hz,
            glide_ms,
            fifth_mix,
            ..
        } => {
            *drive = jitter_f32(*drive, 0.9, 2.8, s, rng);
            *cutoff_hz = jitter_f32(*cutoff_hz, 75.0, 320.0, s, rng);
            *glide_ms = jitter_f32(*glide_ms, 10.0, 160.0, s, rng);
            *fifth_mix = jitter_f32(*fifth_mix, 0.0, 0.42, s, rng);
        }
    }

    // Jitter one unlocked effect in chain
    for fx in &mut v.chain {
        if fx.is_locked() || !rng.chance(0.55) {
            continue;
        }
        jitter_effect(fx, s, rng);
    }
}

fn jitter_effect(fx: &mut EffectNode, s: f32, rng: &mut DeterministicRng) {
    match fx {
        EffectNode::SvfFilter {
            cutoff_hz,
            resonance,
            lfo_depth,
            env_follow,
            ..
        } => {
            *cutoff_hz = jitter_f32(*cutoff_hz, 160.0, 6800.0, s, rng);
            *resonance = jitter_f32(*resonance, 0.08, 0.68, s, rng);
            *lfo_depth = jitter_f32(*lfo_depth, 0.0, 1.2, s, rng);
            *env_follow = jitter_f32(*env_follow, -0.4, 0.9, s, rng);
        }
        EffectNode::TapeWarmth {
            drive,
            wow_depth_ms,
            flutter_depth_ms,
            hf_rolloff_hz,
            ..
        } => {
            *drive = jitter_f32(*drive, 1.0, 3.0, s, rng);
            *wow_depth_ms = jitter_f32(*wow_depth_ms, 0.1, 3.2, s, rng);
            *flutter_depth_ms = jitter_f32(*flutter_depth_ms, 0.05, 1.0, s, rng);
            *hf_rolloff_hz = jitter_f32(*hf_rolloff_hz, 2800.0, 13000.0, s, rng);
        }
        EffectNode::TunedComb {
            feedback,
            damping_hz,
            mix,
            ..
        } => {
            *feedback = jitter_f32(*feedback, 0.25, 0.74, s, rng);
            *damping_hz = jitter_f32(*damping_hz, 1000.0, 6000.0, s, rng);
            *mix = jitter_f32(*mix, 0.12, 0.62, s, rng);
        }
        EffectNode::TempoDelay {
            feedback,
            damping_hz,
            mix,
            ..
        } => {
            *feedback = jitter_f32(*feedback, 0.15, 0.68, s, rng);
            *damping_hz = jitter_f32(*damping_hz, 1200.0, 7000.0, s, rng);
            *mix = jitter_f32(*mix, 0.12, 0.58, s, rng);
        }
        EffectNode::FdnReverb {
            room_size,
            decay,
            damping_hz,
            shimmer_mix,
            mix,
            ..
        } => {
            *room_size = jitter_f32(*room_size, 0.55, 2.0, s, rng);
            *decay = jitter_f32(*decay, 0.3, 0.84, s, rng);
            *damping_hz = jitter_f32(*damping_hz, 1500.0, 8200.0, s, rng);
            *shimmer_mix = jitter_f32(*shimmer_mix, 0.0, 0.32, s, rng);
            *mix = jitter_f32(*mix, 0.12, 0.68, s, rng);
        }
        EffectNode::ChorusPhaser {
            rate_hz,
            depth_ms,
            feedback,
            mix,
            ..
        } => {
            *rate_hz = jitter_f32(*rate_hz, 0.1, 3.0, s, rng);
            *depth_ms = jitter_f32(*depth_ms, 1.0, 7.5, s, rng);
            *feedback = jitter_f32(*feedback, -0.45, 0.45, s, rng);
            *mix = jitter_f32(*mix, 0.15, 0.65, s, rng);
        }
        EffectNode::LoFiDecimate {
            sample_rate_div,
            bit_depth,
            post_lpf_hz,
            mix,
            ..
        } => {
            *sample_rate_div = jitter_f32(*sample_rate_div, 1.2, 7.5, s, rng);
            *bit_depth = jitter_f32(*bit_depth, 6.5, 13.0, s, rng);
            *post_lpf_hz = jitter_f32(*post_lpf_hz, 1800.0, 8500.0, s, rng);
            *mix = jitter_f32(*mix, 0.15, 0.70, s, rng);
        }
        EffectNode::SpectralTiltShift {
            tilt_db,
            smear,
            gate_floor,
            mix,
            ..
        } => {
            *tilt_db = jitter_f32(*tilt_db, -6.0, 3.5, s, rng);
            *smear = jitter_f32(*smear, 0.05, 0.82, s, rng);
            *gate_floor = jitter_f32(*gate_floor, 0.0, 0.14, s, rng);
            *mix = jitter_f32(*mix, 0.15, 0.75, s, rng);
        }
        EffectNode::StereoSculpt {
            width,
            haas_ms,
            mono_bass_hz,
            ..
        } => {
            *width = jitter_f32(*width, 0.5, 1.7, s, rng);
            *haas_ms = jitter_f32(*haas_ms, -10.0, 10.0, s, rng);
            *mono_bass_hz = jitter_f32(*mono_bass_hz, 80.0, 220.0, s, rng);
        }
        EffectNode::DynamicPump {
            depth, shape, swing, ..
        } => {
            *depth = jitter_f32(*depth, 0.15, 0.75, s, rng);
            *shape = jitter_f32(*shape, 0.55, 2.4, s, rng);
            *swing = jitter_f32(*swing, -0.14, 0.14, s, rng);
        }
        EffectNode::IterativeDrift {
            smear,
            tape_drive,
            pitch_drift_cents,
            dna_reinject,
            ..
        } => {
            *smear = jitter_f32(*smear, 0.1, 0.85, s, rng);
            *tape_drive = jitter_f32(*tape_drive, 1.1, 2.3, s, rng);
            *pitch_drift_cents = jitter_f32(*pitch_drift_cents, -18.0, 18.0, s, rng);
            *dna_reinject = jitter_f32(*dna_reinject, 0.10, 0.40, s, rng);
        }
    }
}

/// Musical recombination: cross-breeds voices & master glue from two elite parents
/// while keeping locked invariants from Parent A intact.
pub fn crossover_genomes(
    parent_a: &Genome,
    parent_b: &Genome,
    generation: u32,
    cand_idx: u64,
    rng: &mut DeterministicRng,
) -> Genome {
    let mut child = parent_a.clone();
    child.generation = generation;
    child.mutation_count = parent_a.mutation_count.max(parent_b.mutation_count) + 1;
    child.parent_ids = vec![parent_a.id.clone(), parent_b.id.clone()];
    child.master_seed = DeterministicRng::from_seed(
        parent_a.master_seed ^ parent_b.master_seed,
        "crossover_seed",
        &[generation as u64, cand_idx],
    )
    .next_u64();

    if !child.global_locked && rng.chance(0.45) {
        child.tempo_mult = parent_b.tempo_mult;
        child.scale_mode = parent_b.scale_mode;
    }

    // Splice unlocked voices from Parent B into Child.
    let target_len = child.voices.len().max(2).min(4);
    for i in 0..target_len {
        if let Some(v_a) = child.voices.get(i) {
            if v_a.locked {
                continue;
            }
        }
        if rng.chance(0.5) && !parent_b.voices.is_empty() {
            let pick_b = &parent_b.voices[rng.range_usize(0, parent_b.voices.len())];
            let mut imported = pick_b.clone();
            imported.locked = false;
            imported.name = format!("voice_{i}");
            if i < child.voices.len() {
                child.voices[i] = imported;
            } else {
                child.voices.push(imported);
            }
        }
    }

    if rng.chance(0.5) && !parent_b.master_chain.is_empty() {
        child.master_chain = parent_b.master_chain.clone();
    }

    for p in &parent_b.plugins_used {
        if !child.plugins_used.contains(p) {
            child.plugins_used.push(p.clone());
        }
    }

    child.assign_deterministic_id();
    child
}
