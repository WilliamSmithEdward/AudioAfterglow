use afterglow_core::{
    Arrangement, DeterministicRng, EffectNode, FilterMode, GeneratorNode, Genome, MacroCurve,
    MacroPlugin, PhraseForm, ScaleMode, StemKind, TasteProfile, VoiceRole, VoiceSpec,
};

const TEMPO_MULTS: &[f32] = &[0.875, 1.0, 1.0, 1.0, 1.0, 1.0, 1.125];
const TRANSPOSE_STEPS: &[f32] = &[-3.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 5.0];
const SCALE_MODES: &[ScaleMode] = &[
    ScaleMode::SourceDetected,
    ScaleMode::SourceDetected,
    ScaleMode::SourceDetected,
    ScaleMode::Dorian,
    ScaleMode::Dorian,
    ScaleMode::Lydian,
    ScaleMode::NaturalMinor,
    ScaleMode::Major,
];

const CHORD_PROGRESSIONS: &[&[i8]] = &[
    &[0, 5, 2, 6], // i - VI - III - VII (classic cinematic / emotive return)
    &[0, 3, 5, 4], // i - iv - VI - v
    &[0, 3, 6, 2], // i - iv - VII - III (classical circle-of-fifths sequence!)
    &[0, 2, 6, 3], // i - III - VII - iv
    &[0, 5, 3, 6], // i - VI - iv - VII
    &[0, 4, 5, 3], // I - V - vi - IV (uplifting melodic period)
    &[0, 5, 3, 4], // I - vi - IV - V (classic cadence period)
    &[0, 6, 5, 6], // i - VII - VI - VII (hypnotic evolving loop)
    &[0, 3, 0, 4], // i - iv - i - v (intimate home return)
    &[0, 1, 3, 4], // i - ii - IV - v (luminous Dorian lift)
    &[0, 4, 5, 2], // i - v - VI - III (poignant harmonic descent)
    &[0, 5, 4, 3], // i - VI - v - iv
];

const PHRASE_FORMS: &[PhraseForm] = &[
    PhraseForm::BuildReturn,
    PhraseForm::BuildReturn,
    PhraseForm::ThemeReturn,
    PhraseForm::ThemeReturn,
    PhraseForm::CallResponse,
    PhraseForm::ThemeVar,
];

pub fn random_arrangement(rng: &mut DeterministicRng) -> Arrangement {
    let prog = *rng.choose(CHORD_PROGRESSIONS).unwrap_or(&CHORD_PROGRESSIONS[0]);
    let beats_per_chord = *rng.choose(&[4.0f32, 4.0, 4.0, 4.0, 4.0, 8.0]).unwrap_or(&4.0);
    let form = *rng.choose(PHRASE_FORMS).unwrap_or(&PhraseForm::BuildReturn);
    Arrangement {
        chord_progression: prog.to_vec(),
        beats_per_chord,
        form,
        evolution_depth: rng.range_f32(0.68, 0.94),
        chords_locked: false,
        form_locked: false,
    }
}

/// Generate an exploratory multi-voice musical Genome, optionally seeding from TOML MacroPlugins.
#[allow(clippy::too_many_arguments)]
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

    // 52% chance to spawn from a declarative MacroPlugin full-song template + tasteful variation.
    if !plugins.is_empty() && rng.chance(0.52) {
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
        let arrangement = chosen
            .arrangement
            .clone()
            .unwrap_or_else(|| random_arrangement(rng));
        let mut voices = chosen.voices.clone();
        for v in &mut voices {
            v.source_id %= n_src;
            if v.role.is_none() {
                v.role = Some(VoiceRole::infer_from_generator(&v.generator));
            }
        }
        let mut g = Genome {
            schema_version: 2,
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
            arrangement,
            voices,
            master_chain: chosen.master_chain.clone(),
            plugins_used: vec![chosen.name.clone()],
        };
        // Round out legacy 2-3 voice texture plugins into complete 4-5 voice full-song bands!
        ensure_full_band_ensemble(&mut g, n_src, taste, rng);
        g = mutate_genome(&g, generation, cand_idx, n_src, plugins, 0.28, taste, rng);
        g.master_seed =
            DeterministicRng::from_seed(master_seed, "genome_seed", &[generation as u64, cand_idx])
                .next_u64();
        g.assign_deterministic_id();
        return g;
    }

    let tempo_mult = *rng.choose(TEMPO_MULTS).unwrap_or(&1.0);
    let pitch_transpose_semitones = *rng.choose(TRANSPOSE_STEPS).unwrap_or(&0.0);
    let scale_mode = *rng.choose(SCALE_MODES).unwrap_or(&ScaleMode::SourceDetected);
    let arrangement = random_arrangement(rng);

    // Build a complete, well-rounded 4-5 voice studio song ensemble with zero generator spam:
    // Slot 0 = Singing 4-Bar Melody, Slot 1 = Warm Harmony (Chords or Modal Harp),
    // Slot 2 = Kick-Locked Walking Bass, Slot 3 = Cohesive Organic Tape Drums,
    // Slot 4 = Dreamy Source-DNA Atmosphere (or complementary 2nd Harmony texture)!
    let num_voices = if rng.chance(0.82) { 5 } else { 4 };
    let mut role_plan = vec![
        VoiceRole::Melody,
        VoiceRole::Harmony,
        VoiceRole::Bass,
        VoiceRole::Rhythm,
    ];
    if num_voices == 5 {
        role_plan.push(if rng.chance(0.72) {
            VoiceRole::Atmosphere
        } else {
            VoiceRole::Harmony
        });
    }
    let mut voices: Vec<VoiceSpec> = Vec::with_capacity(num_voices);
    for (v_idx, role) in role_plan.into_iter().enumerate() {
        let used_kinds: Vec<&str> = voices.iter().map(|v| v.generator_kind_name()).collect();
        let mut v = random_voice_for_role(v_idx, role, n_src, &used_kinds, taste, rng);
        if v_idx == 1 && rng.chance(0.24) {
            // Subtle breathing sidechain from rhythm onto harmony
            v.sidechain_from = Some(3.min(num_voices - 1));
            v.sidechain_depth = rng.range_f32(0.12, 0.28);
        }
        voices.push(v);
    }

    // Tasteful clean master glue chain (warmth + stereo width + optional airy reverb).
    let mut master_chain = Vec::new();
    if rng.chance(0.65) {
        master_chain.push(EffectNode::TapeWarmth {
            drive: rng.range_f32(1.05, 1.48),
            wow_hz: rng.range_f32(0.18, 0.60),
            wow_depth_ms: rng.range_f32(0.12, 0.85),
            flutter_hz: rng.range_f32(4.0, 8.5),
            flutter_depth_ms: rng.range_f32(0.04, 0.22),
            hf_rolloff_hz: rng.range_f32(8500.0, 15500.0),
            asymmetry: rng.range_f32(-0.05, 0.06),
            locked: false,
        });
    }
    if rng.chance(0.65) {
        master_chain.push(EffectNode::StereoSculpt {
            width: rng.range_f32(0.95, 1.38),
            pan: 0.0,
            haas_ms: rng.range_f32(-2.2, 2.2),
            mono_bass_hz: rng.range_f32(115.0, 170.0),
            locked: false,
        });
    }
    if rng.chance(0.45) {
        master_chain.push(EffectNode::FdnReverb {
            room_size: rng.range_f32(0.75, 1.55),
            decay: rng.range_f32(0.36, 0.66),
            damping_hz: rng.range_f32(3400.0, 8200.0),
            shimmer_mix: rng.range_f32(0.0, 0.16),
            modulation: rng.range_f32(0.18, 0.55),
            mix: rng.range_f32(0.12, 0.30),
            locked: false,
        });
    }

    let mut g = Genome {
        schema_version: 2,
        id: String::new(),
        master_seed: DeterministicRng::from_seed(
            master_seed,
            "genome_seed",
            &[generation as u64, cand_idx],
        )
        .next_u64(),
        generation,
        mutation_count: 0,
        parent_ids: Vec::new(),
        source_fingerprints: fingerprints.to_vec(),
        global_locked: false,
        tempo_mult,
        pitch_transpose_semitones,
        scale_mode,
        arrangement,
        voices,
        master_chain,
        plugins_used: Vec::new(),
    };
    g.assign_deterministic_id();
    g
}

fn first_missing_core_role(voices: &[VoiceSpec]) -> Option<VoiceRole> {
    for role in [
        VoiceRole::Melody,
        VoiceRole::Harmony,
        VoiceRole::Bass,
        VoiceRole::Rhythm,
    ] {
        if !voices.iter().any(|v| v.effective_role() == role) {
            return Some(role);
        }
    }
    None
}

fn ensure_full_band_ensemble(
    g: &mut Genome,
    num_sources: usize,
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) {
    // Only fill missing core roles when no voice locks constrain the ensemble.
    if g.voices.iter().any(|v| v.locked || v.generator_locked) {
        return;
    }
    while let Some(missing) = first_missing_core_role(&g.voices) {
        let used_kinds: Vec<&str> = g.voices.iter().map(|v| v.generator_kind_name()).collect();
        if g.voices.len() < 5 {
            let v_idx = g.voices.len();
            let nv = random_voice_for_role(v_idx, missing, num_sources, &used_kinds, taste, rng);
            g.voices.push(nv);
        } else {
            // Replace a duplicate-role voice (or extra Atmosphere) so all 4 core band pillars exist!
            let replace_idx = (0..g.voices.len())
                .find(|&idx| {
                    let r = g.voices[idx].effective_role();
                    let count = g.voices.iter().filter(|v| v.effective_role() == r).count();
                    count > 1 || r == VoiceRole::Atmosphere
                });
            if let Some(idx) = replace_idx {
                let other_kinds: Vec<&str> = g
                    .voices
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != idx)
                    .map(|(_, v)| v.generator_kind_name())
                    .collect();
                g.voices[idx] =
                    random_voice_for_role(idx, missing, num_sources, &other_kinds, taste, rng);
            } else {
                break;
            }
        }
    }
}

fn default_stem_for_generator(generator: &GeneratorNode) -> StemKind {
    match generator {
        GeneratorNode::BeatSlicer { .. } => StemKind::Percussive,
        GeneratorNode::ModalResonator { .. }
        | GeneratorNode::MelodicMotif { .. }
        | GeneratorNode::ChordWeaver { .. }
        | GeneratorNode::SpectralStretch { .. }
        | GeneratorNode::GranularCloud { .. }
        | GeneratorNode::DirectVarispeed { .. }
        | GeneratorNode::SpectralVocoder { .. } => StemKind::Harmonic,
        GeneratorNode::BassGroove { .. } | GeneratorNode::SubHarmonicPulse { .. } => StemKind::Full,
    }
}

fn random_voice_for_role(
    v_idx: usize,
    role: VoiceRole,
    num_sources: usize,
    exclude_kinds: &[&str],
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) -> VoiceSpec {
    let source_id = rng.range_usize(0, num_sources.max(1));
    let generator = random_generator_for_role(role, num_sources, exclude_kinds, taste, rng);
    let stem = default_stem_for_generator(&generator);

    // Keep bass clean (0-1 gentle effect); melodic/harmony/atmosphere get 1-2 lush effects (never stacked SVFs!).
    let fx_count = if role == VoiceRole::Bass {
        rng.range_usize(0, 2)
    } else {
        rng.range_usize(1, 3)
    };
    let mut chain: Vec<EffectNode> = Vec::with_capacity(fx_count);
    for _ in 0..fx_count {
        let has_svf = chain
            .iter()
            .any(|e| matches!(e, EffectNode::SvfFilter { .. }));
        let mut fx = random_effect(role, taste, rng);
        if has_svf && matches!(fx, EffectNode::SvfFilter { .. }) {
            fx = EffectNode::TempoDelay {
                delay_beats_l: 0.5,
                delay_beats_r: 0.75,
                feedback: rng.range_f32(0.22, 0.44),
                damping_hz: rng.log_range_f32(2200.0, 5600.0),
                ping_pong: true,
                mix: rng.range_f32(0.16, 0.34),
                locked: false,
            };
        }
        chain.push(fx);
    }

    let macro_curve = random_macro_curve(rng);
    let pan = match role {
        VoiceRole::Bass => 0.0,
        VoiceRole::Melody => rng.range_f32(-0.18, 0.18),
        _ => rng.range_f32(-0.48, 0.48),
    };
    let gain_db = match role {
        VoiceRole::Melody => rng.range_f32(-2.5, -0.5),
        VoiceRole::Harmony => rng.range_f32(-1.0, 1.0),
        VoiceRole::Bass => rng.range_f32(-2.2, 0.0),
        VoiceRole::Rhythm => rng.range_f32(-2.5, 0.0),
        VoiceRole::Atmosphere => rng.range_f32(-3.5, -0.8),
    };

    VoiceSpec {
        name: format!("voice_{v_idx}"),
        locked: false,
        generator_locked: false,
        role: Some(role),
        source_id,
        stem,
        generator,
        chain,
        gain_db,
        pan,
        sidechain_from: None,
        sidechain_depth: 0.0,
        macro_curve,
    }
}

fn weighted_pick_idx(weights: &[f32], rng: &mut DeterministicRng) -> usize {
    let sum: f32 = weights.iter().map(|&w| w.max(0.0)).sum();
    if sum <= 1e-6 {
        return 0;
    }
    let mut t = rng.f32() * sum;
    for (i, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        t -= w;
        if t <= 0.0 {
            return i;
        }
    }
    weights
        .iter()
        .rposition(|&w| w > 0.0)
        .unwrap_or(0)
}

fn random_generator_for_role(
    role: VoiceRole,
    num_sources: usize,
    exclude_kinds: &[&str],
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) -> GeneratorNode {
    let base_names = [
        "direct_varispeed",
        "beat_slicer",
        "granular_cloud",
        "spectral_stretch",
        "modal_resonator",
        "spectral_vocoder",
        "sub_harmonic_pulse",
        "melodic_motif",
        "chord_weaver",
        "bass_groove",
    ];
    // Strictly role-coherent generator pools so Melody stays singing, Harmony stays lush,
    // Bass stays grounded, Rhythm stays locked to SharedGroove, and Atmosphere stays dreamy!
    let mut weights = match role {
        VoiceRole::Melody => [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        VoiceRole::Harmony => [0.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0],
        VoiceRole::Bass => [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 4.2],
        VoiceRole::Rhythm => [0.0f32, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        VoiceRole::Atmosphere => [1.45f32, 0.0, 0.85, 2.75, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0],
    };
    let fallback_idx = match role {
        VoiceRole::Melody => 7,
        VoiceRole::Harmony => 8,
        VoiceRole::Bass => 9,
        VoiceRole::Rhythm => 1,
        VoiceRole::Atmosphere => 0,
    };

    for (i, name) in base_names.iter().enumerate() {
        if weights[i] > 0.0 {
            if let Some(&bias) = taste.operator_biases.get(*name) {
                weights[i] *= bias;
            }
            if exclude_kinds.contains(name) {
                weights[i] = 0.0;
            }
        }
    }

    let picked = {
        let sum: f32 = weights.iter().map(|&w| w.max(0.0)).sum();
        if sum <= 1e-6 {
            fallback_idx
        } else {
            let mut t = rng.f32() * sum;
            let mut idx = fallback_idx;
            for (i, &w) in weights.iter().enumerate() {
                if w <= 0.0 {
                    continue;
                }
                t -= w;
                if t <= 0.0 {
                    idx = i;
                    break;
                }
            }
            idx
        }
    };

    match picked {
        0 => {
            // Prefer exact tempo-coherent harmonic ratios (1.0x or 0.5x) so source DNA glues to the groove!
            let rates = [0.5f32, 1.0, 1.0, 1.0, 1.0];
            GeneratorNode::DirectVarispeed {
                rate: *rng.choose(&rates).unwrap_or(&1.0),
                offset_beats: rng.range_usize(0, 8) as f32 * 4.0,
                reverse: rng.chance(0.14),
            }
        }
        1 => {
            let steps = *rng.choose(&[8usize, 16, 16]).unwrap_or(&16);
            let subdiv = *rng.choose(&[0.25f32, 0.5, 0.5, 1.0]).unwrap_or(&0.5);
            let pulses = rng.range_usize((steps * 3 / 8).max(3), (steps * 3 / 4).max(4) + 1);
            GeneratorNode::BeatSlicer {
                steps,
                subdivision_beats: subdiv,
                euclidean_pulses: pulses,
                pattern_seed: rng.next_u64(),
                reverse_chance: rng.range_f32(0.0, 0.22),
                pitch_jitter_semitones: *rng.choose(&[0.0f32, 0.0, 5.0, 7.0]).unwrap_or(&0.0),
                slice_fade_ms: rng.range_f32(8.0, 22.0),
                stutter_chance: rng.range_f32(0.0, 0.14),
            }
        }
        2 => GeneratorNode::GranularCloud {
            grain_ms: rng.range_f32(130.0, 280.0),
            density_hz: rng.range_f32(6.0, 16.0),
            scatter: rng.range_f32(0.08, 0.34),
            pitch_semitones: *rng.choose(&[-5.0f32, 0.0, 0.0, 7.0, 12.0]).unwrap_or(&0.0),
            harmonic_snap: true,
            reverse_chance: rng.range_f32(0.0, 0.22),
            stereo_spread: rng.range_f32(0.40, 0.82),
            drift_speed: rng.range_f32(0.12, 0.55),
        },
        3 => GeneratorNode::SpectralStretch {
            stretch: rng.range_f32(2.0, 7.0),
            phase_randomness: rng.range_f32(0.45, 0.90),
            shimmer_octave_mix: rng.range_f32(0.05, 0.38),
            bin_smear: rng.range_usize(1, 3),
            offset_ratio: rng.range_f32(0.0, 0.75),
        },
        4 => GeneratorNode::ModalResonator {
            num_modes: rng.range_usize(5, 9),
            base_octave: *rng.choose(&[0i8, 0, 1]).unwrap_or(&0),
            decay_secs: rng.range_f32(0.28, 1.35),
            brightness: rng.range_f32(0.32, 0.72),
            strike_drive: rng.range_f32(0.85, 1.85),
            detune_cents: rng.range_f32(2.5, 12.0),
            dry_exciter_mix: rng.range_f32(0.0, 0.18),
        },
        5 => {
            let carrier_rates = [0.75f32, 1.0, 1.25, 1.5];
            GeneratorNode::SpectralVocoder {
                carrier_source_id: rng.range_usize(0, num_sources.max(1)),
                carrier_stem: StemKind::Harmonic,
                carrier_offset_beats: rng.range_usize(1, 16) as f32 * 0.5,
                carrier_rate: *rng.choose(&carrier_rates).unwrap_or(&1.0),
                bands: *rng.choose(&[16usize, 20, 24]).unwrap_or(&20),
                env_smooth_ms: rng.range_f32(55.0, 125.0),
            }
        }
        6 => GeneratorNode::SubHarmonicPulse {
            octave: *rng.choose(&[1i8, 2]).unwrap_or(&2),
            follow_transients: true,
            drive: rng.range_f32(1.0, 1.65),
            cutoff_hz: rng.range_f32(110.0, 260.0),
            glide_ms: rng.range_f32(14.0, 80.0),
            fifth_mix: rng.range_f32(0.05, 0.28),
        },
        7 => GeneratorNode::MelodicMotif {
            steps: *rng.choose(&[8usize, 16, 16]).unwrap_or(&16),
            density: rng.range_f32(0.40, 0.72),
            octave: *rng.choose(&[-1i8, 0, 0, 0]).unwrap_or(&0),
            motif_seed: rng.next_u64(),
            source_timbre_blend: rng.range_f32(0.38, 0.68),
            note_decay_secs: rng.range_f32(0.18, 0.52),
            tone_hz: rng.log_range_f32(820.0, 2250.0),
            glide_ms: rng.range_f32(0.0, 8.0),
        },
        8 => GeneratorNode::ChordWeaver {
            voicing_notes: *rng.choose(&[3usize, 4, 4]).unwrap_or(&4),
            octave: *rng.choose(&[0i8, 0, 1]).unwrap_or(&0),
            source_blend: rng.range_f32(0.40, 0.62),
            warmth_hz: rng.log_range_f32(950.0, 2150.0),
            detune_cents: rng.range_f32(3.5, 9.5),
            swell_ms: rng.range_f32(45.0, 190.0),
            pulse_depth: rng.range_f32(0.14, 0.36),
        },
        _ => GeneratorNode::BassGroove {
            octave: *rng.choose(&[1i8, 2, 2]).unwrap_or(&2),
            pattern_seed: rng.next_u64(),
            cutoff_hz: rng.log_range_f32(165.0, 420.0),
            decay_secs: rng.range_f32(0.16, 0.38),
            melodic_walk: rng.range_f32(0.15, 0.58),
            warmth: rng.range_f32(1.05, 1.55),
        },
    }
}

fn random_effect(role: VoiceRole, taste: &TasteProfile, rng: &mut DeterministicRng) -> EffectNode {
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
    // Keep Rhythm & Bass clean and cohesive (zero metallic tuned_comb or choppy decimate on drums!);
    // favor lush musical space/warmth/modulation on Melody, Harmony & Atmosphere!
    let mut weights = match role {
        VoiceRole::Bass => [1.0f32, 1.5, 0.0, 0.0, 0.0, 0.12, 0.0, 0.0, 0.55, 0.75, 0.05],
        VoiceRole::Rhythm => [0.55f32, 2.2, 0.0, 0.35, 1.45, 0.45, 0.0, 0.0, 1.10, 0.30, 0.0],
        VoiceRole::Melody => [0.25f32, 1.45, 0.25, 1.90, 1.85, 1.55, 0.05, 0.18, 0.90, 0.35, 0.35],
        _ => [0.75f32, 1.45, 0.30, 1.60, 1.75, 1.50, 0.08, 0.22, 0.95, 0.65, 0.40],
    };
    for (i, name) in names.iter().enumerate() {
        if let Some(&b) = taste.operator_biases.get(*name) {
            weights[i] *= b;
        }
    }

    match weighted_pick_idx(&weights, rng) {
        0 => EffectNode::SvfFilter {
            mode: match role {
                VoiceRole::Melody | VoiceRole::Harmony | VoiceRole::Bass => FilterMode::LowPass,
                _ => *rng
                    .choose(&[
                        FilterMode::LowPass,
                        FilterMode::LowPass,
                        FilterMode::LowPass,
                        FilterMode::BandPass,
                    ])
                    .unwrap_or(&FilterMode::LowPass),
            },
            cutoff_hz: rng.log_range_f32(950.0, 5600.0),
            resonance: rng.range_f32(0.06, 0.30),
            lfo_rate_beats: *rng.choose(&[2.0f32, 4.0, 8.0, 16.0]).unwrap_or(&4.0),
            lfo_depth: rng.range_f32(0.08, 0.55),
            env_follow: rng.range_f32(0.0, 0.42),
            locked: false,
        },
        1 => EffectNode::TapeWarmth {
            drive: rng.range_f32(1.05, 1.75),
            wow_hz: rng.range_f32(0.18, 0.95),
            wow_depth_ms: rng.range_f32(0.18, 1.6),
            flutter_hz: rng.range_f32(4.0, 10.5),
            flutter_depth_ms: rng.range_f32(0.05, 0.38),
            hf_rolloff_hz: rng.log_range_f32(5200.0, 13500.0),
            asymmetry: rng.range_f32(-0.08, 0.08),
            locked: false,
        },
        2 => EffectNode::TunedComb {
            pitch_offset_semitones: *rng.choose(&[0.0f32, 7.0, 12.0]).unwrap_or(&0.0),
            feedback: rng.range_f32(0.24, 0.55),
            damping_hz: rng.log_range_f32(1800.0, 5600.0),
            mix: rng.range_f32(0.14, 0.38),
            locked: false,
        },
        3 => {
            let beats = [0.25f32, 0.375, 0.5, 0.75, 1.0];
            EffectNode::TempoDelay {
                delay_beats_l: *rng.choose(&beats).unwrap_or(&0.5),
                delay_beats_r: *rng.choose(&beats).unwrap_or(&0.75),
                feedback: rng.range_f32(0.22, 0.54),
                damping_hz: rng.log_range_f32(2000.0, 6500.0),
                ping_pong: rng.chance(0.72),
                mix: rng.range_f32(0.16, 0.42),
                locked: false,
            }
        }
        4 => EffectNode::FdnReverb {
            room_size: rng.range_f32(0.75, 1.75),
            decay: rng.range_f32(0.40, 0.76),
            damping_hz: rng.log_range_f32(2400.0, 7800.0),
            shimmer_mix: rng.range_f32(0.0, 0.22),
            modulation: rng.range_f32(0.22, 0.75),
            mix: rng.range_f32(0.18, 0.48),
            locked: false,
        },
        5 => EffectNode::ChorusPhaser {
            rate_hz: rng.range_f32(0.16, 1.45),
            depth_ms: rng.range_f32(1.5, 5.2),
            feedback: rng.range_f32(-0.22, 0.28),
            mix: rng.range_f32(0.22, 0.50),
            locked: false,
        },
        6 => EffectNode::LoFiDecimate {
            sample_rate_div: rng.range_f32(1.2, 3.0),
            bit_depth: rng.range_f32(9.5, 13.5),
            post_lpf_hz: rng.log_range_f32(3400.0, 8200.0),
            mix: rng.range_f32(0.12, 0.35),
            locked: false,
        },
        7 => EffectNode::SpectralTiltShift {
            shift_bins: rng.range_usize(0, 5) as i32 - 2,
            tilt_db: rng.range_f32(-2.5, 3.0),
            smear: rng.range_f32(0.15, 0.60),
            gate_floor: rng.range_f32(0.0, 0.08),
            mix: rng.range_f32(0.15, 0.45),
            locked: false,
        },
        8 => EffectNode::StereoSculpt {
            width: rng.range_f32(0.75, 1.50),
            pan: rng.range_f32(-0.28, 0.28),
            haas_ms: rng.range_f32(-5.5, 5.5),
            mono_bass_hz: rng.range_f32(115.0, 190.0),
            locked: false,
        },
        9 => EffectNode::DynamicPump {
            rate_beats: *rng.choose(&[1.0f32, 1.0, 2.0]).unwrap_or(&1.0),
            depth: rng.range_f32(0.16, 0.48),
            shape: rng.range_f32(0.8, 1.8),
            swing: rng.range_f32(-0.06, 0.08),
            locked: false,
        },
        _ => EffectNode::IterativeDrift {
            iterations: rng.range_usize(2, 4) as u8,
            smear: rng.range_f32(0.2, 0.55),
            tape_drive: rng.range_f32(1.08, 1.55),
            pitch_drift_cents: rng.range_f32(-9.0, 9.0),
            dna_reinject: rng.range_f32(0.22, 0.45),
            locked: false,
        },
    }
}

fn random_macro_curve(rng: &mut DeterministicRng) -> MacroCurve {
    match rng.range_usize(0, 5) {
        0 | 1 => MacroCurve::Steady,
        2 => MacroCurve::SlowBreathe {
            cycles: rng.range_f32(0.5, 2.0),
            depth: rng.range_f32(0.12, 0.38),
            phase: rng.f32(),
        },
        3 => MacroCurve::DropAndReturn {
            dip_pos: rng.range_f32(0.45, 0.72),
            dip_depth: rng.range_f32(0.18, 0.42),
        },
        _ => MacroCurve::PhrasePulse {
            bars: *rng.choose(&[2.0f32, 4.0]).unwrap_or(&4.0),
            depth: rng.range_f32(0.12, 0.35),
        },
    }
}

/// Mutate a parent Genome while strictly respecting ALL locked invariants
/// (`global_locked`, `arrangement.chords_locked`, `arrangement.form_locked`,
/// `voice.locked`, `voice.generator_locked`, and per-effect `effect.is_locked()`).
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

        if roll < 0.14 {
            // Mutate unlocked global timing or unlocked arrangement (chords / phrase form)
            match rng.range_usize(0, 5) {
                0 if !g.global_locked => {
                    g.tempo_mult = *rng.choose(TEMPO_MULTS).unwrap_or(&g.tempo_mult)
                }
                1 if !g.global_locked => {
                    g.pitch_transpose_semitones =
                        *rng.choose(TRANSPOSE_STEPS).unwrap_or(&g.pitch_transpose_semitones)
                }
                2 if !g.global_locked => {
                    g.scale_mode = *rng.choose(SCALE_MODES).unwrap_or(&g.scale_mode)
                }
                3 if !g.arrangement.chords_locked => {
                    if rng.chance(0.55) {
                        let p = *rng.choose(CHORD_PROGRESSIONS).unwrap_or(&CHORD_PROGRESSIONS[0]);
                        g.arrangement.chord_progression = p.to_vec();
                    } else if !g.arrangement.chord_progression.is_empty() {
                        // Mutate one non-root chord step (keeps home chord on bar 1!)
                        let len = g.arrangement.chord_progression.len();
                        let idx = if len > 1 { rng.range_usize(1, len) } else { 0 };
                        g.arrangement.chord_progression[idx] =
                            *rng.choose(&[0i8, 2, 3, 4, 5, 6]).unwrap_or(&5);
                    }
                }
                _ if !g.arrangement.form_locked => {
                    g.arrangement.form = *rng.choose(PHRASE_FORMS).unwrap_or(&PhraseForm::ThemeReturn);
                    g.arrangement.evolution_depth =
                        jitter_f32(g.arrangement.evolution_depth, 0.35, 0.90, s, rng);
                }
                _ => {}
            }
        } else if roll < 0.62 {
            // Jitter parameters on an unlocked voice (respects `generator_locked` inside!)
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
        } else if roll < 0.82 {
            // Structural effect chain mutation on an unlocked voice or master bus
            let unlocked: Vec<usize> = g
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.locked)
                .map(|(i, _)| i)
                .collect();
            if !unlocked.is_empty() && rng.chance(0.80) {
                let vi = *rng.choose(&unlocked).unwrap();
                let role = g.voices[vi].effective_role();
                mutate_effect_chain(&mut g.voices[vi].chain, 3, role, taste, rng);
            } else {
                mutate_effect_chain(&mut g.master_chain, 3, VoiceRole::Atmosphere, taste, rng);
            }
        } else if roll < 0.93 {
            // Role-preserving generator swap or macro curve mutation on an unlocked voice
            // (never collapses a full-band role into duplicate spectral_stretch spam!)
            let swappable: Vec<usize> = g
                .voices
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.locked && !v.generator_locked)
                .map(|(i, _)| i)
                .collect();
            if let Some(&vi) = rng.choose(&swappable) {
                let cur_role = g.voices[vi].effective_role();
                let same_role_count = g
                    .voices
                    .iter()
                    .filter(|v| v.effective_role() == cur_role)
                    .count();
                // If a core role is missing and this slot isn't the sole owner of a core role, repair it!
                let target_role = if let Some(missing) = first_missing_core_role(&g.voices) {
                    if same_role_count > 1 || cur_role == VoiceRole::Atmosphere {
                        missing
                    } else {
                        cur_role
                    }
                } else {
                    cur_role
                };
                let other_kinds: Vec<String> = g
                    .voices
                    .iter()
                    .enumerate()
                    .filter(|&(idx, _)| idx != vi)
                    .map(|(_, v)| v.generator_kind_name().to_string())
                    .collect();
                let other_refs: Vec<&str> = other_kinds.iter().map(|s| s.as_str()).collect();

                if !plugins.is_empty() && rng.chance(0.30) {
                    // Only transplant plugin voices matching target_role and not duplicating existing generators!
                    let matching_pvs: Vec<(&str, &VoiceSpec)> = plugins
                        .iter()
                        .flat_map(|p| p.voices.iter().map(move |v| (p.name.as_str(), v)))
                        .filter(|(_, pv)| {
                            pv.effective_role() == target_role
                                && !other_refs.contains(&pv.generator_kind_name())
                        })
                        .collect();
                    if let Some(&(pname, pv)) = rng.choose(&matching_pvs) {
                        let mut nv = pv.clone();
                        nv.locked = false;
                        nv.generator_locked = false;
                        nv.source_id %= num_sources.max(1);
                        nv.role = Some(target_role);
                        g.voices[vi] = nv;
                        if !g.plugins_used.iter().any(|p| p == pname) {
                            g.plugins_used.push(pname.to_string());
                        }
                    }
                } else if rng.chance(0.65) {
                    let new_gen = random_generator_for_role(
                        target_role,
                        num_sources,
                        &other_refs,
                        taste,
                        rng,
                    );
                    g.voices[vi].role = Some(target_role);
                    g.voices[vi].stem = default_stem_for_generator(&new_gen);
                    g.voices[vi].generator = new_gen;
                } else {
                    g.voices[vi].macro_curve = random_macro_curve(rng);
                }
            }
        } else {
            // Add a missing band role / lush 5th layer, or prune ONLY redundant/optional layers
            // (never deletes the sole Melody, Harmony, Bass, or Rhythm voice!)
            if g.voices.len() < 5 && rng.chance(0.75) {
                let role = first_missing_core_role(&g.voices).unwrap_or_else(|| {
                    if rng.chance(0.72) {
                        VoiceRole::Atmosphere
                    } else {
                        VoiceRole::Harmony
                    }
                });
                let used_kinds: Vec<String> = g
                    .voices
                    .iter()
                    .map(|v| v.generator_kind_name().to_string())
                    .collect();
                let used_refs: Vec<&str> = used_kinds.iter().map(|s| s.as_str()).collect();
                let nv = random_voice_for_role(
                    g.voices.len(),
                    role,
                    num_sources,
                    &used_refs,
                    taste,
                    rng,
                );
                g.voices.push(nv);
            } else if g.voices.len() > 4 {
                let removable: Vec<usize> = g
                    .voices
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| {
                        if v.locked || v.generator_locked {
                            return false;
                        }
                        let r = v.effective_role();
                        let count = g.voices.iter().filter(|x| x.effective_role() == r).count();
                        r == VoiceRole::Atmosphere || count > 1
                    })
                    .map(|(i, _)| i)
                    .collect();
                if let Some(&vi) = rng.choose(&removable) {
                    g.voices.remove(vi);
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
    role: VoiceRole,
    taste: &TasteProfile,
    rng: &mut DeterministicRng,
) {
    let has_svf = chain
        .iter()
        .any(|e| matches!(e, EffectNode::SvfFilter { .. }));
    let pick_non_dup = |rng: &mut DeterministicRng, forbid_svf: bool| -> EffectNode {
        let fx = random_effect(role, taste, rng);
        if forbid_svf && matches!(fx, EffectNode::SvfFilter { .. }) {
            EffectNode::ChorusPhaser {
                rate_hz: rng.range_f32(0.22, 1.25),
                depth_ms: rng.range_f32(1.5, 4.5),
                feedback: rng.range_f32(-0.15, 0.22),
                mix: rng.range_f32(0.20, 0.44),
                locked: false,
            }
        } else {
            fx
        }
    };

    let action = rng.range_usize(0, 3);
    if action == 0 && chain.len() < max_len {
        let pos = rng.range_usize(0, chain.len() + 1);
        chain.insert(pos, pick_non_dup(rng, has_svf));
    } else if action == 1 && !chain.is_empty() {
        let unlocked: Vec<usize> = chain
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.is_locked())
            .map(|(i, _)| i)
            .collect();
        if let Some(&idx) = rng.choose(&unlocked) {
            let other_svf = chain
                .iter()
                .enumerate()
                .any(|(i, e)| i != idx && matches!(e, EffectNode::SvfFilter { .. }));
            chain[idx] = pick_non_dup(rng, other_svf);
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
    if rng.chance(0.40) {
        v.gain_db = jitter_f32(v.gain_db, -6.5, 2.0, s, rng);
    }
    if rng.chance(0.32) && v.effective_role() != VoiceRole::Bass {
        v.pan = jitter_f32(v.pan, -0.60, 0.60, s, rng);
    }

    if !v.generator_locked {
        // Keep melodic/harmonic/atmosphere stems cleanly on Harmonic (preventing raw HPSS percussive pops!)
        if rng.chance(0.12) {
            v.stem = match v.effective_role() {
                VoiceRole::Rhythm => *rng
                    .choose(&[StemKind::Percussive, StemKind::Full])
                    .unwrap_or(&StemKind::Percussive),
                VoiceRole::Bass => StemKind::Full,
                VoiceRole::Melody | VoiceRole::Harmony | VoiceRole::Atmosphere => {
                    StemKind::Harmonic
                }
            };
        }
        if num_sources > 1 && rng.chance(0.25) {
            v.source_id = rng.range_usize(0, num_sources);
        }

        match &mut v.generator {
            GeneratorNode::DirectVarispeed {
                rate,
                offset_beats,
                reverse,
            } => {
                if rng.chance(0.35) {
                    let rates = [0.5f32, 0.75, 0.8909, 1.0, 1.1225, 1.3348, 1.5];
                    *rate = *rng.choose(&rates).unwrap_or(rate);
                }
                *offset_beats = jitter_f32(*offset_beats, 0.0, 16.0, s, rng);
                if rng.chance(0.15) {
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
                if rng.chance(0.40) {
                    *pattern_seed = rng.next_u64();
                }
                if rng.chance(0.35) {
                    *euclidean_pulses = rng.range_usize((*steps / 3).max(2), (*steps * 3 / 4).max(3) + 1);
                }
                *reverse_chance = jitter_f32(*reverse_chance, 0.0, 0.28, s, rng);
                *stutter_chance = jitter_f32(*stutter_chance, 0.0, 0.18, s, rng);
                *slice_fade_ms = jitter_f32(*slice_fade_ms, 6.0, 26.0, s, rng);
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
                *grain_ms = jitter_f32(*grain_ms, 65.0, 280.0, s, rng);
                *density_hz = jitter_f32(*density_hz, 6.0, 26.0, s, rng);
                *scatter = jitter_f32(*scatter, 0.05, 0.75, s, rng);
                *reverse_chance = jitter_f32(*reverse_chance, 0.0, 0.42, s, rng);
                *stereo_spread = jitter_f32(*stereo_spread, 0.2, 0.88, s, rng);
                *drift_speed = jitter_f32(*drift_speed, 0.1, 1.0, s, rng);
            }
            GeneratorNode::SpectralStretch {
                stretch,
                phase_randomness,
                shimmer_octave_mix,
                offset_ratio,
                ..
            } => {
                *stretch = jitter_f32(*stretch, 1.6, 8.0, s, rng);
                *phase_randomness = jitter_f32(*phase_randomness, 0.35, 0.95, s, rng);
                *shimmer_octave_mix = jitter_f32(*shimmer_octave_mix, 0.0, 0.42, s, rng);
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
                *decay_secs = jitter_f32(*decay_secs, 0.22, 1.65, s, rng);
                *brightness = jitter_f32(*brightness, 0.25, 0.78, s, rng);
                *strike_drive = jitter_f32(*strike_drive, 0.75, 2.0, s, rng);
                *detune_cents = jitter_f32(*detune_cents, 1.5, 14.0, s, rng);
                *dry_exciter_mix = jitter_f32(*dry_exciter_mix, 0.0, 0.22, s, rng);
            }
            GeneratorNode::SpectralVocoder {
                carrier_offset_beats,
                env_smooth_ms,
                ..
            } => {
                *carrier_offset_beats = jitter_f32(*carrier_offset_beats, 0.0, 16.0, s, rng);
                *env_smooth_ms = jitter_f32(*env_smooth_ms, 15.0, 120.0, s, rng);
            }
            GeneratorNode::SubHarmonicPulse {
                drive,
                cutoff_hz,
                glide_ms,
                fifth_mix,
                ..
            } => {
                *drive = jitter_f32(*drive, 0.95, 1.9, s, rng);
                *cutoff_hz = jitter_f32(*cutoff_hz, 95.0, 290.0, s, rng);
                *glide_ms = jitter_f32(*glide_ms, 12.0, 110.0, s, rng);
                *fifth_mix = jitter_f32(*fifth_mix, 0.0, 0.32, s, rng);
            }
            GeneratorNode::MelodicMotif {
                density,
                motif_seed,
                source_timbre_blend,
                note_decay_secs,
                tone_hz,
                glide_ms,
                ..
            } => {
                if rng.chance(0.32 * s) {
                    *motif_seed = rng.next_u64();
                }
                *density = jitter_f32(*density, 0.36, 0.78, s, rng);
                *source_timbre_blend = jitter_f32(*source_timbre_blend, 0.35, 0.72, s, rng);
                *note_decay_secs = jitter_f32(*note_decay_secs, 0.16, 0.60, s, rng);
                *tone_hz = jitter_f32(*tone_hz, 720.0, 2350.0, s, rng);
                *glide_ms = jitter_f32(*glide_ms, 0.0, 9.0, s, rng);
            }
            GeneratorNode::ChordWeaver {
                source_blend,
                warmth_hz,
                detune_cents,
                swell_ms,
                pulse_depth,
                ..
            } => {
                *source_blend = jitter_f32(*source_blend, 0.18, 0.68, s, rng);
                *warmth_hz = jitter_f32(*warmth_hz, 680.0, 3100.0, s, rng);
                *detune_cents = jitter_f32(*detune_cents, 2.0, 15.0, s, rng);
                *swell_ms = jitter_f32(*swell_ms, 35.0, 280.0, s, rng);
                *pulse_depth = jitter_f32(*pulse_depth, 0.0, 0.42, s, rng);
            }
            GeneratorNode::BassGroove {
                pattern_seed,
                cutoff_hz,
                decay_secs,
                melodic_walk,
                warmth,
                ..
            } => {
                if rng.chance(0.30 * s) {
                    *pattern_seed = rng.next_u64();
                }
                *cutoff_hz = jitter_f32(*cutoff_hz, 140.0, 460.0, s, rng);
                *decay_secs = jitter_f32(*decay_secs, 0.13, 0.44, s, rng);
                *melodic_walk = jitter_f32(*melodic_walk, 0.05, 0.65, s, rng);
                *warmth = jitter_f32(*warmth, 1.0, 1.75, s, rng);
            }
        }
    }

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
            *cutoff_hz = jitter_f32(*cutoff_hz, 780.0, 6200.0, s, rng);
            *resonance = jitter_f32(*resonance, 0.06, 0.32, s, rng);
            *lfo_depth = jitter_f32(*lfo_depth, 0.0, 0.65, s, rng);
            *env_follow = jitter_f32(*env_follow, -0.1, 0.50, s, rng);
        }
        EffectNode::TapeWarmth {
            drive,
            wow_depth_ms,
            flutter_depth_ms,
            hf_rolloff_hz,
            ..
        } => {
            *drive = jitter_f32(*drive, 1.0, 1.95, s, rng);
            *wow_depth_ms = jitter_f32(*wow_depth_ms, 0.1, 2.0, s, rng);
            *flutter_depth_ms = jitter_f32(*flutter_depth_ms, 0.04, 0.50, s, rng);
            *hf_rolloff_hz = jitter_f32(*hf_rolloff_hz, 4200.0, 14000.0, s, rng);
        }
        EffectNode::TunedComb {
            feedback,
            damping_hz,
            mix,
            ..
        } => {
            *feedback = jitter_f32(*feedback, 0.20, 0.60, s, rng);
            *damping_hz = jitter_f32(*damping_hz, 1400.0, 6000.0, s, rng);
            *mix = jitter_f32(*mix, 0.10, 0.44, s, rng);
        }
        EffectNode::TempoDelay {
            feedback,
            damping_hz,
            mix,
            ..
        } => {
            *feedback = jitter_f32(*feedback, 0.15, 0.58, s, rng);
            *damping_hz = jitter_f32(*damping_hz, 1600.0, 7200.0, s, rng);
            *mix = jitter_f32(*mix, 0.12, 0.46, s, rng);
        }
        EffectNode::FdnReverb {
            room_size,
            decay,
            damping_hz,
            shimmer_mix,
            mix,
            ..
        } => {
            *room_size = jitter_f32(*room_size, 0.60, 1.90, s, rng);
            *decay = jitter_f32(*decay, 0.30, 0.80, s, rng);
            *damping_hz = jitter_f32(*damping_hz, 2000.0, 8400.0, s, rng);
            *shimmer_mix = jitter_f32(*shimmer_mix, 0.0, 0.25, s, rng);
            *mix = jitter_f32(*mix, 0.12, 0.55, s, rng);
        }
        EffectNode::ChorusPhaser {
            rate_hz,
            depth_ms,
            feedback,
            mix,
            ..
        } => {
            *rate_hz = jitter_f32(*rate_hz, 0.1, 2.0, s, rng);
            *depth_ms = jitter_f32(*depth_ms, 1.2, 6.0, s, rng);
            *feedback = jitter_f32(*feedback, -0.30, 0.35, s, rng);
            *mix = jitter_f32(*mix, 0.15, 0.55, s, rng);
        }
        EffectNode::LoFiDecimate {
            sample_rate_div,
            bit_depth,
            post_lpf_hz,
            mix,
            ..
        } => {
            *sample_rate_div = jitter_f32(*sample_rate_div, 1.1, 3.5, s, rng);
            *bit_depth = jitter_f32(*bit_depth, 9.0, 14.0, s, rng);
            *post_lpf_hz = jitter_f32(*post_lpf_hz, 2800.0, 8500.0, s, rng);
            *mix = jitter_f32(*mix, 0.10, 0.40, s, rng);
        }
        EffectNode::SpectralTiltShift {
            tilt_db,
            smear,
            gate_floor,
            mix,
            ..
        } => {
            *tilt_db = jitter_f32(*tilt_db, -3.5, 3.5, s, rng);
            *smear = jitter_f32(*smear, 0.05, 0.65, s, rng);
            *gate_floor = jitter_f32(*gate_floor, 0.0, 0.10, s, rng);
            *mix = jitter_f32(*mix, 0.12, 0.50, s, rng);
        }
        EffectNode::StereoSculpt {
            width,
            haas_ms,
            mono_bass_hz,
            ..
        } => {
            *width = jitter_f32(*width, 0.65, 1.55, s, rng);
            *haas_ms = jitter_f32(*haas_ms, -7.0, 7.0, s, rng);
            *mono_bass_hz = jitter_f32(*mono_bass_hz, 100.0, 210.0, s, rng);
        }
        EffectNode::DynamicPump {
            depth, shape, swing, ..
        } => {
            *depth = jitter_f32(*depth, 0.12, 0.55, s, rng);
            *shape = jitter_f32(*shape, 0.65, 2.0, s, rng);
            *swing = jitter_f32(*swing, -0.08, 0.10, s, rng);
        }
        EffectNode::IterativeDrift {
            smear,
            tape_drive,
            pitch_drift_cents,
            dna_reinject,
            ..
        } => {
            *smear = jitter_f32(*smear, 0.12, 0.62, s, rng);
            *tape_drive = jitter_f32(*tape_drive, 1.05, 1.65, s, rng);
            *pitch_drift_cents = jitter_f32(*pitch_drift_cents, -10.0, 10.0, s, rng);
            *dna_reinject = jitter_f32(*dna_reinject, 0.18, 0.48, s, rng);
        }
    }
}

/// Musical recombination: cross-breeds voices & arrangement from two elite parents
/// while keeping ALL locked invariants from Parent A strictly intact.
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
    if !child.arrangement.chords_locked && rng.chance(0.45) {
        child.arrangement.chord_progression = parent_b.arrangement.chord_progression.clone();
        child.arrangement.beats_per_chord = parent_b.arrangement.beats_per_chord;
    }
    if !child.arrangement.form_locked && rng.chance(0.45) {
        child.arrangement.form = parent_b.arrangement.form;
    }

    let target_len = child.voices.len().max(4).min(5);
    for i in 0..target_len {
        if let Some(v_a) = child.voices.get(i) {
            if v_a.locked || v_a.generator_locked {
                continue;
            }
        }
        if rng.chance(0.48) && !parent_b.voices.is_empty() {
            // Strict role-matched & anti-duplicate recombination: cross Melody with Melody,
            // Harmony with Harmony, Bass with Bass, Rhythm with Rhythm, Atmosphere with Atmosphere!
            let desired_role = child
                .voices
                .get(i)
                .map(|v| v.effective_role())
                .or_else(|| first_missing_core_role(&child.voices))
                .unwrap_or(VoiceRole::Atmosphere);
            let other_kinds: Vec<&str> = child
                .voices
                .iter()
                .enumerate()
                .filter(|&(idx, _)| idx != i)
                .map(|(_, v)| v.generator_kind_name())
                .collect();
            let role_matches: Vec<&VoiceSpec> = parent_b
                .voices
                .iter()
                .filter(|vb| {
                    vb.effective_role() == desired_role
                        && !other_kinds.contains(&vb.generator_kind_name())
                })
                .collect();
            let Some(&pick_b) = rng.choose(&role_matches) else {
                continue;
            };
            let mut imported = pick_b.clone();
            imported.locked = false;
            imported.generator_locked = false;
            imported.role = Some(desired_role);
            imported.name = format!("voice_{i}");
            if i < child.voices.len() {
                child.voices[i] = imported;
            } else {
                child.voices.push(imported);
            }
        }
    }

    if rng.chance(0.5) && !parent_b.master_chain.is_empty() {
        let any_locked = child.master_chain.iter().any(|e| e.is_locked());
        if !any_locked {
            child.master_chain = parent_b.master_chain.clone();
        }
    }

    for p in &parent_b.plugins_used {
        if !child.plugins_used.contains(p) {
            child.plugins_used.push(p.clone());
        }
    }

    child.assign_deterministic_id();
    child
}
