use afterglow_core::{
    AblationProbeItem, AblationReport, CorridorMetric, EvaluationResult, Genome, Invariant,
    InvariantProposal, InvariantSource, SourceBank, TasteProfile,
};
use afterglow_dsp::{engine::render_genome, write_wav_i24, DspContext, RenderMode};
use afterglow_eval::{ArchiveEntry, BatchEvaluator, SourceReference};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

struct ProbeSpec {
    target_id: String,
    spec: String,
    label: String,
    invariant: Invariant,
    mutated_genome: Genome,
}

/// Run fast parallel counterfactual ablation on a favorite candidate ("Why does this track work?"):
/// perturbs global timing, chord progression, phrase form, each voice, each generator core, and
/// each signature effect in parallel to propose ranked structural + perceptual corridor invariants.
#[allow(clippy::too_many_arguments)]
pub fn discover_candidate_invariants(
    genome: &Genome,
    bank: &SourceBank,
    evaluator: &BatchEvaluator,
    taste: &TasteProfile,
    fast_tier: bool,
    render_ab_dir: Option<&Path>,
    top_ab_renders: usize,
) -> AblationReport {
    let render_mode = if fast_tier {
        RenderMode::FastSnip
    } else {
        RenderMode::FullSnip
    };
    let reference = SourceReference::from_source_bank(bank, evaluator, fast_tier);

    // Build counterfactual probe variants of `genome`.
    let mut specs: Vec<ProbeSpec> = Vec::new();

    // 1. Global timing (tempo + transpose) perturbation
    {
        let mut g = genome.clone();
        g.tempo_mult = if (g.tempo_mult - 1.0).abs() < 0.08 {
            0.75
        } else {
            1.0
        };
        g.pitch_transpose_semitones = if g.pitch_transpose_semitones.abs() < 0.5 {
            -5.0
        } else {
            0.0
        };
        specs.push(ProbeSpec {
            target_id: "global_timing".to_string(),
            spec: "global".to_string(),
            label: format!(
                "Global timing & tuning (x{:.2}, {:+.0}st, {:?})",
                genome.tempo_mult, genome.pitch_transpose_semitones, genome.scale_mode
            ),
            invariant: Invariant::GlobalTiming {
                tempo_mult: genome.tempo_mult,
                pitch_transpose_semitones: genome.pitch_transpose_semitones,
                scale_mode: genome.scale_mode,
            },
            mutated_genome: g,
        });
    }

    // 2. Chord progression ablation (flatten to static single tonic chord)
    {
        let mut g = genome.clone();
        g.arrangement.chord_progression = vec![0, 0, 0, 0];
        specs.push(ProbeSpec {
            target_id: "chord_progression".to_string(),
            spec: "chords".to_string(),
            label: format!(
                "Chord progression {:?} ({:.0} beats/chord)",
                genome.arrangement.chord_progression, genome.arrangement.beats_per_chord
            ),
            invariant: Invariant::ChordProgression {
                chords: genome.arrangement.chord_progression.clone(),
                beats_per_chord: genome.arrangement.beats_per_chord,
            },
            mutated_genome: g,
        });
    }

    // 3. Phrase form ablation (flatten A-A'-B-A evolution to static flat loop)
    {
        let mut g = genome.clone();
        g.arrangement.evolution_depth = 0.0;
        specs.push(ProbeSpec {
            target_id: "phrase_form".to_string(),
            spec: "form".to_string(),
            label: format!(
                "Evolving phrase form ({:?}, depth={:.2})",
                genome.arrangement.form, genome.arrangement.evolution_depth
            ),
            invariant: Invariant::PhraseFormLock {
                form: genome.arrangement.form,
            },
            mutated_genome: g,
        });
    }

    // 4. Per-voice full removal + generator-core-only vs effects-stripped probes
    for (vi, voice) in genome.voices.iter().enumerate() {
        if genome.voices.len() > 1 {
            let mut g_no_voice = genome.clone();
            g_no_voice.voices.remove(vi);
            let vlen = g_no_voice.voices.len();
            for v in &mut g_no_voice.voices {
                if let Some(sc) = v.sidechain_from {
                    if sc >= vlen {
                        v.sidechain_from = None;
                    }
                }
            }
            specs.push(ProbeSpec {
                target_id: format!("voice_{vi}"),
                spec: format!("voice:{vi}"),
                label: format!(
                    "Voice #{vi}: {} ({:?}, {:?})",
                    voice.generator_kind_name(),
                    voice.effective_role(),
                    voice.stem
                ),
                invariant: Invariant::VoiceAnchor {
                    voice_idx: vi,
                    label: voice.generator_kind_name().to_string(),
                },
                mutated_genome: g_no_voice,
            });
        }

        // Generator core probe: strip effects on this voice to distinguish core generator vs FX polish
        if !voice.chain.is_empty() {
            let mut g_dry = genome.clone();
            g_dry.voices[vi].chain.clear();
            specs.push(ProbeSpec {
                target_id: format!("gen_core_{vi}"),
                spec: format!("gen:{vi}"),
                label: format!(
                    "Generator core #{vi}: {} (freeze core, evolve FX)",
                    voice.generator_kind_name()
                ),
                invariant: Invariant::GeneratorCore {
                    voice_idx: vi,
                    generator_kind: voice.generator_kind_name().to_string(),
                    label: voice.generator_kind_name().to_string(),
                },
                mutated_genome: g_dry,
            });

            // Per-effect signature bypass probes
            for (ei, fx) in voice.chain.iter().enumerate() {
                let mut g_no_fx = genome.clone();
                g_no_fx.voices[vi].chain.remove(ei);
                specs.push(ProbeSpec {
                    target_id: format!("fx_{vi}_{ei}"),
                    spec: format!("fx:{vi}.{ei}"),
                    label: format!(
                        "Effect #{vi}.{ei}: {} on {}",
                        fx.kind_name(),
                        voice.generator_kind_name()
                    ),
                    invariant: Invariant::EffectSignature {
                        voice_idx: vi,
                        effect_idx: ei,
                        effect_kind: fx.kind_name().to_string(),
                        label: fx.kind_name().to_string(),
                    },
                    mutated_genome: g_no_fx,
                });
            }
        }
    }

    // Render baseline + ALL counterfactuals across all CPU cores in one parallel batch!
    let mut all_genomes = Vec::with_capacity(1 + specs.len());
    all_genomes.push(genome.clone());
    for s in &specs {
        all_genomes.push(s.mutated_genome.clone());
    }

    let rendered: Vec<_> = all_genomes
        .par_iter()
        .map_init(DspContext::new, |ctx, g| {
            render_genome(g, bank, render_mode, ctx)
        })
        .collect();
    let evals = evaluator.evaluate_batch(&rendered, &reference, taste);
    let base_eval = &evals[0];

    let mut probes: Vec<(AblationProbeItem, Invariant, usize)> = Vec::with_capacity(specs.len());
    for (idx, s) in specs.iter().enumerate() {
        let ev = &evals[idx + 1];
        let fitness_delta = base_eval.total_fitness - ev.total_fitness; // >0 means removing HURT fitness
        let melodic_delta = base_eval.features.melodic_motion - ev.features.melodic_motion;
        let mud_delta = ev.features.mud_ratio - base_eval.features.mud_ratio; // >0 means removing MADE IT MUDDIER
        let sonic_distance = feature_sonic_distance(base_eval, ev);

        // Importance blends fitness loss + melodic loss + sonic identity shift!
        let importance = (fitness_delta.max(0.0) * 1.45
            + melodic_delta.max(0.0) * 0.55
            + mud_delta.max(0.0) * 0.35
            + sonic_distance * 0.45)
            .clamp(0.0, 1.5);

        let verdict = if fitness_delta > 0.06 || importance > 0.28 {
            "ESSENTIAL INVARIANT (removing noticeably hurts vibe or identity)".to_string()
        } else if fitness_delta > 0.015 || sonic_distance > 0.14 {
            "KEY CONTRIBUTOR (shapes musical character)".to_string()
        } else if fitness_delta < -0.025 {
            "EXPENDABLE / IMPROVABLE (removing actually raised fitness!)".to_string()
        } else {
            "FLEXIBLE (safe to mutate freely)".to_string()
        };

        probes.push((
            AblationProbeItem {
                target_id: s.target_id.clone(),
                spec: s.spec.clone(),
                label: s.label.clone(),
                fitness_delta,
                melodic_delta,
                mud_delta,
                sonic_distance,
                importance_score: importance,
                verdict,
                wav_without: None,
            },
            s.invariant.clone(),
            idx,
        ));
    }

    // Sort highest-importance discovered invariants first!
    probes.sort_by(|a, b| b.0.importance_score.total_cmp(&a.0.importance_score));

    // Optional full-rate A/B audition WAV export so the listener can hear WITH vs WITHOUT each invariant!
    let mut baseline_wav = None;
    if let Some(ab_dir) = render_ab_dir {
        if std::fs::create_dir_all(ab_dir).is_ok() {
            let mut to_render: Vec<(String, Genome)> = Vec::new();
            to_render.push((format!("00_baseline_{}.wav", genome.id), genome.clone()));
            let render_n = top_ab_renders.min(probes.len());
            for (rank, (item, _, spec_idx)) in probes.iter().take(render_n).enumerate() {
                let fname = format!("{:02}_without_{}.wav", rank + 1, item.target_id);
                to_render.push((fname, specs[*spec_idx].mutated_genome.clone()));
            }
            let full_bufs: Vec<_> = to_render
                .par_iter()
                .map_init(DspContext::new, |ctx, (_, g)| {
                    render_genome(g, bank, RenderMode::FullSnip, ctx)
                })
                .collect();
            for (k, ((fname, _), buf)) in to_render.iter().zip(full_bufs.iter()).enumerate() {
                let out_path = ab_dir.join(fname);
                if write_wav_i24(&out_path, buf).is_ok() {
                    let s_path = out_path.to_string_lossy().to_string();
                    if k == 0 {
                        baseline_wav = Some(s_path);
                    } else if let Some((item, _, _)) = probes.get_mut(k - 1) {
                        item.wav_without = Some(s_path);
                    }
                }
            }
        }
    }

    // Build ranked InvariantProposals from top ablation discoveries + perceptual vibe corridors!
    let mut proposals: Vec<InvariantProposal> = Vec::new();
    for (item, inv, _) in &probes {
        if item.importance_score >= 0.08 && item.fitness_delta >= -0.015 {
            let conf = (item.importance_score / 0.45).clamp(0.25, 0.99);
            proposals.push(InvariantProposal {
                id: format!("inv_{}", item.target_id),
                spec: item.spec.clone(),
                invariant: inv.clone(),
                source: InvariantSource::Ablation,
                confidence: conf,
                impact_score: item.importance_score,
                title: item.label.clone(),
                explanation: format!(
                    "Ablation impact {:.3} (fit {:+.3}, melody {:+.3}, identity shift {:.2}) — {}",
                    item.importance_score,
                    item.fitness_delta,
                    item.melodic_delta,
                    item.sonic_distance,
                    item.verdict
                ),
                ab_wav_without: item.wav_without.clone(),
            });
        }
    }

    // Propose Perceptual Corridor Invariants capturing the candidate's strongest vibe qualities!
    let f = &base_eval.features;
    let c = &base_eval.coords;
    if f.melodic_motion >= 0.36 {
        let lo = (f.melodic_motion - 0.12).clamp(0.25, 0.85);
        proposals.push(InvariantProposal {
            id: "inv_corridor_melodic".to_string(),
            spec: format!("corridor:melodic_motion:{lo:.2}:1.00"),
            invariant: Invariant::Corridor {
                metric: CorridorMetric::MelodicMotion,
                min: lo,
                max: 1.0,
                label: format!("Melodic motion >= {lo:.2}"),
            },
            source: InvariantSource::Ablation,
            confidence: (f.melodic_motion * 1.15).clamp(0.4, 0.95),
            impact_score: f.melodic_motion * 0.5,
            title: format!("Perceptual Corridor: Rich Melodic Motion (>= {lo:.2})"),
            explanation: format!(
                "Baseline exhibits strong melodic contour ({:.2}); pinning this corridor keeps evolutions melodic even if DSP voices change.",
                f.melodic_motion
            ),
            ab_wav_without: None,
        });
    }
    let clean = (1.0 - f.mud_ratio).clamp(0.0, 1.0);
    if clean >= 0.66 {
        let lo = (clean - 0.08).clamp(0.58, 0.90);
        proposals.push(InvariantProposal {
            id: "inv_corridor_clean_mix".to_string(),
            spec: format!("corridor:mud_cleanliness:{lo:.2}:1.00"),
            invariant: Invariant::Corridor {
                metric: CorridorMetric::MudCleanliness,
                min: lo,
                max: 1.0,
                label: format!("Clean sculpted mix >= {lo:.2}"),
            },
            source: InvariantSource::Ablation,
            confidence: clean.clamp(0.5, 0.95),
            impact_score: clean * 0.45,
            title: format!("Perceptual Corridor: Clean Non-Boomy Mix (mud <= {:.2})", 1.0 - lo),
            explanation: format!(
                "Baseline maintains a clean 80-300 Hz pocket (mud={:.2}); pinning this prevents boomy/muddy regressions.",
                f.mud_ratio
            ),
            ab_wav_without: None,
        });
    }
    if f.phrase_return >= 0.42 {
        let lo = (f.phrase_return - 0.10).clamp(0.32, 0.85);
        proposals.push(InvariantProposal {
            id: "inv_corridor_phrase_return".to_string(),
            spec: format!("corridor:phrase_return:{lo:.2}:1.00"),
            invariant: Invariant::Corridor {
                metric: CorridorMetric::PhraseReturn,
                min: lo,
                max: 1.0,
                label: format!("Thematic A-A'-B-A return >= {lo:.2}"),
            },
            source: InvariantSource::Ablation,
            confidence: f.phrase_return.clamp(0.45, 0.92),
            impact_score: f.phrase_return * 0.42,
            title: format!("Perceptual Corridor: Evolving Theme & Return (>= {lo:.2})"),
            explanation: format!(
                "Baseline shows cohesive phrase departure & return ({:.2}); pinning keeps songs evolving back to a common theme.",
                f.phrase_return
            ),
            ab_wav_without: None,
        });
    }
    let cons = (1.0 - f.sensory_roughness).clamp(0.0, 1.0);
    if cons >= 0.72 {
        let lo = (cons - 0.08).clamp(0.62, 0.92);
        proposals.push(InvariantProposal {
            id: "inv_corridor_consonance".to_string(),
            spec: format!("corridor:sensory_consonance:{lo:.2}:1.00"),
            invariant: Invariant::Corridor {
                metric: CorridorMetric::SensoryConsonance,
                min: lo,
                max: 1.0,
                label: format!("Plomp-Levelt consonance >= {lo:.2}"),
            },
            source: InvariantSource::Ablation,
            confidence: cons.clamp(0.5, 0.95),
            impact_score: cons * 0.40,
            title: format!("Perceptual Corridor: Plomp-Levelt Consonance (>= {lo:.2})"),
            explanation: format!(
                "Baseline exhibits smooth critical-band harmonic spacing (roughness={:.2}); pinning preserves silky non-harsh harmony.",
                f.sensory_roughness
            ),
            ab_wav_without: None,
        });
    }
    let wb_lo = (c.warmth_brightness - 0.18).clamp(0.0, 0.85);
    let wb_hi = (c.warmth_brightness + 0.18).clamp(0.15, 1.0);
    proposals.push(InvariantProposal {
        id: "inv_corridor_tone".to_string(),
        spec: format!("corridor:warmth_brightness:{wb_lo:.2}:{wb_hi:.2}"),
        invariant: Invariant::Corridor {
            metric: CorridorMetric::WarmthBrightness,
            min: wb_lo,
            max: wb_hi,
            label: format!("Tonal warmth/brightness [{wb_lo:.2}..{wb_hi:.2}]"),
        },
        source: InvariantSource::Ablation,
        confidence: 0.72,
        impact_score: 0.25,
        title: format!(
            "Perceptual Corridor: Tonal Pocket [{wb_lo:.2}..{wb_hi:.2}] ({})",
            c.vibe_label()
        ),
        explanation: "Locks the spectral warmth/brightness gravity well while freeing internal DSP voices to explore.".to_string(),
        ab_wav_without: None,
    });

    proposals.sort_by(|a, b| b.impact_score.total_cmp(&a.impact_score));

    AblationReport {
        candidate_id: genome.id.clone(),
        baseline_fitness: base_eval.total_fitness,
        baseline_vibe: base_eval.coords.vibe_label(),
        baseline_recipe: genome.summary(),
        baseline_wav,
        probes: probes.into_iter().map(|(item, _, _)| item).collect(),
        proposals,
    }
}

/// Cross-favorite consensus invariant mining: finds shared tempo/scale/chord traits and
/// tight perceptual corridors shared across a set of user-loved candidates!
pub fn mine_consensus_invariants(favorites: &[&ArchiveEntry]) -> Vec<InvariantProposal> {
    if favorites.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let n = favorites.len() as f32;

    // 1. Check scale / tempo consensus
    let mut tempo_counts: HashMap<i32, usize> = HashMap::new();
    let mut chord_counts: HashMap<Vec<i8>, usize> = HashMap::new();
    for e in favorites {
        let tb = (e.genome.tempo_mult * 100.0).round() as i32;
        *tempo_counts.entry(tb).or_insert(0) += 1;
        *chord_counts
            .entry(e.genome.arrangement.chord_progression.clone())
            .or_insert(0) += 1;
    }
    if let Some((&tb, &cnt)) = tempo_counts.iter().max_by_key(|(_, &c)| c) {
        let ratio = cnt as f32 / n;
        if ratio >= 0.6 {
            let tempo = tb as f32 / 100.0;
            let sample = &favorites[0].genome;
            out.push(InvariantProposal {
                id: "consensus_timing".to_string(),
                spec: "global".to_string(),
                invariant: Invariant::GlobalTiming {
                    tempo_mult: tempo,
                    pitch_transpose_semitones: sample.pitch_transpose_semitones,
                    scale_mode: sample.scale_mode,
                },
                source: InvariantSource::Consensus,
                confidence: ratio,
                impact_score: ratio * 0.55,
                title: format!("Consensus Tempo: x{tempo:.2} ({cnt}/{} favorites)", favorites.len()),
                explanation: format!(
                    "{cnt} of {} favorite tracks share x{tempo:.2} tempo scaling.",
                    favorites.len()
                ),
                ab_wav_without: None,
            });
        }
    }
    if let Some((prog, &cnt)) = chord_counts.iter().max_by_key(|(_, &c)| c) {
        let ratio = cnt as f32 / n;
        if ratio >= 0.55 {
            out.push(InvariantProposal {
                id: "consensus_chords".to_string(),
                spec: "chords".to_string(),
                invariant: Invariant::ChordProgression {
                    chords: prog.clone(),
                    beats_per_chord: favorites[0].genome.arrangement.beats_per_chord,
                },
                source: InvariantSource::Consensus,
                confidence: ratio,
                impact_score: ratio * 0.52,
                title: format!(
                    "Consensus Chord Progression {:?} ({cnt}/{} favorites)",
                    prog,
                    favorites.len()
                ),
                explanation: "Shared harmonic progression across multiple favorite tracks."
                    .to_string(),
                ab_wav_without: None,
            });
        }
    }

    // 2. Consensus perceptual corridors across all favorites!
    let metrics = [
        (CorridorMetric::WarmthBrightness, "Shared Tonal Pocket"),
        (CorridorMetric::MelodicMotion, "Shared Melodic Activity"),
        (CorridorMetric::MudCleanliness, "Shared Mix Cleanliness"),
        (CorridorMetric::SensoryConsonance, "Shared Sensory Consonance"),
        (CorridorMetric::PhraseReturn, "Shared Thematic Return"),
    ];
    for (metric, title) in metrics {
        let vals: Vec<f32> = favorites.iter().map(|e| metric.extract(&e.eval)).collect();
        let min_v = vals.iter().copied().fold(f32::MAX, f32::min);
        let max_v = vals.iter().copied().fold(f32::MIN, f32::max);
        let spread = max_v - min_v;
        if spread <= 0.34 {
            let lo = (min_v - 0.05).clamp(0.0, 1.0);
            let hi = (max_v + 0.05).clamp(0.0, 1.0);
            let tightness = (1.0 - spread / 0.38).clamp(0.35, 0.96);
            out.push(InvariantProposal {
                id: format!("consensus_{}", metric.label()),
                spec: format!("corridor:{}:{lo:.2}:{hi:.2}", metric.label()),
                invariant: Invariant::Corridor {
                    metric,
                    min: lo,
                    max: hi,
                    label: format!("{title} [{lo:.2}..{hi:.2}]"),
                },
                source: InvariantSource::Consensus,
                confidence: tightness,
                impact_score: tightness * 0.48,
                title: format!("{title} [{lo:.2}..{hi:.2}]"),
                explanation: format!(
                    "All {} favorites cluster tightly in {} [{min_v:.2}..{max_v:.2}].",
                    favorites.len(),
                    metric.label()
                ),
                ab_wav_without: None,
            });
        }
    }

    out.sort_by(|a, b| b.impact_score.total_cmp(&a.impact_score));
    out
}

fn feature_sonic_distance(a: &EvaluationResult, b: &EvaluationResult) -> f32 {
    let va = a.features.to_normalized_array();
    let vb = b.features.to_normalized_array();
    let mut sq = 0.0f32;
    for i in 0..16 {
        let d = va[i] - vb[i];
        sq += d * d;
    }
    let mut csq = 0.0f32;
    csq += (a.coords.warmth_brightness - b.coords.warmth_brightness).powi(2);
    csq += (a.coords.groove_pulse - b.coords.groove_pulse).powi(2);
    csq += (a.coords.harmonic_clarity - b.coords.harmonic_clarity).powi(2);
    csq += (a.coords.dna_divergence - b.coords.dna_divergence).powi(2);
    ((sq / 16.0).sqrt() * 0.65 + (csq / 4.0).sqrt() * 0.35).clamp(0.0, 1.0)
}
