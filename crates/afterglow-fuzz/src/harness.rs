use crate::mutate::{crossover_genomes, mutate_genome, random_genome};
use afterglow_core::{
    DeterministicRng, EvaluationResult, Genome, Invariant, MacroPlugin, RejectReason, SourceBank,
    TasteProfile, VoiceRole,
};
use afterglow_dsp::{engine::render_genome, DspContext, RenderMode};
use afterglow_eval::{BatchEvaluator, GravityArchive, SourceReference};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FuzzConfig {
    pub master_seed: u64,
    pub generations: u32,
    pub batch_size: usize,
    pub mutation_intensity: f32,
    pub crossover_rate: f32,
    pub immigrant_rate: f32,
    pub fast_tier: bool,
    pub seed_genomes: Vec<Genome>,
    /// Active stack of structural & perceptual corridor invariants (used in Recursive Discovery).
    #[serde(default)]
    pub active_invariants: Vec<Invariant>,
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self {
            master_seed: 42,
            generations: 16,
            batch_size: 128,
            mutation_intensity: 0.55,
            crossover_rate: 0.25,
            immigrant_rate: 0.12,
            fast_tier: true,
            seed_genomes: Vec::new(),
            active_invariants: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStat {
    pub generation: u32,
    pub evaluated: usize,
    pub passed: usize,
    pub improvements: usize,
    pub cells_filled: usize,
    pub best_fitness: f32,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CampaignReport {
    pub master_seed: u64,
    pub backend: String,
    pub total_evaluated: u64,
    pub total_passed: u64,
    pub pass_rate: f32,
    pub total_improvements: u64,
    pub archive_cells_filled: usize,
    pub archive_max_cells: usize,
    pub best_fitness: f32,
    pub best_id: Option<String>,
    pub elapsed_secs: f32,
    pub candidates_per_sec: f32,
    pub reject_counts: BTreeMap<String, u64>,
    pub generations: Vec<GenerationStat>,
}

/// Run a deterministic, multi-core + GPU-accelerated MAP-Elites evolutionary fuzzing campaign.
#[allow(clippy::too_many_arguments)]
pub fn run_campaign(
    cfg: &FuzzConfig,
    bank: &SourceBank,
    plugins: &[MacroPlugin],
    evaluator: &BatchEvaluator,
    archive: &mut GravityArchive,
    taste: &TasteProfile,
) -> CampaignReport {
    let start_all = Instant::now();
    let render_mode = if cfg.fast_tier {
        RenderMode::FastSnip
    } else {
        RenderMode::FullSnip
    };

    let reference = SourceReference::from_source_bank(bank, evaluator, cfg.fast_tier);
    let fingerprints = bank.fingerprints();
    let num_sources = bank.len();

    let mut total_eval = 0u64;
    let mut total_pass = 0u64;
    let mut total_imp = 0u64;
    let mut reject_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut gen_stats = Vec::with_capacity(cfg.generations as usize);

    let has_structural_locks = cfg
        .active_invariants
        .iter()
        .any(|inv| !matches!(inv, Invariant::Corridor { .. }));

    // Ensure all seed genomes strictly carry any active structural invariants!
    let mut locked_seeds = cfg.seed_genomes.clone();
    for s in &mut locked_seeds {
        s.apply_invariants(&cfg.active_invariants);
    }

    if !locked_seeds.is_empty() {
        let seed_bufs: Vec<_> = locked_seeds
            .par_iter()
            .map_init(DspContext::new, |ctx, g| {
                render_genome(g, bank, render_mode, ctx)
            })
            .collect();
        let seed_evals = evaluator.evaluate_batch_with_invariants(
            &seed_bufs,
            &reference,
            taste,
            &cfg.active_invariants,
        );
        for (g, mut ev) in locked_seeds.iter().cloned().zip(seed_evals.into_iter()) {
            apply_ensemble_cohesion_shaping(&g, &mut ev, has_structural_locks);
            archive.insert(g, ev);
        }
    }

    let start_gen = archive
        .cells
        .values()
        .map(|e| e.genome.generation)
        .max()
        .unwrap_or(0);

    for g_offset in 0..cfg.generations {
        let gen_num = start_gen + g_offset + 1;
        let gen_start = Instant::now();

        let mut candidates = Vec::with_capacity(cfg.batch_size);
        let mut sel_rng = DeterministicRng::from_seed(
            cfg.master_seed,
            "generation_selection",
            &[gen_num as u64],
        );

        for c_idx in 0..cfg.batch_size {
            let mut cand_rng = DeterministicRng::from_seed(
                cfg.master_seed,
                "candidate_build",
                &[gen_num as u64, c_idx as u64],
            );

            let mut genome = if archive.cells.is_empty()
                || (g_offset == 0 && locked_seeds.is_empty())
                || (locked_seeds.is_empty() && cand_rng.chance(cfg.immigrant_rate))
            {
                random_genome(
                    cfg.master_seed,
                    gen_num,
                    c_idx as u64,
                    num_sources,
                    &fingerprints,
                    plugins,
                    taste,
                    &mut cand_rng,
                )
            } else if !locked_seeds.is_empty() && cand_rng.chance(0.45) {
                let p = &locked_seeds[cand_rng.range_usize(0, locked_seeds.len())];
                if locked_seeds.len() >= 2 && cand_rng.chance(cfg.crossover_rate) {
                    let p2 = &locked_seeds[cand_rng.range_usize(0, locked_seeds.len())];
                    let crossed = crossover_genomes(p, p2, gen_num, c_idx as u64, &mut cand_rng);
                    mutate_genome(
                        &crossed,
                        gen_num,
                        c_idx as u64,
                        num_sources,
                        plugins,
                        cfg.mutation_intensity * 0.75,
                        taste,
                        &mut cand_rng,
                    )
                } else {
                    mutate_genome(
                        p,
                        gen_num,
                        c_idx as u64,
                        num_sources,
                        plugins,
                        cfg.mutation_intensity,
                        taste,
                        &mut cand_rng,
                    )
                }
            } else if archive.cells.len() >= 2 && cand_rng.chance(cfg.crossover_rate) {
                let pa = archive.select_parent(&mut sel_rng).unwrap();
                let pb = archive.select_parent(&mut sel_rng).unwrap();
                let crossed = crossover_genomes(&pa, &pb, gen_num, c_idx as u64, &mut cand_rng);
                mutate_genome(
                    &crossed,
                    gen_num,
                    c_idx as u64,
                    num_sources,
                    plugins,
                    cfg.mutation_intensity * 0.65,
                    taste,
                    &mut cand_rng,
                )
            } else {
                let pa = archive.select_parent(&mut sel_rng).unwrap();
                mutate_genome(
                    &pa,
                    gen_num,
                    c_idx as u64,
                    num_sources,
                    plugins,
                    cfg.mutation_intensity,
                    taste,
                    &mut cand_rng,
                )
            };

            if !cfg.active_invariants.is_empty() {
                genome.apply_invariants(&cfg.active_invariants);
                genome.assign_deterministic_id();
            }
            candidates.push(genome);
        }

        let rendered_buffers: Vec<_> = candidates
            .par_iter()
            .map_init(DspContext::new, |ctx, g| {
                render_genome(g, bank, render_mode, ctx)
            })
            .collect();

        let evals = evaluator.evaluate_batch_with_invariants(
            &rendered_buffers,
            &reference,
            taste,
            &cfg.active_invariants,
        );

        let mut gen_passed = 0usize;
        let mut gen_imp = 0usize;
        for (genome, mut eval) in candidates.into_iter().zip(evals.into_iter()) {
            total_eval += 1;
            if eval.sanitizer.passed {
                gen_passed += 1;
                total_pass += 1;
                apply_ensemble_cohesion_shaping(&genome, &mut eval, has_structural_locks);
                if archive.insert(genome, eval) {
                    gen_imp += 1;
                    total_imp += 1;
                }
            } else {
                for reason in &eval.sanitizer.reasons {
                    let key = reject_label(*reason).to_string();
                    *reject_counts.entry(key).or_insert(0) += 1;
                }
                archive.total_evaluated += 1;
            }
        }

        let best_fit = archive
            .cells
            .values()
            .map(|e| e.eval.total_fitness)
            .fold(0.0f32, f32::max);

        gen_stats.push(GenerationStat {
            generation: gen_num,
            evaluated: cfg.batch_size,
            passed: gen_passed,
            improvements: gen_imp,
            cells_filled: archive.cells.len(),
            best_fitness: best_fit,
            elapsed_ms: gen_start.elapsed().as_millis() as u64,
        });
    }

    let elapsed = start_all.elapsed().as_secs_f32().max(1e-4);
    let best_entry = archive
        .cells
        .values()
        .max_by(|a, b| a.eval.total_fitness.total_cmp(&b.eval.total_fitness));

    CampaignReport {
        master_seed: cfg.master_seed,
        backend: evaluator.backend_label().to_string(),
        total_evaluated: total_eval,
        total_passed: total_pass,
        pass_rate: total_pass as f32 / total_eval.max(1) as f32,
        total_improvements: total_imp,
        archive_cells_filled: archive.cells.len(),
        archive_max_cells: archive.max_cells(),
        best_fitness: best_entry.map(|e| e.eval.total_fitness).unwrap_or(0.0),
        best_id: best_entry.map(|e| e.genome.id.clone()),
        elapsed_secs: elapsed,
        candidates_per_sec: total_eval as f32 / elapsed,
        reject_counts,
        generations: gen_stats,
    }
}

/// Reward complete, well-rounded multi-role full-band ensembles (Melody + Harmony + Bass + Rhythm
/// + optional Atmosphere/2nd Harmony) and discourage degenerate single-generator clones (e.g. 3x
/// identical pads) while leaving explicitly locked invariant experiments untouched.
fn apply_ensemble_cohesion_shaping(
    genome: &Genome,
    eval: &mut EvaluationResult,
    has_structural_locks: bool,
) {
    if !eval.sanitizer.passed || has_structural_locks {
        return;
    }
    let has_mel = genome
        .voices
        .iter()
        .any(|v| v.effective_role() == VoiceRole::Melody);
    let has_harm = genome
        .voices
        .iter()
        .any(|v| v.effective_role() == VoiceRole::Harmony);
    let has_bass = genome
        .voices
        .iter()
        .any(|v| v.effective_role() == VoiceRole::Bass);
    let has_rhythm = genome
        .voices
        .iter()
        .any(|v| v.effective_role() == VoiceRole::Rhythm);
    let core_roles =
        (has_mel as usize) + (has_harm as usize) + (has_bass as usize) + (has_rhythm as usize);

    let mut gen_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for v in &genome.voices {
        *gen_counts.entry(v.generator_kind_name()).or_insert(0) += 1;
    }
    let max_dup = gen_counts.values().copied().max().unwrap_or(0);

    let role_mult = match core_roles {
        4 => 1.0,
        3 => 0.90,
        2 => 0.78,
        _ => 0.64,
    };
    let dup_mult = match max_dup {
        0 | 1 => 1.0,
        2 => 0.85,
        _ => 0.68,
    };
    let full_band_bonus = if core_roles == 4 && max_dup == 1 {
        if genome.voices.len() >= 5 {
            0.055
        } else {
            0.040
        }
    } else {
        0.0
    };

    eval.total_fitness = ((eval.total_fitness * role_mult * dup_mult) + full_band_bonus).max(0.0);
}

fn reject_label(r: RejectReason) -> &'static str {
    match r {
        RejectReason::NonFiniteSamples => "non_finite",
        RejectReason::SilentOutput => "silent",
        RejectReason::SevereClipping => "clipping",
        RejectReason::ExcessiveDcOffset => "dc_offset",
        RejectReason::PhaseCollapse => "phase_collapse",
        RejectReason::ResonantScreech => "resonant_screech",
        RejectReason::HarshFatigue => "harsh_fatigue",
        RejectReason::DeadDynamics => "dead_dynamics",
        RejectReason::BroadbandNoise => "broadband_noise",
        RejectReason::ExcessiveMudBoom => "mud_boom",
    }
}
