use afterglow_core::{Genome, Invariant, MacroPlugin, SourceBank};
use afterglow_dsp::{
    analyze_file, engine::render_genome, generate_procedural_fixture, write_wav_i24, AnalyzeConfig,
    DspContext, RenderMode,
};
use afterglow_eval::{BatchEvaluator, ComputeBackend, GravityArchive, SourceReference};
use afterglow_fuzz::{
    discover_candidate_invariants, mine_consensus_invariants, run_campaign, FuzzConfig,
    SessionState,
};
use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Auto,
    Cpu,
    Gpu,
}

impl From<BackendArg> for ComputeBackend {
    fn from(b: BackendArg) -> Self {
        match b {
            BackendArg::Auto => ComputeBackend::Auto,
            BackendArg::Cpu => ComputeBackend::Cpu,
            BackendArg::Gpu => ComputeBackend::Gpu,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "afterglow",
    version,
    about = "AudioAfterglow: deterministic parallel & GPU-accelerated evolutionary audio fuzzing & recursive invariant discovery engine"
)]
struct Cli {
    /// Emit machine-readable JSON output for AI agents and API wrappers.
    #[arg(long, global = true)]
    json: bool,

    /// Worker thread count for Rayon CPU parallelism (0 = all logical cores).
    #[arg(long, global = true, default_value_t = 0)]
    threads: usize,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Generate a 100% synthetic procedural musical test track (WAV).
    SynthFixture {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 16.0)]
        duration: f32,
        #[arg(long, default_value_t = 44100)]
        sample_rate: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Analyze 1 or N source tracks (BPM, scale, chroma, onsets, active snip window).
    Analyze {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long, default_value_t = 14.0)]
        snip_secs: f32,
        #[arg(long)]
        snip_start: Option<f32>,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
    },

    /// Run a large-scale parallel MAP-Elites evolutionary fuzzing campaign.
    Fuzz {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long)]
        session: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 16)]
        generations: u32,
        #[arg(long, default_value_t = 128)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.55)]
        intensity: f32,
        #[arg(long, default_value_t = 0.25)]
        crossover_rate: f32,
        #[arg(long, default_value_t = 3)]
        archive_bins: usize,
        #[arg(long, default_value_t = 14.0)]
        snip_secs: f32,
        #[arg(long)]
        snip_start: Option<f32>,
        /// Evaluate at full sample rate instead of 2x-downsampled Tier-1 proxy.
        #[arg(long)]
        full_rate_eval: bool,
        /// Directory of declarative .toml macro plugins.
        #[arg(long, default_value = "plugins")]
        plugins: PathBuf,
        /// Number of diverse gravity-well elites to curate and render (if --render-out set).
        #[arg(long, default_value_t = 8)]
        curate: usize,
        /// Output directory for curated 24-bit WAV audition renders.
        #[arg(long)]
        render_out: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
    },

    /// Discover why favorite candidate(s) work via counterfactual ablation & consensus mining.
    Discover {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long)]
        session: PathBuf,
        /// Comma-separated candidate IDs to analyze (defaults to rated >=7.0 favorites or top elite).
        #[arg(long, value_delimiter = ',')]
        candidates: Vec<String>,
        #[arg(long, default_value_t = 14.0)]
        snip_secs: f32,
        #[arg(long)]
        snip_start: Option<f32>,
        /// Optional output directory to render full-rate A/B audition WAVs (with vs without top invariants).
        #[arg(long)]
        render_ab: Option<PathBuf>,
        /// Number of top ablation A/B WAV comparisons to render when --render-ab is set.
        #[arg(long, default_value_t = 4)]
        top_ab: usize,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
    },

    /// Pin discovered structural & perceptual corridor invariants into a new Discovery Tree branch.
    Pin {
        #[arg(long)]
        session: PathBuf,
        /// Name for the new child branch (e.g. "melodic_hook" or "melodic_hook/lush_fx").
        #[arg(long)]
        branch: String,
        /// Parent branch ID in the Discovery Tree (defaults to "root").
        #[arg(long, default_value = "root")]
        from: String,
        /// Comma-separated seed candidate IDs to anchor this branch.
        #[arg(long, value_delimiter = ',', required = true)]
        candidates: Vec<String>,
        /// Comma-separated invariant specs: global, chords, form, voice:0, gen:1, fx:0.1,
        /// corridor:melodic, corridor:clean_mix, corridor:theme_return, or corridor:metric:min:max.
        #[arg(long, value_delimiter = ',', required = true)]
        invariants: Vec<String>,
        #[arg(long, default_value = "")]
        notes: String,
    },

    /// Recurse deeper inside a pinned Discovery Tree branch (inherits full ancestor invariant stack!).
    Recurse {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long)]
        session: PathBuf,
        /// Discovery branch ID to evolve deeper inside.
        #[arg(long)]
        branch: String,
        #[arg(long, default_value_t = 777)]
        seed: u64,
        #[arg(long, default_value_t = 14)]
        generations: u32,
        #[arg(long, default_value_t = 128)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.38)]
        intensity: f32,
        #[arg(long, default_value_t = 14.0)]
        snip_secs: f32,
        #[arg(long)]
        snip_start: Option<f32>,
        #[arg(long, default_value = "plugins")]
        plugins: PathBuf,
        #[arg(long, default_value_t = 8)]
        curate: usize,
        #[arg(long)]
        render_out: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
    },

    /// Display the Recursive Invariant Discovery Tree (branches, depths, pinned invariants & elites).
    Tree {
        #[arg(long)]
        session: PathBuf,
    },

    /// Quick direct breeding around elite parent(s) with explicit global/voice locks.
    Breed {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long)]
        session: PathBuf,
        #[arg(long, value_delimiter = ',', required = true)]
        parents: Vec<String>,
        #[arg(long)]
        lock_global: bool,
        #[arg(long, value_delimiter = ',')]
        lock_voices: Vec<usize>,
        #[arg(long, default_value_t = 777)]
        seed: u64,
        #[arg(long, default_value_t = 14)]
        generations: u32,
        #[arg(long, default_value_t = 128)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.35)]
        intensity: f32,
        #[arg(long, default_value_t = 14.0)]
        snip_secs: f32,
        #[arg(long)]
        snip_start: Option<f32>,
        #[arg(long, default_value = "plugins")]
        plugins: PathBuf,
        #[arg(long, default_value_t = 8)]
        curate: usize,
        #[arg(long)]
        render_out: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
    },

    /// Record a human listening rating (1-10) + tags/notes to steer future taste evolution.
    Rate {
        #[arg(long)]
        session: PathBuf,
        #[arg(long)]
        id: String,
        #[arg(long)]
        score: f32,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long, default_value = "")]
        notes: String,
    },

    /// Deterministically render any saved genome JSON as a snip or full-length 24-bit WAV.
    Render {
        #[arg(long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,
        #[arg(long)]
        genome: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        full_track: bool,
        #[arg(long, default_value_t = 14.0)]
        snip_secs: f32,
        #[arg(long)]
        snip_start: Option<f32>,
    },

    /// Inspect a session's discovered gravity wells, elite rankings, and taste profile.
    Inspect {
        #[arg(long)]
        session: PathBuf,
        #[arg(long, default_value = "root")]
        branch: String,
        #[arg(long, default_value_t = 12)]
        top: usize,
    },

    /// Benchmark CPU Rayon vs Metal/WebGPU batched evaluation throughput on this machine.
    Bench {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, default_value_t = 256)]
        count: usize,
        #[arg(long, default_value_t = 10.0)]
        snip_secs: f32,
    },
}

fn configure_threads(threads: usize) {
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }
}

fn load_source_bank(
    inputs: &[PathBuf],
    snip_secs: f32,
    snip_start: Option<f32>,
) -> Result<SourceBank> {
    let cfg = AnalyzeConfig {
        snip_secs,
        snip_start_secs: snip_start,
    };
    let tracks: Result<Vec<_>> = inputs
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            analyze_file(i, p, &cfg)
                .with_context(|| format!("failed to analyze source input #{}", i))
        })
        .collect();
    let bank = SourceBank::new(tracks?)?;
    Ok(bank)
}

#[derive(Serialize)]
struct CuratedItem {
    rank: usize,
    id: String,
    fitness: f32,
    musicality: f32,
    taste_bonus: f32,
    vibe: String,
    cell: [usize; 4],
    melodic_motion: f32,
    phrase_return: f32,
    mud_ratio: f32,
    dna_chroma_sim: f32,
    dna_divergence: f32,
    groove_periodicity: f32,
    harmonic_ratio: f32,
    spectral_centroid_hz: f32,
    recipe: String,
    wav_path: Option<String>,
    genome_path: String,
}

fn curate_and_render_archive(
    archive: &GravityArchive,
    session_dir: &Path,
    bank: &SourceBank,
    curate_count: usize,
    render_out: Option<&Path>,
) -> Result<Vec<CuratedItem>> {
    let curated = archive.curate_diverse(curate_count);
    let mut rendered_paths: Vec<Option<String>> = vec![None; curated.len()];

    if let Some(out_dir) = render_out {
        std::fs::create_dir_all(out_dir)?;
        let bufs: Vec<_> = curated
            .par_iter()
            .map_init(DspContext::new, |ctx, entry| {
                render_genome(&entry.genome, bank, RenderMode::FullSnip, ctx)
            })
            .collect();

        for (idx, (entry, buf)) in curated.iter().zip(bufs.iter()).enumerate() {
            let fname = format!("{:02}_{}.wav", idx + 1, entry.genome.id);
            let wav_path = out_dir.join(&fname);
            write_wav_i24(&wav_path, buf)?;
            rendered_paths[idx] = Some(wav_path.to_string_lossy().to_string());
        }
    }

    let items: Vec<CuratedItem> = curated
        .iter()
        .enumerate()
        .map(|(idx, entry)| CuratedItem {
            rank: idx + 1,
            id: entry.genome.id.clone(),
            fitness: entry.eval.total_fitness,
            musicality: entry.eval.musicality_score,
            taste_bonus: entry.eval.taste_bonus,
            vibe: entry.eval.coords.vibe_label(),
            cell: entry.cell,
            melodic_motion: entry.eval.features.melodic_motion,
            phrase_return: entry.eval.features.phrase_return,
            mud_ratio: entry.eval.features.mud_ratio,
            dna_chroma_sim: entry.eval.features.dna_chroma_sim,
            dna_divergence: entry.eval.coords.dna_divergence,
            groove_periodicity: entry.eval.features.groove_periodicity,
            harmonic_ratio: entry.eval.features.harmonic_ratio,
            spectral_centroid_hz: entry.eval.features.spectral_centroid_hz,
            recipe: entry.genome.summary(),
            wav_path: rendered_paths[idx].clone(),
            genome_path: session_dir
                .join("genomes")
                .join(format!("{}.json", entry.genome.id))
                .to_string_lossy()
                .to_string(),
        })
        .collect();

    Ok(items)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    configure_threads(cli.threads);

    match cli.command {
        Commands::SynthFixture {
            out,
            duration,
            sample_rate,
            seed,
        } => {
            let buf = generate_procedural_fixture(sample_rate, duration, seed);
            write_wav_i24(&out, &buf)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "out": out,
                        "sample_rate": buf.sample_rate,
                        "duration_secs": buf.duration_secs(),
                        "frames": buf.len(),
                        "seed": seed,
                    }))?
                );
            } else {
                println!(
                    "Generated procedural test fixture: {} ({:.1}s @ {} Hz, seed {})",
                    out.display(),
                    buf.duration_secs(),
                    buf.sample_rate,
                    seed
                );
            }
        }

        Commands::Analyze {
            input,
            snip_secs,
            snip_start,
            backend,
        } => {
            let t0 = Instant::now();
            let bank = load_source_bank(&input, snip_secs, snip_start)?;
            let evaluator = BatchEvaluator::new(backend.into());
            let reference = SourceReference::from_source_bank(&bank, &evaluator, false);
            let metas: Vec<_> = bank.tracks.iter().map(|t| &t.meta).collect();

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "elapsed_secs": t0.elapsed().as_secs_f32(),
                        "backend": evaluator.backend_label(),
                        "tracks": metas,
                        "reference": reference,
                    }))?
                );
            } else {
                println!(
                    "Analyzed {} track(s) in {:.2}s [{}]",
                    bank.len(),
                    t0.elapsed().as_secs_f32(),
                    evaluator.backend_label()
                );
                let note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
                for t in &bank.tracks {
                    let m = &t.meta;
                    let key_name = note_names[(m.key_root as usize) % 12];
                    let snip_start_s = m.snip_start_frame as f32 / m.sample_rate as f32;
                    let snip_len_s = m.snip_len_frames as f32 / m.sample_rate as f32;
                    println!(
                        "  Track #{} [fp:{}] {:.1}s @ {}Hz | BPM: {:.1} | Key: {} | Onsets: {} | Active snip: {:.1}s..{:.1}s",
                        m.id,
                        m.fingerprint,
                        m.duration_secs,
                        m.sample_rate,
                        m.bpm,
                        key_name,
                        m.onset_frames.len(),
                        snip_start_s,
                        snip_start_s + snip_len_s
                    );
                }
            }
        }

        Commands::Fuzz {
            input,
            session: session_dir,
            seed,
            generations,
            batch_size,
            intensity,
            crossover_rate,
            archive_bins,
            snip_secs,
            snip_start,
            full_rate_eval,
            plugins: plugins_dir,
            curate,
            render_out,
            backend,
        } => {
            let bank = load_source_bank(&input, snip_secs, snip_start)?;
            let plugins = MacroPlugin::load_dir(&plugins_dir);
            let evaluator = BatchEvaluator::new(backend.into());
            let mut session =
                SessionState::load_or_create(&session_dir, bank.fingerprints(), archive_bins)?;

            let cfg = FuzzConfig {
                master_seed: seed,
                generations,
                batch_size,
                mutation_intensity: intensity,
                crossover_rate,
                immigrant_rate: 0.12,
                fast_tier: !full_rate_eval,
                seed_genomes: Vec::new(),
                active_invariants: Vec::new(),
            };

            let report = run_campaign(
                &cfg,
                &bank,
                &plugins,
                &evaluator,
                &mut session.archive,
                &session.taste,
            );
            session.campaigns.push(report.clone());

            // Sync root branch stats in the Recursive Discovery Tree!
            if let Some(root) = session.discovery_tree.branches.get_mut("root") {
                root.generations_run += generations;
                root.best_candidate_id = report.best_id.clone();
                root.best_fitness = report.best_fitness;
                root.top_candidate_ids = session
                    .archive
                    .curate_diverse(curate)
                    .into_iter()
                    .map(|e| e.genome.id.clone())
                    .collect();
            }
            session.save(&session_dir)?;

            let curated = curate_and_render_archive(
                &session.archive,
                &session_dir,
                &bank,
                curate,
                render_out.as_deref(),
            )?;

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "report": report,
                        "plugins_loaded": plugins.iter().map(|p| &p.name).collect::<Vec<_>>(),
                        "curated": curated,
                    }))?
                );
            } else {
                print_campaign_summary(&report, &plugins, &curated);
            }
        }

        Commands::Discover {
            input,
            session: session_dir,
            candidates,
            snip_secs,
            snip_start,
            render_ab,
            top_ab,
            backend,
        } => {
            let t0 = Instant::now();
            let bank = load_source_bank(&input, snip_secs, snip_start)?;
            let evaluator = BatchEvaluator::new(backend.into());
            let mut session = SessionState::load(&session_dir)?;

            // Resolve target candidates: explicit IDs, or rated >=7.0 favorites, or #1 elite.
            let target_ids: Vec<String> = if !candidates.is_empty() {
                candidates
            } else {
                let rated: Vec<String> = session
                    .taste
                    .ratings
                    .iter()
                    .filter(|r| r.rating >= 7.0)
                    .map(|r| r.candidate_id.clone())
                    .collect();
                if !rated.is_empty() {
                    rated
                } else {
                    session
                        .archive
                        .curate_diverse(1)
                        .into_iter()
                        .map(|e| e.genome.id.clone())
                        .collect()
                }
            };
            if target_ids.is_empty() {
                return Err(anyhow!("no candidates found to run invariant discovery on"));
            }

            // 1. Cross-favorite consensus mining (when >= 2 favorites)
            let fav_entries: Vec<_> = target_ids
                .iter()
                .filter_map(|id| session.find_entry(id))
                .collect();
            let consensus = mine_consensus_invariants(&fav_entries);

            // 2. Parallel counterfactual ablation on each target candidate ("Why does this work?")
            let mut ablation_reports = Vec::new();
            for (idx, cid) in target_ids.iter().enumerate() {
                let genome = session.find_genome(&session_dir, cid)?;
                let ab_dir_owned = render_ab.as_ref().map(|base| {
                    if target_ids.len() == 1 {
                        base.clone()
                    } else {
                        base.join(format!("{:02}_{cid}", idx + 1))
                    }
                });
                let rep = discover_candidate_invariants(
                    &genome,
                    &bank,
                    &evaluator,
                    &session.taste,
                    true,
                    ab_dir_owned.as_deref(),
                    top_ab,
                );
                ablation_reports.push(rep);
            }

            session
                .discovery_tree
                .ablation_history
                .extend(ablation_reports.iter().cloned());
            session.save(&session_dir)?;

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "elapsed_secs": t0.elapsed().as_secs_f32(),
                        "consensus_proposals": consensus,
                        "ablation_reports": ablation_reports,
                    }))?
                );
            } else {
                println!(
                    "\n=== Recursive Invariant Discovery ({:.2}s) ===",
                    t0.elapsed().as_secs_f32()
                );
                if !consensus.is_empty() {
                    println!("\nCross-Favorite Consensus Invariants:");
                    for p in &consensus {
                        println!(
                            "  [{:.0}% conf] --invariants {}  =>  {}",
                            p.confidence * 100.0,
                            p.spec,
                            p.title
                        );
                    }
                }
                for rep in &ablation_reports {
                    println!(
                        "\nCandidate {} (fit={:.3} | {})",
                        rep.candidate_id, rep.baseline_fitness, rep.baseline_vibe
                    );
                    println!("  Recipe: {}", rep.baseline_recipe);
                    if let Some(bw) = &rep.baseline_wav {
                        println!("  Baseline WAV: {bw}");
                    }
                    println!("  Counterfactual Ablation Sensitivity (most essential first):");
                    for probe in rep.probes.iter().take(8) {
                        let ab_note = probe
                            .wav_without
                            .as_deref()
                            .map(|p| format!(" | A/B: {p}"))
                            .unwrap_or_default();
                        println!(
                            "    [{:<10}] imp={:.2} (fit {:+.3}, mel {:+.3}, shift {:.2}) | {} — {}{}",
                            probe.spec,
                            probe.importance_score,
                            probe.fitness_delta,
                            probe.melodic_delta,
                            probe.sonic_distance,
                            probe.label,
                            probe.verdict,
                            ab_note
                        );
                    }
                    println!("  Top Proposed Pinnable Invariants:");
                    for prop in rep.proposals.iter().take(6) {
                        println!(
                            "    • {:<34} ({:.0}% conf) — {}",
                            prop.spec,
                            prop.confidence * 100.0,
                            prop.title
                        );
                    }
                }
                println!(
                    "\nNext step: pin chosen invariants into a branch:\n  afterglow pin --session {} --branch <name> --candidates {} --invariants <spec1,spec2,...>",
                    session_dir.display(),
                    target_ids[0]
                );
            }
        }

        Commands::Pin {
            session: session_dir,
            branch,
            from,
            candidates,
            invariants,
            notes,
        } => {
            let mut session = SessionState::load(&session_dir)?;
            let ref_genome = session.find_genome(&session_dir, &candidates[0])?;

            let mut parsed = Vec::new();
            for spec in &invariants {
                let inv = Invariant::parse_spec(spec, Some(&ref_genome))
                    .map_err(|e| anyhow!(e))?;
                parsed.push(inv);
            }

            let created = session
                .discovery_tree
                .create_branch(branch.clone(), &from, candidates.clone(), parsed, notes)
                .map_err(|e| anyhow!(e))?
                .clone();
            let effective = session.discovery_tree.effective_invariants(&branch);
            session.save(&session_dir)?;

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "branch": created,
                        "effective_invariant_stack": effective,
                    }))?
                );
            } else {
                println!(
                    "Pinned branch '{}' (depth={}, parent='{}') anchored on [{}]",
                    created.id,
                    created.depth,
                    from,
                    candidates.join(", ")
                );
                println!("Effective inherited invariant stack ({} total):", effective.len());
                for inv in &effective {
                    println!("  • {}", inv.short_label());
                }
            }
        }

        Commands::Recurse {
            input,
            session: session_dir,
            branch,
            seed,
            generations,
            batch_size,
            intensity,
            snip_secs,
            snip_start,
            plugins: plugins_dir,
            curate,
            render_out,
            backend,
        } => {
            let bank = load_source_bank(&input, snip_secs, snip_start)?;
            let plugins = MacroPlugin::load_dir(&plugins_dir);
            let evaluator = BatchEvaluator::new(backend.into());
            let mut session = SessionState::load(&session_dir)?;

            let branch_meta = session
                .discovery_tree
                .branches
                .get(&branch)
                .cloned()
                .ok_or_else(|| anyhow!("discovery branch '{}' not found", branch))?;
            let effective_invariants = session.discovery_tree.effective_invariants(&branch);

            let mut seed_genomes = Vec::new();
            for cid in &branch_meta.seed_candidate_ids {
                let mut g = session.find_genome(&session_dir, cid)?;
                g.apply_invariants(&effective_invariants);
                g.assign_deterministic_id();
                seed_genomes.push(g);
            }

            let archive_bins = session.archive.bins_per_axis;
            let mut b_archive = session
                .branch_archives
                .remove(&branch)
                .unwrap_or_else(|| GravityArchive::new(archive_bins));

            let cfg = FuzzConfig {
                master_seed: seed,
                generations,
                batch_size,
                mutation_intensity: intensity,
                crossover_rate: 0.35,
                immigrant_rate: 0.0,
                fast_tier: true,
                seed_genomes,
                active_invariants: effective_invariants.clone(),
            };

            let report = run_campaign(
                &cfg,
                &bank,
                &plugins,
                &evaluator,
                &mut b_archive,
                &session.taste,
            );
            let curated = curate_and_render_archive(
                &b_archive,
                &session_dir,
                &bank,
                curate,
                render_out.as_deref(),
            )?;

            // Also merge branch elites into global archive for easy rating/lookup while keeping branch archive clean!
            for entry in b_archive.cells.values() {
                session
                    .archive
                    .insert(entry.genome.clone(), entry.eval.clone());
            }

            if let Some(bm) = session.discovery_tree.branches.get_mut(&branch) {
                bm.generations_run += generations;
                bm.best_candidate_id = report.best_id.clone();
                bm.best_fitness = report.best_fitness;
                bm.top_candidate_ids = curated.iter().map(|c| c.id.clone()).collect();
            }
            session.discovery_tree.active_branch_id = branch.clone();
            session.branch_archives.insert(branch.clone(), b_archive);
            session.campaigns.push(report.clone());
            session.save(&session_dir)?;

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "mode": "recurse",
                        "branch": branch,
                        "depth": branch_meta.depth,
                        "effective_invariants": effective_invariants,
                        "report": report,
                        "curated": curated,
                    }))?
                );
            } else {
                println!(
                    "Recursive Discovery on branch '{}' (depth={}, {} inherited invariants)",
                    branch,
                    branch_meta.depth,
                    effective_invariants.len()
                );
                for inv in &effective_invariants {
                    println!("  [LOCKED] {}", inv.short_label());
                }
                print_campaign_summary(&report, &plugins, &curated);
            }
        }

        Commands::Tree {
            session: session_dir,
        } => {
            let session = SessionState::load(&session_dir)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&session.discovery_tree)?);
            } else {
                println!("=== Recursive Invariant Discovery Tree ===");
                print!("{}", session.discovery_tree.format_ascii_tree());
                println!(
                    "Ablation analyses recorded: {}",
                    session.discovery_tree.ablation_history.len()
                );
            }
        }

        Commands::Breed {
            input,
            session: session_dir,
            parents,
            lock_global,
            lock_voices,
            seed,
            generations,
            batch_size,
            intensity,
            snip_secs,
            snip_start,
            plugins: plugins_dir,
            curate,
            render_out,
            backend,
        } => {
            let bank = load_source_bank(&input, snip_secs, snip_start)?;
            let plugins = MacroPlugin::load_dir(&plugins_dir);
            let evaluator = BatchEvaluator::new(backend.into());
            let mut session = SessionState::load(&session_dir)?;

            let mut seed_genomes = Vec::new();
            for pid in &parents {
                let mut g = session.find_genome(&session_dir, pid)?;
                g.lock_invariants(lock_global, &lock_voices);
                seed_genomes.push(g);
            }
            if seed_genomes.is_empty() {
                return Err(anyhow!("no valid parent genomes found"));
            }

            let cfg = FuzzConfig {
                master_seed: seed,
                generations,
                batch_size,
                mutation_intensity: intensity,
                crossover_rate: 0.35,
                immigrant_rate: 0.04,
                fast_tier: true,
                seed_genomes,
                active_invariants: Vec::new(),
            };

            let report = run_campaign(
                &cfg,
                &bank,
                &plugins,
                &evaluator,
                &mut session.archive,
                &session.taste,
            );
            session.campaigns.push(report.clone());
            session.save(&session_dir)?;

            let curated = curate_and_render_archive(
                &session.archive,
                &session_dir,
                &bank,
                curate,
                render_out.as_deref(),
            )?;

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "mode": "breed",
                        "parents": parents,
                        "lock_global": lock_global,
                        "lock_voices": lock_voices,
                        "report": report,
                        "curated": curated,
                    }))?
                );
            } else {
                println!(
                    "Recursive basin deepening from parents [{}] (lock_global={}, lock_voices={:?})",
                    parents.join(", "),
                    lock_global,
                    lock_voices
                );
                print_campaign_summary(&report, &plugins, &curated);
            }
        }

        Commands::Rate {
            session: session_dir,
            id,
            score,
            tags,
            notes,
        } => {
            let mut session = SessionState::load(&session_dir)?;
            let rec = session.record_rating(&id, score, tags, notes)?;
            session.save(&session_dir)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "recorded": rec,
                        "total_ratings": session.taste.ratings.len(),
                        "operator_biases": session.taste.operator_biases,
                    }))?
                );
            } else {
                println!(
                    "Recorded rating {:.1}/10 for {} (total ratings: {}). Updated taste profile.",
                    rec.rating,
                    rec.candidate_id,
                    session.taste.ratings.len()
                );
            }
        }

        Commands::Render {
            input,
            genome: genome_path,
            out,
            full_track,
            snip_secs,
            snip_start,
        } => {
            let t0 = Instant::now();
            let raw = std::fs::read_to_string(&genome_path)?;
            let genome: Genome = serde_json::from_str(&raw)?;
            let bank = load_source_bank(&input, snip_secs, snip_start)?;
            let mut ctx = DspContext::new();
            let mode = if full_track {
                RenderMode::FullTrack
            } else {
                RenderMode::FullSnip
            };
            let buf = render_genome(&genome, &bank, mode, &mut ctx);
            write_wav_i24(&out, &buf)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "genome_id": genome.id,
                        "mode": if full_track { "full_track" } else { "full_snip" },
                        "out": out,
                        "duration_secs": buf.duration_secs(),
                        "elapsed_secs": t0.elapsed().as_secs_f32(),
                    }))?
                );
            } else {
                println!(
                    "Rendered {} ({:.1}s, {}) to {} in {:.2}s",
                    genome.id,
                    buf.duration_secs(),
                    if full_track { "full track" } else { "snip" },
                    out.display(),
                    t0.elapsed().as_secs_f32()
                );
            }
        }

        Commands::Inspect {
            session: session_dir,
            branch,
            top,
        } => {
            let session = SessionState::load(&session_dir)?;
            let arch = session.archive_for_branch(&branch);
            let mut entries: Vec<_> = arch.cells.values().collect();
            entries.sort_by(|a, b| b.eval.total_fitness.total_cmp(&a.eval.total_fitness));
            entries.truncate(top);

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "branch": branch,
                        "cells_filled": arch.cells.len(),
                        "max_cells": arch.max_cells(),
                        "total_evaluated": arch.total_evaluated,
                        "total_passed": arch.total_passed_sanitizer,
                        "ratings_count": session.taste.ratings.len(),
                        "operator_biases": session.taste.operator_biases,
                        "top_elites": entries.iter().map(|e| serde_json::json!({
                            "id": e.genome.id,
                            "cell": e.cell,
                            "fitness": e.eval.total_fitness,
                            "vibe": e.eval.coords.vibe_label(),
                            "recipe": e.genome.summary(),
                            "features": e.eval.features,
                        })).collect::<Vec<_>>(),
                    }))?
                );
            } else {
                println!(
                    "Session Archive [branch={}]: {}/{} gravity wells | {} evaluated ({:.1}% pass) | {} ratings",
                    branch,
                    arch.cells.len(),
                    arch.max_cells(),
                    arch.total_evaluated,
                    100.0 * arch.total_passed_sanitizer as f32 / arch.total_evaluated.max(1) as f32,
                    session.taste.ratings.len()
                );
                for (i, e) in entries.iter().enumerate() {
                    println!(
                        "  #{:02} {} | fit={:.3} mel={:.2} ret={:.2} mud={:.2} | {} | {}",
                        i + 1,
                        e.genome.id,
                        e.eval.total_fitness,
                        e.eval.features.melodic_motion,
                        e.eval.features.phrase_return,
                        e.eval.features.mud_ratio,
                        e.eval.coords.vibe_label(),
                        e.genome.summary()
                    );
                }
            }
        }

        Commands::Bench {
            input,
            count,
            snip_secs,
        } => {
            let bank = if let Some(p) = input {
                load_source_bank(&[p], snip_secs, None)?
            } else {
                let synth = generate_procedural_fixture(44100, snip_secs, 123);
                let track = afterglow_dsp::analyze_buffer(
                    0,
                    synth,
                    &AnalyzeConfig {
                        snip_secs,
                        snip_start_secs: None,
                    },
                );
                SourceBank::new(vec![track])?
            };

            let plugins = MacroPlugin::load_dir(Path::new("plugins"));
            let taste = afterglow_core::TasteProfile::default();
            let fps = bank.fingerprints();
            let genomes: Vec<_> = (0..count)
                .map(|i| {
                    let mut rng =
                        afterglow_core::DeterministicRng::from_seed(99, "bench", &[i as u64]);
                    afterglow_fuzz::random_genome(
                        99,
                        1,
                        i as u64,
                        bank.len(),
                        &fps,
                        &plugins,
                        &taste,
                        &mut rng,
                    )
                })
                .collect();

            let t_dsp = Instant::now();
            let bufs: Vec<_> = genomes
                .par_iter()
                .map_init(DspContext::new, |ctx, g| {
                    render_genome(g, &bank, RenderMode::FastSnip, ctx)
                })
                .collect();
            let dsp_secs = t_dsp.elapsed().as_secs_f32();

            let cpu_eval = BatchEvaluator::new(ComputeBackend::Cpu);
            let ref_sig = SourceReference::from_source_bank(&bank, &cpu_eval, true);
            let t_cpu = Instant::now();
            let cpu_res = cpu_eval.evaluate_batch(&bufs, &ref_sig, &taste);
            let cpu_secs = t_cpu.elapsed().as_secs_f32();

            let gpu_eval = BatchEvaluator::new(ComputeBackend::Gpu);
            let (gpu_secs, max_fit_diff) = if gpu_eval.has_gpu() {
                let _ = gpu_eval.evaluate_batch(&bufs[..8.min(bufs.len())], &ref_sig, &taste);
                let t_gpu = Instant::now();
                let gpu_res = gpu_eval.evaluate_batch(&bufs, &ref_sig, &taste);
                let dt = t_gpu.elapsed().as_secs_f32();
                let max_d = cpu_res
                    .iter()
                    .zip(gpu_res.iter())
                    .map(|(a, b)| (a.total_fitness - b.total_fitness).abs())
                    .fold(0.0f32, f32::max);
                (Some(dt), Some(max_d))
            } else {
                (None, None)
            };

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "candidates": count,
                        "dsp_render_secs": dsp_secs,
                        "dsp_cands_per_sec": count as f32 / dsp_secs.max(1e-4),
                        "cpu_backend": cpu_eval.backend_label(),
                        "cpu_eval_secs": cpu_secs,
                        "gpu_backend": gpu_eval.backend_label(),
                        "gpu_eval_secs": gpu_secs,
                        "gpu_speedup_over_cpu_eval": gpu_secs.map(|g| cpu_secs / g.max(1e-5)),
                        "cpu_gpu_max_fitness_delta": max_fit_diff,
                    }))?
                );
            } else {
                println!("Benchmark ({count} candidates @ Tier-1 fast snip):");
                println!(
                    "  DSP Render (Rayon {} threads): {:.3}s ({:.1} cands/sec)",
                    rayon::current_num_threads(),
                    dsp_secs,
                    count as f32 / dsp_secs.max(1e-4)
                );
                println!("  Eval [{}]: {:.3}s", cpu_eval.backend_label(), cpu_secs);
                if let Some(g) = gpu_secs {
                    println!(
                        "  Eval [{}]: {:.3}s ({:.2}x speedup, max fitness delta: {:.5})",
                        gpu_eval.backend_label(),
                        g,
                        cpu_secs / g.max(1e-5),
                        max_fit_diff.unwrap_or(0.0)
                    );
                } else {
                    println!("  GPU backend unavailable: {}", gpu_eval.backend_label());
                }
            }
        }
    }

    Ok(())
}

fn print_campaign_summary(
    report: &afterglow_fuzz::CampaignReport,
    plugins: &[MacroPlugin],
    curated: &[CuratedItem],
) {
    println!(
        "\n=== AudioAfterglow Campaign Complete ({:.2}s | {:.1} mutants/sec) ===",
        report.elapsed_secs, report.candidates_per_sec
    );
    println!("Backend:  {}", report.backend);
    println!("Plugins:  {} loaded", plugins.len());
    println!(
        "Evaluated: {} | Sanitizer pass: {} ({:.1}%) | Gravity wells filled: {}/{} | Best fitness: {:.3}",
        report.total_evaluated,
        report.total_passed,
        report.pass_rate * 100.0,
        report.archive_cells_filled,
        report.archive_max_cells,
        report.best_fitness
    );
    if !report.reject_counts.is_empty() {
        let rej: Vec<String> = report
            .reject_counts
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("Void rejects: {}", rej.join(", "));
    }
    println!("\nCurated Diverse Gravity Wells:");
    for item in curated {
        println!(
            "  #{:02} {} | fit={:.3} mel={:.2} ret={:.2} mud={:.2} | {} | {}",
            item.rank,
            item.id,
            item.fitness,
            item.melodic_motion,
            item.phrase_return,
            item.mud_ratio,
            item.vibe,
            item.recipe
        );
        if let Some(w) = &item.wav_path {
            println!("      WAV: {w}");
        }
    }
}
