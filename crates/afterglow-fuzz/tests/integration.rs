use afterglow_core::{
    DeterministicRng, DiscoveryTree, Invariant, MacroPlugin, RejectReason, SourceBank,
    StereoBuffer, TasteProfile,
};
use afterglow_dsp::{
    analyze_buffer, engine::render_genome, generate_procedural_fixture, AnalyzeConfig, DspContext,
    RenderMode,
};
use afterglow_eval::{BatchEvaluator, ComputeBackend, GravityArchive, SourceReference};
use afterglow_fuzz::{
    discover_candidate_invariants, mutate_genome, random_genome, run_campaign, FuzzConfig,
    SessionState,
};
use std::path::Path;

fn make_test_bank(num_tracks: usize) -> SourceBank {
    let cfg = AnalyzeConfig {
        snip_secs: 6.0,
        snip_start_secs: Some(0.0),
    };
    let tracks = (0..num_tracks)
        .map(|i| {
            let buf = generate_procedural_fixture(22050, 6.0, 100 + i as u64);
            analyze_buffer(i, buf, &cfg)
        })
        .collect();
    SourceBank::new(tracks).expect("valid bank")
}

#[test]
fn plugins_directory_parses_cleanly() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins");
    let plugins = MacroPlugin::load_dir(&root);
    assert!(
        plugins.len() >= 7,
        "expected at least 7 valid TOML plugins (including melodic suite), got {}",
        plugins.len()
    );
    for p in &plugins {
        assert!(!p.voices.is_empty(), "plugin {} has no voices", p.name);
    }
}

#[test]
fn parallel_fuzzing_is_bit_deterministic() {
    let bank = make_test_bank(1);
    let plugins =
        MacroPlugin::load_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins"));
    let evaluator = BatchEvaluator::new(ComputeBackend::Cpu);
    let taste = TasteProfile::default();

    let cfg = FuzzConfig {
        master_seed: 20261207,
        generations: 3,
        batch_size: 16,
        mutation_intensity: 0.5,
        crossover_rate: 0.25,
        immigrant_rate: 0.1,
        fast_tier: true,
        seed_genomes: Vec::new(),
        active_invariants: Vec::new(),
    };

    let mut arch1 = GravityArchive::new(3);
    let rep1 = run_campaign(&cfg, &bank, &plugins, &evaluator, &mut arch1, &taste);

    let mut arch2 = GravityArchive::new(3);
    let rep2 = run_campaign(&cfg, &bank, &plugins, &evaluator, &mut arch2, &taste);

    assert_eq!(rep1.best_id, rep2.best_id);
    assert_eq!(arch1.cells.len(), arch2.cells.len());
    assert!(arch1.cells.len() >= 2, "should populate multiple gravity wells");

    let keys1: Vec<_> = arch1.cells.keys().cloned().collect();
    let keys2: Vec<_> = arch2.cells.keys().cloned().collect();
    assert_eq!(keys1, keys2);

    // Verify full SessionState JSON serialization round-trip (including DiscoveryTree)!
    let mut sess = SessionState::new(bank.fingerprints(), 3);
    sess.archive = arch1.clone();
    sess.campaigns.push(rep1);
    let encoded = serde_json::to_string(&sess).expect("session must serialize to JSON");
    let decoded: SessionState =
        serde_json::from_str(&encoded).expect("session must deserialize from JSON");
    assert_eq!(decoded.archive.cells.len(), arch1.cells.len());
    assert!(decoded.discovery_tree.branches.contains_key("root"));

    // Verify rendered PCM samples of the #1 elite are 100% bit-identical!
    let top1 = &arch1.curate_diverse(1)[0].genome;
    let top2 = &arch2.curate_diverse(1)[0].genome;
    assert_eq!(top1.id, top2.id);

    let mut ctx1 = DspContext::new();
    let mut ctx2 = DspContext::new();
    let buf1 = render_genome(top1, &bank, RenderMode::FullSnip, &mut ctx1);
    let buf2 = render_genome(top2, &bank, RenderMode::FullSnip, &mut ctx2);
    assert_eq!(buf1.left, buf2.left);
    assert_eq!(buf1.right, buf2.right);
}

#[test]
fn invariant_locking_preserves_locked_voices_generators_and_arrangements() {
    let bank = make_test_bank(1);
    let taste = TasteProfile::default();
    let mut rng = DeterministicRng::from_seed(55, "lock_test", &[]);
    let mut parent = random_genome(55, 1, 0, 1, &bank.fingerprints(), &[], &taste, &mut rng);

    let invs = vec![
        Invariant::parse_spec("global", Some(&parent)).unwrap(),
        Invariant::parse_spec("chords", Some(&parent)).unwrap(),
        Invariant::parse_spec("form", Some(&parent)).unwrap(),
        Invariant::parse_spec("voice:0", Some(&parent)).unwrap(),
        Invariant::parse_spec("gen:1", Some(&parent)).unwrap(),
    ];
    parent.apply_invariants(&invs);

    let orig_tempo = parent.tempo_mult;
    let orig_scale = parent.scale_mode;
    let orig_chords = parent.arrangement.chord_progression.clone();
    let orig_form = parent.arrangement.form;
    let orig_voice0_json = serde_json::to_string(&parent.voices[0]).unwrap();
    let orig_gen1_json = serde_json::to_string(&parent.voices[1].generator).unwrap();

    for i in 0..24 {
        let child = mutate_genome(&parent, 2, i, 1, &[], 0.9, &taste, &mut rng);
        assert_eq!(child.tempo_mult, orig_tempo);
        assert_eq!(child.scale_mode, orig_scale);
        assert_eq!(child.arrangement.chord_progression, orig_chords);
        assert_eq!(child.arrangement.form, orig_form);
        assert_eq!(
            serde_json::to_string(&child.voices[0]).unwrap(),
            orig_voice0_json
        );
        assert_eq!(
            serde_json::to_string(&child.voices[1].generator).unwrap(),
            orig_gen1_json
        );
    }
}

#[test]
fn recursive_invariant_discovery_end_to_end() {
    let bank = make_test_bank(1);
    let plugins =
        MacroPlugin::load_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins"));
    let evaluator = BatchEvaluator::new(ComputeBackend::Cpu);
    let taste = TasteProfile::default();

    // 1. Initial broad fuzzing at depth 0
    let mut root_arch = GravityArchive::new(3);
    let root_cfg = FuzzConfig {
        master_seed: 909,
        generations: 2,
        batch_size: 16,
        fast_tier: true,
        ..Default::default()
    };
    run_campaign(&root_cfg, &bank, &plugins, &evaluator, &mut root_arch, &taste);
    let fav = root_arch.curate_diverse(1)[0].genome.clone();

    // 2. Automated counterfactual ablation ("Why does this track work?")
    let report =
        discover_candidate_invariants(&fav, &bank, &evaluator, &taste, true, None, 0);
    assert!(report.probes.len() >= 4, "expected counterfactual probes");
    assert!(
        !report.proposals.is_empty(),
        "expected proposed structural/corridor invariants"
    );

    // 3. Pin Depth-1 branch and Depth-2 grandchild branch verifying ancestor inheritance!
    let mut tree = DiscoveryTree::new_root();
    let inv_d1 = vec![
        Invariant::parse_spec("chords", Some(&fav)).unwrap(),
        Invariant::parse_spec("corridor:clean_mix", Some(&fav)).unwrap(),
    ];
    tree.create_branch(
        "melodic_basin".to_string(),
        "root",
        vec![fav.id.clone()],
        inv_d1,
        "Depth-1 clean melodic branch".to_string(),
    )
    .unwrap();

    let inv_d2 = vec![Invariant::parse_spec("voice:0", Some(&fav)).unwrap()];
    tree.create_branch(
        "melodic_basin/locked_lead".to_string(),
        "melodic_basin",
        vec![fav.id.clone()],
        inv_d2,
        "Depth-2 locked lead".to_string(),
    )
    .unwrap();

    let inherited = tree.effective_invariants("melodic_basin/locked_lead");
    assert_eq!(inherited.len(), 3, "should inherit Depth-1 + Depth-2 invariants");
    let ascii = tree.format_ascii_tree();
    assert!(ascii.contains("melodic_basin"));
    assert!(ascii.contains("melodic_basin/locked_lead"));

    // 4. Recurse strictly inside the Depth-2 inherited invariant stack!
    let mut child_arch = GravityArchive::new(3);
    let rec_cfg = FuzzConfig {
        master_seed: 1010,
        generations: 2,
        batch_size: 12,
        mutation_intensity: 0.45,
        crossover_rate: 0.35,
        immigrant_rate: 0.0,
        fast_tier: true,
        seed_genomes: vec![fav.clone()],
        active_invariants: inherited,
    };
    let rec_rep = run_campaign(&rec_cfg, &bank, &plugins, &evaluator, &mut child_arch, &taste);
    assert!(rec_rep.total_passed > 0);
    for entry in child_arch.cells.values() {
        assert_eq!(
            entry.genome.arrangement.chord_progression,
            fav.arrangement.chord_progression
        );
        assert_eq!(
            entry.genome.voices[0].generator_kind_name(),
            fav.voices[0].generator_kind_name()
        );
    }
}

#[test]
fn ear_sanitizers_reject_void_signals() {
    let bank = make_test_bank(1);
    let evaluator = BatchEvaluator::new(ComputeBackend::Cpu);
    let reference = SourceReference::from_source_bank(&bank, &evaluator, false);
    let taste = TasteProfile::default();

    // 1. Silence
    let silent = StereoBuffer::silence(22050, 22050);
    let res_s = evaluator.evaluate_one(&silent, &reference, &taste);
    assert!(!res_s.sanitizer.passed);
    assert!(res_s.sanitizer.reasons.contains(&RejectReason::SilentOutput));

    // 2. Pure narrowband piercing screech at 3500 Hz
    let mut screech = StereoBuffer::silence(22050, 22050);
    for i in 0..screech.len() {
        let s = (std::f32::consts::TAU * 3500.0 * i as f32 / 22050.0).sin() * 0.7;
        screech.left[i] = s;
        screech.right[i] = s;
    }
    let res_sc = evaluator.evaluate_one(&screech, &reference, &taste);
    assert!(!res_sc.sanitizer.passed);
    assert!(
        res_sc.sanitizer.reasons.contains(&RejectReason::ResonantScreech)
            || res_sc.sanitizer.reasons.contains(&RejectReason::HarshFatigue),
        "expected screech/fatigue reject, got {:?}",
        res_sc.sanitizer.reasons
    );

    // 3. Pure harsh broadband white noise
    let mut rng = DeterministicRng::from_seed(99, "noise", &[]);
    let mut noise = StereoBuffer::silence(22050, 22050);
    for i in 0..noise.len() {
        noise.left[i] = (rng.f32() * 2.0 - 1.0) * 0.6;
        noise.right[i] = (rng.f32() * 2.0 - 1.0) * 0.6;
    }
    let res_n = evaluator.evaluate_one(&noise, &reference, &taste);
    assert!(!res_n.sanitizer.passed);
    assert!(res_n.sanitizer.reasons.contains(&RejectReason::BroadbandNoise));

    // 4. Anti-phase collapse
    let mut anti = bank.get(0).snip_stems.full.clone();
    for x in &mut anti.right {
        *x = -*x;
    }
    let res_p = evaluator.evaluate_one(&anti, &reference, &taste);
    assert!(!res_p.sanitizer.passed);
    assert!(res_p.sanitizer.reasons.contains(&RejectReason::PhaseCollapse));
}

#[test]
fn multi_track_source_bank_runs_end_to_end() {
    let bank = make_test_bank(2);
    let evaluator = BatchEvaluator::new(ComputeBackend::Cpu);
    let taste = TasteProfile::default();
    let cfg = FuzzConfig {
        master_seed: 77,
        generations: 2,
        batch_size: 8,
        fast_tier: true,
        ..Default::default()
    };
    let mut archive = GravityArchive::new(3);
    let report = run_campaign(&cfg, &bank, &[], &evaluator, &mut archive, &taste);
    assert_eq!(report.total_evaluated, 16);
    assert!(report.total_passed > 0);
}

#[test]
fn plomp_levelt_roughness_separates_consonant_intervals_from_low_beating() {
    let bank = make_test_bank(1);
    let evaluator = BatchEvaluator::new(ComputeBackend::Cpu);
    let reference = SourceReference::from_source_bank(&bank, &evaluator, false);
    let taste = TasteProfile::default();
    let sr = 22050usize;

    // 1. Consonant open fifth of complex harmonic tones (C4 = 261.63 Hz + G4 = 392.00 Hz)
    let mut consonant = StereoBuffer::silence(sr as u32, sr);
    for i in 0..sr {
        let t = i as f32 / sr as f32;
        let mut s = 0.0f32;
        for h in 1..=5 {
            let amp = 0.22 / h as f32;
            s += amp * (std::f32::consts::TAU * 261.63 * h as f32 * t).sin();
            s += amp * (std::f32::consts::TAU * 392.00 * h as f32 * t).sin();
        }
        consonant.left[i] = s;
        consonant.right[i] = s;
    }
    let res_cons = evaluator.evaluate_one(&consonant, &reference, &taste);

    // 2. Dissonant minor-second clash of complex harmonic tones (A4 = 440 Hz + Bb4 = 466.16 Hz)
    // whose upper partials collide directly inside human critical bandwidths!
    let mut rough = StereoBuffer::silence(sr as u32, sr);
    for i in 0..sr {
        let t = i as f32 / sr as f32;
        let mut s = 0.0f32;
        for h in 1..=5 {
            let amp = 0.22 / h as f32;
            s += amp * (std::f32::consts::TAU * 440.0 * h as f32 * t).sin();
            s += amp * (std::f32::consts::TAU * 466.16 * h as f32 * t).sin();
        }
        rough.left[i] = s;
        rough.right[i] = s;
    }
    let res_rough = evaluator.evaluate_one(&rough, &reference, &taste);

    assert!(
        res_rough.features.sensory_roughness > res_cons.features.sensory_roughness + 0.12,
        "expected Plomp-Levelt roughness ({:.3}) to exceed consonant open fifth ({:.3})",
        res_rough.features.sensory_roughness,
        res_cons.features.sensory_roughness
    );
}

#[test]
fn full_band_roles_and_no_generator_spam_preserved_across_evolution() {
    use afterglow_core::{DeterministicRng, VoiceRole};
    use afterglow_fuzz::{crossover_genomes, mutate_genome, random_genome};
    use std::collections::BTreeMap;

    let taste = TasteProfile::default();
    let fps = vec!["fp0".to_string()];
    let mut rng = DeterministicRng::from_seed(9090, "band_integrity_test", &[]);

    let assert_complete_band = |g: &afterglow_core::Genome, ctx: &str| {
        for role in [
            VoiceRole::Melody,
            VoiceRole::Harmony,
            VoiceRole::Bass,
            VoiceRole::Rhythm,
        ] {
            assert!(
                g.voices.iter().any(|v| v.effective_role() == role),
                "{ctx}: missing core role {role:?} in voices {:?}",
                g.voices
                    .iter()
                    .map(|v| (v.effective_role(), v.generator_kind_name()))
                    .collect::<Vec<_>>()
            );
        }
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for v in &g.voices {
            *counts.entry(v.generator_kind_name()).or_insert(0) += 1;
        }
        let max_dup = counts.values().copied().max().unwrap_or(0);
        assert!(
            max_dup <= 1,
            "{ctx}: duplicate generator spam detected: {counts:?}"
        );
    };

    let mut parent_a = random_genome(9090, 0, 0, 1, &fps, &[], &taste, &mut rng);
    let parent_b = random_genome(9090, 0, 1, 1, &fps, &[], &taste, &mut rng);
    assert_complete_band(&parent_a, "random_genome_a");
    assert_complete_band(&parent_b, "random_genome_b");

    for step in 1..=30u32 {
        parent_a = mutate_genome(&parent_a, step, step as u64, 1, &[], 0.85, &taste, &mut rng);
        assert_complete_band(&parent_a, &format!("mutate_step_{step}"));
    }

    for step in 1..=15u32 {
        let child = crossover_genomes(&parent_a, &parent_b, 31, step as u64, &mut rng);
        assert_complete_band(&child, &format!("crossover_{step}"));
    }
}
