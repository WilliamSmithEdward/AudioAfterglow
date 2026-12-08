use afterglow_core::{
    DeterministicRng, MacroPlugin, RejectReason, SourceBank, StereoBuffer, TasteProfile,
};
use afterglow_dsp::{
    analyze_buffer, engine::render_genome, generate_procedural_fixture, AnalyzeConfig, DspContext,
    RenderMode,
};
use afterglow_eval::{BatchEvaluator, ComputeBackend, GravityArchive, SourceReference};
use afterglow_fuzz::{mutate_genome, random_genome, run_campaign, FuzzConfig};
use std::path::Path;

fn make_test_bank(num_tracks: usize) -> SourceBank {
    let cfg = AnalyzeConfig {
        snip_secs: 4.0,
        snip_start_secs: Some(0.0),
    };
    let tracks = (0..num_tracks)
        .map(|i| {
            let buf = generate_procedural_fixture(22050, 4.0, 100 + i as u64);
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
        plugins.len() >= 4,
        "expected at least 4 valid starter TOML plugins, got {}",
        plugins.len()
    );
    for p in &plugins {
        assert!(!p.voices.is_empty(), "plugin {} has no voices", p.name);
    }
}

#[test]
fn parallel_fuzzing_is_bit_deterministic() {
    let bank = make_test_bank(1);
    let plugins = MacroPlugin::load_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins"));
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

    // Verify full SessionState JSON serialization round-trip!
    let mut sess = afterglow_fuzz::SessionState::new(bank.fingerprints(), 3);
    sess.archive = arch1.clone();
    sess.campaigns.push(rep1);
    let encoded = serde_json::to_string(&sess).expect("session must serialize to JSON");
    let decoded: afterglow_fuzz::SessionState =
        serde_json::from_str(&encoded).expect("session must deserialize from JSON");
    assert_eq!(decoded.archive.cells.len(), arch1.cells.len());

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
fn invariant_locking_preserves_locked_voices_and_globals() {
    let bank = make_test_bank(1);
    let taste = TasteProfile::default();
    let mut rng = DeterministicRng::from_seed(55, "lock_test", &[]);
    let mut parent = random_genome(55, 1, 0, 1, &bank.fingerprints(), &[], &taste, &mut rng);
    parent.lock_invariants(true, &[0]);

    let orig_tempo = parent.tempo_mult;
    let orig_scale = parent.scale_mode;
    let orig_voice0_json = serde_json::to_string(&parent.voices[0]).unwrap();

    for i in 0..20 {
        let child = mutate_genome(&parent, 2, i, 1, &[], 0.9, &taste, &mut rng);
        assert_eq!(child.tempo_mult, orig_tempo);
        assert_eq!(child.scale_mode, orig_scale);
        assert_eq!(
            serde_json::to_string(&child.voices[0]).unwrap(),
            orig_voice0_json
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
