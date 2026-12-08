use afterglow_core::{DeterministicRng, StereoBuffer};
use std::f32::consts::TAU;

/// Generates a rich, 100% synthetic stereo musical test track for public tests,
/// benchmarks, and examples (warm minor-9th chord pad + bass + groove drums).
pub fn generate_procedural_fixture(sample_rate: u32, duration_secs: f32, seed: u64) -> StereoBuffer {
    let total_frames = (sample_rate as f32 * duration_secs).round() as usize;
    let mut left = vec![0.0f32; total_frames];
    let mut right = vec![0.0f32; total_frames];
    let mut rng = DeterministicRng::from_seed(seed, "procedural_fixture", &[]);

    let bpm = 104.0f32;
    let beat_secs = 60.0 / bpm;

    // 4-bar chord progression (Dmin9 -> Bbmaj7 -> Gmin9 -> A7sus4) in MIDI notes.
    let chords: [[f32; 4]; 4] = [
        [50.0, 57.0, 60.0, 64.0], // Dm9
        [46.0, 53.0, 57.0, 62.0], // Bbmaj7
        [43.0, 50.0, 53.0, 57.0], // Gm9
        [45.0, 52.0, 55.0, 60.0], // A7sus4
    ];
    let bass_notes: [f32; 4] = [38.0, 34.0, 31.0, 33.0];

    let mut phases_l = [0.0f32; 4];
    let mut phases_r = [0.0f32; 4];
    let mut bass_phase = 0.0f32;
    let mut lp_l = 0.0f32;
    let mut lp_r = 0.0f32;

    for i in 0..total_frames {
        let t = i as f32 / sample_rate as f32;
        let beat = t / beat_secs;
        let bar = ((beat / 4.0).floor() as usize) % 4;
        let beat_in_bar = beat % 4.0;
        let sub_beat = beat.fract();

        // Warm detuned analog chord pad with subtle tape wobble.
        let wobble = 1.0 + 0.0022 * (TAU * 0.65 * t).sin();
        let chord = chords[bar];
        let mut pad_l = 0.0f32;
        let mut pad_r = 0.0f32;
        for v in 0..4 {
            let freq = midi_to_hz(chord[v]) * wobble;
            phases_l[v] = (phases_l[v] + freq / sample_rate as f32).fract();
            phases_r[v] = (phases_r[v] + (freq * 1.0035) / sample_rate as f32).fract();
            let s_l = (TAU * phases_l[v]).sin() + 0.25 * (TAU * 2.0 * phases_l[v]).sin();
            let s_r = (TAU * phases_r[v]).sin() + 0.25 * (TAU * 2.0 * phases_r[v]).sin();
            pad_l += s_l * 0.11;
            pad_r += s_r * 0.11;
        }
        // Gentle filter breathing on pad
        let cutoff = 0.08 + 0.06 * (0.5 + 0.5 * (TAU * 0.18 * t).sin());
        lp_l += cutoff * (pad_l - lp_l);
        lp_r += cutoff * (pad_r - lp_r);

        // Pulsing warm bass
        let b_freq = midi_to_hz(bass_notes[bar]);
        bass_phase = (bass_phase + b_freq / sample_rate as f32).fract();
        let b_env = (-sub_beat * 2.8).exp();
        let bass = ((TAU * bass_phase).sin() * 1.4).tanh() * 0.28 * (0.35 + 0.65 * b_env);

        // Kick on beats 0 and 2.5
        let kick_dist = (beat_in_bar)
            .min((beat_in_bar - 2.5).abs())
            .min((4.0 - beat_in_bar).abs());
        let kick_t = kick_dist * beat_secs;
        let kick = if kick_t < 0.22 {
            let env = (-kick_t * 16.0).exp();
            let pitch = 46.0 + 95.0 * (-kick_t * 32.0).exp();
            (TAU * pitch * kick_t).sin() * env * 0.42
        } else {
            0.0
        };

        // Crisp snare on beats 1 and 3
        let snare_dist = (beat_in_bar - 1.0).abs().min((beat_in_bar - 3.0).abs());
        let snare_t = snare_dist * beat_secs;
        let noise = rng.f32() * 2.0 - 1.0;
        let snare = if snare_t < 0.14 {
            let env = (-snare_t * 24.0).exp();
            (noise * 0.55 + (TAU * 190.0 * snare_t).sin() * 0.45) * env * 0.28
        } else {
            0.0
        };

        // Syncopated 8th-note hat shimmer
        let hat_t = (beat * 2.0).fract() * (beat_secs * 0.5);
        let hat = if hat_t < 0.045 {
            noise * (-hat_t * 68.0).exp() * 0.08
        } else {
            0.0
        };

        left[i] = lp_l + bass + kick + snare * 0.95 + hat * 0.8;
        right[i] = lp_r + bass + kick + snare * 1.05 + hat * 1.15;
    }

    let mut buf = StereoBuffer::from_channels(sample_rate, left, right);
    buf.normalize_and_soft_limit(0.92);
    buf.apply_edge_fades(15.0);
    buf
}

#[inline]
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0f32.powf((midi - 69.0) / 12.0)
}
