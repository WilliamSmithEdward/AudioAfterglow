use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StemKind {
    Full,
    Harmonic,
    Percussive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VoiceRole {
    Melody,
    Harmony,
    Bass,
    Rhythm,
    #[default]
    Atmosphere,
}

impl VoiceRole {
    pub fn infer_from_generator(gen: &GeneratorNode) -> Self {
        match gen {
            GeneratorNode::MelodicMotif { .. } => VoiceRole::Melody,
            GeneratorNode::ChordWeaver { .. } | GeneratorNode::ModalResonator { .. } => {
                VoiceRole::Harmony
            }
            GeneratorNode::BassGroove { .. } | GeneratorNode::SubHarmonicPulse { .. } => {
                VoiceRole::Bass
            }
            GeneratorNode::BeatSlicer { .. } => VoiceRole::Rhythm,
            GeneratorNode::DirectVarispeed { .. }
            | GeneratorNode::GranularCloud { .. }
            | GeneratorNode::SpectralStretch { .. }
            | GeneratorNode::SpectralVocoder { .. } => VoiceRole::Atmosphere,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PhraseForm {
    /// Classic human song phrase: Theme A -> Varied A' -> Evolving Contrast B -> Home Return A.
    #[default]
    ThemeReturn,
    /// Call-and-response evolving cycle: A -> B -> A' -> Home Resolution.
    CallResponse,
    /// Narrative build and return: Intimate Intro -> Open Groove -> Rich Peak -> Warm Return.
    BuildReturn,
    /// Progressive motif variation: A -> A' -> A'' -> Resolution A.
    ThemeVar,
}

impl PhraseForm {
    /// Coordinated per-section amplitude multiplier for a given role across a 4-section song arc:
    /// `0 = Intro/Hook (A)`, `1 = Groove & Bass Entry (A')`, `2 = Full-Ensemble Chorus/Climax (B)`,
    /// `3 = Rich Thematic Return (A'')`. Keeps every section warm and musical while creating real
    /// multi-instrument song staging (instruments entering, blooming into a lush chorus, returning home).
    pub fn section_role_gain(&self, role: VoiceRole, section: usize, evolution_depth: f32) -> f32 {
        let s = section % 4;
        let base = match (*self, role) {
            (PhraseForm::ThemeReturn, VoiceRole::Melody) => [0.94, 1.00, 1.06, 1.02][s],
            (PhraseForm::ThemeReturn, VoiceRole::Harmony) => [0.76, 0.94, 1.14, 1.02][s],
            (PhraseForm::ThemeReturn, VoiceRole::Bass) => [0.68, 0.98, 1.04, 1.00][s],
            (PhraseForm::ThemeReturn, VoiceRole::Rhythm) => [0.52, 0.96, 1.06, 0.98][s],
            (PhraseForm::ThemeReturn, VoiceRole::Atmosphere) => [0.88, 0.86, 1.06, 0.92][s],

            (PhraseForm::CallResponse, VoiceRole::Melody) => [1.00, 0.86, 1.06, 0.98][s],
            (PhraseForm::CallResponse, VoiceRole::Harmony) => [0.78, 1.06, 1.12, 1.00][s],
            (PhraseForm::CallResponse, VoiceRole::Bass) => [0.76, 0.96, 1.04, 0.98][s],
            (PhraseForm::CallResponse, VoiceRole::Rhythm) => [0.64, 0.92, 1.06, 0.96][s],
            (PhraseForm::CallResponse, VoiceRole::Atmosphere) => [0.82, 1.04, 0.96, 0.94][s],

            (PhraseForm::BuildReturn, VoiceRole::Melody) => [0.88, 0.98, 1.08, 1.00][s],
            (PhraseForm::BuildReturn, VoiceRole::Harmony) => [0.68, 0.94, 1.16, 1.02][s],
            (PhraseForm::BuildReturn, VoiceRole::Bass) => [0.42, 0.98, 1.06, 0.98][s],
            (PhraseForm::BuildReturn, VoiceRole::Rhythm) => [0.28, 0.95, 1.08, 0.94][s],
            (PhraseForm::BuildReturn, VoiceRole::Atmosphere) => [0.96, 0.88, 1.06, 0.92][s],

            (PhraseForm::ThemeVar, VoiceRole::Melody) => [0.92, 0.98, 1.08, 1.00][s],
            (PhraseForm::ThemeVar, VoiceRole::Harmony) => [0.78, 0.96, 1.12, 1.00][s],
            (PhraseForm::ThemeVar, VoiceRole::Bass) => [0.74, 0.98, 1.04, 0.98][s],
            (PhraseForm::ThemeVar, VoiceRole::Rhythm) => [0.58, 0.96, 1.06, 0.96][s],
            (PhraseForm::ThemeVar, VoiceRole::Atmosphere) => [0.86, 0.90, 1.04, 0.90][s],
        };
        let d = evolution_depth.clamp(0.0, 1.0);
        1.0 + (base - 1.0) * d
    }

    /// Filter-openness / harmonic-lift multiplier across the 4-section song arc.
    pub fn section_brightness(&self, section: usize, evolution_depth: f32) -> f32 {
        let s = section % 4;
        let base = match *self {
            PhraseForm::ThemeReturn => [0.86, 1.00, 1.24, 1.02][s],
            PhraseForm::CallResponse => [0.90, 1.12, 1.20, 1.04][s],
            PhraseForm::BuildReturn => [0.76, 0.98, 1.28, 1.02][s],
            PhraseForm::ThemeVar => [0.84, 1.00, 1.22, 1.00][s],
        };
        let d = evolution_depth.clamp(0.0, 1.0);
        1.0 + (base - 1.0) * d
    }

    /// Which thematic variant to play in section `s` (0 = Home A, 1 = Varied A', 2 = Contrast/Chorus B).
    pub fn section_theme_variant(&self, section: usize) -> usize {
        match *self {
            PhraseForm::ThemeReturn => [0, 1, 2, 0][section % 4],
            PhraseForm::CallResponse => [0, 2, 1, 0][section % 4],
            PhraseForm::BuildReturn => [0, 1, 2, 0][section % 4],
            PhraseForm::ThemeVar => [0, 1, 2, 0][section % 4],
        }
    }
}

/// Shared musical arrangement coordinating all voices around a common evolving chord progression
/// and human-like `A - A' - B - A` thematic return structure.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Arrangement {
    /// 4-step scale-degree chord progression (0 = tonic, 3 = iv/IV, 5 = VI, 6 = VII, etc.).
    pub chord_progression: Vec<i8>,
    /// Beats per chord step (typically 4.0 = 1 bar).
    pub beats_per_chord: f32,
    /// Phrase form driving section evolution and return to the common theme.
    pub form: PhraseForm,
    /// Depth of dynamic & filter-contour evolution across sections (0.15..0.85).
    pub evolution_depth: f32,
    /// Lock chord progression during recursive discovery.
    #[serde(default)]
    pub chords_locked: bool,
    /// Lock phrase form during recursive discovery.
    #[serde(default)]
    pub form_locked: bool,
}

impl Default for Arrangement {
    fn default() -> Self {
        Self {
            // Classic emotive progression (e.g. i - VI - III - VII in minor/dorian, returning to i).
            chord_progression: vec![0, 5, 2, 6],
            beats_per_chord: 4.0,
            form: PhraseForm::ThemeReturn,
            evolution_depth: 0.65,
            chords_locked: false,
            form_locked: false,
        }
    }
}

impl Arrangement {
    /// Active scale-degree chord root for the given bar/chord step.
    pub fn chord_degree_at(&self, step: usize) -> i8 {
        if self.chord_progression.is_empty() {
            0
        } else {
            self.chord_progression[step % self.chord_progression.len()]
        }
    }

    /// Number of chord bars spanned by one macro song section (`A`, `A'`, `B`, `A''`).
    /// When the render is long enough (>= 6 bars at 4 beats/chord), each section spans 2 bars
    /// for a genuine 8-bar multi-section song journey!
    pub fn bars_per_macro_section(&self, total_bars: usize) -> usize {
        if self.beats_per_chord < 6.0 && total_bars >= 6 {
            2
        } else {
            1
        }
    }

    /// Resolve a scale degree (can be negative or > scale len) into semitone offset from key root.
    pub fn degree_to_semitones(scale_rel_intervals: &[u8], degree: i32) -> i32 {
        if scale_rel_intervals.is_empty() {
            return 0;
        }
        let n = scale_rel_intervals.len() as i32;
        let oct = degree.div_euclid(n);
        let idx = degree.rem_euclid(n) as usize;
        oct * 12 + scale_rel_intervals[idx] as i32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleMode {
    SourceDetected,
    MinorPentatonic,
    Dorian,
    NaturalMinor,
    Major,
    Lydian,
    FifthsAndOctaves,
}

impl ScaleMode {
    /// Absolute pitch-class values (0..12) for this scale given `root`.
    pub fn intervals(&self, source_scale: &[u8], root: u8) -> Vec<u8> {
        let rel = self.relative_intervals(source_scale, root);
        rel.into_iter().map(|iv| (root + iv) % 12).collect()
    }

    /// Sorted relative semitone intervals above `root` (starting at 0, ascending within 0..12).
    pub fn relative_intervals(&self, source_scale: &[u8], root: u8) -> Vec<u8> {
        match self {
            ScaleMode::SourceDetected => {
                if !source_scale.is_empty() {
                    let mut rel: Vec<u8> = source_scale
                        .iter()
                        .map(|&pc| (pc + 12 - (root % 12)) % 12)
                        .collect();
                    rel.sort_unstable();
                    rel.dedup();
                    if rel.first().copied() != Some(0) {
                        rel.insert(0, 0);
                    }
                    return rel;
                }
                vec![0, 2, 3, 5, 7, 8, 10]
            }
            ScaleMode::MinorPentatonic => vec![0, 3, 5, 7, 10],
            ScaleMode::Dorian => vec![0, 2, 3, 5, 7, 9, 10],
            ScaleMode::NaturalMinor => vec![0, 2, 3, 5, 7, 8, 10],
            ScaleMode::Major => vec![0, 2, 4, 5, 7, 9, 11],
            ScaleMode::Lydian => vec![0, 2, 4, 6, 7, 9, 11],
            ScaleMode::FifthsAndOctaves => vec![0, 5, 7],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterMode {
    LowPass,
    BandPass,
    HighPass,
    Notch,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MacroCurve {
    Steady,
    SlowBreathe { cycles: f32, depth: f32, phase: f32 },
    RiseIn { curve: f32 },
    DropAndReturn { dip_pos: f32, dip_depth: f32 },
    PhrasePulse { bars: f32, depth: f32 },
}

impl MacroCurve {
    #[inline]
    pub fn eval(&self, t01: f32) -> f32 {
        let t = t01.clamp(0.0, 1.0);
        match *self {
            MacroCurve::Steady => 1.0,
            MacroCurve::SlowBreathe {
                cycles,
                depth,
                phase,
            } => {
                let d = depth.clamp(0.0, 0.72);
                let lfo = 0.5 + 0.5 * (std::f32::consts::TAU * (t * cycles + phase)).sin();
                (1.0 - d) + d * lfo
            }
            MacroCurve::RiseIn { curve } => {
                let c = curve.clamp(0.4, 2.4);
                0.38 + 0.62 * t.powf(c)
            }
            MacroCurve::DropAndReturn { dip_pos, dip_depth } => {
                let dist = (t - dip_pos.clamp(0.18, 0.82)).abs();
                let bell = (-dist * dist * 24.0).exp();
                1.0 - dip_depth.clamp(0.0, 0.68) * bell
            }
            MacroCurve::PhrasePulse { bars, depth } => {
                let p = (t * bars.max(0.5)).fract();
                let env = (p * std::f32::consts::PI).sin().max(0.0);
                let d = depth.clamp(0.0, 0.55);
                (1.0 - d) + d * env
            }
        }
    }
}

/// Primary sound-shaping generators, all strictly derived from SourceBank audio DNA.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GeneratorNode {
    /// Time/pitch tape varispeed playback with offset and optional reverse sections.
    DirectVarispeed {
        rate: f32,
        offset_beats: f32,
        reverse: bool,
    },
    /// Beat/onset-aligned Euclidean & Markov pattern re-sequencer with A-A'-B-A bar variation.
    BeatSlicer {
        steps: usize,
        subdivision_beats: f32,
        euclidean_pulses: usize,
        pattern_seed: u64,
        reverse_chance: f32,
        pitch_jitter_semitones: f32,
        slice_fade_ms: f32,
        stutter_chance: f32,
    },
    /// Granular cloud synthesizer sampling grains from source DNA.
    GranularCloud {
        grain_ms: f32,
        density_hz: f32,
        scatter: f32,
        pitch_semitones: f32,
        harmonic_snap: bool,
        reverse_chance: f32,
        stereo_spread: f32,
        drift_speed: f32,
    },
    /// Paulstretch-inspired spectral smear / time-dilation / shimmer texture.
    SpectralStretch {
        stretch: f32,
        phase_randomness: f32,
        shimmer_octave_mix: f32,
        bin_smear: usize,
        offset_ratio: f32,
    },
    /// Bank of chord-tracking scale-locked modal resonators excited by source audio energy.
    ModalResonator {
        num_modes: usize,
        base_octave: i8,
        decay_secs: f32,
        brightness: f32,
        strike_drive: f32,
        detune_cents: f32,
        dry_exciter_mix: f32,
    },
    /// Spectral cross-synthesis / self-vocoder between two offsets or tracks in SourceBank.
    SpectralVocoder {
        carrier_source_id: usize,
        carrier_stem: StemKind,
        carrier_offset_beats: f32,
        carrier_rate: f32,
        bands: usize,
        env_smooth_ms: f32,
    },
    /// Analog-style sub-harmonic bass & rhythmic anchor driven by source envelope + chord root.
    SubHarmonicPulse {
        octave: i8,
        follow_transients: bool,
        drive: f32,
        cutoff_hz: f32,
        glide_ms: f32,
        fifth_mix: f32,
    },
    /// Evolving A-A'-B-A melodic lead / pluck / arpeggio synthesized from source harmonic wavetable DNA.
    MelodicMotif {
        steps: usize,
        density: f32,
        octave: i8,
        motif_seed: u64,
        source_timbre_blend: f32,
        note_decay_secs: f32,
        tone_hz: f32,
        glide_ms: f32,
    },
    /// Warm evolving voice-led chord pad/keys tracking the Arrangement chord progression from source DNA.
    ChordWeaver {
        voicing_notes: usize,
        octave: i8,
        source_blend: f32,
        warmth_hz: f32,
        detune_cents: f32,
        swell_ms: f32,
        pulse_depth: f32,
    },
    /// Tight, warm, chord-following melodic bassline (sculpted to avoid low-mid boom/mud).
    BassGroove {
        octave: i8,
        pattern_seed: u64,
        cutoff_hz: f32,
        decay_secs: f32,
        melodic_walk: f32,
        warmth: f32,
    },
}

/// Composable DSP effect nodes in each voice chain and master bus.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EffectNode {
    SvfFilter {
        mode: FilterMode,
        cutoff_hz: f32,
        resonance: f32,
        lfo_rate_beats: f32,
        lfo_depth: f32,
        env_follow: f32,
        #[serde(default)]
        locked: bool,
    },
    TapeWarmth {
        drive: f32,
        wow_hz: f32,
        wow_depth_ms: f32,
        flutter_hz: f32,
        flutter_depth_ms: f32,
        hf_rolloff_hz: f32,
        asymmetry: f32,
        #[serde(default)]
        locked: bool,
    },
    TunedComb {
        pitch_offset_semitones: f32,
        feedback: f32,
        damping_hz: f32,
        mix: f32,
        #[serde(default)]
        locked: bool,
    },
    TempoDelay {
        delay_beats_l: f32,
        delay_beats_r: f32,
        feedback: f32,
        damping_hz: f32,
        ping_pong: bool,
        mix: f32,
        #[serde(default)]
        locked: bool,
    },
    FdnReverb {
        room_size: f32,
        decay: f32,
        damping_hz: f32,
        shimmer_mix: f32,
        modulation: f32,
        mix: f32,
        #[serde(default)]
        locked: bool,
    },
    ChorusPhaser {
        rate_hz: f32,
        depth_ms: f32,
        feedback: f32,
        mix: f32,
        #[serde(default)]
        locked: bool,
    },
    LoFiDecimate {
        sample_rate_div: f32,
        bit_depth: f32,
        post_lpf_hz: f32,
        mix: f32,
        #[serde(default)]
        locked: bool,
    },
    SpectralTiltShift {
        shift_bins: i32,
        tilt_db: f32,
        smear: f32,
        gate_floor: f32,
        mix: f32,
        #[serde(default)]
        locked: bool,
    },
    StereoSculpt {
        width: f32,
        pan: f32,
        haas_ms: f32,
        mono_bass_hz: f32,
        #[serde(default)]
        locked: bool,
    },
    DynamicPump {
        rate_beats: f32,
        depth: f32,
        shape: f32,
        swing: f32,
        #[serde(default)]
        locked: bool,
    },
    /// Controlled multi-generation recursive drift with energy & DNA anchoring.
    IterativeDrift {
        iterations: u8,
        smear: f32,
        tape_drive: f32,
        pitch_drift_cents: f32,
        dna_reinject: f32,
        #[serde(default)]
        locked: bool,
    },
}

impl EffectNode {
    pub fn is_locked(&self) -> bool {
        match self {
            EffectNode::SvfFilter { locked, .. }
            | EffectNode::TapeWarmth { locked, .. }
            | EffectNode::TunedComb { locked, .. }
            | EffectNode::TempoDelay { locked, .. }
            | EffectNode::FdnReverb { locked, .. }
            | EffectNode::ChorusPhaser { locked, .. }
            | EffectNode::LoFiDecimate { locked, .. }
            | EffectNode::SpectralTiltShift { locked, .. }
            | EffectNode::StereoSculpt { locked, .. }
            | EffectNode::DynamicPump { locked, .. }
            | EffectNode::IterativeDrift { locked, .. } => *locked,
        }
    }

    pub fn set_locked(&mut self, value: bool) {
        match self {
            EffectNode::SvfFilter { locked, .. }
            | EffectNode::TapeWarmth { locked, .. }
            | EffectNode::TunedComb { locked, .. }
            | EffectNode::TempoDelay { locked, .. }
            | EffectNode::FdnReverb { locked, .. }
            | EffectNode::ChorusPhaser { locked, .. }
            | EffectNode::LoFiDecimate { locked, .. }
            | EffectNode::SpectralTiltShift { locked, .. }
            | EffectNode::StereoSculpt { locked, .. }
            | EffectNode::DynamicPump { locked, .. }
            | EffectNode::IterativeDrift { locked, .. } => *locked = value,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            EffectNode::SvfFilter { .. } => "svf_filter",
            EffectNode::TapeWarmth { .. } => "tape_warmth",
            EffectNode::TunedComb { .. } => "tuned_comb",
            EffectNode::TempoDelay { .. } => "tempo_delay",
            EffectNode::FdnReverb { .. } => "fdn_reverb",
            EffectNode::ChorusPhaser { .. } => "chorus_phaser",
            EffectNode::LoFiDecimate { .. } => "lofi_decimate",
            EffectNode::SpectralTiltShift { .. } => "spectral_tilt_shift",
            EffectNode::StereoSculpt { .. } => "stereo_sculpt",
            EffectNode::DynamicPump { .. } => "dynamic_pump",
            EffectNode::IterativeDrift { .. } => "iterative_drift",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceSpec {
    pub name: String,
    #[serde(default)]
    pub locked: bool,
    /// Freeze only the generator core & stem/role while letting effects mutate freely.
    #[serde(default)]
    pub generator_locked: bool,
    /// Optional explicit musical mix role (inferred automatically from generator if omitted).
    #[serde(default)]
    pub role: Option<VoiceRole>,
    #[serde(default)]
    pub source_id: usize,
    pub stem: StemKind,
    pub generator: GeneratorNode,
    #[serde(default)]
    pub chain: Vec<EffectNode>,
    #[serde(default)]
    pub gain_db: f32,
    #[serde(default)]
    pub pan: f32,
    #[serde(default)]
    pub sidechain_from: Option<usize>,
    #[serde(default)]
    pub sidechain_depth: f32,
    #[serde(default = "default_macro_curve")]
    pub macro_curve: MacroCurve,
}

fn default_macro_curve() -> MacroCurve {
    MacroCurve::Steady
}

impl VoiceSpec {
    pub fn effective_role(&self) -> VoiceRole {
        self.role
            .unwrap_or_else(|| VoiceRole::infer_from_generator(&self.generator))
    }

    pub fn generator_kind_name(&self) -> &'static str {
        match self.generator {
            GeneratorNode::DirectVarispeed { .. } => "direct_varispeed",
            GeneratorNode::BeatSlicer { .. } => "beat_slicer",
            GeneratorNode::GranularCloud { .. } => "granular_cloud",
            GeneratorNode::SpectralStretch { .. } => "spectral_stretch",
            GeneratorNode::ModalResonator { .. } => "modal_resonator",
            GeneratorNode::SpectralVocoder { .. } => "spectral_vocoder",
            GeneratorNode::SubHarmonicPulse { .. } => "sub_harmonic_pulse",
            GeneratorNode::MelodicMotif { .. } => "melodic_motif",
            GeneratorNode::ChordWeaver { .. } => "chord_weaver",
            GeneratorNode::BassGroove { .. } => "bass_groove",
        }
    }
}

/// Complete deterministic recipe defining a mutated musical piece.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Genome {
    pub schema_version: u32,
    pub id: String,
    pub master_seed: u64,
    pub generation: u32,
    pub mutation_count: u64,
    pub parent_ids: Vec<String>,
    pub source_fingerprints: Vec<String>,
    pub global_locked: bool,
    pub tempo_mult: f32,
    pub pitch_transpose_semitones: f32,
    pub scale_mode: ScaleMode,
    #[serde(default)]
    pub arrangement: Arrangement,
    pub voices: Vec<VoiceSpec>,
    pub master_chain: Vec<EffectNode>,
    pub plugins_used: Vec<String>,
}

impl Genome {
    pub fn content_hash(&self) -> String {
        let mut clone = self.clone();
        clone.id.clear();
        let bytes = serde_json::to_vec(&clone).unwrap_or_default();
        let hash = blake3::hash(&bytes);
        hash.to_hex()[..16].to_string()
    }

    pub fn assign_deterministic_id(&mut self) {
        let h = self.content_hash();
        self.id = format!("g{:03}_{}", self.generation, &h[..10]);
    }

    /// Lock global invariants and/or specific voices for recursive basin deepening.
    pub fn lock_invariants(&mut self, lock_global: bool, voice_indices: &[usize]) {
        if lock_global {
            self.global_locked = true;
            self.arrangement.chords_locked = true;
            self.arrangement.form_locked = true;
        }
        for &idx in voice_indices {
            if let Some(v) = self.voices.get_mut(idx) {
                v.locked = true;
            }
        }
    }

    /// Apply a stack of first-class Recursive Discovery `Invariant`s directly onto this genome.
    pub fn apply_invariants(&mut self, invariants: &[crate::Invariant]) {
        for inv in invariants {
            match inv {
                crate::Invariant::GlobalTiming {
                    tempo_mult,
                    pitch_transpose_semitones,
                    scale_mode,
                } => {
                    self.tempo_mult = *tempo_mult;
                    self.pitch_transpose_semitones = *pitch_transpose_semitones;
                    self.scale_mode = *scale_mode;
                    self.global_locked = true;
                }
                crate::Invariant::ChordProgression {
                    chords,
                    beats_per_chord,
                } => {
                    if !chords.is_empty() {
                        self.arrangement.chord_progression = chords.clone();
                    }
                    self.arrangement.beats_per_chord = *beats_per_chord;
                    self.arrangement.chords_locked = true;
                }
                crate::Invariant::PhraseFormLock { form } => {
                    self.arrangement.form = *form;
                    self.arrangement.form_locked = true;
                }
                crate::Invariant::VoiceAnchor { voice_idx, .. } => {
                    if let Some(v) = self.voices.get_mut(*voice_idx) {
                        v.locked = true;
                    }
                }
                crate::Invariant::GeneratorCore { voice_idx, .. } => {
                    if let Some(v) = self.voices.get_mut(*voice_idx) {
                        v.generator_locked = true;
                    }
                }
                crate::Invariant::EffectSignature {
                    voice_idx,
                    effect_idx,
                    ..
                } => {
                    if let Some(v) = self.voices.get_mut(*voice_idx) {
                        if let Some(e) = v.chain.get_mut(*effect_idx) {
                            e.set_locked(true);
                        }
                    }
                }
                crate::Invariant::Corridor { .. } => {}
            }
        }
    }

    /// Brief human-readable recipe summary for CLI/AI inspection.
    pub fn summary(&self) -> String {
        let voices_desc: Vec<String> = self
            .voices
            .iter()
            .map(|v| {
                let fx: Vec<&str> = v.chain.iter().map(|e| e.kind_name()).collect();
                let lock = if v.locked {
                    "*"
                } else if v.generator_locked {
                    "^"
                } else {
                    ""
                };
                if fx.is_empty() {
                    format!("{}{}({:?})", lock, v.generator_kind_name(), v.stem)
                } else {
                    format!(
                        "{}{}({:?})->[{}]",
                        lock,
                        v.generator_kind_name(),
                        v.stem,
                        fx.join(",")
                    )
                }
            })
            .collect();
        format!(
            "x{:.2} | {:+.0}st | {:?} | {:?} {:?} | voices: {}",
            self.tempo_mult,
            self.pitch_transpose_semitones,
            self.scale_mode,
            self.arrangement.form,
            self.arrangement.chord_progression,
            voices_desc.join(" + ")
        )
    }
}
