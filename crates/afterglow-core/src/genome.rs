use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StemKind {
    Full,
    Harmonic,
    Percussive,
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
    /// Pitch-class intervals relative to root (0..12).
    pub fn intervals(&self, source_scale: &[u8], root: u8) -> Vec<u8> {
        let rel: &[u8] = match self {
            ScaleMode::SourceDetected => {
                if !source_scale.is_empty() {
                    return source_scale.to_vec();
                }
                &[0, 2, 3, 5, 7, 8, 10]
            }
            ScaleMode::MinorPentatonic => &[0, 3, 5, 7, 10],
            ScaleMode::Dorian => &[0, 2, 3, 5, 7, 9, 10],
            ScaleMode::NaturalMinor => &[0, 2, 3, 5, 7, 8, 10],
            ScaleMode::Major => &[0, 2, 4, 5, 7, 9, 11],
            ScaleMode::Lydian => &[0, 2, 4, 6, 7, 9, 11],
            ScaleMode::FifthsAndOctaves => &[0, 7],
        };
        rel.iter().map(|&iv| (root + iv) % 12).collect()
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
                let d = depth.clamp(0.0, 0.85);
                let lfo = 0.5 + 0.5 * (std::f32::consts::TAU * (t * cycles + phase)).sin();
                (1.0 - d) + d * lfo
            }
            MacroCurve::RiseIn { curve } => {
                let c = curve.clamp(0.4, 3.0);
                0.25 + 0.75 * t.powf(c)
            }
            MacroCurve::DropAndReturn { dip_pos, dip_depth } => {
                let dist = (t - dip_pos.clamp(0.15, 0.85)).abs();
                let bell = (-dist * dist * 28.0).exp();
                1.0 - dip_depth.clamp(0.0, 0.85) * bell
            }
            MacroCurve::PhrasePulse { bars, depth } => {
                let p = (t * bars.max(0.5)).fract();
                let env = (p * std::f32::consts::PI).sin().max(0.0);
                let d = depth.clamp(0.0, 0.75);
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
    /// Beat/onset-aligned Euclidean & Markov pattern re-sequencer.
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
    /// Bank of scale-locked modal resonators excited directly by the source audio's energy.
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
    /// Analog-style sub-harmonic bass & rhythmic anchor driven by source envelope + key root.
    SubHarmonicPulse {
        octave: i8,
        follow_transients: bool,
        drive: f32,
        cutoff_hz: f32,
        glide_ms: f32,
        fifth_mix: f32,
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
        locked: bool,
    },
    TunedComb {
        pitch_offset_semitones: f32,
        feedback: f32,
        damping_hz: f32,
        mix: f32,
        locked: bool,
    },
    TempoDelay {
        delay_beats_l: f32,
        delay_beats_r: f32,
        feedback: f32,
        damping_hz: f32,
        ping_pong: bool,
        mix: f32,
        locked: bool,
    },
    FdnReverb {
        room_size: f32,
        decay: f32,
        damping_hz: f32,
        shimmer_mix: f32,
        modulation: f32,
        mix: f32,
        locked: bool,
    },
    ChorusPhaser {
        rate_hz: f32,
        depth_ms: f32,
        feedback: f32,
        mix: f32,
        locked: bool,
    },
    LoFiDecimate {
        sample_rate_div: f32,
        bit_depth: f32,
        post_lpf_hz: f32,
        mix: f32,
        locked: bool,
    },
    SpectralTiltShift {
        shift_bins: i32,
        tilt_db: f32,
        smear: f32,
        gate_floor: f32,
        mix: f32,
        locked: bool,
    },
    StereoSculpt {
        width: f32,
        pan: f32,
        haas_ms: f32,
        mono_bass_hz: f32,
        locked: bool,
    },
    DynamicPump {
        rate_beats: f32,
        depth: f32,
        shape: f32,
        swing: f32,
        locked: bool,
    },
    /// Controlled multi-generation recursive drift with energy & DNA anchoring.
    IterativeDrift {
        iterations: u8,
        smear: f32,
        tape_drive: f32,
        pitch_drift_cents: f32,
        dna_reinject: f32,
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
    pub fn generator_kind_name(&self) -> &'static str {
        match self.generator {
            GeneratorNode::DirectVarispeed { .. } => "direct_varispeed",
            GeneratorNode::BeatSlicer { .. } => "beat_slicer",
            GeneratorNode::GranularCloud { .. } => "granular_cloud",
            GeneratorNode::SpectralStretch { .. } => "spectral_stretch",
            GeneratorNode::ModalResonator { .. } => "modal_resonator",
            GeneratorNode::SpectralVocoder { .. } => "spectral_vocoder",
            GeneratorNode::SubHarmonicPulse { .. } => "sub_harmonic_pulse",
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
        }
        for &idx in voice_indices {
            if let Some(v) = self.voices.get_mut(idx) {
                v.locked = true;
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
                let lock = if v.locked { "*" } else { "" };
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
            "x{:.2} tempo | {:+.1}st | {:?} | voices: {}",
            self.tempo_mult,
            self.pitch_transpose_semitones,
            self.scale_mode,
            voices_desc.join(" + ")
        )
    }
}
