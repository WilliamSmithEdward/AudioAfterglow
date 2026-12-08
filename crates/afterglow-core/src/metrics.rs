use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    NonFiniteSamples,
    SilentOutput,
    SevereClipping,
    ExcessiveDcOffset,
    PhaseCollapse,
    ResonantScreech,
    HarshFatigue,
    DeadDynamics,
    BroadbandNoise,
    ExcessiveMudBoom,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanitizerReport {
    pub passed: bool,
    pub reasons: Vec<RejectReason>,
    pub peak_screech_ratio_db: f32,
    pub fatigue_band_ratio: f32,
}

impl SanitizerReport {
    pub fn ok(peak_screech_ratio_db: f32, fatigue_band_ratio: f32) -> Self {
        Self {
            passed: true,
            reasons: Vec::new(),
            peak_screech_ratio_db,
            fatigue_band_ratio,
        }
    }
}

/// Multi-dimensional acoustic, musical, and DNA-relationship fingerprint.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FeatureVector {
    pub rms_db: f32,
    pub peak_db: f32,
    pub crest_factor_db: f32,
    pub dynamic_spread_db: f32,
    pub spectral_centroid_hz: f32,
    pub spectral_rolloff_hz: f32,
    pub spectral_flatness: f32,
    pub spectral_slope_db_per_oct: f32,
    pub spectral_flux: f32,
    /// Normalized energies in 5 bands: [sub 20-80, low 80-300, mid 300-1.5k, presence 1.5k-5k, air 5k-16k]
    pub band_energies: [f32; 5],
    pub harmonic_ratio: f32,
    pub chroma_entropy: f32,
    pub chroma_consonance: f32,
    pub groove_periodicity: f32,
    pub onset_density_hz: f32,
    pub macro_evolution: f32,
    /// Low-mid 80-300 Hz mud/boom energy ratio (lower = cleaner sculpted mix).
    #[serde(default)]
    pub mud_ratio: f32,
    /// Pitched melodic & chord-change trajectory movement over time (0 = static drone/noise, 1 = rich melody).
    #[serde(default)]
    pub melodic_motion: f32,
    /// 4-section A-A'-B-A thematic development & return coherence (0..1).
    #[serde(default)]
    pub phrase_return: f32,
    /// Plomp-Levelt (1965) critical-band sensory roughness (0 = pure smooth consonance, 1 = harsh beating).
    #[serde(default)]
    pub sensory_roughness: f32,
    pub stereo_width: f32,
    pub stereo_correlation: f32,
    pub dna_chroma_sim: f32,
    pub dna_timbre_dist: f32,
    pub dna_rhythm_dist: f32,
    pub dna_sweet_spot: f32,
}

impl FeatureVector {
    /// Fixed-length normalized vector for fast preference-model dot products.
    pub fn to_normalized_array(&self) -> [f32; 16] {
        [
            ((self.crest_factor_db - 4.0) / 14.0).clamp(0.0, 1.0),
            (self.dynamic_spread_db / 16.0).clamp(0.0, 1.0),
            ((self.spectral_centroid_hz.max(80.0).ln() - 80.0f32.ln())
                / (6000.0f32.ln() - 80.0f32.ln()))
                .clamp(0.0, 1.0),
            self.spectral_flatness.clamp(0.0, 1.0),
            ((self.spectral_slope_db_per_oct + 10.0) / 12.0).clamp(0.0, 1.0),
            (1.0 - self.mud_ratio).clamp(0.0, 1.0),
            self.band_energies[0].clamp(0.0, 1.0),
            self.band_energies[2].clamp(0.0, 1.0),
            self.melodic_motion.clamp(0.0, 1.0),
            self.harmonic_ratio.clamp(0.0, 1.0),
            (1.0 - self.chroma_entropy).clamp(0.0, 1.0),
            self.chroma_consonance.clamp(0.0, 1.0),
            self.groove_periodicity.clamp(0.0, 1.0),
            self.phrase_return.clamp(0.0, 1.0),
            self.stereo_width.clamp(0.0, 1.0),
            self.dna_sweet_spot.clamp(0.0, 1.0),
        ]
    }
}

/// 4D behavior coordinates mapping the rainbow of musical gravity wells for MAP-Elites.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GravityCoords {
    /// 0 = dark/warm/subby, 1 = crisp/bright/crystalline
    pub warmth_brightness: f32,
    /// 0 = beatless/ambient/drifting, 1 = tight/driving/polyrhythmic groove
    pub groove_pulse: f32,
    /// 0 = hazy/textured/lo-fi, 1 = pure/melodic/tonal clarity
    pub harmonic_clarity: f32,
    /// 0 = close sibling to source, 1 = radically mutated alien cousin
    pub dna_divergence: f32,
}

impl GravityCoords {
    pub fn cell_key(&self, bins: usize) -> [usize; 4] {
        let q = |v: f32| -> usize {
            let scaled = (v.clamp(0.0, 0.9999) * bins as f32).floor() as usize;
            scaled.min(bins.saturating_sub(1))
        };
        [
            q(self.warmth_brightness),
            q(self.groove_pulse),
            q(self.harmonic_clarity),
            q(self.dna_divergence),
        ]
    }

    pub fn vibe_label(&self) -> String {
        let tone = if self.warmth_brightness < 0.35 {
            "warm-dark"
        } else if self.warmth_brightness < 0.68 {
            "balanced"
        } else {
            "bright-glassy"
        };
        let groove = if self.groove_pulse < 0.32 {
            "ambient-drift"
        } else if self.groove_pulse < 0.65 {
            "hypnotic-pulse"
        } else {
            "kinetic-groove"
        };
        let clarity = if self.harmonic_clarity < 0.38 {
            "hazy-textured"
        } else if self.harmonic_clarity < 0.70 {
            "lush-melodic"
        } else {
            "crystalline"
        };
        let div = if self.dna_divergence < 0.40 {
            "near-dna"
        } else if self.dna_divergence < 0.72 {
            "deep-mutant"
        } else {
            "alien-cousin"
        };
        format!("{tone} / {groove} / {clarity} / {div}")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationResult {
    pub sanitizer: SanitizerReport,
    pub features: FeatureVector,
    pub coords: GravityCoords,
    pub musicality_score: f32,
    pub taste_bonus: f32,
    pub total_fitness: f32,
}
