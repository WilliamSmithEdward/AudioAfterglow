use crate::genome::{PhraseForm, ScaleMode};
use crate::metrics::{EvaluationResult, FeatureVector, GravityCoords};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Perceptual / musical dimensions that can be pinned as a "vibe corridor" invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorridorMetric {
    WarmthBrightness,
    GroovePulse,
    HarmonicClarity,
    DnaDivergence,
    MelodicMotion,
    PhraseReturn,
    /// `1.0 - mud_ratio`: higher = cleaner, less boomy low-mid mix.
    MudCleanliness,
    /// `1.0 - sensory_roughness`: higher = smoother Plomp-Levelt critical-band consonance.
    SensoryConsonance,
    DynamicSpread,
}

impl CorridorMetric {
    pub fn label(&self) -> &'static str {
        match self {
            CorridorMetric::WarmthBrightness => "warmth_brightness",
            CorridorMetric::GroovePulse => "groove_pulse",
            CorridorMetric::HarmonicClarity => "harmonic_clarity",
            CorridorMetric::DnaDivergence => "dna_divergence",
            CorridorMetric::MelodicMotion => "melodic_motion",
            CorridorMetric::PhraseReturn => "phrase_return",
            CorridorMetric::MudCleanliness => "mud_cleanliness",
            CorridorMetric::SensoryConsonance => "sensory_consonance",
            CorridorMetric::DynamicSpread => "dynamic_spread",
        }
    }

    pub fn extract(&self, eval: &EvaluationResult) -> f32 {
        self.extract_parts(&eval.features, &eval.coords)
    }

    pub fn extract_parts(&self, features: &FeatureVector, coords: &GravityCoords) -> f32 {
        match self {
            CorridorMetric::WarmthBrightness => coords.warmth_brightness,
            CorridorMetric::GroovePulse => coords.groove_pulse,
            CorridorMetric::HarmonicClarity => coords.harmonic_clarity,
            CorridorMetric::DnaDivergence => coords.dna_divergence,
            CorridorMetric::MelodicMotion => features.melodic_motion,
            CorridorMetric::PhraseReturn => features.phrase_return,
            CorridorMetric::MudCleanliness => (1.0 - features.mud_ratio).clamp(0.0, 1.0),
            CorridorMetric::SensoryConsonance => (1.0 - features.sensory_roughness).clamp(0.0, 1.0),
            CorridorMetric::DynamicSpread => (features.dynamic_spread_db / 14.0).clamp(0.0, 1.0),
        }
    }
}

/// First-class musical invariant: either a structural lock in the Genome DAG
/// or a perceptual corridor constraint locking a gravity-well vibe.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Invariant {
    /// Lock tempo multiplier, transposition, and musical scale.
    GlobalTiming {
        tempo_mult: f32,
        pitch_transpose_semitones: f32,
        scale_mode: ScaleMode,
    },
    /// Lock the evolving chord progression and harmonic rhythm.
    ChordProgression {
        chords: Vec<i8>,
        beats_per_chord: f32,
    },
    /// Lock the A-A'-B-A / phrase-return arrangement form.
    PhraseFormLock { form: PhraseForm },
    /// Freeze an entire voice (generator + stem + role + effect chain).
    VoiceAnchor { voice_idx: usize, label: String },
    /// Freeze a voice's core generator & stem/role while letting its effects evolve freely.
    GeneratorCore {
        voice_idx: usize,
        generator_kind: String,
        label: String,
    },
    /// Freeze one signature effect node inside a voice chain.
    EffectSignature {
        voice_idx: usize,
        effect_idx: usize,
        effect_kind: String,
        label: String,
    },
    /// Lock a perceptual/musical gravity-well corridor (softly & firmly shapes fitness!).
    Corridor {
        metric: CorridorMetric,
        min: f32,
        max: f32,
        label: String,
    },
}

impl Invariant {
    pub fn short_label(&self) -> String {
        match self {
            Invariant::GlobalTiming {
                tempo_mult,
                pitch_transpose_semitones,
                scale_mode,
            } => format!(
                "timing(x{tempo_mult:.2}, {pitch_transpose_semitones:+.0}st, {scale_mode:?})"
            ),
            Invariant::ChordProgression {
                chords,
                beats_per_chord,
            } => format!("chords({chords:?} @ {beats_per_chord:.0}b)"),
            Invariant::PhraseFormLock { form } => format!("form({form:?})"),
            Invariant::VoiceAnchor { voice_idx, label } => {
                format!("voice[{voice_idx}]:{label}")
            }
            Invariant::GeneratorCore {
                voice_idx,
                generator_kind,
                ..
            } => format!("gen[{voice_idx}]:{generator_kind}"),
            Invariant::EffectSignature {
                voice_idx,
                effect_idx,
                effect_kind,
                ..
            } => format!("fx[{voice_idx}.{effect_idx}]:{effect_kind}"),
            Invariant::Corridor {
                metric, min, max, ..
            } => format!("corridor({} in {:.2}..{:.2})", metric.label(), min, max),
        }
    }

    /// Parse concise CLI/API shorthand specs such as:
    /// `global`, `chords`, `form`, `voice:0`, `gen:1`, `fx:0.1`, `corridor:melodic_motion:0.45:1.0`,
    /// `corridor:clean_mix`, `corridor:melodic`, `corridor:theme_return`.
    pub fn parse_spec(
        spec: &str,
        reference_genome: Option<&crate::Genome>,
    ) -> Result<Self, String> {
        let s = spec.trim();
        let lower = s.to_lowercase();
        if lower == "global" || lower == "timing" || lower == "global_timing" {
            let g = reference_genome
                .ok_or_else(|| "global invariant requires a reference candidate".to_string())?;
            return Ok(Invariant::GlobalTiming {
                tempo_mult: g.tempo_mult,
                pitch_transpose_semitones: g.pitch_transpose_semitones,
                scale_mode: g.scale_mode,
            });
        }
        if lower == "chords" || lower == "chord_progression" {
            let g = reference_genome
                .ok_or_else(|| "chords invariant requires a reference candidate".to_string())?;
            return Ok(Invariant::ChordProgression {
                chords: g.arrangement.chord_progression.clone(),
                beats_per_chord: g.arrangement.beats_per_chord,
            });
        }
        if lower == "form" || lower == "phrase_form" {
            let g = reference_genome
                .ok_or_else(|| "form invariant requires a reference candidate".to_string())?;
            return Ok(Invariant::PhraseFormLock {
                form: g.arrangement.form,
            });
        }
        if let Some(rest) = lower.strip_prefix("voice:") {
            let idx: usize = rest
                .parse()
                .map_err(|_| format!("invalid voice index in '{spec}'"))?;
            let label = reference_genome
                .and_then(|g| g.voices.get(idx))
                .map(|v| v.generator_kind_name().to_string())
                .unwrap_or_else(|| format!("v{idx}"));
            return Ok(Invariant::VoiceAnchor {
                voice_idx: idx,
                label,
            });
        }
        if let Some(rest) = lower.strip_prefix("gen:") {
            let idx: usize = rest
                .parse()
                .map_err(|_| format!("invalid generator voice index in '{spec}'"))?;
            let generator_kind = reference_genome
                .and_then(|g| g.voices.get(idx))
                .map(|v| v.generator_kind_name().to_string())
                .unwrap_or_else(|| "unknown".to_string());
            return Ok(Invariant::GeneratorCore {
                voice_idx: idx,
                label: generator_kind.clone(),
                generator_kind,
            });
        }
        if let Some(rest) = lower.strip_prefix("fx:") {
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() != 2 {
                return Err(format!("expected fx:<voice>.<effect>, got '{spec}'"));
            }
            let vi: usize = parts[0]
                .parse()
                .map_err(|_| format!("invalid voice index in '{spec}'"))?;
            let ei: usize = parts[1]
                .parse()
                .map_err(|_| format!("invalid effect index in '{spec}'"))?;
            let effect_kind = reference_genome
                .and_then(|g| g.voices.get(vi))
                .and_then(|v| v.chain.get(ei))
                .map(|e| e.kind_name().to_string())
                .unwrap_or_else(|| "unknown".to_string());
            return Ok(Invariant::EffectSignature {
                voice_idx: vi,
                effect_idx: ei,
                label: effect_kind.clone(),
                effect_kind,
            });
        }
        if let Some(rest) = lower.strip_prefix("corridor:") {
            // Built-in human-friendly corridor presets!
            match rest {
                "melodic" => {
                    return Ok(Invariant::Corridor {
                        metric: CorridorMetric::MelodicMotion,
                        min: 0.42,
                        max: 1.0,
                        label: "Melodic motion corridor".to_string(),
                    });
                }
                "clean_mix" | "no_mud" => {
                    return Ok(Invariant::Corridor {
                        metric: CorridorMetric::MudCleanliness,
                        min: 0.70,
                        max: 1.0,
                        label: "Clean non-boomy mix corridor".to_string(),
                    });
                }
                "theme_return" | "evolving_theme" => {
                    return Ok(Invariant::Corridor {
                        metric: CorridorMetric::PhraseReturn,
                        min: 0.48,
                        max: 1.0,
                        label: "Evolving theme & return corridor".to_string(),
                    });
                }
                "warm_balanced" => {
                    return Ok(Invariant::Corridor {
                        metric: CorridorMetric::WarmthBrightness,
                        min: 0.28,
                        max: 0.68,
                        label: "Warm balanced tone corridor".to_string(),
                    });
                }
                "consonant" | "smooth" => {
                    return Ok(Invariant::Corridor {
                        metric: CorridorMetric::SensoryConsonance,
                        min: 0.72,
                        max: 1.0,
                        label: "Plomp-Levelt sensory consonance corridor".to_string(),
                    });
                }
                _ => {
                    let parts: Vec<&str> = rest.split(':').collect();
                    if parts.len() == 3 {
                        let metric = match parts[0] {
                            "warmth_brightness" | "brightness" => CorridorMetric::WarmthBrightness,
                            "groove_pulse" | "groove" => CorridorMetric::GroovePulse,
                            "harmonic_clarity" | "clarity" => CorridorMetric::HarmonicClarity,
                            "dna_divergence" | "dna" => CorridorMetric::DnaDivergence,
                            "melodic_motion" | "melody" => CorridorMetric::MelodicMotion,
                            "phrase_return" | "return" => CorridorMetric::PhraseReturn,
                            "mud_cleanliness" | "clean" => CorridorMetric::MudCleanliness,
                            "sensory_consonance" | "consonance" => CorridorMetric::SensoryConsonance,
                            "dynamic_spread" | "dynamics" => CorridorMetric::DynamicSpread,
                            other => return Err(format!("unknown corridor metric '{other}'")),
                        };
                        let min: f32 = parts[1]
                            .parse()
                            .map_err(|_| format!("invalid min in '{spec}'"))?;
                        let max: f32 = parts[2]
                            .parse()
                            .map_err(|_| format!("invalid max in '{spec}'"))?;
                        return Ok(Invariant::Corridor {
                            metric,
                            min: min.clamp(0.0, 1.0),
                            max: max.clamp(0.0, 1.0),
                            label: format!("{} [{:.2}..{:.2}]", metric.label(), min, max),
                        });
                    }
                }
            }
        }
        Err(format!(
            "unrecognized invariant spec '{spec}' (use global, chords, form, voice:N, gen:N, fx:V.E, or corridor:metric:min:max)"
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InvariantSource {
    Consensus,
    Ablation,
    Manual,
}

/// Machine-discovered candidate invariant proposed to the end user (or AI agent).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvariantProposal {
    pub id: String,
    pub spec: String,
    pub invariant: Invariant,
    pub source: InvariantSource,
    /// Confidence in [0.0, 1.0].
    pub confidence: f32,
    /// Measured impact (positive = removing/perturbing this hurts musicality or identity).
    pub impact_score: f32,
    pub title: String,
    pub explanation: String,
    pub ab_wav_without: Option<String>,
}

/// Single counterfactual perturbation probe ("what happens if we remove/perturb X?").
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationProbeItem {
    pub target_id: String,
    pub spec: String,
    pub label: String,
    pub fitness_delta: f32,
    pub melodic_delta: f32,
    pub mud_delta: f32,
    pub sonic_distance: f32,
    pub importance_score: f32,
    pub verdict: String,
    pub wav_without: Option<String>,
}

/// Full counterfactual "Why does this track work?" report for one candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AblationReport {
    pub candidate_id: String,
    pub baseline_fitness: f32,
    pub baseline_vibe: String,
    pub baseline_recipe: String,
    pub baseline_wav: Option<String>,
    pub probes: Vec<AblationProbeItem>,
    pub proposals: Vec<InvariantProposal>,
}

/// One node in the Recursive Invariant Discovery Tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryBranch {
    pub id: String,
    pub parent_id: Option<String>,
    pub depth: usize,
    pub seed_candidate_ids: Vec<String>,
    pub pinned_invariants: Vec<Invariant>,
    pub notes: String,
    pub created_at_secs: u64,
    pub generations_run: u32,
    pub best_candidate_id: Option<String>,
    pub best_fitness: f32,
    pub top_candidate_ids: Vec<String>,
}

/// Branching exploration tree enabling end-user Recursive Invariant Discovery:
/// start broad at `root`, discover invariants, pin a child branch, recurse deeper,
/// or backtrack & fork sibling branches.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryTree {
    pub active_branch_id: String,
    pub branches: BTreeMap<String, DiscoveryBranch>,
    #[serde(default)]
    pub ablation_history: Vec<AblationReport>,
}

impl Default for DiscoveryTree {
    fn default() -> Self {
        Self::new_root()
    }
}

impl DiscoveryTree {
    pub fn new_root() -> Self {
        let mut branches = BTreeMap::new();
        branches.insert(
            "root".to_string(),
            DiscoveryBranch {
                id: "root".to_string(),
                parent_id: None,
                depth: 0,
                seed_candidate_ids: Vec::new(),
                pinned_invariants: Vec::new(),
                notes: "Broad initial gravity-well exploration".to_string(),
                created_at_secs: now_secs(),
                generations_run: 0,
                best_candidate_id: None,
                best_fitness: 0.0,
                top_candidate_ids: Vec::new(),
            },
        );
        Self {
            active_branch_id: "root".to_string(),
            branches,
            ablation_history: Vec::new(),
        }
    }

    /// Collect the full inherited stack of invariants from `root` down to `branch_id`.
    pub fn effective_invariants(&self, branch_id: &str) -> Vec<Invariant> {
        let mut chain = Vec::new();
        let mut cur = Some(branch_id);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > 32 {
                break;
            }
            guard += 1;
            if let Some(b) = self.branches.get(id) {
                chain.push(b);
                cur = b.parent_id.as_deref();
            } else {
                break;
            }
        }
        chain.reverse();
        let mut out = Vec::new();
        for b in chain {
            out.extend(b.pinned_invariants.iter().cloned());
        }
        out
    }

    pub fn create_branch(
        &mut self,
        id: String,
        parent_id: &str,
        seed_candidate_ids: Vec<String>,
        pinned_invariants: Vec<Invariant>,
        notes: String,
    ) -> Result<&DiscoveryBranch, String> {
        if self.branches.contains_key(&id) {
            return Err(format!("branch '{id}' already exists"));
        }
        let parent_depth = self
            .branches
            .get(parent_id)
            .map(|b| b.depth)
            .ok_or_else(|| format!("parent branch '{parent_id}' not found"))?;
        let branch = DiscoveryBranch {
            id: id.clone(),
            parent_id: Some(parent_id.to_string()),
            depth: parent_depth + 1,
            seed_candidate_ids,
            pinned_invariants,
            notes,
            created_at_secs: now_secs(),
            generations_run: 0,
            best_candidate_id: None,
            best_fitness: 0.0,
            top_candidate_ids: Vec::new(),
        };
        self.branches.insert(id.clone(), branch);
        self.active_branch_id = id.clone();
        Ok(self.branches.get(&id).unwrap())
    }

    pub fn format_ascii_tree(&self) -> String {
        let mut out = String::new();
        self.fmt_node("root", "", true, &mut out);
        out
    }

    fn fmt_node(&self, id: &str, prefix: &str, is_last: bool, out: &mut String) {
        let Some(branch) = self.branches.get(id) else {
            return;
        };
        let connector = if branch.depth == 0 {
            ""
        } else if is_last {
            "└── "
        } else {
            "├── "
        };
        let active = if self.active_branch_id == id { " *" } else { "" };
        let invs: Vec<String> = branch
            .pinned_invariants
            .iter()
            .map(|i| i.short_label())
            .collect();
        let inv_str = if invs.is_empty() {
            "unconstrained".to_string()
        } else {
            format!("pinned: [{}]", invs.join(", "))
        };
        let best_str = match &branch.best_candidate_id {
            Some(bid) => format!("best={bid} ({:.3})", branch.best_fitness),
            None => "no runs yet".to_string(),
        };
        out.push_str(&format!(
            "{prefix}{connector}{id}{active} (depth={}, gens={}) | {best_str} | {inv_str}\n",
            branch.depth, branch.generations_run
        ));

        let children: Vec<&str> = self
            .branches
            .values()
            .filter(|b| b.parent_id.as_deref() == Some(id))
            .map(|b| b.id.as_str())
            .collect();
        let child_prefix = if branch.depth == 0 {
            String::new()
        } else if is_last {
            format!("{prefix}    ")
        } else {
            format!("{prefix}│   ")
        };
        for (i, cid) in children.iter().enumerate() {
            self.fmt_node(cid, &child_prefix, i + 1 == children.len(), out);
        }
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
