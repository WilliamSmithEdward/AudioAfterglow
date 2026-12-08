use crate::genome::{Arrangement, EffectNode, ScaleMode, VoiceSpec};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Declarative TOML macro plugin: lets users or AI agents author brand-new
/// voice archetypes, effect racks, and mutation priors without recompiling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroPlugin {
    pub name: String,
    pub description: String,
    #[serde(default = "default_weight")]
    pub spawn_weight: f32,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub preferred_scale: Option<ScaleMode>,
    #[serde(default)]
    pub tempo_mult_choices: Vec<f32>,
    #[serde(default)]
    pub arrangement: Option<Arrangement>,
    #[serde(default)]
    pub voices: Vec<VoiceSpec>,
    #[serde(default)]
    pub master_chain: Vec<EffectNode>,
}

fn default_weight() -> f32 {
    1.0
}

impl MacroPlugin {
    pub fn load_from_file(path: &Path) -> crate::CoreResult<Self> {
        let raw = std::fs::read_to_string(path)?;
        toml::from_str(&raw).map_err(|e| crate::CoreError::Serialization(e.to_string()))
    }

    pub fn load_dir(dir: &Path) -> Vec<Self> {
        let mut plugins = Vec::new();
        let Ok(entries) = std::fs::read_dir(dir) else {
            return plugins;
        };
        let mut paths: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
            .collect();
        // Sort deterministically so plugin order never depends on filesystem order!
        paths.sort();
        for p in paths {
            if let Ok(plugin) = Self::load_from_file(&p) {
                plugins.push(plugin);
            }
        }
        plugins
    }
}
