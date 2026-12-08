use crate::evaluator::BatchEvaluator;
use afterglow_core::{FeatureVector, SourceBank, TasteProfile};
use serde::{Deserialize, Serialize};

/// Baseline acoustic DNA signature of the original source track(s),
/// used to measure DNA retention vs. radical divergence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceReference {
    pub chroma: [f32; 12],
    pub band_energies: [f32; 5],
    pub spectral_centroid_hz: f32,
    pub onset_density_hz: f32,
    pub groove_periodicity: f32,
    pub features: FeatureVector,
}

impl SourceReference {
    pub fn from_source_bank(bank: &SourceBank, evaluator: &BatchEvaluator, fast: bool) -> Self {
        let mut chroma = [0.0f32; 12];
        let mut bands = [0.0f32; 5];
        let mut centroid = 0.0f32;
        let mut onset_d = 0.0f32;
        let mut groove = 0.0f32;

        let bufs: Vec<_> = bank
            .tracks
            .iter()
            .map(|t| {
                if fast {
                    t.fast_stems.full.clone()
                } else {
                    t.snip_stems.full.clone()
                }
            })
            .collect();

        let dummy_ref = Self {
            chroma: [1.0 / 12.0; 12],
            band_energies: [0.2; 5],
            spectral_centroid_hz: 1200.0,
            onset_density_hz: 2.0,
            groove_periodicity: 0.5,
            features: FeatureVector::default(),
        };
        let evals = evaluator.evaluate_batch(&bufs, &dummy_ref, &TasteProfile::default());
        let n = bank.tracks.len().max(1) as f32;

        for (i, t) in bank.tracks.iter().enumerate() {
            for c in 0..12 {
                chroma[c] += t.meta.chroma_profile[c] / n;
            }
            let f = &evals[i].features;
            for b in 0..5 {
                bands[b] += f.band_energies[b] / n;
            }
            centroid += f.spectral_centroid_hz / n;
            onset_d += f.onset_density_hz / n;
            groove += f.groove_periodicity / n;
        }

        let primary_features = evals
            .into_iter()
            .next()
            .map(|e| e.features)
            .unwrap_or_default();

        Self {
            chroma,
            band_energies: bands,
            spectral_centroid_hz: centroid,
            onset_density_hz: onset_d,
            groove_periodicity: groove,
            features: primary_features,
        }
    }
}
