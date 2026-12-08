use crate::metrics::FeatureVector;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RatingRecord {
    pub candidate_id: String,
    pub genome_hash: String,
    /// Human rating on a 1.0 - 10.0 scale.
    pub rating: f32,
    pub tags: Vec<String>,
    pub notes: String,
    pub features: FeatureVector,
    pub generators_used: Vec<String>,
    pub effects_used: Vec<String>,
    pub timestamp_secs: u64,
}

/// Adaptive preference profile updated from human ratings.
/// Gently steers the evolutionary fuzzer toward gravity wells the listener loves.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TasteProfile {
    pub ratings: Vec<RatingRecord>,
    /// Learned feature weights over FeatureVector::to_normalized_array()
    pub feature_weights: [f32; 16],
    /// Centroid of highly rated (>= 7.0) feature vectors
    pub liked_centroid: Option<[f32; 16]>,
    /// Operator preference multipliers (0.4 .. 2.0)
    pub operator_biases: HashMap<String, f32>,
}

impl TasteProfile {
    pub fn add_rating(&mut self, record: RatingRecord) {
        self.ratings.push(record);
        self.recompute();
    }

    pub fn recompute(&mut self) {
        self.feature_weights = [0.0; 16];
        self.liked_centroid = None;
        self.operator_biases.clear();

        if self.ratings.is_empty() {
            return;
        }

        let mean_rating: f32 =
            self.ratings.iter().map(|r| r.rating).sum::<f32>() / self.ratings.len() as f32;

        // Compute normalized preference correlation per acoustic feature.
        let mut num = [0.0f32; 16];
        let mut liked_sum = [0.0f32; 16];
        let mut liked_count = 0.0f32;
        let mut op_scores: HashMap<String, (f32, f32)> = HashMap::new();

        for r in &self.ratings {
            let fv = r.features.to_normalized_array();
            let centered = (r.rating - mean_rating.min(5.5)) / 4.5;
            for i in 0..16 {
                num[i] += centered * (fv[i] - 0.5);
            }
            if r.rating >= 7.0 {
                let w = (r.rating - 6.0).max(0.5);
                for i in 0..16 {
                    liked_sum[i] += fv[i] * w;
                }
                liked_count += w;
            }
            for op in r.generators_used.iter().chain(r.effects_used.iter()) {
                let entry = op_scores.entry(op.clone()).or_insert((0.0, 0.0));
                entry.0 += centered;
                entry.1 += 1.0;
            }
        }

        let denom = (self.ratings.len() as f32).sqrt().max(1.0);
        for i in 0..16 {
            self.feature_weights[i] = (num[i] / denom).clamp(-1.0, 1.0);
        }

        if liked_count > 0.0 {
            let mut c = [0.0f32; 16];
            for i in 0..16 {
                c[i] = liked_sum[i] / liked_count;
            }
            self.liked_centroid = Some(c);
        }

        for (op, (sum, cnt)) in op_scores {
            let avg = sum / cnt.max(1.0);
            let bias = (1.0 + 0.5 * avg).clamp(0.4, 2.0);
            self.operator_biases.insert(op, bias);
        }
    }

    /// Score bonus/penalty in roughly [-0.25, +0.35] based on learned taste.
    pub fn score_features(&self, features: &FeatureVector) -> f32 {
        if self.ratings.is_empty() {
            return 0.0;
        }
        let fv = features.to_normalized_array();
        let mut dot = 0.0f32;
        for i in 0..16 {
            dot += self.feature_weights[i] * (fv[i] - 0.5);
        }
        let linear_term = (dot * 0.12).clamp(-0.18, 0.18);

        let centroid_term = if let Some(c) = self.liked_centroid {
            let mut dist_sq = 0.0f32;
            for i in 0..16 {
                let d = fv[i] - c[i];
                dist_sq += d * d;
            }
            let dist = (dist_sq / 16.0).sqrt();
            (0.17 * (-dist * 3.2).exp()).clamp(0.0, 0.17)
        } else {
            0.0
        };

        linear_term + centroid_term
    }
}
