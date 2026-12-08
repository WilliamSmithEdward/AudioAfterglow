use afterglow_core::{DeterministicRng, EvaluationResult, Genome};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveEntry {
    pub cell: [usize; 4],
    pub genome: Genome,
    pub eval: EvaluationResult,
    pub times_selected: u32,
}

/// 4D MAP-Elites Quality-Diversity archive mapping distinct musical "gravity wells".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GravityArchive {
    pub bins_per_axis: usize,
    pub cells: BTreeMap<String, ArchiveEntry>,
    pub total_evaluated: u64,
    pub total_passed_sanitizer: u64,
    pub total_improvements: u64,
}

#[inline]
pub fn cell_to_key(cell: [usize; 4]) -> String {
    format!("{}_{}_{}_{}", cell[0], cell[1], cell[2], cell[3])
}

impl GravityArchive {
    pub fn new(bins_per_axis: usize) -> Self {
        Self {
            bins_per_axis: bins_per_axis.clamp(2, 5),
            cells: BTreeMap::new(),
            total_evaluated: 0,
            total_passed_sanitizer: 0,
            total_improvements: 0,
        }
    }

    pub fn max_cells(&self) -> usize {
        self.bins_per_axis.pow(4)
    }

    pub fn coverage_ratio(&self) -> f32 {
        self.cells.len() as f32 / self.max_cells().max(1) as f32
    }

    /// Insert a candidate into its 4D gravity-well niche if it beats the current occupant.
    pub fn insert(&mut self, genome: Genome, eval: EvaluationResult) -> bool {
        self.total_evaluated += 1;
        if !eval.sanitizer.passed {
            return false;
        }
        self.total_passed_sanitizer += 1;

        let cell = eval.coords.cell_key(self.bins_per_axis);
        let key = cell_to_key(cell);
        let replace = match self.cells.get(&key) {
            None => true,
            Some(existing) => eval.total_fitness > existing.eval.total_fitness,
        };
        if replace {
            self.total_improvements += 1;
            self.cells.insert(
                key,
                ArchiveEntry {
                    cell,
                    genome,
                    eval,
                    times_selected: 0,
                },
            );
            true
        } else {
            false
        }
    }

    /// Curiosity- and fitness-weighted parent selection (coverage-guided fuzzing!).
    pub fn select_parent(&mut self, rng: &mut DeterministicRng) -> Option<Genome> {
        if self.cells.is_empty() {
            return None;
        }
        let keys: Vec<String> = self.cells.keys().cloned().collect();
        // Tournament of 4 random cells: favors high fitness + under-explored gravity wells.
        let mut best_idx = rng.range_usize(0, keys.len());
        let mut best_score = -1.0f32;
        for _ in 0..4 {
            let idx = rng.range_usize(0, keys.len());
            let entry = &self.cells[&keys[idx]];
            let curiosity = 1.0 / (1.0 + 0.12 * entry.times_selected as f32);
            let score = entry.eval.total_fitness * (0.75 + 0.25 * curiosity);
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        let best_key = &keys[best_idx];
        if let Some(entry) = self.cells.get_mut(best_key) {
            entry.times_selected += 1;
            Some(entry.genome.clone())
        } else {
            None
        }
    }

    /// Farthest-point diverse curation: returns `count` high-fitness elites spanning
    /// maximally distinct gravity wells across the 4D perceptual rainbow.
    pub fn curate_diverse(&self, count: usize) -> Vec<&ArchiveEntry> {
        if self.cells.is_empty() || count == 0 {
            return Vec::new();
        }
        let mut sorted: Vec<&ArchiveEntry> = self.cells.values().collect();
        sorted.sort_by(|a, b| b.eval.total_fitness.total_cmp(&a.eval.total_fitness));

        // Consider the top pool of strong elites so every curated piece genuinely vibes!
        let pool_len = (count * 5).clamp(count, sorted.len());
        let pool = &sorted[..pool_len];

        let mut picked: Vec<&ArchiveEntry> = Vec::with_capacity(count);
        picked.push(pool[0]); // Always include #1 overall elite!

        while picked.len() < count && picked.len() < pool.len() {
            let mut best_idx = None;
            let mut best_obj = -1.0f32;

            for (idx, cand) in pool.iter().enumerate() {
                if picked.iter().any(|p| p.genome.id == cand.genome.id) {
                    continue;
                }
                let mut min_dist = f32::MAX;
                for p in &picked {
                    let c_dist = coords_dist(&cand.eval.coords, &p.eval.coords);
                    let g_dist = generator_jaccard_dist(&cand.genome, &p.genome);
                    let combined = 0.65 * c_dist + 0.35 * g_dist;
                    if combined < min_dist {
                        min_dist = combined;
                    }
                }
                // Balance high fitness with strong acoustic + structural timbral diversity!
                let obj = cand.eval.total_fitness * 0.56 + min_dist * 0.44;
                if obj > best_obj {
                    best_obj = obj;
                    best_idx = Some(idx);
                }
            }

            if let Some(i) = best_idx {
                picked.push(pool[i]);
            } else {
                break;
            }
        }

        picked
    }

    pub fn find_by_id(&self, id: &str) -> Option<&ArchiveEntry> {
        self.cells.values().find(|e| e.genome.id == id)
    }
}

fn coords_dist(a: &afterglow_core::GravityCoords, b: &afterglow_core::GravityCoords) -> f32 {
    let dw = a.warmth_brightness - b.warmth_brightness;
    let dg = a.groove_pulse - b.groove_pulse;
    let dh = a.harmonic_clarity - b.harmonic_clarity;
    let dd = a.dna_divergence - b.dna_divergence;
    (dw * dw + dg * dg + dh * dh + dd * dd).sqrt() * 0.5
}

fn generator_jaccard_dist(a: &Genome, b: &Genome) -> f32 {
    let mut sa: Vec<&str> = a.voices.iter().map(|v| v.generator_kind_name()).collect();
    let mut sb: Vec<&str> = b.voices.iter().map(|v| v.generator_kind_name()).collect();
    sa.sort_unstable();
    sa.dedup();
    sb.sort_unstable();
    sb.dedup();
    let inter = sa.iter().filter(|x| sb.contains(x)).count();
    let union = (sa.len() + sb.len() - inter).max(1);
    1.0 - (inter as f32 / union as f32)
}
