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

        // Consider a generous pool of strong elites above a quality floor (>= 84% of best fitness)
        // so low-scoring messy tracks never sneak into a curated listening batch just for novelty!
        let best_fit = sorted[0].eval.total_fitness;
        let quality_floor = best_fit * 0.84;
        let high_quality_count = sorted
            .iter()
            .take_while(|e| e.eval.total_fitness >= quality_floor)
            .count();
        let pool_len = high_quality_count.max(count).min(count * 8).min(sorted.len());
        let pool = &sorted[..pool_len];

        let mut picked: Vec<&ArchiveEntry> = Vec::with_capacity(count);
        picked.push(pool[0]); // Always include #1 overall elite!

        while picked.len() < count && picked.len() < pool.len() {
            let mut best_idx = None;
            let mut best_obj = f32::NEG_INFINITY;

            for (idx, cand) in pool.iter().enumerate() {
                if picked.iter().any(|p| p.genome.id == cand.genome.id) {
                    continue;
                }
                let mut min_dist = f32::MAX;
                let mut is_near_clone = false;
                for p in &picked {
                    let c_dist = coords_dist(&cand.eval.coords, &p.eval.coords);
                    let m_dist = musical_identity_dist(&cand.genome, &p.genome);
                    let combined = 0.38 * c_dist + 0.62 * m_dist;
                    if combined < min_dist {
                        min_dist = combined;
                    }
                    if same_song_archetype(&cand.genome, &p.genome) {
                        is_near_clone = true;
                    }
                }
                // Balance high fitness with strong musical, harmonic & timbral diversity —
                // strongly suppress near-clones from the same evolutionary lineage!
                let clone_pen = if is_near_clone { 0.28 } else { 0.0 };
                let obj = cand.eval.total_fitness * 0.52 + min_dist * 0.48 - clone_pen;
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

fn generator_multiset_dist(a: &Genome, b: &Genome) -> f32 {
    let mut ca: BTreeMap<&str, usize> = BTreeMap::new();
    let mut cb: BTreeMap<&str, usize> = BTreeMap::new();
    for v in &a.voices {
        *ca.entry(v.generator_kind_name()).or_insert(0) += 1;
    }
    for v in &b.voices {
        *cb.entry(v.generator_kind_name()).or_insert(0) += 1;
    }
    let mut inter = 0usize;
    let mut union = 0usize;
    let mut all_keys: Vec<&str> = ca.keys().chain(cb.keys()).copied().collect();
    all_keys.sort_unstable();
    all_keys.dedup();
    for k in all_keys {
        let va = ca.get(k).copied().unwrap_or(0);
        let vb = cb.get(k).copied().unwrap_or(0);
        inter += va.min(vb);
        union += va.max(vb);
    }
    1.0 - (inter as f32 / union.max(1) as f32)
}

fn musical_identity_dist(a: &Genome, b: &Genome) -> f32 {
    let prog_diff = if a.arrangement.chord_progression != b.arrangement.chord_progression {
        1.0
    } else {
        0.0
    };
    let scale_diff = if a.scale_mode != b.scale_mode { 1.0 } else { 0.0 };
    let form_diff = if a.arrangement.form != b.arrangement.form {
        1.0
    } else {
        0.0
    };
    let tempo_key_diff = if (a.tempo_mult - b.tempo_mult).abs() > 0.02
        || (a.pitch_transpose_semitones - b.pitch_transpose_semitones).abs() > 0.5
    {
        1.0
    } else {
        0.0
    };
    let gen_diff = generator_multiset_dist(a, b);
    (0.30 * prog_diff + 0.20 * scale_diff + 0.12 * form_diff + 0.13 * tempo_key_diff + 0.25 * gen_diff)
        .clamp(0.0, 1.0)
}

fn same_song_archetype(a: &Genome, b: &Genome) -> bool {
    a.scale_mode == b.scale_mode
        && a.arrangement.chord_progression == b.arrangement.chord_progression
        && (a.tempo_mult - b.tempo_mult).abs() < 0.02
        && generator_multiset_dist(a, b) < 0.20
}
