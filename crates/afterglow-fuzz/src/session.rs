use crate::harness::CampaignReport;
use afterglow_core::{DiscoveryTree, Genome, RatingRecord, TasteProfile};
use afterglow_eval::GravityArchive;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("candidate id not found: {0}")]
    CandidateNotFound(String),
    #[error("discovery branch not found: {0}")]
    BranchNotFound(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionState {
    pub schema_version: u32,
    pub source_fingerprints: Vec<String>,
    pub archive: GravityArchive,
    /// Per-branch archives for Recursive Invariant Discovery (keyed by branch ID).
    #[serde(default)]
    pub branch_archives: BTreeMap<String, GravityArchive>,
    /// First-class Recursive Invariant Discovery tree tracking ancestry, pinned invariants & ablations.
    #[serde(default)]
    pub discovery_tree: DiscoveryTree,
    pub taste: TasteProfile,
    pub campaigns: Vec<CampaignReport>,
}

impl SessionState {
    pub fn new(source_fingerprints: Vec<String>, archive_bins: usize) -> Self {
        Self {
            schema_version: 2,
            source_fingerprints,
            archive: GravityArchive::new(archive_bins),
            branch_archives: BTreeMap::new(),
            discovery_tree: DiscoveryTree::new_root(),
            taste: TasteProfile::default(),
            campaigns: Vec::new(),
        }
    }

    pub fn load_or_create(
        dir: &Path,
        source_fingerprints: Vec<String>,
        archive_bins: usize,
    ) -> Result<Self, SessionError> {
        let path = dir.join("session.json");
        if path.exists() {
            let raw = std::fs::read_to_string(&path)?;
            let state: Self = serde_json::from_str(&raw)?;
            Ok(state)
        } else {
            Ok(Self::new(source_fingerprints, archive_bins))
        }
    }

    pub fn load(dir: &Path) -> Result<Self, SessionError> {
        let path = dir.join("session.json");
        let raw = std::fs::read_to_string(&path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub fn save(&self, dir: &Path) -> Result<(), SessionError> {
        std::fs::create_dir_all(dir)?;
        let genomes_dir = dir.join("genomes");
        std::fs::create_dir_all(&genomes_dir)?;

        let path = dir.join("session.json");
        let pretty = serde_json::to_string_pretty(self)?;
        std::fs::write(path, pretty)?;

        // Mirror every elite genome (root + all discovery branches) as standalone deterministic recipes.
        for entry in self.archive.cells.values() {
            let gp = genomes_dir.join(format!("{}.json", entry.genome.id));
            if !gp.exists() {
                let gjson = serde_json::to_string_pretty(&entry.genome)?;
                std::fs::write(gp, gjson)?;
            }
        }
        for b_arch in self.branch_archives.values() {
            for entry in b_arch.cells.values() {
                let gp = genomes_dir.join(format!("{}.json", entry.genome.id));
                if !gp.exists() {
                    let gjson = serde_json::to_string_pretty(&entry.genome)?;
                    std::fs::write(gp, gjson)?;
                }
            }
        }
        Ok(())
    }

    pub fn find_genome(&self, dir: &Path, id: &str) -> Result<Genome, SessionError> {
        if let Some(entry) = self.archive.find_by_id(id) {
            return Ok(entry.genome.clone());
        }
        for b_arch in self.branch_archives.values() {
            if let Some(entry) = b_arch.find_by_id(id) {
                return Ok(entry.genome.clone());
            }
        }
        let gp = dir.join("genomes").join(format!("{id}.json"));
        if gp.exists() {
            let raw = std::fs::read_to_string(gp)?;
            return Ok(serde_json::from_str(&raw)?);
        }
        Err(SessionError::CandidateNotFound(id.to_string()))
    }

    pub fn find_entry(&self, id: &str) -> Option<&afterglow_eval::ArchiveEntry> {
        if let Some(e) = self.archive.find_by_id(id) {
            return Some(e);
        }
        for b_arch in self.branch_archives.values() {
            if let Some(e) = b_arch.find_by_id(id) {
                return Some(e);
            }
        }
        None
    }

    pub fn archive_for_branch(&self, branch_id: &str) -> &GravityArchive {
        if branch_id == "root" {
            &self.archive
        } else {
            self.branch_archives
                .get(branch_id)
                .unwrap_or(&self.archive)
        }
    }

    pub fn record_rating(
        &mut self,
        candidate_id: &str,
        score: f32,
        tags: Vec<String>,
        notes: String,
    ) -> Result<RatingRecord, SessionError> {
        let entry = self
            .find_entry(candidate_id)
            .ok_or_else(|| SessionError::CandidateNotFound(candidate_id.to_string()))?
            .clone();

        let generators_used: Vec<String> = entry
            .genome
            .voices
            .iter()
            .map(|v| v.generator_kind_name().to_string())
            .collect();
        let mut effects_used: Vec<String> = Vec::new();
        for v in &entry.genome.voices {
            for e in &v.chain {
                effects_used.push(e.kind_name().to_string());
            }
        }
        for e in &entry.genome.master_chain {
            effects_used.push(e.kind_name().to_string());
        }

        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let record = RatingRecord {
            candidate_id: candidate_id.to_string(),
            genome_hash: entry.genome.content_hash(),
            rating: score.clamp(1.0, 10.0),
            tags,
            notes,
            features: entry.eval.features.clone(),
            generators_used,
            effects_used,
            timestamp_secs: ts,
        };
        self.taste.add_rating(record.clone());
        Ok(record)
    }
}
