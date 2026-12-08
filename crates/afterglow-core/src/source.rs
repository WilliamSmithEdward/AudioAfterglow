use crate::audio::StereoBuffer;
use crate::error::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};

/// Metadata & musical DNA extracted from a source track.
/// Note: Stores a cryptographic fingerprint rather than raw filenames so serialized
/// genomes and public telemetry remain completely asset-agnostic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceTrackMeta {
    pub id: usize,
    pub fingerprint: String,
    pub sample_rate: u32,
    pub total_frames: usize,
    pub duration_secs: f32,
    pub bpm: f32,
    pub beat_frames: Vec<usize>,
    pub onset_frames: Vec<usize>,
    pub chroma_profile: [f32; 12],
    pub key_root: u8,
    pub dominant_scale: Vec<u8>,
    pub snip_start_frame: usize,
    pub snip_len_frames: usize,
}

impl SourceTrackMeta {
    pub fn beats_to_samples(&self, beats: f32, sample_rate: u32) -> usize {
        let bpm = self.bpm.clamp(45.0, 220.0);
        let secs_per_beat = 60.0 / bpm;
        ((beats * secs_per_beat * sample_rate as f32).round() as usize).max(1)
    }
}

/// Precomputed source stems for fast, zero-recompute access during massive fuzzing.
#[derive(Debug, Clone)]
pub struct SourceStems {
    pub full: StereoBuffer,
    pub harmonic: StereoBuffer,
    pub percussive: StereoBuffer,
}

impl SourceStems {
    pub fn downsample_half(&self) -> Self {
        Self {
            full: self.full.downsample_half(),
            harmonic: self.harmonic.downsample_half(),
            percussive: self.percussive.downsample_half(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SourceTrack {
    pub meta: SourceTrackMeta,
    /// Full-length audio buffer (used when rendering full track outputs).
    pub full_audio: StereoBuffer,
    /// Active snip stems at full sample rate (for crisp audition renders).
    pub snip_stems: SourceStems,
    /// Half-rate snip stems (for ultra-fast Tier-1 evolutionary search).
    pub fast_stems: SourceStems,
}

/// Multi-track native source bank. Works identically for N = 1 or N > 1 tracks.
#[derive(Debug, Clone)]
pub struct SourceBank {
    pub sample_rate: u32,
    pub tracks: Vec<SourceTrack>,
}

impl SourceBank {
    pub fn new(tracks: Vec<SourceTrack>) -> CoreResult<Self> {
        let first = tracks.first().ok_or(CoreError::EmptySourceBank)?;
        let sr = first.meta.sample_rate;
        Ok(Self {
            sample_rate: sr,
            tracks,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    #[inline]
    pub fn get(&self, source_id: usize) -> &SourceTrack {
        &self.tracks[source_id % self.tracks.len()]
    }

    pub fn fingerprints(&self) -> Vec<String> {
        self.tracks.iter().map(|t| t.meta.fingerprint.clone()).collect()
    }
}
