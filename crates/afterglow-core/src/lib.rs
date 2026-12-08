pub mod audio;
pub mod discovery;
pub mod error;
pub mod genome;
pub mod metrics;
pub mod plugin;
pub mod rating;
pub mod rng;
pub mod source;

pub use audio::StereoBuffer;
pub use discovery::{
    AblationProbeItem, AblationReport, CorridorMetric, DiscoveryBranch, DiscoveryTree, Invariant,
    InvariantProposal, InvariantSource,
};
pub use error::{CoreError, CoreResult};
pub use genome::{
    Arrangement, EffectNode, FilterMode, GeneratorNode, Genome, MacroCurve, PhraseForm, ScaleMode,
    SharedGroove, SongChapter, StemKind, VoiceRole, VoiceSpec,
};
pub use metrics::{EvaluationResult, FeatureVector, GravityCoords, RejectReason, SanitizerReport};
pub use plugin::MacroPlugin;
pub use rating::{RatingRecord, TasteProfile};
pub use rng::DeterministicRng;
pub use source::{SourceBank, SourceStems, SourceTrack, SourceTrackMeta};
