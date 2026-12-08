pub mod audio;
pub mod error;
pub mod genome;
pub mod metrics;
pub mod plugin;
pub mod rating;
pub mod rng;
pub mod source;

pub use audio::StereoBuffer;
pub use error::{CoreError, CoreResult};
pub use genome::{EffectNode, FilterMode, GeneratorNode, Genome, MacroCurve, ScaleMode, StemKind, VoiceSpec};
pub use metrics::{EvaluationResult, FeatureVector, GravityCoords, RejectReason, SanitizerReport};
pub use plugin::MacroPlugin;
pub use rating::{RatingRecord, TasteProfile};
pub use rng::DeterministicRng;
pub use source::{SourceBank, SourceStems, SourceTrack, SourceTrackMeta};
