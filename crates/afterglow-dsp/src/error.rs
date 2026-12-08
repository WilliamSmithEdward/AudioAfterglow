use thiserror::Error;

#[derive(Debug, Error)]
pub enum DspError {
    #[error("audio decode error: {0}")]
    Decode(String),
    #[error("audio encode error: {0}")]
    Encode(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("core error: {0}")]
    Core(#[from] afterglow_core::CoreError),
}

pub type DspResult<T> = Result<T, DspError>;
