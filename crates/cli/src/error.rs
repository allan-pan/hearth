//! Error types for the `hearth` CLI.

use std::fmt;
use std::io;

use arrow::error::ArrowError;
use engine::error::EngineError;
use storage::error::StorageError;

pub(crate) type CliResult<T> = Result<T, CliError>;

#[derive(Debug)]
pub(crate) enum CliError {
    /// Stdin, stdout, or stderr I/O failure; aborts the session immediately.
    StreamIo(io::Error),
    /// CLI, SQL, or storage failure; printed to stderr without ending an interactive REPL.
    Recoverable(String),
}

impl CliError {
    pub(crate) fn is_recoverable(&self) -> bool {
        matches!(self, Self::Recoverable(_))
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StreamIo(e) => write!(f, "{e}"),
            Self::Recoverable(msg) => f.write_str(msg),
        }
    }
}

impl From<io::Error> for CliError {
    fn from(e: io::Error) -> Self {
        Self::StreamIo(e)
    }
}

impl From<ArrowError> for CliError {
    fn from(e: ArrowError) -> Self {
        match e {
            ArrowError::IoError(_, io_err) => Self::StreamIo(io_err),
            other => Self::Recoverable(other.to_string()),
        }
    }
}

impl From<EngineError> for CliError {
    fn from(e: EngineError) -> Self {
        Self::Recoverable(e.to_string())
    }
}

impl From<StorageError> for CliError {
    fn from(e: StorageError) -> Self {
        Self::Recoverable(e.to_string())
    }
}
