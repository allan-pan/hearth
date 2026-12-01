//! What a table is made of: immutable files, and snapshots that list them.

use std::path::PathBuf;
use std::sync::Arc;

use arrow::datatypes::Schema;

use crate::value::Literal;

/// Per-file column stats. `None` min/max means unknown and never prunes the file.
#[derive(Debug, Clone)]
pub struct ColumnStats {
    pub name: String,
    pub min: Option<Literal>,
    pub max: Option<Literal>,
    pub null_count: u64,
}

#[derive(Debug, Clone)]
pub struct TableFile {
    pub id: u64,
    pub path: PathBuf,
    pub row_count: u64,
    pub size_bytes: u64,
    pub stats: Vec<ColumnStats>,
}

/// Immutable table view at one version; concurrent writes don't affect scans reading it.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub version: u64,
    pub files: Vec<TableFile>,
    /// Shared by all files; empty `files` is valid.
    pub schema: Arc<Schema>,
}
