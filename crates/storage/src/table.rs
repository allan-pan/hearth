//! What a table is made of: immutable files, and snapshots that list them.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::UInt32Array;
use arrow::compute::{SortOptions, take_record_batch};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};

use crate::error::{StorageError, StorageResult};
use crate::reclaim::SnapshotLease;
use crate::value::Literal;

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

impl TableFile {
    pub fn path_in(dir: &Path, id: u64) -> PathBuf {
        dir.join(format!("{id}.vortex"))
    }

    pub(crate) fn parse_id(file_name: &str) -> Option<u64> {
        let digits = file_name.strip_suffix(".vortex")?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        digits.parse().ok()
    }
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub version: u64,
    pub files: Arc<[TableFile]>,
    pub schema: SchemaRef,
    pub sort_key: Arc<[String]>,
    pub mem_batches: Arc<[RecordBatch]>,
    pub(crate) pin: Option<Arc<SnapshotLease>>,
}

impl Snapshot {
    pub fn empty(schema: SchemaRef) -> Self {
        Snapshot {
            version: 0,
            files: Arc::new([]),
            schema,
            sort_key: Arc::new([]),
            mem_batches: Arc::new([]),
            pin: None,
        }
    }

    pub fn from_files(
        version: u64,
        schema: SchemaRef,
        files: impl IntoIterator<Item = TableFile>,
    ) -> Self {
        Snapshot {
            version,
            files: files.into_iter().collect(),
            schema,
            sort_key: Arc::new([]),
            mem_batches: Arc::new([]),
            pin: None,
        }
    }

    pub(crate) fn for_spec(spec: &TableSpec, files: &[TableFile]) -> Self {
        Snapshot {
            version: 0,
            files: Arc::from(files),
            schema: spec.schema().clone(),
            sort_key: spec.sort_key_arc(),
            mem_batches: Arc::new([]),
            pin: None,
        }
    }

    pub fn row_count(&self) -> u64 {
        let file_rows: u64 = self.files.iter().map(|f| f.row_count).sum();
        let mem_rows: u64 = self.mem_batches.iter().map(|b| b.num_rows() as u64).sum();
        file_rows + mem_rows
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableSpec {
    schema: SchemaRef,
    sort_key: Arc<[String]>,
}

impl TableSpec {
    pub fn new(
        schema: SchemaRef,
        sort_key: impl IntoIterator<Item = impl Into<String>>,
    ) -> StorageResult<Self> {
        let sort_key: Vec<String> = sort_key.into_iter().map(Into::into).collect();
        let mut seen = HashSet::with_capacity(sort_key.len());
        for key in &sort_key {
            if schema.field_with_name(key).is_err() {
                return Err(StorageError::Plan(format!(
                    "sort key column '{key}' not found in schema"
                )));
            }
            if !seen.insert(key.as_str()) {
                return Err(StorageError::Plan(format!(
                    "duplicate sort key column '{key}'"
                )));
            }
        }
        Ok(Self {
            schema,
            sort_key: Arc::from(sort_key),
        })
    }

    pub fn unsorted(schema: SchemaRef) -> Self {
        Self {
            schema,
            sort_key: Arc::new([]),
        }
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn sort_key(&self) -> &[String] {
        &self.sort_key
    }

    pub fn sort_key_arc(&self) -> Arc<[String]> {
        self.sort_key.clone()
    }
}

/// Builds a [`RowConverter`] configured for Hearth's global `ASC NULLS LAST` table sort order.
pub(crate) fn sort_key_converter(
    schema: &Schema,
    key_indices: &[usize],
) -> StorageResult<RowConverter> {
    let sort_fields: Vec<SortField> = key_indices
        .iter()
        .map(|&idx| {
            SortField::new_with_options(
                schema.field(idx).data_type().clone(),
                SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            )
        })
        .collect();
    Ok(RowConverter::new(sort_fields)?)
}

/// Sorts `batch` in `ASC NULLS LAST` order using `converter` over `key_indices`.
pub(crate) fn sort_batch_with_converter(
    batch: &RecordBatch,
    converter: &RowConverter,
    key_indices: &[usize],
) -> StorageResult<RecordBatch> {
    if batch.num_rows() <= 1 {
        return Ok(batch.clone());
    }
    let row_count = u32::try_from(batch.num_rows())
        .map_err(|_| StorageError::Internal("batch exceeds u32 row count for sorting".into()))?;
    let key_cols: Vec<_> = key_indices
        .iter()
        .map(|&idx| batch.column(idx).clone())
        .collect();
    let rows = converter.convert_columns(&key_cols)?;
    let mut indices: Vec<u32> = (0..row_count).collect();
    indices.sort_by(|&a, &b| rows.row(a as usize).cmp(&rows.row(b as usize)));
    if indices.windows(2).all(|w| w[0] < w[1]) {
        return Ok(batch.clone());
    }
    Ok(take_record_batch(batch, &UInt32Array::from(indices))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field, Schema};

    fn sample_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("symbol", DataType::Utf8View, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("price", DataType::Int64, false),
        ]))
    }

    #[test]
    fn table_spec_accepts_empty_and_valid_sort_keys() {
        let empty = TableSpec::unsorted(sample_schema());
        assert!(empty.sort_key().is_empty());

        let valid = TableSpec::new(sample_schema(), ["symbol", "ts"]).unwrap();
        assert_eq!(valid.sort_key(), &["symbol", "ts"]);
    }

    #[test]
    fn table_spec_rejects_missing_sort_key_column() {
        let result = TableSpec::new(sample_schema(), ["symbol", "missing"]);
        assert!(matches!(result, Err(StorageError::Plan(_))));
    }

    #[test]
    fn table_spec_rejects_duplicate_sort_key_column() {
        let result = TableSpec::new(sample_schema(), ["symbol", "ts", "symbol"]);
        assert!(matches!(result, Err(StorageError::Plan(_))));
    }

    #[test]
    fn snapshot_constructors_populate_expected_defaults() {
        let schema = sample_schema();
        let empty = Snapshot::empty(schema.clone());
        assert_eq!(empty.version, 0);
        assert_eq!(empty.schema, schema);
        assert!(empty.files.is_empty());
        assert!(empty.sort_key.is_empty());
        assert!(empty.mem_batches.is_empty());

        let file = TableFile {
            id: 1,
            path: TableFile::path_in(Path::new("."), 1),
            row_count: 10,
            size_bytes: 128,
            stats: vec![],
        };
        let snap = Snapshot::from_files(4, schema.clone(), [file]);
        assert_eq!(snap.version, 4);
        assert_eq!(snap.schema, schema);
        assert_eq!(snap.files.len(), 1);
        assert_eq!(snap.files[0].id, 1);
        assert!(snap.sort_key.is_empty());
        assert!(snap.mem_batches.is_empty());
    }
}
