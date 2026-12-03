use std::fmt;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use storage::scan::{Predicate, Projection};
use storage::stream::{self, BatchStream};
use storage::table::Snapshot;

use crate::error::EngineResult;
use crate::exec::{SlotValue, Source};

pub struct ScanSource {
    pub runtime: Arc<StorageRuntime>,
    pub snapshot: Snapshot,
    pub projection: Projection,
    pub predicate: Predicate,
    pub limit: Option<usize>,
    pub table: String,
}

impl ScanSource {
    pub fn new(
        table: impl Into<String>,
        runtime: Arc<StorageRuntime>,
        snapshot: Snapshot,
        projection: Projection,
    ) -> Self {
        Self {
            table: table.into(),
            runtime,
            snapshot,
            projection,
            predicate: Predicate::True,
            limit: None,
        }
    }

    #[cfg(test)]
    pub fn all_columns(
        table: impl Into<String>,
        runtime: Arc<StorageRuntime>,
        snapshot: Snapshot,
    ) -> Self {
        let projection = Projection::all(&snapshot.schema);
        Self::new(table, runtime, snapshot, projection)
    }
}

impl Source for ScanSource {
    type Global = BatchStream;
    type Local = ();

    fn init_global(&self, _slots: &[SlotValue]) -> EngineResult<Self::Global> {
        Ok(stream::scan(
            &self.runtime,
            &self.snapshot,
            &self.projection,
            &self.predicate,
            self.limit,
        )?)
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    fn next(
        &self,
        global: &Self::Global,
        _local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        Ok(global.next_batch().transpose()?)
    }

    fn cancel(&self, global: &Self::Global) {
        global.cancel();
    }
}

impl fmt::Display for ScanSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Scan({}", self.table)?;
        if !self.projection.is_all(&self.snapshot.schema) {
            write!(f, ", cols=[{}]", self.projection.columns.join(", "))?;
        }
        if !matches!(self.predicate, Predicate::True) {
            write!(f, ", filter=[{}]", self.predicate)?;
        }
        if let Some(limit) = self.limit {
            write!(f, ", limit={limit}")?;
        }
        write!(f, ")")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use storage::write::write_tablefile;

    use super::*;
    use crate::error::EngineError;

    fn write_test_snapshot(
        runtime: &StorageRuntime,
        schema: SchemaRef,
        files: Vec<Vec<ArrayRef>>,
    ) -> (Snapshot, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let table_files = files
            .into_iter()
            .enumerate()
            .map(|(i, cols)| {
                let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
                write_tablefile(runtime, dir.path(), i as u64 + 1, batch).unwrap()
            })
            .collect();
        (
            Snapshot {
                version: 0,
                schema,
                files: table_files,
            },
            dir,
        )
    }

    #[test]
    fn scans_all_files_and_matches_snapshot_schema() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let (snapshot, _dir) = write_test_snapshot(
            &runtime,
            schema.clone(),
            vec![
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(StringViewArray::from(vec![Some("a"), None])),
                ],
                vec![
                    Arc::new(Int64Array::from(vec![3])),
                    Arc::new(StringViewArray::from(vec![Some("c")])),
                ],
            ],
        );

        let source = ScanSource::all_columns("people", runtime, snapshot);
        let global = source.init_global(&[]).unwrap();

        let mut ids = Vec::new();
        while let Some(batch) = source.next(&global, &mut ()).unwrap() {
            assert_eq!(batch.schema(), schema);
            ids.extend(
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied(),
            );
        }
        ids.sort();
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn scans_subset_and_reordered_projection() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        let (snapshot, _dir) = write_test_snapshot(
            &runtime,
            schema,
            vec![vec![
                Arc::new(Int64Array::from(vec![10, 20])),
                Arc::new(StringViewArray::from(vec![Some("x"), None])),
            ]],
        );

        let source = ScanSource {
            table: "people".into(),
            runtime,
            snapshot,
            projection: Projection::new(["name"]),
            predicate: Predicate::True,
            limit: None,
        };
        let global = source.init_global(&[]).unwrap();
        let batch = source.next(&global, &mut ()).unwrap().unwrap();
        assert_eq!(
            batch.schema(),
            Arc::new(Schema::new(vec![Field::new(
                "name",
                DataType::Utf8View,
                true
            )]))
        );
        let names: Vec<Option<&str>> = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(names, vec![Some("x"), None]);
    }

    #[test]
    fn storage_read_error_maps_to_engine_storage_error() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let (mut snapshot, _dir) = write_test_snapshot(
            &runtime,
            schema,
            vec![vec![Arc::new(Int64Array::from(vec![1]))]],
        );
        snapshot.files[0].path = snapshot.files[0].path.with_file_name("missing.vortex");

        let source = ScanSource::all_columns("people", runtime, snapshot);
        let global = source.init_global(&[]).unwrap();
        assert!(matches!(
            source.next(&global, &mut ()),
            Err(EngineError::Storage(_))
        ));
    }

    #[test]
    fn multiple_threads_pull_disjoint_batches_from_shared_scan() {
        let runtime = Arc::new(StorageRuntime::new(2, 2).unwrap());
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let (snapshot, _dir) = write_test_snapshot(
            &runtime,
            schema,
            vec![
                vec![Arc::new(Int64Array::from(vec![1, 2]))],
                vec![Arc::new(Int64Array::from(vec![3, 4]))],
                vec![Arc::new(Int64Array::from(vec![5, 6]))],
                vec![Arc::new(Int64Array::from(vec![7, 8]))],
            ],
        );

        let source = ScanSource::all_columns("people", runtime, snapshot);
        let global = source.init_global(&[]).unwrap();
        let collected = Mutex::new(Vec::new());

        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    while let Some(batch) = source.next(&global, &mut ()).unwrap() {
                        let ids = batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .values();
                        collected.lock().unwrap().extend_from_slice(ids);
                    }
                });
            }
        });

        let mut ids = collected.into_inner().unwrap();
        ids.sort();
        assert_eq!(ids, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn cancel_stops_subsequent_next_calls() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let (snapshot, _dir) = write_test_snapshot(
            &runtime,
            schema,
            vec![
                vec![Arc::new(Int64Array::from(vec![1, 2]))],
                vec![Arc::new(Int64Array::from(vec![3, 4]))],
            ],
        );

        let source = ScanSource::all_columns("people", runtime, snapshot);
        let global = source.init_global(&[]).unwrap();

        assert!(source.next(&global, &mut ()).unwrap().is_some());
        source.cancel(&global);
        assert!(source.next(&global, &mut ()).unwrap().is_none());
    }
}
