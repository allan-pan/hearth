use std::fmt;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use storage::scan::{Predicate, Projection};
use storage::stream::{self, ScanHandle, ScanWorker};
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
    type Global = ScanHandle;
    type Local = ScanWorker;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(stream::scan_parallel_async(
            &self.runtime,
            &self.snapshot,
            &self.projection,
            &self.predicate,
            self.limit,
            worker_count,
        )
        .await?)
    }

    fn init_local(&self, global: &Self::Global, _worker_id: usize) -> Self::Local {
        global.worker()
    }

    async fn next(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        Ok(local.next_batch().await.transpose()?)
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
        let table_files = files.into_iter().enumerate().map(|(i, cols)| {
            let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
            write_tablefile(runtime, dir.path(), i as u64 + 1, batch).unwrap()
        });
        (Snapshot::from_files(0, schema.clone(), table_files), dir)
    }

    #[test]
    fn scans_all_files_and_matches_snapshot_schema() {
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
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

        let source = ScanSource::all_columns("people", runtime.clone(), snapshot);
        let mut ids = runtime.handle().block_on(async {
            let global = source.init_global(&[], 1).await.unwrap();
            let mut local = source.init_local(&global, 0);
            let mut ids = Vec::new();
            while let Some(batch) = source.next(&global, &mut local).await.unwrap() {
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
            ids
        });
        ids.sort();
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn scans_subset_and_reordered_projection() {
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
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
            runtime: runtime.clone(),
            snapshot,
            projection: Projection::new(["name"]),
            predicate: Predicate::True,
            limit: None,
        };
        let batch = runtime
            .handle()
            .block_on(async {
                let global = source.init_global(&[], 1).await.unwrap();
                let mut local = source.init_local(&global, 0);
                source.next(&global, &mut local).await
            })
            .unwrap()
            .unwrap();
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
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let (mut snapshot, _dir) = write_test_snapshot(
            &runtime,
            schema,
            vec![vec![Arc::new(Int64Array::from(vec![1]))]],
        );
        let mut file = snapshot.files[0].clone();
        file.path = file.path.with_file_name("missing.vortex");
        snapshot.files = Arc::from([file]);

        let source = ScanSource::all_columns("people", runtime.clone(), snapshot);
        assert!(matches!(
            runtime.handle().block_on(async {
                let global = source.init_global(&[], 1).await?;
                let mut local = source.init_local(&global, 0);
                source.next(&global, &mut local).await
            }),
            Err(EngineError::Storage(_))
        ));
    }

    #[test]
    fn multiple_workers_pull_disjoint_batches_from_shared_scan() {
        let runtime = Arc::new(StorageRuntime::new(2).unwrap());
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

        let source = Arc::new(ScanSource::all_columns("people", runtime.clone(), snapshot));
        let mut ids = runtime.handle().block_on(async {
            let global = Arc::new(source.init_global(&[], 4).await.unwrap());
            let mut join_set = tokio::task::JoinSet::new();
            for worker_id in 0..4 {
                let source = source.clone();
                let global = global.clone();
                let mut local = source.init_local(&global, worker_id);
                join_set.spawn(async move {
                    let mut out = Vec::new();
                    while let Some(batch) = source.next(&global, &mut local).await.unwrap() {
                        let ids = batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap()
                            .values();
                        out.extend_from_slice(ids);
                    }
                    out
                });
            }
            let mut collected = Vec::new();
            while let Some(res) = join_set.join_next().await {
                collected.extend(res.unwrap());
            }
            collected
        });

        ids.sort();
        assert_eq!(ids, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn cancel_stops_subsequent_next_calls() {
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let (snapshot, _dir) = write_test_snapshot(
            &runtime,
            schema,
            vec![
                vec![Arc::new(Int64Array::from(vec![1, 2]))],
                vec![Arc::new(Int64Array::from(vec![3, 4]))],
            ],
        );

        let source = ScanSource::all_columns("people", runtime.clone(), snapshot);

        runtime.handle().block_on(async {
            let global = source.init_global(&[], 1).await.unwrap();
            let mut local = source.init_local(&global, 0);
            assert!(source.next(&global, &mut local).await.unwrap().is_some());
            source.cancel(&global);
            assert!(source.next(&global, &mut local).await.unwrap().is_none());
        });
    }
}
