use std::fmt;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use storage::ordered::{self, OrderedScanHandle, OrderedScanWorker, SplitAlignment};
use storage::runtime::StorageRuntime;
use storage::scan::{Predicate, Projection};
use storage::stream::{self, ScanHandle, ScanWorker};
use storage::table::Snapshot;

use crate::error::{EngineError, EngineResult};
use crate::exec::join::{
    CompiledRuntimeFilters, RuntimeFilterInit, RuntimeFilterScratch, RuntimeFilterSpec,
};
use crate::exec::{ExecContext, SlotValue, Source};

pub struct ScanSource {
    pub runtime: Arc<StorageRuntime>,
    pub snapshot: Snapshot,
    pub projection: Projection,
    pub predicate: Predicate,
    pub limit: Option<usize>,
    pub table: String,
    pub runtime_filters: Vec<RuntimeFilterSpec>,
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
            runtime_filters: Vec::new(),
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

pub struct ScanSourceGlobal(ScanGlobalState);

enum ScanGlobalState {
    Empty,
    Active {
        handle: ScanHandle,
        filters: Option<CompiledRuntimeFilters>,
    },
}

pub struct ScanSourceLocal(ScanLocalState);

enum ScanLocalState {
    Empty,
    Active {
        worker: ScanWorker,
        scratch: RuntimeFilterScratch,
    },
}

impl Source for ScanSource {
    type Global = ScanSourceGlobal;
    type Local = ScanSourceLocal;

    async fn init_global(
        &self,
        slots: &[SlotValue],
        ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<Self::Global> {
        if self.limit.is_some() && !self.runtime_filters.is_empty() {
            return Err(EngineError::Execution(
                "runtime filters cannot be attached to a scan with a pushed-down limit".into(),
            ));
        }

        let mut effective_predicate = self.predicate.clone();
        let filters = if !self.runtime_filters.is_empty() {
            match CompiledRuntimeFilters::compile(
                &self.runtime_filters,
                slots,
                &self.projection,
                &self.snapshot.schema,
                &mut effective_predicate,
                ctx.enable_runtime_filters,
            )? {
                RuntimeFilterInit::Empty => return Ok(ScanSourceGlobal(ScanGlobalState::Empty)),
                RuntimeFilterInit::Active(compiled) => compiled.has_blooms().then_some(compiled),
            }
        } else {
            None
        };

        let handle = stream::scan_parallel_async(
            &self.runtime,
            &self.snapshot,
            &self.projection,
            &effective_predicate,
            self.limit,
            worker_count,
        )
        .await?;
        Ok(ScanSourceGlobal(ScanGlobalState::Active {
            handle,
            filters,
        }))
    }

    fn init_local(&self, global: &Self::Global, _worker_id: usize) -> Self::Local {
        match &global.0 {
            ScanGlobalState::Empty => ScanSourceLocal(ScanLocalState::Empty),
            ScanGlobalState::Active { handle, .. } => ScanSourceLocal(ScanLocalState::Active {
                worker: handle.worker(),
                scratch: RuntimeFilterScratch::default(),
            }),
        }
    }

    async fn next(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        let (ScanGlobalState::Active { filters, .. }, ScanLocalState::Active { worker, scratch }) =
            (&global.0, &mut local.0)
        else {
            return Ok(None);
        };
        let Some(filters) = filters else {
            return Ok(worker.next_batch().await.transpose()?);
        };
        loop {
            let Some(batch) = worker.next_batch().await.transpose()? else {
                return Ok(None);
            };
            if let Some(filtered) = filters.filter_batch(batch, scratch)? {
                return Ok(Some(filtered));
            }
            tokio::task::consume_budget().await;
        }
    }

    fn cancel(&self, global: &Self::Global) {
        if let ScanGlobalState::Active { handle, .. } = &global.0 {
            handle.cancel();
        }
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
        if !self.runtime_filters.is_empty() {
            write!(f, ", rf=[")?;
            for (i, rf) in self.runtime_filters.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", rf.build_slot)?;
            }
            write!(f, "]")?;
        }
        write!(f, ")")
    }
}

/// Ordered scan source that partitions a sorted table snapshot across workers by leading sort-key
/// ranges and streams each partition in global `ASC NULLS LAST` sort order.
pub struct OrderedScanSource {
    pub runtime: Arc<StorageRuntime>,
    pub snapshot: Snapshot,
    pub projection: Projection,
    pub predicate: Predicate,
    pub alignment: SplitAlignment,
    pub table: String,
}

impl OrderedScanSource {
    pub fn new(
        table: impl Into<String>,
        runtime: Arc<StorageRuntime>,
        snapshot: Snapshot,
        projection: Projection,
        alignment: SplitAlignment,
    ) -> Self {
        Self {
            table: table.into(),
            runtime,
            snapshot,
            projection,
            predicate: Predicate::True,
            alignment,
        }
    }
}

impl Source for OrderedScanSource {
    type Global = OrderedScanHandle;
    type Local = Option<OrderedScanWorker>;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<Self::Global> {
        let ranges = ordered::plan_key_ranges(
            &self.runtime,
            &[&self.snapshot],
            self.alignment,
            worker_count,
        )
        .await?;
        Ok(ordered::scan_ordered_async(
            &self.runtime,
            &self.snapshot,
            &self.projection,
            &self.predicate,
            ranges,
        )
        .await?)
    }

    fn init_local(&self, global: &Self::Global, worker_id: usize) -> Self::Local {
        global.take_worker(worker_id)
    }

    async fn next(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        let Some(worker) = local.as_mut() else {
            return Ok(None);
        };
        Ok(worker.next_batch().await.transpose()?)
    }

    fn cancel(&self, global: &Self::Global) {
        global.cancel();
    }
}

impl fmt::Display for OrderedScanSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "OrderedScan({}", self.table)?;
        if !self.projection.is_all(&self.snapshot.schema) {
            write!(f, ", cols=[{}]", self.projection.columns.join(", "))?;
        }
        if !matches!(self.predicate, Predicate::True) {
            write!(f, ", filter=[{}]", self.predicate)?;
        }
        if let SplitAlignment::TimeBucketNanos(interval) = self.alignment {
            write!(f, ", align={interval}ns")?;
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
        let ctx = ExecContext::new(runtime.clone());
        let mut ids = runtime.handle().block_on(async {
            let global = source.init_global(&[], &ctx, 1).await.unwrap();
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
            runtime_filters: Vec::new(),
        };
        let ctx = ExecContext::new(runtime.clone());
        let batch = runtime
            .handle()
            .block_on(async {
                let global = source.init_global(&[], &ctx, 1).await.unwrap();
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
        let ctx = ExecContext::new(runtime.clone());
        assert!(matches!(
            runtime.handle().block_on(async {
                let global = source.init_global(&[], &ctx, 1).await?;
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
        let ctx = ExecContext::new(runtime.clone());
        let mut ids = runtime.handle().block_on(async {
            let global = Arc::new(source.init_global(&[], &ctx, 4).await.unwrap());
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
        let ctx = ExecContext::new(runtime.clone());

        runtime.handle().block_on(async {
            let global = source.init_global(&[], &ctx, 1).await.unwrap();
            let mut local = source.init_local(&global, 0);
            assert!(source.next(&global, &mut local).await.unwrap().is_some());
            source.cancel(&global);
            assert!(source.next(&global, &mut local).await.unwrap().is_none());
        });
    }

    #[test]
    fn ordered_scan_source_streams_sorted_partitions_handles_extra_workers_and_respects_limit() {
        use std::num::NonZeroUsize;
        use storage::compact::CompactionConfig;
        use storage::ingest::{SyncPolicy, TableWriter, WriteConfig};
        use storage::table::TableSpec;

        use crate::exec::{
            CollectSink, LimitOp, PhysicalOperator, PhysicalSink, PhysicalSource, Pipeline,
            execute_async,
        };
        use crate::physical::PhysicalPlan;

        let rt = Arc::new(StorageRuntime::new(4).unwrap());
        let schema = Arc::new(Schema::new(vec![
            Field::new("sym", DataType::Utf8View, false),
            Field::new("id", DataType::Int64, false),
        ]));
        let dir = tempfile::tempdir().unwrap();
        let spec = TableSpec::new(schema.clone(), ["sym", "id"]).unwrap();
        let writer = TableWriter::create(
            Arc::clone(&rt),
            dir.path().join("tbl"),
            spec,
            WriteConfig {
                sync: SyncPolicy::None,
                flush_rows: NonZeroUsize::new(10_000_000).unwrap(),
                compaction: CompactionConfig::disabled(),
            },
        )
        .unwrap();

        let syms = ["AAPL", "GOOG", "MSFT", "TSLA"];
        let mut sym_col = Vec::with_capacity(40_000);
        let mut id_col = Vec::with_capacity(40_000);
        for (s_idx, s) in syms.iter().enumerate() {
            for j in 0..10_000i64 {
                sym_col.push(*s);
                id_col.push(s_idx as i64 * 10_000 + j);
            }
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from(sym_col)) as ArrayRef,
                Arc::new(Int64Array::from(id_col)) as ArrayRef,
            ],
        )
        .unwrap();
        writer.append(batch).unwrap();
        writer.flush().unwrap();
        let snap = writer.snapshot();

        // Direct Source test: extra worker beyond partition_count returns Ok(None) immediately.
        let mut direct = OrderedScanSource::new(
            "quotes",
            Arc::clone(&rt),
            snap.clone(),
            Projection::all(&schema),
            SplitAlignment::Exact,
        );
        assert_eq!(format!("{direct}"), "OrderedScan(quotes)");
        direct.projection = Projection::new(["sym"]);
        direct.predicate = Predicate::Compare {
            column: "id".into(),
            op: storage::scan::CmpOp::Gt,
            value: storage::value::Literal::Int64(10),
        };
        direct.alignment = SplitAlignment::TimeBucketNanos(60_000_000_000);
        assert_eq!(
            format!("{direct}"),
            "OrderedScan(quotes, cols=[sym], filter=[id > 10], align=60000000000ns)"
        );
        direct.projection = Projection::all(&schema);
        direct.predicate = Predicate::True;
        direct.alignment = SplitAlignment::Exact;
        let ctx = ExecContext::new(Arc::clone(&rt));
        rt.handle().block_on(async {
            let global = direct.init_global(&[], &ctx, 8).await.unwrap();
            let mut extra = direct.init_local(&global, global.partition_count() + 1);
            assert!(direct.next(&global, &mut extra).await.unwrap().is_none());
            let mut w0 = direct.init_local(&global, 0);
            assert!(direct.next(&global, &mut w0).await.unwrap().is_some());
            direct.cancel(&global);
            assert!(direct.next(&global, &mut w0).await.unwrap().is_none());
        });

        // Pipeline without Limit is parallelizable and preserves global sort order across 4 workers.
        let ordered_pipeline = Pipeline {
            source: PhysicalSource::OrderedScan(OrderedScanSource::new(
                "quotes",
                Arc::clone(&rt),
                snap.clone(),
                Projection::all(&schema),
                SplitAlignment::Exact,
            )),
            operators: Vec::new(),
            sink: PhysicalSink::Collect(CollectSink),
        };
        assert!(ordered_pipeline.is_parallelizable(&[]));
        let plan = PhysicalPlan {
            schema: Arc::clone(&schema),
            pipelines: vec![ordered_pipeline],
        };
        let res = rt.handle().block_on(execute_async(plan, &ctx, 4)).unwrap();
        let got_ids: Vec<i64> = res
            .batches
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let expected: Vec<i64> = (0..40_000i64).collect();
        assert_eq!(got_ids, expected);

        // Pipeline with Limit MUST NOT be parallelizable so top-N prefix is exact.
        let limited_pipeline = Pipeline {
            source: PhysicalSource::OrderedScan(OrderedScanSource::new(
                "quotes",
                Arc::clone(&rt),
                snap,
                Projection::all(&schema),
                SplitAlignment::Exact,
            )),
            operators: vec![PhysicalOperator::Limit(LimitOp {
                skip: 5,
                fetch: Some(10),
            })],
            sink: PhysicalSink::Collect(CollectSink),
        };
        assert!(!limited_pipeline.is_parallelizable(&[]));
        let limited_plan = PhysicalPlan {
            schema,
            pipelines: vec![limited_pipeline],
        };
        let limited_res = rt
            .handle()
            .block_on(execute_async(limited_plan, &ctx, 4))
            .unwrap();
        let limited_ids: Vec<i64> = limited_res
            .batches
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(limited_ids, (5..15i64).collect::<Vec<_>>());
    }
}
