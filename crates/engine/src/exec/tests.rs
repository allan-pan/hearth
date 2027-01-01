use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use arrow::array::Int64Array;
use arrow::datatypes::{DataType, Field, Schema};
use tokio::task::JoinSet;

use super::*;
use crate::physical::PhysicalPlan;

fn test_runtime(threads: usize) -> Arc<StorageRuntime> {
    Arc::new(StorageRuntime::new(threads).unwrap())
}

fn drive_sync<S: Source, O: Operator, K: Sink>(
    source: S,
    operators: Vec<O>,
    sink: K,
    slots: &[SlotValue],
    workers: usize,
) -> EngineResult<K::Output> {
    let rt = test_runtime(workers);
    let ctx = ExecContext::new(rt.clone());
    rt.handle()
        .block_on(drive_async(source, operators, sink, slots, &ctx, workers))
}

struct CountingSource {
    batches: Vec<RecordBatch>,
    pulls: Arc<AtomicUsize>,
}

impl CountingSource {
    fn new(batches: Vec<RecordBatch>) -> (Self, Arc<AtomicUsize>) {
        let pulls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                batches,
                pulls: pulls.clone(),
            },
            pulls,
        )
    }
}

impl Source for CountingSource {
    type Global = ();
    type Local = usize;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }
    fn init_local(&self, _global: &(), _worker_id: usize) -> usize {
        0
    }
    async fn next(&self, _global: &(), index: &mut usize) -> EngineResult<Option<RecordBatch>> {
        self.pulls.fetch_add(1, Ordering::SeqCst);
        let batch = self.batches.get(*index).cloned();
        if batch.is_some() {
            *index += 1;
        }
        Ok(batch)
    }
}

enum TestOp {
    /// Emits `HaveMoreOutput` `n - 1` times, then `NeedMoreInput(Some)` on the `n`-th call.
    Repeat(usize),
    /// Emits `Finished(Some)` on the `n`-th batch (or `Finished(None)` if `n == 0`).
    StopAfter(usize),
    /// Drops every batch with `NeedMoreInput(None)`.
    DropAll,
}

enum TestOpLocal {
    Repeat { emitted: usize },
    StopAfter { seen: usize },
    DropAll,
}

impl Operator for TestOp {
    type Global = ();
    type Local = TestOpLocal;

    fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<()> {
        Ok(())
    }
    fn init_local(&self, _global: &()) -> TestOpLocal {
        match self {
            Self::Repeat(_) => TestOpLocal::Repeat { emitted: 0 },
            Self::StopAfter(_) => TestOpLocal::StopAfter { seen: 0 },
            Self::DropAll => TestOpLocal::DropAll,
        }
    }
    async fn execute(
        &self,
        _global: &(),
        local: &mut TestOpLocal,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        match (self, local) {
            (Self::Repeat(times), TestOpLocal::Repeat { emitted }) => {
                *emitted += 1;
                if *emitted < *times {
                    Ok(OperatorResult::HaveMoreOutput(input.clone()))
                } else {
                    *emitted = 0;
                    Ok(OperatorResult::NeedMoreInput(Some(input.clone())))
                }
            }
            (Self::StopAfter(limit), TestOpLocal::StopAfter { seen }) => {
                if *limit == 0 {
                    return Ok(OperatorResult::Finished(None));
                }
                *seen += 1;
                if *seen == *limit {
                    Ok(OperatorResult::Finished(Some(input.clone())))
                } else {
                    Ok(OperatorResult::NeedMoreInput(Some(input.clone())))
                }
            }
            (Self::DropAll, TestOpLocal::DropAll) => Ok(OperatorResult::NeedMoreInput(None)),
            _ => unreachable!(),
        }
    }
}

struct RecordingSink {
    stop_after: Option<usize>,
}

struct RecordingGlobal {
    batches: Vec<RecordBatch>,
    combined: bool,
    finalized: bool,
}

impl Sink for RecordingSink {
    type Global = RecordingGlobal;
    type Local = Vec<RecordBatch>;
    type Output = RecordingGlobal;

    fn init_global(
        &self,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<RecordingGlobal> {
        Ok(RecordingGlobal {
            batches: Vec::new(),
            combined: false,
            finalized: false,
        })
    }
    fn init_local(&self, _global: &RecordingGlobal) -> Vec<RecordBatch> {
        Vec::new()
    }
    async fn sink(
        &self,
        _global: &RecordingGlobal,
        local: &mut Vec<RecordBatch>,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        local.push(input);
        if self.stop_after == Some(local.len()) {
            Ok(SinkResult::Finished)
        } else {
            Ok(SinkResult::NeedMoreInput)
        }
    }
    fn combine(&self, global: &mut RecordingGlobal, local: Vec<RecordBatch>) -> EngineResult<()> {
        assert!(!global.finalized, "combine must run before finalize");
        global.batches.extend(local);
        global.combined = true;
        Ok(())
    }
    async fn finalize(
        &self,
        mut global: RecordingGlobal,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<RecordingGlobal> {
        assert!(global.combined, "finalize must run after combine");
        global.finalized = true;
        Ok(global)
    }
}

#[test]
fn empty_source_still_calls_combine_and_finalize() {
    let (source, pulls) = CountingSource::new(Vec::new());
    let sink = RecordingSink { stop_after: None };
    let out = drive_sync::<_, TestOp, _>(source, Vec::new(), sink, &[], 1).unwrap();

    assert_eq!(pulls.load(Ordering::SeqCst), 1);
    assert!(out.batches.is_empty());
    assert!(out.combined);
    assert!(out.finalized);
}

#[test]
fn have_more_output_recalls_operator_with_same_input() {
    let (source, pulls) = CountingSource::new(vec![int_batch(&[1, 2]), int_batch(&[3])]);
    let sink = RecordingSink { stop_after: None };
    // Repeat(3) emits HaveMoreOutput twice, then NeedMoreInput(Some) on the 3rd call.
    let out = drive_sync(source, vec![TestOp::Repeat(3)], sink, &[], 1).unwrap();

    assert_eq!(pulls.load(Ordering::SeqCst), 3); // 2 batches + final None
    assert_eq!(
        collect_values(&out.batches),
        vec![1, 2, 1, 2, 1, 2, 3, 3, 3]
    );
    assert!(out.combined && out.finalized);
}

#[test]
fn finished_operator_stops_pulling_from_source() {
    let (source, pulls) = CountingSource::new(vec![
        int_batch(&[1]),
        int_batch(&[2]),
        int_batch(&[3]),
        int_batch(&[4]),
    ]);
    let sink = RecordingSink { stop_after: None };
    let out = drive_sync(source, vec![TestOp::StopAfter(2)], sink, &[], 1).unwrap();

    assert_eq!(pulls.load(Ordering::SeqCst), 2);
    assert_eq!(collect_values(&out.batches), vec![1, 2]);
    assert!(out.combined && out.finalized);
}

#[test]
fn finished_downstream_of_have_more_output_stops_immediately() {
    let (source, pulls) = CountingSource::new(vec![int_batch(&[10]), int_batch(&[20])]);
    let sink = RecordingSink { stop_after: None };
    // Repeat(3) wants to emit [10] three times, but StopAfter(2) finishes on the 2nd.
    let out = drive_sync(
        source,
        vec![TestOp::Repeat(3), TestOp::StopAfter(2)],
        sink,
        &[],
        1,
    )
    .unwrap();

    assert_eq!(pulls.load(Ordering::SeqCst), 1);
    assert_eq!(collect_values(&out.batches), vec![10, 10]);
    assert!(out.combined && out.finalized);
}

#[test]
fn need_more_input_none_drops_batches_without_calling_sink() {
    let (source, pulls) = CountingSource::new(vec![int_batch(&[1]), int_batch(&[2])]);
    let sink = RecordingSink { stop_after: None };
    let out = drive_sync(source, vec![TestOp::DropAll], sink, &[], 1).unwrap();

    assert_eq!(pulls.load(Ordering::SeqCst), 3);
    assert!(out.batches.is_empty());
    assert!(out.combined && out.finalized);
}

#[test]
fn sink_finished_stops_pulling_from_source() {
    let (source, pulls) =
        CountingSource::new(vec![int_batch(&[1]), int_batch(&[2]), int_batch(&[3])]);
    let sink = RecordingSink {
        stop_after: Some(1),
    };
    let out = drive_sync::<_, TestOp, _>(source, Vec::new(), sink, &[], 1).unwrap();

    assert_eq!(pulls.load(Ordering::SeqCst), 1);
    assert_eq!(collect_values(&out.batches), vec![1]);
    assert!(out.combined && out.finalized);
}

#[test]
fn physical_operator_pipeline_filters_projects_and_limits_early() {
    use crate::expr::{BinaryOp, Expr, ScalarValue};

    let (source, pulls) = CountingSource::new(vec![
        int_batch(&[1, 2, 3]),
        int_batch(&[4, 5, 6]),
        int_batch(&[7, 8, 9]),
    ]);
    let projected_schema = Arc::new(Schema::new(vec![Field::new(
        "doubled",
        DataType::Int64,
        false,
    )]));
    let x = || Expr::Column {
        index: 0,
        name: "x".into(),
    };
    let operators = vec![
        PhysicalOperator::Filter(FilterOp {
            predicate: Expr::Binary {
                left: Box::new(x()),
                op: BinaryOp::Gt,
                right: Box::new(Expr::Literal(ScalarValue::Int64(2))),
            },
        }),
        PhysicalOperator::Project(ProjectOp {
            exprs: vec![Expr::Binary {
                left: Box::new(x()),
                op: BinaryOp::Multiply,
                right: Box::new(Expr::Literal(ScalarValue::Int64(2))),
            }],
            schema: projected_schema.clone(),
        }),
        PhysicalOperator::Limit(LimitOp {
            skip: 1,
            fetch: Some(2),
        }),
    ];
    let sink = RecordingSink { stop_after: None };
    let out = drive_sync(source, operators, sink, &[], 1).unwrap();

    // Batch 1 yields [3] (skipped), Batch 2 yields [4, 5, 6] -> emits [8, 10] and finishes.
    // Batch 3 is never pulled.
    assert_eq!(pulls.load(Ordering::SeqCst), 2);
    assert_eq!(collect_values(&out.batches), vec![8, 10]);
    assert_eq!(out.batches[0].schema(), projected_schema);
    assert!(out.combined && out.finalized);
}

#[test]
fn run_empty_pipeline_returns_empty_batches() {
    let rt = test_runtime(1);
    let ctx = ExecContext::new(rt.clone());
    let pipeline = Pipeline {
        source: PhysicalSource::Empty,
        operators: Vec::new(),
        sink: PhysicalSink::Collect(CollectSink),
    };
    let batches = rt
        .handle()
        .block_on(run_async(pipeline, &[], &ctx, 1))
        .unwrap()
        .into_batches()
        .unwrap();
    assert!(batches.is_empty());
}

#[test]
fn run_scan_pipeline_filters_projects_and_collects() {
    use storage::table::Snapshot;
    use storage::write::write_tablefile;

    use crate::expr::{BinaryOp, Expr, ScalarValue};

    let runtime = test_runtime(1);
    let dir = tempfile::tempdir().unwrap();
    let batch = int_batch(&[1, 2, 3, 4, 5]);
    let schema = batch.schema();
    let file = write_tablefile(&runtime, dir.path(), 1, batch).unwrap();
    let snapshot = Snapshot::from_files(0, schema, vec![file]);

    let projected_schema = Arc::new(Schema::new(vec![Field::new(
        "doubled",
        DataType::Int64,
        false,
    )]));
    let x = || Expr::Column {
        index: 0,
        name: "x".into(),
    };
    let pipeline = Pipeline {
        source: PhysicalSource::Scan(ScanSource::all_columns("t", runtime.clone(), snapshot)),
        operators: vec![
            PhysicalOperator::Filter(FilterOp {
                predicate: Expr::Binary {
                    left: Box::new(x()),
                    op: BinaryOp::Gt,
                    right: Box::new(Expr::Literal(ScalarValue::Int64(2))),
                },
            }),
            PhysicalOperator::Project(ProjectOp {
                exprs: vec![Expr::Binary {
                    left: Box::new(x()),
                    op: BinaryOp::Multiply,
                    right: Box::new(Expr::Literal(ScalarValue::Int64(2))),
                }],
                schema: projected_schema.clone(),
            }),
            PhysicalOperator::Limit(LimitOp {
                skip: 0,
                fetch: Some(2),
            }),
        ],
        sink: PhysicalSink::Collect(CollectSink),
    };

    let ctx = ExecContext::new(runtime.clone());
    let batches = runtime
        .handle()
        .block_on(run_async(pipeline, &[], &ctx, 1))
        .unwrap()
        .into_batches()
        .unwrap();
    assert_eq!(collect_values(&batches), vec![6, 8]);
    assert_eq!(batches[0].schema(), projected_schema);
}

#[test]
fn pipeline_handoff_via_slot_source_and_batch_slicing() {
    let (source1, _) = CountingSource::new(vec![int_batch(&[1, 2, 3, 4]), int_batch(&[5, 6, 7])]);
    let batches0 = drive_sync::<_, TestOp, _>(source1, Vec::new(), CollectSink, &[], 1).unwrap();
    let slots = vec![SlotValue::Batches(batches0)];

    let source2 = SlotSource::new(SlotId(0)).with_batch_size(3);
    let batches = drive_sync::<_, TestOp, _>(source2, Vec::new(), CollectSink, &slots, 1).unwrap();

    let chunk_sizes: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(chunk_sizes, vec![3, 1, 3]);
    assert_eq!(collect_values(&batches), vec![1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn unordered_slot_source_distributes_slices_across_workers() {
    let slots = vec![SlotValue::Batches(vec![
        int_batch(&[1, 2, 3, 4, 5]),
        int_batch(&[]),
        int_batch(&[6, 7, 8, 9]),
    ])];
    let source = Arc::new(SlotSource::new(SlotId(0)).with_batch_size(2));
    let rt = test_runtime(4);
    let ctx = ExecContext::new(rt.clone());

    let mut values = rt.handle().block_on(async {
        let global = Arc::new(source.init_global(&slots, &ctx, 4).await.unwrap());
        let mut join_set = JoinSet::new();
        for _ in 0..4 {
            let source = source.clone();
            let global = global.clone();
            join_set.spawn(async move {
                let mut out = Vec::new();
                while let Some(batch) = source.next(&global, &mut ()).await.unwrap() {
                    assert!(batch.num_rows() <= 2);
                    out.extend(collect_values(&[batch]));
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

    values.sort();
    assert_eq!(values, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn slot_source_cancel_stops_subsequent_next_calls() {
    let slots = vec![SlotValue::Batches(vec![
        int_batch(&[1, 2]),
        int_batch(&[3, 4]),
    ])];
    let source = SlotSource::new(SlotId(0)).with_batch_size(2);
    let rt = test_runtime(1);
    let ctx = ExecContext::new(rt.clone());

    rt.handle().block_on(async {
        let global = source.init_global(&slots, &ctx, 1).await.unwrap();
        assert!(source.next(&global, &mut ()).await.unwrap().is_some());
        source.cancel(&global);
        assert!(source.next(&global, &mut ()).await.unwrap().is_none());
    });
}

#[test]
fn pipeline_is_parallelizable_respects_source_and_upstream_sink() {
    use crate::expr::{Expr, SortKey};

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let sort_pipeline = Pipeline {
        source: PhysicalSource::Empty,
        operators: Vec::new(),
        sink: PhysicalSink::Sort(
            SortSink::new(
                vec![SortKey {
                    expr: Expr::Column {
                        index: 0,
                        name: "x".into(),
                    },
                    ascending: true,
                    nulls_first: false,
                }],
                schema,
            )
            .unwrap(),
        ),
    };
    let collect_pipeline = Pipeline {
        source: PhysicalSource::Empty,
        operators: Vec::new(),
        sink: PhysicalSink::Collect(CollectSink),
    };
    let upstream = [sort_pipeline, collect_pipeline];

    assert!(!upstream[0].is_parallelizable(&[]));

    let ordered_slot = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
        operators: Vec::new(),
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert!(!ordered_slot.is_parallelizable(&upstream));

    let unordered_slot = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(1))),
        operators: Vec::new(),
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert!(unordered_slot.is_parallelizable(&upstream));
}

struct TrackingSink {
    combined: Arc<AtomicBool>,
    finalized: Arc<AtomicBool>,
}

impl Sink for TrackingSink {
    type Global = Vec<RecordBatch>;
    type Local = Vec<RecordBatch>;
    type Output = Vec<RecordBatch>;

    fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<Self::Global> {
        Ok(Vec::new())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    async fn sink(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        local.push(input);
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        self.combined.store(true, Ordering::SeqCst);
        global.extend(local);
        Ok(())
    }

    async fn finalize(
        &self,
        global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
        self.finalized.store(true, Ordering::SeqCst);
        Ok(global)
    }
}

struct SlotReadingOp {
    slot: SlotId,
}

impl Operator for SlotReadingOp {
    type Global = usize;
    type Local = ();

    fn init_global(
        &self,
        slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Global> {
        let batches = self.slot.get(slots)?.as_batches()?;
        Ok(batches.iter().map(RecordBatch::num_rows).sum())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    async fn execute(
        &self,
        global: &Self::Global,
        _local: &mut Self::Local,
        input: &RecordBatch,
    ) -> EngineResult<OperatorResult> {
        let values = input
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values();
        let shifted: Vec<i64> = values.iter().map(|v| v + *global as i64).collect();
        Ok(OperatorResult::NeedMoreInput(Some(int_batch(&shifted))))
    }
}

#[test]
fn drive_passes_slots_to_operator_init_global_and_propagates_errors() {
    let (source, _) = CountingSource::new(vec![int_batch(&[10, 20])]);
    let slots = [SlotValue::Batches(vec![int_batch(&[1, 2, 3])])];
    let ops = vec![SlotReadingOp { slot: SlotId(0) }];
    let out = drive_sync(source, ops, CollectSink, &slots, 1).unwrap();
    assert_eq!(collect_values(&out), vec![13, 23]);

    let (source, pulls) = CountingSource::new(vec![int_batch(&[10])]);
    let combined = Arc::new(AtomicBool::new(false));
    let finalized = Arc::new(AtomicBool::new(false));
    let sink = TrackingSink {
        combined: combined.clone(),
        finalized: finalized.clone(),
    };
    let bad_ops = vec![SlotReadingOp { slot: SlotId(1) }];
    let err = drive_sync(source, bad_ops, sink, &slots, 1).unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("P2")));
    assert_eq!(pulls.load(Ordering::SeqCst), 0);
    assert!(!combined.load(Ordering::SeqCst));
    assert!(!finalized.load(Ordering::SeqCst));
}

#[test]
fn slot_source_returns_execution_error_when_slot_is_out_of_bounds() {
    let source = SlotSource::new(SlotId(2));
    let rt = test_runtime(1);
    let ctx = ExecContext::new(rt.clone());
    let err = rt
        .handle()
        .block_on(source.init_global(&[], &ctx, 1))
        .err()
        .expect("expected error");
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("P3")));
}

#[test]
fn executor_validates_pipeline_dag_topological_order_upfront() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let rt = test_runtime(2);
    let ctx = ExecContext::new(rt.clone());

    // Self-referential slot: P1 reads P1.
    let self_ref = PhysicalPlan {
        schema: schema.clone(),
        pipelines: vec![Pipeline {
            source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
            operators: Vec::new(),
            sink: PhysicalSink::Collect(CollectSink),
        }],
    };
    let err = rt
        .handle()
        .block_on(execute_async(self_ref, &ctx, 2))
        .expect_err("expected DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1")),
        "{err:?}"
    );

    // Forward reference: P1 reads P2 before P2 has run.
    let forward_ref = PhysicalPlan {
        schema: schema.clone(),
        pipelines: vec![
            Pipeline {
                source: PhysicalSource::Slot(SlotSource::new(SlotId(1))),
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
            Pipeline {
                source: PhysicalSource::Empty,
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
        ],
    };
    let err = rt
        .handle()
        .block_on(execute_async(forward_ref, &ctx, 2))
        .expect_err("expected DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1") && msg.contains("P2")),
        "{err:?}"
    );

    let late_invalid = PhysicalPlan {
        schema: schema.clone(),
        pipelines: vec![
            Pipeline {
                source: PhysicalSource::Empty,
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
            Pipeline {
                source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
            Pipeline {
                source: PhysicalSource::Slot(SlotSource::new(SlotId(2))),
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
        ],
    };
    let err = rt
        .handle()
        .block_on(execute_async(late_invalid, &ctx, 2))
        .expect_err("expected DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P3")),
        "{err:?}"
    );

    let probe_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("ts", DataType::Int64, true),
    ]));
    let probe = AsofProbeOp::new(
        SlotId(1),
        crate::logical::AsofJoinType::Left,
        crate::logical::AsofMatchOp::GtEq,
        crate::expr::Expr::Column {
            index: 0,
            name: "ts".into(),
        },
        Vec::new(),
        Arc::new(Schema::new(vec![Field::new("ts", DataType::Int64, false)])),
        probe_schema.clone(),
    )
    .unwrap();
    let bad_probe_plan = PhysicalPlan {
        schema: probe_schema,
        pipelines: vec![
            Pipeline {
                source: PhysicalSource::Empty,
                operators: vec![PhysicalOperator::AsofProbe(probe)],
                sink: PhysicalSink::Collect(CollectSink),
            },
            Pipeline {
                source: PhysicalSource::Empty,
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
        ],
    };
    let err = rt
        .handle()
        .block_on(execute_async(bad_probe_plan, &ctx, 2))
        .expect_err("expected operator DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1") && msg.contains("P2")),
        "{err:?}"
    );

    let hash_probe_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("k", DataType::Int64, false),
    ]));
    let hash_probe = crate::exec::HashProbeOp::new(
        SlotId(1),
        crate::logical::JoinType::Inner,
        vec![crate::expr::Expr::Column {
            index: 0,
            name: "k".into(),
        }],
        None,
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)])),
        hash_probe_schema.clone(),
    )
    .unwrap();
    let bad_hash_probe_plan = PhysicalPlan {
        schema: hash_probe_schema,
        pipelines: vec![
            Pipeline {
                source: PhysicalSource::Empty,
                operators: vec![PhysicalOperator::HashProbe(hash_probe)],
                sink: PhysicalSink::Collect(CollectSink),
            },
            Pipeline {
                source: PhysicalSource::Empty,
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
        ],
    };
    let err = rt
        .handle()
        .block_on(execute_async(bad_hash_probe_plan, &ctx, 2))
        .expect_err("expected hash probe DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1") && msg.contains("P2")),
        "{err:?}"
    );

    // Valid topological order: P2 reads P1.
    let valid = PhysicalPlan {
        schema,
        pipelines: vec![
            Pipeline {
                source: PhysicalSource::Empty,
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
            Pipeline {
                source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
                operators: Vec::new(),
                sink: PhysicalSink::Collect(CollectSink),
            },
        ],
    };
    let result = rt.handle().block_on(execute_async(valid, &ctx, 2)).unwrap();
    assert!(result.batches.is_empty());
}

#[test]
fn async_operator_have_more_output_finished_and_async_sink_finalize_work() {
    enum AsyncTestOp {
        Expand(usize),
        StopAt(usize),
    }
    impl Operator for AsyncTestOp {
        type Global = ();
        type Local = usize;
        fn init_global(
            &self,
            _slots: &[SlotValue],
            _ctx: &ExecContext,
            _worker_count: usize,
        ) -> EngineResult<()> {
            Ok(())
        }
        fn init_local(&self, _global: &()) -> usize {
            0
        }
        async fn execute(
            &self,
            _global: &(),
            count: &mut usize,
            input: &RecordBatch,
        ) -> EngineResult<OperatorResult> {
            tokio::task::yield_now().await;
            match self {
                Self::Expand(times) => {
                    let base = input
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0);
                    let out = int_batch(&[base + *count as i64]);
                    *count += 1;
                    if *count < *times {
                        Ok(OperatorResult::HaveMoreOutput(out))
                    } else {
                        *count = 0;
                        Ok(OperatorResult::NeedMoreInput(Some(out)))
                    }
                }
                Self::StopAt(limit) => {
                    *count += 1;
                    if *count == *limit {
                        Ok(OperatorResult::Finished(Some(input.clone())))
                    } else {
                        Ok(OperatorResult::NeedMoreInput(Some(input.clone())))
                    }
                }
            }
        }
    }

    struct AsyncCollectSink {
        stop_after: Option<usize>,
    }
    impl Sink for AsyncCollectSink {
        type Global = Vec<i64>;
        type Local = Vec<i64>;
        type Output = Vec<i64>;
        fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<Vec<i64>> {
            Ok(Vec::new())
        }
        fn init_local(&self, _global: &Vec<i64>) -> Vec<i64> {
            Vec::new()
        }
        async fn sink(
            &self,
            _global: &Vec<i64>,
            local: &mut Vec<i64>,
            input: RecordBatch,
        ) -> EngineResult<SinkResult> {
            tokio::task::yield_now().await;
            local.extend(collect_values(&[input]));
            if self.stop_after == Some(local.len()) {
                Ok(SinkResult::Finished)
            } else {
                Ok(SinkResult::NeedMoreInput)
            }
        }
        fn combine(&self, global: &mut Vec<i64>, local: Vec<i64>) -> EngineResult<()> {
            global.extend(local);
            Ok(())
        }
        async fn finalize(
            &self,
            global: Vec<i64>,
            ctx: &ExecContext,
            _worker_count: usize,
        ) -> EngineResult<Vec<i64>> {
            ctx.runtime
                .handle()
                .spawn_blocking(move || global)
                .await
                .map_err(|e| EngineError::Execution(e.to_string()))
        }
    }

    let make_source = || CountingSource::new(vec![int_batch(&[10]), int_batch(&[20])]).0;

    let got = drive_sync(
        make_source(),
        vec![AsyncTestOp::Expand(3), AsyncTestOp::StopAt(2)],
        AsyncCollectSink { stop_after: None },
        &[],
        1,
    )
    .unwrap();
    assert_eq!(got, vec![10, 11]);

    let got = drive_sync(
        make_source(),
        vec![AsyncTestOp::StopAt(1), AsyncTestOp::Expand(3)],
        AsyncCollectSink { stop_after: None },
        &[],
        1,
    )
    .unwrap();
    assert_eq!(got, vec![10, 11, 12]);

    let got = drive_sync(
        make_source(),
        vec![AsyncTestOp::Expand(3)],
        AsyncCollectSink {
            stop_after: Some(2),
        },
        &[],
        1,
    )
    .unwrap();
    assert_eq!(got, vec![10, 11]);
}
