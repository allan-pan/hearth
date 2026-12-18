use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use arrow::array::Int64Array;
use arrow::datatypes::{DataType, Field, Schema};

use super::*;

fn int_batch(values: &[i64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values.to_vec()))]).unwrap()
}

fn collect_values(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect()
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

    fn init_global(&self, _slots: &[SlotValue]) -> EngineResult<()> {
        Ok(())
    }
    fn init_local(&self, _global: &()) -> usize {
        0
    }
    fn next(&self, _global: &(), index: &mut usize) -> EngineResult<Option<RecordBatch>> {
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

    fn init_global(&self, _slots: &[SlotValue]) -> EngineResult<()> {
        Ok(())
    }
    fn init_local(&self, _global: &()) -> TestOpLocal {
        match self {
            Self::Repeat(_) => TestOpLocal::Repeat { emitted: 0 },
            Self::StopAfter(_) => TestOpLocal::StopAfter { seen: 0 },
            Self::DropAll => TestOpLocal::DropAll,
        }
    }
    fn execute(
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

    fn init_global(&self) -> RecordingGlobal {
        RecordingGlobal {
            batches: Vec::new(),
            combined: false,
            finalized: false,
        }
    }
    fn init_local(&self, _global: &RecordingGlobal) -> Vec<RecordBatch> {
        Vec::new()
    }
    fn sink(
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
    fn finalize(&self, mut global: RecordingGlobal) -> EngineResult<RecordingGlobal> {
        assert!(global.combined, "finalize must run after combine");
        global.finalized = true;
        Ok(global)
    }
}

#[test]
fn empty_source_still_calls_combine_and_finalize() {
    let (source, pulls) = CountingSource::new(Vec::new());
    let sink = RecordingSink { stop_after: None };
    let out = drive::<_, TestOp, _>(&source, &[], &sink, &[], None).unwrap();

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
    let out = drive(&source, &[TestOp::Repeat(3)], &sink, &[], None).unwrap();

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
    let out = drive(&source, &[TestOp::StopAfter(2)], &sink, &[], None).unwrap();

    assert_eq!(pulls.load(Ordering::SeqCst), 2);
    assert_eq!(collect_values(&out.batches), vec![1, 2]);
    assert!(out.combined && out.finalized);
}

#[test]
fn finished_downstream_of_have_more_output_stops_immediately() {
    let (source, pulls) = CountingSource::new(vec![int_batch(&[10]), int_batch(&[20])]);
    let sink = RecordingSink { stop_after: None };
    // Repeat(3) wants to emit [10] three times, but StopAfter(2) finishes on the 2nd.
    let out = drive(
        &source,
        &[TestOp::Repeat(3), TestOp::StopAfter(2)],
        &sink,
        &[],
        None,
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
    let out = drive(&source, &[TestOp::DropAll], &sink, &[], None).unwrap();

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
    let out = drive::<_, TestOp, _>(&source, &[], &sink, &[], None).unwrap();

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
    let operators = [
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
    let out = drive(&source, &operators, &sink, &[], None).unwrap();

    // Batch 1 yields [3] (skipped), Batch 2 yields [4, 5, 6] -> emits [8, 10] and finishes.
    // Batch 3 is never pulled.
    assert_eq!(pulls.load(Ordering::SeqCst), 2);
    assert_eq!(collect_values(&out.batches), vec![8, 10]);
    assert_eq!(out.batches[0].schema(), projected_schema);
    assert!(out.combined && out.finalized);
}

#[test]
fn run_empty_pipeline_returns_empty_batches() {
    let pipeline = Pipeline {
        source: PhysicalSource::Empty,
        operators: Vec::new(),
        sink: PhysicalSink::Collect(CollectSink),
    };
    let batches = run(&pipeline, &[], None).unwrap().into_batches().unwrap();
    assert!(batches.is_empty());
}

#[test]
fn run_scan_pipeline_filters_projects_and_collects() {
    use storage::runtime::StorageRuntime;
    use storage::table::Snapshot;
    use storage::write::write_tablefile;

    use crate::expr::{BinaryOp, Expr, ScalarValue};

    let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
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
        source: PhysicalSource::Scan(ScanSource::all_columns("t", runtime, snapshot)),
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

    let batches = run(&pipeline, &[], None).unwrap().into_batches().unwrap();
    assert_eq!(collect_values(&batches), vec![6, 8]);
    assert_eq!(batches[0].schema(), projected_schema);
}

#[test]
fn pipeline_handoff_via_slot_source_and_batch_slicing() {
    let (source1, _) = CountingSource::new(vec![int_batch(&[1, 2, 3, 4]), int_batch(&[5, 6, 7])]);
    let batches0 = drive::<_, TestOp, _>(&source1, &[], &CollectSink, &[], None).unwrap();
    let slots = vec![SlotValue::Batches(batches0)];

    let source2 = SlotSource::new(SlotId(0)).with_batch_size(3);
    let batches = drive::<_, TestOp, _>(&source2, &[], &CollectSink, &slots, None).unwrap();

    let chunk_sizes: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(chunk_sizes, vec![3, 1, 3]);
    assert_eq!(collect_values(&batches), vec![1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn unordered_slot_source_distributes_slices_across_threads() {
    use std::sync::Mutex;

    let slots = vec![SlotValue::Batches(vec![
        int_batch(&[1, 2, 3, 4, 5]),
        int_batch(&[]),
        int_batch(&[6, 7, 8, 9]),
    ])];
    let source = SlotSource::new(SlotId(0)).with_batch_size(2);
    let global = source.init_global(&slots).unwrap();
    let collected = Mutex::new(Vec::new());

    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                while let Some(batch) = source.next(&global, &mut ()).unwrap() {
                    assert!(batch.num_rows() <= 2);
                    collected.lock().unwrap().extend(collect_values(&[batch]));
                }
            });
        }
    });

    let mut values = collected.into_inner().unwrap();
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
    let global = source.init_global(&slots).unwrap();

    assert!(source.next(&global, &mut ()).unwrap().is_some());
    source.cancel(&global);
    assert!(source.next(&global, &mut ()).unwrap().is_none());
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

struct SharedBatchSource {
    batches: Vec<RecordBatch>,
    fail_at: Option<usize>,
    cancelled: Arc<AtomicBool>,
}

impl Source for SharedBatchSource {
    type Global = AtomicUsize;
    type Local = ();

    fn init_global(&self, _slots: &[SlotValue]) -> EngineResult<Self::Global> {
        Ok(AtomicUsize::new(0))
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    fn next(
        &self,
        global: &Self::Global,
        _local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        if self.cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let idx = global.fetch_add(1, Ordering::Relaxed);
        if self.fail_at == Some(idx) {
            return Err(EngineError::Execution(format!("boom at {idx}")));
        }
        Ok(self.batches.get(idx).cloned())
    }

    fn cancel(&self, _global: &Self::Global) {
        self.cancelled.store(true, Ordering::Release);
    }
}

struct TrackingSink {
    combined: Arc<AtomicBool>,
    finalized: Arc<AtomicBool>,
}

impl Sink for TrackingSink {
    type Global = Vec<RecordBatch>;
    type Local = Vec<RecordBatch>;
    type Output = Vec<RecordBatch>;

    fn init_global(&self) -> Self::Global {
        Vec::new()
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    fn sink(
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

    fn finalize(&self, global: Self::Global) -> EngineResult<Self::Output> {
        self.finalized.store(true, Ordering::SeqCst);
        Ok(global)
    }
}

#[test]
fn drive_parallel_combines_results_across_workers() {
    let pool = WorkerPool::new(4);
    let batches: Vec<RecordBatch> = (0..20).map(|i| int_batch(&[i, i + 100])).collect();
    let source = SharedBatchSource {
        batches,
        fail_at: None,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    let out =
        drive::<_, PhysicalOperator, _>(&source, &[], &CollectSink, &[], Some(&pool)).unwrap();

    let mut values = collect_values(&out);
    values.sort();
    let mut expected: Vec<i64> = (0..20).flat_map(|i| [i, i + 100]).collect();
    expected.sort();
    assert_eq!(values, expected);
}

#[test]
fn drive_parallel_early_finish_cancels_source_and_stops() {
    let pool = WorkerPool::new(4);
    let batches: Vec<RecordBatch> = (0..100).map(|i| int_batch(&[i])).collect();
    let cancelled = Arc::new(AtomicBool::new(false));
    let source = SharedBatchSource {
        batches,
        fail_at: None,
        cancelled: cancelled.clone(),
    };
    let ops = [PhysicalOperator::Limit(LimitOp {
        skip: 0,
        fetch: Some(3),
    })];
    let out = drive(&source, &ops, &CollectSink, &[], Some(&pool)).unwrap();

    assert!(cancelled.load(Ordering::Acquire));
    assert_eq!(collect_values(&out).len(), 3);
}

#[test]
fn drive_parallel_error_cancels_source_and_skips_combine_and_finalize() {
    let pool = WorkerPool::new(4);
    let batches: Vec<RecordBatch> = (0..20).map(|i| int_batch(&[i])).collect();
    let cancelled = Arc::new(AtomicBool::new(false));
    let combined = Arc::new(AtomicBool::new(false));
    let finalized = Arc::new(AtomicBool::new(false));
    let source = SharedBatchSource {
        batches,
        fail_at: Some(2),
        cancelled: cancelled.clone(),
    };
    let sink = TrackingSink {
        combined: combined.clone(),
        finalized: finalized.clone(),
    };

    let err = drive::<_, PhysicalOperator, _>(&source, &[], &sink, &[], Some(&pool)).unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg == "boom at 2"));
    assert!(cancelled.load(Ordering::Acquire));
    assert!(!combined.load(Ordering::SeqCst));
    assert!(!finalized.load(Ordering::SeqCst));
}

struct SlotReadingOp {
    slot: SlotId,
}

impl Operator for SlotReadingOp {
    type Global = usize;
    type Local = ();

    fn init_global(&self, slots: &[SlotValue]) -> EngineResult<Self::Global> {
        let batches = self.slot.get(slots)?.as_batches()?;
        Ok(batches.iter().map(RecordBatch::num_rows).sum())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {}

    fn execute(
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
    let ops = [SlotReadingOp { slot: SlotId(0) }];
    let out = drive(&source, &ops, &CollectSink, &slots, None).unwrap();
    assert_eq!(collect_values(&out), vec![13, 23]);

    let (source, pulls) = CountingSource::new(vec![int_batch(&[10])]);
    let combined = Arc::new(AtomicBool::new(false));
    let finalized = Arc::new(AtomicBool::new(false));
    let sink = TrackingSink {
        combined: combined.clone(),
        finalized: finalized.clone(),
    };
    let bad_ops = [SlotReadingOp { slot: SlotId(1) }];
    let err = drive(&source, &bad_ops, &sink, &slots, None).unwrap_err();
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("P2")));
    assert_eq!(pulls.load(Ordering::SeqCst), 0);
    assert!(!combined.load(Ordering::SeqCst));
    assert!(!finalized.load(Ordering::SeqCst));
}

#[test]
fn slot_source_returns_execution_error_when_slot_is_out_of_bounds() {
    let source = SlotSource::new(SlotId(2));
    let err = source.init_global(&[]).err().expect("expected error");
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("P3")));
}

#[test]
fn executor_validates_pipeline_dag_topological_order_upfront() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let executor = Executor::new(2);

    // Self-referential slot: P1 reads P1.
    let self_ref = PhysicalPlan {
        schema: schema.clone(),
        pipelines: vec![Pipeline {
            source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
            operators: Vec::new(),
            sink: PhysicalSink::Collect(CollectSink),
        }],
    };
    let err = executor
        .execute(self_ref)
        .err()
        .expect("expected DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1")),
        "{err:?}"
    );
    assert!(!executor.has_pool());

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
    let err = executor
        .execute(forward_ref)
        .err()
        .expect("expected DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1") && msg.contains("P2")),
        "{err:?}"
    );
    assert!(!executor.has_pool());

    // Invalid slot on a later pipeline (P3) must fail before parallelizable P2 spins up WorkerPool.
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
    let err = executor
        .execute(late_invalid)
        .err()
        .expect("expected DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P3")),
        "{err:?}"
    );
    assert!(!executor.has_pool());

    // Operator-level forward slot reference (AsofProbe on P1 referencing P2) must fail upfront
    // before WorkerPool is initialized.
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
    let err = executor
        .execute(bad_probe_plan)
        .err()
        .expect("expected operator DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1") && msg.contains("P2")),
        "{err:?}"
    );
    assert!(!executor.has_pool());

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
    let result = executor.execute(valid).unwrap();
    assert!(result.batches.is_empty());
}
