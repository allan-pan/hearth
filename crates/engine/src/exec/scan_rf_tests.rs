use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
    StringViewArray, TimestampNanosecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use storage::scan::Projection;
use storage::table::Snapshot;
use storage::write::write_tablefile;

use crate::error::EngineError;
use crate::exec::{
    CollectSink, ExecContext, HashBuildSink, HashProbeOp, PhysicalOperator, PhysicalSink,
    PhysicalSource, Pipeline, RuntimeFilterSpec, ScanSource, SlotId, SlotSource, SlotValue, Source,
    drive_async, execute_async,
};
use crate::expr::Expr;
use crate::logical::{Join, JoinType, LogicalPlan, join_schema};
use crate::physical::{PhysicalPlan, plan};

fn write_snapshot(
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

fn build_hash_slot(
    runtime: &Arc<StorageRuntime>,
    schema: SchemaRef,
    keys: Vec<Expr>,
    join_type: JoinType,
    batches: Vec<RecordBatch>,
) -> SlotValue {
    let ctx = ExecContext::new(runtime.clone());
    let sink = HashBuildSink::new(schema, keys, join_type).unwrap();
    let state = runtime
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            SlotSource::new(SlotId(0)),
            Vec::new(),
            sink,
            &[SlotValue::Batches(batches)],
            &ctx,
            1,
        ))
        .unwrap();
    SlotValue::HashBuild(state)
}

fn scan_all_batches(
    source: &ScanSource,
    slots: &[SlotValue],
    ctx: &ExecContext,
) -> Result<Vec<RecordBatch>, EngineError> {
    ctx.runtime.handle().block_on(async {
        let global = source.init_global(slots, ctx, 2).await?;
        let mut out = Vec::new();
        for w in 0..2 {
            let mut local = source.init_local(&global, w);
            while let Some(batch) = source.next(&global, &mut local).await? {
                assert!(batch.num_rows() > 0);
                out.push(batch);
            }
        }
        Ok(out)
    })
}

#[test]
fn empty_runtime_filter_skips_opening_storage_files_and_respects_disable_flag() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    let (mut snap, _dir) = write_snapshot(
        &runtime,
        schema.clone(),
        vec![vec![Arc::new(Int64Array::from(vec![Some(1), Some(2)]))]],
    );
    let mut missing = snap.files[0].clone();
    missing.path = missing.path.with_file_name("missing.vortex");
    snap.files = Arc::from([missing]);

    let all_null_batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![None, None]))],
    )
    .unwrap();
    let empty_slot = build_hash_slot(
        &runtime,
        schema,
        vec![Expr::Column {
            index: 0,
            name: "k".into(),
        }],
        JoinType::Right,
        vec![all_null_batch],
    );

    let mut source = ScanSource::all_columns("probe", runtime.clone(), snap);
    source.runtime_filters.push(RuntimeFilterSpec {
        build_slot: SlotId(0),
        key_proj_indices: vec![None],
    });
    assert_eq!(source.to_string(), "Scan(probe, rf=[P1])");

    let enabled_ctx = ExecContext::new(runtime.clone());
    let batches = scan_all_batches(&source, &[empty_slot], &enabled_ctx).unwrap();
    assert!(batches.is_empty());

    let empty_slot_2 = build_hash_slot(
        &runtime,
        source.snapshot.schema.clone(),
        vec![Expr::Column {
            index: 0,
            name: "k".into(),
        }],
        JoinType::Inner,
        Vec::new(),
    );
    let mut disabled_ctx = ExecContext::new(runtime);
    disabled_ctx.enable_runtime_filters = false;
    assert!(matches!(
        scan_all_batches(&source, &[empty_slot_2], &disabled_ctx),
        Err(EngineError::Storage(_))
    ));
}

#[test]
fn right_join_with_empty_and_all_null_build_keys_still_emits_unmatched_build_rows() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let left_schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("r_val", DataType::Int64, false),
    ]));
    let (mut probe_snap, _pdir) = write_snapshot(
        &runtime,
        left_schema.clone(),
        vec![vec![Arc::new(Int64Array::from(vec![Some(1), Some(2)]))]],
    );
    let mut missing = probe_snap.files[0].clone();
    missing.path = missing.path.with_file_name("skipped_probe.vortex");
    probe_snap.files = Arc::from([missing]);

    let (build_null_snap, _bdir) = write_snapshot(
        &runtime,
        right_schema.clone(),
        vec![vec![
            Arc::new(Int64Array::from(vec![None, None])),
            Arc::new(Int64Array::from(vec![100i64, 200])),
        ]],
    );

    let out_schema = join_schema(&left_schema, &right_schema, JoinType::Right);
    let run_right_join = |build_snap: Snapshot| {
        let build_sink = HashBuildSink::new(
            right_schema.clone(),
            vec![Expr::Column {
                index: 0,
                name: "k".into(),
            }],
            JoinType::Right,
        )
        .unwrap();
        let mut probe_scan = ScanSource::all_columns("left", runtime.clone(), probe_snap.clone());
        probe_scan.runtime_filters.push(RuntimeFilterSpec {
            build_slot: SlotId(0),
            key_proj_indices: vec![Some(0)],
        });
        let probe_op = HashProbeOp::new(
            SlotId(0),
            JoinType::Right,
            vec![Expr::Column {
                index: 0,
                name: "k".into(),
            }],
            None,
            left_schema.clone(),
            out_schema.clone(),
        )
        .unwrap();
        let plan = PhysicalPlan {
            schema: out_schema.clone(),
            pipelines: vec![
                Pipeline {
                    source: PhysicalSource::Scan(ScanSource::all_columns(
                        "right",
                        runtime.clone(),
                        build_snap,
                    )),
                    operators: Vec::new(),
                    sink: PhysicalSink::HashBuild(build_sink),
                },
                Pipeline {
                    source: PhysicalSource::Scan(probe_scan),
                    operators: vec![PhysicalOperator::HashProbe(probe_op)],
                    sink: PhysicalSink::Collect(CollectSink),
                },
            ],
        };
        let ctx = ExecContext::new(runtime.clone());
        runtime
            .handle()
            .block_on(execute_async(plan, &ctx, 2))
            .unwrap()
    };

    let empty_result = run_right_join(Snapshot::empty(right_schema.clone()));
    assert!(empty_result.batches.is_empty());

    let null_key_result = run_right_join(build_null_snap);
    let mut rows: Vec<(Option<i64>, Option<i64>, i64)> = null_key_result
        .batches
        .iter()
        .flat_map(|b| {
            let lk = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let rk = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            let rv = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..b.num_rows()).map(move |i| {
                (
                    lk.is_valid(i).then(|| lk.value(i)),
                    rk.is_valid(i).then(|| rk.value(i)),
                    rv.value(i),
                )
            })
        })
        .collect();
    rows.sort();
    assert_eq!(rows, vec![(None, None, 100), (None, None, 200)]);
}

#[test]
fn min_max_runtime_filter_prunes_out_of_range_storage_files() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let (mut snap, _dir) = write_snapshot(
        &runtime,
        schema.clone(),
        vec![
            vec![
                Arc::new(Int64Array::from((0..100i64).collect::<Vec<_>>())),
                Arc::new(Int64Array::from((0..100i64).collect::<Vec<_>>())),
            ],
            vec![
                Arc::new(Int64Array::from((1_000..1_100i64).collect::<Vec<_>>())),
                Arc::new(Int64Array::from((1_000..1_100i64).collect::<Vec<_>>())),
            ],
            vec![
                Arc::new(Int64Array::from((2_000..2_100i64).collect::<Vec<_>>())),
                Arc::new(Int64Array::from((2_000..2_100i64).collect::<Vec<_>>())),
            ],
        ],
    );

    let mut files: Vec<_> = snap.files.iter().cloned().collect();
    files[0].path = files[0].path.with_file_name("pruned_low.vortex");
    files[2].path = files[2].path.with_file_name("pruned_high.vortex");
    snap.files = Arc::from(files);

    let build_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1_020i64, 1_080])),
            Arc::new(Int64Array::from(vec![1i64, 2])),
        ],
    )
    .unwrap();
    let build_slot = build_hash_slot(
        &runtime,
        schema.clone(),
        vec![Expr::Column {
            index: 0,
            name: "k".into(),
        }],
        JoinType::Inner,
        vec![build_batch],
    );

    let mut source = ScanSource::all_columns("probe", runtime.clone(), snap.clone());
    source.runtime_filters.push(RuntimeFilterSpec {
        build_slot: SlotId(0),
        key_proj_indices: vec![Some(0)],
    });

    let ctx = ExecContext::new(runtime.clone());
    let batches = scan_all_batches(&source, &[build_slot], &ctx).unwrap();
    let mut keys: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    keys.sort();
    assert!(keys.contains(&1_020) && keys.contains(&1_080));
    assert!(keys.iter().all(|&k| (1_020..=1_080).contains(&k)));

    let single_val_build = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1_055i64])),
            Arc::new(Int64Array::from(vec![1i64])),
        ],
    )
    .unwrap();
    let single_slot = build_hash_slot(
        &runtime,
        schema,
        vec![Expr::Column {
            index: 0,
            name: "k".into(),
        }],
        JoinType::Inner,
        vec![single_val_build],
    );
    let single_batches = scan_all_batches(&source, &[single_slot], &ctx).unwrap();
    let single_keys: Vec<i64> = single_batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(single_keys, vec![1_055]);
}

#[test]
fn bloom_runtime_filter_filters_sparse_keys_drops_nulls_and_compacts_utf8_view() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("pad", DataType::Utf8View, true),
        Field::new("k", DataType::Int64, true),
    ]));
    let big_pad = "P".repeat(256);
    let mut ks = Vec::with_capacity(1_050);
    let mut pads = Vec::with_capacity(1_050);
    for i in 0..1_000i64 {
        ks.push(Some(i));
        pads.push(Some(big_pad.as_str()));
    }
    for _ in 0..50 {
        ks.push(None);
        pads.push(Some(big_pad.as_str()));
    }
    let (snap, _dir) = write_snapshot(
        &runtime,
        schema.clone(),
        vec![vec![
            Arc::new(StringViewArray::from(pads)),
            Arc::new(Int64Array::from(ks)),
        ]],
    );

    let build_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringViewArray::from(vec![Some("a"), Some("b"), Some("c")])),
            Arc::new(Int64Array::from(vec![Some(0i64), Some(500), Some(999)])),
        ],
    )
    .unwrap();
    let build_slot = build_hash_slot(
        &runtime,
        schema,
        vec![Expr::Column {
            index: 1,
            name: "k".into(),
        }],
        JoinType::Inner,
        vec![build_batch],
    );

    let mut source = ScanSource::new(
        "probe",
        runtime.clone(),
        snap,
        Projection::new(["pad", "k"]),
    );
    source.runtime_filters.push(RuntimeFilterSpec {
        build_slot: SlotId(0),
        key_proj_indices: vec![Some(1)],
    });

    let ctx = ExecContext::new(runtime.clone());
    let batches = scan_all_batches(&source, &[build_slot], &ctx).unwrap();
    let mut surviving = Vec::new();
    let mut total_bytes = 0usize;
    for b in &batches {
        total_bytes += b.get_array_memory_size();
        let k_col = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..b.num_rows() {
            assert!(k_col.is_valid(i), "NULL probe keys must be filtered out");
            surviving.push(k_col.value(i));
        }
    }
    for required in [0i64, 500, 999] {
        assert!(surviving.contains(&required));
    }
    assert!(
        surviving.len() < 40,
        "expected Bloom to reject >96% of sparse rows, got {}",
        surviving.len()
    );
    assert!(
        total_bytes < 32 * 1024,
        "expected compacted StringView output, got {total_bytes} bytes"
    );

    let mut disabled = ExecContext::new(runtime.clone());
    disabled.enable_runtime_filters = false;
    let build_slot_2 = build_hash_slot(
        &runtime,
        source.snapshot.schema.clone(),
        vec![Expr::Column {
            index: 1,
            name: "k".into(),
        }],
        JoinType::Inner,
        Vec::new(),
    );
    let all_batches = scan_all_batches(&source, &[build_slot_2], &disabled).unwrap();
    let all_rows: usize = all_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(all_rows, 1_050);
}

#[test]
fn bloom_runtime_filter_handles_reordered_projection_empty_batches_and_bloom_only_types() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
        Field::new("k", DataType::Float64, true),
    ]));
    let (snap, _dir) = write_snapshot(
        &runtime,
        schema.clone(),
        vec![
            vec![
                Arc::new(Int64Array::from(vec![1i64, 2, 3])),
                Arc::new(Int64Array::from(vec![0i64, 0, 0])),
                Arc::new(Float64Array::from(vec![None, None, None])),
            ],
            vec![
                Arc::new(Int64Array::from((10..200i64).collect::<Vec<_>>())),
                Arc::new(Int64Array::from(vec![0i64; 190])),
                Arc::new(Float64Array::from(
                    (10..200).map(|i| Some(i as f64 + 0.5)).collect::<Vec<_>>(),
                )),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1000i64, 1001])),
                Arc::new(Int64Array::from(vec![0i64, 0])),
                Arc::new(Float64Array::from(vec![Some(1.5), Some(2.5)])),
            ],
        ],
    );

    let build_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![0i64, 0])),
            Arc::new(Int64Array::from(vec![0i64, 0])),
            Arc::new(Float64Array::from(vec![Some(1.5), Some(2.5)])),
        ],
    )
    .unwrap();
    let build_slot = build_hash_slot(
        &runtime,
        schema,
        vec![Expr::Column {
            index: 2,
            name: "k".into(),
        }],
        JoinType::Inner,
        vec![build_batch],
    );

    let mut source = ScanSource::new("probe", runtime.clone(), snap, Projection::new(["k", "a"]));
    source.runtime_filters.push(RuntimeFilterSpec {
        build_slot: SlotId(0),
        key_proj_indices: vec![Some(0)],
    });

    let ctx = ExecContext::new(runtime);
    let batches = scan_all_batches(&source, &[build_slot], &ctx).unwrap();
    let mut got: Vec<(i64, i64)> = batches
        .iter()
        .flat_map(|b| {
            let k = b.column(0).as_any().downcast_ref::<Float64Array>().unwrap();
            let a = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..b.num_rows()).map(move |i| ((k.value(i) * 10.0) as i64, a.value(i)))
        })
        .collect();
    got.sort();
    assert!(got.contains(&(15, 1000)));
    assert!(got.contains(&(25, 1001)));
    assert!(
        got.len() < 15,
        "expected Bloom to skip all-null and non-matching Float64 files, got {} rows",
        got.len()
    );
}

#[test]
fn stacked_composite_bloom_filters_intersect_within_wide_min_max_and_validate_dag() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, true),
        Field::new("k2", DataType::Utf8View, true),
    ]));
    let (snap, _dir) = write_snapshot(
        &runtime,
        schema.clone(),
        vec![vec![
            Arc::new(Int64Array::from((0..500i64).map(Some).collect::<Vec<_>>())),
            Arc::new(StringViewArray::from(
                (0..500)
                    .map(|i| Some(if i % 2 == 0 { "even" } else { "odd" }))
                    .collect::<Vec<_>>(),
            )),
        ]],
    );

    let build_1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![Some(0i64), Some(200), Some(499)])),
            Arc::new(StringViewArray::from(vec![
                Some("even"),
                Some("even"),
                Some("odd"),
            ])),
        ],
    )
    .unwrap();
    let build_2 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![Some(0i64), Some(200), Some(498)])),
            Arc::new(StringViewArray::from(vec![
                Some("odd"),
                Some("even"),
                Some("odd"),
            ])),
        ],
    )
    .unwrap();
    let keys = vec![
        Expr::Column {
            index: 0,
            name: "k1".into(),
        },
        Expr::Column {
            index: 1,
            name: "k2".into(),
        },
    ];
    let slot_1 = build_hash_slot(
        &runtime,
        schema.clone(),
        keys.clone(),
        JoinType::Inner,
        vec![build_1],
    );
    let slot_2 = build_hash_slot(
        &runtime,
        schema.clone(),
        keys,
        JoinType::Inner,
        vec![build_2],
    );

    let mut source = ScanSource::all_columns("probe", runtime.clone(), snap.clone());
    source.runtime_filters = vec![
        RuntimeFilterSpec {
            build_slot: SlotId(0),
            key_proj_indices: vec![Some(0), Some(1)],
        },
        RuntimeFilterSpec {
            build_slot: SlotId(1),
            key_proj_indices: vec![Some(0), Some(1)],
        },
    ];
    assert_eq!(source.to_string(), "Scan(probe, rf=[P1, P2])");

    let ctx = ExecContext::new(runtime.clone());
    let batches = scan_all_batches(&source, &[slot_1, slot_2], &ctx).unwrap();
    let got_keys: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert!(got_keys.contains(&200));
    assert!(!got_keys.contains(&0));
    assert!(!got_keys.contains(&498));
    assert!(!got_keys.contains(&499));
    assert!(
        got_keys.len() < 15,
        "expected stacked Bloom filters to reject almost all rows in [0, 498], got {}",
        got_keys.len()
    );

    let mut bad_source = ScanSource::all_columns("probe", runtime.clone(), snap);
    bad_source.runtime_filters.push(RuntimeFilterSpec {
        build_slot: SlotId(1),
        key_proj_indices: vec![Some(0)],
    });
    let bad_plan = PhysicalPlan {
        schema,
        pipelines: vec![
            Pipeline {
                source: PhysicalSource::Scan(bad_source),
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
    let err = runtime
        .handle()
        .block_on(execute_async(bad_plan, &ctx, 2))
        .expect_err("expected forward runtime-filter slot DAG error");
    assert!(
        matches!(err, EngineError::Execution(ref msg) if msg.contains("P1") && msg.contains("P2")),
        "{err:?}"
    );
}

#[test]
fn scan_runtime_filter_init_rejects_malformed_specs_and_pushed_limit() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("k_i64", DataType::Int64, false),
        Field::new("k_str", DataType::Utf8View, false),
    ]));
    let snap = Snapshot::empty(schema.clone());
    let build_slot = build_hash_slot(
        &runtime,
        schema.clone(),
        vec![Expr::Column {
            index: 0,
            name: "k_i64".into(),
        }],
        JoinType::Inner,
        vec![
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![1i64])),
                    Arc::new(StringViewArray::from(vec!["a"])),
                ],
            )
            .unwrap(),
        ],
    );
    let ctx = ExecContext::new(runtime.clone());
    let [build_slot] = [build_slot];
    let spec = |slot: usize, idxs: Vec<Option<usize>>| RuntimeFilterSpec {
        build_slot: SlotId(slot),
        key_proj_indices: idxs,
    };

    let slots = [build_slot];
    let mut with_limit = ScanSource::all_columns("probe", runtime.clone(), snap.clone());
    with_limit.limit = Some(5);
    with_limit.runtime_filters.push(spec(0, vec![Some(0)]));
    assert!(matches!(
        scan_all_batches(&with_limit, &slots, &ctx).unwrap_err(),
        EngineError::Execution(msg) if msg.contains("limit")
    ));

    for (idxs, needle) in [
        (vec![Some(0), Some(1)], "expected 1"),
        (vec![Some(9)], "out of bounds"),
        (vec![Some(1)], "does not match"),
    ] {
        let mut src = ScanSource::all_columns("probe", runtime.clone(), snap.clone());
        src.runtime_filters.push(spec(0, idxs));
        assert!(matches!(
            scan_all_batches(&src, &slots, &ctx).unwrap_err(),
            EngineError::Execution(msg) if msg.contains(needle)
        ));
    }

    let mut bad_type = ScanSource::all_columns("probe", runtime.clone(), snap.clone());
    bad_type.runtime_filters.push(spec(0, vec![Some(1)]));
    let mut disabled_ctx = ExecContext::new(runtime.clone());
    disabled_ctx.enable_runtime_filters = false;
    assert!(matches!(
        scan_all_batches(&bad_type, &slots, &disabled_ctx).unwrap_err(),
        EngineError::Execution(msg) if msg.contains("does not match")
    ));

    let [build_slot] = slots;
    let empty_slot = build_hash_slot(
        &runtime,
        snap.schema.clone(),
        vec![Expr::Column {
            index: 0,
            name: "k_i64".into(),
        }],
        JoinType::Inner,
        Vec::new(),
    );
    let mut empty_then_bad = ScanSource::all_columns("probe", runtime.clone(), snap.clone());
    empty_then_bad.runtime_filters = vec![spec(0, vec![Some(0)]), spec(1, vec![Some(1)])];
    assert!(matches!(
        scan_all_batches(&empty_then_bad, &[empty_slot, build_slot], &ctx).unwrap_err(),
        EngineError::Execution(msg) if msg.contains("does not match")
    ));

    let left_slot = build_hash_slot(
        &runtime,
        snap.schema.clone(),
        vec![Expr::Column {
            index: 0,
            name: "k_i64".into(),
        }],
        JoinType::Left,
        Vec::new(),
    );
    let mut left_rf = ScanSource::all_columns("probe", runtime, snap);
    left_rf.runtime_filters.push(spec(0, vec![Some(0)]));
    assert!(matches!(
        scan_all_batches(&left_rf, &[left_slot], &ctx).unwrap_err(),
        EngineError::Execution(msg) if msg.contains("LEFT")
    ));
}

#[test]
fn min_max_runtime_filter_prunes_non_i64_types_and_partial_composite_keys() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("i32_k", DataType::Int32, false),
        Field::new("d32_k", DataType::Date32, false),
        Field::new("dec_k", DataType::Decimal128(10, 2), false),
        Field::new(
            "ts_k",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ),
    ]));
    let make_cols = |base: i32| -> Vec<ArrayRef> {
        vec![
            Arc::new(Int32Array::from((base..base + 5).collect::<Vec<_>>())),
            Arc::new(Date32Array::from((base..base + 5).collect::<Vec<_>>())),
            Arc::new(
                Decimal128Array::from(
                    (base..base + 5)
                        .map(|v| v as i128 * 100)
                        .collect::<Vec<_>>(),
                )
                .with_precision_and_scale(10, 2)
                .unwrap(),
            ),
            Arc::new(TimestampNanosecondArray::from(
                (base..base + 5)
                    .map(|v| v as i64 * 1_000)
                    .collect::<Vec<_>>(),
            )),
        ]
    };
    let (mut snap, _dir) = write_snapshot(
        &runtime,
        schema.clone(),
        vec![make_cols(0), make_cols(100), make_cols(200)],
    );
    let mut files: Vec<_> = snap.files.iter().cloned().collect();
    files[0].path = files[0].path.with_file_name("pruned_0.vortex");
    files[2].path = files[2].path.with_file_name("pruned_2.vortex");
    snap.files = Arc::from(files);

    let build_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![101, 103])),
            Arc::new(Date32Array::from(vec![101, 103])),
            Arc::new(
                Decimal128Array::from(vec![10_100i128, 10_300])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(TimestampNanosecondArray::from(vec![101_000i64, 103_000])),
        ],
    )
    .unwrap();
    let ctx = ExecContext::new(runtime.clone());
    for (col_idx, name) in [(0, "i32_k"), (1, "d32_k"), (2, "dec_k"), (3, "ts_k")] {
        let slot = build_hash_slot(
            &runtime,
            schema.clone(),
            vec![
                Expr::Column {
                    index: col_idx,
                    name: name.into(),
                },
                Expr::Column {
                    index: 0,
                    name: "i32_k".into(),
                },
            ],
            JoinType::Inner,
            vec![build_batch.clone()],
        );
        let mut source = ScanSource::all_columns("probe", runtime.clone(), snap.clone());
        source.runtime_filters.push(RuntimeFilterSpec {
            build_slot: SlotId(0),
            key_proj_indices: vec![Some(col_idx), None],
        });
        let batches = scan_all_batches(&source, &[slot], &ctx).unwrap();
        let mut got: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        got.sort();
        assert_eq!(got, vec![101, 102, 103], "key column {name}");
    }
}

#[test]
fn planned_chained_right_join_and_spilled_build_match_with_runtime_filters_on_and_off() {
    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let orders_schema = Arc::new(Schema::new(vec![
        Field::new("o_id", DataType::Int64, false),
        Field::new("c_id", DataType::Int64, true),
    ]));
    let cust_schema = Arc::new(Schema::new(vec![
        Field::new("c_id", DataType::Int64, true),
        Field::new("n_id", DataType::Int64, false),
    ]));
    let nation_schema = Arc::new(Schema::new(vec![
        Field::new("n_id", DataType::Int64, false),
        Field::new("pad", DataType::Utf8View, false),
    ]));

    let (orders_snap, _odir) = write_snapshot(
        &runtime,
        orders_schema,
        vec![
            vec![
                Arc::new(Int64Array::from((0..50i64).collect::<Vec<_>>())),
                Arc::new(Int64Array::from((0..50i64).map(Some).collect::<Vec<_>>())),
            ],
            vec![
                Arc::new(Int64Array::from((100..150i64).collect::<Vec<_>>())),
                Arc::new(Int64Array::from(
                    (100..150i64).map(Some).collect::<Vec<_>>(),
                )),
            ],
        ],
    );
    let (cust_snap, _cdir) = write_snapshot(
        &runtime,
        cust_schema,
        vec![vec![
            Arc::new(Int64Array::from(vec![Some(10i64), Some(110), Some(120)])),
            Arc::new(Int64Array::from(vec![1i64, 2, 3])),
        ]],
    );
    let big_pad = "x".repeat(256);
    let (nation_snap, _ndir) = write_snapshot(
        &runtime,
        nation_schema,
        vec![vec![
            Arc::new(Int64Array::from((1..=600i64).collect::<Vec<_>>())),
            Arc::new(StringViewArray::from(vec![big_pad.as_str(); 600])),
        ]],
    );

    let col = |index: usize, name: &str| Expr::Column {
        index,
        name: name.into(),
    };
    let orders_inner_cust = LogicalPlan::Join(Box::new(Join {
        left: LogicalPlan::Scan {
            table: "orders".into(),
            snapshot: orders_snap,
            projection: None,
        },
        right: LogicalPlan::Scan {
            table: "customers".into(),
            snapshot: cust_snap,
            projection: None,
        },
        join_type: JoinType::Inner,
        eq_keys: vec![(col(1, "c_id"), col(0, "c_id"))],
        filter: None,
    }));
    let chained = LogicalPlan::Join(Box::new(Join {
        left: orders_inner_cust,
        right: LogicalPlan::Scan {
            table: "nations".into(),
            snapshot: nation_snap,
            projection: None,
        },
        join_type: JoinType::Right,
        eq_keys: vec![(col(3, "n_id"), col(0, "n_id"))],
        filter: None,
    }));

    let run = |enable_rf: bool| -> Vec<(Option<i64>, i64)> {
        let phys = plan(&chained, runtime.clone()).unwrap();
        let spill_dir = tempfile::tempdir().unwrap();
        let mut ctx = ExecContext::new(runtime.clone());
        ctx.memory_limit = Some(64 * 1024);
        ctx.spill_dir = Some(spill_dir.path().to_path_buf());
        ctx.enable_runtime_filters = enable_rf;
        let res = runtime
            .handle()
            .block_on(execute_async(phys, &ctx, 2))
            .unwrap();
        let mut rows: Vec<(Option<i64>, i64)> = res
            .batches
            .iter()
            .flat_map(|b| {
                let oid = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                let nid = b.column(4).as_any().downcast_ref::<Int64Array>().unwrap();
                (0..b.num_rows())
                    .map(move |i| (oid.is_valid(i).then(|| oid.value(i)), nid.value(i)))
            })
            .collect();
        rows.sort();
        rows
    };

    let with_rf = run(true);
    let without_rf = run(false);
    assert_eq!(with_rf, without_rf);
    assert_eq!(with_rf.len(), 600);
    assert!(with_rf.contains(&(Some(10), 1)));
    assert!(with_rf.contains(&(Some(110), 2)));
    assert!(with_rf.contains(&(Some(120), 3)));
    assert!(with_rf.contains(&(None, 600)));
}
