use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow::array::{
    Array, AsArray, Float64Array, Int64Array, StringViewArray, TimestampNanosecondArray,
};
use arrow::datatypes::{
    DataType, Field, Float64Type, Int64Type, Schema, SchemaRef, TimeUnit, TimestampNanosecondType,
};
use arrow::record_batch::RecordBatch;
use storage::compact::CompactionConfig;
use storage::ingest::{SyncPolicy, TableWriter, WriteConfig};
use storage::ordered::SplitAlignment;
use storage::runtime::StorageRuntime;
use storage::scan::Projection;
use storage::table::TableSpec;

use super::StreamingAggregateSink;
use crate::exec::{
    CollectSink, ExecContext, LimitOp, OrderedScanSource, PhysicalOperator, PhysicalSink,
    PhysicalSource, Pipeline, ProjectOp, Sink, SlotId, SlotSource, StreamingAggMode, drive_async,
    execute_async, test_context,
};
use crate::expr::{AggExpr, AggFunc, Expr, PositiveNanos, ScalarValue};
use crate::physical::PhysicalPlan;

fn trade_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        Field::new("qty", DataType::Int64, true),
    ]))
}

fn trade_batch(rows: &[(Option<&str>, Option<i64>, Option<i64>)]) -> RecordBatch {
    let syms: Vec<Option<&str>> = rows.iter().map(|r| r.0).collect();
    let ts: Vec<Option<i64>> = rows.iter().map(|r| r.1).collect();
    let qtys: Vec<Option<i64>> = rows.iter().map(|r| r.2).collect();
    RecordBatch::try_new(
        trade_schema(),
        vec![
            Arc::new(StringViewArray::from(syms)),
            Arc::new(TimestampNanosecondArray::from(ts)),
            Arc::new(Int64Array::from(qtys)),
        ],
    )
    .unwrap()
}

fn col(index: usize, name: &str) -> Expr {
    Expr::Column {
        index,
        name: name.into(),
    }
}

type SymBucketRow = (Option<String>, Option<i64>, Option<i64>, i64);

fn collect_sym_bucket_sum_cnt(batches: &[RecordBatch]) -> Vec<SymBucketRow> {
    let mut out = Vec::new();
    for batch in batches {
        let syms = batch.column(0).as_string_view();
        let ts = batch.column(1).as_primitive::<TimestampNanosecondType>();
        let sums = batch.column(2).as_primitive::<Int64Type>();
        let cnts = batch.column(3).as_primitive::<Int64Type>();
        for i in 0..batch.num_rows() {
            let s = (!syms.is_null(i)).then(|| syms.value(i).to_owned());
            let t = (!ts.is_null(i)).then(|| ts.value(i));
            let sum = (!sums.is_null(i)).then(|| sums.value(i));
            out.push((s, t, sum, cnts.value(i)));
        }
    }
    out
}

#[test]
fn full_key_streams_groups_across_batch_boundaries_with_nulls_zero_row_batches_and_small_flushes() {
    let minute = PositiveNanos::new(60_000_000_000).unwrap();
    let bucket_expr = Expr::TimeBucket {
        interval: minute,
        expr: Box::new(col(1, "ts")),
    };
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new(
            "bucket",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("total_qty", DataType::Int64, true),
        Field::new("cnt", DataType::Int64, false),
    ]));

    let sink = StreamingAggregateSink::new(
        vec![col(0, "sym"), bucket_expr],
        vec![
            AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(2, "qty"),
            },
            AggExpr::CountAll,
        ],
        StreamingAggMode::FullKey,
        trade_schema(),
        out_schema,
    )
    .unwrap()
    .with_batch_size(2);

    assert_eq!(
        format!("{sink}"),
        "StreamingAggregateSink(full): group by [#0 sym, TIME_BUCKET(60000000000 ns, #1 ts)], aggregates [SUM(#2 qty), COUNT(*)]"
    );

    let ctx = test_context();
    let mut global = sink.init_global(&ctx, 1).unwrap();
    let mut local = sink.init_local(&global);

    // Batch 1 ends mid-group on (AAPL, 60s).
    sink.sink(
        &global,
        &mut local,
        trade_batch(&[
            (Some("AAPL"), Some(10_000_000_000), Some(5)),
            (Some("AAPL"), Some(20_000_000_000), Some(7)),
            (Some("AAPL"), Some(65_000_000_000), Some(3)),
        ]),
    )
    .unwrap();
    // Empty batch mid-group must not flush or split the active group.
    sink.sink(&global, &mut local, RecordBatch::new_empty(trade_schema()))
        .unwrap();
    // Batch 2 continues (AAPL, 60s), adds GOOG, and ends with NULLs (NULLS LAST).
    sink.sink(
        &global,
        &mut local,
        trade_batch(&[
            (Some("AAPL"), Some(70_000_000_000), Some(4)),
            (Some("GOOG"), Some(1_000_000_000), None),
            (Some("GOOG"), None, Some(10)),
            (None, Some(5_000_000_000), Some(9)),
            (None, None, Some(11)),
        ]),
    )
    .unwrap();

    sink.combine(&mut global, local).unwrap();
    let batches = sink.finalize(global, &ctx, 1).unwrap();
    assert!(batches.len() >= 2, "expected multiple flushed batches");
    assert_eq!(
        collect_sym_bucket_sum_cnt(&batches),
        vec![
            (Some("AAPL".into()), Some(0), Some(12), 2),
            (Some("AAPL".into()), Some(60_000_000_000), Some(7), 2),
            (Some("GOOG".into()), Some(0), None, 1),
            (Some("GOOG".into()), None, Some(10), 1),
            (None, Some(0), Some(9), 1),
            (None, None, Some(11), 1),
        ]
    );
}

#[test]
fn full_key_handles_reordered_group_by_permutation_and_scalar_agg_args() {
    let minute = PositiveNanos::new(60_000_000_000).unwrap();
    let bucket_expr = Expr::TimeBucket {
        interval: minute,
        expr: Box::new(col(1, "ts")),
    };
    let out_schema = Arc::new(Schema::new(vec![
        Field::new(
            "bucket",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("sym", DataType::Utf8View, true),
        Field::new("ones", DataType::Int64, true),
        Field::new("cnt", DataType::Int64, false),
    ]));
    let sink = StreamingAggregateSink::new(
        vec![bucket_expr, col(0, "sym")],
        vec![
            AggExpr::Call {
                func: AggFunc::Sum,
                expr: Expr::Literal(ScalarValue::Int64(1)),
            },
            AggExpr::CountAll,
        ],
        StreamingAggMode::FullKey,
        trade_schema(),
        out_schema,
    )
    .unwrap()
    .with_batch_size(1);

    let ctx = test_context();
    let mut global = sink.init_global(&ctx, 1).unwrap();
    let mut local = sink.init_local(&global);
    sink.sink(
        &global,
        &mut local,
        trade_batch(&[
            (Some("AAPL"), Some(10_000_000_000), Some(1)),
            (Some("AAPL"), Some(20_000_000_000), Some(2)),
            (Some("MSFT"), Some(5_000_000_000), Some(3)),
        ]),
    )
    .unwrap();
    sink.combine(&mut global, local).unwrap();
    let batches = sink.finalize(global, &ctx, 1).unwrap();
    assert_eq!(batches.len(), 2);

    let mut rows = Vec::new();
    for b in &batches {
        let buckets = b.column(0).as_primitive::<TimestampNanosecondType>();
        let syms = b.column(1).as_string_view();
        let ones = b.column(2).as_primitive::<Int64Type>();
        let cnts = b.column(3).as_primitive::<Int64Type>();
        for i in 0..b.num_rows() {
            rows.push((
                buckets.value(i),
                syms.value(i).to_owned(),
                ones.value(i),
                cnts.value(i),
            ));
        }
    }
    assert_eq!(
        rows,
        vec![(0, "AAPL".into(), 2, 2), (0, "MSFT".into(), 1, 1),]
    );
}

#[test]
fn prefix_hash_flushes_on_prefix_change_handles_nulls_empty_batches_and_high_cardinality() {
    let minute = PositiveNanos::new(60_000_000_000).unwrap();
    let bucket_expr = Expr::TimeBucket {
        interval: minute,
        expr: Box::new(col(1, "ts")),
    };
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new(
            "bucket",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("total_qty", DataType::Int64, true),
        Field::new("cnt", DataType::Int64, false),
    ]));

    let sink = StreamingAggregateSink::new(
        vec![col(0, "sym"), bucket_expr],
        vec![
            AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(2, "qty"),
            },
            AggExpr::CountAll,
        ],
        StreamingAggMode::PrefixHash {
            prefix_positions: vec![1],
        },
        trade_schema(),
        out_schema,
    )
    .unwrap()
    .with_batch_size(3);

    assert_eq!(
        format!("{sink}"),
        "StreamingAggregateSink(prefix=[1]): group by [#0 sym, TIME_BUCKET(60000000000 ns, #1 ts)], aggregates [SUM(#2 qty), COUNT(*)]"
    );

    let ctx = test_context();
    let mut global = sink.init_global(&ctx, 1).unwrap();
    let mut local = sink.init_local(&global);

    // Minute 0 spans both batches (with a NULL sym suffix and an intervening 0-row batch).
    sink.sink(
        &global,
        &mut local,
        trade_batch(&[
            (Some("MSFT"), Some(1_000_000_000), Some(10)),
            (None, Some(5_000_000_000), Some(2)),
        ]),
    )
    .unwrap();
    sink.sink(&global, &mut local, RecordBatch::new_empty(trade_schema()))
        .unwrap();
    // Continue minute 0, then minute 1, then minute 2, then NULL prefix (NULLS LAST).
    sink.sink(
        &global,
        &mut local,
        trade_batch(&[
            (Some("MSFT"), Some(30_000_000_000), Some(5)),
            (None, Some(40_000_000_000), Some(3)),
            (Some("AAPL"), Some(65_000_000_000), Some(7)),
            (Some("GOOG"), Some(70_000_000_000), Some(8)),
            (Some("AAPL"), Some(90_000_000_000), Some(3)),
            (Some("NVDA"), Some(125_000_000_000), Some(1)),
            (Some("AAPL"), None, Some(4)),
            (None, None, Some(6)),
        ]),
    )
    .unwrap();
    sink.combine(&mut global, local).unwrap();
    let batches = sink.finalize(global, &ctx, 1).unwrap();
    assert!(
        batches.len() >= 2,
        "expected batch_size=3 to trigger flushes"
    );

    let rows = collect_sym_bucket_sum_cnt(&batches);
    assert_eq!(rows.len(), 7);
    assert_eq!(rows[0].1, Some(0));
    assert_eq!(rows[1].1, Some(0));
    assert_eq!(rows[2].1, Some(60_000_000_000));
    assert_eq!(rows[3].1, Some(60_000_000_000));
    assert_eq!(rows[4].1, Some(120_000_000_000));
    assert_eq!(rows[5].1, None);
    assert_eq!(rows[6].1, None);

    let mut min0 = rows[0..2].to_vec();
    min0.sort();
    assert_eq!(
        min0,
        vec![
            (None, Some(0), Some(5), 2),
            (Some("MSFT".into()), Some(0), Some(15), 2),
        ]
    );
    let mut min1 = rows[2..4].to_vec();
    min1.sort();
    assert_eq!(
        min1,
        vec![
            (Some("AAPL".into()), Some(60_000_000_000), Some(10), 2),
            (Some("GOOG".into()), Some(60_000_000_000), Some(8), 1),
        ]
    );
    assert_eq!(
        rows[4],
        (Some("NVDA".into()), Some(120_000_000_000), Some(1), 1)
    );
    let mut null_bucket = rows[5..7].to_vec();
    null_bucket.sort();
    assert_eq!(
        null_bucket,
        vec![
            (None, None, Some(6), 1),
            (Some("AAPL".into()), None, Some(4), 1),
        ]
    );
}

#[test]
fn zero_aggregates_and_non_contiguous_multi_column_prefix_work_in_both_modes() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8View, false),
        Field::new("c", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 1, 2, 2])),
            Arc::new(StringViewArray::from(vec!["x", "y", "x", "x", "z"])),
            Arc::new(Int64Array::from(vec![10, 10, 10, 10, 20])),
        ],
    )
    .unwrap();

    // PrefixHash with non-contiguous prefix_positions = [2, 0] (ordered on (c, a), suffix = b)
    // and zero aggregates (SELECT DISTINCT style).
    let prefix_sink = StreamingAggregateSink::new(
        vec![col(0, "a"), col(1, "b"), col(2, "c")],
        Vec::new(),
        StreamingAggMode::PrefixHash {
            prefix_positions: vec![2, 0],
        },
        Arc::clone(&schema),
        Arc::clone(&schema),
    )
    .unwrap();

    let ctx = test_context();
    let mut global = prefix_sink.init_global(&ctx, 1).unwrap();
    let mut local = prefix_sink.init_local(&global);
    prefix_sink
        .sink(&global, &mut local, batch.clone())
        .unwrap();
    prefix_sink.combine(&mut global, local).unwrap();
    let out = prefix_sink.finalize(global, &ctx, 1).unwrap();
    let rows: Vec<(i64, String, i64)> = out
        .iter()
        .flat_map(|b| {
            let a = b.column(0).as_primitive::<Int64Type>();
            let s = b.column(1).as_string_view();
            let c = b.column(2).as_primitive::<Int64Type>();
            (0..b.num_rows()).map(move |i| (a.value(i), s.value(i).to_owned(), c.value(i)))
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (1, "x".into(), 10),
            (1, "y".into(), 10),
            (2, "x".into(), 10),
            (2, "z".into(), 20),
        ]
    );

    // FullKey with zero aggregates.
    let full_schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let full_sink = StreamingAggregateSink::new(
        vec![col(0, "a")],
        Vec::new(),
        StreamingAggMode::FullKey,
        schema,
        full_schema,
    )
    .unwrap();
    let mut g2 = full_sink.init_global(&ctx, 1).unwrap();
    let mut l2 = full_sink.init_local(&g2);
    full_sink.sink(&g2, &mut l2, batch).unwrap();
    full_sink.combine(&mut g2, l2).unwrap();
    let out2 = full_sink.finalize(g2, &ctx, 1).unwrap();
    let a_vals: Vec<i64> = out2
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_primitive::<Int64Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(a_vals, vec![1, 2]);
}

#[test]
fn float64_group_keys_collapse_nan_and_distinguish_signed_zero_in_both_modes() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Float64, false),
        Field::new("s", DataType::Int64, false),
    ]));
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Float64, false),
        Field::new("s", DataType::Int64, false),
        Field::new("cnt", DataType::Int64, false),
    ]));
    // Ordered by k using Arrow's total order (-0.0 < +0.0 < NaN).
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![
                -0.0,
                -0.0,
                0.0,
                f64::NAN,
                f64::NAN,
            ])),
            Arc::new(Int64Array::from(vec![1, 1, 1, 1, 1])),
        ],
    )
    .unwrap();

    for mode in [
        StreamingAggMode::FullKey,
        StreamingAggMode::PrefixHash {
            prefix_positions: vec![0],
        },
    ] {
        let sink = StreamingAggregateSink::new(
            vec![col(0, "k"), col(1, "s")],
            vec![AggExpr::CountAll],
            mode,
            Arc::clone(&schema),
            Arc::clone(&out_schema),
        )
        .unwrap();
        let ctx = test_context();
        let mut g = sink.init_global(&ctx, 1).unwrap();
        let mut l = sink.init_local(&g);
        sink.sink(&g, &mut l, batch.clone()).unwrap();
        sink.combine(&mut g, l).unwrap();
        let out = sink.finalize(g, &ctx, 1).unwrap();
        assert_eq!(out.len(), 1);
        let ks = out[0].column(0).as_primitive::<Float64Type>();
        let cnts = out[0].column(2).as_primitive::<Int64Type>();
        assert_eq!(out[0].num_rows(), 3);
        assert_eq!(ks.value(0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(cnts.value(0), 2);
        assert_eq!(ks.value(1).to_bits(), (0.0_f64).to_bits());
        assert_eq!(cnts.value(1), 1);
        assert!(ks.value(2).is_nan());
        assert_eq!(cnts.value(2), 2);
    }
}

#[test]
fn empty_input_and_invalid_configurations() {
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        Field::new("cnt", DataType::Int64, false),
    ]));
    let rt = Arc::new(StorageRuntime::new(1).unwrap());

    for mode in [
        StreamingAggMode::FullKey,
        StreamingAggMode::PrefixHash {
            prefix_positions: vec![0],
        },
    ] {
        let sink = StreamingAggregateSink::new(
            vec![col(0, "sym"), col(1, "ts")],
            vec![AggExpr::CountAll],
            mode,
            trade_schema(),
            Arc::clone(&out_schema),
        )
        .unwrap();
        let plan = PhysicalPlan {
            schema: Arc::clone(&out_schema),
            pipelines: vec![
                Pipeline {
                    source: PhysicalSource::Empty,
                    operators: Vec::new(),
                    sink: PhysicalSink::StreamingAggregate(sink),
                },
                Pipeline {
                    source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
                    operators: Vec::new(),
                    sink: PhysicalSink::Collect(CollectSink),
                },
            ],
        };
        let ctx = ExecContext::new(rt.clone());
        let res = rt.handle().block_on(execute_async(plan, &ctx, 1)).unwrap();
        assert!(res.batches.is_empty());
    }

    assert!(
        StreamingAggregateSink::new(
            Vec::new(),
            vec![AggExpr::CountAll],
            StreamingAggMode::FullKey,
            trade_schema(),
            Arc::new(Schema::empty()),
        )
        .is_err()
    );
    for bad in [vec![], vec![0, 1], vec![0, 0], vec![2]] {
        assert!(
            StreamingAggregateSink::new(
                vec![col(0, "sym"), col(1, "ts")],
                vec![AggExpr::CountAll],
                StreamingAggMode::PrefixHash {
                    prefix_positions: bad,
                },
                trade_schema(),
                Arc::new(Schema::empty()),
            )
            .is_err()
        );
    }
}

#[test]
fn multi_worker_ordered_scan_and_streaming_agg_preserve_order_with_nulls_live_mem_and_limit_pipeline()
 {
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let schema = trade_schema();
    let dir = tempfile::tempdir().unwrap();
    let spec = TableSpec::new(Arc::clone(&schema), ["sym", "ts"]).unwrap();
    let writer = TableWriter::create(
        Arc::clone(&rt),
        dir.path().join("trades"),
        spec,
        WriteConfig {
            sync: SyncPolicy::None,
            flush_rows: NonZeroUsize::new(10_000_000).unwrap(),
            compaction: CompactionConfig::disabled(),
        },
    )
    .unwrap();

    // Two overlapping flushed files + live unflushed memory + trailing NULL keys.
    let syms: Vec<String> = (0..8).map(|i| format!("SYM{i:02}")).collect();
    let mut f1 = Vec::new();
    let mut f2 = Vec::new();
    for sym in &syms {
        for j in 0..2_500i64 {
            let row = (Some(sym.as_str()), Some(j * 1_000_000_000), Some(1));
            if j % 2 == 0 {
                f1.push(row);
            } else {
                f2.push(row);
            }
        }
    }
    f1.push((None, Some(10), Some(5)));
    f2.push((None, Some(20), Some(7)));
    writer.append(trade_batch(&f1)).unwrap();
    writer.flush().unwrap();
    writer.append(trade_batch(&f2)).unwrap();
    writer.flush().unwrap();
    // Unflushed live memory rows spanning SYM02 and NULL.
    writer
        .append(trade_batch(&[
            (Some("SYM02"), Some(99), Some(10)),
            (None, Some(30), Some(3)),
        ]))
        .unwrap();
    let snap = writer.snapshot();

    let agg_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new("total_qty", DataType::Int64, true),
        Field::new("cnt", DataType::Int64, false),
    ]));

    // 2-pipeline execution: P1 (OrderedScan -> StreamingAggregate, parallel 4T)
    // followed by P2 (SlotSource -> Project -> Limit(skip=2, fetch=7) -> CollectSink).
    // P2 MUST run single-worker because P1's StreamingAggregate produces ordered output and P2
    // collects/limits in order. By contrast, a downstream SortSink does not need ordered input
    // and stays parallelizable.
    let ranges = rt
        .handle()
        .block_on(storage::ordered::plan_key_ranges(
            &rt,
            &[&snap],
            SplitAlignment::Exact,
            4,
        ))
        .unwrap();
    assert!(
        ranges.len() >= 2,
        "expected multi-partition split for multi-worker test, got {}",
        ranges.len()
    );
    let p1 = Pipeline {
        source: PhysicalSource::OrderedScan(OrderedScanSource::new(
            "trades",
            Arc::clone(&rt),
            snap.clone(),
            Projection::all(&schema),
            SplitAlignment::Exact,
        )),
        operators: Vec::new(),
        sink: PhysicalSink::StreamingAggregate(
            StreamingAggregateSink::new(
                vec![col(0, "sym")],
                vec![
                    AggExpr::Call {
                        func: AggFunc::Sum,
                        expr: col(2, "qty"),
                    },
                    AggExpr::CountAll,
                ],
                StreamingAggMode::FullKey,
                Arc::clone(&schema),
                Arc::clone(&agg_schema),
            )
            .unwrap(),
        ),
    };
    let p2 = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
        operators: vec![
            PhysicalOperator::Project(ProjectOp {
                exprs: vec![col(0, "sym"), col(1, "total_qty"), col(2, "cnt")],
                schema: Arc::clone(&agg_schema),
            }),
            PhysicalOperator::Limit(LimitOp {
                skip: 2,
                fetch: Some(7),
            }),
        ],
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert!(p1.is_parallelizable(&[]));
    assert!(p1.produces_ordered(&[]));
    assert!(!p2.is_parallelizable(std::slice::from_ref(&p1)));

    // Downstream SortSink reading from StreamingAggregate does not depend on input order.
    let p2_sort = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
        operators: Vec::new(),
        sink: PhysicalSink::Sort(
            crate::exec::SortSink::new(
                vec![crate::expr::SortKey {
                    expr: col(1, "total_qty"),
                    ascending: false,
                    nulls_first: false,
                }],
                Arc::clone(&agg_schema),
            )
            .unwrap(),
        ),
    };
    assert!(p2_sort.is_parallelizable(std::slice::from_ref(&p1)));

    let plan = PhysicalPlan {
        schema: agg_schema,
        pipelines: vec![p1, p2],
    };
    let ctx = ExecContext::new(rt.clone());
    let res = rt.handle().block_on(execute_async(plan, &ctx, 4)).unwrap();

    let mut got = Vec::new();
    for b in &res.batches {
        let s = b.column(0).as_string_view();
        let sum = b.column(1).as_primitive::<Int64Type>();
        let cnt = b.column(2).as_primitive::<Int64Type>();
        for i in 0..b.num_rows() {
            let sym = (!s.is_null(i)).then(|| s.value(i).to_owned());
            got.push((sym, sum.value(i), cnt.value(i)));
        }
    }
    // Expected sorted order after skipping SYM00, SYM01: SYM02..SYM07 + NULL (last!).
    assert_eq!(
        got,
        vec![
            (Some("SYM02".into()), 2_510, 2_501),
            (Some("SYM03".into()), 2_500, 2_500),
            (Some("SYM04".into()), 2_500, 2_500),
            (Some("SYM05".into()), 2_500, 2_500),
            (Some("SYM06".into()), 2_500, 2_500),
            (Some("SYM07".into()), 2_500, 2_500),
            (None, 15, 3),
        ]
    );
}

#[test]
fn multi_worker_prefix_hash_with_time_bucket_alignment_never_splits_a_bucket() {
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let schema = trade_schema();
    let dir = tempfile::tempdir().unwrap();
    let spec = TableSpec::new(Arc::clone(&schema), ["ts"]).unwrap();
    let writer = TableWriter::create(
        Arc::clone(&rt),
        dir.path().join("ts_trades"),
        spec,
        WriteConfig {
            sync: SyncPolicy::None,
            flush_rows: NonZeroUsize::new(10_000_000).unwrap(),
            compaction: CompactionConfig::disabled(),
        },
    )
    .unwrap();

    let minute_ns = 60_000_000_000i64;
    // 40,000 rows spanning 10 minutes across 4 symbols (1,000 rows per (minute, symbol)).
    let syms = ["AAPL", "GOOG", "MSFT", "TSLA"];
    let mut rows = Vec::with_capacity(40_000);
    for m in 0..10i64 {
        for j in 0..4_000i64 {
            let sym = syms[(j % 4) as usize];
            let ts = m * minute_ns + j * 10_000_000 + 123_456;
            rows.push((Some(sym), Some(ts), Some(1)));
        }
    }
    writer.append(trade_batch(&rows)).unwrap();
    writer.flush().unwrap();
    let snap = writer.snapshot();
    let ranges = rt
        .handle()
        .block_on(storage::ordered::plan_key_ranges(
            &rt,
            &[&snap],
            SplitAlignment::TimeBucketNanos(minute_ns),
            4,
        ))
        .unwrap();
    assert!(
        ranges.len() >= 2,
        "expected multi-partition split for time-bucket test, got {}",
        ranges.len()
    );

    let minute = PositiveNanos::new(minute_ns).unwrap();
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new(
            "bucket",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("total_qty", DataType::Int64, true),
        Field::new("cnt", DataType::Int64, false),
    ]));

    let source = OrderedScanSource::new(
        "ts_trades",
        Arc::clone(&rt),
        snap,
        Projection::all(&schema),
        SplitAlignment::TimeBucketNanos(minute_ns),
    );
    let sink = StreamingAggregateSink::new(
        vec![
            col(0, "sym"),
            Expr::TimeBucket {
                interval: minute,
                expr: Box::new(col(1, "ts")),
            },
        ],
        vec![
            AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(2, "qty"),
            },
            AggExpr::CountAll,
        ],
        StreamingAggMode::PrefixHash {
            prefix_positions: vec![1],
        },
        schema,
        out_schema,
    )
    .unwrap();

    let ctx = ExecContext::new(rt.clone());
    let batches = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            source,
            Vec::new(),
            sink,
            &[],
            &ctx,
            4,
        ))
        .unwrap();

    let got = collect_sym_bucket_sum_cnt(&batches);
    // Exactly 10 buckets x 4 symbols = 40 rows (no split buckets across workers!).
    assert_eq!(got.len(), 40);
    // Output buckets must be non-decreasing across all workers.
    for w in got.windows(2) {
        assert!(
            w[0].1 <= w[1].1,
            "buckets out of order: {:?} > {:?}",
            w[0].1,
            w[1].1
        );
    }
    for row in &got {
        assert_eq!(row.2, Some(1_000));
        assert_eq!(row.3, 1_000);
    }
}

#[test]
fn high_cardinality_prefix_mid_batch_multi_flush_row_zero_flush_and_all_accumulators() {
    use arrow::array::Decimal128Array;
    use arrow::datatypes::Decimal128Type;

    let in_schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("s", DataType::Utf8View, false),
        Field::new("label", DataType::Utf8View, true),
        Field::new("price", DataType::Decimal128(10, 2), true),
        Field::new("score", DataType::Float64, true),
    ]));
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("s", DataType::Utf8View, false),
        Field::new("min_label", DataType::Utf8View, true),
        Field::new("max_price", DataType::Decimal128(10, 2), true),
        Field::new("avg_score", DataType::Float64, true),
        Field::new("cnt_score", DataType::Int64, false),
        Field::new("scalar_sum", DataType::Int64, true),
    ]));

    type AllAggInputRow<'a> = (i64, &'a str, Option<&'a str>, Option<i128>, Option<f64>);
    let make = |rows: &[AllAggInputRow<'_>]| {
        RecordBatch::try_new(
            Arc::clone(&in_schema),
            vec![
                Arc::new(Int64Array::from(
                    rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )),
                Arc::new(StringViewArray::from(
                    rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                )),
                Arc::new(StringViewArray::from(
                    rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )),
                Arc::new(
                    Decimal128Array::from(rows.iter().map(|r| r.3).collect::<Vec<_>>())
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.4).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    };

    let aggs = vec![
        AggExpr::Call {
            func: AggFunc::Min,
            expr: col(2, "label"),
        },
        AggExpr::Call {
            func: AggFunc::Max,
            expr: col(3, "price"),
        },
        AggExpr::Call {
            func: AggFunc::Avg,
            expr: col(4, "score"),
        },
        AggExpr::Call {
            func: AggFunc::Count,
            expr: col(4, "score"),
        },
        AggExpr::Call {
            func: AggFunc::Sum,
            expr: Expr::Literal(ScalarValue::Int64(3)),
        },
    ];

    // batch_size = 2:
    // - Batch 1: prefix 1 has 3 distinct suffixes ("b", "a", "c") -> exceeds batch_size without
    //   prematurely flushing mid-prefix.
    // - Batch 2: continues prefix 1 ("a" merges with Batch 1's "a"), then prefix 2 ("x"), then
    //   prefix 3 ("y", "z"), then prefix 4 ("w") -> triggers multiple mid-batch flushes with
    //   chunk_start > 0.
    // - Batch 3: starts immediately with prefix 5 ("q") when table.len() >= batch_size ->
    //   exercises i == 0 flush (empty slice apply_slice(0..0)).
    let b1 = make(&[
        (1, "b", Some("zebra"), Some(200), Some(10.0)),
        (1, "a", Some("beta"), Some(100), None),
        (1, "c", None, None, Some(5.0)),
    ]);
    let b2 = make(&[
        (1, "a", Some("alpha"), Some(150), Some(20.0)),
        (2, "x", Some("m"), Some(50), Some(4.0)),
        (3, "y", Some("k"), Some(60), Some(6.0)),
        (3, "z", Some("j"), Some(70), Some(8.0)),
        (4, "w", Some("p"), Some(80), Some(12.0)),
    ]);
    let b3 = make(&[(5, "q", Some("r"), Some(90), Some(14.0))]);

    let sink = StreamingAggregateSink::new(
        vec![col(0, "p"), col(1, "s")],
        aggs.clone(),
        StreamingAggMode::PrefixHash {
            prefix_positions: vec![0],
        },
        Arc::clone(&in_schema),
        Arc::clone(&out_schema),
    )
    .unwrap()
    .with_batch_size(2);

    let ctx = test_context();
    let mut global = sink.init_global(&ctx, 1).unwrap();
    let mut local = sink.init_local(&global);
    sink.sink(&global, &mut local, b1).unwrap();
    sink.sink(&global, &mut local, b2).unwrap();
    sink.sink(&global, &mut local, b3).unwrap();
    sink.combine(&mut global, local).unwrap();
    let out = sink.finalize(global, &ctx, 1).unwrap();
    assert!(
        out.len() >= 3,
        "expected >= 3 flushed batches, got {}",
        out.len()
    );

    let mut got = Vec::new();
    for b in &out {
        let ps = b.column(0).as_primitive::<Int64Type>();
        let ss = b.column(1).as_string_view();
        let lbls = b.column(2).as_string_view();
        let prices = b.column(3).as_primitive::<Decimal128Type>();
        let avgs = b.column(4).as_primitive::<Float64Type>();
        let cnts = b.column(5).as_primitive::<Int64Type>();
        let sums = b.column(6).as_primitive::<Int64Type>();
        for i in 0..b.num_rows() {
            got.push((
                ps.value(i),
                ss.value(i).to_owned(),
                (!lbls.is_null(i)).then(|| lbls.value(i).to_owned()),
                (!prices.is_null(i)).then(|| prices.value(i)),
                (!avgs.is_null(i)).then(|| avgs.value(i)),
                cnts.value(i),
                sums.value(i),
            ));
        }
    }
    // Check prefix monotonicity before sorting within prefix 1.
    for w in got.windows(2) {
        assert!(w[0].0 <= w[1].0);
    }
    got[0..3].sort_by(|a, b| a.1.cmp(&b.1));
    assert_eq!(
        got,
        vec![
            (
                1,
                "a".into(),
                Some("alpha".into()),
                Some(150),
                Some(20.0),
                1,
                6
            ),
            (
                1,
                "b".into(),
                Some("zebra".into()),
                Some(200),
                Some(10.0),
                1,
                3
            ),
            (1, "c".into(), None, None, Some(5.0), 1, 3),
            (2, "x".into(), Some("m".into()), Some(50), Some(4.0), 1, 3),
            (3, "y".into(), Some("k".into()), Some(60), Some(6.0), 1, 3),
            (3, "z".into(), Some("j".into()), Some(70), Some(8.0), 1, 3),
            (4, "w".into(), Some("p".into()), Some(80), Some(12.0), 1, 3),
            (5, "q".into(), Some("r".into()), Some(90), Some(14.0), 1, 3),
        ]
    );

    // Same all-accumulator + i == 0 flush + mid-batch multi-flush check for FullKey mode.
    let fk_b1 = make(&[
        (1, "a", Some("beta"), Some(100), None),
        (1, "a", Some("alpha"), Some(150), Some(20.0)),
        (1, "b", Some("zebra"), Some(200), Some(10.0)),
    ]);
    let fk_b2 = make(&[
        (2, "x", Some("m"), Some(50), Some(4.0)),
        (3, "y", Some("k"), Some(60), Some(6.0)),
        (4, "w", Some("p"), Some(80), Some(12.0)),
    ]);
    let fk_sink = StreamingAggregateSink::new(
        vec![col(0, "p"), col(1, "s")],
        aggs,
        StreamingAggMode::FullKey,
        in_schema,
        out_schema,
    )
    .unwrap()
    .with_batch_size(2);
    let mut fg = fk_sink.init_global(&ctx, 1).unwrap();
    let mut fl = fk_sink.init_local(&fg);
    fk_sink.sink(&fg, &mut fl, fk_b1).unwrap();
    // fk_b1 ended with exactly 2 groups == batch_size, so fk_b2 row 0 triggers i == 0 flush.
    fk_sink.sink(&fg, &mut fl, fk_b2).unwrap();
    fk_sink.combine(&mut fg, fl).unwrap();
    let fk_out = fk_sink.finalize(fg, &ctx, 1).unwrap();
    assert_eq!(fk_out.len(), 3);
    let total_rows: usize = fk_out.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 5);
}
