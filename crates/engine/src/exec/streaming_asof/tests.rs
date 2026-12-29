use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Date32Array, Int32Array, Int64Array, StringViewArray,
    TimestampNanosecondArray, UInt32Array,
};
use arrow::datatypes::{
    DataType, Date32Type, Field, Int32Type, Int64Type, Schema, SchemaRef, TimeUnit,
    TimestampNanosecondType,
};
use arrow::record_batch::RecordBatch;
use storage::compact::CompactionConfig;
use storage::ingest::{SyncPolicy, TableWriter, WriteConfig};
use storage::ordered::{SplitAlignment, plan_key_ranges};
use storage::runtime::StorageRuntime;
use storage::scan::{CmpOp, Predicate, Projection};
use storage::table::{Snapshot, TableSpec};
use storage::value::Literal;

use super::{MatchBuffer, StreamingAsofConfig, StreamingAsofSource, gc_byte_views};
use crate::exec::{
    AsofBuildSink, AsofInputOp, AsofProbeOp, AsofScanInput, CollectSink, ExecContext, FilterOp,
    LimitOp, PhysicalOperator, PhysicalSink, PhysicalSource, Pipeline, ProjectOp, ScanSource,
    SlotId, Source, StreamingAsofMode, execute_async,
};
use crate::expr::{BinaryOp, Expr, ScalarValue};
use crate::logical::{AsofJoinType, AsofMatchOp, asof_join_schema};
use crate::physical::PhysicalPlan;

type JoinRow = (
    Option<String>,
    Option<i64>,
    i64,
    Option<String>,
    Option<i64>,
    Option<i64>,
);

fn side_schema(sym_col: &str, val_col: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(sym_col, DataType::Utf8View, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        Field::new(val_col, DataType::Int64, false),
    ]))
}

fn make_side_batch(schema: &SchemaRef, rows: &[(Option<&str>, Option<i64>, i64)]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(StringViewArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(TimestampNanosecondArray::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

fn flush_sorted(
    rt: &Arc<StorageRuntime>,
    name: &str,
    schema: SchemaRef,
    sort_key: &[&str],
    flushed: Vec<RecordBatch>,
    live: Vec<RecordBatch>,
) -> (Snapshot, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let spec = TableSpec::new(schema, sort_key.iter().copied()).unwrap();
    let writer = TableWriter::create(
        Arc::clone(rt),
        dir.path().join(name),
        spec,
        WriteConfig {
            sync: SyncPolicy::None,
            flush_rows: NonZeroUsize::new(10_000_000).unwrap(),
            compaction: CompactionConfig::disabled(),
        },
    )
    .unwrap();
    for b in flushed {
        writer.append(b).unwrap();
        writer.flush().unwrap();
    }
    for b in live {
        writer.append(b).unwrap();
    }
    let snap = writer.snapshot();
    drop(writer);
    (snap, dir)
}

fn col(index: usize, name: &str) -> Expr {
    Expr::Column {
        index,
        name: name.into(),
    }
}

fn scan_input(table: &str, snap: &Snapshot) -> AsofScanInput {
    AsofScanInput::new(
        table,
        snap.clone(),
        Projection::all(&snap.schema),
        Predicate::True,
        Vec::new(),
    )
    .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn make_config(
    rt: &Arc<StorageRuntime>,
    left: AsofScanInput,
    right: AsofScanInput,
    mode: StreamingAsofMode,
    join_type: AsofJoinType,
    match_op: AsofMatchOp,
    left_ts: Expr,
    right_ts: Expr,
    left_keys: Vec<Expr>,
    right_keys: Vec<Expr>,
) -> StreamingAsofConfig {
    let output_schema = asof_join_schema(left.schema(), right.schema(), join_type);
    StreamingAsofConfig {
        runtime: Arc::clone(rt),
        left,
        right,
        mode,
        alignment: storage::ordered::SplitAlignment::Exact,
        join_type,
        match_op,
        left_ts,
        right_ts,
        left_keys,
        right_keys,
        output_schema,
    }
}

fn collect_join_rows(batches: &[RecordBatch]) -> Vec<JoinRow> {
    let mut out = Vec::new();
    for b in batches {
        let l_sym = b.column(0).as_string_view();
        let l_ts = b.column(1).as_primitive::<TimestampNanosecondType>();
        let l_val = b.column(2).as_primitive::<Int64Type>();
        let r_sym = b.column(3).as_string_view();
        let r_ts = b.column(4).as_primitive::<TimestampNanosecondType>();
        let r_val = b.column(5).as_primitive::<Int64Type>();
        for i in 0..b.num_rows() {
            out.push((
                (!l_sym.is_null(i)).then(|| l_sym.value(i).to_owned()),
                (!l_ts.is_null(i)).then(|| l_ts.value(i)),
                l_val.value(i),
                (!r_sym.is_null(i)).then(|| r_sym.value(i).to_owned()),
                (!r_ts.is_null(i)).then(|| r_ts.value(i)),
                (!r_val.is_null(i)).then(|| r_val.value(i)),
            ));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_oracle_asof(
    rt: &Arc<StorageRuntime>,
    left_snap: &Snapshot,
    right_snap: &Snapshot,
    join_type: AsofJoinType,
    match_op: AsofMatchOp,
    left_ts: Expr,
    right_ts: Expr,
    left_keys: Vec<Expr>,
    right_keys: Vec<Expr>,
) -> Vec<JoinRow> {
    let out_schema = asof_join_schema(&left_snap.schema, &right_snap.schema, join_type);
    let build = AsofBuildSink::new(Arc::clone(&right_snap.schema), right_ts, right_keys).unwrap();
    let probe = AsofProbeOp::new(
        SlotId(0),
        join_type,
        match_op,
        left_ts,
        left_keys,
        Arc::clone(&left_snap.schema),
        Arc::clone(&out_schema),
    )
    .unwrap();
    let plan = PhysicalPlan {
        schema: out_schema,
        pipelines: vec![
            Pipeline {
                source: PhysicalSource::Scan(ScanSource::new(
                    "quotes",
                    Arc::clone(rt),
                    right_snap.clone(),
                    Projection::all(&right_snap.schema),
                )),
                operators: Vec::new(),
                sink: PhysicalSink::AsofBuild(build),
            },
            Pipeline {
                source: PhysicalSource::Scan(ScanSource::new(
                    "trades",
                    Arc::clone(rt),
                    left_snap.clone(),
                    Projection::all(&left_snap.schema),
                )),
                operators: vec![PhysicalOperator::AsofProbe(probe)],
                sink: PhysicalSink::Collect(CollectSink),
            },
        ],
    };
    let ctx = ExecContext::new(Arc::clone(rt));
    let res = rt.handle().block_on(execute_async(plan, &ctx, 1)).unwrap();
    let mut rows = collect_join_rows(&res.batches);
    rows.sort();
    rows
}

#[allow(clippy::too_many_arguments)]
fn run_streaming_asof(
    rt: &Arc<StorageRuntime>,
    left_snap: &Snapshot,
    right_snap: &Snapshot,
    mode: StreamingAsofMode,
    join_type: AsofJoinType,
    match_op: AsofMatchOp,
    left_ts: Expr,
    right_ts: Expr,
    left_keys: Vec<Expr>,
    right_keys: Vec<Expr>,
    threads: usize,
) -> Vec<JoinRow> {
    let cfg = make_config(
        rt,
        scan_input("trades", left_snap),
        scan_input("quotes", right_snap),
        mode,
        join_type,
        match_op,
        left_ts,
        right_ts,
        left_keys,
        right_keys,
    );
    let schema = Arc::clone(&cfg.output_schema);
    let source = StreamingAsofSource::new(cfg).unwrap();
    let plan = PhysicalPlan {
        schema,
        pipelines: vec![Pipeline {
            source: PhysicalSource::StreamingAsof(Box::new(source)),
            operators: Vec::new(),
            sink: PhysicalSink::Collect(CollectSink),
        }],
    };
    let ctx = ExecContext::new(Arc::clone(rt));
    let res = rt
        .handle()
        .block_on(execute_async(plan, &ctx, threads))
        .unwrap();
    collect_join_rows(&res.batches)
}

#[test]
fn key_and_time_matches_oracle_across_all_ops_join_types_ties_nulls_and_empty_keys() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let l_schema = side_schema("ticker", "trade_id");
    let r_schema = side_schema("symbol", "quote_id");

    let left_rows = vec![
        (Some("AAPL"), Some(5), 1),
        (Some("AAPL"), Some(10), 2),
        (Some("AAPL"), Some(10), 3),
        (Some("AAPL"), Some(15), 4),
        (Some("AAPL"), Some(25), 5),
        (Some("AAPL"), None, 6),
        (Some("GOOG"), Some(10), 7),
        (Some("MSFT"), Some(10), 8),
        (Some("MSFT"), Some(20), 9),
        (None, Some(10), 10),
        (None, None, 11),
    ];
    let right_rows = vec![
        (Some("AAPL"), Some(10), 101),
        (Some("AAPL"), Some(10), 102),
        (Some("AAPL"), Some(20), 103),
        (Some("AAPL"), None, 104),
        (Some("IBM"), Some(5), 105),
        (Some("MSFT"), Some(10), 106),
        (Some("MSFT"), Some(15), 107),
        (None, Some(10), 108),
    ];

    let (l_snap, _d1) = flush_sorted(
        &rt,
        "trades",
        Arc::clone(&l_schema),
        &["ticker", "ts"],
        vec![make_side_batch(&l_schema, &left_rows)],
        vec![],
    );
    let (r_snap, _d2) = flush_sorted(
        &rt,
        "quotes",
        Arc::clone(&r_schema),
        &["symbol", "ts"],
        vec![make_side_batch(&r_schema, &right_rows)],
        vec![],
    );
    let (l_ts_snap, _d3) = flush_sorted(
        &rt,
        "trades_ts",
        Arc::clone(&l_schema),
        &["ts"],
        vec![make_side_batch(&l_schema, &left_rows)],
        vec![],
    );
    let (r_ts_snap, _d4) = flush_sorted(
        &rt,
        "quotes_ts",
        Arc::clone(&r_schema),
        &["ts"],
        vec![make_side_batch(&r_schema, &right_rows)],
        vec![],
    );

    for (ls, rs, lk, rk) in [
        (
            &l_snap,
            &r_snap,
            vec![col(0, "ticker")],
            vec![col(0, "symbol")],
        ),
        (&l_ts_snap, &r_ts_snap, Vec::new(), Vec::new()),
    ] {
        for join_type in [AsofJoinType::Left, AsofJoinType::Inner] {
            for match_op in [
                AsofMatchOp::GtEq,
                AsofMatchOp::Gt,
                AsofMatchOp::LtEq,
                AsofMatchOp::Lt,
            ] {
                let mut got = run_streaming_asof(
                    &rt,
                    ls,
                    rs,
                    StreamingAsofMode::KeyAndTime,
                    join_type,
                    match_op,
                    col(1, "ts"),
                    col(1, "ts"),
                    lk.clone(),
                    rk.clone(),
                    4,
                );
                got.sort();
                let expected = run_oracle_asof(
                    &rt,
                    ls,
                    rs,
                    join_type,
                    match_op,
                    col(1, "ts"),
                    col(1, "ts"),
                    lk.clone(),
                    rk.clone(),
                );
                assert_eq!(got, expected, "mismatch for {join_type} {match_op}");
            }
        }
    }
}

#[test]
fn key_and_time_parallel_workers_detach_across_multi_batch_right_boundaries_for_all_ops_and_limit()
{
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let l_schema = side_schema("sym", "trade_id");
    let r_schema = side_schema("sym", "quote_id");

    // >12-byte strings exercise out-of-line Utf8View data buffers across right-batch detach.
    let syms: Vec<String> = (0..8)
        .map(|i| format!("LONG_TICKER_SYMBOL_{i:02}"))
        .collect();
    let mut l_rows = Vec::with_capacity(24_004);
    let mut r_rows = Vec::with_capacity(24_004);
    for (s_idx, sym) in syms.iter().enumerate() {
        for j in 0..3_000i64 {
            let base_ts = j * 10;
            l_rows.push((
                Some(sym.as_str()),
                Some(base_ts + 3),
                (s_idx as i64) * 10_000 + j,
            ));
            if j % 3 == 0 {
                r_rows.push((
                    Some(sym.as_str()),
                    Some(base_ts),
                    (s_idx as i64) * 10_000 + j,
                ));
            }
        }
    }
    l_rows.push((None, Some(100), 999_001));
    r_rows.push((None, Some(50), 999_002));

    let (l_snap, _d1) = flush_sorted(
        &rt,
        "trades",
        Arc::clone(&l_schema),
        &["sym", "ts"],
        vec![make_side_batch(&l_schema, &l_rows)],
        vec![make_side_batch(
            &l_schema,
            &[(Some("LONG_TICKER_SYMBOL_03"), Some(55), 888_001)],
        )],
    );
    let (r_snap, _d2) = flush_sorted(
        &rt,
        "quotes",
        Arc::clone(&r_schema),
        &["sym", "ts"],
        vec![make_side_batch(&r_schema, &r_rows)],
        vec![make_side_batch(
            &r_schema,
            &[(Some("LONG_TICKER_SYMBOL_03"), Some(54), 888_002)],
        )],
    );

    let ranges = rt
        .handle()
        .block_on(plan_key_ranges(
            &rt,
            &[&l_snap, &r_snap],
            SplitAlignment::Exact,
            4,
        ))
        .unwrap();
    assert!(ranges.len() >= 2, "expected multi-partition split");

    let mut gteq_left_1t = Vec::new();
    for (join_type, match_op) in [
        (AsofJoinType::Left, AsofMatchOp::GtEq),
        (AsofJoinType::Inner, AsofMatchOp::GtEq),
        (AsofJoinType::Left, AsofMatchOp::Gt),
        (AsofJoinType::Left, AsofMatchOp::LtEq),
        (AsofJoinType::Inner, AsofMatchOp::Lt),
    ] {
        let expected = run_oracle_asof(
            &rt,
            &l_snap,
            &r_snap,
            join_type,
            match_op,
            col(1, "ts"),
            col(1, "ts"),
            vec![col(0, "sym")],
            vec![col(0, "sym")],
        );
        let got_1t = run_streaming_asof(
            &rt,
            &l_snap,
            &r_snap,
            StreamingAsofMode::KeyAndTime,
            join_type,
            match_op,
            col(1, "ts"),
            col(1, "ts"),
            vec![col(0, "sym")],
            vec![col(0, "sym")],
            1,
        );
        let got_4t = run_streaming_asof(
            &rt,
            &l_snap,
            &r_snap,
            StreamingAsofMode::KeyAndTime,
            join_type,
            match_op,
            col(1, "ts"),
            col(1, "ts"),
            vec![col(0, "sym")],
            vec![col(0, "sym")],
            4,
        );
        assert_eq!(
            got_4t, got_1t,
            "1T vs 4T mismatch for {join_type} {match_op}"
        );
        let mut sorted = got_4t;
        sorted.sort();
        assert_eq!(
            sorted, expected,
            "oracle mismatch for {join_type} {match_op}"
        );
        if join_type == AsofJoinType::Left && match_op == AsofMatchOp::GtEq {
            gteq_left_1t = got_1t;
        }
    }

    let make_src = || {
        StreamingAsofSource::new(make_config(
            &rt,
            scan_input("trades", &l_snap),
            scan_input("quotes", &r_snap),
            StreamingAsofMode::KeyAndTime,
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            col(1, "ts"),
            col(1, "ts"),
            vec![col(0, "sym")],
            vec![col(0, "sym")],
        ))
        .unwrap()
    };
    let parallel_pipe = Pipeline {
        source: PhysicalSource::StreamingAsof(Box::new(make_src())),
        operators: Vec::new(),
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert!(parallel_pipe.is_parallelizable(&[]));
    assert!(parallel_pipe.produces_ordered(&[]));

    let limited_pipe = Pipeline {
        source: PhysicalSource::StreamingAsof(Box::new(make_src())),
        operators: vec![PhysicalOperator::Limit(LimitOp {
            skip: 5,
            fetch: Some(10),
        })],
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert!(!limited_pipe.is_parallelizable(&[]));
    let ctx = ExecContext::new(Arc::clone(&rt));
    let limited_res = rt
        .handle()
        .block_on(execute_async(
            PhysicalPlan {
                schema: asof_join_schema(&l_schema, &r_schema, AsofJoinType::Left),
                pipelines: vec![limited_pipe],
            },
            &ctx,
            4,
        ))
        .unwrap();
    assert_eq!(collect_join_rows(&limited_res.batches), gteq_left_1t[5..15]);
}

#[test]
fn sparse_left_over_dense_right_compacts_match_buffer_and_time_only_pool() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let l_schema = side_schema("sym", "trade_id");
    let r_schema = side_schema("sym", "quote_id");

    // 70 separate flushed right files (exceeding MAX_POOLED_BATCHES=64!) + 1 single large live
    // right batch with > 32,768 rows and >12-byte strings so BOTH MAX_POOLED_BATCHES and
    // single-oversized-batch compaction + MatchBuffer compaction fire inside a single left batch.
    let syms = [
        "LONG_EXCHANGE_AAPL",
        "LONG_EXCHANGE_GOOG",
        "LONG_EXCHANGE_MSFT",
        "LONG_EXCHANGE_TSLA",
    ];
    let mut right_files = Vec::with_capacity(70);
    let mut ts_cursor = 0i64;
    for f in 0..70i64 {
        let mut rows = Vec::with_capacity(8);
        for k in 0..4i64 {
            rows.push((Some(syms[k as usize]), Some(ts_cursor), f * 10 + k));
            ts_cursor += 2;
        }
        right_files.push(make_side_batch(&r_schema, &rows));
    }
    let big_live_rows: Vec<(Option<&str>, Option<i64>, i64)> = (0..35_000i64)
        .map(|i| {
            let ts = ts_cursor + i * 2;
            (Some(syms[(i % 4) as usize]), Some(ts), 10_000 + i)
        })
        .collect();
    let end_ts = ts_cursor + 35_000 * 2;

    // Single small sparse left batch sampling across all 70 files and the large live batch.
    let mut l_rows = Vec::with_capacity(200);
    for step in 0..100i64 {
        let ts = (step * end_ts) / 100 + 1;
        l_rows.push((Some(syms[(step % 4) as usize]), Some(ts), step));
    }
    l_rows.push((Some("LONG_EXCHANGE_MISS"), Some(500), 999));
    l_rows.push((Some("LONG_EXCHANGE_AAPL"), None, 1000));

    // Direct regression check for `gc_byte_views`.
    let big_strings: Vec<String> = (0..8_192)
        .map(|i| format!("VERY_LONG_PAYLOAD_STRING_FOR_GC_TEST_{i:06}"))
        .collect();
    let big_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )])),
        vec![Arc::new(StringViewArray::from(big_strings)) as ArrayRef],
    )
    .unwrap();
    let taken =
        arrow::compute::take_record_batch(&big_batch, &UInt32Array::from(vec![42u32])).unwrap();
    let raw_bytes: usize = taken
        .column(0)
        .as_string_view()
        .data_buffers()
        .iter()
        .map(|b| b.len())
        .sum();
    let gced = gc_byte_views(taken).unwrap();
    let gced_bytes: usize = gced
        .column(0)
        .as_string_view()
        .data_buffers()
        .iter()
        .map(|b| b.len())
        .sum();
    assert!(gced_bytes < 1024 && gced_bytes < raw_bytes / 10);

    let (l_ts, _d1) = flush_sorted(
        &rt,
        "l_ts",
        Arc::clone(&l_schema),
        &["ts"],
        vec![make_side_batch(&l_schema, &l_rows)],
        vec![],
    );
    let (r_ts, _d2) = flush_sorted(
        &rt,
        "r_ts",
        Arc::clone(&r_schema),
        &["ts"],
        right_files.clone(),
        vec![make_side_batch(&r_schema, &big_live_rows)],
    );
    let (l_fk, _d3) = flush_sorted(
        &rt,
        "l_fk",
        Arc::clone(&l_schema),
        &["sym", "ts"],
        vec![make_side_batch(&l_schema, &l_rows)],
        vec![],
    );
    let (r_fk, _d4) = flush_sorted(
        &rt,
        "r_fk",
        Arc::clone(&r_schema),
        &["sym", "ts"],
        right_files,
        vec![make_side_batch(&r_schema, &big_live_rows)],
    );

    for (mode, ls, rs) in [
        (StreamingAsofMode::TimeOnly, &l_ts, &r_ts),
        (StreamingAsofMode::KeyAndTime, &l_fk, &r_fk),
    ] {
        for join_type in [AsofJoinType::Left, AsofJoinType::Inner] {
            for match_op in [AsofMatchOp::GtEq, AsofMatchOp::Gt] {
                let mut got = run_streaming_asof(
                    &rt,
                    ls,
                    rs,
                    mode,
                    join_type,
                    match_op,
                    col(1, "ts"),
                    col(1, "ts"),
                    vec![col(0, "sym")],
                    vec![col(0, "sym")],
                    2,
                );
                got.sort();
                let expected = run_oracle_asof(
                    &rt,
                    ls,
                    rs,
                    join_type,
                    match_op,
                    col(1, "ts"),
                    col(1, "ts"),
                    vec![col(0, "sym")],
                    vec![col(0, "sym")],
                );
                assert_eq!(
                    got, expected,
                    "mismatch for {mode:?} {join_type} {match_op}"
                );
            }
        }
    }
}

#[test]
fn transformed_or_widened_leading_key_disables_parallel_partitioning_safely() {
    let rt = Arc::new(StorageRuntime::new(4).unwrap());

    // Left has Int32 leading key, right has Int64 leading key; ProjectOp widens left to Int64.
    let l_raw_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("ts", DataType::Int64, false),
    ]));
    let r_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let l_batch = RecordBatch::try_new(
        Arc::clone(&l_raw_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10, 20, 30])) as ArrayRef,
        ],
    )
    .unwrap();
    let r_batch = RecordBatch::try_new(
        Arc::clone(&r_schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
            Arc::new(Int64Array::from(vec![5, 15, 25])) as ArrayRef,
            Arc::new(Int64Array::from(vec![100, 200, 300])) as ArrayRef,
        ],
    )
    .unwrap();
    let (l_snap, _d1) = flush_sorted(
        &rt,
        "l",
        Arc::clone(&l_raw_schema),
        &["k", "ts"],
        vec![l_batch],
        vec![],
    );
    let (r_snap, _d2) = flush_sorted(
        &rt,
        "r",
        Arc::clone(&r_schema),
        &["k", "ts"],
        vec![r_batch],
        vec![],
    );

    let widened_l_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
    ]));
    let left_input = AsofScanInput::new(
        "l",
        l_snap,
        Projection::all(&l_raw_schema),
        Predicate::True,
        vec![AsofInputOp::Project(ProjectOp {
            exprs: vec![
                Expr::Cast {
                    expr: Box::new(col(0, "k")),
                    to: DataType::Int64,
                },
                col(1, "ts"),
            ],
            schema: Arc::clone(&widened_l_schema),
        })],
    )
    .unwrap();
    let right_input = scan_input("r", &r_snap);
    let cfg = make_config(
        &rt,
        left_input,
        right_input,
        StreamingAsofMode::KeyAndTime,
        AsofJoinType::Inner,
        AsofMatchOp::GtEq,
        col(1, "ts"),
        col(1, "ts"),
        vec![col(0, "k")],
        vec![col(0, "k")],
    );
    let out_schema = Arc::clone(&cfg.output_schema);
    let src = StreamingAsofSource::new(cfg).unwrap();
    // Must fall back to single-worker instead of crashing in `plan_key_ranges` on Int32 vs Int64.
    assert!(!src.supports_parallel());

    let ctx = ExecContext::new(Arc::clone(&rt));
    let res = rt
        .handle()
        .block_on(execute_async(
            PhysicalPlan {
                schema: out_schema,
                pipelines: vec![Pipeline {
                    source: PhysicalSource::StreamingAsof(Box::new(src)),
                    operators: Vec::new(),
                    sink: PhysicalSink::Collect(CollectSink),
                }],
            },
            &ctx,
            4,
        ))
        .unwrap();
    let vals: Vec<i64> = res
        .batches
        .iter()
        .flat_map(|b| {
            b.column(4)
                .as_primitive::<Int64Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(vals, vec![100, 200, 300]);
}

#[test]
fn multi_column_eq_keys_with_partial_nulls_match_oracle_in_both_modes() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let schema = Arc::new(Schema::new(vec![
        Field::new("exch", DataType::Utf8View, true),
        Field::new("sym", DataType::Utf8View, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        Field::new("id", DataType::Int64, false),
    ]));
    type MultiKeyRow<'a> = (Option<&'a str>, Option<&'a str>, Option<i64>, i64);
    let make = |rows: &[MultiKeyRow<'_>]| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from(
                    rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(StringViewArray::from(
                    rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(TimestampNanosecondArray::from(
                    rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(Int64Array::from(
                    rows.iter().map(|r| r.3).collect::<Vec<_>>(),
                )) as ArrayRef,
            ],
        )
        .unwrap()
    };

    let l_rows = [
        (Some("NASDAQ"), Some("AAPL"), Some(10), 1),
        (Some("NASDAQ"), None, Some(15), 2),
        (None, Some("AAPL"), Some(15), 3),
        (Some("NYSE"), Some("AAPL"), Some(20), 4),
    ];
    let r_rows = [
        (Some("NASDAQ"), Some("AAPL"), Some(5), 10),
        (Some("NASDAQ"), None, Some(10), 11),
        (None, Some("AAPL"), Some(10), 12),
        (Some("NYSE"), Some("AAPL"), Some(15), 13),
    ];

    for (mode, sort_key) in [
        (StreamingAsofMode::KeyAndTime, &["exch", "sym", "ts"][..]),
        (StreamingAsofMode::TimeOnly, &["ts"][..]),
    ] {
        let (l_snap, _d1) = flush_sorted(
            &rt,
            "l",
            Arc::clone(&schema),
            sort_key,
            vec![make(&l_rows)],
            vec![],
        );
        let (r_snap, _d2) = flush_sorted(
            &rt,
            "r",
            Arc::clone(&schema),
            sort_key,
            vec![make(&r_rows)],
            vec![],
        );
        let cfg = make_config(
            &rt,
            scan_input("l", &l_snap),
            scan_input("r", &r_snap),
            mode,
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            col(2, "ts"),
            col(2, "ts"),
            vec![col(0, "exch"), col(1, "sym")],
            vec![col(0, "exch"), col(1, "sym")],
        );
        let out_schema = Arc::clone(&cfg.output_schema);
        let src = StreamingAsofSource::new(cfg).unwrap();
        let ctx = ExecContext::new(Arc::clone(&rt));
        let res = rt
            .handle()
            .block_on(execute_async(
                PhysicalPlan {
                    schema: out_schema,
                    pipelines: vec![Pipeline {
                        source: PhysicalSource::StreamingAsof(Box::new(src)),
                        operators: Vec::new(),
                        sink: PhysicalSink::Collect(CollectSink),
                    }],
                },
                &ctx,
                2,
            ))
            .unwrap();
        let mut got = Vec::new();
        for b in &res.batches {
            let l_id = b.column(3).as_primitive::<Int64Type>();
            let r_id = b.column(7).as_primitive::<Int64Type>();
            for i in 0..b.num_rows() {
                got.push((l_id.value(i), (!r_id.is_null(i)).then(|| r_id.value(i))));
            }
        }
        got.sort();
        assert_eq!(
            got,
            vec![(1, Some(10)), (2, None), (3, None), (4, Some(13))]
        );
    }
}

#[test]
fn int32_and_date32_timestamps_and_zero_column_match_buffer() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let l_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int32, false),
        Field::new("d", DataType::Date32, false),
    ]));
    let r_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int32, false),
        Field::new("d", DataType::Date32, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let l_batch = RecordBatch::try_new(
        Arc::clone(&l_schema),
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30])) as ArrayRef,
            Arc::new(Date32Array::from(vec![100, 200, 300])) as ArrayRef,
        ],
    )
    .unwrap();
    let r_batch = RecordBatch::try_new(
        Arc::clone(&r_schema),
        vec![
            Arc::new(Int32Array::from(vec![5, 20])) as ArrayRef,
            Arc::new(Date32Array::from(vec![50, 200])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1000, 2000])) as ArrayRef,
        ],
    )
    .unwrap();

    let (l_snap, _d1) = flush_sorted(
        &rt,
        "l",
        Arc::clone(&l_schema),
        &["ts"],
        vec![l_batch.clone()],
        vec![],
    );
    let (r_snap, _d2) = flush_sorted(
        &rt,
        "r",
        Arc::clone(&r_schema),
        &["ts"],
        vec![r_batch],
        vec![],
    );

    // Test BOTH Int32 (col 0) and Date32 (col 1) timestamp join columns.
    for ts_col in [col(0, "ts"), col(1, "d")] {
        let cfg = make_config(
            &rt,
            scan_input("l", &l_snap),
            scan_input("r", &r_snap),
            StreamingAsofMode::KeyAndTime,
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            ts_col.clone(),
            ts_col,
            Vec::new(),
            Vec::new(),
        );
        let out_schema = Arc::clone(&cfg.output_schema);
        let src = StreamingAsofSource::new(cfg).unwrap();
        let ctx = ExecContext::new(Arc::clone(&rt));
        let res = rt
            .handle()
            .block_on(execute_async(
                PhysicalPlan {
                    schema: out_schema,
                    pipelines: vec![Pipeline {
                        source: PhysicalSource::StreamingAsof(Box::new(src)),
                        operators: Vec::new(),
                        sink: PhysicalSink::Collect(CollectSink),
                    }],
                },
                &ctx,
                1,
            ))
            .unwrap();
        let b = &res.batches[0];
        assert_eq!(
            b.column(0).as_primitive::<Int32Type>().values(),
            &[10, 20, 30]
        );
        assert_eq!(
            b.column(3).as_primitive::<Date32Type>().values(),
            &[50, 200, 200]
        );
        assert_eq!(
            b.column(4).as_primitive::<Int64Type>().values(),
            &[1000, 2000, 2000]
        );
    }

    // Direct 0-column right schema check on `MatchBuffer::finish` (both Left and Inner).
    let empty_r_schema = Arc::new(Schema::empty());
    let empty_r_batch = RecordBatch::new_empty(Arc::clone(&empty_r_schema));
    for (join_type, expect_rows) in [(AsofJoinType::Left, 3), (AsofJoinType::Inner, 2)] {
        let mut buf = MatchBuffer::with_capacity(3, 0);
        buf.push_match(1, &empty_r_batch, 0).unwrap();
        buf.push_none();
        buf.push_match(1, &empty_r_batch, 0).unwrap();
        let out = buf
            .finish(&l_batch, &empty_r_schema, &l_schema, join_type)
            .unwrap()
            .unwrap();
        assert_eq!(out.num_columns(), 2);
        assert_eq!(out.num_rows(), expect_rows);
    }

    let r_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let make_big = |offset: i64| {
        RecordBatch::try_new(
            Arc::clone(&r_schema),
            vec![Arc::new(Int64Array::from_iter_values(offset..offset + 40_000)) as ArrayRef],
        )
        .unwrap()
    };
    let big_a = make_big(0);
    let big_b = make_big(100_000);

    let mut single_buf = MatchBuffer::with_capacity(8_192, 1);
    for i in 0..8_192 {
        single_buf.push_match(1, &big_a, i * 4).unwrap();
    }
    assert_eq!(single_buf.compactions, 0);

    let mut alternating_buf = MatchBuffer::with_capacity(200, 1);
    for i in 0..200 {
        let (id, batch) = if i % 2 == 0 { (1, &big_a) } else { (2, &big_b) };
        alternating_buf.push_match(id, batch, i).unwrap();
    }
    assert_eq!(alternating_buf.compactions, 0);

    let mut multi_buf = MatchBuffer::with_capacity(5, 1);
    for id in 1..=5u64 {
        let batch = make_big(id as i64 * 100_000);
        multi_buf.push_match(id, &batch, 7).unwrap();
    }
    assert_eq!(multi_buf.compactions, 1);
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("l", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let l5 = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("l", DataType::Int64, false)])),
        vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef],
    )
    .unwrap();
    let out = multi_buf
        .finish(&l5, &r_schema, &out_schema, AsofJoinType::Left)
        .unwrap()
        .unwrap();
    assert_eq!(
        out.column(1).as_primitive::<Int64Type>().values(),
        &[100_007, 200_007, 300_007, 400_007, 500_007]
    );
}

#[test]
fn residual_operators_and_display_formatting() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let l_schema = side_schema("sym", "trade_id");
    let r_schema = side_schema("sym", "quote_id");
    let (l_snap, _d1) = flush_sorted(
        &rt,
        "trades",
        Arc::clone(&l_schema),
        &["sym", "ts"],
        vec![make_side_batch(
            &l_schema,
            &[
                (Some("AAPL"), Some(10), 1),
                (Some("AAPL"), Some(20), 2),
                (Some("MSFT"), Some(15), 3),
            ],
        )],
        vec![],
    );
    let (r_snap, _d2) = flush_sorted(
        &rt,
        "quotes",
        Arc::clone(&r_schema),
        &["sym", "ts"],
        vec![make_side_batch(
            &r_schema,
            &[
                (Some("AAPL"), Some(5), 10),
                (Some("AAPL"), Some(15), 20),
                (Some("MSFT"), Some(10), 30),
            ],
        )],
        vec![],
    );

    let projected_r_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        Field::new("doubled_q", DataType::Int64, false),
    ]));
    let left_input = AsofScanInput::new(
        "trades",
        l_snap,
        Projection::all(&l_schema),
        Predicate::Compare {
            column: "trade_id".into(),
            op: CmpOp::Ge,
            value: Literal::Int64(2),
        },
        vec![AsofInputOp::Filter(FilterOp {
            predicate: Expr::Binary {
                left: Box::new(col(2, "trade_id")),
                op: BinaryOp::GtEq,
                right: Box::new(Expr::Literal(ScalarValue::Int64(2))),
            },
        })],
    )
    .unwrap();
    let right_input = AsofScanInput::new(
        "quotes",
        r_snap,
        Projection::all(&r_schema),
        Predicate::True,
        vec![
            AsofInputOp::Filter(FilterOp {
                predicate: Expr::Binary {
                    left: Box::new(col(2, "quote_id")),
                    op: BinaryOp::NotEq,
                    right: Box::new(Expr::Literal(ScalarValue::Int64(20))),
                },
            }),
            AsofInputOp::Project(ProjectOp {
                exprs: vec![
                    col(0, "sym"),
                    col(1, "ts"),
                    Expr::Binary {
                        left: Box::new(col(2, "quote_id")),
                        op: BinaryOp::Multiply,
                        right: Box::new(Expr::Literal(ScalarValue::Int64(2))),
                    },
                ],
                schema: projected_r_schema,
            }),
        ],
    )
    .unwrap();

    let cfg = make_config(
        &rt,
        left_input,
        right_input,
        StreamingAsofMode::KeyAndTime,
        AsofJoinType::Left,
        AsofMatchOp::GtEq,
        col(1, "ts"),
        col(1, "ts"),
        vec![col(0, "sym")],
        vec![col(0, "sym")],
    );
    let out_schema = Arc::clone(&cfg.output_schema);
    let src = StreamingAsofSource::new(cfg).unwrap();
    let display = format!("{src}");
    assert!(display.contains("left_filter=[trade_id >= 2]"), "{display}");
    assert!(display.contains("left_ops=[Filter("), "{display}");
    assert!(display.contains("right_ops=[Filter("), "{display}");
    assert!(display.contains("Project]"), "{display}");

    let ctx = ExecContext::new(Arc::clone(&rt));
    let res = rt
        .handle()
        .block_on(execute_async(
            PhysicalPlan {
                schema: out_schema,
                pipelines: vec![Pipeline {
                    source: PhysicalSource::StreamingAsof(Box::new(src)),
                    operators: Vec::new(),
                    sink: PhysicalSink::Collect(CollectSink),
                }],
            },
            &ctx,
            2,
        ))
        .unwrap();
    assert_eq!(
        collect_join_rows(&res.batches),
        vec![
            (
                Some("AAPL".into()),
                Some(20),
                2,
                Some("AAPL".into()),
                Some(5),
                Some(20)
            ),
            (
                Some("MSFT".into()),
                Some(15),
                3,
                Some("MSFT".into()),
                Some(10),
                Some(60)
            ),
        ]
    );
}

#[test]
fn empty_and_all_null_tables_in_both_modes() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let l_schema = side_schema("sym", "trade_id");
    let r_schema = side_schema("sym", "quote_id");
    let (l_snap, _d1) = flush_sorted(
        &rt,
        "trades",
        Arc::clone(&l_schema),
        &["sym", "ts"],
        vec![make_side_batch(
            &l_schema,
            &[(Some("AAPL"), Some(10), 1), (Some("MSFT"), Some(15), 2)],
        )],
        vec![],
    );
    let (r_snap, _d2) = flush_sorted(
        &rt,
        "quotes",
        Arc::clone(&r_schema),
        &["sym", "ts"],
        vec![make_side_batch(&r_schema, &[(Some("AAPL"), Some(5), 10)])],
        vec![],
    );
    let (empty_r, _d3) = flush_sorted(
        &rt,
        "er",
        Arc::clone(&r_schema),
        &["sym", "ts"],
        vec![],
        vec![],
    );
    let (all_null_r, _d4) = flush_sorted(
        &rt,
        "nr",
        Arc::clone(&r_schema),
        &["sym", "ts"],
        vec![make_side_batch(
            &r_schema,
            &[(Some("AAPL"), None, 1), (None, Some(5), 2)],
        )],
        vec![],
    );
    let (empty_l, _d5) = flush_sorted(
        &rt,
        "el",
        Arc::clone(&l_schema),
        &["sym", "ts"],
        vec![],
        vec![],
    );

    for mode in [StreamingAsofMode::KeyAndTime, StreamingAsofMode::TimeOnly] {
        for r_empty in [&empty_r, &all_null_r] {
            let left_out = run_streaming_asof(
                &rt,
                &l_snap,
                r_empty,
                mode,
                AsofJoinType::Left,
                AsofMatchOp::GtEq,
                col(1, "ts"),
                col(1, "ts"),
                vec![col(0, "sym")],
                vec![col(0, "sym")],
                2,
            );
            assert_eq!(left_out.len(), 2);
            assert!(
                left_out
                    .iter()
                    .all(|r| r.3.is_none() && r.4.is_none() && r.5.is_none())
            );

            let inner_out = run_streaming_asof(
                &rt,
                &l_snap,
                r_empty,
                mode,
                AsofJoinType::Inner,
                AsofMatchOp::GtEq,
                col(1, "ts"),
                col(1, "ts"),
                vec![col(0, "sym")],
                vec![col(0, "sym")],
                2,
            );
            assert!(inner_out.is_empty());
        }
        let empty_left = run_streaming_asof(
            &rt,
            &empty_l,
            &r_snap,
            mode,
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            col(1, "ts"),
            col(1, "ts"),
            vec![col(0, "sym")],
            vec![col(0, "sym")],
            2,
        );
        assert!(empty_left.is_empty());
    }
}

#[test]
fn mid_stream_cancellation_and_config_validation() {
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let l_schema = side_schema("sym", "trade_id");
    let r_schema = side_schema("sym", "quote_id");
    let multi_rows: Vec<(Option<&str>, Option<i64>, i64)> =
        (0..20_000i64).map(|i| (Some("AAPL"), Some(i), i)).collect();
    let (big_l, _d1) = flush_sorted(
        &rt,
        "big_l",
        Arc::clone(&l_schema),
        &["sym", "ts"],
        vec![make_side_batch(&l_schema, &multi_rows)],
        vec![],
    );
    let (big_r, _d2) = flush_sorted(
        &rt,
        "big_r",
        Arc::clone(&r_schema),
        &["sym", "ts"],
        vec![make_side_batch(&r_schema, &multi_rows)],
        vec![],
    );

    for mode in [StreamingAsofMode::KeyAndTime, StreamingAsofMode::TimeOnly] {
        let src = StreamingAsofSource::new(make_config(
            &rt,
            scan_input("big_l", &big_l),
            scan_input("big_r", &big_r),
            mode,
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            col(1, "ts"),
            col(1, "ts"),
            vec![col(0, "sym")],
            vec![col(0, "sym")],
        ))
        .unwrap();
        let ctx = ExecContext::new(Arc::clone(&rt));
        rt.handle().block_on(async {
            let g = src.init_global(&[], &ctx, 1).await.unwrap();
            let mut l = src.init_local(&g, 0);
            assert!(src.next(&g, &mut l).await.unwrap().is_some());
            src.cancel(&g);
            assert!(src.next(&g, &mut l).await.unwrap().is_none());
        });
    }

    // Validation checks: unsorted snapshot, unknown projection, TimeSweep + LtEq, TimeSweep + no keys.
    assert!(
        AsofScanInput::new(
            "unsorted",
            Snapshot::empty(Arc::clone(&l_schema)),
            Projection::all(&l_schema),
            Predicate::True,
            Vec::new(),
        )
        .is_err()
    );
    assert!(
        AsofScanInput::new(
            "bad_proj",
            big_l.clone(),
            Projection::new(["missing_col"]),
            Predicate::True,
            Vec::new(),
        )
        .is_err()
    );
    assert!(
        StreamingAsofSource::new(make_config(
            &rt,
            scan_input("big_l", &big_l),
            scan_input("big_r", &big_r),
            StreamingAsofMode::TimeOnly,
            AsofJoinType::Left,
            AsofMatchOp::LtEq,
            col(1, "ts"),
            col(1, "ts"),
            vec![col(0, "sym")],
            vec![col(0, "sym")],
        ))
        .is_err()
    );
    assert!(
        StreamingAsofSource::new(make_config(
            &rt,
            scan_input("big_l", &big_l),
            scan_input("big_r", &big_r),
            StreamingAsofMode::TimeOnly,
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            col(1, "ts"),
            col(1, "ts"),
            Vec::new(),
            Vec::new(),
        ))
        .is_err()
    );
}
