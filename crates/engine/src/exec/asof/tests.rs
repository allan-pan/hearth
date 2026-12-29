use arrow::array::{
    Date32Array, Int32Array, Int64Array, StringViewArray, TimestampNanosecondArray,
};
use arrow::datatypes::{Field, Schema};

use super::*;
use crate::exec::{CollectSink, ExecContext, PhysicalOperator, SlotSource, drive_async};
use crate::logical::asof_join_schema;
use crate::types::TIMESTAMP_NANOS;
use storage::runtime::StorageRuntime;

fn col(index: usize, name: &str) -> Expr {
    Expr::Column {
        index,
        name: name.into(),
    }
}

fn market_schema(value_col: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", TIMESTAMP_NANOS, true),
        Field::new("symbol", DataType::Utf8View, true),
        Field::new(value_col, DataType::Int64, false),
    ]))
}

fn market_batch(value_col: &str, rows: &[(Option<i64>, Option<&str>, i64)]) -> RecordBatch {
    let ts: ArrayRef = Arc::new(TimestampNanosecondArray::from(
        rows.iter().map(|r| r.0).collect::<Vec<_>>(),
    ));
    let sym: ArrayRef = Arc::new(StringViewArray::from(
        rows.iter().map(|r| r.1).collect::<Vec<_>>(),
    ));
    let val: ArrayRef = Arc::new(Int64Array::from(
        rows.iter().map(|r| r.2).collect::<Vec<_>>(),
    ));
    RecordBatch::try_new(market_schema(value_col), vec![ts, sym, val]).unwrap()
}

fn trades_batch(rows: &[(Option<i64>, Option<&str>, i64)]) -> RecordBatch {
    market_batch("price", rows)
}

fn quotes_batch(rows: &[(Option<i64>, Option<&str>, i64)]) -> RecordBatch {
    market_batch("bid", rows)
}

fn run_asof(
    left_batches: Vec<RecordBatch>,
    right_batches: Vec<RecordBatch>,
    join_type: AsofJoinType,
    match_op: AsofMatchOp,
    use_symbol_key: bool,
    workers: usize,
) -> Vec<(i64, Option<i64>)> {
    let rt = Arc::new(StorageRuntime::new(workers).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let left_schema = market_schema("price");
    let right_schema = market_schema("bid");
    let output_schema = asof_join_schema(&left_schema, &right_schema, join_type);
    let right_keys = if use_symbol_key {
        vec![col(1, "symbol")]
    } else {
        Vec::new()
    };
    let left_keys = right_keys.clone();

    let build_sink = AsofBuildSink::new(right_schema, col(0, "ts"), right_keys).unwrap();
    let build_slots = [SlotValue::Batches(right_batches)];
    let index = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            SlotSource::new(SlotId(0)),
            Vec::new(),
            build_sink,
            &build_slots,
            &ctx,
            workers,
        ))
        .unwrap();

    let probe_op = AsofProbeOp::new(
        SlotId(1),
        join_type,
        match_op,
        col(0, "ts"),
        left_keys,
        left_schema,
        output_schema,
    )
    .unwrap();
    let probe_slots = [
        SlotValue::Batches(left_batches),
        SlotValue::AsofIndex(index),
    ];
    let out = rt
        .handle()
        .block_on(drive_async(
            SlotSource::new(SlotId(0)),
            vec![PhysicalOperator::AsofProbe(probe_op)],
            CollectSink,
            &probe_slots,
            &ctx,
            workers,
        ))
        .unwrap();

    let mut pairs = Vec::new();
    for batch in &out {
        let prices = batch.column(2).as_primitive::<Int64Type>();
        let bids = batch.column(5).as_primitive::<Int64Type>();
        for i in 0..batch.num_rows() {
            let bid = bids.is_valid(i).then(|| bids.value(i));
            pairs.push((prices.value(i), bid));
        }
    }
    pairs
}

#[test]
fn all_four_match_ops_and_duplicate_tie_breaking() {
    let sorted_quotes = vec![quotes_batch(&[
        (Some(10), Some("AAPL"), 100),
        (Some(20), Some("AAPL"), 201),
        (Some(20), Some("AAPL"), 202),
        (Some(30), Some("AAPL"), 300),
    ])];
    let unsorted_quotes = vec![quotes_batch(&[
        (Some(30), Some("AAPL"), 300),
        (Some(20), Some("AAPL"), 201),
        (Some(10), Some("AAPL"), 100),
        (Some(20), Some("AAPL"), 202),
    ])];
    let trades = vec![trades_batch(&[
        (Some(5), Some("AAPL"), 1),
        (Some(20), Some("AAPL"), 2),
        (Some(25), Some("AAPL"), 3),
        (Some(35), Some("AAPL"), 4),
    ])];

    for quotes in [sorted_quotes, unsorted_quotes] {
        assert_eq!(
            run_asof(
                trades.clone(),
                quotes.clone(),
                AsofJoinType::Left,
                AsofMatchOp::GtEq,
                true,
                1
            ),
            vec![(1, None), (2, Some(202)), (3, Some(202)), (4, Some(300))]
        );
        assert_eq!(
            run_asof(
                trades.clone(),
                quotes.clone(),
                AsofJoinType::Left,
                AsofMatchOp::Gt,
                true,
                1
            ),
            vec![(1, None), (2, Some(100)), (3, Some(202)), (4, Some(300))]
        );
        assert_eq!(
            run_asof(
                trades.clone(),
                quotes.clone(),
                AsofJoinType::Left,
                AsofMatchOp::LtEq,
                true,
                1
            ),
            vec![(1, Some(100)), (2, Some(201)), (3, Some(300)), (4, None)]
        );
        assert_eq!(
            run_asof(
                trades.clone(),
                quotes.clone(),
                AsofJoinType::Left,
                AsofMatchOp::Lt,
                true,
                1
            ),
            vec![(1, Some(100)), (2, Some(300)), (3, Some(300)), (4, None)]
        );
    }
}

#[test]
fn inner_vs_left_unmatched_all_matched_and_null_handling() {
    let quotes = vec![quotes_batch(&[
        (None, Some("AAPL"), 999),
        (Some(10), None, 888),
        (Some(10), Some("AAPL"), 100),
        (Some(15), Some("MSFT"), 500),
    ])];
    let trades = vec![trades_batch(&[
        (Some(12), Some("AAPL"), 1),
        (Some(12), Some("GOOG"), 2),
        (None, Some("AAPL"), 3),
        (Some(12), None, 4),
        (Some(10), Some("MSFT"), 5),
    ])];

    assert_eq!(
        run_asof(
            trades.clone(),
            quotes.clone(),
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            true,
            1
        ),
        vec![(1, Some(100)), (2, None), (3, None), (4, None), (5, None)]
    );
    // Partially matched Inner batch exercises filter_record_batch path.
    assert_eq!(
        run_asof(
            trades,
            quotes.clone(),
            AsofJoinType::Inner,
            AsofMatchOp::GtEq,
            true,
            1
        ),
        vec![(1, Some(100))]
    );
    // Fully matched Inner batch exercises zero-copy left path.
    let all_matched = vec![trades_batch(&[
        (Some(12), Some("AAPL"), 10),
        (Some(20), Some("MSFT"), 20),
    ])];
    assert_eq!(
        run_asof(
            all_matched,
            quotes,
            AsofJoinType::Inner,
            AsofMatchOp::GtEq,
            true,
            1
        ),
        vec![(10, Some(100)), (20, Some(500))]
    );
}

#[test]
fn empty_and_all_null_right_table_fast_paths() {
    let trades = vec![trades_batch(&[
        (Some(10), Some("AAPL"), 1),
        (Some(20), Some("MSFT"), 2),
    ])];
    let all_null_quotes = vec![quotes_batch(&[
        (None, Some("AAPL"), 100),
        (Some(5), None, 200),
    ])];

    for right in [Vec::new(), all_null_quotes] {
        assert_eq!(
            run_asof(
                trades.clone(),
                right.clone(),
                AsofJoinType::Left,
                AsofMatchOp::GtEq,
                true,
                1
            ),
            vec![(1, None), (2, None)]
        );
        assert_eq!(
            run_asof(
                trades.clone(),
                right,
                AsofJoinType::Inner,
                AsofMatchOp::GtEq,
                true,
                1
            ),
            Vec::new()
        );
    }
}

#[test]
fn global_unpartitioned_join_matches_across_symbols() {
    let quotes = vec![quotes_batch(&[
        (Some(10), Some("MSFT"), 100),
        (Some(20), Some("AAPL"), 200),
    ])];
    let trades = vec![trades_batch(&[
        (Some(15), Some("AAPL"), 1),
        (Some(25), Some("GOOG"), 2),
    ])];
    assert_eq!(
        run_asof(
            trades,
            quotes,
            AsofJoinType::Left,
            AsofMatchOp::GtEq,
            false,
            1
        ),
        vec![(1, Some(100)), (2, Some(200))]
    );
}

#[test]
fn multi_column_on_keys_and_int32_date32_timestamps() {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("d", DataType::Date32, false),
        Field::new("sym", DataType::Utf8View, false),
        Field::new("venue", DataType::Int32, false),
    ]));
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("d", DataType::Date32, false),
        Field::new("sym", DataType::Utf8View, false),
        Field::new("venue", DataType::Int32, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let output_schema = asof_join_schema(&left_schema, &right_schema, AsofJoinType::Left);

    let right_batch = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Date32Array::from(vec![10, 20, 15])),
            Arc::new(StringViewArray::from(vec!["AAPL", "AAPL", "AAPL"])),
            Arc::new(Int32Array::from(vec![1, 1, 2])),
            Arc::new(Int64Array::from(vec![100, 200, 300])),
        ],
    )
    .unwrap();
    let left_batch = RecordBatch::try_new(
        left_schema.clone(),
        vec![
            Arc::new(Date32Array::from(vec![18, 18])),
            Arc::new(StringViewArray::from(vec!["AAPL", "AAPL"])),
            Arc::new(Int32Array::from(vec![1, 2])),
        ],
    )
    .unwrap();

    let rt = Arc::new(StorageRuntime::new(1).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let keys = vec![col(1, "sym"), col(2, "venue")];
    let build = AsofBuildSink::new(right_schema, col(0, "d"), keys.clone()).unwrap();
    let index = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            SlotSource::new(SlotId(0)),
            Vec::new(),
            build,
            &[SlotValue::Batches(vec![right_batch])],
            &ctx,
            1,
        ))
        .unwrap();
    let probe = AsofProbeOp::new(
        SlotId(1),
        AsofJoinType::Left,
        AsofMatchOp::GtEq,
        col(0, "d"),
        keys,
        left_schema,
        output_schema,
    )
    .unwrap();
    let out = rt
        .handle()
        .block_on(drive_async(
            SlotSource::new(SlotId(0)),
            vec![PhysicalOperator::AsofProbe(probe)],
            CollectSink,
            &[
                SlotValue::Batches(vec![left_batch]),
                SlotValue::AsofIndex(index),
            ],
            &ctx,
            1,
        ))
        .unwrap();
    let vals = out[0].column(6).as_primitive::<Int64Type>();
    assert_eq!(vals.values(), &[100, 300]);
}

#[test]
fn parallel_worker_pool_probe_matches_single_threaded() {
    let quotes = vec![
        quotes_batch(&[(Some(10), Some("AAPL"), 100), (Some(30), Some("AAPL"), 300)]),
        quotes_batch(&[(Some(20), Some("MSFT"), 200), (Some(40), Some("MSFT"), 400)]),
    ];
    let trades: Vec<RecordBatch> = (0..16)
        .map(|i| {
            let sym = if i % 2 == 0 { "AAPL" } else { "MSFT" };
            trades_batch(&[(Some(i * 5), Some(sym), i)])
        })
        .collect();

    let mut single = run_asof(
        trades.clone(),
        quotes.clone(),
        AsofJoinType::Left,
        AsofMatchOp::GtEq,
        true,
        1,
    );
    let mut parallel = run_asof(
        trades,
        quotes,
        AsofJoinType::Left,
        AsofMatchOp::GtEq,
        true,
        4,
    );
    single.sort();
    parallel.sort();
    assert_eq!(parallel, single);
}

#[test]
fn init_global_rejects_slot_value_and_schema_mismatches_even_when_empty() {
    let left_schema = market_schema("price");
    let right_schema = market_schema("bid");
    let output_schema = asof_join_schema(&left_schema, &right_schema, AsofJoinType::Left);

    // Wrong SlotValue variant.
    let probe = AsofProbeOp::new(
        SlotId(0),
        AsofJoinType::Left,
        AsofMatchOp::GtEq,
        col(0, "ts"),
        Vec::new(),
        left_schema.clone(),
        output_schema.clone(),
    )
    .unwrap();
    let err = probe
        .init_global(&[SlotValue::Batches(Vec::new())])
        .err()
        .expect("expected SlotValue mismatch");
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("AsofIndex")));

    // Build an empty index with Timestamp(ns) + [Utf8View].
    let rt = Arc::new(StorageRuntime::new(1).unwrap());
    let ctx = ExecContext::new(rt.clone());
    let build = AsofBuildSink::new(right_schema, col(0, "ts"), vec![col(1, "symbol")]).unwrap();
    let empty_index = rt
        .handle()
        .block_on(drive_async::<_, PhysicalOperator, _>(
            SlotSource::new(SlotId(0)),
            Vec::new(),
            build,
            &[SlotValue::Batches(Vec::new())],
            &ctx,
            1,
        ))
        .unwrap();

    // Key mismatch on empty index fails at init_global.
    let err = probe
        .init_global(&[SlotValue::AsofIndex(Arc::clone(&empty_index))])
        .err()
        .expect("expected key type mismatch");
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("key types")));

    // Timestamp type mismatch (Date32 vs TimestampNanosecond) fails at init_global.
    let date_schema = Arc::new(Schema::new(vec![
        Field::new("d", DataType::Date32, false),
        Field::new("symbol", DataType::Utf8View, false),
    ]));
    let date_probe = AsofProbeOp::new(
        SlotId(0),
        AsofJoinType::Left,
        AsofMatchOp::GtEq,
        col(0, "d"),
        vec![col(1, "symbol")],
        date_schema,
        output_schema,
    )
    .unwrap();
    let err = date_probe
        .init_global(&[SlotValue::AsofIndex(Arc::clone(&empty_index))])
        .err()
        .expect("expected timestamp type mismatch");
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("timestamp type")));

    // Right schema mismatch against output_schema fails at init_global even when empty.
    let wrong_output = asof_join_schema(
        &left_schema,
        &market_schema("different_col"),
        AsofJoinType::Left,
    );
    let bad_output_probe = AsofProbeOp::new(
        SlotId(0),
        AsofJoinType::Left,
        AsofMatchOp::GtEq,
        col(0, "ts"),
        vec![col(1, "symbol")],
        left_schema,
        wrong_output,
    )
    .unwrap();
    let err = bad_output_probe
        .init_global(&[SlotValue::AsofIndex(empty_index)])
        .err()
        .expect("expected output schema mismatch");
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("output schema")));
}
