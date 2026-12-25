use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use storage::ordered::SplitAlignment;

use crate::helpers::{
    ExpectedRows, MIN, RowOrder, SEC, TestDb, TickRow, make_ticks_batch, ticks_schema,
};

fn overlapping_symbol_batches(schema: &SchemaRef) -> (Vec<RecordBatch>, Vec<RecordBatch>) {
    let symbols: Vec<String> = (0..16).map(|i| format!("S{i:02}")).collect();
    let ts_offsets: [i64; 6] = [
        -2 * MIN - 5 * SEC,
        -MIN,
        -SEC,
        0,
        59 * SEC,
        2 * MIN + 10 * SEC,
    ];

    let mut flushed = Vec::with_capacity(8);
    let mut seq = 0_i64;
    for f in 0..8 {
        let mut rows: Vec<TickRow<'_>> = Vec::new();
        let sym_end = (2 * f + 6).min(symbols.len());
        for sym in &symbols[2 * f..sym_end] {
            for &ts in &ts_offsets {
                seq += 1;
                let all_null_group = sym == "S07" && ts == 0;
                let price = (!all_null_group).then(|| 100 + ((seq * 17) % 97));
                let qty = (!all_null_group).then(|| 1 + (seq % 11));
                rows.push((
                    Some(ts + (f as i64) * 7 * SEC),
                    Some(sym.as_str()),
                    price,
                    qty,
                ));
            }
        }
        if f == 2 {
            rows.push((None, Some("S04"), Some(210), Some(4)));
        }
        if f == 7 {
            rows.push((Some(-2 * MIN + 10 * SEC), None, Some(200), Some(3)));
            rows.push((None, None, None, None));
        }
        flushed.push(make_ticks_batch(schema, &rows));
    }

    let mut live_rows: Vec<TickRow<'_>> = Vec::new();
    for (si, sym) in symbols.iter().enumerate() {
        let ts = if sym == "S07" {
            2 * MIN + 30 * SEC
        } else {
            -SEC + (si as i64) * 5 * SEC
        };
        live_rows.push((Some(ts), Some(sym.as_str()), Some(300 + si as i64), Some(2)));
    }
    live_rows.push((None, Some("S04"), Some(240), Some(7)));
    live_rows.push((Some(2 * MIN + 20 * SEC), None, Some(230), Some(6)));
    live_rows.push((None, None, Some(250), Some(8)));

    (flushed, vec![make_ticks_batch(schema, &live_rows)])
}

fn disjoint_symbol_batches(schema: &SchemaRef) -> Vec<RecordBatch> {
    let symbols: Vec<String> = (0..16).map(|i| format!("S{i:02}")).collect();
    let ts_offsets: [i64; 4] = [-MIN - 5 * SEC, -SEC, 0, MIN + 30 * SEC];
    let mut flushed = Vec::with_capacity(8);
    let mut seq = 0_i64;
    for f in 0..8 {
        let mut rows: Vec<TickRow<'_>> = Vec::new();
        for sym in &symbols[2 * f..2 * f + 2] {
            for &ts in &ts_offsets {
                seq += 1;
                rows.push((
                    Some(ts),
                    Some(sym.as_str()),
                    Some(50 + seq),
                    Some(1 + (seq % 5)),
                ));
            }
        }
        flushed.push(make_ticks_batch(schema, &rows));
    }
    flushed
}

fn overlapping_ts_batches(schema: &SchemaRef) -> (Vec<RecordBatch>, Vec<RecordBatch>) {
    let symbols: [&str; 6] = ["S00", "S01", "S02", "S03", "S04", "S05"];
    let starts: [i64; 8] = [
        -5 * MIN + 17 * SEC,
        -3 * MIN + 41 * SEC,
        -MIN + 59 * SEC,
        MIN + 23 * SEC,
        3 * MIN + 15 * SEC,
        5 * MIN + 37 * SEC,
        7 * MIN + 51 * SEC,
        9 * MIN + 11 * SEC,
    ];
    let offsets: [i64; 5] = [0, 35 * SEC, 95 * SEC, 130 * SEC, 160 * SEC];

    let mut flushed = Vec::with_capacity(8);
    let mut seq = 0_i64;
    for (f, &start) in starts.iter().enumerate() {
        let mut rows: Vec<TickRow<'_>> = Vec::new();
        for &delta in &offsets {
            for &sym in &symbols {
                seq += 1;
                let price = (seq % 19 != 0).then(|| 100 + ((seq * 13) % 89));
                let qty = Some(1 + (seq % 9));
                rows.push((Some(start + delta), Some(sym), price, qty));
            }
        }
        if f == 3 {
            rows.push((Some(start + 10 * SEC), None, Some(220), Some(5)));
        }
        if f == 7 {
            rows.push((None, Some("S02"), Some(260), Some(6)));
            rows.push((None, None, None, None));
        }
        flushed.push(make_ticks_batch(schema, &rows));
    }

    let live_rows: Vec<TickRow<'_>> = vec![
        (Some(-6 * MIN + 5 * SEC), Some("S00"), Some(301), Some(2)),
        (Some(-4 * MIN + 10 * SEC), Some("S01"), Some(302), Some(3)),
        (Some(-2 * MIN + 2 * SEC), Some("S02"), Some(303), Some(4)),
        (Some(5 * SEC), Some("S03"), Some(304), Some(5)),
        (Some(2 * MIN + 4 * SEC), Some("S04"), Some(305), Some(6)),
        (Some(4 * MIN + 8 * SEC), Some("S05"), Some(306), Some(7)),
        (Some(6 * MIN + 12 * SEC), None, Some(307), Some(8)),
        (Some(8 * MIN + 14 * SEC), Some("S00"), Some(308), Some(9)),
        (None, Some("S02"), Some(309), Some(1)),
        (None, None, Some(310), Some(2)),
    ];

    (flushed, vec![make_ticks_batch(schema, &live_rows)])
}

fn multi_block_single_file_batch(schema: &SchemaRef) -> RecordBatch {
    let symbols: Vec<String> = (0..24).map(|i| format!("M{i:02}")).collect();
    let total_rows = 17_000_usize;
    let mut rows: Vec<TickRow<'_>> = Vec::with_capacity(total_rows);
    for i in 0..total_rows {
        let sym = &symbols[i % symbols.len()];
        let ts = ((i as i64 % 360) - 60) * SEC;
        let price = Some(100 + (i as i64 % 53));
        let qty = Some(1 + (i as i64 % 7));
        rows.push((Some(ts), Some(sym.as_str()), price, qty));
    }
    make_ticks_batch(schema, &rows)
}

#[test]
fn streaming_full_key_group_by_matches_unsorted_across_files_live_wal_and_threads() {
    let schema = ticks_schema();
    let (flushed, live) = overlapping_symbol_batches(&schema);

    let db = TestDb::new();
    db.add_table("ticks", schema.clone(), &["symbol", "ts"], flushed, live);
    db.add_table(
        "disjoint_ticks",
        schema.clone(),
        &["symbol", "ts"],
        disjoint_symbol_batches(&schema),
        vec![],
    );
    let single_file = make_ticks_batch(
        &schema,
        &[
            (Some(-61 * SEC), Some("A"), Some(10), Some(2)),
            (Some(-SEC), Some("A"), None, None),
            (Some(0), Some("A"), Some(30), Some(4)),
            (Some(59 * SEC), Some("B"), Some(40), Some(5)),
            (None, Some("B"), Some(50), Some(6)),
            (Some(MIN), None, None, None),
        ],
    );
    db.add_table(
        "single_ticks",
        schema.clone(),
        &["symbol", "ts"],
        vec![single_file.clone()],
        vec![],
    );
    db.add_table(
        "live_only_ticks",
        schema.clone(),
        &["symbol", "ts"],
        vec![],
        vec![
            single_file,
            make_ticks_batch(
                &schema,
                &[
                    (Some(-2 * SEC), Some("A"), Some(15), Some(1)),
                    (Some(MIN + 5 * SEC), Some("C"), Some(70), Some(8)),
                    (None, None, None, None),
                ],
            ),
        ],
    );
    db.add_table(
        "multi_block_ticks",
        schema.clone(),
        &["symbol", "ts"],
        vec![multi_block_single_file_batch(&schema)],
        vec![],
    );
    db.add_table("empty_ticks", schema, &["symbol", "ts"], vec![], vec![]);

    db.assert_full_partitions("ticks", SplitAlignment::Exact);
    db.assert_full_partitions("disjoint_ticks", SplitAlignment::Exact);
    db.assert_partition_counts("multi_block_ticks", SplitAlignment::Exact, 3);

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, \
                COUNT(*), COUNT(price), MIN(price), MAX(price), SUM(qty), AVG(price) \
         FROM ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &["OrderedScan(ticks", "StreamingAggregateSink(full)"],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, COUNT(*), SUM(qty) \
         FROM ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket \
         LIMIT 10 OFFSET 3",
        &[
            "OrderedScan(ticks",
            "StreamingAggregateSink(full)",
            "Limit: skip 3, fetch 10",
        ],
        &["SortSink", "TopNSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, COUNT(*), SUM(qty) \
         FROM ticks \
         GROUP BY symbol, time_bucket('1m', ts)",
        &["OrderedScan(ticks", "StreamingAggregateSink(full)"],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Unordered,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT time_bucket('1m', ts) AS bucket, symbol, SUM(price), COUNT(*) \
         FROM ticks \
         GROUP BY time_bucket('1m', ts), symbol \
         ORDER BY symbol, bucket",
        &["OrderedScan(ticks", "StreamingAggregateSink(full)"],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT time_bucket('1m', ts) AS bucket, symbol, SUM(price) \
         FROM ticks \
         GROUP BY time_bucket('1m', ts), symbol \
         ORDER BY bucket, symbol",
        &[
            "OrderedScan(ticks",
            "StreamingAggregateSink(full)",
            "SortSink",
        ],
        &["HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, SUM(qty) \
         FROM ticks \
         WHERE symbol >= 'S04' AND symbol <= 'S11' \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &[
            "OrderedScan(ticks",
            "filter=[symbol >= 'S04' AND symbol <= 'S11']",
            "StreamingAggregateSink(full)",
        ],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT time_bucket('1m', ts) AS bucket, COUNT(*), SUM(qty) \
         FROM ticks \
         GROUP BY time_bucket('1m', ts) \
         ORDER BY bucket",
        &["Scan(ticks", "HashAggregateSink", "SortSink"],
        &["OrderedScan", "StreamingAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, SUM(price), COUNT(*) \
         FROM disjoint_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &["OrderedScan(disjoint_ticks", "StreamingAggregateSink(full)"],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, \
                COUNT(*), COUNT(price), SUM(price), AVG(price) \
         FROM single_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &["OrderedScan(single_ticks", "StreamingAggregateSink(full)"],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, COUNT(*), SUM(price) \
         FROM live_only_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &[
            "OrderedScan(live_only_ticks",
            "StreamingAggregateSink(full)",
        ],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, COUNT(*), SUM(qty) \
         FROM multi_block_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &[
            "OrderedScan(multi_block_ticks",
            "StreamingAggregateSink(full)",
        ],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, SUM(price), COUNT(*) \
         FROM empty_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &["OrderedScan(empty_ticks", "StreamingAggregateSink(full)"],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::Empty,
    );
}

#[test]
fn streaming_prefix_hash_and_time_bucket_alignment_match_unsorted_across_threads() {
    let schema = ticks_schema();
    let (ts_flushed, ts_live) = overlapping_ts_batches(&schema);
    let (sym_flushed, sym_live) = overlapping_symbol_batches(&schema);

    let db = TestDb::new();
    db.add_table("ts_ticks", schema.clone(), &["ts"], ts_flushed, ts_live);
    db.add_table("sym_ticks", schema, &["symbol"], sym_flushed, sym_live);

    db.assert_full_partitions("ts_ticks", SplitAlignment::TimeBucketNanos(MIN));
    db.assert_full_partitions("ts_ticks", SplitAlignment::TimeBucketNanos(2 * MIN));
    db.assert_full_partitions("sym_ticks", SplitAlignment::Exact);

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, \
                COUNT(*), COUNT(price), MIN(price), MAX(price), SUM(qty) \
         FROM ts_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY bucket",
        &[
            "OrderedScan(ts_ticks",
            "align=60000000000ns",
            "StreamingAggregateSink(prefix=[1])",
        ],
        &["SortSink", "HashAggregateSink"],
        RowOrder::PrefixOrdered(&[1]),
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, COUNT(*), SUM(qty) \
         FROM ts_ticks \
         GROUP BY symbol, time_bucket('1m', ts)",
        &[
            "OrderedScan(ts_ticks",
            "align=60000000000ns",
            "StreamingAggregateSink(prefix=[1])",
        ],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Unordered,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT time_bucket('1m', ts) AS bucket, symbol, SUM(qty), COUNT(*) \
         FROM ts_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY bucket, symbol",
        &[
            "OrderedScan(ts_ticks",
            "align=60000000000ns",
            "StreamingAggregateSink(prefix=[1])",
            "SortSink",
        ],
        &["HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT time_bucket('2m', ts) AS bucket, COUNT(*), COUNT(price), SUM(price) \
         FROM ts_ticks \
         GROUP BY time_bucket('2m', ts) \
         ORDER BY bucket",
        &[
            "OrderedScan(ts_ticks",
            "align=120000000000ns",
            "StreamingAggregateSink(full)",
        ],
        &["SortSink", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, COUNT(*), SUM(qty) \
         FROM sym_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol",
        &[
            "OrderedScan(sym_ticks",
            "StreamingAggregateSink(prefix=[0])",
        ],
        &["align=", "SortSink", "HashAggregateSink"],
        RowOrder::PrefixOrdered(&[0]),
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, COUNT(*), SUM(qty) \
         FROM sym_ticks \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &[
            "OrderedScan(sym_ticks",
            "StreamingAggregateSink(prefix=[0])",
            "SortSink",
        ],
        &["align=", "HashAggregateSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );
}
