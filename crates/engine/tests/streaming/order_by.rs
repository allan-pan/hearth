use storage::ordered::SplitAlignment;

use crate::helpers::{
    ExpectedRows, MIN, RowOrder, SEC, TestDb, TickRow, make_ticks_batch, ticks_schema,
};

#[test]
fn eliminated_sort_and_top_n_match_unsorted_across_threads() {
    let schema = ticks_schema();
    let symbols: Vec<String> = (0..16).map(|i| format!("S{i:02}")).collect();
    let mut flushed = Vec::with_capacity(8);
    let mut seq = 0_i64;
    for f in 0..8 {
        let mut rows: Vec<TickRow<'_>> = Vec::new();
        let sym_end = (2 * f + 6).min(symbols.len());
        for (si, sym) in symbols.iter().enumerate().take(sym_end).skip(2 * f) {
            seq += 1;
            let ts = (f as i64 - 2) * MIN + (si as i64) * 3 * SEC;
            rows.push((
                Some(ts),
                Some(sym.as_str()),
                Some(1000 + seq),
                Some(1 + (seq % 5)),
            ));
        }
        if f == 0 {
            rows.push((None, Some("S00"), Some(9001), Some(1)));
        }
        if f == 3 {
            rows.push((None, Some("S06"), Some(9002), Some(2)));
        }
        if f == 6 {
            rows.push((Some(-MIN), None, Some(9003), Some(3)));
        }
        if f == 7 {
            rows.push((Some(MIN), None, Some(9004), Some(4)));
        }
        flushed.push(make_ticks_batch(&schema, &rows));
    }

    let mut live_rows: Vec<TickRow<'_>> = symbols
        .iter()
        .enumerate()
        .map(|(si, sym)| {
            (
                Some(7 * MIN + (si as i64) * 3 * SEC),
                Some(sym.as_str()),
                Some(2000 + si as i64),
                Some(1 + (si as i64 % 4)),
            )
        })
        .collect();
    live_rows.push((None, Some("S12"), Some(9005), Some(5)));
    live_rows.push((None, None, Some(9006), Some(6)));

    let db = TestDb::new();
    db.add_table(
        "ticks",
        schema.clone(),
        &["symbol", "ts"],
        flushed,
        vec![make_ticks_batch(&schema, &live_rows)],
    );
    db.add_table(
        "live_ticks",
        schema.clone(),
        &["symbol", "ts"],
        vec![],
        vec![
            make_ticks_batch(
                &schema,
                &[
                    (Some(MIN), Some("B"), Some(20), Some(2)),
                    (Some(-SEC), Some("A"), Some(10), Some(1)),
                    (None, Some("A"), Some(11), Some(1)),
                ],
            ),
            make_ticks_batch(
                &schema,
                &[
                    (Some(0), Some("A"), Some(12), Some(1)),
                    (Some(2 * MIN), None, Some(30), Some(3)),
                ],
            ),
        ],
    );
    db.assert_full_partitions(&["ticks"], SplitAlignment::Exact);

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks ORDER BY symbol, ts",
        &["OrderedScan(ticks"],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, time_bucket('1m', ts) AS bucket FROM ticks ORDER BY symbol, bucket",
        &["OrderedScan(ticks"],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks ORDER BY symbol, ts LIMIT 10",
        &["OrderedScan(ticks", "Limit: skip 0, fetch 10"],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks ORDER BY symbol, ts LIMIT 15 OFFSET 7",
        &["OrderedScan(ticks", "Limit: skip 7, fetch 15"],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks ORDER BY symbol, ts OFFSET 25",
        &["OrderedScan(ticks", "Limit: skip 25, fetch all"],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks ORDER BY symbol, ts OFFSET 500",
        &["OrderedScan(ticks", "Limit: skip 500, fetch all"],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::Empty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks ORDER BY symbol, ts LIMIT 0",
        &["Empty"],
        &["SortSink", "TopNSink", "OrderedScan"],
        RowOrder::Exact,
        ExpectedRows::Empty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks WHERE symbol = 'S05' ORDER BY symbol, ts LIMIT 2 OFFSET 1",
        &[
            "OrderedScan(ticks",
            "filter=[symbol = 'S05']",
            "Limit: skip 1, fetch 2",
        ],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks WHERE price > 1020 ORDER BY symbol, ts LIMIT 10",
        &[
            "OrderedScan(ticks",
            "filter=[price > 1020]",
            "Limit: skip 0, fetch 10",
        ],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM live_ticks ORDER BY symbol, ts LIMIT 3 OFFSET 1",
        &["OrderedScan(live_ticks", "Limit: skip 1, fetch 3"],
        &["SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT symbol, ts, price FROM ticks ORDER BY symbol DESC, ts DESC LIMIT 10",
        &["Scan(ticks", "TopNSink"],
        &["OrderedScan"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );
}
