use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, StringViewArray, TimestampNanosecondArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use storage::ordered::SplitAlignment;

use crate::helpers::{ExpectedRows, MIN, RowOrder, SEC, TS_FILE_STARTS, TS_NS, TestDb};

type TradeRow<'a> = (Option<i64>, Option<&'a str>, i64);
type QuoteRow<'a> = (Option<i64>, Option<&'a str>, i64, i64);
type FxRow = (Option<i64>, i64);
type EventRow = (Option<i64>, i64, i64);
type CompositeRow<'a> = (Option<&'a str>, Option<&'a str>, Option<i64>, i64);
type BatchSplit = (Vec<RecordBatch>, Vec<RecordBatch>);

fn ts_col(vals: impl Iterator<Item = Option<i64>>) -> ArrayRef {
    Arc::new(TimestampNanosecondArray::from(vals.collect::<Vec<_>>()))
}

fn str_col<'a>(vals: impl Iterator<Item = Option<&'a str>>) -> ArrayRef {
    Arc::new(StringViewArray::from(vals.collect::<Vec<_>>()))
}

fn i64_col(vals: impl Iterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from(vals.collect::<Vec<_>>()))
}

fn trades_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, true),
        Field::new("symbol", DataType::Utf8View, true),
        Field::new("price", DataType::Int64, false),
    ]))
}

fn quotes_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, true),
        Field::new("symbol", DataType::Utf8View, true),
        Field::new("bid", DataType::Int64, false),
        Field::new("ask", DataType::Int64, false),
    ]))
}

fn fx_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, true),
        Field::new("rate", DataType::Int64, false),
    ]))
}

fn events_schema(val_name: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, true),
        Field::new("seq", DataType::Int64, false),
        Field::new(val_name, DataType::Int64, false),
    ]))
}

fn composite_schema(leading_col: &str, val_col: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(leading_col, DataType::Utf8View, true),
        Field::new("sym", DataType::Utf8View, true),
        Field::new("ts", TS_NS, true),
        Field::new(val_col, DataType::Int64, false),
    ]))
}

fn make_trades_batch(schema: &SchemaRef, rows: &[TradeRow<'_>]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            ts_col(rows.iter().map(|r| r.0)),
            str_col(rows.iter().map(|r| r.1)),
            i64_col(rows.iter().map(|r| r.2)),
        ],
    )
    .unwrap()
}

fn make_quotes_batch(schema: &SchemaRef, rows: &[QuoteRow<'_>]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            ts_col(rows.iter().map(|r| r.0)),
            str_col(rows.iter().map(|r| r.1)),
            i64_col(rows.iter().map(|r| r.2)),
            i64_col(rows.iter().map(|r| r.3)),
        ],
    )
    .unwrap()
}

fn make_fx_batch(schema: &SchemaRef, rows: &[FxRow]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            ts_col(rows.iter().map(|r| r.0)),
            i64_col(rows.iter().map(|r| r.1)),
        ],
    )
    .unwrap()
}

fn make_events_batch(schema: &SchemaRef, rows: &[EventRow]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            ts_col(rows.iter().map(|r| r.0)),
            i64_col(rows.iter().map(|r| r.1)),
            i64_col(rows.iter().map(|r| r.2)),
        ],
    )
    .unwrap()
}

fn make_composite_batch(schema: &SchemaRef, rows: &[CompositeRow<'_>]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            str_col(rows.iter().map(|r| r.0)),
            str_col(rows.iter().map(|r| r.1)),
            ts_col(rows.iter().map(|r| r.2)),
            i64_col(rows.iter().map(|r| r.3)),
        ],
    )
    .unwrap()
}

fn dup_market_batches(t_schema: &SchemaRef, q_schema: &SchemaRef) -> (RecordBatch, RecordBatch) {
    let dup_t = make_trades_batch(
        t_schema,
        &[
            (Some(10 * SEC), Some("AAPL"), 100),
            (Some(15 * SEC), Some("AAPL"), 101),
            (Some(20 * SEC), Some("AAPL"), 102),
            (Some(25 * SEC), Some("AAPL"), 103),
        ],
    );
    let dup_q = make_quotes_batch(
        q_schema,
        &[
            (Some(10 * SEC), Some("AAPL"), 10, 11),
            (Some(10 * SEC), Some("AAPL"), 20, 21),
            (Some(10 * SEC), Some("AAPL"), 30, 31),
            (Some(20 * SEC), Some("AAPL"), 40, 41),
            (Some(20 * SEC), Some("AAPL"), 50, 51),
        ],
    );
    (dup_t, dup_q)
}

fn overlapping_market_batches(
    t_schema: &SchemaRef,
    q_schema: &SchemaRef,
) -> (BatchSplit, BatchSplit) {
    let symbols: Vec<String> = (0..16).map(|i| format!("S{i:02}")).collect();
    let mut t_flushed = Vec::with_capacity(8);
    let mut q_flushed = Vec::with_capacity(8);
    let mut seq = 0_i64;

    for f in 0..8 {
        let mut t_rows: Vec<TradeRow<'_>> = Vec::new();
        let mut q_rows: Vec<QuoteRow<'_>> = Vec::new();
        let sym_end = (2 * f + 6).min(symbols.len());

        for (si, sym) in symbols.iter().enumerate().take(sym_end).skip(2 * f) {
            let base = -2 * MIN + (f as i64) * 37 * SEC;
            for step in 0..4_i64 {
                seq += 1;
                let t_ts = base + step * 25 * SEC;
                let price = 100 + ((seq * 19 + si as i64) % 83);
                t_rows.push((Some(t_ts), Some(sym.as_str()), price));
                if step == 1 {
                    t_rows.push((Some(t_ts), Some(sym.as_str()), price + 1));
                }

                let q_ts = base + step * 25 * SEC - (step % 2) * 5 * SEC;
                let bid = 95 + ((si as i64 * 7 + step * 3) % 41);
                q_rows.push((Some(q_ts), Some(sym.as_str()), bid, bid + 2));
                if step == 2 {
                    q_rows.push((Some(q_ts), Some(sym.as_str()), bid + 10, bid + 12));
                }
            }
        }

        if f == 1 {
            t_rows.push((Some(-MIN), Some("ONLY_L"), 500));
            q_rows.push((Some(-MIN), Some("ONLY_R"), 400, 402));
        }
        if f == 3 {
            t_rows.push((None, Some("S06"), 501));
            q_rows.push((None, Some("S06"), 401, 403));
        }
        if f == 7 {
            t_rows.push((Some(MIN), None, 502));
            t_rows.push((None, None, 503));
            q_rows.push((Some(MIN), None, 402, 404));
            q_rows.push((None, None, 403, 405));
        }

        t_flushed.push(make_trades_batch(t_schema, &t_rows));
        q_flushed.push(make_quotes_batch(q_schema, &q_rows));
    }

    let mut t_live: Vec<TradeRow<'_>> = Vec::new();
    let mut q_live: Vec<QuoteRow<'_>> = Vec::new();
    for (si, sym) in symbols.iter().enumerate() {
        let ts = if si % 2 == 0 {
            -90 * SEC + (si as i64) * 13 * SEC
        } else {
            4 * MIN + (si as i64) * 4 * SEC
        };
        t_live.push((Some(ts), Some(sym.as_str()), 300 + si as i64));
        q_live.push((
            Some(ts - 2 * SEC),
            Some(sym.as_str()),
            290 + si as i64,
            292 + si as i64,
        ));
    }
    t_live.push((Some(5 * MIN), Some("ONLY_L"), 504));
    t_live.push((None, Some("S04"), 505));
    q_live.push((Some(5 * MIN), Some("ONLY_R"), 404, 406));
    q_live.push((None, None, 405, 407));

    (
        (t_flushed, vec![make_trades_batch(t_schema, &t_live)]),
        (q_flushed, vec![make_quotes_batch(q_schema, &q_live)]),
    )
}

fn ts_ordered_trade_quote_batches(
    t_schema: &SchemaRef,
    q_schema: &SchemaRef,
) -> (BatchSplit, BatchSplit) {
    let symbols = ["S00", "S01", "S02", "S03", "S04", "S05"];
    let offsets: [i64; 4] = [0, 45 * SEC, 105 * SEC, 155 * SEC];

    let mut t_flushed = Vec::with_capacity(8);
    let mut q_flushed = Vec::with_capacity(8);
    let mut seq = 0_i64;

    for (f, &start) in TS_FILE_STARTS.iter().enumerate() {
        let mut t_rows: Vec<TradeRow<'_>> = Vec::new();
        let mut q_rows: Vec<QuoteRow<'_>> = Vec::new();

        for (di, &delta) in offsets.iter().enumerate() {
            let ts = start + delta;
            for (si, &sym) in symbols.iter().enumerate() {
                seq += 1;
                t_rows.push((Some(ts), Some(sym), 100 + (seq % 71)));
                if si < 5 {
                    let q_ts = ts - ((di as i64) % 2) * 4 * SEC;
                    let bid = 90 + ((si as i64) * 5 + di as i64);
                    q_rows.push((Some(q_ts), Some(sym), bid, bid + 1));
                    if di == 2 {
                        q_rows.push((Some(q_ts), Some(sym), bid + 10, bid + 11));
                    }
                }
            }
        }
        if f == 2 {
            t_rows.push((Some(start + 10 * SEC), Some("UNMATCHED"), 777));
            t_rows.push((None, Some("S01"), 778));
            q_rows.push((None, Some("S01"), 700, 701));
        }
        if f == 7 {
            t_rows.push((Some(start + 20 * SEC), None, 779));
            q_rows.push((Some(start + 20 * SEC), None, 702, 703));
        }

        t_flushed.push(make_trades_batch(t_schema, &t_rows));
        q_flushed.push(make_quotes_batch(q_schema, &q_rows));
    }

    let t_live = make_trades_batch(
        t_schema,
        &[
            (Some(-6 * MIN + 5 * SEC), Some("S00"), 801),
            (Some(-2 * MIN + 2 * SEC), Some("S02"), 802),
            (Some(5 * SEC), Some("S03"), 803),
            (Some(4 * MIN + 8 * SEC), Some("S04"), 804),
            (Some(6 * MIN + 12 * SEC), None, 805),
            (None, Some("S00"), 806),
        ],
    );
    let q_live = make_quotes_batch(
        q_schema,
        &[
            (Some(-6 * MIN + 3 * SEC), Some("S00"), 790, 791),
            (Some(-2 * MIN + SEC), Some("S02"), 792, 793),
            (Some(2 * SEC), Some("S03"), 794, 795),
            (Some(4 * MIN + 5 * SEC), Some("S04"), 796, 797),
            (None, None, 798, 799),
        ],
    );

    ((t_flushed, vec![t_live]), (q_flushed, vec![q_live]))
}

fn fx_batches(f_schema: &SchemaRef) -> BatchSplit {
    let offsets: [i64; 4] = [0, 45 * SEC, 105 * SEC, 155 * SEC];
    let mut flushed = Vec::with_capacity(8);

    for (f, &start) in TS_FILE_STARTS.iter().enumerate() {
        let mut rows: Vec<FxRow> = Vec::new();
        for (di, &delta) in offsets.iter().enumerate() {
            let ts = start + delta - 3 * SEC;
            let rate = 1000 + (f as i64) * 10 + di as i64;
            rows.push((Some(ts), rate));
            if di == 2 {
                rows.push((Some(ts), rate + 100));
            }
        }
        if f == 7 {
            rows.push((None, 9999));
        }
        flushed.push(make_fx_batch(f_schema, &rows));
    }

    let live = make_fx_batch(
        f_schema,
        &[
            (Some(-6 * MIN), 900),
            (Some(0), 1050),
            (Some(4 * MIN), 1150),
        ],
    );

    (flushed, vec![live])
}

fn aligned_event_batches(
    lhs_schema: &SchemaRef,
    rhs_schema: &SchemaRef,
) -> (BatchSplit, BatchSplit) {
    let mut lhs_flushed = Vec::with_capacity(8);
    let mut rhs_flushed = Vec::with_capacity(8);

    for (f, &start) in TS_FILE_STARTS.iter().enumerate() {
        let mut l_rows = Vec::new();
        let mut r_rows = Vec::new();
        for step in 0..4_i64 {
            let ts = start + step * 45 * SEC;
            if step == 1 {
                l_rows.push((Some(ts), 2, 77 + step));
            }
            for seq in [10_i64, 20, 30] {
                l_rows.push((Some(ts), seq + (f as i64 % 3), 100 + seq + step));
            }
            for seq in [5_i64, 15, 25] {
                r_rows.push((Some(ts), seq, 50 + seq + step));
            }
        }
        if f == 7 {
            l_rows.push((None, 10, 999));
            r_rows.push((None, 5, 888));
        }
        lhs_flushed.push(make_events_batch(lhs_schema, &l_rows));
        rhs_flushed.push(make_events_batch(rhs_schema, &r_rows));
    }

    let lhs_live = make_events_batch(
        lhs_schema,
        &[
            (Some(-6 * MIN + 5 * SEC), 12, 201),
            (Some(-2 * MIN + 2 * SEC), 22, 202),
            (Some(2 * MIN + 4 * SEC), 32, 203),
            (Some(4 * MIN + 9 * SEC), 1, 205),
            (None, 20, 204),
        ],
    );
    let rhs_live = make_events_batch(
        rhs_schema,
        &[
            (Some(-6 * MIN + 5 * SEC), 10, 101),
            (Some(-2 * MIN + 2 * SEC), 20, 102),
            (Some(2 * MIN + 4 * SEC), 30, 103),
        ],
    );

    ((lhs_flushed, vec![lhs_live]), (rhs_flushed, vec![rhs_live]))
}

fn composite_key_batches(
    lhs_schema: &SchemaRef,
    rhs_schema: &SchemaRef,
) -> (BatchSplit, BatchSplit) {
    let venues: Vec<String> = (0..8).map(|i| format!("V{i:02}")).collect();
    let syms = ["AA", "BB", "CC"];
    let mut l_flushed = Vec::with_capacity(8);
    let mut r_flushed = Vec::with_capacity(8);

    for (f, venue) in venues.iter().enumerate() {
        let mut l_rows: Vec<CompositeRow<'_>> = Vec::new();
        let mut r_rows: Vec<CompositeRow<'_>> = Vec::new();
        for (si, &sym) in syms.iter().enumerate() {
            let ts = (f as i64 - 2) * MIN + (si as i64) * 15 * SEC;
            l_rows.push((
                Some(venue.as_str()),
                Some(sym),
                Some(ts),
                100 + f as i64 * 10 + si as i64,
            ));
            r_rows.push((
                Some(venue.as_str()),
                Some(sym),
                Some(ts - 3 * SEC),
                50 + f as i64 * 10 + si as i64,
            ));
        }
        l_flushed.push(make_composite_batch(lhs_schema, &l_rows));
        r_flushed.push(make_composite_batch(rhs_schema, &r_rows));
    }

    let l_live = make_composite_batch(
        lhs_schema,
        &[
            (Some("V02"), Some("AA"), Some(5 * MIN), 901),
            (Some("V05"), Some("ZZ"), Some(5 * MIN), 902),
            (None, Some("AA"), Some(5 * MIN), 903),
        ],
    );
    let r_live = make_composite_batch(
        rhs_schema,
        &[(Some("V02"), Some("AA"), Some(5 * MIN - SEC), 801)],
    );

    ((l_flushed, vec![l_live]), (r_flushed, vec![r_live]))
}

#[test]
fn streaming_asof_key_and_time_matches_unsorted_across_ops_ties_nulls_and_threads() {
    let t_schema = trades_schema();
    let q_schema = quotes_schema();
    let ((t_flushed, t_live), (q_flushed, q_live)) =
        overlapping_market_batches(&t_schema, &q_schema);
    let (dup_t, dup_q) = dup_market_batches(&t_schema, &q_schema);

    let db = TestDb::new();
    db.add_table(
        "trades",
        t_schema.clone(),
        &["symbol", "ts"],
        t_flushed,
        t_live,
    );
    db.add_table(
        "quotes",
        q_schema.clone(),
        &["symbol", "ts"],
        q_flushed,
        q_live,
    );
    db.add_table(
        "empty_trades",
        t_schema.clone(),
        &["symbol", "ts"],
        vec![],
        vec![],
    );
    db.add_table(
        "empty_quotes",
        q_schema.clone(),
        &["symbol", "ts"],
        vec![],
        vec![],
    );
    db.add_table(
        "dup_trades",
        t_schema,
        &["symbol", "ts"],
        vec![dup_t],
        vec![],
    );
    db.add_table(
        "dup_quotes",
        q_schema,
        &["symbol", "ts"],
        vec![dup_q],
        vec![],
    );

    let l_comp = composite_schema("venue", "lval");
    let r_comp = composite_schema("mkt", "rval");
    let ((lc_flushed, lc_live), (rc_flushed, rc_live)) = composite_key_batches(&l_comp, &r_comp);
    db.add_table(
        "lhs_comp",
        l_comp,
        &["venue", "sym", "ts"],
        lc_flushed,
        lc_live,
    );
    db.add_table(
        "rhs_comp",
        r_comp,
        &["mkt", "sym", "ts"],
        rc_flushed,
        rc_live,
    );

    db.assert_full_partitions(&["trades", "quotes"], SplitAlignment::Exact);
    db.assert_full_partitions(&["lhs_comp", "rhs_comp"], SplitAlignment::Exact);

    for cond in [
        "t.ts >= q.ts",
        "t.ts > q.ts",
        "t.ts <= q.ts",
        "t.ts < q.ts",
        "q.ts <= t.ts",
    ] {
        let sql = format!(
            "SELECT t.ts, t.symbol, t.price, q.bid, q.ask \
             FROM trades t \
             ASOF JOIN quotes q MATCH_CONDITION ({cond}) ON t.symbol = q.symbol"
        );
        db.assert_matches_unsorted(
            &sql,
            &["StreamingAsof(key_and_time,"],
            &["AsofBuildSink", "SortSink"],
            RowOrder::PrefixOrdered(&[1, 0]),
            ExpectedRows::NonEmpty,
        );
    }

    db.assert_matches_unsorted(
        "SELECT t.symbol, t.ts, t.price, q.bid \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         WHERE t.symbol >= 'S04' AND t.symbol <= 'S11' AND q.bid IS NOT NULL \
         ORDER BY symbol, ts",
        &["StreamingAsof(key_and_time,"],
        &["AsofBuildSink", "SortSink"],
        RowOrder::PrefixOrdered(&[0, 1]),
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT t.symbol, t.ts, q.bid \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         ORDER BY symbol, ts \
         LIMIT 12 OFFSET 4",
        &["StreamingAsof(key_and_time,", "Limit: skip 4, fetch 12"],
        &["AsofBuildSink", "SortSink", "TopNSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT l.venue, l.sym, l.ts, l.lval, r.rval \
         FROM lhs_comp l \
         ASOF JOIN rhs_comp r MATCH_CONDITION (l.ts >= r.ts) ON l.sym = r.sym AND l.venue = r.mkt \
         ORDER BY venue, sym, ts",
        &[
            "StreamingAsof(key_and_time,",
            "keys=[(#0 venue, #0 mkt), (#1 sym, #1 sym)]",
        ],
        &["AsofBuildSink", "SortSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    for cond in ["t.ts >= q.ts", "t.ts > q.ts", "t.ts <= q.ts", "t.ts < q.ts"] {
        let sql = format!(
            "SELECT t.symbol, t.ts, t.price, q.bid, q.ask \
             FROM dup_trades t \
             ASOF JOIN dup_quotes q MATCH_CONDITION ({cond}) ON t.symbol = q.symbol \
             ORDER BY symbol, ts"
        );
        db.assert_matches_unsorted(
            &sql,
            &["StreamingAsof(key_and_time,"],
            &["AsofBuildSink", "SortSink"],
            RowOrder::Exact,
            ExpectedRows::NonEmpty,
        );
    }

    db.assert_matches_unsorted(
        "SELECT t.symbol, t.ts, t.price, q.bid \
         FROM empty_trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol",
        &["StreamingAsof(key_and_time,"],
        &["AsofBuildSink"],
        RowOrder::Exact,
        ExpectedRows::Empty,
    );

    db.assert_matches_unsorted(
        "SELECT t.symbol, t.ts, t.price, q.bid \
         FROM trades t \
         ASOF JOIN empty_quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol",
        &["StreamingAsof(key_and_time,"],
        &["AsofBuildSink"],
        RowOrder::PrefixOrdered(&[0, 1]),
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT t.symbol, t.ts, t.price, q.bid \
         FROM empty_trades t \
         ASOF JOIN empty_quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol",
        &["StreamingAsof(key_and_time,"],
        &["AsofBuildSink"],
        RowOrder::Exact,
        ExpectedRows::Empty,
    );
}

#[test]
fn streaming_asof_time_only_and_keyless_match_unsorted_across_threads() {
    let t_schema = trades_schema();
    let q_schema = quotes_schema();
    let f_schema = fx_schema();
    let ((t_flushed, t_live), (q_flushed, q_live)) =
        ts_ordered_trade_quote_batches(&t_schema, &q_schema);
    let (fx_flushed, fx_live) = fx_batches(&f_schema);
    let (dup_t, dup_q) = dup_market_batches(&t_schema, &q_schema);
    let dup_fx = make_fx_batch(
        &f_schema,
        &[
            (Some(10 * SEC), 1001),
            (Some(10 * SEC), 1002),
            (Some(20 * SEC), 2001),
            (Some(20 * SEC), 2002),
        ],
    );

    let db = TestDb::new();
    db.add_table("ts_trades", t_schema.clone(), &["ts"], t_flushed, t_live);
    db.add_table("ts_quotes", q_schema.clone(), &["ts"], q_flushed, q_live);
    db.add_table("fx", f_schema.clone(), &["ts"], fx_flushed, fx_live);
    db.add_table("dup_ts_trades", t_schema, &["ts"], vec![dup_t], vec![]);
    db.add_table("dup_ts_quotes", q_schema, &["ts"], vec![dup_q], vec![]);
    db.add_table("dup_fx", f_schema, &["ts"], vec![dup_fx], vec![]);

    for cond in ["t.ts >= q.ts", "t.ts > q.ts"] {
        let sql = format!(
            "SELECT t.ts, t.symbol, t.price, q.bid \
             FROM ts_trades t \
             ASOF JOIN ts_quotes q MATCH_CONDITION ({cond}) ON t.symbol = q.symbol"
        );
        db.assert_matches_unsorted(
            &sql,
            &["StreamingAsof(time_only,"],
            &["AsofBuildSink", "SortSink"],
            RowOrder::PrefixOrdered(&[0]),
            ExpectedRows::NonEmpty,
        );

        let dup_sql = format!(
            "SELECT t.ts, t.symbol, t.price, q.bid \
             FROM dup_ts_trades t \
             ASOF JOIN dup_ts_quotes q MATCH_CONDITION ({cond}) ON t.symbol = q.symbol \
             ORDER BY ts"
        );
        db.assert_matches_unsorted(
            &dup_sql,
            &["StreamingAsof(time_only,"],
            &["AsofBuildSink", "SortSink"],
            RowOrder::Exact,
            ExpectedRows::NonEmpty,
        );
    }

    db.assert_matches_unsorted(
        "SELECT t.symbol, time_bucket('1m', t.ts) AS bucket, COUNT(*), SUM(q.bid) \
         FROM ts_trades t \
         ASOF JOIN ts_quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         GROUP BY t.symbol, time_bucket('1m', t.ts) \
         ORDER BY bucket",
        &[
            "StreamingAsof(time_only,",
            "StreamingAggregateSink(prefix=[1])",
        ],
        &["AsofBuildSink", "HashAggregateSink", "SortSink"],
        RowOrder::PrefixOrdered(&[1]),
        ExpectedRows::NonEmpty,
    );

    for cond in ["t.ts <= q.ts", "t.ts < q.ts"] {
        let sql = format!(
            "SELECT t.ts, t.symbol, t.price, q.bid \
             FROM ts_trades t \
             ASOF JOIN ts_quotes q MATCH_CONDITION ({cond}) ON t.symbol = q.symbol"
        );
        db.assert_matches_unsorted(
            &sql,
            &["AsofBuildSink", "AsofProbe"],
            &["StreamingAsof"],
            RowOrder::Unordered,
            ExpectedRows::NonEmpty,
        );
    }

    for cond in ["t.ts >= f.ts", "t.ts > f.ts", "t.ts <= f.ts", "t.ts < f.ts"] {
        let sql = format!(
            "SELECT t.ts, t.symbol, t.price, f.rate \
             FROM ts_trades t \
             ASOF JOIN fx f MATCH_CONDITION ({cond})"
        );
        db.assert_matches_unsorted(
            &sql,
            &["StreamingAsof(key_and_time,", "keys=[]"],
            &["AsofBuildSink", "SortSink"],
            RowOrder::PrefixOrdered(&[0]),
            ExpectedRows::NonEmpty,
        );

        let dup_sql = format!(
            "SELECT t.ts, t.symbol, t.price, f.rate \
             FROM dup_ts_trades t \
             ASOF JOIN dup_fx f MATCH_CONDITION ({cond}) \
             ORDER BY ts"
        );
        db.assert_matches_unsorted(
            &dup_sql,
            &["StreamingAsof(key_and_time,", "keys=[]"],
            &["AsofBuildSink", "SortSink"],
            RowOrder::Exact,
            ExpectedRows::NonEmpty,
        );
    }
}

#[test]
fn combined_asof_group_by_chained_asof_and_aligned_asof_match_unsorted_across_threads() {
    let t_schema = trades_schema();
    let q_schema = quotes_schema();
    let f_schema = fx_schema();
    let lhs_schema = events_schema("val");
    let rhs_schema = events_schema("rval");

    let ((t_flushed, t_live), (q_flushed, q_live)) =
        overlapping_market_batches(&t_schema, &q_schema);
    let (fx_flushed, fx_live) = fx_batches(&f_schema);
    let ((lhs_flushed, lhs_live), (rhs_flushed, rhs_live)) =
        aligned_event_batches(&lhs_schema, &rhs_schema);

    let db = TestDb::new();
    db.add_table("trades", t_schema, &["symbol", "ts"], t_flushed, t_live);
    db.add_table(
        "quotes",
        q_schema.clone(),
        &["symbol", "ts"],
        q_flushed.clone(),
        q_live.clone(),
    );
    db.add_table("unsorted_quotes", q_schema, &[], q_flushed, q_live);
    db.add_table("fx", f_schema, &["ts"], fx_flushed, fx_live);
    db.add_table(
        "lhs_events",
        lhs_schema,
        &["ts", "seq"],
        lhs_flushed,
        lhs_live,
    );
    db.add_table(
        "rhs_events",
        rhs_schema,
        &["ts", "seq"],
        rhs_flushed,
        rhs_live,
    );

    db.assert_full_partitions(&["trades"], SplitAlignment::Exact);
    db.assert_full_partitions(&["trades", "quotes"], SplitAlignment::Exact);
    db.assert_full_partitions(
        &["lhs_events", "rhs_events"],
        SplitAlignment::TimeBucketNanos(2 * MIN),
    );

    db.assert_matches_unsorted(
        "SELECT t.symbol, time_bucket('1m', t.ts) AS bucket, \
                COUNT(*), COUNT(q.bid), MIN(t.price), MAX(t.price), AVG(t.price - q.bid) \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         GROUP BY t.symbol, time_bucket('1m', t.ts) \
         ORDER BY symbol, bucket",
        &[
            "StreamingAsof(key_and_time,",
            "StreamingAggregateSink(full)",
        ],
        &["AsofBuildSink", "HashAggregateSink", "SortSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT t.symbol, time_bucket('1m', t.ts) AS bucket, \
                COUNT(*), SUM(t.price), SUM(q.bid), SUM(f.rate) \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         ASOF JOIN fx f MATCH_CONDITION (t.ts >= f.ts) \
         GROUP BY t.symbol, time_bucket('1m', t.ts) \
         ORDER BY symbol, bucket",
        &[
            "AsofBuildSink",
            "StreamingAsof(key_and_time,",
            "AsofProbe",
            "StreamingAggregateSink(full)",
        ],
        &["HashAggregateSink", "SortSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT t.symbol, time_bucket('1m', t.ts) AS bucket, \
                COUNT(*), AVG(t.price - q.bid) \
         FROM trades t \
         ASOF JOIN unsorted_quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         GROUP BY t.symbol, time_bucket('1m', t.ts) \
         ORDER BY symbol, bucket",
        &[
            "AsofBuildSink",
            "OrderedScan(trades",
            "AsofProbe",
            "StreamingAggregateSink(full)",
        ],
        &["StreamingAsof", "HashAggregateSink", "SortSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT time_bucket('2m', l.ts) AS bucket, \
                COUNT(*), SUM(l.val), SUM(r.rval) \
         FROM lhs_events l \
         ASOF JOIN rhs_events r MATCH_CONDITION (l.seq >= r.seq) ON l.ts = r.ts \
         GROUP BY time_bucket('2m', l.ts) \
         ORDER BY bucket",
        &[
            "StreamingAsof(key_and_time,",
            "align=120000000000ns",
            "StreamingAggregateSink(full)",
        ],
        &["AsofBuildSink", "HashAggregateSink", "SortSink"],
        RowOrder::Exact,
        ExpectedRows::NonEmpty,
    );

    db.assert_matches_unsorted(
        "SELECT l.val, time_bucket('2m', l.ts) AS bucket, \
                COUNT(*), SUM(r.rval) \
         FROM lhs_events l \
         ASOF JOIN rhs_events r MATCH_CONDITION (l.seq >= r.seq) ON l.ts = r.ts \
         GROUP BY l.val, time_bucket('2m', l.ts) \
         ORDER BY bucket",
        &[
            "StreamingAsof(key_and_time,",
            "align=120000000000ns",
            "StreamingAggregateSink(prefix=[1])",
        ],
        &["AsofBuildSink", "HashAggregateSink", "SortSink"],
        RowOrder::PrefixOrdered(&[1]),
        ExpectedRows::NonEmpty,
    );
}
