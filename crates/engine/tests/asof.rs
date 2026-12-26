//! End-to-end ASOF JOIN SQL tests over `TableStore` (live WAL + flushed Vortex files)
//! on single-worker and multi-worker executors.

use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Int64Array, StringViewArray, TimestampNanosecondArray,
};
use arrow::datatypes::{
    DataType, Field, Int64Type, Schema, SchemaRef, TimeUnit, TimestampNanosecondType,
};
use arrow::record_batch::RecordBatch;
use arrow::util::display::array_value_to_string;

use engine::{Engine, QueryResult};
use storage::compact::CompactionConfig;
use storage::ingest::{SyncPolicy, WriteConfig};
use storage::runtime::StorageRuntime;
use storage::store::TableStore;
use storage::table::TableSpec;

const TS_NS: DataType = DataType::Timestamp(TimeUnit::Nanosecond, None);
const SEC: i64 = 1_000_000_000;
const BASE_TS: i64 = 1_700_000_040 * SEC;

#[derive(Clone, Copy)]
enum MatchOp {
    GtEq,
    Gt,
    LtEq,
    Lt,
}

fn write_config() -> WriteConfig {
    WriteConfig {
        sync: SyncPolicy::EveryBatch,
        flush_rows: NonZeroUsize::new(10_000).unwrap(),
        compaction: CompactionConfig::default(),
    }
}

fn trades_spec() -> TableSpec {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, false),
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("price", DataType::Int64, false),
    ]));
    TableSpec::new(schema, ["symbol", "ts"]).unwrap()
}

fn quotes_spec() -> TableSpec {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, false),
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("bid", DataType::Int64, false),
        Field::new("ask", DataType::Int64, false),
    ]));
    TableSpec::new(schema, ["symbol", "ts"]).unwrap()
}

fn fx_spec() -> TableSpec {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, false),
        Field::new("rate", DataType::Int64, false),
    ]));
    TableSpec::new(schema, ["ts"]).unwrap()
}

fn make_trades_batch(schema: &SchemaRef, rows: &[(i64, &str, i64)]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(TimestampNanosecondArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringViewArray::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

fn make_quotes_batch(schema: &SchemaRef, rows: &[(i64, &str, i64, i64)]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(TimestampNanosecondArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringViewArray::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                rows.iter().map(|r| r.3).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

fn make_fx_batch(schema: &SchemaRef, rows: &[(i64, i64)]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(TimestampNanosecondArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

fn format_rows(result: &QueryResult) -> Vec<String> {
    let mut out = Vec::new();
    for batch in &result.batches {
        assert_eq!(batch.schema(), result.schema);
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = batch
                .columns()
                .iter()
                .map(|col| {
                    if col.is_null(row) {
                        "NULL".to_string()
                    } else {
                        array_value_to_string(col, row).unwrap()
                    }
                })
                .collect();
            out.push(cells.join(" | "));
        }
    }
    out
}

type TradeQuoteRow = (i64, String, i64, Option<i64>, Option<i64>);

/// Brute-force reference for `(ts, symbol, price) ASOF JOIN (ts, symbol, bid, ask)`.
/// `use_symbol` toggles `ON t.symbol = q.symbol`.
fn brute_force_asof(
    trades: &[(i64, &str, i64)],
    quotes: &[(i64, &str, i64, i64)],
    op: MatchOp,
    use_symbol: bool,
) -> Vec<TradeQuoteRow> {
    trades
        .iter()
        .map(|&(t_ts, t_sym, price)| {
            let candidates = quotes.iter().filter(|&&(q_ts, q_sym, _, _)| {
                let sym_ok = !use_symbol || q_sym == t_sym;
                let ts_ok = match op {
                    MatchOp::GtEq => t_ts >= q_ts,
                    MatchOp::Gt => t_ts > q_ts,
                    MatchOp::LtEq => t_ts <= q_ts,
                    MatchOp::Lt => t_ts < q_ts,
                };
                sym_ok && ts_ok
            });
            let matched = match op {
                MatchOp::GtEq | MatchOp::Gt => candidates.max_by_key(|&&(q_ts, _, _, _)| q_ts),
                MatchOp::LtEq | MatchOp::Lt => candidates.min_by_key(|&&(q_ts, _, _, _)| q_ts),
            };
            match matched {
                Some(&(_, _, bid, ask)) => (t_ts, t_sym.to_string(), price, Some(bid), Some(ask)),
                None => (t_ts, t_sym.to_string(), price, None, None),
            }
        })
        .collect()
}

fn collect_trade_quote_rows(result: &QueryResult) -> Vec<TradeQuoteRow> {
    let mut out = Vec::new();
    for batch in &result.batches {
        assert_eq!(batch.schema(), result.schema);
        let ts = batch.column(0).as_primitive::<TimestampNanosecondType>();
        let sym = batch.column(1).as_string_view();
        let price = batch.column(2).as_primitive::<Int64Type>();
        let bid = batch.column(3).as_primitive::<Int64Type>();
        let ask = batch.column(4).as_primitive::<Int64Type>();
        for i in 0..batch.num_rows() {
            out.push((
                ts.value(i),
                sym.value(i).to_string(),
                price.value(i),
                bid.is_valid(i).then(|| bid.value(i)),
                ask.is_valid(i).then(|| ask.value(i)),
            ));
        }
    }
    out.sort();
    out
}

#[test]
fn live_catalog_asof_join_matches_brute_force_across_vortex_wal_and_threads() {
    let dir = tempfile::tempdir().unwrap();
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let catalog =
        Arc::new(TableStore::open(rt.clone(), dir.path().to_path_buf(), write_config()).unwrap());

    let t_spec = trades_spec();
    let t_schema = t_spec.schema().clone();
    let q_spec = quotes_spec();
    let q_schema = q_spec.schema().clone();

    let t_writer = catalog.create_table("trades", t_spec).unwrap();
    let q_writer = catalog.create_table("quotes", q_spec).unwrap();

    // Historical quotes flushed to Vortex files (2 separate files).
    let quotes_hist_1 = vec![
        (BASE_TS + 10 * SEC, "AAPL", 100, 101),
        (BASE_TS + 20 * SEC, "AAPL", 102, 103),
        (BASE_TS + 15 * SEC, "MSFT", 200, 202),
    ];
    let quotes_hist_2 = vec![
        (BASE_TS + 30 * SEC, "AAPL", 104, 105),
        (BASE_TS + 25 * SEC, "MSFT", 204, 206),
    ];
    // Live in-memory (unflushed WAL) quotes.
    let quotes_live = vec![
        (BASE_TS + 40 * SEC, "AAPL", 106, 107),
        (BASE_TS + 35 * SEC, "MSFT", 208, 210),
        (BASE_TS + 50 * SEC, "NVDA", 500, 502),
    ];
    q_writer
        .append(make_quotes_batch(&q_schema, &quotes_hist_1))
        .unwrap();
    q_writer.flush().unwrap();
    q_writer
        .append(make_quotes_batch(&q_schema, &quotes_hist_2))
        .unwrap();
    q_writer.flush().unwrap();
    q_writer
        .append(make_quotes_batch(&q_schema, &quotes_live))
        .unwrap();

    // Historical trades flushed across 2 Vortex files + live in-memory batch.
    let trades_hist_1 = vec![
        (BASE_TS + 5 * SEC, "AAPL", 99),
        (BASE_TS + 10 * SEC, "AAPL", 100),
        (BASE_TS + 22 * SEC, "AAPL", 103),
        (BASE_TS + 18 * SEC, "MSFT", 201),
        (BASE_TS + 20 * SEC, "GOOG", 300),
    ];
    let trades_hist_2 = vec![
        (BASE_TS + 30 * SEC, "AAPL", 105),
        (BASE_TS + 36 * SEC, "MSFT", 209),
    ];
    let trades_live = vec![
        (BASE_TS + 45 * SEC, "AAPL", 107),
        (BASE_TS + 50 * SEC, "NVDA", 501),
        (BASE_TS + 60 * SEC, "NVDA", 505),
    ];
    t_writer
        .append(make_trades_batch(&t_schema, &trades_hist_1))
        .unwrap();
    t_writer.flush().unwrap();
    t_writer
        .append(make_trades_batch(&t_schema, &trades_hist_2))
        .unwrap();
    t_writer.flush().unwrap();
    t_writer
        .append(make_trades_batch(&t_schema, &trades_live))
        .unwrap();

    let all_trades: Vec<_> = trades_hist_1
        .into_iter()
        .chain(trades_hist_2)
        .chain(trades_live)
        .collect();
    let all_quotes: Vec<_> = quotes_hist_1
        .into_iter()
        .chain(quotes_hist_2)
        .chain(quotes_live)
        .collect();

    let engines = [
        Engine::new(rt.clone(), catalog.clone()).with_threads(1),
        Engine::new(rt.clone(), catalog.clone()).with_threads(4),
        Engine::new(rt, catalog).with_threads(4).without_optimizer(),
    ];

    for (op, cond, use_symbol) in [
        (MatchOp::GtEq, "t.ts >= q.ts", true),
        (MatchOp::Gt, "t.ts > q.ts", true),
        (MatchOp::LtEq, "t.ts <= q.ts", true),
        (MatchOp::Lt, "t.ts < q.ts", true),
        (MatchOp::GtEq, "q.ts <= t.ts", true),
        (MatchOp::GtEq, "t.ts >= q.ts", false),
    ] {
        let on_clause = if use_symbol {
            "ON t.symbol = q.symbol"
        } else {
            ""
        };
        let sql = format!(
            "SELECT t.ts, t.symbol, t.price, q.bid, q.ask \
             FROM trades t \
             ASOF JOIN quotes q \
               MATCH_CONDITION ({cond}) \
               {on_clause}"
        );
        let mut expected = brute_force_asof(&all_trades, &all_quotes, op, use_symbol);
        expected.sort();

        let mut expected_schema = None;
        for engine in &engines {
            let res = engine.sql(&sql).unwrap();
            match &expected_schema {
                None => expected_schema = Some(res.schema.clone()),
                Some(schema) => assert_eq!(&res.schema, schema, "schema mismatch for: {sql}"),
            }
            let actual = collect_trade_quote_rows(&res);
            assert_eq!(actual, expected, "mismatch for SQL: {sql}");
        }
    }
}

#[test]
fn chained_three_table_asof_join_with_time_bucket_group_by_and_order_by() {
    let dir = tempfile::tempdir().unwrap();
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let catalog =
        Arc::new(TableStore::open(rt.clone(), dir.path().to_path_buf(), write_config()).unwrap());

    let t_spec = trades_spec();
    let t_schema = t_spec.schema().clone();
    let q_spec = quotes_spec();
    let q_schema = q_spec.schema().clone();
    let f_spec = fx_spec();
    let f_schema = f_spec.schema().clone();

    let t_writer = catalog.create_table("trades", t_spec).unwrap();
    let q_writer = catalog.create_table("quotes", q_spec).unwrap();
    let f_writer = catalog.create_table("fx", f_spec).unwrap();

    // Two 1-minute buckets: bucket 0 at BASE_TS+0..59s, bucket 1 at BASE_TS+60..119s.
    // BASE_TS = 1_700_000_040s is an exact multiple of 60s.
    q_writer
        .append(make_quotes_batch(
            &q_schema,
            &[
                (BASE_TS + 5 * SEC, "AAPL", 100, 102),
                (BASE_TS + 65 * SEC, "AAPL", 110, 112),
                (BASE_TS + 10 * SEC, "MSFT", 200, 204),
            ],
        ))
        .unwrap();
    q_writer.flush().unwrap();

    f_writer
        .append(make_fx_batch(
            &f_schema,
            &[(BASE_TS, 2), (BASE_TS + 60 * SEC, 3)],
        ))
        .unwrap();

    t_writer
        .append(make_trades_batch(
            &t_schema,
            &[
                (BASE_TS + 10 * SEC, "AAPL", 101),
                (BASE_TS + 20 * SEC, "AAPL", 103),
                (BASE_TS + 70 * SEC, "AAPL", 111),
                (BASE_TS + 15 * SEC, "MSFT", 202),
            ],
        ))
        .unwrap();
    t_writer.flush().unwrap();

    let sql = "SELECT t.symbol, \
                      time_bucket(INTERVAL '1 minute', t.ts) AS bucket, \
                      COUNT(*) AS n, \
                      SUM(q.bid * f.rate) AS scaled_bid \
               FROM trades t \
               ASOF JOIN quotes q \
                 MATCH_CONDITION (t.ts >= q.ts) \
                 ON t.symbol = q.symbol \
               ASOF JOIN fx f \
                 MATCH_CONDITION (t.ts >= f.ts) \
               GROUP BY t.symbol, time_bucket(INTERVAL '1 minute', t.ts) \
               ORDER BY symbol, bucket";

    for threads in [1, 4] {
        let engine = Engine::new(rt.clone(), catalog.clone()).with_threads(threads);
        let rows = format_rows(&engine.sql(sql).unwrap());
        assert_eq!(
            rows,
            vec![
                "AAPL | 2023-11-14T22:14:00 | 2 | 400",
                "AAPL | 2023-11-14T22:15:00 | 1 | 330",
                "MSFT | 2023-11-14T22:14:00 | 1 | 400",
            ],
            "threads={threads}"
        );
    }

    // Verify SELECT t.* expands only left-side columns on an ASOF JOIN.
    let engine = Engine::new(rt, catalog).with_threads(2);
    let star = engine
        .sql(
            "SELECT t.*, q.bid \
             FROM trades t \
             ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
             ORDER BY ts",
        )
        .unwrap();
    let names: Vec<&str> = star
        .schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(names, vec!["ts", "symbol", "price", "bid"]);
    assert_eq!(
        format_rows(&star),
        vec![
            "2023-11-14T22:14:10 | AAPL | 101 | 100",
            "2023-11-14T22:14:15 | MSFT | 202 | 200",
            "2023-11-14T22:14:20 | AAPL | 103 | 100",
            "2023-11-14T22:15:10 | AAPL | 111 | 110",
        ]
    );
}
