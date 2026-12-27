use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use arrow::array::{Array, ArrayRef, Int64Array, StringViewArray, TimestampNanosecondArray};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;

use engine::{Engine, QueryResult};
use storage::compact::CompactionConfig;
use storage::ingest::{SyncPolicy, WriteConfig};
use storage::runtime::StorageRuntime;
use storage::store::TableStore;
use storage::table::TableSpec;

const BASE_TS: i64 = 1_700_000_040_000_000_000;
const SYMBOLS: [&str; 4] = ["AAPL", "MSFT", "GOOG", "NVDA"];

const ROLLUP_SQL: &str = "SELECT symbol, time_bucket(INTERVAL '1 minute', ts) AS bucket, \
    MIN(price), MAX(price), SUM(qty) \
    FROM ticks GROUP BY symbol, time_bucket(INTERVAL '1 minute', ts)";

fn write_config(sync: SyncPolicy, flush_rows: usize) -> WriteConfig {
    WriteConfig {
        sync,
        flush_rows: NonZeroUsize::new(flush_rows).unwrap(),
        compaction: CompactionConfig::default(),
    }
}

fn tick_spec() -> TableSpec {
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("price", DataType::Int64, false),
        Field::new("qty", DataType::Int64, false),
    ]));
    TableSpec::new(schema, ["symbol", "ts"]).unwrap()
}

fn make_tick_batch(schema: &SchemaRef, start_id: i64, count: usize) -> RecordBatch {
    let symbols: Vec<&str> = (0..count)
        .map(|i| SYMBOLS[(start_id as usize + i) % SYMBOLS.len()])
        .collect();
    let ts: Vec<i64> = (0..count)
        .map(|i| {
            let id = start_id + i as i64;
            let minute = (id / 4) % 10;
            BASE_TS + minute * 60_000_000_000 + (id % 60) * 1_000_000_000
        })
        .collect();
    let prices: Vec<i64> = (0..count)
        .map(|i| 100 + ((start_id + i as i64) % 50))
        .collect();
    let qtys: Vec<i64> = (0..count)
        .map(|i| ((start_id + i as i64) % 7) + 1)
        .collect();

    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringViewArray::from(symbols)) as ArrayRef,
            Arc::new(TimestampNanosecondArray::from(ts)) as ArrayRef,
            Arc::new(Int64Array::from(prices)) as ArrayRef,
            Arc::new(Int64Array::from(qtys)) as ArrayRef,
        ],
    )
    .unwrap()
}

fn scalar_i64(engine: &Engine, sql: &str) -> i64 {
    let res = engine.sql(sql).unwrap();
    assert_eq!(res.batches.len(), 1);
    let col = res.batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    col.value(0)
}

#[test]
fn live_catalog_restart_recovers_flushed_and_wal_batches_for_sql() {
    let dir = tempfile::tempdir().unwrap();
    let rt = Arc::new(StorageRuntime::new(2).unwrap());
    let spec = tick_spec();
    let schema = spec.schema().clone();

    let config = write_config(SyncPolicy::EveryBatch, 100);
    {
        let catalog =
            Arc::new(TableStore::open(rt.clone(), dir.path().to_path_buf(), config).unwrap());
        let writer = catalog.create_table("ticks", spec).unwrap();
        writer.append(make_tick_batch(&schema, 0, 20)).unwrap();
        writer.flush().unwrap();
        writer.append(make_tick_batch(&schema, 20, 10)).unwrap();

        let engine = Engine::new(rt.clone(), catalog);
        assert_eq!(scalar_i64(&engine, "SELECT COUNT(*) FROM ticks"), 30);
    }

    let catalog = Arc::new(TableStore::open(rt.clone(), dir.path().to_path_buf(), config).unwrap());
    assert!(catalog.writer("ticks").is_some());
    let engine = Engine::new(rt, catalog);

    let expected_qty: i64 = (0..30i64).map(|id| (id % 7) + 1).sum();
    assert_eq!(scalar_i64(&engine, "SELECT COUNT(*) FROM ticks"), 30);
    assert_eq!(
        scalar_i64(&engine, "SELECT SUM(qty) FROM ticks"),
        expected_qty
    );
    assert_eq!(
        scalar_i64(&engine, "SELECT COUNT(*) FROM ticks WHERE symbol = 'AAPL'"),
        8
    );
}

#[test]
fn concurrent_one_million_tick_ingestion_and_sql_rollups() {
    let dir = tempfile::tempdir().unwrap();
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let spec = tick_spec();
    let schema = spec.schema().clone();
    let catalog = Arc::new(
        TableStore::open(
            rt.clone(),
            dir.path().to_path_buf(),
            write_config(SyncPolicy::None, 100_000),
        )
        .unwrap(),
    );
    let writer = catalog.create_table("ticks", spec).unwrap();
    let engine = Arc::new(Engine::new(rt, catalog).with_threads(2));

    let started = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let reader_engine = engine.clone();
    let reader_started = started.clone();
    let reader_done = done.clone();

    let reader = std::thread::spawn(move || {
        reader_started.wait();
        let mut prev_count = 0i64;
        let mut queries = 0usize;
        while !reader_done.load(Ordering::Acquire) {
            let count = scalar_i64(&reader_engine, "SELECT COUNT(*) FROM ticks");
            assert!(
                count >= prev_count,
                "row count regressed from {prev_count} to {count}"
            );
            assert_eq!(
                count % 1_000,
                0,
                "partial batch observed mid-flush: count={count}"
            );
            prev_count = count;

            if count > 0 {
                let rollup = reader_engine.sql(ROLLUP_SQL).unwrap();
                let rollup_rows: usize = rollup.batches.iter().map(RecordBatch::num_rows).sum();
                assert!(rollup_rows > 0 && rollup_rows <= 40);
            }
            queries += 1;
        }
        assert!(queries > 0);
    });

    started.wait();
    const TOTAL_BATCHES: usize = 1_000;
    const BATCH_ROWS: usize = 1_000;
    for batch_idx in 0..TOTAL_BATCHES {
        let start_id = (batch_idx * BATCH_ROWS) as i64;
        writer
            .append(make_tick_batch(&schema, start_id, BATCH_ROWS))
            .unwrap();
    }
    writer.flush().unwrap();
    done.store(true, Ordering::Release);
    reader.join().unwrap();

    let total_rows = (TOTAL_BATCHES * BATCH_ROWS) as i64;
    let expected_qty: i64 = (0..total_rows).map(|id| (id % 7) + 1).sum();
    assert_eq!(
        scalar_i64(&engine, "SELECT COUNT(*) FROM ticks"),
        total_rows
    );
    assert_eq!(
        scalar_i64(&engine, "SELECT SUM(qty) FROM ticks"),
        expected_qty
    );

    let rollup = engine.sql(ROLLUP_SQL).unwrap();
    let bucket_count: usize = rollup.batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(bucket_count, 40);
}

const COMPACTION_OHLCV_SQL: &str = "SELECT symbol, time_bucket(INTERVAL '1 minute', ts) AS bar, \
    MIN(price) AS low_price, MAX(price) AS high_price, \
    SUM(qty) AS volume, COUNT(*) AS ticks \
    FROM trades \
    GROUP BY symbol, time_bucket(INTERVAL '1 minute', ts) \
    ORDER BY symbol, bar";

const COMPACTION_ASOF_SQL: &str = "SELECT t.symbol AS symbol, COUNT(q.bid) AS matched_trades, \
    SUM(t.qty) AS volume, SUM(t.price - q.bid) AS trade_minus_bid_sum, \
    SUM(q.ask - q.bid) AS spread_sum \
    FROM trades t \
    ASOF JOIN quotes q \
      MATCH_CONDITION (t.ts >= q.ts) \
      ON t.symbol = q.symbol \
    GROUP BY t.symbol \
    ORDER BY symbol";

fn quote_spec() -> TableSpec {
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("bid", DataType::Int64, false),
        Field::new("ask", DataType::Int64, false),
    ]));
    TableSpec::new(schema, ["symbol", "ts"]).unwrap()
}

fn make_market_batches(
    trade_schema: &SchemaRef,
    quote_schema: &SchemaRef,
    start_id: i64,
    count: usize,
    minutes: i64,
) -> (RecordBatch, RecordBatch) {
    const MINUTE_NS: i64 = 60_000_000_000;
    const STEP_NS: i64 = 10_000_000;
    const TRADE_OFFSET_NS: i64 = 5_000_000;

    let mut symbols = Vec::with_capacity(count);
    let mut trade_ts = Vec::with_capacity(count);
    let mut prices = Vec::with_capacity(count);
    let mut qtys = Vec::with_capacity(count);
    let mut quote_ts = Vec::with_capacity(count);
    let mut bids = Vec::with_capacity(count);
    let mut asks = Vec::with_capacity(count);

    for i in 0..count {
        let id = start_id + i as i64;
        let sym = SYMBOLS[(id as usize) % SYMBOLS.len()];
        let per_sym_idx = id / SYMBOLS.len() as i64;
        let minute = per_sym_idx % minutes;
        let offset_ns = (per_sym_idx / minutes) * STEP_NS;
        assert!(
            offset_ns + TRADE_OFFSET_NS < MINUTE_NS,
            "generated timestamp offset ({offset_ns}ns) spilled past a 1-minute bucket"
        );
        let q_ts = BASE_TS + minute * MINUTE_NS + offset_ns;
        let bid = 100 + (id % 40);
        let spread = 1 + (id % 5);

        symbols.push(sym);
        quote_ts.push(q_ts);
        bids.push(bid);
        asks.push(bid + spread);

        trade_ts.push(q_ts + TRADE_OFFSET_NS);
        prices.push(bid + (id % 3));
        qtys.push((id % 7) + 1);
    }

    let sym_col = Arc::new(StringViewArray::from(symbols)) as ArrayRef;
    let trades = RecordBatch::try_new(
        trade_schema.clone(),
        vec![
            sym_col.clone(),
            Arc::new(TimestampNanosecondArray::from(trade_ts)) as ArrayRef,
            Arc::new(Int64Array::from(prices)) as ArrayRef,
            Arc::new(Int64Array::from(qtys)) as ArrayRef,
        ],
    )
    .unwrap();
    let quotes = RecordBatch::try_new(
        quote_schema.clone(),
        vec![
            sym_col,
            Arc::new(TimestampNanosecondArray::from(quote_ts)) as ArrayRef,
            Arc::new(Int64Array::from(bids)) as ArrayRef,
            Arc::new(Int64Array::from(asks)) as ArrayRef,
        ],
    )
    .unwrap();
    (trades, quotes)
}

fn sum_i64_column(result: &QueryResult, col_name: &str) -> i64 {
    let col_idx = result.schema.index_of(col_name).unwrap();
    result
        .batches
        .iter()
        .map(|batch| {
            let col = batch
                .column(col_idx)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(
                col.null_count(),
                0,
                "unexpected NULL values in column {col_name}"
            );
            (0..col.len()).map(|i| col.value(i)).sum::<i64>()
        })
        .sum()
}

fn single_batch(result: &QueryResult) -> RecordBatch {
    concat_batches(&result.schema, &result.batches).unwrap()
}

fn wait_until(timeout: Duration, description: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for: {description}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn concurrent_ingest_and_background_compaction_matches_rescan_for_ohlcv_and_asof() {
    const TOTAL_BATCHES: usize = 24;
    const MID_INGEST_BATCH: usize = TOTAL_BATCHES / 2 - 1;
    const BATCH_ROWS: usize = 50;
    const TOTAL_ROWS: i64 = (TOTAL_BATCHES * BATCH_ROWS) as i64;
    const MINUTES: i64 = 5;
    const EXPECTED_BARS: usize = SYMBOLS.len() * MINUTES as usize;
    const MIN_FILES: usize = 3;
    const TARGET_FILE_ROWS: u64 = 300;

    let live_dir = tempfile::tempdir().unwrap();
    let rt = Arc::new(StorageRuntime::new(4).unwrap());
    let t_spec = tick_spec();
    let q_spec = quote_spec();
    let t_schema = t_spec.schema().clone();
    let q_schema = q_spec.schema().clone();

    let (live_ohlcv, live_asof, generated_batches) = {
        let live_cfg = WriteConfig {
            sync: SyncPolicy::None,
            flush_rows: NonZeroUsize::new(100).unwrap(),
            compaction: CompactionConfig {
                min_files: MIN_FILES,
                max_files_per_job: 6,
                target_file_rows: NonZeroU64::new(TARGET_FILE_ROWS).unwrap(),
                max_file_rows: NonZeroU64::new(TARGET_FILE_ROWS * 2).unwrap(),
                ..CompactionConfig::default()
            },
        };
        let catalog = Arc::new(
            TableStore::open(rt.clone(), live_dir.path().to_path_buf(), live_cfg).unwrap(),
        );
        let t_writer = catalog.create_table("trades", t_spec.clone()).unwrap();
        let q_writer = catalog.create_table("quotes", q_spec.clone()).unwrap();
        let engine = Engine::new(rt.clone(), catalog.clone()).with_threads(2);

        let reader_specs = [
            ("OHLCV", COMPACTION_OHLCV_SQL, "ticks", EXPECTED_BARS),
            ("ASOF", COMPACTION_ASOF_SQL, "matched_trades", SYMBOLS.len()),
        ];
        let started = Barrier::new(reader_specs.len() + 1);
        let done = AtomicBool::new(false);
        let phase = AtomicU64::new(0);
        let progress = [
            (AtomicU64::new(0), AtomicI64::new(0)),
            (AtomicU64::new(0), AtomicI64::new(0)),
        ];

        let mut generated_batches = Vec::with_capacity(TOTAL_BATCHES);
        std::thread::scope(|scope| {
            let handles: Vec<_> = reader_specs
                .iter()
                .zip(&progress)
                .map(
                    |(&(label, sql, count_col, max_groups), (done_phase, seen))| {
                        let engine = &engine;
                        let started = &started;
                        let done = &done;
                        let phase = &phase;
                        scope.spawn(move || {
                            started.wait();
                            let mut prev_count = 0i64;
                            while !done.load(Ordering::Acquire) {
                                let observed_phase = phase.load(Ordering::Acquire);
                                let res = engine.sql(sql).unwrap();
                                let count = sum_i64_column(&res, count_col);
                                assert!(
                                    count >= prev_count,
                                    "{label} count regressed from {prev_count} to {count}"
                                );
                                assert_eq!(
                                    count % BATCH_ROWS as i64,
                                    0,
                                    "{label} observed torn batch: {count}"
                                );
                                let groups: usize =
                                    res.batches.iter().map(RecordBatch::num_rows).sum();
                                if count > 0 {
                                    assert!((1..=max_groups).contains(&groups));
                                }
                                prev_count = count;
                                seen.store(count, Ordering::Release);
                                done_phase.store(observed_phase, Ordering::Release);
                            }
                        })
                    },
                )
                .collect();
            let _stop = StopOnDrop(&done);
            let any_reader_finished = || handles.iter().any(|h| h.is_finished());

            started.wait();
            for batch_idx in 0..TOTAL_BATCHES {
                let start_id = (batch_idx * BATCH_ROWS) as i64;
                let (trade_batch, quote_batch) =
                    make_market_batches(&t_schema, &q_schema, start_id, BATCH_ROWS, MINUTES);
                q_writer.append(quote_batch.clone()).unwrap();
                t_writer.append(trade_batch.clone()).unwrap();
                generated_batches.push((trade_batch, quote_batch));

                if batch_idx == MID_INGEST_BATCH {
                    phase.store(1, Ordering::Release);
                    wait_until(
                        Duration::from_secs(10),
                        "both readers to query mid-ingestion",
                        || {
                            any_reader_finished()
                                || progress
                                    .iter()
                                    .all(|(done_phase, _)| done_phase.load(Ordering::Acquire) >= 1)
                        },
                    );
                }
            }
            q_writer.flush().unwrap();
            t_writer.flush().unwrap();

            let is_quiescent = |files: &[storage::table::TableFile]| {
                files
                    .iter()
                    .filter(|f| f.row_count < TARGET_FILE_ROWS)
                    .count()
                    < MIN_FILES
                    && files.iter().any(|f| f.row_count >= TARGET_FILE_ROWS)
            };
            wait_until(
                Duration::from_secs(10),
                "background compaction to compact both trades and quotes",
                || {
                    any_reader_finished()
                        || (is_quiescent(&t_writer.snapshot().files)
                            && is_quiescent(&q_writer.snapshot().files))
                },
            );

            phase.store(2, Ordering::Release);
            wait_until(
                Duration::from_secs(10),
                "both readers to complete a post-compaction query over all ingested rows",
                || {
                    any_reader_finished()
                        || progress.iter().all(|(done_phase, seen)| {
                            done_phase.load(Ordering::Acquire) >= 2
                                && seen.load(Ordering::Acquire) == TOTAL_ROWS
                        })
                },
            );

            done.store(true, Ordering::Release);
            for handle in handles {
                handle.join().unwrap();
            }
        });

        let live_ohlcv_res = engine.sql(COMPACTION_OHLCV_SQL).unwrap();
        let live_asof_res = engine.sql(COMPACTION_ASOF_SQL).unwrap();
        assert_eq!(sum_i64_column(&live_ohlcv_res, "ticks"), TOTAL_ROWS);
        assert_eq!(sum_i64_column(&live_asof_res, "matched_trades"), TOTAL_ROWS);
        let live_ohlcv = single_batch(&live_ohlcv_res);
        let live_asof = single_batch(&live_asof_res);
        assert_eq!(live_ohlcv.num_rows(), EXPECTED_BARS);
        assert_eq!(live_asof.num_rows(), SYMBOLS.len());
        assert!(live_asof.columns().iter().all(|c| c.null_count() == 0));

        let trades_stats = catalog.compact_table("trades").unwrap();
        let quotes_stats = catalog.compact_table("quotes").unwrap();
        assert!(trades_stats.files_in >= 2);
        assert_eq!(trades_stats.rows_compacted, TOTAL_ROWS as u64);
        assert!(quotes_stats.files_in >= 2);
        assert_eq!(quotes_stats.rows_compacted, TOTAL_ROWS as u64);
        assert_eq!(
            single_batch(&engine.sql(COMPACTION_OHLCV_SQL).unwrap()),
            live_ohlcv
        );
        assert_eq!(
            single_batch(&engine.sql(COMPACTION_ASOF_SQL).unwrap()),
            live_asof
        );

        (live_ohlcv, live_asof, generated_batches)
    };

    let assert_parity = |eng: &Engine| {
        assert_eq!(
            single_batch(&eng.sql(COMPACTION_OHLCV_SQL).unwrap()),
            live_ohlcv
        );
        assert_eq!(
            single_batch(&eng.sql(COMPACTION_ASOF_SQL).unwrap()),
            live_asof
        );
    };

    let disabled_cfg = WriteConfig {
        sync: SyncPolicy::None,
        flush_rows: NonZeroUsize::new(100_000).unwrap(),
        compaction: CompactionConfig::disabled(),
    };
    let reopened = Arc::new(
        TableStore::open(rt.clone(), live_dir.path().to_path_buf(), disabled_cfg).unwrap(),
    );
    let reopened_engine = Engine::new(rt.clone(), reopened).with_threads(2);
    assert_parity(&reopened_engine);

    let ref_dir = tempfile::tempdir().unwrap();
    let ref_catalog =
        Arc::new(TableStore::open(rt.clone(), ref_dir.path().to_path_buf(), disabled_cfg).unwrap());
    let ref_trades = ref_catalog.create_table("trades", t_spec).unwrap();
    let ref_quotes = ref_catalog.create_table("quotes", q_spec).unwrap();
    for (trade_batch, quote_batch) in generated_batches {
        ref_quotes.append(quote_batch).unwrap();
        ref_trades.append(trade_batch).unwrap();
    }
    let ref_engine = Engine::new(rt, ref_catalog).with_threads(1);
    assert_parity(&ref_engine);
}
