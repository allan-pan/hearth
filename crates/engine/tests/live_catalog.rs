use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

use arrow::array::{ArrayRef, Int64Array, StringViewArray, TimestampNanosecondArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;

use engine::Engine;
use storage::compact::CompactionConfig;
use storage::ingest::{SyncPolicy, WriteConfig};
use storage::runtime::StorageRuntime;
use storage::store::TableStore;
use storage::table::TableSpec;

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
    let base_ts: i64 = 1_700_000_040_000_000_000;
    let symbols: Vec<&str> = (0..count)
        .map(|i| match (start_id as usize + i) % 4 {
            0 => "AAPL",
            1 => "MSFT",
            2 => "GOOG",
            _ => "NVDA",
        })
        .collect();
    let ts: Vec<i64> = (0..count)
        .map(|i| {
            let id = start_id + i as i64;
            let minute = (id / 4) % 10;
            base_ts + minute * 60_000_000_000 + (id % 60) * 1_000_000_000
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
