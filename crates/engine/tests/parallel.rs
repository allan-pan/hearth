use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow::util::display::array_value_to_string;
use engine::catalog::MemoryCatalog;
use engine::error::EngineError;
use engine::{Engine, QueryResult};
use storage::runtime::StorageRuntime;
use storage::table::Snapshot;
use storage::write::write_tablefile;

struct ParallelDb {
    single: Engine,
    parallel: Engine,
    _dir: tempfile::TempDir,
}

impl ParallelDb {
    fn from_batches(table: &str, schema: Arc<Schema>, batches: Vec<RecordBatch>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let runtime = Arc::new(StorageRuntime::new(2, 4).unwrap());
        let files = batches
            .into_iter()
            .enumerate()
            .map(|(index, batch)| {
                write_tablefile(&runtime, dir.path(), index as u64 + 1, batch).unwrap()
            })
            .collect();
        let mut catalog = MemoryCatalog::new();
        catalog.register(
            table,
            Snapshot {
                version: 0,
                schema,
                files,
            },
        );
        let catalog = Arc::new(catalog);
        Self {
            single: Engine::new(runtime.clone(), catalog.clone()).with_threads(1),
            parallel: Engine::new(runtime, catalog).with_threads(4),
            _dir: dir,
        }
    }

    fn assert_same_unordered(&self, sql: &str) {
        let single = self.single.sql(sql).unwrap();
        let parallel = self.parallel.sql(sql).unwrap();
        assert_eq!(single.schema, parallel.schema, "schema mismatch for: {sql}");
        assert_eq!(
            sorted_rows(&single),
            sorted_rows(&parallel),
            "unordered result mismatch for: {sql}"
        );
    }

    fn assert_same_ordered(&self, sql: &str) {
        let single = self.single.sql(sql).unwrap();
        let parallel = self.parallel.sql(sql).unwrap();
        assert_eq!(single.schema, parallel.schema, "schema mismatch for: {sql}");
        assert_eq!(
            rows(&single),
            rows(&parallel),
            "ordered result mismatch for: {sql}"
        );
    }
}

fn rows(result: &QueryResult) -> Vec<String> {
    let mut out = Vec::new();
    for batch in &result.batches {
        assert_eq!(batch.schema(), result.schema);
        for row in 0..batch.num_rows() {
            let line = (0..batch.num_columns())
                .map(|col| {
                    let array = batch.column(col);
                    if array.is_null(row) {
                        "NULL".to_string()
                    } else {
                        array_value_to_string(array, row).unwrap()
                    }
                })
                .collect::<Vec<_>>()
                .join("|");
            out.push(line);
        }
    }
    out
}

fn sorted_rows(result: &QueryResult) -> Vec<String> {
    let mut out = rows(result);
    out.sort();
    out
}

fn events_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("dept", DataType::Utf8View, true),
        Field::new("amount", DataType::Int64, true),
    ]))
}

fn multi_file_events_db() -> ParallelDb {
    let schema = events_schema();
    let depts = [Some("eng"), Some("sales"), Some("ops"), None];
    let batches = (0..8)
        .map(|file_idx| {
            let ids: Vec<i64> = (0..10).map(|i| file_idx * 10 + i + 1).collect();
            let dept_vals: Vec<Option<&str>> = ids
                .iter()
                .map(|&id| depts[(id as usize) % depts.len()])
                .collect();
            let amounts: Vec<Option<i64>> = ids
                .iter()
                .map(|&id| if id % 7 == 0 { None } else { Some(id * 10) })
                .collect();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(ids)) as ArrayRef,
                    Arc::new(StringViewArray::from(dept_vals)) as ArrayRef,
                    Arc::new(Int64Array::from(amounts)) as ArrayRef,
                ],
            )
            .unwrap()
        })
        .collect();
    ParallelDb::from_batches("events", schema, batches)
}

#[test]
fn scan_filter_project_matches_single_thread() {
    let db = multi_file_events_db();
    db.assert_same_unordered("SELECT id, dept, amount FROM events");
    db.assert_same_unordered(
        "SELECT id, amount * 2 AS doubled FROM events WHERE id > 15 AND amount IS NOT NULL",
    );
    db.assert_same_unordered("SELECT id FROM events WHERE dept = 'eng' AND id <= 50");
}

#[test]
fn grouped_and_ungrouped_aggregates_match_single_thread() {
    let db = multi_file_events_db();
    db.assert_same_unordered(
        "SELECT COUNT(*), COUNT(amount), SUM(amount), AVG(amount), MIN(amount), MAX(amount) FROM events",
    );
    db.assert_same_unordered(
        "SELECT dept, COUNT(*), SUM(amount), AVG(amount), MIN(id), MAX(id) FROM events GROUP BY dept",
    );
    db.assert_same_unordered(
        "SELECT dept, COUNT(*) AS cnt, SUM(amount) AS total FROM events WHERE id > 10 GROUP BY dept",
    );
}

#[test]
fn order_by_and_top_n_preserve_exact_row_order() {
    let db = multi_file_events_db();
    db.assert_same_ordered("SELECT id, dept, amount FROM events ORDER BY id");
    db.assert_same_ordered("SELECT id, amount FROM events ORDER BY amount DESC, id ASC");
    // Fused TopNSink path
    db.assert_same_ordered("SELECT id, amount FROM events ORDER BY id DESC LIMIT 12 OFFSET 5");
    // SortSink + LimitOp fallback path (OFFSET without LIMIT)
    db.assert_same_ordered("SELECT id, amount FROM events ORDER BY id ASC OFFSET 65");
    // Grouped aggregate -> ordered sort -> top-N
    db.assert_same_ordered(
        "SELECT dept, COUNT(*) AS cnt FROM events GROUP BY dept ORDER BY cnt DESC, dept ASC LIMIT 2",
    );
}

#[test]
fn unordered_limit_and_offset_return_exact_distinct_row_counts() {
    let db = multi_file_events_db();
    let all_rows: HashSet<String> = rows(&db.single.sql("SELECT id FROM events").unwrap())
        .into_iter()
        .collect();
    assert_eq!(all_rows.len(), 80);
    let filtered_rows: HashSet<String> = rows(
        &db.single
            .sql("SELECT id FROM events WHERE id > 20")
            .unwrap(),
    )
    .into_iter()
    .collect();
    assert_eq!(filtered_rows.len(), 60);

    for (sql, expected_count, valid) in [
        ("SELECT id FROM events LIMIT 15", 15, &all_rows),
        ("SELECT id FROM events OFFSET 50", 30, &all_rows),
        ("SELECT id FROM events LIMIT 17 OFFSET 23", 17, &all_rows),
        (
            "SELECT id FROM events WHERE id > 20 LIMIT 12 OFFSET 5",
            12,
            &filtered_rows,
        ),
        ("SELECT id FROM events LIMIT 0", 0, &all_rows),
        ("SELECT id FROM events OFFSET 100", 0, &all_rows),
    ] {
        let out = rows(&db.parallel.sql(sql).unwrap());
        assert_eq!(out.len(), expected_count, "row count mismatch for: {sql}");
        let unique: HashSet<&str> = out.iter().map(String::as_str).collect();
        assert_eq!(
            unique.len(),
            expected_count,
            "duplicate rows returned for: {sql}"
        );
        assert!(
            out.iter().all(|row| valid.contains(row)),
            "unexpected row returned for: {sql}: {out:?}"
        );
    }
}

#[test]
fn empty_table_matches_single_thread() {
    let db = ParallelDb::from_batches("events", events_schema(), Vec::new());
    db.assert_same_unordered("SELECT id, dept FROM events");
    db.assert_same_unordered("SELECT COUNT(*), SUM(amount), MIN(id) FROM events");
    db.assert_same_unordered("SELECT dept, COUNT(*) FROM events GROUP BY dept");
    db.assert_same_ordered("SELECT id FROM events ORDER BY id LIMIT 10");
    db.assert_same_ordered("SELECT id FROM events ORDER BY id OFFSET 5");
}

#[test]
fn runtime_errors_propagate_under_parallel_execution() {
    let db = multi_file_events_db();
    let sql = "SELECT id * 9223372036854775807 FROM events";

    assert!(matches!(db.single.sql(sql), Err(EngineError::Execution(_))));
    assert!(matches!(
        db.parallel.sql(sql),
        Err(EngineError::Execution(_))
    ));

    // Engine pool remains usable after a worker error.
    db.assert_same_unordered("SELECT COUNT(*) FROM events");
}

#[test]
fn concurrent_queries_on_shared_engine_succeed() {
    let db = multi_file_events_db();
    let expected = sorted_rows(
        &db.single
            .sql("SELECT dept, COUNT(*), SUM(amount) FROM events GROUP BY dept")
            .unwrap(),
    );

    let engine = &db.parallel;
    std::thread::scope(|s| {
        for _ in 0..4 {
            let expected = &expected;
            s.spawn(move || {
                for _ in 0..5 {
                    let res = engine
                        .sql("SELECT dept, COUNT(*), SUM(amount) FROM events GROUP BY dept")
                        .unwrap();
                    assert_eq!(sorted_rows(&res), *expected);
                }
            });
        }
    });
}
