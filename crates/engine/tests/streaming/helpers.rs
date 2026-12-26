use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, StringViewArray, TimestampNanosecondArray};
use arrow::compute::SortOptions;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, SortField};
use arrow::util::display::array_value_to_string;

use engine::catalog::Catalog;
use engine::{Engine, QueryResult};
use storage::compact::CompactionConfig;
use storage::ingest::{SyncPolicy, WriteConfig};
use storage::ordered::{SplitAlignment, plan_key_ranges};
use storage::runtime::StorageRuntime;
use storage::store::TableStore;
use storage::table::TableSpec;

pub const TS_NS: DataType = DataType::Timestamp(TimeUnit::Nanosecond, None);
pub const SEC: i64 = 1_000_000_000;
pub const MIN: i64 = 60 * SEC;
pub const THREAD_COUNTS: [usize; 4] = [1, 2, 4, 8];
pub const TS_FILE_STARTS: [i64; 8] = [
    -5 * MIN + 17 * SEC,
    -3 * MIN + 41 * SEC,
    -MIN + 59 * SEC,
    MIN + 23 * SEC,
    3 * MIN + 15 * SEC,
    5 * MIN + 37 * SEC,
    7 * MIN + 51 * SEC,
    9 * MIN + 11 * SEC,
];

pub type TickRow<'a> = (Option<i64>, Option<&'a str>, Option<i64>, Option<i64>);

#[derive(Clone, Copy)]
pub enum RowOrder {
    Exact,
    Unordered,
    PrefixOrdered(&'static [usize]),
}

#[derive(Clone, Copy)]
pub enum ExpectedRows {
    NonEmpty,
    Empty,
}

fn write_config() -> WriteConfig {
    WriteConfig {
        sync: SyncPolicy::None,
        flush_rows: NonZeroUsize::new(100_000).unwrap(),
        compaction: CompactionConfig::disabled(),
    }
}

pub struct TestDb {
    runtime: Arc<StorageRuntime>,
    sorted: Arc<TableStore>,
    unsorted: Arc<TableStore>,
    _sorted_dir: tempfile::TempDir,
    _unsorted_dir: tempfile::TempDir,
}

impl TestDb {
    pub fn new() -> Self {
        let sorted_dir = tempfile::tempdir().unwrap();
        let unsorted_dir = tempfile::tempdir().unwrap();
        let runtime = Arc::new(StorageRuntime::new(8).unwrap());
        let sorted = Arc::new(
            TableStore::open(
                runtime.clone(),
                sorted_dir.path().to_path_buf(),
                write_config(),
            )
            .unwrap(),
        );
        let unsorted = Arc::new(
            TableStore::open(
                runtime.clone(),
                unsorted_dir.path().to_path_buf(),
                write_config(),
            )
            .unwrap(),
        );
        Self {
            runtime,
            sorted,
            unsorted,
            _sorted_dir: sorted_dir,
            _unsorted_dir: unsorted_dir,
        }
    }

    pub fn add_table(
        &self,
        name: &str,
        schema: SchemaRef,
        sort_key: &[&str],
        flushed_batches: Vec<RecordBatch>,
        live_batches: Vec<RecordBatch>,
    ) {
        let sorted_spec = TableSpec::new(schema.clone(), sort_key.iter().copied()).unwrap();
        let unsorted_spec = TableSpec::unsorted(schema);
        let sorted_writer = self.sorted.create_table(name, sorted_spec).unwrap();
        let unsorted_writer = self.unsorted.create_table(name, unsorted_spec).unwrap();

        for batch in flushed_batches {
            sorted_writer.append(batch.clone()).unwrap();
            sorted_writer.flush().unwrap();
            unsorted_writer.append(batch).unwrap();
            unsorted_writer.flush().unwrap();
        }
        for batch in live_batches {
            sorted_writer.append(batch.clone()).unwrap();
            unsorted_writer.append(batch).unwrap();
        }
    }

    fn sorted_engine(&self, threads: usize) -> Engine {
        Engine::new(self.runtime.clone(), self.sorted.clone()).with_threads(threads)
    }

    fn unsorted_engine(&self) -> Engine {
        Engine::new(self.runtime.clone(), self.unsorted.clone()).with_threads(1)
    }

    pub fn assert_partition_counts(
        &self,
        tables: &[&str],
        alignment: SplitAlignment,
        max_distinct_blocks: usize,
    ) {
        let snapshots: Vec<_> = tables
            .iter()
            .map(|name| self.sorted.table(name).unwrap())
            .collect();
        let refs: Vec<_> = snapshots.iter().collect();
        for threads in THREAD_COUNTS {
            let expected = threads.min(max_distinct_blocks).max(1);
            let ranges = self
                .runtime
                .handle()
                .block_on(plan_key_ranges(&self.runtime, &refs, alignment, threads))
                .unwrap();
            assert_eq!(
                ranges.len(),
                expected,
                "expected {expected} key-range partitions for `{tables:?}` ({alignment:?}, threads={threads}), got {}",
                ranges.len()
            );
        }
    }

    pub fn assert_full_partitions(&self, tables: &[&str], alignment: SplitAlignment) {
        self.assert_partition_counts(tables, alignment, *THREAD_COUNTS.last().unwrap());
    }

    pub fn assert_matches_unsorted(
        &self,
        sql: &str,
        expected_plan: &[&str],
        forbidden_plan: &[&str],
        order: RowOrder,
        expected_rows: ExpectedRows,
    ) {
        let sorted_plan = physical_plan_section(&self.sorted_engine(1).explain(sql).unwrap());
        for needle in expected_plan {
            assert!(
                sorted_plan.contains(needle),
                "expected `{needle}` in sorted physical plan for `{sql}`:\n{sorted_plan}"
            );
        }
        for needle in forbidden_plan {
            assert!(
                !sorted_plan.contains(needle),
                "did not expect `{needle}` in sorted physical plan for `{sql}`:\n{sorted_plan}"
            );
        }

        let unsorted_plan = physical_plan_section(&self.unsorted_engine().explain(sql).unwrap());
        for forbidden_oracle in ["OrderedScan(", "StreamingAggregateSink(", "StreamingAsof("] {
            assert!(
                !unsorted_plan.contains(forbidden_oracle),
                "oracle plan unexpectedly streamed (`{forbidden_oracle}`) for `{sql}`:\n{unsorted_plan}"
            );
        }

        let oracle = self.unsorted_engine().sql(sql).unwrap();
        let total_rows: usize = oracle.batches.iter().map(RecordBatch::num_rows).sum();
        match expected_rows {
            ExpectedRows::NonEmpty => {
                assert!(
                    total_rows > 0,
                    "expected non-empty oracle output for `{sql}`"
                );
            }
            ExpectedRows::Empty => {
                assert_eq!(total_rows, 0, "expected empty oracle output for `{sql}`");
            }
        }
        for threads in THREAD_COUNTS {
            let actual = self.sorted_engine(threads).sql(sql).unwrap();
            assert_result_eq(&oracle, &actual, order, sql, threads);
        }
    }
}

fn physical_plan_section(explain: &str) -> String {
    explain
        .split_once("== Physical Plan ==\n")
        .map(|(_, physical)| physical.to_owned())
        .unwrap_or_else(|| panic!("missing physical plan section in explain:\n{explain}"))
}

fn format_rows(result: &QueryResult) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for batch in &result.batches {
        assert_eq!(batch.schema(), result.schema);
        for row in 0..batch.num_rows() {
            let cells = (0..batch.num_columns())
                .map(|col| {
                    let array = batch.column(col);
                    if array.is_null(row) {
                        "NULL".to_string()
                    } else {
                        array_value_to_string(array, row).unwrap()
                    }
                })
                .collect();
            out.push(cells);
        }
    }
    out
}

fn assert_result_eq(
    expected: &QueryResult,
    actual: &QueryResult,
    order: RowOrder,
    sql: &str,
    threads: usize,
) {
    assert_eq!(
        expected.schema, actual.schema,
        "schema mismatch at threads={threads} for: {sql}"
    );
    match order {
        RowOrder::Exact => assert_eq!(
            format_rows(expected),
            format_rows(actual),
            "ordered row mismatch at threads={threads} for: {sql}"
        ),
        RowOrder::Unordered | RowOrder::PrefixOrdered(_) => {
            if let RowOrder::PrefixOrdered(cols) = order {
                assert_prefix_non_decreasing(actual, cols, sql, threads);
            }
            let mut exp = format_rows(expected);
            let mut act = format_rows(actual);
            exp.sort();
            act.sort();
            assert_eq!(
                exp, act,
                "multiset row mismatch at threads={threads} for: {sql}"
            );
        }
    }
}

fn assert_prefix_non_decreasing(result: &QueryResult, cols: &[usize], sql: &str, threads: usize) {
    let fields: Vec<SortField> = cols
        .iter()
        .map(|&idx| {
            SortField::new_with_options(
                result.schema.field(idx).data_type().clone(),
                SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            )
        })
        .collect();
    let converter = RowConverter::new(fields).unwrap();
    let mut prev: Option<Vec<u8>> = None;

    for batch in &result.batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let arrays: Vec<ArrayRef> = cols.iter().map(|&idx| batch.column(idx).clone()).collect();
        let encoded = converter.convert_columns(&arrays).unwrap();
        for row in 0..encoded.num_rows() {
            let cur_row = encoded.row(row);
            let cur = cur_row.as_ref();
            if let Some(p) = prev.as_deref() {
                assert!(
                    p <= cur,
                    "prefix order violation on cols {cols:?} at threads={threads} for `{sql}`"
                );
            }
            prev = Some(cur.to_vec());
        }
    }
}

pub fn ticks_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", TS_NS, true),
        Field::new("symbol", DataType::Utf8View, true),
        Field::new("price", DataType::Int64, true),
        Field::new("qty", DataType::Int64, true),
    ]))
}

pub fn make_ticks_batch(schema: &SchemaRef, rows: &[TickRow<'_>]) -> RecordBatch {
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
