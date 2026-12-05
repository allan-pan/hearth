use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array,
    Int64Array, StringViewArray, TimestampNanosecondArray,
};
use arrow::datatypes::{DataType, Date32Type, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use arrow::util::display::array_value_to_string;
use chrono::NaiveDate;
use engine::catalog::MemoryCatalog;
use engine::error::EngineError;
use engine::{Engine, QueryResult};
use storage::runtime::StorageRuntime;
use storage::table::Snapshot;
use storage::write::write_tablefile;

struct TestDb {
    engine: Engine,
    unoptimized: Engine,
    _dir: tempfile::TempDir,
}

impl TestDb {
    fn from_batches(table: &str, batches: Vec<RecordBatch>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let runtime = Arc::new(StorageRuntime::new(1, batches.len().max(1)).unwrap());
        let schema = batches[0].schema();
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
            engine: Engine::new(runtime.clone(), catalog.clone()),
            unoptimized: Engine::new(runtime, catalog).without_optimizer(),
            _dir: dir,
        }
    }

    fn engines(&self) -> [(&'static str, &Engine); 2] {
        [
            ("optimized", &self.engine),
            ("unoptimized", &self.unoptimized),
        ]
    }

    fn run_pair(&self, sql: &str) -> (QueryResult, QueryResult) {
        let opt = self.engine.sql(sql).unwrap();
        let unopt = self.unoptimized.sql(sql).unwrap();
        assert_eq!(opt.schema, unopt.schema, "schema mismatch for: {sql}");
        (opt, unopt)
    }

    fn query(&self, sql: &str) -> QueryResult {
        let (opt, unopt) = self.run_pair(sql);
        assert_eq!(
            sorted_rows(&opt),
            sorted_rows(&unopt),
            "optimizer on/off mismatch for: {sql}"
        );
        opt
    }

    fn sorted_rows(&self, sql: &str) -> Vec<String> {
        let (opt, unopt) = self.run_pair(sql);
        let opt_rows = sorted_rows(&opt);
        assert_eq!(
            opt_rows,
            sorted_rows(&unopt),
            "optimizer on/off mismatch for: {sql}"
        );
        opt_rows
    }

    fn ordered_rows(&self, sql: &str) -> Vec<String> {
        let (opt, unopt) = self.run_pair(sql);
        let opt_rows = rows(&opt);
        assert_eq!(
            opt_rows,
            rows(&unopt),
            "ordered optimizer on/off mismatch for: {sql}"
        );
        opt_rows
    }

    fn assert_unordered_limit(&self, sql: &str, expected_count: usize, valid: &[&str]) {
        let (opt, unopt) = self.run_pair(sql);
        let valid: HashSet<&str> = valid.iter().copied().collect();
        for (label, res) in [("optimized", &opt), ("unoptimized", &unopt)] {
            let out = rows(res);
            assert_eq!(
                out.len(),
                expected_count,
                "{label} row count mismatch for: {sql}"
            );
            let unique: HashSet<&str> = out.iter().map(String::as_str).collect();
            assert_eq!(
                unique.len(),
                expected_count,
                "{label} returned duplicate rows for: {sql}"
            );
            assert!(
                out.iter().all(|row| valid.contains(row.as_str())),
                "{label} returned unexpected row for: {sql}: {out:?}"
            );
        }
    }

    fn assert_execution_error(&self, sql: &str) {
        for (label, engine) in self.engines() {
            match engine.sql(sql) {
                Err(EngineError::Execution(_)) => {}
                Err(other) => {
                    panic!("expected {label} execution error for: {sql}, got {other:?}")
                }
                Ok(res) => panic!(
                    "expected {label} execution error for: {sql}, got {} rows",
                    row_count(&res)
                ),
            }
        }
    }
}

fn schema_engine(tables: &[(&str, Arc<Schema>)]) -> Engine {
    let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
    let mut catalog = MemoryCatalog::new();
    for (name, schema) in tables {
        catalog.register(
            name,
            Snapshot {
                version: 0,
                schema: schema.clone(),
                files: Vec::new(),
            },
        );
    }
    Engine::new(runtime, Arc::new(catalog))
}

fn empty_engine() -> Engine {
    schema_engine(&[])
}

fn date(y: i32, m: u32, d: u32) -> i32 {
    Date32Type::from_naive_date(NaiveDate::from_ymd_opt(y, m, d).unwrap())
}

fn dec128(values: Vec<i128>, precision: u8, scale: i8) -> ArrayRef {
    Arc::new(
        Decimal128Array::from(values)
            .with_precision_and_scale(precision, scale)
            .unwrap(),
    )
}

fn dec128_opt(values: Vec<Option<i128>>, precision: u8, scale: i8) -> ArrayRef {
    Arc::new(
        Decimal128Array::from(values)
            .with_precision_and_scale(precision, scale)
            .unwrap(),
    )
}

fn orders_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("price", DataType::Decimal128(10, 2), false),
        Field::new("discount", DataType::Decimal128(4, 2), true),
        Field::new("shipdate", DataType::Date32, true),
        Field::new("status", DataType::Utf8View, true),
    ]))
}

/// Builds a 2-file `orders` table so batches arrive from multiple splits.
fn orders_db() -> TestDb {
    let schema = orders_schema();

    let file1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
            Arc::new(Int32Array::from(vec![10, 20, i32::MAX])),
            dec128(vec![1000, 2500, 500], 10, 2),
            dec128_opt(vec![Some(5), None, Some(10)], 4, 2),
            Arc::new(Date32Array::from(vec![
                Some(date(1994, 3, 15)),
                Some(date(1995, 6, 1)),
                None,
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("open"),
                None,
                Some("hold"),
            ])),
        ],
    )
    .unwrap();

    let file2 = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![4, 5])) as ArrayRef,
            Arc::new(Int32Array::from(vec![30, 40])),
            dec128(vec![4000, 1500], 10, 2),
            dec128_opt(vec![Some(20), Some(0)], 4, 2),
            Arc::new(Date32Array::from(vec![
                Some(date(1994, 12, 31)),
                Some(date(1993, 12, 31)),
            ])),
            Arc::new(StringViewArray::from(vec![Some("closed"), Some("open")])),
        ],
    )
    .unwrap();

    TestDb::from_batches("orders", vec![file1, file2])
}

fn bool_float_db() -> TestDb {
    let schema = Arc::new(Schema::new(vec![
        Field::new("flag", DataType::Boolean, true),
        Field::new("score", DataType::Float64, true),
    ]));
    let file1 = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(BooleanArray::from(vec![Some(true), None])) as ArrayRef,
            Arc::new(Float64Array::from(vec![Some(2.5), None])),
        ],
    )
    .unwrap();
    let file2 = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(BooleanArray::from(vec![Some(false), Some(true)])) as ArrayRef,
            Arc::new(Float64Array::from(vec![Some(-1.25), Some(0.5)])),
        ],
    )
    .unwrap();
    TestDb::from_batches("mixed", vec![file1, file2])
}

#[derive(Default)]
struct LineitemRow {
    returnflag: &'static str,
    linestatus: &'static str,
    quantity: i128,
    extendedprice: i128,
    discount: i128,
    tax: i128,
    shipdate: i32,
}

fn lineitem_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("l_orderkey", DataType::Int64, false),
        Field::new("l_partkey", DataType::Int64, false),
        Field::new("l_suppkey", DataType::Int64, false),
        Field::new("l_linenumber", DataType::Int32, false),
        Field::new("l_quantity", DataType::Decimal128(15, 2), false),
        Field::new("l_extendedprice", DataType::Decimal128(15, 2), false),
        Field::new("l_discount", DataType::Decimal128(15, 2), false),
        Field::new("l_tax", DataType::Decimal128(15, 2), false),
        Field::new("l_returnflag", DataType::Utf8View, false),
        Field::new("l_linestatus", DataType::Utf8View, false),
        Field::new("l_shipdate", DataType::Date32, false),
        Field::new("l_commitdate", DataType::Date32, false),
        Field::new("l_receiptdate", DataType::Date32, false),
        Field::new("l_shipinstruct", DataType::Utf8View, false),
        Field::new("l_shipmode", DataType::Utf8View, false),
        Field::new("l_comment", DataType::Utf8View, false),
    ]))
}

fn lineitem_db(files: &[&[LineitemRow]]) -> TestDb {
    let schema = lineitem_schema();
    let batches = files
        .iter()
        .map(|items| {
            let n = items.len();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![1; n])) as ArrayRef,
                    Arc::new(Int64Array::from(vec![1; n])),
                    Arc::new(Int64Array::from(vec![1; n])),
                    Arc::new(Int32Array::from(vec![1; n])),
                    dec128(items.iter().map(|r| r.quantity).collect(), 15, 2),
                    dec128(items.iter().map(|r| r.extendedprice).collect(), 15, 2),
                    dec128(items.iter().map(|r| r.discount).collect(), 15, 2),
                    dec128(items.iter().map(|r| r.tax).collect(), 15, 2),
                    Arc::new(StringViewArray::from(
                        items.iter().map(|r| r.returnflag).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringViewArray::from(
                        items.iter().map(|r| r.linestatus).collect::<Vec<_>>(),
                    )),
                    Arc::new(Date32Array::from(
                        items.iter().map(|r| r.shipdate).collect::<Vec<_>>(),
                    )),
                    Arc::new(Date32Array::from(vec![date(1994, 1, 1); n])),
                    Arc::new(Date32Array::from(vec![date(1994, 1, 2); n])),
                    Arc::new(StringViewArray::from(vec!["NONE"; n])),
                    Arc::new(StringViewArray::from(vec!["AIR"; n])),
                    Arc::new(StringViewArray::from(vec![""; n])),
                ],
            )
            .unwrap()
        })
        .collect();
    TestDb::from_batches("lineitem", batches)
}

fn rows(result: &QueryResult) -> Vec<String> {
    let mut out = Vec::new();
    for batch in &result.batches {
        assert_eq!(batch.schema(), result.schema);
        for r in 0..batch.num_rows() {
            let cells: Vec<String> = batch
                .columns()
                .iter()
                .map(|col| {
                    if col.is_null(r) {
                        "NULL".to_string()
                    } else {
                        array_value_to_string(col, r).unwrap()
                    }
                })
                .collect();
            out.push(cells.join(", "));
        }
    }
    out
}

fn sorted_rows(result: &QueryResult) -> Vec<String> {
    let mut out = rows(result);
    out.sort();
    out
}

fn row_count(result: &QueryResult) -> usize {
    result.batches.iter().map(RecordBatch::num_rows).sum()
}

#[test]
fn select_without_from_is_not_supported() {
    let engine = empty_engine();
    assert!(matches!(
        engine.sql("SELECT 1"),
        Err(EngineError::NotSupported(_))
    ));
}

#[test]
fn invalid_sql_is_a_parse_error() {
    let engine = empty_engine();
    assert!(matches!(engine.sql("selec 1"), Err(EngineError::Parse(_))));
}

#[test]
fn select_star_subsets_and_reordered_columns() {
    let db = orders_db();

    let all = db.query("SELECT * FROM orders");
    assert_eq!(all.schema.fields().len(), 6);
    assert_eq!(row_count(&all), 5);

    let reordered = db.query("SELECT status AS st, id FROM orders WHERE id <= 2");
    assert_eq!(reordered.schema.field(0).name(), "st");
    assert_eq!(reordered.schema.field(1).name(), "id");
    assert_eq!(sorted_rows(&reordered), vec!["NULL, 2", "open, 1"]);
}

#[test]
fn decimal_arithmetic_and_int32_cast() {
    let db = orders_db();
    assert_eq!(
        db.sorted_rows(
            "SELECT id, price * (1 - discount) AS net, qty + id AS total \
             FROM orders WHERE id IN (1, 4)",
        ),
        vec!["1, 9.5000, 11", "4, 32.0000, 34"]
    );
}

#[test]
fn date_between_in_is_null_and_or_with_nulls() {
    let db = orders_db();

    assert_eq!(
        db.sorted_rows(
            "SELECT id FROM orders \
             WHERE shipdate >= date '1994-01-01' \
               AND shipdate < date '1994-01-01' + interval '1' year",
        ),
        vec!["1", "4"]
    );
    assert_eq!(
        db.sorted_rows("SELECT id FROM orders WHERE qty BETWEEN 10 AND 30"),
        vec!["1", "2", "4"]
    );
    assert_eq!(
        db.sorted_rows("SELECT id FROM orders WHERE status IN ('open', 'closed')"),
        vec!["1", "4", "5"]
    );
    assert_eq!(
        db.sorted_rows("SELECT id FROM orders WHERE status IS NULL"),
        vec!["2"]
    );
    // Row 2 has status = NULL, so `status = 'open' OR id = 2` is `NULL OR true` = true.
    assert_eq!(
        db.sorted_rows("SELECT id FROM orders WHERE status = 'open' OR id = 2"),
        vec!["1", "2", "5"]
    );
}

#[test]
fn limit_and_offset_across_multiple_files() {
    let db = orders_db();
    let valid = ["1", "2", "3", "4", "5"];

    db.assert_unordered_limit("SELECT id FROM orders LIMIT 3", 3, &valid);
    db.assert_unordered_limit("SELECT id FROM orders LIMIT 2 OFFSET 2", 2, &valid);
    db.assert_unordered_limit("SELECT id FROM orders OFFSET 3", 2, &valid);
}

#[test]
fn limit_zero_and_empty_filter_keep_schema() {
    let db = orders_db();

    let lim0 = db.query("SELECT id, status AS st FROM orders LIMIT 0");
    assert_eq!(row_count(&lim0), 0);
    assert_eq!(lim0.schema.field(0).name(), "id");
    assert_eq!(lim0.schema.field(1).name(), "st");

    let none = db.query("SELECT id, status FROM orders WHERE id < 0");
    assert_eq!(row_count(&none), 0);
    assert_eq!(none.schema.fields().len(), 2);
}

#[test]
fn arithmetic_overflow_returns_execution_error() {
    let db = orders_db();
    // Row 3 has qty = i32::MAX; adding 1 overflows Int32.
    db.assert_execution_error("SELECT qty + 1 FROM orders WHERE id = 3");
}

#[test]
fn ungrouped_aggregates_on_populated_empty_and_limit_zero() {
    let db = orders_db();

    // Rows 1..4: discount has 3 non-nulls; prices = 10 + 25 + 5 + 40 = 80.00 (avg 20); avg(id) = 2.5.
    assert_eq!(
        db.sorted_rows(
            "SELECT COUNT(*), COUNT(discount), SUM(price), MIN(price), MAX(price), \
             AVG(price), AVG(id) FROM orders WHERE id <= 4",
        ),
        vec!["4, 3, 80.00, 5.00, 40.00, 20.0, 2.5"]
    );
    assert_eq!(
        db.sorted_rows(
            "SELECT COUNT(*), COUNT(discount), SUM(price), MIN(price), MAX(price), AVG(price) \
             FROM orders WHERE id < 0",
        ),
        vec!["0, 0, NULL, NULL, NULL, NULL"]
    );

    let lim0 = db.query("SELECT COUNT(*) AS cnt FROM orders LIMIT 0");
    assert_eq!(row_count(&lim0), 0);
    assert_eq!(lim0.schema.field(0).name(), "cnt");
}

#[test]
fn grouped_aggregates_composite_keys_expressions_and_limit() {
    let db = orders_db();

    assert_eq!(
        db.sorted_rows("SELECT status, COUNT(*), SUM(id) FROM orders GROUP BY status"),
        vec!["NULL, 1, 2", "closed, 1, 4", "hold, 1, 3", "open, 2, 6"]
    );
    assert_eq!(
        db.sorted_rows("SELECT status FROM orders GROUP BY status"),
        vec!["NULL", "closed", "hold", "open"]
    );
    // Composite key merges ("open", true) across file 1 (row 1) and file 2 (row 5).
    assert_eq!(
        db.sorted_rows(
            "SELECT status, price >= 10, COUNT(*) FROM orders GROUP BY status, price >= 10"
        ),
        vec![
            "NULL, true, 1",
            "closed, true, 1",
            "hold, false, 1",
            "open, true, 2",
        ]
    );
    assert_eq!(
        db.sorted_rows(
            "SELECT id + 1 AS next_id, COUNT(*) FROM orders WHERE id <= 3 GROUP BY id + 1"
        ),
        vec!["2, 1", "3, 1", "4, 1"]
    );

    let valid = ["NULL, 1", "closed, 1", "hold, 1", "open, 2"];
    db.assert_unordered_limit(
        "SELECT status, COUNT(*) FROM orders GROUP BY status LIMIT 2 OFFSET 1",
        2,
        &valid,
    );
}

#[test]
fn scalar_aggregate_args_and_post_aggregate_projections() {
    let db = orders_db();
    assert_eq!(
        db.sorted_rows(
            "SELECT COUNT(1) AS c1, SUM(1) AS s1, SUM(id) + 1 AS plus_one, COUNT(*) * 2 AS doubled \
             FROM orders",
        ),
        vec!["5, 5, 16, 10"]
    );
}

#[test]
fn sum_overflow_on_int64_and_decimal128_returns_execution_error() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("big_int", DataType::Int64, false),
        Field::new("big_dec", DataType::Decimal128(38, 2), false),
    ]));
    let max_38: i128 = 10_i128.pow(38) - 1;
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![i64::MAX, 1])) as ArrayRef,
            dec128(vec![max_38, 1], 38, 2),
        ],
    )
    .unwrap();
    let db = TestDb::from_batches("big", vec![batch]);

    db.assert_execution_error("SELECT SUM(big_int) FROM big");
    db.assert_execution_error("SELECT SUM(big_dec) FROM big");
}

const TPCH_Q6_SQL: &str = "SELECT SUM(l_extendedprice * l_discount) AS revenue \
     FROM lineitem \
     WHERE l_shipdate >= DATE '1994-01-01' \
       AND l_shipdate < DATE '1994-01-01' + INTERVAL '1' YEAR \
       AND l_discount BETWEEN 0.06 - 0.01 AND 0.06 + 0.01 \
       AND l_quantity < 24";

#[test]
fn tpch_q6_returns_exact_decimal_revenue() {
    let db = lineitem_db(&[
        &[
            LineitemRow {
                shipdate: date(1994, 1, 1),
                discount: 5,
                quantity: 2300,
                extendedprice: 10000,
                ..Default::default()
            },
            LineitemRow {
                shipdate: date(1993, 12, 31),
                discount: 6,
                quantity: 1000,
                extendedprice: 50000,
                ..Default::default()
            },
            LineitemRow {
                shipdate: date(1994, 6, 15),
                discount: 8,
                quantity: 1000,
                extendedprice: 50000,
                ..Default::default()
            },
        ],
        &[
            LineitemRow {
                shipdate: date(1994, 12, 31),
                discount: 7,
                quantity: 1250,
                extendedprice: 20050,
                ..Default::default()
            },
            LineitemRow {
                shipdate: date(1995, 1, 1),
                discount: 6,
                quantity: 500,
                extendedprice: 50000,
                ..Default::default()
            },
            LineitemRow {
                shipdate: date(1994, 7, 4),
                discount: 6,
                quantity: 2400,
                extendedprice: 50000,
                ..Default::default()
            },
        ],
    ]);

    let res = db.query(TPCH_Q6_SQL);
    assert_eq!(res.schema.field(0).name(), "revenue");
    assert_eq!(
        res.schema.field(0).data_type(),
        &DataType::Decimal128(38, 4)
    );
    assert_eq!(sorted_rows(&res), vec!["19.0350"]);
}

#[test]
fn order_by_asc_desc_and_null_placement_across_types() {
    let orders = orders_db();
    let mixed = bool_float_db();

    let cases: &[(&TestDb, &str, &str, &[&str])] = &[
        (&orders, "orders", "id", &["1", "2", "3", "4", "5"]),
        (
            &orders,
            "orders",
            "qty",
            &["10", "20", "30", "40", "2147483647"],
        ),
        (
            &orders,
            "orders",
            "discount",
            &["0.00", "0.05", "0.10", "0.20", "NULL"],
        ),
        (
            &orders,
            "orders",
            "shipdate",
            &[
                "1993-12-31",
                "1994-03-15",
                "1994-12-31",
                "1995-06-01",
                "NULL",
            ],
        ),
        (
            &orders,
            "orders",
            "status",
            &["closed", "hold", "open", "open", "NULL"],
        ),
        (&mixed, "mixed", "flag", &["false", "true", "true", "NULL"]),
        (&mixed, "mixed", "score", &["-1.25", "0.5", "2.5", "NULL"]),
    ];

    for (db, table, col, expected_asc) in cases {
        let expected_desc: Vec<&str> = expected_asc.iter().rev().copied().collect();
        assert_eq!(
            db.ordered_rows(&format!("SELECT {col} FROM {table} ORDER BY {col}")),
            *expected_asc
        );
        assert_eq!(
            db.ordered_rows(&format!("SELECT {col} FROM {table} ORDER BY {col} ASC")),
            *expected_asc
        );
        assert_eq!(
            db.ordered_rows(&format!("SELECT {col} FROM {table} ORDER BY {col} DESC")),
            expected_desc
        );
    }
}

#[test]
fn order_by_multi_key_aliases_ordinals_expressions_and_empty() {
    let db = orders_db();

    assert_eq!(
        db.ordered_rows("SELECT status, id FROM orders ORDER BY status, id DESC"),
        vec!["closed, 4", "hold, 3", "open, 5", "open, 1", "NULL, 2"]
    );

    assert_eq!(
        db.ordered_rows("SELECT id, price AS p FROM orders ORDER BY p DESC"),
        vec!["4, 40.00", "2, 25.00", "5, 15.00", "1, 10.00", "3, 5.00"]
    );
    assert_eq!(
        db.ordered_rows("SELECT id, price FROM orders ORDER BY 2 ASC"),
        vec!["3, 5.00", "1, 10.00", "5, 15.00", "2, 25.00", "4, 40.00"]
    );

    assert_eq!(
        db.ordered_rows("SELECT id, qty FROM orders WHERE id <> 3 ORDER BY id + qty DESC"),
        vec!["5, 40", "4, 30", "2, 20", "1, 10"]
    );

    let empty = db.query("SELECT id, status AS st FROM orders WHERE id < 0 ORDER BY id DESC");
    assert_eq!(row_count(&empty), 0);
    assert_eq!(empty.schema.field(0).name(), "id");
    assert_eq!(empty.schema.field(1).name(), "st");
}

#[test]
fn order_by_limit_and_offset_variants() {
    let db = orders_db();

    assert_eq!(
        db.ordered_rows("SELECT id, price FROM orders ORDER BY price DESC LIMIT 3"),
        vec!["4, 40.00", "2, 25.00", "5, 15.00"]
    );
    assert_eq!(
        db.ordered_rows("SELECT id, price FROM orders ORDER BY price ASC LIMIT 2 OFFSET 2"),
        vec!["5, 15.00", "2, 25.00"]
    );
    assert_eq!(
        db.ordered_rows("SELECT id FROM orders ORDER BY id ASC OFFSET 3"),
        vec!["4", "5"]
    );

    let lim0 = db.query("SELECT id AS pid, price FROM orders ORDER BY price LIMIT 0");
    assert_eq!(row_count(&lim0), 0);
    assert_eq!(lim0.schema.field(0).name(), "pid");
    assert_eq!(lim0.schema.field(1).name(), "price");

    let beyond = db.query("SELECT id FROM orders ORDER BY id LIMIT 3 OFFSET 10");
    assert_eq!(row_count(&beyond), 0);
}

#[test]
fn group_by_with_order_by_runs_multi_pipeline() {
    let db = orders_db();

    assert_eq!(
        db.ordered_rows(
            "SELECT status, COUNT(*) AS cnt, SUM(price) AS total \
             FROM orders \
             GROUP BY status \
             ORDER BY total DESC, status ASC",
        ),
        vec![
            "closed, 1, 40.00",
            "open, 2, 25.00",
            "NULL, 1, 25.00",
            "hold, 1, 5.00",
        ]
    );
}

#[test]
fn tpch_q1_returns_exact_ordered_aggregates() {
    let db = lineitem_db(&[
        &[
            LineitemRow {
                returnflag: "N",
                linestatus: "O",
                quantity: 1000,
                extendedprice: 10000,
                discount: 10,
                tax: 5,
                shipdate: date(1998, 9, 2),
            },
            LineitemRow {
                returnflag: "A",
                linestatus: "F",
                quantity: 2000,
                extendedprice: 20000,
                discount: 5,
                tax: 8,
                shipdate: date(1998, 1, 15),
            },
            LineitemRow {
                returnflag: "N",
                linestatus: "O",
                quantity: 9900,
                extendedprice: 99900,
                discount: 0,
                tax: 0,
                shipdate: date(1998, 9, 3),
            },
        ],
        &[
            LineitemRow {
                returnflag: "R",
                linestatus: "F",
                quantity: 400,
                extendedprice: 5000,
                discount: 20,
                tax: 0,
                shipdate: date(1997, 6, 1),
            },
            LineitemRow {
                returnflag: "A",
                linestatus: "F",
                quantity: 4000,
                extendedprice: 40000,
                discount: 15,
                tax: 4,
                shipdate: date(1998, 8, 20),
            },
        ],
    ]);

    assert_eq!(
        db.ordered_rows(
            "SELECT \
                l_returnflag, \
                l_linestatus, \
                SUM(l_quantity) AS sum_qty, \
                SUM(l_extendedprice) AS sum_base_price, \
                SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price, \
                SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge, \
                AVG(l_quantity) AS avg_qty, \
                AVG(l_extendedprice) AS avg_price, \
                AVG(l_discount) AS avg_disc, \
                COUNT(*) AS count_order \
             FROM lineitem \
             WHERE l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY \
             GROUP BY l_returnflag, l_linestatus \
             ORDER BY l_returnflag, l_linestatus",
        ),
        vec![
            "A, F, 60.00, 600.00, 530.0000, 558.800000, 30.0, 300.0, 0.1, 2",
            "N, O, 10.00, 100.00, 90.0000, 94.500000, 10.0, 100.0, 0.1, 1",
            "R, F, 4.00, 50.00, 40.0000, 40.000000, 4.0, 50.0, 0.2, 1",
        ]
    );
}

#[test]
fn explain_shows_folding_pruning_and_scan_pushdown() {
    let narrow_schema = Arc::new(Schema::new(vec![
        Field::new("big", DataType::Int64, false),
        Field::new("small", DataType::Int32, false),
        Field::new("label", DataType::Utf8View, true),
    ]));
    let engine = schema_engine(&[
        ("orders", orders_schema()),
        ("lineitem", lineitem_schema()),
        ("narrow", narrow_schema),
    ]);

    let q6 = engine.explain(TPCH_Q6_SQL).unwrap();
    assert!(q6.contains("Scan: lineitem [l_quantity, l_extendedprice, l_discount, l_shipdate]"));
    assert!(q6.contains(
        "Scan(lineitem, cols=[l_quantity, l_extendedprice, l_discount, l_shipdate], \
         filter=[l_shipdate >= date '1994-01-01' AND l_shipdate < date '1995-01-01' \
         AND l_discount >= 0.05 AND l_discount <= 0.07 AND l_quantity < 24.00])"
    ));

    let q1 = engine
        .explain(
            "SELECT l_returnflag, l_linestatus, SUM(l_quantity) AS sum_qty \
             FROM lineitem \
             WHERE l_shipdate <= DATE '1998-12-01' - INTERVAL '90' DAY \
             GROUP BY l_returnflag, l_linestatus \
             ORDER BY l_returnflag, l_linestatus",
        )
        .unwrap();
    assert!(q1.contains(
        "Scan(lineitem, cols=[l_quantity, l_returnflag, l_linestatus, l_shipdate], \
         filter=[l_shipdate <= date '1998-09-02'])"
    ));

    let count_star = engine.explain("SELECT COUNT(*) FROM narrow").unwrap();
    assert!(count_star.contains("Scan(narrow, cols=[small])"));

    let select_star = engine.explain("SELECT * FROM orders").unwrap();
    assert!(select_star.contains("Scan(orders)"));
    assert!(!select_star.contains("cols=["));

    let limit_push = engine
        .explain("SELECT status FROM orders LIMIT 2 OFFSET 1")
        .unwrap();
    assert!(limit_push.contains("Scan(orders, cols=[status], limit=3)"));
}

#[test]
fn fallible_expressions_under_false_and_constant_overflow_match_optimizer_on_off() {
    let db = orders_db();
    // Row 3 has qty = i32::MAX; `qty + 1 > 0 AND false` must still error instead of folding to false.
    db.assert_execution_error("SELECT id FROM orders WHERE qty + 1 > 0 AND false");
    // Constant Int64 overflow must stay unfolded and error identically with optimizer on and off.
    db.assert_execution_error("SELECT 9223372036854775807 + 1 FROM orders");
}

#[test]
fn tick_bars_time_bucket_interval_folding_and_scan_pushdown() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("price", DataType::Decimal128(10, 2), false),
        Field::new("qty", DataType::Int64, false),
    ]));
    let parse_ts = |s: &str| {
        chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S%.f")
            .unwrap()
            .and_utc()
            .timestamp_nanos_opt()
            .unwrap()
    };
    let make_batch = |rows: &[(&str, &str, i128, i64)]| {
        let symbols = StringViewArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>());
        let ts =
            TimestampNanosecondArray::from(rows.iter().map(|r| parse_ts(r.1)).collect::<Vec<_>>());
        let prices = dec128(rows.iter().map(|r| r.2).collect(), 10, 2);
        let qtys = Int64Array::from(rows.iter().map(|r| r.3).collect::<Vec<_>>());
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(symbols) as ArrayRef,
                Arc::new(ts) as ArrayRef,
                prices,
                Arc::new(qtys) as ArrayRef,
            ],
        )
        .unwrap()
    };

    // File 1 is before the query window (pruned by storage); File 2 spans the 5-minute window.
    let db = TestDb::from_batches(
        "ticks",
        vec![
            make_batch(&[
                ("AAPL", "2026-01-01 09:25:00.000", 18000, 10),
                ("MSFT", "2026-01-01 09:29:59.999999999", 40000, 20),
            ]),
            make_batch(&[
                ("AAPL", "2026-01-01 09:30:05.100", 18100, 5),
                ("AAPL", "2026-01-01 09:30:45.900", 18250, 15),
                ("AAPL", "2026-01-01 09:31:10.000", 18050, 8),
                ("MSFT", "2026-01-01 09:30:30.000", 40100, 12),
                ("AAPL", "2026-01-01 09:35:00.000", 19000, 100),
            ]),
        ],
    );

    let sql = "SELECT symbol, time_bucket('1m', ts) AS bar, \
                      MIN(price), MAX(price), SUM(qty), COUNT(*), MIN(ts), MAX(ts) \
               FROM ticks \
               WHERE ts >= TIMESTAMP '2026-01-01 09:30:00' \
                 AND ts < TIMESTAMP '2026-01-01 09:30:00' + INTERVAL '5' MINUTE \
               GROUP BY symbol, time_bucket('1m', ts) \
               ORDER BY symbol, bar";

    assert_eq!(
        db.ordered_rows(sql),
        vec![
            "AAPL, 2026-01-01T09:30:00, 181.00, 182.50, 20, 2, 2026-01-01T09:30:05.100, 2026-01-01T09:30:45.900",
            "AAPL, 2026-01-01T09:31:00, 180.50, 180.50, 8, 1, 2026-01-01T09:31:10, 2026-01-01T09:31:10",
            "MSFT, 2026-01-01T09:30:00, 401.00, 401.00, 12, 1, 2026-01-01T09:30:30, 2026-01-01T09:30:30",
        ]
    );

    let plan = db.engine.explain(sql).unwrap();
    assert!(
        plan.contains(
            "filter=[ts >= timestamp '2026-01-01 09:30:00.000000000' AND ts < timestamp '2026-01-01 09:35:00.000000000']"
        ),
        "expected folded timestamp scan pushdown in:\n{plan}"
    );
}
