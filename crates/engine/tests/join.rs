use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use arrow::util::display::array_value_to_string;
use engine::catalog::MemoryCatalog;
use engine::{Engine, QueryResult};
use storage::runtime::StorageRuntime;
use storage::table::Snapshot;
use storage::write::write_tablefile;

struct JoinDb {
    runtime: Arc<StorageRuntime>,
    catalog: MemoryCatalog,
    next_file_id: u64,
    dir: tempfile::TempDir,
}

impl JoinDb {
    fn new() -> Self {
        Self {
            runtime: Arc::new(StorageRuntime::new(4).unwrap()),
            catalog: MemoryCatalog::new(),
            next_file_id: 1,
            dir: tempfile::tempdir().unwrap(),
        }
    }

    fn register(&mut self, name: &str, schema: SchemaRef, batches: Vec<RecordBatch>) {
        self.register_sorted(name, schema, batches, &[]);
    }

    fn register_sorted(
        &mut self,
        name: &str,
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
        sort_key: &[&str],
    ) {
        let mut snap = if batches.is_empty() {
            Snapshot::empty(schema)
        } else {
            let files: Vec<_> = batches
                .into_iter()
                .map(|batch| {
                    let id = self.next_file_id;
                    self.next_file_id += 1;
                    write_tablefile(&self.runtime, self.dir.path(), id, batch).unwrap()
                })
                .collect();
            Snapshot::from_files(0, schema, files)
        };
        if !sort_key.is_empty() {
            snap.sort_key = sort_key.iter().map(|s| (*s).to_owned()).collect();
        }
        self.catalog.register(name, snap);
    }

    fn finish(self) -> FinishedDb {
        let catalog = Arc::new(self.catalog);
        let make = |threads: usize, opt: bool, rf: bool| {
            let mut engine =
                Engine::new(self.runtime.clone(), catalog.clone()).with_threads(threads);
            if !opt {
                engine = engine.without_optimizer();
            }
            if !rf {
                engine = engine.without_runtime_filters();
            }
            engine
        };
        FinishedDb {
            engines: vec![
                ("1T/opt/rf", make(1, true, true)),
                ("4T/opt/rf", make(4, true, true)),
                ("4T/no_opt/rf", make(4, false, true)),
                ("4T/opt/no_rf", make(4, true, false)),
                ("1T/no_opt/no_rf", make(1, false, false)),
            ],
            _dir: self.dir,
        }
    }
}

struct FinishedDb {
    engines: Vec<(&'static str, Engine)>,
    _dir: tempfile::TempDir,
}

impl FinishedDb {
    fn run_all(&self, sql: &str, mut check: impl FnMut(&str, Vec<String>)) -> SchemaRef {
        let mut baseline_schema: Option<SchemaRef> = None;
        for (label, engine) in &self.engines {
            let result = engine
                .sql(sql)
                .unwrap_or_else(|e| panic!("[{label}] failed for `{sql}`: {e}"));
            if let Some(ref schema) = baseline_schema {
                assert_eq!(
                    &result.schema, schema,
                    "[{label}] schema mismatch for `{sql}`"
                );
            } else {
                baseline_schema = Some(result.schema.clone());
            }
            check(label, format_rows(&result));
        }
        baseline_schema.expect("at least one engine")
    }

    fn assert_unordered(&self, sql: &str, expected: &[&str]) -> SchemaRef {
        self.assert_query(sql, expected, false)
    }

    fn assert_ordered(&self, sql: &str, expected: &[&str]) -> SchemaRef {
        self.assert_query(sql, expected, true)
    }

    fn assert_query(&self, sql: &str, expected: &[&str], ordered: bool) -> SchemaRef {
        let mut expected_rows: Vec<String> = expected.iter().map(|s| (*s).to_owned()).collect();
        if !ordered {
            expected_rows.sort();
        }
        self.run_all(sql, |label, mut got| {
            if !ordered {
                got.sort();
            }
            assert_eq!(got, expected_rows, "[{label}] result mismatch for `{sql}`");
        })
    }

    fn assert_unordered_limit(&self, sql: &str, expected_count: usize, superset: &[&str]) {
        let mut max_counts: HashMap<&str, usize> = HashMap::new();
        for &row in superset {
            *max_counts.entry(row).or_insert(0) += 1;
        }
        self.run_all(sql, |label, got| {
            assert_eq!(
                got.len(),
                expected_count,
                "[{label}] expected {expected_count} rows for `{sql}`"
            );
            let mut got_counts: HashMap<&str, usize> = HashMap::new();
            for row in &got {
                *got_counts.entry(row.as_str()).or_insert(0) += 1;
            }
            for (row, count) in got_counts {
                let allowed = max_counts.get(row).copied().unwrap_or(0);
                assert!(
                    count <= allowed,
                    "[{label}] row {row} appeared {count} times, max allowed {allowed}"
                );
            }
        });
    }
}

fn format_rows(result: &QueryResult) -> Vec<String> {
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

fn schema(fields: &[(&str, DataType, bool)]) -> SchemaRef {
    Arc::new(Schema::new(
        fields
            .iter()
            .map(|(name, dt, nullable)| Field::new(*name, dt.clone(), *nullable))
            .collect::<Vec<_>>(),
    ))
}

fn nullabilities(schema: &SchemaRef) -> Vec<bool> {
    schema.fields().iter().map(|f| f.is_nullable()).collect()
}

fn rows_i64_oi64_ostr(s: &SchemaRef, rows: &[(i64, Option<i64>, Option<&str>)]) -> RecordBatch {
    RecordBatch::try_new(
        s.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.1))) as ArrayRef,
            Arc::new(StringViewArray::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

fn rows_i64_oi32_ostr(s: &SchemaRef, rows: &[(i64, Option<i32>, Option<&str>)]) -> RecordBatch {
    RecordBatch::try_new(
        s.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(Int32Array::from_iter(rows.iter().map(|r| r.1))) as ArrayRef,
            Arc::new(StringViewArray::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

fn rows_i64_oi64(s: &SchemaRef, rows: &[(i64, Option<i64>)]) -> RecordBatch {
    RecordBatch::try_new(
        s.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.1))) as ArrayRef,
        ],
    )
    .unwrap()
}

fn rows_i64_oi64_oi64(s: &SchemaRef, rows: &[(i64, Option<i64>, Option<i64>)]) -> RecordBatch {
    RecordBatch::try_new(
        s.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.1))) as ArrayRef,
            Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.2))) as ArrayRef,
        ],
    )
    .unwrap()
}

fn rows_i64_oi64_i64(s: &SchemaRef, rows: &[(i64, Option<i64>, i64)]) -> RecordBatch {
    RecordBatch::try_new(
        s.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.1))) as ArrayRef,
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))) as ArrayRef,
        ],
    )
    .unwrap()
}

fn rows_i64_str(s: &SchemaRef, rows: &[(i64, &str)]) -> RecordBatch {
    RecordBatch::try_new(
        s.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(StringViewArray::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

#[test]
fn all_join_types_with_nulls_duplicates_nullability_and_where_filters() {
    let l_s = schema(&[
        ("lid", DataType::Int64, false),
        ("k", DataType::Int64, true),
        ("ltag", DataType::Utf8View, true),
    ]);
    let r_s = schema(&[
        ("rid", DataType::Int64, false),
        ("k", DataType::Int64, true),
        ("rtag", DataType::Utf8View, true),
    ]);

    let mut db = JoinDb::new();
    db.register(
        "l",
        l_s.clone(),
        vec![
            rows_i64_oi64_ostr(
                &l_s,
                &[
                    (1, Some(10), Some("a")),
                    (2, Some(20), Some("b1")),
                    (3, Some(20), Some("b2")),
                ],
            ),
            rows_i64_oi64_ostr(&l_s, &[(4, Some(30), Some("c")), (5, None, Some("ln1"))]),
            rows_i64_oi64_ostr(&l_s, &[(6, Some(40), Some("d")), (7, None, Some("ln2"))]),
        ],
    );
    db.register(
        "r",
        r_s.clone(),
        vec![
            rows_i64_oi64_ostr(
                &r_s,
                &[(101, Some(10), Some("x")), (102, Some(20), Some("y1"))],
            ),
            rows_i64_oi64_ostr(
                &r_s,
                &[
                    (103, Some(20), Some("y2")),
                    (104, Some(20), Some("y3")),
                    (105, None, Some("rn")),
                ],
            ),
            rows_i64_oi64_ostr(
                &r_s,
                &[(106, Some(40), Some("z")), (107, Some(50), Some("only_r"))],
            ),
        ],
    );
    let db = db.finish();

    let matched = [
        "1|a|101|x",
        "2|b1|102|y1",
        "2|b1|103|y2",
        "2|b1|104|y3",
        "3|b2|102|y1",
        "3|b2|103|y2",
        "3|b2|104|y3",
        "6|d|106|z",
    ];
    let unmatched_left = ["4|c|NULL|NULL", "5|ln1|NULL|NULL", "7|ln2|NULL|NULL"];
    let unmatched_right = ["NULL|NULL|105|rn", "NULL|NULL|107|only_r"];
    let left_rows: Vec<&str> = matched.iter().chain(&unmatched_left).copied().collect();
    let right_rows: Vec<&str> = matched.iter().chain(&unmatched_right).copied().collect();
    let full_rows: Vec<&str> = matched
        .iter()
        .chain(&unmatched_left)
        .chain(&unmatched_right)
        .copied()
        .collect();

    for (join_sql, expected, expected_nulls) in [
        ("INNER JOIN", &matched[..], [false, true, false, true]),
        ("LEFT JOIN", &left_rows[..], [false, true, true, true]),
        ("RIGHT JOIN", &right_rows[..], [true, true, false, true]),
        ("FULL OUTER JOIN", &full_rows[..], [true, true, true, true]),
    ] {
        let out_schema = db.assert_unordered(
            &format!("SELECT l.lid, l.ltag, r.rid, r.rtag FROM l {join_sql} r ON l.k = r.k"),
            expected,
        );
        assert_eq!(nullabilities(&out_schema), expected_nulls, "{join_sql}");
    }

    for (sql, expected) in [
        (
            "SELECT l.lid, r.rid FROM l INNER JOIN r ON l.k = r.k WHERE r.rtag = 'x'",
            &["1|101"][..],
        ),
        (
            "SELECT l.lid, r.rid FROM l LEFT JOIN r ON l.k = r.k WHERE l.lid >= 4",
            &["4|NULL", "5|NULL", "6|106", "7|NULL"][..],
        ),
        (
            "SELECT l.lid, r.rid FROM l LEFT JOIN r ON l.k = r.k WHERE r.rid IS NULL",
            &["4|NULL", "5|NULL", "7|NULL"][..],
        ),
        (
            "SELECT l.lid, r.rid FROM l LEFT JOIN r ON l.k = r.k WHERE r.rid > 105",
            &["6|106"][..],
        ),
        (
            "SELECT l.lid, r.rid FROM l RIGHT JOIN r ON l.k = r.k WHERE r.rid >= 105",
            &["NULL|105", "6|106", "NULL|107"][..],
        ),
        (
            "SELECT l.lid, r.rid FROM l RIGHT JOIN r ON l.k = r.k WHERE l.lid IS NULL",
            &["NULL|105", "NULL|107"][..],
        ),
        (
            "SELECT l.lid, r.rid FROM l FULL OUTER JOIN r ON l.k = r.k WHERE l.lid >= 4",
            &["4|NULL", "5|NULL", "6|106", "7|NULL"][..],
        ),
        (
            "SELECT l.lid, r.rid FROM l FULL OUTER JOIN r ON l.k = r.k WHERE l.lid = 1 OR r.rid = 107",
            &["1|101", "NULL|107"][..],
        ),
        (
            "SELECT a.lid, b.lid FROM l a INNER JOIN l b ON a.k = b.k WHERE a.lid < b.lid",
            &["2|3"][..],
        ),
    ] {
        db.assert_unordered(sql, expected);
    }
}

#[test]
fn multi_column_keys_partial_nulls_coercion_and_expressions() {
    let l_i32_s = schema(&[
        ("lid", DataType::Int64, false),
        ("k1", DataType::Int32, true),
        ("k2", DataType::Utf8View, true),
    ]);
    let i64_s = schema(&[
        ("id", DataType::Int64, false),
        ("k1", DataType::Int64, true),
        ("k2", DataType::Utf8View, true),
    ]);

    let mut db = JoinDb::new();
    db.register(
        "l_i32",
        l_i32_s.clone(),
        vec![
            rows_i64_oi32_ostr(
                &l_i32_s,
                &[
                    (1, Some(1), Some("a")),
                    (2, Some(1), None),
                    (3, None, Some("a")),
                ],
            ),
            rows_i64_oi32_ostr(&l_i32_s, &[(4, None, None), (5, Some(2), Some("b"))]),
        ],
    );
    db.register(
        "l_i64",
        i64_s.clone(),
        vec![
            rows_i64_oi64_ostr(
                &i64_s,
                &[
                    (1, Some(1), Some("a")),
                    (2, Some(1), Some("a")),
                    (3, Some(1), None),
                ],
            ),
            rows_i64_oi64_ostr(&i64_s, &[(4, None, Some("a")), (5, Some(2), Some("b"))]),
        ],
    );
    db.register(
        "r",
        i64_s.clone(),
        vec![
            rows_i64_oi64_ostr(
                &i64_s,
                &[
                    (101, Some(1), Some("a")),
                    (102, Some(1), Some("a")),
                    (103, Some(1), None),
                ],
            ),
            rows_i64_oi64_ostr(
                &i64_s,
                &[
                    (104, None, Some("a")),
                    (105, None, None),
                    (106, Some(3), Some("c")),
                ],
            ),
        ],
    );
    let db = db.finish();

    for (join_sql, expected) in [
        ("INNER JOIN", &["1|101", "1|102", "2|101", "2|102"][..]),
        (
            "LEFT JOIN",
            &[
                "1|101", "1|102", "2|101", "2|102", "3|NULL", "4|NULL", "5|NULL",
            ][..],
        ),
        (
            "RIGHT JOIN",
            &[
                "1|101", "1|102", "2|101", "2|102", "NULL|103", "NULL|104", "NULL|105", "NULL|106",
            ][..],
        ),
        (
            "FULL JOIN",
            &[
                "1|101", "1|102", "2|101", "2|102", "3|NULL", "4|NULL", "5|NULL", "NULL|103",
                "NULL|104", "NULL|105", "NULL|106",
            ][..],
        ),
    ] {
        db.assert_unordered(
            &format!("SELECT l.id, r.id FROM l_i64 l {join_sql} r ON l.k1 = r.k1 AND l.k2 = r.k2"),
            expected,
        );
    }

    for (join_sql, expected) in [
        ("INNER JOIN", &["1|101", "1|102"][..]),
        (
            "LEFT JOIN",
            &["1|101", "1|102", "2|NULL", "3|NULL", "4|NULL", "5|NULL"][..],
        ),
        (
            "RIGHT JOIN",
            &[
                "1|101", "1|102", "NULL|103", "NULL|104", "NULL|105", "NULL|106",
            ][..],
        ),
        (
            "FULL OUTER JOIN",
            &[
                "1|101", "1|102", "2|NULL", "3|NULL", "4|NULL", "5|NULL", "NULL|103", "NULL|104",
                "NULL|105", "NULL|106",
            ][..],
        ),
    ] {
        db.assert_unordered(
            &format!("SELECT l.lid, r.id FROM l_i32 l {join_sql} r ON l.k1 = r.k1 AND l.k2 = r.k2"),
            expected,
        );
    }

    for sql in [
        "SELECT l.lid, r.id FROM l_i32 l INNER JOIN r ON l.k1 + 1 = r.k1",
        "SELECT l.lid, r.id FROM l_i32 l INNER JOIN r ON r.k1 = l.k1 + 1",
        "SELECT l.lid, r.id FROM l_i32 l INNER JOIN r ON l.k1 = r.k1 - 1",
    ] {
        db.assert_unordered(sql, &["5|106"]);
    }
}

#[test]
fn empty_and_all_null_key_tables_across_all_join_types() {
    let tbl_s = schema(&[("id", DataType::Int64, false), ("k", DataType::Int64, true)]);

    let mut db = JoinDb::new();
    db.register(
        "nonempty",
        tbl_s.clone(),
        vec![
            rows_i64_oi64(&tbl_s, &[(1, Some(10))]),
            rows_i64_oi64(&tbl_s, &[(2, None)]),
        ],
    );
    db.register(
        "all_null_k",
        tbl_s.clone(),
        vec![
            rows_i64_oi64(&tbl_s, &[(10, None)]),
            rows_i64_oi64(&tbl_s, &[(11, None)]),
        ],
    );
    db.register("empty_l", tbl_s.clone(), Vec::new());
    db.register("empty_r", tbl_s, Vec::new());
    let db = db.finish();

    for (join_sql, empty_l, empty_r, null_r, null_l) in [
        ("INNER JOIN", &[][..], &[][..], &[][..], &[][..]),
        (
            "LEFT JOIN",
            &[][..],
            &["1|NULL", "2|NULL"][..],
            &["1|NULL", "2|NULL"][..],
            &["10|NULL", "11|NULL"][..],
        ),
        (
            "RIGHT JOIN",
            &["NULL|1", "NULL|2"][..],
            &[][..],
            &["NULL|10", "NULL|11"][..],
            &["NULL|1", "NULL|2"][..],
        ),
        (
            "FULL OUTER JOIN",
            &["NULL|1", "NULL|2"][..],
            &["1|NULL", "2|NULL"][..],
            &["1|NULL", "2|NULL", "NULL|10", "NULL|11"][..],
            &["10|NULL", "11|NULL", "NULL|1", "NULL|2"][..],
        ),
    ] {
        db.assert_unordered(
            &format!("SELECT a.id, b.id FROM empty_l a {join_sql} nonempty b ON a.k = b.k"),
            empty_l,
        );
        db.assert_unordered(
            &format!("SELECT a.id, b.id FROM nonempty a {join_sql} empty_r b ON a.k = b.k"),
            empty_r,
        );
        db.assert_unordered(
            &format!("SELECT a.id, b.id FROM empty_l a {join_sql} empty_r b ON a.k = b.k"),
            &[],
        );
        db.assert_unordered(
            &format!("SELECT a.id, b.id FROM nonempty a {join_sql} all_null_k b ON a.k = b.k"),
            null_r,
        );
        db.assert_unordered(
            &format!("SELECT a.id, b.id FROM all_null_k a {join_sql} nonempty b ON a.k = b.k"),
            null_l,
        );
    }
}

#[test]
fn residual_on_predicates_preserve_unmatched_outer_rows() {
    let l_s = schema(&[
        ("lid", DataType::Int64, false),
        ("k", DataType::Int64, true),
        ("lv", DataType::Int64, true),
    ]);
    let r_s = schema(&[
        ("rid", DataType::Int64, false),
        ("k", DataType::Int64, true),
        ("rv", DataType::Int64, true),
    ]);

    let mut db = JoinDb::new();
    db.register(
        "l",
        l_s.clone(),
        vec![
            rows_i64_oi64_oi64(
                &l_s,
                &[
                    (1, Some(10), Some(5)),
                    (2, Some(10), Some(15)),
                    (3, Some(20), Some(5)),
                ],
            ),
            rows_i64_oi64_oi64(&l_s, &[(4, Some(30), None), (5, None, Some(100))]),
        ],
    );
    db.register(
        "r",
        r_s.clone(),
        vec![
            rows_i64_oi64_oi64(
                &r_s,
                &[(101, Some(10), Some(10)), (102, Some(10), Some(20))],
            ),
            rows_i64_oi64_oi64(
                &r_s,
                &[
                    (103, Some(20), Some(10)),
                    (104, Some(30), Some(1)),
                    (105, None, Some(0)),
                ],
            ),
        ],
    );
    let db = db.finish();

    for (join_sql, cond, expected) in [
        ("INNER JOIN", "l.lv > r.rv", &["2|101"][..]),
        (
            "LEFT JOIN",
            "l.lv > r.rv",
            &["1|NULL", "2|101", "3|NULL", "4|NULL", "5|NULL"][..],
        ),
        (
            "RIGHT JOIN",
            "l.lv > r.rv",
            &["2|101", "NULL|102", "NULL|103", "NULL|104", "NULL|105"][..],
        ),
        (
            "FULL OUTER JOIN",
            "l.lv > r.rv",
            &[
                "1|NULL", "2|101", "3|NULL", "4|NULL", "5|NULL", "NULL|102", "NULL|103",
                "NULL|104", "NULL|105",
            ][..],
        ),
        (
            "FULL OUTER JOIN",
            "l.lv < r.rv",
            &[
                "1|101", "1|102", "2|102", "3|103", "4|NULL", "5|NULL", "NULL|104", "NULL|105",
            ][..],
        ),
        (
            "LEFT JOIN",
            "l.lv > 10",
            &["1|NULL", "2|101", "2|102", "3|NULL", "4|NULL", "5|NULL"][..],
        ),
        (
            "LEFT JOIN",
            "r.rv > 10",
            &["1|102", "2|102", "3|NULL", "4|NULL", "5|NULL"][..],
        ),
        (
            "RIGHT JOIN",
            "r.rv > 10",
            &[
                "1|102", "2|102", "NULL|101", "NULL|103", "NULL|104", "NULL|105",
            ][..],
        ),
        (
            "RIGHT JOIN",
            "l.lv > 10",
            &["2|101", "2|102", "NULL|103", "NULL|104", "NULL|105"][..],
        ),
        (
            "FULL OUTER JOIN",
            "r.rv > 10",
            &[
                "1|102", "2|102", "3|NULL", "4|NULL", "5|NULL", "NULL|101", "NULL|103", "NULL|104",
                "NULL|105",
            ][..],
        ),
    ] {
        db.assert_unordered(
            &format!("SELECT l.lid, r.rid FROM l {join_sql} r ON l.k = r.k AND {cond}"),
            expected,
        );
    }
}

fn build_commerce_db() -> FinishedDb {
    let orders_s = schema(&[
        ("o_id", DataType::Int64, false),
        ("cust_id", DataType::Int64, true),
        ("amount", DataType::Int64, false),
    ]);
    let cust_s = schema(&[
        ("c_id", DataType::Int64, false),
        ("nation_id", DataType::Int64, true),
        ("tier", DataType::Int64, false),
    ]);
    let nation_s = schema(&[
        ("n_id", DataType::Int64, false),
        ("name", DataType::Utf8View, false),
    ]);

    let mut db = JoinDb::new();
    db.register_sorted(
        "orders",
        orders_s.clone(),
        vec![
            rows_i64_oi64_i64(
                &orders_s,
                &[(1, Some(10), 100), (2, Some(20), 200), (3, Some(30), 300)],
            ),
            rows_i64_oi64_i64(
                &orders_s,
                &[(4, Some(40), 400), (5, None, 500), (6, Some(10), 150)],
            ),
        ],
        &["o_id"],
    );
    db.register(
        "customers",
        cust_s.clone(),
        vec![
            rows_i64_oi64_i64(&cust_s, &[(10, Some(1), 1), (20, Some(2), 2)]),
            rows_i64_oi64_i64(&cust_s, &[(30, None, 3), (99, Some(1), 1)]),
        ],
    );
    db.register(
        "nations",
        nation_s.clone(),
        vec![
            rows_i64_str(&nation_s, &[(1, "US"), (2, "CA")]),
            rows_i64_str(&nation_s, &[(3, "JP")]),
        ],
    );
    db.finish()
}

#[test]
fn chained_three_way_joins_across_inner_and_outer_combinations() {
    let db = build_commerce_db();

    for (j1, j2, expected) in [
        (
            "INNER JOIN",
            "INNER JOIN",
            &["1|10|US", "2|20|CA", "6|10|US"][..],
        ),
        (
            "INNER JOIN",
            "LEFT JOIN",
            &["1|10|US", "2|20|CA", "3|30|NULL", "6|10|US"][..],
        ),
        (
            "INNER JOIN",
            "RIGHT JOIN",
            &["1|10|US", "2|20|CA", "6|10|US", "NULL|NULL|JP"][..],
        ),
        (
            "LEFT JOIN",
            "INNER JOIN",
            &["1|10|US", "2|20|CA", "6|10|US"][..],
        ),
        (
            "LEFT JOIN",
            "LEFT JOIN",
            &[
                "1|10|US",
                "2|20|CA",
                "3|30|NULL",
                "4|NULL|NULL",
                "5|NULL|NULL",
                "6|10|US",
            ][..],
        ),
        (
            "RIGHT JOIN",
            "LEFT JOIN",
            &["1|10|US", "2|20|CA", "3|30|NULL", "6|10|US", "NULL|99|US"][..],
        ),
        (
            "FULL OUTER JOIN",
            "RIGHT JOIN",
            &[
                "1|10|US",
                "2|20|CA",
                "6|10|US",
                "NULL|99|US",
                "NULL|NULL|JP",
            ][..],
        ),
    ] {
        db.assert_unordered(
            &format!(
                "SELECT o.o_id, c.c_id, n.name \
                 FROM orders o \
                 {j1} customers c ON o.cust_id = c.c_id \
                 {j2} nations n ON c.nation_id = n.n_id"
            ),
            expected,
        );
    }

    db.assert_unordered(
        "SELECT o.o_id, c.c_id, n.name \
         FROM orders o \
         INNER JOIN customers c ON o.cust_id = c.c_id AND o.amount > c.tier * 100 \
         INNER JOIN nations n ON c.nation_id = n.n_id \
         WHERE o.amount > 100",
        &["6|10|US"],
    );
}

#[test]
fn aggregates_order_by_and_limit_over_joins() {
    let db = build_commerce_db();

    db.assert_unordered(
        "SELECT n.name, COUNT(*), SUM(o.amount), MIN(o.o_id), MAX(o.o_id) \
         FROM orders o \
         LEFT JOIN customers c ON o.cust_id = c.c_id \
         LEFT JOIN nations n ON c.nation_id = n.n_id \
         GROUP BY n.name",
        &["US|2|250|1|6", "CA|1|200|2|2", "NULL|3|1200|3|5"],
    );
    db.assert_unordered(
        "SELECT COUNT(*), SUM(o.amount) \
         FROM orders o \
         INNER JOIN customers c ON o.cust_id = c.c_id \
         WHERE c.tier > 99",
        &["0|NULL"],
    );
    db.assert_ordered(
        "SELECT o.o_id, c.tier \
         FROM orders o \
         INNER JOIN customers c ON o.cust_id = c.c_id \
         ORDER BY o_id",
        &["1|1", "2|2", "3|3", "6|1"],
    );
    db.assert_ordered(
        "SELECT o.o_id AS oid, c.c_id AS cid \
         FROM orders o \
         FULL OUTER JOIN customers c ON o.cust_id = c.c_id \
         ORDER BY oid ASC",
        &[
            "1|10", "2|20", "3|30", "4|NULL", "5|NULL", "6|10", "NULL|99",
        ],
    );
    db.assert_ordered(
        "SELECT o.o_id AS oid, c.c_id AS cid \
         FROM orders o \
         FULL OUTER JOIN customers c ON o.cust_id = c.c_id \
         ORDER BY cid DESC, oid ASC \
         LIMIT 4 OFFSET 1",
        &["5|NULL", "NULL|99", "3|30", "2|20"],
    );
    let limit_zero_schema = db.assert_unordered(
        "SELECT o.o_id, c.c_id \
         FROM orders o \
         LEFT JOIN customers c ON o.cust_id = c.c_id \
         LIMIT 0",
        &[],
    );
    let field_names: Vec<&str> = limit_zero_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(field_names, vec!["o_id", "c_id"]);
    assert_eq!(nullabilities(&limit_zero_schema), vec![false, true]);

    db.assert_unordered_limit(
        "SELECT o.o_id, c.c_id \
         FROM orders o \
         LEFT JOIN customers c ON o.cust_id = c.c_id \
         LIMIT 3",
        3,
        &["1|10", "2|20", "3|30", "4|NULL", "5|NULL", "6|10"],
    );
}
