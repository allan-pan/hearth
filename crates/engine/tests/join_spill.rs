use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use engine::catalog::MemoryCatalog;
use engine::error::EngineError;
use engine::{Engine, QueryResult};
use storage::runtime::StorageRuntime;
use storage::table::Snapshot;
use storage::write::write_tablefile;

const ALL_JOINS: [(&str, bool); 4] = [
    ("INNER JOIN", true),
    ("LEFT JOIN", false),
    ("RIGHT JOIN", true),
    ("FULL OUTER JOIN", false),
];

struct PadBaseline {
    schema: SchemaRef,
    rows: Vec<(Option<i64>, Option<i64>)>,
}

struct SpillDb {
    runtime: Arc<StorageRuntime>,
    catalog: MemoryCatalog,
    next_file_id: u64,
    dir: tempfile::TempDir,
}

impl SpillDb {
    fn new() -> Self {
        Self {
            runtime: Arc::new(StorageRuntime::new(4).unwrap()),
            catalog: MemoryCatalog::new(),
            next_file_id: 1,
            dir: tempfile::tempdir().unwrap(),
        }
    }

    fn write_snapshot(&mut self, schema: SchemaRef, batches: Vec<RecordBatch>) -> Snapshot {
        if batches.is_empty() {
            return Snapshot::empty(schema);
        }
        let files: Vec<_> = batches
            .into_iter()
            .map(|batch| {
                let id = self.next_file_id;
                self.next_file_id += 1;
                write_tablefile(&self.runtime, self.dir.path(), id, batch).unwrap()
            })
            .collect();
        Snapshot::from_files(0, schema, files)
    }

    fn register(&mut self, name: &str, schema: SchemaRef, batches: Vec<RecordBatch>) {
        let snap = self.write_snapshot(schema, batches);
        self.catalog.register(name, snap);
    }

    fn register_snapshot(&mut self, name: &str, snap: Snapshot) {
        self.catalog.register(name, snap);
    }

    fn finish(self) -> FinishedSpillDb {
        FinishedSpillDb {
            runtime: self.runtime,
            catalog: Arc::new(self.catalog),
            _dir: self.dir,
        }
    }
}

struct FinishedSpillDb {
    runtime: Arc<StorageRuntime>,
    catalog: Arc<MemoryCatalog>,
    _dir: tempfile::TempDir,
}

impl FinishedSpillDb {
    fn engine(
        &self,
        threads: usize,
        memory_limit: Option<usize>,
        spill_dir: Option<&Path>,
        enable_rf: bool,
    ) -> Engine {
        let mut engine =
            Engine::new(self.runtime.clone(), self.catalog.clone()).with_threads(threads);
        if let Some(limit) = memory_limit {
            engine = engine.with_memory_limit(limit);
        }
        if let Some(dir) = spill_dir {
            engine = engine.with_spill_dir(dir);
        }
        if !enable_rf {
            engine = engine.without_runtime_filters();
        }
        engine
    }

    fn assert_requires_spill(&self, sql: &str, threads: usize, limit: usize, enable_rf: bool) {
        let tmp = tempfile::tempdir().unwrap();
        let blocker = tmp.path().join("not_a_directory");
        std::fs::write(&blocker, b"x").unwrap();
        let err = self
            .engine(threads, Some(limit), Some(&blocker), enable_rf)
            .sql(sql)
            .expect_err(&format!(
                "expected query to spill under {limit} B limit ({threads}T): `{sql}`"
            ));
        assert!(
            matches!(err, EngineError::Execution(ref msg) if msg.contains("spill I/O error")),
            "expected spill I/O error, got {err:?} for `{sql}`"
        );
    }

    fn assert_pad_parity(
        &self,
        sql: &str,
        left_width: usize,
        right_width: usize,
        configs: &[(&str, usize, usize, bool)],
    ) -> PadBaseline {
        let baseline = self.engine(1, None, None, true).sql(sql).unwrap();
        let expected = extract_id_pad_rows(&baseline, 'L', left_width, 'R', right_width);
        for &(label, threads, limit, rf) in configs {
            let spill_dir = tempfile::tempdir().unwrap();
            let res = self
                .engine(threads, Some(limit), Some(spill_dir.path()), rf)
                .sql(sql)
                .unwrap_or_else(|e| panic!("[{label}] failed for `{sql}`: {e}"));
            assert_eq!(res.schema, baseline.schema, "[{label}] schema mismatch");
            let got = extract_id_pad_rows(&res, 'L', left_width, 'R', right_width);
            assert_eq!(got, expected, "[{label}] row mismatch for `{sql}`");
            assert_spill_dir_empty(spill_dir.path());
        }
        PadBaseline {
            schema: baseline.schema,
            rows: expected,
        }
    }

    fn assert_limit_subset(
        &self,
        baseline: &PadBaseline,
        limit_sql: &str,
        expected_len: usize,
        left_width: usize,
        right_width: usize,
        limit: usize,
    ) {
        let mut allowed: HashMap<(Option<i64>, Option<i64>), usize> = HashMap::new();
        for &row in &baseline.rows {
            *allowed.entry(row).or_insert(0) += 1;
        }
        for threads in [1, 4] {
            let spill_dir = tempfile::tempdir().unwrap();
            let res = self
                .engine(threads, Some(limit), Some(spill_dir.path()), true)
                .sql(limit_sql)
                .unwrap_or_else(|e| panic!("[{threads}T] failed for `{limit_sql}`: {e}"));
            assert_eq!(
                res.schema, baseline.schema,
                "[{threads}T] limit schema mismatch"
            );
            let got = extract_id_pad_rows(&res, 'L', left_width, 'R', right_width);
            assert_eq!(got.len(), expected_len, "[{threads}T] `{limit_sql}`");
            let mut got_counts: HashMap<(Option<i64>, Option<i64>), usize> = HashMap::new();
            for row in got {
                *got_counts.entry(row).or_insert(0) += 1;
            }
            for (row, count) in got_counts {
                assert!(
                    count <= allowed.get(&row).copied().unwrap_or(0),
                    "[{threads}T] invalid row {row:?} for `{limit_sql}`"
                );
            }
            assert_spill_dir_empty(spill_dir.path());
        }
    }
}

fn assert_spill_dir_empty(dir: &Path) {
    let entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert!(
        entries.is_empty(),
        "expected spill directory to be empty after query completion, found {entries:?}"
    );
}

fn pad_schema(id_col: &str, val_col: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(id_col, DataType::Int64, false),
        Field::new("k", DataType::Int64, true),
        Field::new(val_col, DataType::Int64, true),
        Field::new("pad", DataType::Utf8View, false),
    ]))
}

fn pad_batch(schema: &SchemaRef, rows: &[(i64, Option<i64>, Option<i64>, String)]) -> RecordBatch {
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.1))) as ArrayRef,
            Arc::new(Int64Array::from_iter(rows.iter().map(|r| r.2))) as ArrayRef,
            Arc::new(StringViewArray::from(
                rows.iter().map(|r| r.3.as_str()).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap()
}

fn make_pad(prefix: char, id: i64, width: usize) -> String {
    let tag = format!("{prefix}{id:06}_");
    let fill = width.saturating_sub(tag.len());
    format!("{tag}{}", "p".repeat(fill))
}

fn assert_valid_pad(s: &str, prefix: char, id: i64, width: usize) {
    assert_eq!(s.len(), width);
    let bytes = s.as_bytes();
    assert_eq!(bytes[0], prefix as u8);
    let mut expected = [0u8; 7];
    let mut n = u64::try_from(id).expect("pad id must be non-negative");
    for slot in expected[..6].iter_mut().rev() {
        *slot = b'0' + (n % 10) as u8;
        n /= 10;
    }
    assert_eq!(n, 0, "pad id {id} exceeds 6 digits");
    expected[6] = b'_';
    assert_eq!(&bytes[1..8], &expected);
    assert!(bytes[8..].iter().all(|&b| b == b'p'));
}

fn extract_id_pad_rows(
    result: &QueryResult,
    left_prefix: char,
    left_width: usize,
    right_prefix: char,
    right_width: usize,
) -> Vec<(Option<i64>, Option<i64>)> {
    let mut rows = Vec::new();
    for batch in &result.batches {
        assert!(batch.num_rows() > 0, "unexpected empty output batch");
        assert_eq!(batch.schema(), result.schema);
        let lid = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let lpad = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        let rid = batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let rpad = batch
            .column(3)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            let l_opt = lid.is_valid(i).then(|| lid.value(i));
            let r_opt = rid.is_valid(i).then(|| rid.value(i));
            match l_opt {
                Some(id) => {
                    assert!(lpad.is_valid(i));
                    assert_valid_pad(lpad.value(i), left_prefix, id, left_width);
                }
                None => assert!(lpad.is_null(i)),
            }
            match r_opt {
                Some(id) => {
                    assert!(rpad.is_valid(i));
                    assert_valid_pad(rpad.value(i), right_prefix, id, right_width);
                }
                None => assert!(rpad.is_null(i)),
            }
            rows.push((l_opt, r_opt));
        }
    }
    rows.sort();
    rows
}

#[test]
fn tight_memory_limit_parity_across_all_join_types_and_residual_filter() {
    let l_schema = pad_schema("lid", "lv");
    let r_schema = pad_schema("rid", "rv");

    let l_rows: Vec<_> = (0..700i64)
        .map(|i| {
            let key = if i % 25 == 0 {
                None
            } else if i % 7 == 0 {
                Some(500 + (i % 15))
            } else {
                Some(i % 240)
            };
            let val = if i % 19 == 0 { None } else { Some(i % 100) };
            (i, key, val, make_pad('L', i, 256))
        })
        .collect();
    let r_rows: Vec<_> = (0..640i64)
        .map(|i| {
            let key = if i % 30 == 0 {
                None
            } else if i % 11 == 0 {
                Some(900 + (i % 20))
            } else {
                Some(i % 220)
            };
            let val = if i % 23 == 0 {
                None
            } else {
                Some((i * 3) % 100)
            };
            (i, key, val, make_pad('R', i, 512))
        })
        .collect();

    let mut db = SpillDb::new();
    db.register(
        "l",
        l_schema.clone(),
        l_rows
            .chunks(175)
            .map(|c| pad_batch(&l_schema, c))
            .collect(),
    );
    db.register(
        "r",
        r_schema.clone(),
        r_rows
            .chunks(160)
            .map(|c| pad_batch(&r_schema, c))
            .collect(),
    );
    let db = db.finish();

    let inner_sql = "SELECT l.lid, l.pad, r.rid, r.pad FROM l INNER JOIN r ON l.k = r.k";
    db.assert_requires_spill(inner_sql, 4, 64 * 1024, true);
    db.assert_requires_spill(inner_sql, 4, 256 * 1024, true);

    for (join_sql, allows_rf) in ALL_JOINS {
        let mut configs = vec![
            ("1T/64KiB/rf", 1, 64 * 1024, true),
            ("4T/64KiB/rf", 4, 64 * 1024, true),
            ("4T/256KiB/rf", 4, 256 * 1024, true),
        ];
        if allows_rf {
            configs.push(("4T/64KiB/no_rf", 4, 64 * 1024, false));
        }
        for residual in ["", " AND l.lv > r.rv"] {
            let sql = format!(
                "SELECT l.lid, l.pad, r.rid, r.pad FROM l {join_sql} r ON l.k = r.k{residual}"
            );
            let baseline = db.assert_pad_parity(&sql, 256, 512, &configs);
            assert!(!baseline.rows.is_empty(), "{sql}");
        }
    }
}

#[test]
fn spilled_null_key_build_rows_under_tight_memory_limit() {
    let l_schema = pad_schema("lid", "lv");
    let r_schema = pad_schema("rid", "rv");

    let l_rows: Vec<_> = (0..120i64)
        .map(|i| {
            let key = if i % 10 == 0 { None } else { Some(i % 60) };
            (i, key, Some(i), make_pad('L', i, 128))
        })
        .collect();
    let mut r_rows = Vec::with_capacity(580);
    for i in 0..500i64 {
        r_rows.push((i, None, Some(i), make_pad('R', i, 256)));
    }
    for i in 500..580i64 {
        r_rows.push((i, Some(i - 500), Some(i), make_pad('R', i, 256)));
    }

    let mut db = SpillDb::new();
    db.register(
        "l",
        l_schema.clone(),
        l_rows.chunks(60).map(|c| pad_batch(&l_schema, c)).collect(),
    );
    db.register(
        "r",
        r_schema.clone(),
        r_rows
            .chunks(145)
            .map(|c| pad_batch(&r_schema, c))
            .collect(),
    );
    let db = db.finish();

    for (join_sql, allows_rf) in ALL_JOINS {
        let expect_null_builds = if matches!(join_sql, "RIGHT JOIN" | "FULL OUTER JOIN") {
            500
        } else {
            0
        };
        let sql = format!("SELECT l.lid, l.pad, r.rid, r.pad FROM l {join_sql} r ON l.k = r.k");
        if expect_null_builds > 0 {
            db.assert_requires_spill(&sql, 4, 64 * 1024, true);
        }
        let mut configs = vec![
            ("1T/64KiB/rf", 1, 64 * 1024, true),
            ("4T/64KiB/rf", 4, 64 * 1024, true),
        ];
        if allows_rf {
            configs.push(("4T/64KiB/no_rf", 4, 64 * 1024, false));
        }
        let baseline = db.assert_pad_parity(&sql, 128, 256, &configs);
        let unmatched_build_nulls = baseline
            .rows
            .iter()
            .filter(|(l, r)| l.is_none() && r.is_some_and(|id| id < 500))
            .count();
        assert_eq!(unmatched_build_nulls, expect_null_builds, "{join_sql}");
    }
}

#[test]
fn single_key_skew_triggers_chunked_fallback_across_all_join_types() {
    let l_schema = pad_schema("lid", "lv");
    let r_schema = pad_schema("rid", "rv");

    let mut r_rows = Vec::with_capacity(835);
    for i in 0..800i64 {
        r_rows.push((i, Some(42), Some(i), make_pad('R', i, 640)));
    }
    for i in 800..825i64 {
        r_rows.push((i, Some(100 + (i - 800)), Some(50), make_pad('R', i, 640)));
    }
    for i in 825..835i64 {
        r_rows.push((i, None, Some(0), make_pad('R', i, 640)));
    }

    let mut l_bitset_rows = Vec::with_capacity(112);
    for idx in 0..72i64 {
        let val = match idx % 4 {
            0 => -1,
            1 => 25,
            2 => 380,
            _ => 795,
        };
        l_bitset_rows.push((idx, Some(42), Some(val), make_pad('L', idx, 128)));
    }
    for i in 72..97i64 {
        l_bitset_rows.push((i, Some(100 + (i - 72)), Some(55), make_pad('L', i, 128)));
    }
    for i in 97..107i64 {
        l_bitset_rows.push((i, Some(9_000 + i), Some(55), make_pad('L', i, 128)));
    }
    for i in 107..112i64 {
        l_bitset_rows.push((i, None, Some(55), make_pad('L', i, 128)));
    }

    let mut l_dense_rows = Vec::with_capacity(66);
    for id in 0..26i64 {
        l_dense_rows.push((id, Some(42), Some(id * 25), make_pad('L', id, 128)));
    }
    for i in 26..51i64 {
        l_dense_rows.push((i, Some(100 + (i - 26)), Some(55), make_pad('L', i, 128)));
    }
    for i in 51..61i64 {
        l_dense_rows.push((i, Some(9_000 + i), Some(55), make_pad('L', i, 128)));
    }
    for i in 61..66i64 {
        l_dense_rows.push((i, None, Some(55), make_pad('L', i, 128)));
    }

    let mut db = SpillDb::new();
    db.register(
        "l_bitset",
        l_schema.clone(),
        l_bitset_rows
            .chunks(28)
            .map(|c| pad_batch(&l_schema, c))
            .collect(),
    );
    db.register(
        "l_dense",
        l_schema.clone(),
        l_dense_rows
            .chunks(30)
            .map(|c| pad_batch(&l_schema, c))
            .collect(),
    );
    db.register(
        "r",
        r_schema.clone(),
        r_rows
            .chunks(210)
            .map(|c| pad_batch(&r_schema, c))
            .collect(),
    );
    let db = db.finish();

    db.assert_requires_spill(
        "SELECT l.lid, l.pad, r.rid, r.pad FROM l_bitset l INNER JOIN r ON l.k = r.k \
         AND l.lv >= r.rv AND l.lv < r.rv + 10",
        4,
        256 * 1024,
        true,
    );

    for (join_sql, allows_rf) in ALL_JOINS {
        let mut configs = vec![
            ("1T/256KiB/rf", 1, 256 * 1024, true),
            ("4T/256KiB/rf", 4, 256 * 1024, true),
            ("4T/64KiB/rf", 4, 64 * 1024, true),
        ];
        if allows_rf {
            configs.push(("4T/256KiB/no_rf", 4, 256 * 1024, false));
        }

        let bitset_sql = format!(
            "SELECT l.lid, l.pad, r.rid, r.pad \
             FROM l_bitset l {join_sql} r ON l.k = r.k AND l.lv >= r.rv AND l.lv < r.rv + 10"
        );
        let bitset_baseline = db.assert_pad_parity(&bitset_sql, 128, 640, &configs);

        let limit_len = match join_sql {
            "INNER JOIN" => Some(7),
            "LEFT JOIN" | "FULL OUTER JOIN" => Some(25),
            _ => None,
        };
        if let Some(n) = limit_len {
            let limit_sql = format!("{bitset_sql} LIMIT {n}");
            db.assert_limit_subset(&bitset_baseline, &limit_sql, n, 128, 640, 64 * 1024);
        }

        let dense_sql =
            format!("SELECT l.lid, l.pad, r.rid, r.pad FROM l_dense l {join_sql} r ON l.k = r.k");
        let dense_baseline = db.assert_pad_parity(&dense_sql, 128, 640, &configs[..2]);
        assert!(
            dense_baseline.rows.len() > 20_000,
            "{join_sql} active_chain drain"
        );
    }
}

#[test]
fn right_join_all_null_build_keys_skips_probe_files_under_runtime_filters() {
    let l_schema = pad_schema("lid", "lv");
    let r_schema = pad_schema("rid", "rv");

    let mut db = SpillDb::new();
    let mut probe_snap = db.write_snapshot(
        l_schema.clone(),
        vec![pad_batch(
            &l_schema,
            &[(1, Some(10), Some(1), make_pad('L', 1, 64))],
        )],
    );
    let mut missing = probe_snap.files[0].clone();
    missing.path = missing.path.with_file_name("unopened_probe.vortex");
    probe_snap.files = Arc::from([missing]);
    db.register_snapshot("l", probe_snap);

    let r_rows: Vec<_> = (0..500i64)
        .map(|i| (i, None, Some(i), make_pad('R', i, 256)))
        .collect();
    db.register(
        "r",
        r_schema.clone(),
        r_rows
            .chunks(125)
            .map(|c| pad_batch(&r_schema, c))
            .collect(),
    );
    let db = db.finish();

    let right_sql = "SELECT l.lid, l.pad, r.rid, r.pad FROM l RIGHT JOIN r ON l.k = r.k";
    db.assert_requires_spill(right_sql, 4, 64 * 1024, true);

    let expected: Vec<(Option<i64>, Option<i64>)> = (0..500i64).map(|i| (None, Some(i))).collect();
    for (threads, limit) in [
        (1, None),
        (4, None),
        (1, Some(64 * 1024)),
        (4, Some(64 * 1024)),
    ] {
        let spill_dir = tempfile::tempdir().unwrap();
        let res = db
            .engine(threads, limit, Some(spill_dir.path()), true)
            .sql(right_sql)
            .unwrap();
        let nullables: Vec<bool> = res
            .schema
            .fields()
            .iter()
            .map(|f| f.is_nullable())
            .collect();
        assert_eq!(nullables, vec![true, true, false, false]);
        assert_eq!(extract_id_pad_rows(&res, 'L', 64, 'R', 256), expected);
        assert_spill_dir_empty(spill_dir.path());
    }

    let inner_res = db
        .engine(4, None, None, true)
        .sql("SELECT l.lid, r.rid FROM l INNER JOIN r ON l.k = r.k")
        .unwrap();
    assert!(inner_res.batches.is_empty());

    let err_spill_dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        db.engine(4, Some(64 * 1024), Some(err_spill_dir.path()), false)
            .sql(right_sql),
        Err(EngineError::Storage(_))
    ));
    assert_spill_dir_empty(err_spill_dir.path());

    for outer_sql in [
        "SELECT l.lid, r.rid FROM l LEFT JOIN r ON l.k = r.k",
        "SELECT l.lid, r.rid FROM l FULL OUTER JOIN r ON l.k = r.k",
    ] {
        assert!(
            matches!(
                db.engine(4, None, None, true).sql(outer_sql),
                Err(EngineError::Storage(_))
            ),
            "expected storage read (no RF pruning) for `{outer_sql}`"
        );
    }
}

#[test]
fn multi_file_min_max_runtime_filter_prunes_probe_files_on_inner_and_right_only() {
    let p_schema = pad_schema("lid", "lv");
    let b_schema = pad_schema("rid", "rv");

    let mut db = SpillDb::new();
    let probe_batches: Vec<RecordBatch> = [0..100i64, 1_000..1_100, 2_000..2_100, 3_000..3_100]
        .into_iter()
        .map(|range| {
            let rows: Vec<_> = range
                .map(|k| (k, Some(k), Some(k), make_pad('L', k, 64)))
                .collect();
            pad_batch(&p_schema, &rows)
        })
        .collect();
    let full_snap = db.write_snapshot(p_schema, probe_batches);
    let mut pruned_snap = full_snap.clone();
    let mut files: Vec<_> = pruned_snap.files.iter().cloned().collect();
    files[0].path = files[0].path.with_file_name("pruned_low.vortex");
    files[3].path = files[3].path.with_file_name("pruned_high.vortex");
    pruned_snap.files = Arc::from(files);

    db.register_snapshot("probe_full", full_snap);
    db.register_snapshot("probe_pruned", pruned_snap);

    let mut build_rows = Vec::with_capacity(260);
    for i in 0..240i64 {
        let k = if i % 2 == 0 {
            1_020 + (i % 60)
        } else {
            2_020 + (i % 60)
        };
        build_rows.push((i, Some(k), Some(i), make_pad('R', i, 384)));
    }
    for i in 240..255i64 {
        build_rows.push((i, Some(1_500), Some(i), make_pad('R', i, 384)));
    }
    for i in 255..260i64 {
        build_rows.push((i, None, Some(i), make_pad('R', i, 384)));
    }
    db.register(
        "build_tbl",
        b_schema.clone(),
        build_rows
            .chunks(65)
            .map(|c| pad_batch(&b_schema, c))
            .collect(),
    );
    let db = db.finish();

    db.assert_requires_spill(
        "SELECT p.lid, p.pad, b.rid, b.pad FROM probe_pruned p RIGHT JOIN build_tbl b ON p.k = b.k",
        4,
        64 * 1024,
        true,
    );

    for join_sql in ["INNER JOIN", "RIGHT JOIN"] {
        let pruned_sql = format!(
            "SELECT p.lid, p.pad, b.rid, b.pad FROM probe_pruned p {join_sql} build_tbl b ON p.k = b.k"
        );
        let full_sql = format!(
            "SELECT p.lid, p.pad, b.rid, b.pad FROM probe_full p {join_sql} build_tbl b ON p.k = b.k"
        );
        let baseline = db.engine(1, None, None, false).sql(&full_sql).unwrap();
        let expected = extract_id_pad_rows(&baseline, 'L', 64, 'R', 384);

        for (threads, limit) in [(1, None), (4, None), (4, Some(64 * 1024))] {
            let spill_dir = tempfile::tempdir().unwrap();
            let res = db
                .engine(threads, limit, Some(spill_dir.path()), true)
                .sql(&pruned_sql)
                .unwrap();
            assert_eq!(res.schema, baseline.schema);
            assert_eq!(
                extract_id_pad_rows(&res, 'L', 64, 'R', 384),
                expected,
                "{join_sql} ({threads}T, limit={limit:?})"
            );
            assert_spill_dir_empty(spill_dir.path());
        }
        assert!(matches!(
            db.engine(4, None, None, false).sql(&pruned_sql),
            Err(EngineError::Storage(_))
        ));
    }

    for join_sql in ["LEFT JOIN", "FULL OUTER JOIN"] {
        let pruned_sql = format!(
            "SELECT p.lid, p.pad, b.rid, b.pad FROM probe_pruned p {join_sql} build_tbl b ON p.k = b.k"
        );
        let spill_dir = tempfile::tempdir().unwrap();
        assert!(
            matches!(
                db.engine(4, Some(64 * 1024), Some(spill_dir.path()), true)
                    .sql(&pruned_sql),
                Err(EngineError::Storage(_))
            ),
            "expected no probe pruning for `{join_sql}`"
        );
        assert_spill_dir_empty(spill_dir.path());
    }
}

#[test]
fn spilled_bloom_filter_and_limit_cancellation_under_tight_memory() {
    let l_schema = pad_schema("lid", "lv");
    let r_schema = pad_schema("rid", "rv");

    let r_rows: Vec<_> = (0..2_500i64)
        .map(|i| {
            let key = if i < 50 { None } else { Some((i - 50) * 2) };
            (i, key, Some(i), make_pad('R', i, 512))
        })
        .collect();
    let l_rows: Vec<_> = (0..3_000i64)
        .map(|i| {
            let key = if i < 40 {
                Some(i * 100)
            } else if i < 100 {
                None
            } else {
                Some((i % 2_449) * 2 + 1)
            };
            (i, key, Some(i), make_pad('L', i, 64))
        })
        .collect();

    let mut db = SpillDb::new();
    db.register(
        "l",
        l_schema.clone(),
        l_rows
            .chunks(750)
            .map(|c| pad_batch(&l_schema, c))
            .collect(),
    );
    db.register(
        "r",
        r_schema.clone(),
        r_rows
            .chunks(625)
            .map(|c| pad_batch(&r_schema, c))
            .collect(),
    );
    let db = db.finish();

    let inner_sql = "SELECT l.lid, l.pad, r.rid, r.pad FROM l INNER JOIN r ON l.k = r.k";
    db.assert_requires_spill(inner_sql, 4, 1024 * 1024, true);

    for (join_sql, expected_count) in [("INNER JOIN", 40), ("RIGHT JOIN", 2_500)] {
        let sql = format!("SELECT l.lid, l.pad, r.rid, r.pad FROM l {join_sql} r ON l.k = r.k");
        let baseline = db.assert_pad_parity(
            &sql,
            64,
            512,
            &[
                ("1T/1MiB/rf", 1, 1024 * 1024, true),
                ("4T/1MiB/rf", 4, 1024 * 1024, true),
                ("4T/1MiB/no_rf", 4, 1024 * 1024, false),
            ],
        );
        assert_eq!(baseline.rows.len(), expected_count, "{join_sql}");

        let limit_sql = format!("{sql} LIMIT 7");
        db.assert_limit_subset(&baseline, &limit_sql, 7, 64, 512, 64 * 1024);
    }
}
