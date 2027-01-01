use std::sync::Arc;

use arrow::array::{Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;

use crate::exec::join::build::BuildNullKeys;
use crate::exec::join::probe::HashProbeOp;
use crate::exec::join::test_util::{
    ALL_JOIN_TYPES, build_state, col, collect_kv_join_rows, kv_batch, kv_schema, make_probe,
    run_probe, test_ctx,
};
use crate::exec::{DEFAULT_BATCH_SIZE, LimitOp, SlotId, SlotValue};
use crate::expr::{BinaryOp, Expr, ScalarValue};
use crate::logical::{JoinType, join_schema};

fn i64_opt_batch(schema: &SchemaRef, vals: Vec<Option<i64>>) -> RecordBatch {
    RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vals))]).unwrap()
}

#[test]
fn probe_validation_and_display() {
    let left = kv_schema("lk", "lv");
    let right = kv_schema("rk", "rv");
    let out = join_schema(&left, &right, JoinType::Inner);
    let ctx = test_ctx(1);

    assert!(
        HashProbeOp::new(
            SlotId(0),
            JoinType::Inner,
            vec![],
            None,
            left.clone(),
            out.clone(),
        )
        .is_err()
    );

    let build = build_state(
        right.clone(),
        vec![col(0, "rk")],
        JoinType::Inner,
        vec![vec![kv_batch(&right, &[(Some(1), Some("r"))])]],
        &ctx,
    );

    let slots = [SlotValue::HashBuild(build)];

    let bad_join_type = make_probe(JoinType::Right, vec![col(0, "lk")], None, &left, &right);
    assert!(bad_join_type.init_global(&slots, &ctx, 1).is_err());

    let valid_probe = make_probe(JoinType::Inner, vec![col(0, "lk")], None, &left, &right);
    assert!(
        valid_probe
            .init_global(&[SlotValue::Batches(Vec::new())], &ctx, 1)
            .is_err()
    );

    let bad_key = make_probe(JoinType::Inner, vec![col(1, "lv")], None, &left, &right);
    assert!(bad_key.init_global(&slots, &ctx, 1).is_err());

    let bad_schema = HashProbeOp::new(
        SlotId(0),
        JoinType::Inner,
        vec![col(0, "lk")],
        None,
        left.clone(),
        left.clone(),
    )
    .unwrap();
    assert!(bad_schema.init_global(&slots, &ctx, 1).is_err());

    let bad_filter = make_probe(
        JoinType::Inner,
        vec![col(0, "lk")],
        Some(col(0, "lk")),
        &left,
        &right,
    );
    assert!(bad_filter.init_global(&slots, &ctx, 1).is_err());

    let filter = Expr::Binary {
        left: Box::new(col(1, "lv")),
        op: BinaryOp::Lt,
        right: Box::new(col(3, "rv")),
    };
    let op = make_probe(
        JoinType::Left,
        vec![col(0, "lk")],
        Some(filter),
        &left,
        &right,
    );
    assert_eq!(
        op.to_string(),
        "HashProbeOp: LEFT, build=P1, keys=[#0 lk], filter=[#1 lv < #3 rv]"
    );
}

#[test]
fn all_four_join_types_with_duplicates_and_null_keys_across_four_workers() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let ctx = test_ctx(4);

    let left_rows = [
        (Some(1), Some("l1a")),
        (Some(1), Some("l1b")),
        (Some(2), Some("l2")),
        (Some(3), Some("l3_unmatched")),
        (None, Some("l_null")),
    ];
    let right_rows = [
        (Some(1), Some("r1a")),
        (Some(1), Some("r1b")),
        (Some(2), Some("r2")),
        (Some(4), Some("r4_unmatched")),
        (None, Some("r_null")),
    ];

    let build_batches = vec![
        vec![kv_batch(&right_schema, &right_rows[..2])],
        vec![kv_batch(&right_schema, &right_rows[2..4])],
        vec![kv_batch(&right_schema, &right_rows[4..])],
        vec![RecordBatch::new_empty(right_schema.clone())],
    ];
    let probe_batches = vec![
        vec![kv_batch(&left_schema, &left_rows[..2])],
        vec![kv_batch(&left_schema, &left_rows[2..3])],
        vec![kv_batch(&left_schema, &left_rows[3..4])],
        vec![kv_batch(&left_schema, &left_rows[4..])],
    ];

    let s = |v: &str| Some(v.to_string());
    let matched = vec![
        (Some(1), s("l1a"), Some(1), s("r1a")),
        (Some(1), s("l1a"), Some(1), s("r1b")),
        (Some(1), s("l1b"), Some(1), s("r1a")),
        (Some(1), s("l1b"), Some(1), s("r1b")),
        (Some(2), s("l2"), Some(2), s("r2")),
    ];
    let unmatched_left = vec![
        (Some(3), s("l3_unmatched"), None, None),
        (None, s("l_null"), None, None),
    ];
    let unmatched_right = vec![
        (None, None, Some(4), s("r4_unmatched")),
        (None, None, None, s("r_null")),
    ];

    for join_type in ALL_JOIN_TYPES {
        let build = build_state(
            right_schema.clone(),
            vec![col(0, "rk")],
            join_type,
            build_batches.clone(),
            &ctx,
        );
        let out_schema = join_schema(&left_schema, &right_schema, join_type);
        let op = make_probe(
            join_type,
            vec![col(0, "lk")],
            None,
            &left_schema,
            &right_schema,
        );
        let batches = run_probe(op, build, probe_batches.clone(), None, &ctx);
        for b in &batches {
            assert_eq!(b.schema(), out_schema);
            assert!(b.num_rows() > 0 && b.num_rows() <= DEFAULT_BATCH_SIZE);
        }

        let mut expected = matched.clone();
        if join_type.emits_unmatched_probe() {
            expected.extend(unmatched_left.clone());
        }
        if join_type.emits_unmatched_build() {
            expected.extend(unmatched_right.clone());
        }
        expected.sort();
        assert_eq!(
            collect_kv_join_rows(&batches),
            expected,
            "join_type={join_type}"
        );
    }
}

#[test]
fn empty_and_all_null_spilled_build_and_empty_probe_across_join_types() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let mut bounded = test_ctx(2);
    bounded.memory_limit = Some(64 * 1024);
    bounded.spill_dir = Some(spill_root.path().to_path_buf());

    let probe_batches = vec![vec![kv_batch(
        &left_schema,
        &[(Some(1), Some("p1")), (None, Some("p_null"))],
    )]];

    let payload = "n".repeat(96);
    let null_rows: Vec<_> = (0..1_024).map(|_| (None, Some(payload.as_str()))).collect();
    let null_build_batch = kv_batch(&right_schema, &null_rows);

    for join_type in ALL_JOIN_TYPES {
        let out_schema = join_schema(&left_schema, &right_schema, join_type);

        let empty_build = build_state(
            right_schema.clone(),
            vec![col(0, "rk")],
            join_type,
            vec![vec![RecordBatch::new_empty(right_schema.clone())]],
            &bounded,
        );
        let op = make_probe(
            join_type,
            vec![col(0, "lk")],
            None,
            &left_schema,
            &right_schema,
        );
        let out = run_probe(op, empty_build, probe_batches.clone(), None, &bounded);
        let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(
            rows,
            if join_type.emits_unmatched_probe() {
                2
            } else {
                0
            }
        );
        for b in &out {
            assert_eq!(b.schema(), out_schema);
            assert_eq!(b.column(2).null_count(), b.num_rows());
            assert_eq!(b.column(3).null_count(), b.num_rows());
        }

        let spilled_null_build = build_state(
            right_schema.clone(),
            vec![col(0, "rk")],
            join_type,
            vec![
                vec![null_build_batch.clone()],
                vec![null_build_batch.clone()],
            ],
            &bounded,
        );
        if join_type.emits_unmatched_build() {
            assert!(matches!(
                spilled_null_build.null_keys,
                BuildNullKeys::Spilled(_)
            ));
        }
        let op = make_probe(
            join_type,
            vec![col(0, "lk")],
            None,
            &left_schema,
            &right_schema,
        );
        let out = run_probe(
            op,
            spilled_null_build,
            probe_batches.clone(),
            None,
            &bounded,
        );
        let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        let expected = usize::from(join_type.emits_unmatched_probe()) * 2
            + usize::from(join_type.emits_unmatched_build()) * 2_048;
        assert_eq!(rows, expected, "spilled all-null join_type={join_type}");
        for b in &out {
            assert_eq!(b.schema(), out_schema);
            assert!(b.num_rows() <= DEFAULT_BATCH_SIZE);
        }

        let non_empty_build = build_state(
            right_schema.clone(),
            vec![col(0, "rk")],
            join_type,
            vec![vec![kv_batch(
                &right_schema,
                &[(Some(10), Some("r10")), (None, Some("rn"))],
            )]],
            &bounded,
        );
        let op = make_probe(
            join_type,
            vec![col(0, "lk")],
            None,
            &left_schema,
            &right_schema,
        );
        let out = run_probe(
            op,
            non_empty_build,
            vec![vec![RecordBatch::new_empty(left_schema.clone())]],
            None,
            &bounded,
        );
        let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(
            rows,
            if join_type.emits_unmatched_build() {
                2
            } else {
                0
            }
        );
        for b in &out {
            assert_eq!(b.schema(), out_schema);
            assert_eq!(b.column(0).null_count(), b.num_rows());
            assert_eq!(b.column(1).null_count(), b.num_rows());
        }
    }
}

#[test]
fn one_to_many_explosion_bounds_output_batches_via_have_more_output() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let ctx = test_ctx(2);

    let build_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![7; 250])),
            Arc::new(Int64Array::from((0..250i64).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    let probe_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![7; 100])),
            Arc::new(Int64Array::from((0..100i64).collect::<Vec<_>>())),
        ],
    )
    .unwrap();

    let build = build_state(
        schema.clone(),
        vec![col(0, "k")],
        JoinType::Inner,
        vec![vec![build_batch]],
        &ctx,
    );
    let op = make_probe(JoinType::Inner, vec![col(0, "k")], None, &schema, &schema);
    let out = run_probe(op, build, vec![vec![probe_batch]], None, &ctx);
    assert!(out.len() >= 4, "expected chunked output batches");
    assert!(
        out.iter()
            .all(|b| b.num_rows() > 0 && b.num_rows() <= DEFAULT_BATCH_SIZE)
    );
    assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 25_000);
}

#[test]
fn residual_filter_marks_matches_and_unmatched_only_after_predicate_across_chunks() {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("lk", DataType::Int64, false),
        Field::new("lv", DataType::Int64, true),
    ]));
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("rk", DataType::Int64, false),
        Field::new("rv", DataType::Int64, true),
    ]));
    let ctx = test_ctx(2);

    let mut rks = vec![1i64; 10_000];
    let mut rvs: Vec<Option<i64>> = (0..10_000i64).map(Some).collect();
    rks.extend(std::iter::repeat_n(3i64, 4_500));
    rvs.extend(std::iter::repeat_n(Some(10i64), 4_500));
    rks.push(2);
    rvs.push(None);
    let build_batch = RecordBatch::try_new(
        right_schema.clone(),
        vec![
            Arc::new(Int64Array::from(rks)),
            Arc::new(Int64Array::from(rvs)),
        ],
    )
    .unwrap();

    let probe_batch = RecordBatch::try_new(
        left_schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 3, 2])),
            Arc::new(Int64Array::from(vec![
                Some(9_500),
                Some(99_999),
                Some(10),
                Some(1),
            ])),
        ],
    )
    .unwrap();

    let residual = Expr::Binary {
        left: Box::new(col(1, "lv")),
        op: BinaryOp::Eq,
        right: Box::new(col(3, "rv")),
    };

    for join_type in ALL_JOIN_TYPES {
        let build = build_state(
            right_schema.clone(),
            vec![col(0, "rk")],
            join_type,
            vec![vec![build_batch.clone()]],
            &ctx,
        );
        let op = make_probe(
            join_type,
            vec![col(0, "lk")],
            Some(residual.clone()),
            &left_schema,
            &right_schema,
        );

        let batches = run_probe(op, build, vec![vec![probe_batch.clone()]], None, &ctx);
        let (mut matched_pairs, mut unmatched_left, mut unmatched_right) = (0, 0, 0);
        for b in &batches {
            assert!(b.num_rows() <= DEFAULT_BATCH_SIZE);
            let lk = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let rk = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..b.num_rows() {
                match (lk.is_valid(i), rk.is_valid(i)) {
                    (true, true) => matched_pairs += 1,
                    (true, false) => unmatched_left += 1,
                    (false, true) => unmatched_right += 1,
                    (false, false) => panic!("unexpected all-null row"),
                }
            }
        }
        assert_eq!(matched_pairs, 4_501, "join_type={join_type}");
        assert_eq!(
            unmatched_left,
            if join_type.emits_unmatched_probe() {
                2
            } else {
                0
            },
            "join_type={join_type}"
        );
        assert_eq!(
            unmatched_right,
            if join_type.emits_unmatched_build() {
                10_000
            } else {
                0
            },
            "join_type={join_type}"
        );
    }

    let build = build_state(
        right_schema.clone(),
        vec![col(0, "rk")],
        JoinType::Full,
        vec![vec![
            RecordBatch::try_new(
                right_schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(Int64Array::from(vec![Some(1)])),
                ],
            )
            .unwrap(),
        ]],
        &ctx,
    );
    let op = make_probe(
        JoinType::Full,
        vec![col(0, "lk")],
        Some(Expr::Literal(ScalarValue::Boolean(false))),
        &left_schema,
        &right_schema,
    );
    let batches = run_probe(op, build, vec![vec![probe_batch]], None, &ctx);
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);
}

#[test]
fn limit_early_termination_cancels_outer_join_barrier_without_deadlock() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let ctx = test_ctx(4);

    let build_rows: Vec<_> = (0..500i64).map(|i| (Some(i), Some("r"))).collect();
    let probe_rows: Vec<_> = (0..200i64).map(|i| (Some(i), Some("l"))).collect();

    for join_type in [JoinType::Right, JoinType::Full] {
        let build = build_state(
            right_schema.clone(),
            vec![col(0, "rk")],
            join_type,
            vec![vec![kv_batch(&right_schema, &build_rows)]],
            &ctx,
        );
        let op = make_probe(
            join_type,
            vec![col(0, "lk")],
            None,
            &left_schema,
            &right_schema,
        );
        let probe_batches = vec![
            vec![kv_batch(&left_schema, &probe_rows)],
            vec![],
            vec![],
            vec![],
        ];
        let out = run_probe(
            op,
            build,
            probe_batches,
            Some(LimitOp {
                skip: 0,
                fetch: Some(5),
            }),
            &ctx,
        );
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);
    }
}

#[test]
fn large_empty_build_unmatched_probe_and_null_batches_slice_at_batch_cap() {
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
    let ctx = test_ctx(1);
    let big_len = DEFAULT_BATCH_SIZE + 500;
    let big_probe = i64_opt_batch(&schema, (0..big_len as i64).map(Some).collect());

    let empty_build = build_state(
        schema.clone(),
        vec![col(0, "k")],
        JoinType::Left,
        vec![vec![RecordBatch::new_empty(schema.clone())]],
        &ctx,
    );
    let op = make_probe(JoinType::Left, vec![col(0, "k")], None, &schema, &schema);
    let batches = run_probe(op, empty_build, vec![vec![big_probe.clone()]], None, &ctx);
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].num_rows(), DEFAULT_BATCH_SIZE);
    assert_eq!(batches[1].num_rows(), 500);
    assert!(
        batches
            .iter()
            .all(|b| b.column(1).null_count() == b.num_rows())
    );

    let unmatched_build = build_state(
        schema.clone(),
        vec![col(0, "k")],
        JoinType::Left,
        vec![vec![i64_opt_batch(&schema, vec![Some(-1)])]],
        &ctx,
    );
    let op = make_probe(JoinType::Left, vec![col(0, "k")], None, &schema, &schema);
    let batches = run_probe(op, unmatched_build, vec![vec![big_probe]], None, &ctx);
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].num_rows(), DEFAULT_BATCH_SIZE);
    assert_eq!(batches[1].num_rows(), 500);

    let big_nulls = i64_opt_batch(&schema, vec![None; big_len]);
    let resident_null_build = build_state(
        schema.clone(),
        vec![col(0, "k")],
        JoinType::Right,
        vec![vec![big_nulls.clone()]],
        &ctx,
    );
    let op = make_probe(JoinType::Right, vec![col(0, "k")], None, &schema, &schema);
    let batches = run_probe(
        op,
        resident_null_build,
        vec![vec![RecordBatch::new_empty(schema.clone())]],
        None,
        &ctx,
    );
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].num_rows(), DEFAULT_BATCH_SIZE);
    assert_eq!(batches[1].num_rows(), 500);
    assert!(
        batches
            .iter()
            .all(|b| b.column(0).null_count() == b.num_rows())
    );

    let spill_root = tempfile::tempdir().unwrap();
    let mut tight = test_ctx(1);
    tight.memory_limit = Some(32 * 1024);
    tight.spill_dir = Some(spill_root.path().to_path_buf());
    let spilled_null_build = build_state(
        schema.clone(),
        vec![col(0, "k")],
        JoinType::Right,
        vec![vec![big_nulls]],
        &tight,
    );
    assert!(matches!(
        spilled_null_build.null_keys,
        BuildNullKeys::Spilled(_)
    ));
    let op = make_probe(JoinType::Right, vec![col(0, "k")], None, &schema, &schema);
    let batches = run_probe(
        op,
        spilled_null_build,
        vec![vec![RecordBatch::new_empty(schema)]],
        None,
        &tight,
    );
    assert!(batches.len() >= 2);
    assert!(batches.iter().all(|b| b.num_rows() <= DEFAULT_BATCH_SIZE));
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        big_len
    );
}

#[test]
fn composite_keys_partial_nulls_and_all_true_residual_filters() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let ctx = test_ctx(2);

    let build_batch = kv_batch(
        &right_schema,
        &[
            (Some(1), Some("a")),
            (Some(1), None),
            (None, Some("a")),
            (Some(2), Some("b")),
        ],
    );
    let probe_batch = kv_batch(
        &left_schema,
        &[(Some(1), Some("a")), (Some(1), None), (None, Some("a"))],
    );

    let all_true_array_pred = Expr::Binary {
        left: Box::new(col(0, "lk")),
        op: BinaryOp::Eq,
        right: Box::new(col(2, "rk")),
    };
    for residual in [
        Expr::Literal(ScalarValue::Boolean(true)),
        all_true_array_pred,
    ] {
        let build = build_state(
            right_schema.clone(),
            vec![col(0, "rk"), col(1, "rv")],
            JoinType::Full,
            vec![vec![build_batch.clone()]],
            &ctx,
        );
        let op = make_probe(
            JoinType::Full,
            vec![col(0, "lk"), col(1, "lv")],
            Some(residual),
            &left_schema,
            &right_schema,
        );
        let batches = run_probe(op, build, vec![vec![probe_batch.clone()]], None, &ctx);
        let s = |v: &str| Some(v.to_string());
        let mut expected = vec![
            (Some(1), s("a"), Some(1), s("a")),
            (Some(1), None, None, None),
            (None, s("a"), None, None),
            (None, None, Some(1), None),
            (None, None, None, s("a")),
            (None, None, Some(2), s("b")),
        ];
        expected.sort();
        assert_eq!(collect_kv_join_rows(&batches), expected);
    }
}

#[test]
fn engine_sql_executes_two_way_and_chained_three_way_full_hash_joins_with_limit() {
    use std::num::NonZeroUsize;

    use storage::compact::CompactionConfig;
    use storage::ingest::{SyncPolicy, WriteConfig};
    use storage::runtime::StorageRuntime;
    use storage::store::TableStore;
    use storage::table::TableSpec;

    use crate::Engine;

    let runtime = Arc::new(StorageRuntime::new(2).unwrap());
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(
        TableStore::open(
            runtime.clone(),
            dir.path().to_path_buf(),
            WriteConfig {
                sync: SyncPolicy::EveryBatch,
                flush_rows: NonZeroUsize::new(10_000).unwrap(),
                compaction: CompactionConfig::default(),
            },
        )
        .unwrap(),
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let spec = TableSpec::new(schema.clone(), Vec::<String>::new()).unwrap();
    let l_writer = store.create_table("l", spec.clone()).unwrap();
    let r_writer = store.create_table("r", spec.clone()).unwrap();
    let t_writer = store.create_table("t", spec).unwrap();

    let batch = |ks: Vec<Option<i64>>, vs: Vec<Option<i64>>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ks)),
                Arc::new(Int64Array::from(vs)),
            ],
        )
        .unwrap()
    };
    l_writer
        .append(batch(
            vec![Some(1), Some(2), None],
            vec![Some(10), Some(20), Some(30)],
        ))
        .unwrap();
    l_writer.flush().unwrap();
    r_writer
        .append(batch(
            vec![Some(2), Some(3), None],
            vec![Some(200), Some(300), Some(400)],
        ))
        .unwrap();
    r_writer.flush().unwrap();
    t_writer
        .append(batch(
            vec![Some(2), Some(4), None],
            vec![Some(2000), Some(4000), Some(5000)],
        ))
        .unwrap();
    t_writer.flush().unwrap();

    let engine = Engine::new(runtime, store);

    let two_way = engine
        .sql("SELECT l.k, l.v, r.k, r.v FROM l FULL OUTER JOIN r ON l.k = r.k")
        .unwrap();
    let collect_4 = |batches: &[RecordBatch]| -> Vec<[Option<i64>; 4]> {
        let mut rows = Vec::new();
        for b in batches {
            let c0 = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let c1 = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            let c2 = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            let c3 = b.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..b.num_rows() {
                rows.push([
                    c0.is_valid(i).then(|| c0.value(i)),
                    c1.is_valid(i).then(|| c1.value(i)),
                    c2.is_valid(i).then(|| c2.value(i)),
                    c3.is_valid(i).then(|| c3.value(i)),
                ]);
            }
        }
        rows.sort();
        rows
    };
    assert_eq!(
        collect_4(&two_way.batches),
        vec![
            [None, None, None, Some(400)],
            [None, None, Some(3), Some(300)],
            [None, Some(30), None, None],
            [Some(1), Some(10), None, None],
            [Some(2), Some(20), Some(2), Some(200)],
        ]
    );

    let three_way = engine
        .sql(
            "SELECT l.v, r.v, t.v, t.k \
             FROM l FULL OUTER JOIN r ON l.k = r.k \
             FULL OUTER JOIN t ON r.k = t.k",
        )
        .unwrap();
    assert_eq!(
        collect_4(&three_way.batches),
        vec![
            [None, None, Some(4000), Some(4)],
            [None, None, Some(5000), None],
            [None, Some(300), None, None],
            [None, Some(400), None, None],
            [Some(10), None, None, None],
            [Some(20), Some(200), Some(2000), Some(2)],
            [Some(30), None, None, None],
        ]
    );

    let limited = engine
        .sql(
            "SELECT l.v, r.v, t.v \
             FROM l FULL OUTER JOIN r ON l.k = r.k \
             FULL OUTER JOIN t ON r.k = t.k LIMIT 2",
        )
        .unwrap();
    let limited_rows: usize = limited.batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(limited_rows, 2);
}
