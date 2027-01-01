use std::sync::Arc;

use arrow::array::{Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::error::EngineError;
use crate::exec::join::build::BuildPartition;
use crate::exec::join::test_util::{
    ALL_JOIN_TYPES, JoinRun, bounded_ctx, col, collect_kv_join_rows, kv_batch, kv_schema,
    partition_of_i64, run_join_result, test_ctx,
};
use crate::exec::{DEFAULT_BATCH_SIZE, LimitOp};
use crate::expr::{BinaryOp, Expr, ScalarValue};
use crate::logical::JoinType;

#[test]
fn spilled_join_matches_in_memory_baseline_across_all_join_types_and_residual_filter() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let payload_l = "L".repeat(48);
    let payload_r = "R".repeat(48);

    let mut build_batches = Vec::new();
    for w in 0..4usize {
        let mut rows = Vec::with_capacity(400);
        for i in 0..400usize {
            let g = w * 400 + i;
            if g.is_multiple_of(19) {
                rows.push((None, Some(payload_r.as_str())));
            } else {
                rows.push((Some((g % 600) as i64), Some(payload_r.as_str())));
            }
        }
        build_batches.push(vec![
            kv_batch(&right_schema, &rows[..200]),
            kv_batch(&right_schema, &rows[200..]),
        ]);
    }

    let mut probe_batches = Vec::new();
    for w in 0..4usize {
        let mut rows = Vec::with_capacity(300);
        for i in 0..300usize {
            let g = w * 300 + i;
            if g.is_multiple_of(17) {
                rows.push((None, Some(payload_l.as_str())));
            } else {
                let key = if g.is_multiple_of(5) {
                    600 + (g % 200) as i64
                } else {
                    (g % 400) as i64
                };
                rows.push((Some(key), Some(payload_l.as_str())));
            }
        }
        probe_batches.push(vec![
            kv_batch(&left_schema, &rows[..150]),
            kv_batch(&left_schema, &rows[150..]),
        ]);
    }

    let unlimited = test_ctx(4);
    let bounded = bounded_ctx(4, 64 * 1024, spill_root.path().to_path_buf());
    let residual = Expr::Binary {
        left: Box::new(col(0, "lk")),
        op: BinaryOp::Lt,
        right: Box::new(Expr::Literal(ScalarValue::Int64(250))),
    };

    for filter in [None, Some(residual)] {
        for join_type in ALL_JOIN_TYPES {
            let (_, expected_batches) = run_join_result(
                JoinRun {
                    left_schema: &left_schema,
                    right_schema: &right_schema,
                    left_keys: vec![col(0, "lk")],
                    right_keys: vec![col(0, "rk")],
                    join_type,
                    filter: filter.clone(),
                    limit: None,
                },
                build_batches.clone(),
                probe_batches.clone(),
                &unlimited,
            )
            .unwrap();
            let (spilled_build, got_batches) = run_join_result(
                JoinRun {
                    left_schema: &left_schema,
                    right_schema: &right_schema,
                    left_keys: vec![col(0, "lk")],
                    right_keys: vec![col(0, "rk")],
                    join_type,
                    filter: filter.clone(),
                    limit: None,
                },
                build_batches.clone(),
                probe_batches.clone(),
                &bounded,
            )
            .unwrap();

            assert!(spilled_build.has_spilled());
            let spill_path = spilled_build.spill_dir.path().unwrap();
            assert!(spill_path.exists());
            for b in &got_batches {
                assert!(b.num_rows() > 0 && b.num_rows() <= DEFAULT_BATCH_SIZE);
            }
            assert_eq!(
                collect_kv_join_rows(&got_batches),
                collect_kv_join_rows(&expected_batches),
                "join_type={join_type}, has_filter={}",
                filter.is_some()
            );

            drop(spilled_build);
            assert!(!spill_path.exists(), "spill dir must clean up on drop");
        }
    }
}

#[test]
fn empty_probe_partition_fast_paths_skip_inner_left_and_direct_stream_right_full() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let payload = "B".repeat(96);

    let build_rows: Vec<_> = (0..2_000)
        .map(|_| (Some(100i64), Some(payload.as_str())))
        .collect();
    let build_batches = vec![
        vec![kv_batch(&right_schema, &build_rows[..1_000])],
        vec![kv_batch(&right_schema, &build_rows[1_000..])],
    ];
    let probe_batches = vec![
        vec![kv_batch(&left_schema, &[(Some(200), Some("p"))])],
        vec![],
    ];

    let bounded = bounded_ctx(2, 64 * 1024, spill_root.path().to_path_buf());
    for join_type in ALL_JOIN_TYPES {
        let (build, batches) = run_join_result(
            JoinRun {
                left_schema: &left_schema,
                right_schema: &right_schema,
                left_keys: vec![col(0, "lk")],
                right_keys: vec![col(0, "rk")],
                join_type,
                filter: None,
                limit: None,
            },
            build_batches.clone(),
            probe_batches.clone(),
            &bounded,
        )
        .unwrap();
        assert!(build.has_spilled());
        let spilled_parts = build
            .partitions
            .iter()
            .filter(|p| matches!(p, BuildPartition::Spilled(_)))
            .count();
        assert_eq!(spilled_parts, 1);

        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let expected_rows = usize::from(join_type.emits_unmatched_probe())
            + usize::from(join_type.emits_unmatched_build()) * 2_000;
        assert_eq!(total_rows, expected_rows, "join_type={join_type}");
    }
}

#[test]
fn spilled_drain_paginates_large_matches_residual_filter_and_unmatched_chunks() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let spill_root = tempfile::tempdir().unwrap();

    let mut bks = Vec::with_capacity(12_000);
    let mut bvs = Vec::with_capacity(12_000);
    for v in 0..600i64 {
        bks.push(1);
        bvs.push(v);
    }
    for i in 0..11_400i64 {
        bks.push(100 + (i % 500));
        bvs.push(i);
    }
    let build_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(bks)),
            Arc::new(Int64Array::from(bvs)),
        ],
    )
    .unwrap();

    let mut pks = Vec::with_capacity(9_050);
    let mut pvs = Vec::with_capacity(9_050);
    for _ in 0..50 {
        pks.push(1);
        pvs.push(300);
    }
    for _ in 0..9_000 {
        pks.push(1);
        pvs.push(0);
    }
    let probe_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(pks)),
            Arc::new(Int64Array::from(pvs)),
        ],
    )
    .unwrap();

    let residual = Expr::Binary {
        left: Box::new(col(3, "v")),
        op: BinaryOp::Lt,
        right: Box::new(col(1, "v")),
    };

    let bounded = bounded_ctx(2, 256 * 1024, spill_root.path().to_path_buf());
    for join_type in [JoinType::Left, JoinType::Full] {
        let (build, batches) = run_join_result(
            JoinRun {
                left_schema: &schema,
                right_schema: &schema,
                left_keys: vec![col(0, "k")],
                right_keys: vec![col(0, "k")],
                join_type,
                filter: Some(residual.clone()),
                limit: None,
            },
            vec![vec![build_batch.clone()]],
            vec![vec![probe_batch.clone()]],
            &bounded,
        )
        .unwrap();
        assert!(build.has_spilled());
        let key1_part = partition_of_i64(1);
        assert!(
            matches!(build.partitions[key1_part], BuildPartition::Spilled(_)),
            "key 1 partition must be spilled to exercise SpilledPartitionDrain pagination"
        );
        assert!(batches.len() >= 3);

        let (mut matched, mut unmatched_l, mut unmatched_r) = (0usize, 0usize, 0usize);
        for b in &batches {
            assert!(b.num_rows() > 0 && b.num_rows() <= DEFAULT_BATCH_SIZE);
            let lk = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let rk = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..b.num_rows() {
                match (lk.is_valid(i), rk.is_valid(i)) {
                    (true, true) => matched += 1,
                    (true, false) => unmatched_l += 1,
                    (false, true) => unmatched_r += 1,
                    (false, false) => panic!("unexpected all-null row"),
                }
            }
        }
        assert_eq!(matched, 15_000, "join_type={join_type}");
        assert_eq!(unmatched_l, 9_000, "join_type={join_type}");
        assert_eq!(
            unmatched_r,
            if join_type.emits_unmatched_build() {
                11_700
            } else {
                0
            },
            "join_type={join_type}"
        );
    }
}

#[test]
fn spilled_join_with_expression_keys_and_limit_cancellation_without_deadlock() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let payload = "E".repeat(64);

    let build_rows: Vec<_> = (0..1_500i64)
        .map(|i| (Some(i), Some(payload.as_str())))
        .collect();
    let probe_rows: Vec<_> = (0..800i64)
        .map(|i| (Some(i + 10), Some(payload.as_str())))
        .collect();

    let left_key = Expr::Binary {
        left: Box::new(col(0, "lk")),
        op: BinaryOp::Add,
        right: Box::new(Expr::Literal(ScalarValue::Int64(1))),
    };
    let right_key = Expr::Binary {
        left: Box::new(col(0, "rk")),
        op: BinaryOp::Add,
        right: Box::new(Expr::Literal(ScalarValue::Int64(11))),
    };

    let build_batches = vec![
        vec![kv_batch(&right_schema, &build_rows[..750])],
        vec![kv_batch(&right_schema, &build_rows[750..])],
    ];
    let probe_batches = vec![
        vec![kv_batch(&left_schema, &probe_rows[..400])],
        vec![kv_batch(&left_schema, &probe_rows[400..])],
    ];

    let bounded = bounded_ctx(4, 64 * 1024, spill_root.path().to_path_buf());
    let (build, full_out) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![left_key.clone()],
            right_keys: vec![right_key.clone()],
            join_type: JoinType::Inner,
            filter: None,
            limit: None,
        },
        build_batches.clone(),
        probe_batches.clone(),
        &bounded,
    )
    .unwrap();
    assert!(build.has_spilled());
    assert_eq!(
        full_out.iter().map(RecordBatch::num_rows).sum::<usize>(),
        800
    );

    let (build_limited, limited_out) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![left_key],
            right_keys: vec![right_key],
            join_type: JoinType::Full,
            filter: None,
            limit: Some(LimitOp {
                skip: 0,
                fetch: Some(10),
            }),
        },
        build_batches,
        probe_batches,
        &bounded,
    )
    .unwrap();
    assert!(build_limited.has_spilled());
    assert_eq!(
        limited_out.iter().map(RecordBatch::num_rows).sum::<usize>(),
        10
    );
}

#[test]
fn zero_memory_limit_returns_execution_error() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();

    let zero_ctx = bounded_ctx(1, 0, spill_root.path().to_path_buf());
    let zero_res = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![col(0, "lk")],
            right_keys: vec![col(0, "rk")],
            join_type: JoinType::Inner,
            filter: None,
            limit: None,
        },
        vec![vec![kv_batch(&right_schema, &[(Some(1), Some("r"))])]],
        vec![vec![kv_batch(&left_schema, &[(Some(1), Some("l"))])]],
        &zero_ctx,
    );
    assert!(matches!(zero_res, Err(EngineError::Execution(_))));
}

#[test]
fn spilled_partition_between_half_and_full_memory_limit_drains_without_error() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let payload_r = "H".repeat(96);
    let payload_l = "P".repeat(16);

    let mut worker0 = Vec::with_capacity(475);
    let mut worker1 = Vec::with_capacity(475);
    for _ in 0..275 {
        worker0.push((Some(1i64), Some(payload_r.as_str())));
        worker1.push((Some(1i64), Some(payload_r.as_str())));
    }
    for k in 100..300i64 {
        worker0.push((Some(k), Some(payload_r.as_str())));
    }
    for k in 300..500i64 {
        worker1.push((Some(k), Some(payload_r.as_str())));
    }
    let build_batches = vec![
        vec![kv_batch(&right_schema, &worker0)],
        vec![kv_batch(&right_schema, &worker1)],
    ];

    let mut probe_rows = vec![(Some(1i64), Some(payload_l.as_str()))];
    for k in 100..150i64 {
        probe_rows.push((Some(k), Some(payload_l.as_str())));
    }
    let probe_batches = vec![
        vec![kv_batch(&left_schema, &probe_rows[..25])],
        vec![kv_batch(&left_schema, &probe_rows[25..])],
    ];

    let limit = 128 * 1024;
    let unlimited = test_ctx(2);
    let bounded = bounded_ctx(2, limit, spill_root.path().to_path_buf());

    let (_, expected) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![col(0, "lk")],
            right_keys: vec![col(0, "rk")],
            join_type: JoinType::Full,
            filter: None,
            limit: None,
        },
        build_batches.clone(),
        probe_batches.clone(),
        &unlimited,
    )
    .unwrap();
    let (build, got) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![col(0, "lk")],
            right_keys: vec![col(0, "rk")],
            join_type: JoinType::Full,
            filter: None,
            limit: None,
        },
        build_batches,
        probe_batches,
        &bounded,
    )
    .unwrap();

    assert!(build.has_spilled());
    let max_spilled = build
        .partitions
        .iter()
        .filter_map(|p| match p {
            BuildPartition::Spilled(s) => Some(s.projected_table_bytes(true)),
            BuildPartition::Empty | BuildPartition::Resident(_) => None,
        })
        .max()
        .unwrap();
    assert!(
        max_spilled > limit / 2 && max_spilled <= limit,
        "expected largest spilled partition ({max_spilled}) in (limit/2, limit]"
    );
    let drain_limit = limit.saturating_sub(build.pinned_resident_bytes());
    assert!(
        drain_limit >= max_spilled,
        "expected drain_limit ({drain_limit}) >= max_spilled ({max_spilled})"
    );
    assert_eq!(collect_kv_join_rows(&got), collect_kv_join_rows(&expected));
}

#[test]
fn parallel_drain_paces_concurrent_spilled_partitions_under_drain_budget_contention() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let payload_r = "C".repeat(96);
    let payload_l = "Q".repeat(16);

    let mut distinct_keys = Vec::with_capacity(8);
    let mut used_parts = [false; 64];
    for candidate in 0..1_000i64 {
        let part = partition_of_i64(candidate);
        if !used_parts[part] {
            used_parts[part] = true;
            distinct_keys.push(candidate);
            if distinct_keys.len() == 8 {
                break;
            }
        }
    }
    assert_eq!(distinct_keys.len(), 8);

    let mut build_rows = Vec::with_capacity(2_400);
    for &k in &distinct_keys {
        for _ in 0..300 {
            build_rows.push((Some(k), Some(payload_r.as_str())));
        }
    }
    let build_batches: Vec<Vec<RecordBatch>> = (0..4usize)
        .map(|w| {
            let start = w * 600;
            vec![kv_batch(&right_schema, &build_rows[start..start + 600])]
        })
        .collect();

    let probe_batches: Vec<Vec<RecordBatch>> = (0..4usize)
        .map(|w| {
            let rows: Vec<_> = distinct_keys
                .iter()
                .enumerate()
                .filter(|(idx, _)| idx % 4 == w)
                .map(|(_, &k)| (Some(k), Some(payload_l.as_str())))
                .collect();
            vec![kv_batch(&left_schema, &rows)]
        })
        .collect();

    let limit = 128 * 1024;
    let unlimited = test_ctx(4);
    let bounded = bounded_ctx(4, limit, spill_root.path().to_path_buf());

    for join_type in [JoinType::Inner, JoinType::Full] {
        let (_, expected) = run_join_result(
            JoinRun {
                left_schema: &left_schema,
                right_schema: &right_schema,
                left_keys: vec![col(0, "lk")],
                right_keys: vec![col(0, "rk")],
                join_type,
                filter: None,
                limit: None,
            },
            build_batches.clone(),
            probe_batches.clone(),
            &unlimited,
        )
        .unwrap();
        let (build, got) = run_join_result(
            JoinRun {
                left_schema: &left_schema,
                right_schema: &right_schema,
                left_keys: vec![col(0, "lk")],
                right_keys: vec![col(0, "rk")],
                join_type,
                filter: None,
                limit: None,
            },
            build_batches.clone(),
            probe_batches.clone(),
            &bounded,
        )
        .unwrap();

        let track_matches = join_type.emits_unmatched_build();
        let spilled_sizes: Vec<usize> = build
            .partitions
            .iter()
            .filter_map(|p| match p {
                BuildPartition::Spilled(s) => Some(s.projected_table_bytes(track_matches)),
                BuildPartition::Empty | BuildPartition::Resident(_) => None,
            })
            .collect();
        let drain_limit = limit.saturating_sub(build.pinned_resident_bytes());
        assert!(
            spilled_sizes.len() >= 4,
            "expected at least 4 spilled partitions for 4-worker contention, got {}",
            spilled_sizes.len()
        );
        assert!(
            spilled_sizes.iter().sum::<usize>() > drain_limit,
            "expected combined spilled partitions to exceed drain_limit ({drain_limit})"
        );
        assert_eq!(
            collect_kv_join_rows(&got),
            collect_kv_join_rows(&expected),
            "join_type={join_type}"
        );
    }
}
