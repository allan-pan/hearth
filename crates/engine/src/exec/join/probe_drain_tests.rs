use std::sync::Arc;

use arrow::array::{Array, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;

use crate::exec::join::build::BuildPartition;
use crate::exec::join::test_util::{
    ALL_JOIN_TYPES, JoinRun, bounded_ctx, col, collect_kv_join_rows, kv_batch, kv_schema,
    partition_of_i64, run_join_result, test_ctx,
};
use crate::exec::{DEFAULT_BATCH_SIZE, LimitOp};
use crate::expr::{BinaryOp, Expr};
use crate::logical::JoinType;

fn kv_pad_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
        Field::new("pad", DataType::Utf8View, true),
    ]))
}

fn kv_pad_batch(
    schema: &SchemaRef,
    rows: &[(Option<i64>, Option<i64>, Option<&str>)],
) -> RecordBatch {
    let ks: Vec<Option<i64>> = rows.iter().map(|r| r.0).collect();
    let vs: Vec<Option<i64>> = rows.iter().map(|r| r.1).collect();
    let ps: Vec<Option<&str>> = rows.iter().map(|r| r.2).collect();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ks)),
            Arc::new(Int64Array::from(vs)),
            Arc::new(StringViewArray::from(ps)),
        ],
    )
    .unwrap()
}

fn collect_kv_pad_rows(batches: &[RecordBatch]) -> Vec<[Option<i64>; 4]> {
    let mut out = Vec::new();
    for b in batches {
        let lk = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        let lv = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        let rk = b.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
        let rv = b.column(4).as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..b.num_rows() {
            out.push([
                lk.is_valid(i).then(|| lk.value(i)),
                lv.is_valid(i).then(|| lv.value(i)),
                rk.is_valid(i).then(|| rk.value(i)),
                rv.is_valid(i).then(|| rv.value(i)),
            ]);
        }
    }
    out.sort();
    out
}

fn keys_in_same_partition(base_key: i64, start: i64, count: usize) -> Vec<i64> {
    let target = partition_of_i64(base_key);
    (start..start + 10_000)
        .filter(|&k| k != base_key && partition_of_i64(k) == target)
        .take(count)
        .collect()
}

#[test]
fn chunked_skew_fallback_matches_in_memory_baseline_across_all_join_types_and_residual_filter() {
    let schema = kv_pad_schema();
    let spill_root = tempfile::tempdir().unwrap();
    let pad_r = "R".repeat(96);
    let pad_l = "L".repeat(24);

    let hot_part = partition_of_i64(42);
    let peers = keys_in_same_partition(42, 100, 2);
    let (same_part_build_only, same_part_probe_only) = (peers[0], peers[1]);

    let mut b0 = Vec::new();
    let mut b1 = Vec::new();
    for i in 0..750i64 {
        b0.push((Some(42), Some(i), Some(pad_r.as_str())));
        b1.push((Some(42), Some(750 + i), Some(pad_r.as_str())));
    }
    for i in 0..50i64 {
        b0.push((Some(same_part_build_only), Some(i), Some(pad_r.as_str())));
        b1.push((
            Some(same_part_build_only),
            Some(50 + i),
            Some(pad_r.as_str()),
        ));
    }
    for i in 0..50i64 {
        b0.push((Some(10_000 + i), Some(i), Some(pad_r.as_str())));
        b1.push((Some(10_050 + i), Some(i), Some(pad_r.as_str())));
    }
    for i in 0..10i64 {
        b0.push((None, Some(i), Some(pad_r.as_str())));
        b1.push((None, Some(10 + i), Some(pad_r.as_str())));
    }
    let build_batches = vec![
        vec![kv_pad_batch(&schema, &b0)],
        vec![kv_pad_batch(&schema, &b1)],
    ];

    let p_rows_0 = [
        (Some(42), Some(500), Some(pad_l.as_str())),
        (Some(42), Some(0), Some(pad_l.as_str())),
        (Some(same_part_probe_only), Some(1), Some(pad_l.as_str())),
        (Some(10_010), Some(99), Some(pad_l.as_str())),
        (None, Some(7), Some(pad_l.as_str())),
    ];
    let p_rows_1 = [
        (Some(42), Some(2_000), Some(pad_l.as_str())),
        (Some(42), Some(1_100), Some(pad_l.as_str())),
        (Some(same_part_probe_only), Some(2), Some(pad_l.as_str())),
        (Some(10_060), Some(99), Some(pad_l.as_str())),
    ];
    let probe_batches = vec![
        vec![
            kv_pad_batch(&schema, &p_rows_0[..2]),
            kv_pad_batch(&schema, &p_rows_0[2..]),
        ],
        vec![
            kv_pad_batch(&schema, &p_rows_1[..2]),
            kv_pad_batch(&schema, &p_rows_1[2..]),
        ],
    ];

    let residual = Expr::Binary {
        left: Box::new(col(4, "v")),
        op: BinaryOp::Lt,
        right: Box::new(col(1, "v")),
    };

    let limit = 64 * 1024;
    let unlimited = test_ctx(2);
    let bounded = bounded_ctx(2, limit, spill_root.path().to_path_buf());

    for filter in [None, Some(residual)] {
        for join_type in ALL_JOIN_TYPES {
            let (_, expected) = run_join_result(
                JoinRun {
                    left_schema: &schema,
                    right_schema: &schema,
                    left_keys: vec![col(0, "k")],
                    right_keys: vec![col(0, "k")],
                    join_type,
                    filter: filter.clone(),
                    limit: None,
                },
                build_batches.clone(),
                probe_batches.clone(),
                &unlimited,
            )
            .unwrap();
            let (build, got) = run_join_result(
                JoinRun {
                    left_schema: &schema,
                    right_schema: &schema,
                    left_keys: vec![col(0, "k")],
                    right_keys: vec![col(0, "k")],
                    join_type,
                    filter: filter.clone(),
                    limit: None,
                },
                build_batches.clone(),
                probe_batches.clone(),
                &bounded,
            )
            .unwrap();

            let BuildPartition::Spilled(hot_spilled) = &build.partitions[hot_part] else {
                panic!("expected hot partition to be spilled");
            };
            let drain_limit = limit.saturating_sub(build.pinned_resident_bytes());
            assert!(
                hot_spilled.projected_table_bytes(join_type.emits_unmatched_build()) > drain_limit,
                "hot partition must exceed drain_limit ({drain_limit}) to exercise chunked fallback"
            );
            for b in &got {
                assert!(b.num_rows() > 0 && b.num_rows() <= DEFAULT_BATCH_SIZE);
            }
            assert_eq!(
                collect_kv_pad_rows(&got),
                collect_kv_pad_rows(&expected),
                "join_type={join_type}, has_filter={}",
                filter.is_some()
            );
        }
    }
}

#[test]
fn chunked_skew_fallback_handles_multi_worker_limit_cancellation_and_large_probe_pagination() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let payload_r = "K".repeat(96);
    let payload_l = "M".repeat(16);

    let same_part_miss = keys_in_same_partition(42, 100, 1)[0];
    let build_rows: Vec<_> = (0..1_500)
        .map(|_| (Some(42i64), Some(payload_r.as_str())))
        .collect();
    let build_batches = vec![
        vec![kv_batch(&right_schema, &build_rows[..750])],
        vec![kv_batch(&right_schema, &build_rows[750..])],
        vec![],
        vec![],
    ];

    let mut probe_rows = Vec::with_capacity(9_020);
    for _ in 0..20 {
        probe_rows.push((Some(42i64), Some(payload_l.as_str())));
    }
    for _ in 0..9_000 {
        probe_rows.push((Some(same_part_miss), Some(payload_l.as_str())));
    }
    let probe_batches: Vec<Vec<RecordBatch>> = (0..4usize)
        .map(|w| {
            let start = w * 2_255;
            vec![kv_batch(&left_schema, &probe_rows[start..start + 2_255])]
        })
        .collect();

    let bounded = bounded_ctx(4, 64 * 1024, spill_root.path().to_path_buf());
    let (build, full_out) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![col(0, "lk")],
            right_keys: vec![col(0, "rk")],
            join_type: JoinType::Left,
            filter: None,
            limit: None,
        },
        build_batches.clone(),
        probe_batches.clone(),
        &bounded,
    )
    .unwrap();
    let BuildPartition::Spilled(hot) = &build.partitions[partition_of_i64(42)] else {
        panic!("expected hot partition spilled");
    };
    assert!(
        hot.projected_table_bytes(false)
            > (64 * 1024usize).saturating_sub(build.pinned_resident_bytes())
    );
    let mut matched = 0usize;
    let mut unmatched_left = 0usize;
    for b in &full_out {
        assert!(b.num_rows() > 0 && b.num_rows() <= DEFAULT_BATCH_SIZE);
        let rk = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..b.num_rows() {
            if rk.is_valid(i) {
                matched += 1;
            } else {
                unmatched_left += 1;
            }
        }
    }
    assert_eq!(matched, 30_000);
    assert_eq!(unmatched_left, 9_000);

    let (_, limited_out) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![col(0, "lk")],
            right_keys: vec![col(0, "rk")],
            join_type: JoinType::Full,
            filter: None,
            limit: Some(LimitOp {
                skip: 0,
                fetch: Some(25),
            }),
        },
        build_batches,
        probe_batches,
        &bounded,
    )
    .unwrap();
    assert_eq!(
        limited_out.iter().map(RecordBatch::num_rows).sum::<usize>(),
        25
    );
}

#[test]
fn chunked_drain_interleaves_with_single_chunk_partitions_across_four_workers() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let payload_r = "X".repeat(96);
    let payload_l = "Y".repeat(16);

    let mut distinct_keys = Vec::with_capacity(7);
    let mut used_parts = [false; 64];
    for candidate in 0..1_000i64 {
        let part = partition_of_i64(candidate);
        if !used_parts[part] {
            used_parts[part] = true;
            distinct_keys.push(candidate);
            if distinct_keys.len() == 7 {
                break;
            }
        }
    }
    let hot_key = distinct_keys[0];
    let hot_part = partition_of_i64(hot_key);
    let normal_keys = &distinct_keys[1..];

    let mut build_rows = Vec::new();
    for _ in 0..1_200 {
        build_rows.push((Some(hot_key), Some(payload_r.as_str())));
    }
    for &k in normal_keys {
        for _ in 0..200 {
            build_rows.push((Some(k), Some(payload_r.as_str())));
        }
    }
    let per_worker = build_rows.len() / 4;
    let build_batches: Vec<Vec<RecordBatch>> = (0..4usize)
        .map(|w| {
            let start = w * per_worker;
            let end = if w == 3 {
                build_rows.len()
            } else {
                start + per_worker
            };
            vec![kv_batch(&right_schema, &build_rows[start..end])]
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

    let limit = 64 * 1024;
    let unlimited = test_ctx(4);
    let bounded = bounded_ctx(4, limit, spill_root.path().to_path_buf());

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
        build_batches.clone(),
        probe_batches.clone(),
        &bounded,
    )
    .unwrap();

    let drain_limit = limit.saturating_sub(build.pinned_resident_bytes());
    let BuildPartition::Spilled(hot) = &build.partitions[hot_part] else {
        panic!("expected hot partition spilled");
    };
    assert!(hot.projected_table_bytes(true) > drain_limit);
    let single_chunk_spilled = normal_keys
        .iter()
        .filter(|&&k| match &build.partitions[partition_of_i64(k)] {
            BuildPartition::Spilled(s) => s.projected_table_bytes(true) <= drain_limit,
            _ => false,
        })
        .count();
    assert!(
        single_chunk_spilled >= 4,
        "expected concurrent single-chunk spilled partitions alongside chunked hot partition"
    );
    assert_eq!(collect_kv_join_rows(&got), collect_kv_join_rows(&expected));

    let (_, limited_out) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![col(0, "lk")],
            right_keys: vec![col(0, "rk")],
            join_type: JoinType::Full,
            filter: None,
            limit: Some(LimitOp {
                skip: 0,
                fetch: Some(25),
            }),
        },
        build_batches,
        probe_batches,
        &bounded,
    )
    .unwrap();
    assert_eq!(
        limited_out.iter().map(RecordBatch::num_rows).sum::<usize>(),
        25
    );
}

#[test]
fn chunked_drain_makes_forward_progress_when_single_build_row_exceeds_budget() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let huge_payload = "Z".repeat(40 * 1024);

    let build_rows = [
        (Some(7i64), Some(huge_payload.as_str())),
        (Some(7i64), Some(huge_payload.as_str())),
        (Some(7i64), Some(huge_payload.as_str())),
    ];
    let probe_rows = [(Some(7i64), Some("hit")), (Some(99i64), Some("miss"))];

    let unlimited = test_ctx(1);
    let bounded = bounded_ctx(1, 32 * 1024, spill_root.path().to_path_buf());

    for join_type in ALL_JOIN_TYPES {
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
            vec![vec![kv_batch(&right_schema, &build_rows)]],
            vec![vec![kv_batch(&left_schema, &probe_rows)]],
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
            vec![vec![kv_batch(&right_schema, &build_rows)]],
            vec![vec![kv_batch(&left_schema, &probe_rows)]],
            &bounded,
        )
        .unwrap();
        let BuildPartition::Spilled(hot) = &build.partitions[partition_of_i64(7)] else {
            panic!("expected key 7 partition spilled");
        };
        assert!(
            hot.projected_table_bytes(join_type.emits_unmatched_build())
                > (32 * 1024usize).saturating_sub(build.pinned_resident_bytes())
        );
        assert_eq!(
            collect_kv_join_rows(&got),
            collect_kv_join_rows(&expected),
            "join_type={join_type}"
        );
    }
}

#[test]
fn chunked_drain_bitset_word_boundaries_all_matched_skip_and_late_chunk_match() {
    let schema = kv_pad_schema();
    let spill_root = tempfile::tempdir().unwrap();
    let pad_r = "B".repeat(128);
    let pad_l = "P".repeat(16);

    let miss_key = keys_in_same_partition(42, 100, 1)[0];
    let build_rows: Vec<_> = (0..1_200i64)
        .map(|i| (Some(42), Some(i), Some(pad_r.as_str())))
        .collect();
    let build_batches = vec![vec![kv_pad_batch(&schema, &build_rows)]];

    let residual = Expr::Binary {
        left: Box::new(col(4, "v")),
        op: BinaryOp::Eq,
        right: Box::new(col(1, "v")),
    };
    let unlimited = test_ctx(1);
    let bounded = bounded_ctx(1, 64 * 1024, spill_root.path().to_path_buf());

    for probe_count in [63usize, 64, 65, 128] {
        let all_matched_probe: Vec<_> = (0..probe_count)
            .map(|i| {
                let target_v = if i == probe_count - 1 {
                    1_199
                } else {
                    i as i64
                };
                (Some(42), Some(target_v), Some(pad_l.as_str()))
            })
            .collect();
        let (_, expected_all) = run_join_result(
            JoinRun {
                left_schema: &schema,
                right_schema: &schema,
                left_keys: vec![col(0, "k")],
                right_keys: vec![col(0, "k")],
                join_type: JoinType::Left,
                filter: Some(residual.clone()),
                limit: None,
            },
            build_batches.clone(),
            vec![vec![kv_pad_batch(&schema, &all_matched_probe)]],
            &unlimited,
        )
        .unwrap();
        let (build_all, got_all) = run_join_result(
            JoinRun {
                left_schema: &schema,
                right_schema: &schema,
                left_keys: vec![col(0, "k")],
                right_keys: vec![col(0, "k")],
                join_type: JoinType::Left,
                filter: Some(residual.clone()),
                limit: None,
            },
            build_batches.clone(),
            vec![vec![kv_pad_batch(&schema, &all_matched_probe)]],
            &bounded,
        )
        .unwrap();
        let BuildPartition::Spilled(hot) = &build_all.partitions[partition_of_i64(42)] else {
            panic!("expected hot partition spilled");
        };
        assert!(
            hot.projected_table_bytes(false)
                > (64 * 1024usize).saturating_sub(build_all.pinned_resident_bytes())
        );
        assert_eq!(
            collect_kv_pad_rows(&got_all),
            collect_kv_pad_rows(&expected_all),
            "all_matched probe_count={probe_count}"
        );

        let mut last_unmatched_probe = all_matched_probe;
        last_unmatched_probe[probe_count - 1] = (Some(miss_key), Some(0), Some(pad_l.as_str()));
        let (_, expected_miss) = run_join_result(
            JoinRun {
                left_schema: &schema,
                right_schema: &schema,
                left_keys: vec![col(0, "k")],
                right_keys: vec![col(0, "k")],
                join_type: JoinType::Left,
                filter: Some(residual.clone()),
                limit: None,
            },
            build_batches.clone(),
            vec![vec![kv_pad_batch(&schema, &last_unmatched_probe)]],
            &unlimited,
        )
        .unwrap();
        let (_, got_miss) = run_join_result(
            JoinRun {
                left_schema: &schema,
                right_schema: &schema,
                left_keys: vec![col(0, "k")],
                right_keys: vec![col(0, "k")],
                join_type: JoinType::Left,
                filter: Some(residual.clone()),
                limit: None,
            },
            build_batches.clone(),
            vec![vec![kv_pad_batch(&schema, &last_unmatched_probe)]],
            &bounded,
        )
        .unwrap();
        assert_eq!(
            collect_kv_pad_rows(&got_miss),
            collect_kv_pad_rows(&expected_miss),
            "last_unmatched probe_count={probe_count}"
        );
    }
}

#[test]
fn unmatched_utf8_view_batches_compact_dead_source_buffers() {
    let left_schema = kv_schema("lk", "lv");
    let right_schema = kv_schema("rk", "rv");
    let spill_root = tempfile::tempdir().unwrap();
    let big_str = "S".repeat(1_024);

    let peers = keys_in_same_partition(42, 100, 2);
    let (unmatched_build_key, unmatched_probe_key) = (peers[0], peers[1]);

    let mut build_rows: Vec<_> = (0..199)
        .map(|_| (Some(42i64), Some(big_str.as_str())))
        .collect();
    build_rows.push((Some(unmatched_build_key), Some("tiny_r")));

    let mut probe_rows: Vec<_> = (0..199)
        .map(|_| (Some(42i64), Some(big_str.as_str())))
        .collect();
    probe_rows.push((Some(unmatched_probe_key), Some("tiny_l")));

    let bounded = bounded_ctx(1, 64 * 1024, spill_root.path().to_path_buf());
    let (build, batches) = run_join_result(
        JoinRun {
            left_schema: &left_schema,
            right_schema: &right_schema,
            left_keys: vec![col(0, "lk")],
            right_keys: vec![col(0, "rk")],
            join_type: JoinType::Full,
            filter: None,
            limit: None,
        },
        vec![vec![kv_batch(&right_schema, &build_rows)]],
        vec![vec![kv_batch(&left_schema, &probe_rows)]],
        &bounded,
    )
    .unwrap();
    let BuildPartition::Spilled(hot) = &build.partitions[partition_of_i64(42)] else {
        panic!("expected hot partition spilled");
    };
    assert!(
        hot.projected_table_bytes(true)
            > (64 * 1024usize).saturating_sub(build.pinned_resident_bytes())
    );

    let mut saw_tiny_unmatched_left = false;
    let mut saw_tiny_unmatched_right = false;
    for b in &batches {
        if b.num_rows() == 1 {
            let lk = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let rk = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            if lk.is_valid(0) && !rk.is_valid(0) {
                saw_tiny_unmatched_left = true;
                assert!(
                    b.get_array_memory_size() < 4 * 1024,
                    "unmatched probe batch retained dead StringView buffers: {} bytes",
                    b.get_array_memory_size()
                );
            } else if !lk.is_valid(0) && rk.is_valid(0) {
                saw_tiny_unmatched_right = true;
                assert!(
                    b.get_array_memory_size() < 4 * 1024,
                    "unmatched build batch retained dead StringView buffers: {} bytes",
                    b.get_array_memory_size()
                );
            }
        }
    }
    assert!(saw_tiny_unmatched_left);
    assert!(saw_tiny_unmatched_right);
}

#[test]
fn chunked_drain_packs_multi_batch_fixed_width_schema_with_exact_parity() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let spill_root = tempfile::tempdir().unwrap();
    let peers = keys_in_same_partition(42, 100, 2);
    let (build_only_key, probe_only_key) = (peers[0], peers[1]);

    let make_i64_batch = |rows: &[(Option<i64>, Option<i64>)]| {
        let ks: Vec<Option<i64>> = rows.iter().map(|r| r.0).collect();
        let vs: Vec<Option<i64>> = rows.iter().map(|r| r.1).collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ks)),
                Arc::new(Int64Array::from(vs)),
            ],
        )
        .unwrap()
    };

    let mut build_rows = Vec::with_capacity(3_050);
    for i in 0..3_000i64 {
        build_rows.push((Some(42), Some(i)));
    }
    for i in 0..50i64 {
        build_rows.push((Some(build_only_key), Some(i)));
    }
    let build_batches = vec![vec![
        make_i64_batch(&build_rows[..1_000]),
        make_i64_batch(&build_rows[1_000..2_000]),
        make_i64_batch(&build_rows[2_000..]),
    ]];
    let probe_batches = vec![vec![make_i64_batch(&[
        (Some(42), Some(500)),
        (Some(42), Some(2_500)),
        (Some(probe_only_key), Some(1)),
    ])]];

    let residual = Expr::Binary {
        left: Box::new(col(3, "v")),
        op: BinaryOp::Eq,
        right: Box::new(col(1, "v")),
    };
    let collect_i64 = |batches: &[RecordBatch]| -> Vec<[Option<i64>; 4]> {
        let mut out = Vec::new();
        for b in batches {
            let lk = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let lv = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            let rk = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
            let rv = b.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..b.num_rows() {
                out.push([
                    lk.is_valid(i).then(|| lk.value(i)),
                    lv.is_valid(i).then(|| lv.value(i)),
                    rk.is_valid(i).then(|| rk.value(i)),
                    rv.is_valid(i).then(|| rv.value(i)),
                ]);
            }
        }
        out.sort();
        out
    };

    let limit = 64 * 1024;
    let unlimited = test_ctx(1);
    let bounded = bounded_ctx(1, limit, spill_root.path().to_path_buf());
    for join_type in ALL_JOIN_TYPES {
        let (_, expected) = run_join_result(
            JoinRun {
                left_schema: &schema,
                right_schema: &schema,
                left_keys: vec![col(0, "k")],
                right_keys: vec![col(0, "k")],
                join_type,
                filter: Some(residual.clone()),
                limit: None,
            },
            build_batches.clone(),
            probe_batches.clone(),
            &unlimited,
        )
        .unwrap();
        let (build, got) = run_join_result(
            JoinRun {
                left_schema: &schema,
                right_schema: &schema,
                left_keys: vec![col(0, "k")],
                right_keys: vec![col(0, "k")],
                join_type,
                filter: Some(residual.clone()),
                limit: None,
            },
            build_batches.clone(),
            probe_batches.clone(),
            &bounded,
        )
        .unwrap();
        let BuildPartition::Spilled(hot) = &build.partitions[partition_of_i64(42)] else {
            panic!("expected hot partition spilled");
        };
        assert!(
            hot.projected_table_bytes(join_type.emits_unmatched_build())
                > limit.saturating_sub(build.pinned_resident_bytes())
        );
        assert_eq!(
            collect_i64(&got),
            collect_i64(&expected),
            "join_type={join_type}"
        );
    }
}
