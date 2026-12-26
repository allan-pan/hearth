#![expect(
    clippy::single_range_in_vec_init,
    reason = "tests intentionally pass single-element row-range slices"
)]

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
    StringViewArray, TimestampNanosecondArray,
};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};

use super::*;
use crate::scan::CmpOp;

fn nonzero(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap()
}

fn all_types_batch() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("i32_col", DataType::Int32, true),
        Field::new("i64_col", DataType::Int64, true),
        Field::new("sym", DataType::Utf8View, true),
        Field::new("day", DataType::Date32, true),
        Field::new("price", DataType::Decimal128(15, 2), true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        Field::new("score", DataType::Float64, true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    // 5 rows with block_rows = 2 -> blocks [0..2], [2..4] (all nulls), [4..5] (partial).
    let cols: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![
            Some(10),
            Some(-5),
            None,
            None,
            Some(-20),
        ])),
        Arc::new(Int64Array::from(vec![
            Some(100),
            Some(200),
            None,
            None,
            Some(500),
        ])),
        Arc::new(StringViewArray::from(vec![
            Some("AAPL"),
            Some("GOOG"),
            None,
            None,
            Some("MSFT"),
        ])),
        Arc::new(Date32Array::from(vec![
            Some(19_000),
            Some(19_010),
            None,
            None,
            Some(19_500),
        ])),
        Arc::new(
            Decimal128Array::from(vec![Some(-125), Some(250), None, None, Some(9_999)])
                .with_precision_and_scale(15, 2)
                .unwrap(),
        ),
        Arc::new(TimestampNanosecondArray::from(vec![
            Some(-500),
            Some(1_000),
            None,
            None,
            Some(9_000),
        ])),
        Arc::new(Float64Array::from(vec![
            Some(1.5),
            None,
            None,
            None,
            Some(9.5),
        ])),
        Arc::new(BooleanArray::from(vec![
            Some(true),
            Some(false),
            None,
            None,
            Some(true),
        ])),
    ];
    RecordBatch::try_new(schema, cols).unwrap()
}

#[test]
fn round_trips_all_types_all_null_and_partial_blocks() {
    let batch = all_types_batch();
    let index = BlockIndex::from_batch(&batch, nonzero(2)).unwrap();
    assert_eq!(index.num_blocks(), 3);
    assert_eq!(index.block_row_range(0), 0..2);
    assert_eq!(index.block_row_range(1), 2..4);
    assert_eq!(index.block_row_range(2), 4..5);

    let encoded = index.encode().unwrap();
    let decoded = BlockIndex::decode(&encoded).unwrap();

    assert_eq!(decoded.block_rows(), nonzero(2));
    assert_eq!(decoded.row_count(), 5);
    assert_eq!(decoded.columns(), index.columns());
    assert_eq!(decoded.num_blocks(), 3);

    // Block 0: i32 [-5, 10], null_count 0
    let b0_i32 = decoded.column_block_stats(0, 0);
    assert!(matches!(
        b0_i32.bounds,
        Some((Literal::Int32(-5), Literal::Int32(10)))
    ));
    assert_eq!(b0_i32.null_count, 0);

    // Block 1: all-null across every column
    for col_idx in 0..8 {
        let stat = decoded.column_block_stats(col_idx, 1);
        assert!(stat.bounds.is_none());
        assert_eq!(stat.null_count, 2);
    }

    // Block 2 (partial): Decimal128 and TimestampNanos
    let b2_price = decoded.column_block_stats(4, 2);
    assert!(matches!(
        b2_price.bounds,
        Some((
            Literal::Decimal128 {
                value: 9_999,
                precision: 15,
                scale: 2
            },
            Literal::Decimal128 {
                value: 9_999,
                precision: 15,
                scale: 2
            }
        ))
    ));
    let b2_ts = decoded.column_block_stats(5, 2);
    assert!(matches!(
        b2_ts.bounds,
        Some((
            Literal::TimestampNanos(9_000),
            Literal::TimestampNanos(9_000)
        ))
    ));

    // Unsupported Float64 and Boolean keep null_count with None bounds
    let b0_score = decoded.column_block_stats(6, 0);
    assert!(b0_score.bounds.is_none());
    assert_eq!(b0_score.null_count, 1);

    let b0_flag = decoded.column_block_stats(7, 0);
    assert!(b0_flag.bounds.is_none());
    assert_eq!(b0_flag.null_count, 0);
}

#[test]
fn file_stats_aggregates_multi_block_bounds_and_null_counts() {
    let index = BlockIndex::from_batch(&all_types_batch(), nonzero(2)).unwrap();
    let stats = index.file_stats();
    assert_eq!(stats.len(), 8);

    // i32_col: block 0 [-5, 10], block 1 all-null, block 2 [-20, -20] -> [-20, 10], 2 nulls
    assert_eq!(stats[0].name, "i32_col");
    assert!(matches!(stats[0].min, Some(Literal::Int32(-20))));
    assert!(matches!(stats[0].max, Some(Literal::Int32(10))));
    assert_eq!(stats[0].null_count, 2);

    // sym: block 0 [AAPL, GOOG], block 1 all-null, block 2 [MSFT, MSFT] -> [AAPL, MSFT], 2 nulls
    assert!(matches!(stats[2].min, Some(Literal::Utf8(ref s)) if s == "AAPL"));
    assert!(matches!(stats[2].max, Some(Literal::Utf8(ref s)) if s == "MSFT"));
    assert_eq!(stats[2].null_count, 2);

    // price (Decimal128): [-125, 9_999], 2 nulls
    assert!(matches!(
        stats[4].min,
        Some(Literal::Decimal128 {
            value: -125,
            precision: 15,
            scale: 2
        })
    ));
    assert!(matches!(
        stats[4].max,
        Some(Literal::Decimal128 {
            value: 9_999,
            precision: 15,
            scale: 2
        })
    ));
    assert_eq!(stats[4].null_count, 2);

    // score (Float64): None min/max, 3 nulls across blocks
    assert!(stats[6].min.is_none() && stats[6].max.is_none());
    assert_eq!(stats[6].null_count, 3);
}

#[test]
fn empty_batch_round_trips_and_prunes_to_empty() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::new_empty(schema);
    let index = BlockIndex::from_batch(&batch, DEFAULT_BLOCK_ROWS).unwrap();
    assert_eq!(index.num_blocks(), 0);
    assert_eq!(index.file_stats().len(), 1);
    assert!(index.file_stats()[0].min.is_none());
    assert_eq!(index.file_stats()[0].null_count, 0);

    let decoded = BlockIndex::decode(&index.encode().unwrap()).unwrap();
    assert_eq!(decoded.row_count(), 0);
    assert_eq!(
        decoded.prune(&Predicate::compare("id", CmpOp::Eq, 1i64)),
        PrunedRanges {
            ranges: Vec::new(),
            blocks_total: 0,
            blocks_skipped: 0,
            rows_total: 0,
            rows_skipped: 0,
        }
    );
    assert!(decoded.column_bounds("id", &[0..1]).is_none());
}

#[test]
fn prune_evaluates_all_predicates_and_coalesces_adjacent_blocks() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Float64, true),
    ]));
    // 4 blocks of 2 rows + partial 1 row:
    // b0 (0..2): [1, 2]
    // b1 (2..4): [3, 4]
    // b2 (4..6): [NULL, NULL]
    // b3 (6..8): [10, 11]
    // b4 (8..9): [20]
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                None,
                None,
                Some(10),
                Some(11),
                Some(20),
            ])) as ArrayRef,
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(2.0),
                Some(3.0),
                Some(4.0),
                None,
                None,
                Some(5.0),
                Some(6.0),
                Some(7.0),
            ])) as ArrayRef,
        ],
    )
    .unwrap();
    let idx = BlockIndex::from_batch(&batch, nonzero(2)).unwrap();

    // Coalesces b0 and b1 into 0..4, skips b2 (all-null), b3, b4.
    assert_eq!(
        idx.prune(&Predicate::compare("k", CmpOp::Le, 4i64)),
        PrunedRanges {
            ranges: vec![0..4],
            blocks_total: 5,
            blocks_skipped: 3,
            rows_total: 9,
            rows_skipped: 5,
        }
    );

    // Non-adjacent surviving blocks stay separate (b0 and b4).
    assert_eq!(
        idx.prune(&Predicate::In {
            column: "k".into(),
            values: vec![Literal::Int64(2), Literal::Int64(20)],
        }),
        PrunedRanges {
            ranges: vec![0..2, 8..9],
            blocks_total: 5,
            blocks_skipped: 3,
            rows_total: 9,
            rows_skipped: 6,
        }
    );

    // Empty IN list skips every block, even on unsupported Float64 columns.
    assert_eq!(
        idx.prune(&Predicate::In {
            column: "v".into(),
            values: Vec::new(),
        }),
        PrunedRanges {
            ranges: Vec::new(),
            blocks_total: 5,
            blocks_skipped: 5,
            rows_total: 9,
            rows_skipped: 9,
        }
    );

    // IS NULL matches only b2 (4..6) even on unsupported Float64 column.
    assert_eq!(
        idx.prune(&Predicate::IsNull { column: "v".into() }),
        PrunedRanges {
            ranges: vec![4..6],
            blocks_total: 5,
            blocks_skipped: 4,
            rows_total: 9,
            rows_skipped: 7,
        }
    );

    // AND combines bounds; OR unions them; NOT is conservative.
    assert_eq!(
        idx.prune(&Predicate::And(vec![
            Predicate::compare("k", CmpOp::Ge, 10i64),
            Predicate::compare("k", CmpOp::Lt, 20i64),
        ])),
        PrunedRanges {
            ranges: vec![6..8],
            blocks_total: 5,
            blocks_skipped: 4,
            rows_total: 9,
            rows_skipped: 7,
        }
    );
    assert_eq!(
        idx.prune(&Predicate::Or(vec![
            Predicate::compare("k", CmpOp::Eq, 1i64),
            Predicate::IsNull { column: "k".into() },
        ])),
        PrunedRanges {
            ranges: vec![0..2, 4..6],
            blocks_total: 5,
            blocks_skipped: 3,
            rows_total: 9,
            rows_skipped: 5,
        }
    );
    assert_eq!(
        idx.prune(&Predicate::Not(Box::new(Predicate::compare(
            "k",
            CmpOp::Eq,
            1i64
        )))),
        PrunedRanges {
            ranges: vec![0..9],
            blocks_total: 5,
            blocks_skipped: 0,
            rows_total: 9,
            rows_skipped: 0,
        }
    );
}

#[test]
fn column_bounds_handles_non_null_all_null_empty_ranges_and_unsupported_types() {
    let batch = all_types_batch();
    let idx = BlockIndex::from_batch(&batch, nonzero(2)).unwrap();

    // b0 (0..2): sym in ["AAPL", "GOOG"], no nulls
    assert!(matches!(
        idx.column_bounds("sym", &[0..2]),
        Some(ColumnBounds::Range {
            min: Literal::Utf8(ref lo),
            max: Literal::Utf8(ref hi),
            has_nulls: false,
        }) if lo == "AAPL" && hi == "GOOG"
    ));

    // b1 (2..4): all nulls
    assert!(matches!(
        idx.column_bounds("sym", &[2..4]),
        Some(ColumnBounds::AllNull)
    ));

    // b0 + b1 + b2: ["AAPL", "MSFT"], has_nulls = true
    assert!(matches!(
        idx.column_bounds("sym", &[0..5]),
        Some(ColumnBounds::Range {
            min: Literal::Utf8(ref lo),
            max: Literal::Utf8(ref hi),
            has_nulls: true,
        }) if lo == "AAPL" && hi == "MSFT"
    ));

    // Empty ranges (including interior empty range 1..1) and past-end ranges -> None
    assert!(idx.column_bounds("sym", &[]).is_none());
    assert!(idx.column_bounds("sym", &[1..1]).is_none());
    assert!(idx.column_bounds("sym", &[5..10]).is_none());

    // Float64 has non-null rows without min/max -> None
    assert!(idx.column_bounds("score", &[0..2]).is_none());
    // Missing column -> None
    assert!(idx.column_bounds("missing", &[0..2]).is_none());
}

fn raw_index_bytes(
    block_rows: u32,
    row_count: u64,
    columns: &[&str],
    entries: &[(u32, Option<Literal>, Option<Literal>)],
) -> Vec<u8> {
    let num_blocks = row_count.div_ceil(u64::from(block_rows)) as u32;
    let mut w = PayloadWriter::new();
    w.write_raw(&MAGIC);
    w.write_u32(block_rows);
    w.write_u64(row_count);
    w.write_u32(num_blocks);
    w.write_list(columns, |w, s| w.write_str(s)).unwrap();
    for (null_count, min, max) in entries {
        w.write_u32(*null_count);
        w.write_opt_literal(min.as_ref()).unwrap();
        w.write_opt_literal(max.as_ref()).unwrap();
    }
    w.into_bytes()
}

#[test]
fn decode_rejects_corrupt_header_and_entry_invariants() {
    assert!(BlockIndex::decode(b"BAD!").is_err());

    let batch = all_types_batch();
    let mut bytes = BlockIndex::from_batch(&batch, nonzero(2))
        .unwrap()
        .encode()
        .unwrap();
    // Corrupt num_blocks (bytes 16..20: 4 magic + 4 block_rows + 8 row_count).
    bytes[16..20].copy_from_slice(&99u32.to_le_bytes());
    assert!(BlockIndex::decode(&bytes).is_err());

    // Trailing bytes rejected.
    let mut with_tail = BlockIndex::from_batch(&batch, nonzero(2))
        .unwrap()
        .encode()
        .unwrap();
    with_tail.push(0);
    assert!(BlockIndex::decode(&with_tail).is_err());

    // Duplicate column names rejected.
    let dup_cols = raw_index_bytes(2, 2, &["id", "id"], &[(0, None, None), (0, None, None)]);
    assert!(BlockIndex::decode(&dup_cols).is_err());

    // Entry with null_count > block_len rejected.
    let bad_nulls = raw_index_bytes(2, 1, &["id"], &[(2, None, None)]);
    assert!(BlockIndex::decode(&bad_nulls).is_err());

    // Entry with mismatched min/max presence rejected.
    let half_bound = raw_index_bytes(2, 2, &["id"], &[(0, Some(Literal::Int64(1)), None)]);
    assert!(BlockIndex::decode(&half_bound).is_err());

    // All-null block carrying min/max bounds rejected.
    let all_null_with_bounds = raw_index_bytes(
        2,
        2,
        &["id"],
        &[(2, Some(Literal::Int64(1)), Some(Literal::Int64(2)))],
    );
    assert!(BlockIndex::decode(&all_null_with_bounds).is_err());

    // Inverted bounds (min > max) rejected.
    let inverted = raw_index_bytes(
        2,
        2,
        &["id"],
        &[(0, Some(Literal::Int64(5)), Some(Literal::Int64(1)))],
    );
    assert!(BlockIndex::decode(&inverted).is_err());

    // Mismatched literal variants within one entry rejected.
    let bad_pair = raw_index_bytes(
        2,
        2,
        &["id"],
        &[(0, Some(Literal::Int64(1)), Some(Literal::Int32(2)))],
    );
    assert!(BlockIndex::decode(&bad_pair).is_err());

    // Cross-block literal variant mismatch in the same column rejected.
    let cross_block = raw_index_bytes(
        2,
        4,
        &["id"],
        &[
            (0, Some(Literal::Int64(1)), Some(Literal::Int64(2))),
            (0, Some(Literal::Int32(3)), Some(Literal::Int32(4))),
        ],
    );
    assert!(BlockIndex::decode(&cross_block).is_err());
}

#[test]
fn prune_within_restricts_evaluation_to_given_spans_and_clips_bounds() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int64Array::from(vec![1, 2, 10, 20, 30, 40])) as ArrayRef],
    )
    .unwrap();
    let idx = BlockIndex::from_batch(&batch, nonzero(2)).unwrap();

    // Pred matches blocks 1 ([10..20]) and 2 ([30..40]); restricting to [0..4] keeps only [2..4].
    let pred = Predicate::Compare {
        column: "id".into(),
        op: CmpOp::Ge,
        value: Literal::Int64(10),
    };
    assert_eq!(
        idx.prune_within(&pred, &[0..4]),
        vec![Range { start: 2, end: 4 }]
    );
    // Non-block-aligned span clips surviving block range to the requested span.
    assert_eq!(
        idx.prune_within(&pred, &[3..5]),
        vec![Range { start: 3, end: 5 }]
    );
    assert!(idx.prune_within(&pred, &[0..2]).is_empty());
    assert!(idx.prune_within(&pred, &[]).is_empty());
}

fn slice_by_lengths(batch: &RecordBatch, lengths: &[usize]) -> Vec<RecordBatch> {
    let mut offset = 0;
    let batches: Vec<RecordBatch> = lengths
        .iter()
        .map(|&len| {
            let slice = batch.slice(offset, len);
            offset += len;
            slice
        })
        .collect();
    assert_eq!(offset, batch.num_rows());
    batches
}

fn assert_splits_match(batch: &RecordBatch, stride: NonZeroU32, splits: &[&[usize]]) {
    let schema = batch.schema_ref();
    let expected_bytes = BlockIndex::from_batch(batch, stride)
        .unwrap()
        .encode()
        .unwrap();
    for lengths in splits {
        let batches = slice_by_lengths(batch, lengths);
        let actual = BlockIndex::from_batches(schema, &batches, stride).unwrap();
        assert_eq!(actual.encode().unwrap(), expected_bytes);
    }
}

#[test]
fn from_batches_matches_from_batch_across_arbitrary_splits() {
    let base = all_types_batch();
    assert_splits_match(
        &base,
        nonzero(2),
        &[&[1, 0, 2, 1, 1], &[1, 1, 1, 1, 1], &[0, 5, 0]],
    );
    assert_splits_match(&base, nonzero(4), &[&[1, 3, 1], &[3, 2], &[2, 1, 2]]);

    // 20-row multi-block batch where individual batches both span multiple blocks and split blocks.
    let big = concat_batches(
        base.schema_ref(),
        &[base.clone(), base.clone(), base.clone(), base.clone()],
    )
    .unwrap();
    assert_splits_match(&big, nonzero(4), &[&[3, 7, 1, 0, 9], &[1; 20], &[10, 10]]);
}

#[test]
fn from_batches_handles_empty_inputs_and_rejects_invalid_schemas() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let empty = RecordBatch::new_empty(schema.clone());
    let expected = BlockIndex::from_batch(&empty, DEFAULT_BLOCK_ROWS)
        .unwrap()
        .encode()
        .unwrap();

    let from_none = BlockIndex::from_batches(&schema, &[], DEFAULT_BLOCK_ROWS).unwrap();
    assert_eq!(from_none.encode().unwrap(), expected);

    let from_empty_batches =
        BlockIndex::from_batches(&schema, &[empty.clone(), empty.clone()], DEFAULT_BLOCK_ROWS)
            .unwrap();
    assert_eq!(from_empty_batches.encode().unwrap(), expected);

    let wrong_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let wrong_batch = RecordBatch::new_empty(wrong_schema);
    assert!(matches!(
        BlockIndex::from_batches(&schema, &[empty, wrong_batch], DEFAULT_BLOCK_ROWS),
        Err(StorageError::Plan(_))
    ));

    let dup_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("id", DataType::Int64, false),
    ]));
    assert!(matches!(
        BlockIndex::from_batches(&dup_schema, &[], DEFAULT_BLOCK_ROWS),
        Err(StorageError::Plan(_))
    ));
    let dup_batch = RecordBatch::new_empty(dup_schema);
    assert!(matches!(
        BlockIndex::from_batch(&dup_batch, DEFAULT_BLOCK_ROWS),
        Err(StorageError::Plan(_))
    ));
}
