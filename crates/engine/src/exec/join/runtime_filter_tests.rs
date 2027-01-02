use std::mem::align_of;

use arrow::array::{
    BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
    TimestampNanosecondArray,
};

use super::*;
use crate::exec::hash_table::build_converter;
use crate::exec::join::hash_key;

#[test]
fn runtime_filters_distinguishes_empty_and_active_builds() {
    let empty = RuntimeFilters::Empty;
    assert!(matches!(empty, RuntimeFilters::Empty));

    let converter = build_converter(&[DataType::Int64]).unwrap();
    let keys: arrow::array::ArrayRef = Arc::new(Int64Array::from(vec![1, 10]));
    let rows = converter.convert_columns(&[keys]).unwrap();
    let mut bloom = SplitBlockBloom::for_row_count(16).unwrap();
    for row in rows.iter() {
        bloom.insert_mut(hash_key(row.as_ref()));
    }
    let active = RuntimeFilters::Active {
        key_ranges: vec![Some(KeyBounds::Range {
            min: Literal::Int64(1),
            max: Literal::Int64(10),
        })],
        bloom: Some(Arc::new(bloom)),
        converter,
    };
    let RuntimeFilters::Active {
        key_ranges,
        bloom: Some(bloom),
        converter,
    } = active
    else {
        panic!("expected active runtime filters");
    };
    assert_eq!(key_ranges.len(), 1);
    let probe: arrow::array::ArrayRef = Arc::new(Int64Array::from(vec![10]));
    let probe_rows = converter.convert_columns(&[probe]).unwrap();
    assert!(bloom.contains(hash_key(probe_rows.row(0).as_ref())));
}

#[test]
fn min_max_accumulates_and_merges_all_supported_types() {
    let mut i32_a = MinMaxAccumulator::new(&DataType::Int32);
    let mut i32_b = MinMaxAccumulator::new(&DataType::Int32);
    i32_a.update(&Int32Array::from(vec![Some(10), None, Some(-5)]), None);
    i32_b.update(&Int32Array::from(vec![Some(42), Some(0)]), None);
    i32_a.merge(i32_b);
    i32_a.merge(MinMaxAccumulator::new(&DataType::Int32));
    let mut i32_empty = MinMaxAccumulator::new(&DataType::Int32);
    i32_empty.merge(i32_a);
    assert!(matches!(
        i32_empty.finish(),
        Some(KeyBounds::Range {
            min: Literal::Int32(-5),
            max: Literal::Int32(42),
        })
    ));

    let mut i64_single = MinMaxAccumulator::new(&DataType::Int64);
    i64_single.update(&Int64Array::from(vec![None, Some(7), Some(7)]), None);
    assert!(matches!(
        i64_single.finish(),
        Some(KeyBounds::Single(Literal::Int64(7)))
    ));

    let mut i64_acc = MinMaxAccumulator::new(&DataType::Int64);
    i64_acc.update(&Int64Array::from(vec![None, Some(100), Some(-200)]), None);
    assert!(matches!(
        i64_acc.finish(),
        Some(KeyBounds::Range {
            min: Literal::Int64(-200),
            max: Literal::Int64(100),
        })
    ));

    let mut d32_acc = MinMaxAccumulator::new(&DataType::Date32);
    d32_acc.update(&Date32Array::from(vec![Some(19_000), Some(18_500)]), None);
    assert!(matches!(
        d32_acc.finish(),
        Some(KeyBounds::Range {
            min: Literal::Date32(18_500),
            max: Literal::Date32(19_000),
        })
    ));

    let mut s_a = MinMaxAccumulator::new(&DataType::Utf8View);
    let mut s_b = MinMaxAccumulator::new(&DataType::Utf8View);
    s_a.update(
        &StringViewArray::from(vec![
            Some("mid"),
            None,
            Some("a very long out-of-line string"),
        ]),
        None,
    );
    s_b.update(
        &StringViewArray::from(vec![Some("zebra"), Some("ant")]),
        None,
    );
    s_a.merge(s_b);
    assert!(matches!(
        s_a.finish(),
        Some(KeyBounds::Range {
            min: Literal::Utf8(ref lo),
            max: Literal::Utf8(ref hi),
        }) if lo == "a very long out-of-line string" && hi == "zebra"
    ));

    let dec_dt = DataType::Decimal128(15, 2);
    let mut dec_acc = MinMaxAccumulator::new(&dec_dt);
    let dec_arr = Decimal128Array::from(vec![Some(500), None, Some(-125)])
        .with_precision_and_scale(15, 2)
        .unwrap();
    dec_acc.update(&dec_arr, None);
    assert!(matches!(
        dec_acc.finish(),
        Some(KeyBounds::Range {
            min: Literal::Decimal128 {
                value: -125,
                precision: 15,
                scale: 2,
            },
            max: Literal::Decimal128 {
                value: 500,
                precision: 15,
                scale: 2,
            },
        })
    ));

    let ts_dt = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let mut ts_acc = MinMaxAccumulator::new(&ts_dt);
    ts_acc.update(
        &TimestampNanosecondArray::from(vec![Some(900), Some(-50), None]),
        None,
    );
    assert!(matches!(
        ts_acc.finish(),
        Some(KeyBounds::Range {
            min: Literal::TimestampNanos(-50),
            max: Literal::TimestampNanos(900),
        })
    ));
}

#[test]
fn min_max_respects_combined_valid_mask_embedded_nulls_slices_and_unsupported_types() {
    let valid = NullBuffer::from(vec![false, true, true, true, false]);
    let mut i64_acc = MinMaxAccumulator::new(&DataType::Int64);
    i64_acc.update(
        &Int64Array::from(vec![Some(-999), Some(10), None, Some(20), Some(999)]),
        Some(&valid),
    );
    assert!(matches!(
        i64_acc.finish(),
        Some(KeyBounds::Range {
            min: Literal::Int64(10),
            max: Literal::Int64(20),
        })
    ));

    let full_str = StringViewArray::from(vec![
        Some("000"),
        Some("aaa"),
        Some("cat"),
        None,
        Some("dog"),
        Some("zzz"),
    ]);
    let sliced_str = full_str.slice(1, 5);
    let mut str_acc = MinMaxAccumulator::new(&DataType::Utf8View);
    str_acc.update(&sliced_str, Some(&valid));
    assert!(matches!(
        str_acc.finish(),
        Some(KeyBounds::Range {
            min: Literal::Utf8(ref lo),
            max: Literal::Utf8(ref hi),
        }) if lo == "cat" && hi == "dog"
    ));

    let all_masked = NullBuffer::from(vec![false, false]);
    let mut empty_acc = MinMaxAccumulator::new(&DataType::Int64);
    empty_acc.update(&Int64Array::from(vec![Some(1), Some(2)]), Some(&all_masked));
    assert!(empty_acc.finish().is_none());

    let mut f64_acc = MinMaxAccumulator::new(&DataType::Float64);
    f64_acc.update(&Float64Array::from(vec![1.0, 2.0]), None);
    assert!(f64_acc.finish().is_none());

    let mut bool_acc = MinMaxAccumulator::new(&DataType::Boolean);
    bool_acc.update(&BooleanArray::from(vec![true, false]), None);
    assert!(bool_acc.finish().is_none());

    let mut tz_acc = MinMaxAccumulator::new(&DataType::Timestamp(
        TimeUnit::Nanosecond,
        Some("UTC".into()),
    ));
    tz_acc.update(
        &TimestampNanosecondArray::from(vec![Some(1)]).with_timezone("UTC"),
        None,
    );
    assert!(tz_acc.finish().is_none());
}

#[test]
fn split_block_bloom_alignment_sizing_and_caps() {
    assert_eq!(size_of::<BloomBlock>(), 32);
    assert_eq!(align_of::<BloomBlock>(), 32);

    assert!(SplitBlockBloom::for_row_count(0).is_none());
    assert_eq!(
        SplitBlockBloom::for_row_count(1).unwrap().byte_size(),
        MIN_BLOOM_BYTES
    );
    assert_eq!(
        SplitBlockBloom::for_row_count(2_000_000)
            .unwrap()
            .byte_size(),
        MAX_BLOOM_BYTES
    );
    let max_rows = MAX_BLOOM_BYTES * 8 / MIN_USEFUL_BITS_PER_KEY;
    assert_eq!(
        SplitBlockBloom::for_row_count(max_rows)
            .unwrap()
            .byte_size(),
        MAX_BLOOM_BYTES
    );
    assert!(SplitBlockBloom::for_row_count(max_rows + 1).is_none());
    assert!(SplitBlockBloom::for_row_count(usize::MAX).is_none());

    assert!(SplitBlockBloom::for_spilled_build(512 * 1024).is_none());
    assert_eq!(
        SplitBlockBloom::for_spilled_build(1024 * 1024)
            .unwrap()
            .byte_size(),
        64 * 1024
    );
    assert_eq!(
        SplitBlockBloom::for_spilled_build(20 * 1024 * 1024)
            .unwrap()
            .byte_size(),
        1024 * 1024
    );
    assert_eq!(
        SplitBlockBloom::for_spilled_build(64 * 1024 * 1024)
            .unwrap()
            .byte_size(),
        MAX_SPILLED_BLOOM_BYTES
    );

    let small = SplitBlockBloom::for_row_count(100).unwrap();
    let max_useful = small.bit_count() / MIN_USEFUL_BITS_PER_KEY;
    assert!(!small.is_useful_for(0));
    assert!(small.is_useful_for(max_useful));
    assert!(!small.is_useful_for(max_useful + 1));
}

#[test]
fn split_block_bloom_zero_false_negatives_and_low_fpr() {
    const N: u64 = 100_000;
    let mut bloom = SplitBlockBloom::for_row_count(N as usize).unwrap();
    for k in 0..N {
        bloom.insert_mut(hash_key(&k.to_le_bytes()));
    }

    for k in 0..N {
        assert!(
            bloom.contains(hash_key(&k.to_le_bytes())),
            "false negative for key {k}"
        );
    }

    let false_positives = (N..2 * N)
        .filter(|k| bloom.contains(hash_key(&k.to_le_bytes())))
        .count();
    let fpr = false_positives as f64 / N as f64;
    assert!(fpr < 0.03, "unexpectedly high FPR: {fpr:.4}");
}

#[test]
fn split_block_bloom_concurrent_insert_and_partition_bit_independence() {
    const N: u64 = 20_000;
    let bloom = Arc::new(SplitBlockBloom::for_row_count(N as usize).unwrap());
    let mask_low_58 = (1u64 << 58) - 1;
    let fixed_top_bits = 17u64 << 58;

    std::thread::scope(|scope| {
        for t in 0..4u64 {
            let bloom = bloom.clone();
            scope.spawn(move || {
                for k in (t..N).step_by(4) {
                    let h = (hash_key(&k.to_le_bytes()) & mask_low_58) | fixed_top_bits;
                    bloom.insert(h);
                }
            });
        }
    });

    for k in 0..N {
        let h = (hash_key(&k.to_le_bytes()) & mask_low_58) | fixed_top_bits;
        assert!(bloom.contains(h));
    }

    let false_positives = (N..2 * N)
        .filter(|k| {
            let h = (hash_key(&k.to_le_bytes()) & mask_low_58) | fixed_top_bits;
            bloom.contains(h)
        })
        .count();
    let fpr = false_positives as f64 / N as f64;
    assert!(
        fpr < 0.03,
        "FPR degraded with fixed top radix bits: {fpr:.4}"
    );
}
