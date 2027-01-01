use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use arrow::array::{Array, AsArray, PrimitiveArray, StringViewArray};
use arrow::buffer::NullBuffer;
use arrow::compute::{max, max_string_view, min, min_string_view};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Decimal128Type, Int32Type, Int64Type, TimeUnit,
    TimestampNanosecondType,
};
use storage::value::Literal;

use crate::exec::hash_table::GroupConverter;

pub(crate) const MIN_BLOOM_BYTES: usize = 2 * 1024;
pub(crate) const MAX_BLOOM_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const MIN_MEMORY_LIMIT_FOR_SPILLED_BLOOM: usize = 1024 * 1024;
const MAX_SPILLED_BLOOM_BYTES: usize = 2 * 1024 * 1024;
const TARGET_BITS_PER_KEY: usize = 10;
const MIN_USEFUL_BITS_PER_KEY: usize = 4;

const SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

#[derive(Debug, Clone)]
pub(crate) struct KeyMinMax {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "consumed by scan runtime filters")
    )]
    pub(crate) min: Literal,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "consumed by scan runtime filters")
    )]
    pub(crate) max: Literal,
}

#[derive(Debug, Clone)]
pub(crate) enum MinMaxAccumulator {
    Int32(Option<(i32, i32)>),
    Int64(Option<(i64, i64)>),
    Date32(Option<(i32, i32)>),
    Utf8(Option<(String, String)>),
    Decimal128 {
        precision: u8,
        scale: i8,
        bounds: Option<(i128, i128)>,
    },
    TimestampNanos(Option<(i64, i64)>),
    Unsupported,
}

impl MinMaxAccumulator {
    pub(crate) fn new(data_type: &DataType) -> Self {
        match data_type {
            DataType::Int32 => Self::Int32(None),
            DataType::Int64 => Self::Int64(None),
            DataType::Date32 => Self::Date32(None),
            DataType::Utf8View => Self::Utf8(None),
            DataType::Decimal128(precision, scale) => Self::Decimal128 {
                precision: *precision,
                scale: *scale,
                bounds: None,
            },
            DataType::Timestamp(TimeUnit::Nanosecond, None) => Self::TimestampNanos(None),
            _ => Self::Unsupported,
        }
    }

    pub(crate) fn update(&mut self, array: &dyn Array, valid: Option<&NullBuffer>) {
        if let Some(valid) = valid {
            assert_eq!(
                valid.len(),
                array.len(),
                "validity mask length must match key array length"
            );
        }
        let valid = valid.filter(|v| v.null_count() > 0);
        match self {
            Self::Int32(bounds) => {
                assert_eq!(array.data_type(), &DataType::Int32);
                update_primitive::<Int32Type>(bounds, array, valid);
            }
            Self::Int64(bounds) => {
                assert_eq!(array.data_type(), &DataType::Int64);
                update_primitive::<Int64Type>(bounds, array, valid);
            }
            Self::Date32(bounds) => {
                assert_eq!(array.data_type(), &DataType::Date32);
                update_primitive::<Date32Type>(bounds, array, valid);
            }
            Self::Utf8(bounds) => {
                assert_eq!(array.data_type(), &DataType::Utf8View);
                if let Some((lo, hi)) = utf8_min_max(array.as_string_view(), valid) {
                    match bounds {
                        Some((cur_lo, cur_hi)) => {
                            if lo < cur_lo.as_str() {
                                cur_lo.clear();
                                cur_lo.push_str(lo);
                            }
                            if hi > cur_hi.as_str() {
                                cur_hi.clear();
                                cur_hi.push_str(hi);
                            }
                        }
                        None => *bounds = Some((lo.to_string(), hi.to_string())),
                    }
                }
            }
            Self::Decimal128 {
                precision,
                scale,
                bounds,
            } => {
                assert_eq!(array.data_type(), &DataType::Decimal128(*precision, *scale));
                update_primitive::<Decimal128Type>(bounds, array, valid);
            }
            Self::TimestampNanos(bounds) => {
                assert_eq!(
                    array.data_type(),
                    &DataType::Timestamp(TimeUnit::Nanosecond, None)
                );
                update_primitive::<TimestampNanosecondType>(bounds, array, valid);
            }
            Self::Unsupported => {}
        }
    }

    pub(crate) fn merge(&mut self, other: Self) {
        match (self, other) {
            (Self::Int32(dst), Self::Int32(src)) => merge_opt_bounds(dst, src),
            (Self::Int64(dst), Self::Int64(src)) => merge_opt_bounds(dst, src),
            (Self::Date32(dst), Self::Date32(src)) => merge_opt_bounds(dst, src),
            (Self::Utf8(dst), Self::Utf8(src)) => merge_opt_bounds(dst, src),
            (
                Self::Decimal128 {
                    precision: dst_p,
                    scale: dst_s,
                    bounds: dst,
                },
                Self::Decimal128 {
                    precision: src_p,
                    scale: src_s,
                    bounds: src,
                },
            ) if *dst_p == src_p && *dst_s == src_s => merge_opt_bounds(dst, src),
            (Self::TimestampNanos(dst), Self::TimestampNanos(src)) => merge_opt_bounds(dst, src),
            (Self::Unsupported, Self::Unsupported) => {}
            _ => unreachable!("merged MinMaxAccumulators must share the same key type"),
        }
    }

    pub(crate) fn finish(self) -> Option<KeyMinMax> {
        match self {
            Self::Int32(Some((min, max))) => Some(KeyMinMax {
                min: Literal::Int32(min),
                max: Literal::Int32(max),
            }),
            Self::Int64(Some((min, max))) => Some(KeyMinMax {
                min: Literal::Int64(min),
                max: Literal::Int64(max),
            }),
            Self::Date32(Some((min, max))) => Some(KeyMinMax {
                min: Literal::Date32(min),
                max: Literal::Date32(max),
            }),
            Self::Utf8(Some((min, max))) => Some(KeyMinMax {
                min: Literal::Utf8(min),
                max: Literal::Utf8(max),
            }),
            Self::Decimal128 {
                precision,
                scale,
                bounds: Some((min, max)),
            } => Some(KeyMinMax {
                min: Literal::Decimal128 {
                    value: min,
                    precision,
                    scale,
                },
                max: Literal::Decimal128 {
                    value: max,
                    precision,
                    scale,
                },
            }),
            Self::TimestampNanos(Some((min, max))) => Some(KeyMinMax {
                min: Literal::TimestampNanos(min),
                max: Literal::TimestampNanos(max),
            }),
            _ => None,
        }
    }
}

fn update_primitive<T>(
    bounds: &mut Option<(T::Native, T::Native)>,
    array: &dyn Array,
    valid: Option<&NullBuffer>,
) where
    T: ArrowPrimitiveType,
    T::Native: Ord,
{
    merge_opt_bounds(bounds, primitive_min_max(array.as_primitive::<T>(), valid));
}

fn merge_opt_bounds<T: Ord>(dst: &mut Option<(T, T)>, src: Option<(T, T)>) {
    let Some((lo, hi)) = src else {
        return;
    };
    match dst {
        Some((cur_lo, cur_hi)) => {
            if lo < *cur_lo {
                *cur_lo = lo;
            }
            if hi > *cur_hi {
                *cur_hi = hi;
            }
        }
        None => *dst = Some((lo, hi)),
    }
}

fn primitive_min_max<T>(
    array: &PrimitiveArray<T>,
    valid: Option<&NullBuffer>,
) -> Option<(T::Native, T::Native)>
where
    T: ArrowPrimitiveType,
    T::Native: Ord,
{
    let Some(valid) = valid else {
        return Some((min(array)?, max(array)?));
    };
    let mut lo: Option<T::Native> = None;
    let mut hi: Option<T::Native> = None;
    for (idx, &val) in array.values().iter().enumerate() {
        if !valid.is_valid(idx) || array.is_null(idx) {
            continue;
        }
        lo = Some(lo.map_or(val, |cur| cur.min(val)));
        hi = Some(hi.map_or(val, |cur| cur.max(val)));
    }
    Some((lo?, hi?))
}

fn utf8_min_max<'a>(
    array: &'a StringViewArray,
    valid: Option<&NullBuffer>,
) -> Option<(&'a str, &'a str)> {
    let Some(valid) = valid else {
        return Some((min_string_view(array)?, max_string_view(array)?));
    };
    let mut lo: Option<&'a str> = None;
    let mut hi: Option<&'a str> = None;
    for idx in 0..array.len() {
        if !valid.is_valid(idx) || array.is_null(idx) {
            continue;
        }
        let val = array.value(idx);
        lo = Some(lo.map_or(val, |cur| cur.min(val)));
        hi = Some(hi.map_or(val, |cur| cur.max(val)));
    }
    Some((lo?, hi?))
}

#[repr(C, align(32))]
struct BloomBlock {
    words: [AtomicU32; 8],
}

impl BloomBlock {
    fn zeroed() -> Self {
        Self {
            words: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }
}

pub(crate) struct SplitBlockBloom {
    blocks: Box<[BloomBlock]>,
    block_mask: usize,
}

impl SplitBlockBloom {
    fn with_bytes(bytes: usize) -> Self {
        debug_assert!(bytes >= size_of::<BloomBlock>() && bytes.is_power_of_two());
        let num_blocks = bytes / size_of::<BloomBlock>();
        let blocks: Box<[BloomBlock]> = (0..num_blocks).map(|_| BloomBlock::zeroed()).collect();
        Self {
            blocks,
            block_mask: num_blocks - 1,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_row_count(row_count: usize) -> Option<Self> {
        Self::for_row_count_within(row_count, None)
    }

    pub(crate) fn for_row_count_within(row_count: usize, max_bytes: Option<usize>) -> Option<Self> {
        if row_count == 0 || row_count.saturating_mul(MIN_USEFUL_BITS_PER_KEY) > MAX_BLOOM_BYTES * 8
        {
            return None;
        }
        let target_bytes = row_count.saturating_mul(TARGET_BITS_PER_KEY).div_ceil(8);
        let bytes = target_bytes
            .checked_next_power_of_two()
            .unwrap_or(MAX_BLOOM_BYTES)
            .clamp(MIN_BLOOM_BYTES, MAX_BLOOM_BYTES);
        if max_bytes.is_some_and(|limit| bytes > limit) {
            return None;
        }
        Some(Self::with_bytes(bytes))
    }

    pub(crate) fn for_spilled_build(memory_limit: usize) -> Option<Self> {
        if memory_limit < MIN_MEMORY_LIMIT_FOR_SPILLED_BLOOM {
            return None;
        }
        let target = (memory_limit / 16).min(MAX_SPILLED_BLOOM_BYTES);
        let bytes = (1usize << target.ilog2()).clamp(MIN_BLOOM_BYTES, MAX_SPILLED_BLOOM_BYTES);
        Some(Self::with_bytes(bytes))
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.blocks.len() * size_of::<BloomBlock>()
    }

    pub(crate) fn bit_count(&self) -> usize {
        self.byte_size() * 8
    }

    pub(crate) fn is_useful_for(&self, row_count: usize) -> bool {
        row_count > 0 && row_count.saturating_mul(MIN_USEFUL_BITS_PER_KEY) <= self.bit_count()
    }

    #[inline]
    fn block_index(&self, hash: u64) -> usize {
        ((hash >> 32) as usize) & self.block_mask
    }

    #[inline]
    pub(crate) fn insert(&self, hash: u64) {
        let block = &self.blocks[self.block_index(hash)];
        let key = hash as u32;
        for (word, &salt) in block.words.iter().zip(&SALT) {
            let mask = 1u32 << (key.wrapping_mul(salt) >> 27);
            if (word.load(Ordering::Relaxed) & mask) == 0 {
                word.fetch_or(mask, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(crate) fn insert_mut(&mut self, hash: u64) {
        let block = &mut self.blocks[self.block_index(hash)];
        let key = hash as u32;
        for (word, &salt) in block.words.iter_mut().zip(&SALT) {
            let mask = 1u32 << (key.wrapping_mul(salt) >> 27);
            *word.get_mut() |= mask;
        }
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "consumed by scan runtime filters")
    )]
    #[inline]
    pub(crate) fn contains(&self, hash: u64) -> bool {
        let block = &self.blocks[self.block_index(hash)];
        let key = hash as u32;
        for (word, &salt) in block.words.iter().zip(&SALT) {
            let mask = 1u32 << (key.wrapping_mul(salt) >> 27);
            if (word.load(Ordering::Relaxed) & mask) == 0 {
                return false;
            }
        }
        true
    }
}

pub(crate) enum RuntimeFilters {
    Empty,
    Active {
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "consumed by scan runtime filters")
        )]
        key_ranges: Vec<Option<KeyMinMax>>,
        bloom: Option<Arc<SplitBlockBloom>>,
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "consumed by scan runtime filters")
        )]
        converter: GroupConverter,
    },
}

#[cfg(test)]
mod tests {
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
            key_ranges: vec![Some(KeyMinMax {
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
        let mm = i32_empty.finish().unwrap();
        assert!(matches!(mm.min, Literal::Int32(-5)));
        assert!(matches!(mm.max, Literal::Int32(42)));

        let mut i64_acc = MinMaxAccumulator::new(&DataType::Int64);
        i64_acc.update(&Int64Array::from(vec![None, Some(100), Some(-200)]), None);
        let mm = i64_acc.finish().unwrap();
        assert!(matches!(mm.min, Literal::Int64(-200)));
        assert!(matches!(mm.max, Literal::Int64(100)));

        let mut d32_acc = MinMaxAccumulator::new(&DataType::Date32);
        d32_acc.update(&Date32Array::from(vec![Some(19_000), Some(18_500)]), None);
        let mm = d32_acc.finish().unwrap();
        assert!(matches!(mm.min, Literal::Date32(18_500)));
        assert!(matches!(mm.max, Literal::Date32(19_000)));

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
        let mm = s_a.finish().unwrap();
        assert!(matches!(mm.min, Literal::Utf8(ref s) if s == "a very long out-of-line string"));
        assert!(matches!(mm.max, Literal::Utf8(ref s) if s == "zebra"));

        let dec_dt = DataType::Decimal128(15, 2);
        let mut dec_acc = MinMaxAccumulator::new(&dec_dt);
        let dec_arr = Decimal128Array::from(vec![Some(500), None, Some(-125)])
            .with_precision_and_scale(15, 2)
            .unwrap();
        dec_acc.update(&dec_arr, None);
        let mm = dec_acc.finish().unwrap();
        assert!(matches!(
            mm.min,
            Literal::Decimal128 {
                value: -125,
                precision: 15,
                scale: 2
            }
        ));
        assert!(matches!(
            mm.max,
            Literal::Decimal128 {
                value: 500,
                precision: 15,
                scale: 2
            }
        ));

        let ts_dt = DataType::Timestamp(TimeUnit::Nanosecond, None);
        let mut ts_acc = MinMaxAccumulator::new(&ts_dt);
        ts_acc.update(
            &TimestampNanosecondArray::from(vec![Some(900), Some(-50), None]),
            None,
        );
        let mm = ts_acc.finish().unwrap();
        assert!(matches!(mm.min, Literal::TimestampNanos(-50)));
        assert!(matches!(mm.max, Literal::TimestampNanos(900)));
    }

    #[test]
    fn min_max_respects_combined_valid_mask_embedded_nulls_slices_and_unsupported_types() {
        let valid = NullBuffer::from(vec![false, true, true, true, false]);
        let mut i64_acc = MinMaxAccumulator::new(&DataType::Int64);
        i64_acc.update(
            &Int64Array::from(vec![Some(-999), Some(10), None, Some(20), Some(999)]),
            Some(&valid),
        );
        let mm = i64_acc.finish().unwrap();
        assert!(matches!(mm.min, Literal::Int64(10)));
        assert!(matches!(mm.max, Literal::Int64(20)));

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
        let mm = str_acc.finish().unwrap();
        assert!(matches!(mm.min, Literal::Utf8(ref s) if s == "cat"));
        assert!(matches!(mm.max, Literal::Utf8(ref s) if s == "dog"));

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
}
