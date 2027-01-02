use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, PrimitiveArray, StringViewArray};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::{filter_record_batch, max, max_string_view, min, min_string_view};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Decimal128Type, Int32Type, Int64Type, Schema,
    TimeUnit, TimestampNanosecondType,
};
use arrow::record_batch::RecordBatch;
use storage::scan::{CmpOp, Predicate, Projection};
use storage::value::Literal;

use crate::error::{EngineError, EngineResult};
use crate::exec::hash_table::GroupConverter;
use crate::exec::join::{compact_utf8_view, hash_key};
use crate::exec::{SlotId, SlotValue, and_scan_predicate};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RuntimeFilterDemand {
    None,
    EmptyOnly,
    MinMaxOnly,
    MinMaxAndBloom,
}

impl RuntimeFilterDemand {
    pub(crate) fn tracks_empty(self) -> bool {
        !matches!(self, Self::None)
    }

    pub(crate) fn tracks_min_max(self) -> bool {
        matches!(self, Self::MinMaxOnly | Self::MinMaxAndBloom)
    }

    pub(crate) fn tracks_bloom(self) -> bool {
        matches!(self, Self::MinMaxAndBloom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeFilterSpec {
    pub build_slot: SlotId,
    pub key_proj_indices: Vec<Option<usize>>,
}

#[derive(Debug, Clone)]
pub(crate) enum KeyBounds {
    Single(Literal),
    Range { min: Literal, max: Literal },
}

fn finish_bounds<T: Eq>(
    bounds: Option<(T, T)>,
    to_lit: impl Fn(T) -> Literal,
) -> Option<KeyBounds> {
    let (min, max) = bounds?;
    if min == max {
        Some(KeyBounds::Single(to_lit(min)))
    } else {
        Some(KeyBounds::Range {
            min: to_lit(min),
            max: to_lit(max),
        })
    }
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

    pub(crate) fn finish(self) -> Option<KeyBounds> {
        match self {
            Self::Int32(bounds) => finish_bounds(bounds, Literal::Int32),
            Self::Int64(bounds) => finish_bounds(bounds, Literal::Int64),
            Self::Date32(bounds) => finish_bounds(bounds, Literal::Date32),
            Self::Utf8(bounds) => finish_bounds(bounds, Literal::Utf8),
            Self::Decimal128 {
                precision,
                scale,
                bounds,
            } => finish_bounds(bounds, |value| Literal::Decimal128 {
                value,
                precision,
                scale,
            }),
            Self::TimestampNanos(bounds) => finish_bounds(bounds, Literal::TimestampNanos),
            Self::Unsupported => None,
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
        key_ranges: Vec<Option<KeyBounds>>,
        bloom: Option<Arc<SplitBlockBloom>>,
        converter: GroupConverter,
    },
}

struct ActiveBloomFilter {
    bloom: Arc<SplitBlockBloom>,
    converter: GroupConverter,
    col_indices: Vec<usize>,
}

#[derive(Default)]
pub(crate) struct RuntimeFilterScratch {
    key_arrays: Vec<ArrayRef>,
    keep: Vec<bool>,
}

pub(crate) enum RuntimeFilterInit {
    Empty,
    Active(CompiledRuntimeFilters),
}

pub(crate) struct CompiledRuntimeFilters {
    blooms: Vec<ActiveBloomFilter>,
    projected_has_utf8_view: bool,
}

impl CompiledRuntimeFilters {
    pub(crate) fn compile(
        specs: &[RuntimeFilterSpec],
        slots: &[SlotValue],
        projection: &Projection,
        snapshot_schema: &Schema,
        effective_predicate: &mut Predicate,
        enabled: bool,
    ) -> EngineResult<RuntimeFilterInit> {
        let mut blooms = Vec::new();
        let mut any_empty = false;

        for spec in specs {
            let build = spec.build_slot.get(slots)?.as_hash_build()?;
            if !build.join_type.allows_probe_runtime_filter() {
                return Err(EngineError::Execution(format!(
                    "runtime filter for {} cannot attach to {} join build",
                    spec.build_slot, build.join_type
                )));
            }
            if spec.key_proj_indices.len() != build.key_types.len() {
                return Err(EngineError::Execution(format!(
                    "runtime filter for {} has {} keys, expected {}",
                    spec.build_slot,
                    spec.key_proj_indices.len(),
                    build.key_types.len()
                )));
            }

            let mut resolved_cols: Vec<Option<(usize, &str)>> =
                Vec::with_capacity(spec.key_proj_indices.len());
            for (key_idx, proj_opt) in spec.key_proj_indices.iter().enumerate() {
                match *proj_opt {
                    None => resolved_cols.push(None),
                    Some(proj_idx) => {
                        let col_name = projection.columns.get(proj_idx).ok_or_else(|| {
                            EngineError::Execution(format!(
                                "runtime filter projection index {proj_idx} out of bounds for {} projected columns",
                                projection.columns.len()
                            ))
                        })?;
                        let field = snapshot_schema.field_with_name(col_name).map_err(|_| {
                            EngineError::Execution(format!(
                                "runtime filter column '{col_name}' not found in scan schema"
                            ))
                        })?;
                        if field.data_type() != &build.key_types[key_idx] {
                            return Err(EngineError::Execution(format!(
                                "runtime filter column '{col_name}' type {} does not match build key type {}",
                                field.data_type(),
                                build.key_types[key_idx]
                            )));
                        }
                        resolved_cols.push(Some((proj_idx, col_name.as_str())));
                    }
                }
            }

            if !enabled || any_empty {
                continue;
            }

            match &build.runtime_filters {
                None => {}
                Some(RuntimeFilters::Empty) => {
                    any_empty = true;
                }
                Some(RuntimeFilters::Active {
                    key_ranges,
                    bloom,
                    converter,
                }) => {
                    debug_assert_eq!(resolved_cols.len(), key_ranges.len());
                    for (resolved, bounds) in resolved_cols.iter().zip(key_ranges) {
                        if let (Some((_, col_name)), Some(bounds)) = (resolved, bounds) {
                            match bounds {
                                KeyBounds::Single(val) => {
                                    and_scan_predicate(
                                        effective_predicate,
                                        Predicate::compare(*col_name, CmpOp::Eq, val.clone()),
                                    );
                                }
                                KeyBounds::Range { min, max } => {
                                    and_scan_predicate(
                                        effective_predicate,
                                        Predicate::compare(*col_name, CmpOp::Ge, min.clone()),
                                    );
                                    and_scan_predicate(
                                        effective_predicate,
                                        Predicate::compare(*col_name, CmpOp::Le, max.clone()),
                                    );
                                }
                            }
                        }
                    }

                    if let Some(bloom) = bloom
                        && let Some(col_indices) = resolved_cols
                            .iter()
                            .map(|r| r.map(|(idx, _)| idx))
                            .collect::<Option<Vec<usize>>>()
                    {
                        blooms.push(ActiveBloomFilter {
                            bloom: bloom.clone(),
                            converter: converter.clone(),
                            col_indices,
                        });
                    }
                }
            }
        }

        if any_empty {
            return Ok(RuntimeFilterInit::Empty);
        }

        let projected_has_utf8_view = !blooms.is_empty()
            && projection.columns.iter().any(|name| {
                snapshot_schema
                    .field_with_name(name)
                    .is_ok_and(|f| matches!(f.data_type(), DataType::Utf8View))
            });

        Ok(RuntimeFilterInit::Active(Self {
            blooms,
            projected_has_utf8_view,
        }))
    }

    pub(crate) fn has_blooms(&self) -> bool {
        !self.blooms.is_empty()
    }

    pub(crate) fn filter_batch(
        &self,
        batch: RecordBatch,
        scratch: &mut RuntimeFilterScratch,
    ) -> EngineResult<Option<RecordBatch>> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(None);
        }
        if self.blooms.is_empty() {
            return Ok(Some(batch));
        }

        scratch.keep.clear();
        scratch.keep.resize(num_rows, true);
        let mut pass_count = num_rows;

        for bf in &self.blooms {
            scratch.key_arrays.clear();
            for &col_idx in &bf.col_indices {
                scratch.key_arrays.push(batch.column(col_idx).clone());
            }
            let valid = NullBuffer::union_many(scratch.key_arrays.iter().map(|a| a.nulls()))
                .filter(|nulls| nulls.null_count() > 0);
            if let Some(ref v) = valid
                && v.null_count() == num_rows
            {
                return Ok(None);
            }
            let key_rows = bf.converter.convert_columns(&scratch.key_arrays)?;
            for (row_idx, keep) in scratch.keep.iter_mut().enumerate() {
                if !*keep {
                    continue;
                }
                let ok = valid.as_ref().is_none_or(|v| v.is_valid(row_idx))
                    && bf.bloom.contains(hash_key(key_rows.row(row_idx).as_ref()));
                if !ok {
                    *keep = false;
                    pass_count -= 1;
                }
            }
            if pass_count == 0 {
                return Ok(None);
            }
        }

        if pass_count == num_rows {
            return Ok(Some(batch));
        }
        let mask = BooleanArray::new(BooleanBuffer::from(scratch.keep.as_slice()), None);
        let filtered = filter_record_batch(&batch, &mask)?;
        if self.projected_has_utf8_view {
            Ok(Some(compact_utf8_view(filtered)?))
        } else {
            Ok(Some(filtered))
        }
    }
}

#[cfg(test)]
#[path = "runtime_filter_tests.rs"]
mod tests;
