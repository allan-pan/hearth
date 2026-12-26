//! Compact per-block min, max, and null index embedded inside `.vortex` files.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::ops::Range;

use arrow::array::Array;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;

use crate::codec::{PayloadReader, PayloadWriter};
use crate::error::{StorageError, StorageResult};
use crate::scan::{ColumnStatView, Predicate, can_match_stats};
use crate::table::ColumnStats;
use crate::value::{Literal, min_max};

/// Vortex metadata segment key storing the serialized [`BlockIndex`].
pub const BLOCK_INDEX_METADATA_KEY: &str = "hearth.block_index.v1";

/// Default row stride for intra-file block statistics.
pub const BLOCK_ROWS: u32 = 8_192;

/// Non-zero form of [`BLOCK_ROWS`].
pub const DEFAULT_BLOCK_ROWS: NonZeroU32 =
    NonZeroU32::new(BLOCK_ROWS).expect("BLOCK_ROWS is non-zero");

const MAGIC: [u8; 4] = *b"HBI1";

#[derive(Debug, Clone)]
pub struct BlockColumnStats {
    pub bounds: Option<(Literal, Literal)>,
    pub null_count: u32,
}

#[derive(Debug, Clone)]
pub struct BlockIndex {
    block_rows: NonZeroU32,
    row_count: u64,
    columns: Vec<String>,
    /// Column-major: `entries[col_idx * num_blocks + block_idx]`.
    entries: Vec<BlockColumnStats>,
}

#[derive(Debug, Clone)]
pub enum ColumnBounds {
    AllNull,
    Range {
        min: Literal,
        max: Literal,
        has_nulls: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrunedRanges {
    pub ranges: Vec<Range<u64>>,
    pub blocks_total: u64,
    pub blocks_skipped: u64,
    pub rows_total: u64,
    pub rows_skipped: u64,
}

impl BlockIndex {
    pub fn from_batch(batch: &RecordBatch, block_rows: NonZeroU32) -> StorageResult<Self> {
        Self::from_batches(batch.schema_ref(), std::slice::from_ref(batch), block_rows)
    }

    pub fn from_batches(
        schema: &Schema,
        batches: &[RecordBatch],
        block_rows: NonZeroU32,
    ) -> StorageResult<Self> {
        if let Some(dup) = find_duplicate_column(schema.fields().iter().map(|f| f.name().as_str()))
        {
            return Err(StorageError::Plan(format!(
                "duplicate column '{dup}' in block index schema"
            )));
        }
        let columns: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();

        let mut total_rows = 0u64;
        for batch in batches {
            if batch.schema_ref().as_ref() != schema {
                return Err(StorageError::Plan(
                    "batch schema does not match block index schema".into(),
                ));
            }
            total_rows = total_rows
                .checked_add(batch.num_rows() as u64)
                .ok_or_else(|| StorageError::Internal("block index row count overflow".into()))?;
        }

        let stride = block_rows.get() as usize;
        let num_blocks = u32::try_from(total_rows.div_ceil(u64::from(block_rows.get())))
            .ok()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| StorageError::Internal("block index block count exceeds u32".into()))?;
        let entry_count = columns
            .len()
            .checked_mul(num_blocks)
            .ok_or_else(|| StorageError::Internal("block index entry count overflow".into()))?;
        let mut entries = Vec::with_capacity(entry_count);

        for col_idx in 0..columns.len() {
            let mut filled = 0usize;
            let mut nulls = 0u32;
            let mut bounds = BoundsAcc::default();

            for batch in batches {
                let col = batch.column(col_idx);
                let mut offset = 0usize;
                while offset < col.len() {
                    let take = (stride - filled).min(col.len() - offset);
                    let slice = col.slice(offset, take);
                    nulls += slice.null_count() as u32;
                    bounds.merge_array(slice.as_ref());
                    offset += take;
                    filled += take;
                    if filled == stride {
                        entries.push(BlockColumnStats {
                            bounds: std::mem::take(&mut bounds).into_option(),
                            null_count: nulls,
                        });
                        filled = 0;
                        nulls = 0;
                    }
                }
            }

            if filled > 0 {
                entries.push(BlockColumnStats {
                    bounds: bounds.into_option(),
                    null_count: nulls,
                });
            }
        }

        Ok(Self {
            block_rows,
            row_count: total_rows,
            columns,
            entries,
        })
    }

    pub fn block_rows(&self) -> NonZeroU32 {
        self.block_rows
    }

    pub fn row_count(&self) -> u64 {
        self.row_count
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn num_blocks(&self) -> usize {
        self.row_count.div_ceil(u64::from(self.block_rows.get())) as usize
    }

    pub fn block_row_range(&self, block_idx: usize) -> Range<u64> {
        block_range(self.row_count, self.block_rows, block_idx)
    }

    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|col| col == name)
    }

    pub fn column_entries(&self, col_idx: usize) -> &[BlockColumnStats] {
        let num_blocks = self.num_blocks();
        let base = col_idx * num_blocks;
        &self.entries[base..base + num_blocks]
    }

    pub fn column_block_stats(&self, col_idx: usize, block_idx: usize) -> &BlockColumnStats {
        &self.column_entries(col_idx)[block_idx]
    }

    /// Aggregates per-block bounds into file-level [`ColumnStats`] without rescanning the batch.
    pub fn file_stats(&self) -> Vec<ColumnStats> {
        self.columns
            .iter()
            .enumerate()
            .map(|(col_idx, name)| {
                let mut bounds = BoundsAcc::default();
                let mut null_count = 0u64;
                for (block_idx, stat) in self.column_entries(col_idx).iter().enumerate() {
                    let br = self.block_row_range(block_idx);
                    let block_len = br.end - br.start;
                    let nulls = u64::from(stat.null_count);
                    null_count += nulls;
                    if nulls < block_len {
                        let pair = stat.bounds.as_ref().map(|(lo, hi)| (lo, hi));
                        let _ = bounds.merge_non_null(pair);
                    }
                }
                let (min, max) = bounds.into_option().unzip();
                ColumnStats {
                    name: name.clone(),
                    min,
                    max,
                    null_count,
                }
            })
            .collect()
    }

    fn block_matches(&self, predicate: &Predicate, block_idx: usize, block_len: u64) -> bool {
        can_match_stats(predicate, block_len, &|col| {
            let col_idx = self.column_index(col)?;
            let stat = self.column_block_stats(col_idx, block_idx);
            Some(ColumnStatView {
                bounds: stat.bounds.as_ref().map(|(lo, hi)| (lo, hi)),
                null_count: u64::from(stat.null_count),
            })
        })
    }

    pub fn prune(&self, predicate: &Predicate) -> PrunedRanges {
        let num_blocks = self.num_blocks();
        let mut ranges: Vec<Range<u64>> = Vec::new();
        let mut blocks_skipped = 0u64;
        let mut rows_skipped = 0u64;

        for block_idx in 0..num_blocks {
            let range = self.block_row_range(block_idx);
            let block_len = range.end - range.start;
            if self.block_matches(predicate, block_idx, block_len) {
                match ranges.last_mut() {
                    Some(last) if last.end == range.start => last.end = range.end,
                    _ => ranges.push(range),
                }
            } else {
                blocks_skipped += 1;
                rows_skipped += block_len;
            }
        }

        PrunedRanges {
            ranges,
            blocks_total: num_blocks as u64,
            blocks_skipped,
            rows_total: self.row_count,
            rows_skipped,
        }
    }

    /// Evaluates `predicate` against only the blocks intersecting `within`, returning coalesced
    /// surviving row ranges.
    pub fn prune_within(&self, predicate: &Predicate, within: &[Range<u64>]) -> Vec<Range<u64>> {
        let num_blocks = self.num_blocks();
        if num_blocks == 0 || within.is_empty() {
            return Vec::new();
        }
        let stride = u64::from(self.block_rows.get());
        let mut ranges: Vec<Range<u64>> = Vec::new();
        for span in within {
            let start = span.start.min(self.row_count);
            let end = span.end.min(self.row_count);
            if start >= end {
                continue;
            }
            let first_block = (start / stride) as usize;
            let last_block_excl = end.div_ceil(stride) as usize;
            for block_idx in first_block..last_block_excl {
                let block_range = self.block_row_range(block_idx);
                let block_len = block_range.end - block_range.start;
                if self.block_matches(predicate, block_idx, block_len) {
                    let clipped = Range {
                        start: block_range.start.max(start),
                        end: block_range.end.min(end),
                    };
                    match ranges.last_mut() {
                        Some(last) if last.end == clipped.start => last.end = clipped.end,
                        _ => ranges.push(clipped),
                    }
                }
            }
        }
        ranges
    }

    /// Returns bounds for `column` across all blocks intersecting `ranges`.
    ///
    /// Returns `None` when `column` is missing, `ranges` covers no rows, or any covered block
    /// contains non-null rows without min/max bounds (for example `Float64` or `Boolean` columns).
    pub fn column_bounds(&self, column: &str, ranges: &[Range<u64>]) -> Option<ColumnBounds> {
        let col_idx = self.column_index(column)?;
        let num_blocks = self.num_blocks();
        if num_blocks == 0 || ranges.is_empty() {
            return None;
        }

        let stride = u64::from(self.block_rows.get());
        let col_entries = self.column_entries(col_idx);
        let mut covered_any = false;
        let mut bounds = BoundsAcc::default();
        let mut has_nulls = false;

        for range in ranges {
            let start = range.start.min(self.row_count);
            let end = range.end.min(self.row_count);
            if start >= end {
                continue;
            }
            covered_any = true;
            let first_block = (start / stride) as usize;
            let last_block_excl = end.div_ceil(stride) as usize;
            for (block_idx, stat) in col_entries
                .iter()
                .enumerate()
                .take(last_block_excl)
                .skip(first_block)
            {
                let br = self.block_row_range(block_idx);
                let block_len = br.end - br.start;
                let nulls = u64::from(stat.null_count);
                if nulls > 0 {
                    has_nulls = true;
                }
                if nulls < block_len {
                    let pair = stat.bounds.as_ref().map(|(lo, hi)| (lo, hi));
                    if !bounds.merge_non_null(pair) {
                        return None;
                    }
                }
            }
        }

        if !covered_any {
            return None;
        }
        Some(match bounds.into_option() {
            Some((min, max)) => ColumnBounds::Range {
                min,
                max,
                has_nulls,
            },
            None => ColumnBounds::AllNull,
        })
    }

    pub fn encode(&self) -> StorageResult<Vec<u8>> {
        let num_blocks = u32::try_from(self.num_blocks())
            .map_err(|_| StorageError::Internal("block index block count exceeds u32".into()))?;

        let mut writer = PayloadWriter::new();
        writer.write_raw(&MAGIC);
        writer.write_u32(self.block_rows.get());
        writer.write_u64(self.row_count);
        writer.write_u32(num_blocks);
        writer.write_list(&self.columns, |w, name| w.write_str(name))?;

        for entry in &self.entries {
            writer.write_u32(entry.null_count);
            let (min, max) = match &entry.bounds {
                Some((lo, hi)) => (Some(lo), Some(hi)),
                None => (None, None),
            };
            writer.write_opt_literal(min)?;
            writer.write_opt_literal(max)?;
        }
        Ok(writer.into_bytes())
    }

    pub fn decode(bytes: &[u8]) -> StorageResult<Self> {
        let mut reader = PayloadReader::new(bytes);
        let magic = reader.read_exact::<4>()?;
        if magic != MAGIC {
            return Err(StorageError::Internal(
                "invalid block index magic bytes".into(),
            ));
        }

        let block_rows = NonZeroU32::new(reader.read_u32()?)
            .ok_or_else(|| StorageError::Internal("block index block_rows must be > 0".into()))?;
        let row_count = reader.read_u64()?;
        let num_blocks_u32 = reader.read_u32()?;
        let expected_blocks = row_count.div_ceil(u64::from(block_rows.get()));
        if u64::from(num_blocks_u32) != expected_blocks {
            return Err(StorageError::Internal(format!(
                "block index num_blocks {num_blocks_u32} does not match row_count {row_count} / block_rows {block_rows}"
            )));
        }
        let num_blocks = num_blocks_u32 as usize;

        let columns = reader.read_list(PayloadReader::read_str)?;
        if let Some(dup) = find_duplicate_column(columns.iter().map(String::as_str)) {
            return Err(StorageError::Internal(format!(
                "duplicate column '{dup}' in block index"
            )));
        }

        let entry_count = columns
            .len()
            .checked_mul(num_blocks)
            .ok_or_else(|| StorageError::Internal("block index entry count overflow".into()))?;

        // Each entry takes at least 6 bytes on disk (4-byte null_count + 2 literal tags).
        let mut entries = Vec::with_capacity(entry_count.min(bytes.len() / 6));
        for col_name in &columns {
            let mut col_sample: Option<Literal> = None;
            for block_idx in 0..num_blocks {
                let br = block_range(row_count, block_rows, block_idx);
                let block_len = br.end - br.start;
                let null_count = reader.read_u32()?;
                let min = reader.read_opt_literal()?;
                let max = reader.read_opt_literal()?;
                if u64::from(null_count) > block_len {
                    return Err(StorageError::Internal(format!(
                        "block index null_count {null_count} exceeds block length {block_len}"
                    )));
                }
                let bounds = match (min, max) {
                    (None, None) => None,
                    (Some(lo), Some(hi)) => {
                        if u64::from(null_count) == block_len {
                            return Err(StorageError::Internal(format!(
                                "all-null block in column '{col_name}' cannot carry min/max bounds"
                            )));
                        }
                        if !matches!(lo.compare(&hi), Some(Ordering::Less | Ordering::Equal)) {
                            return Err(StorageError::Internal(format!(
                                "invalid block bounds (min > max or incompatible types) in column '{col_name}'"
                            )));
                        }
                        if let Some(ref sample) = col_sample {
                            if sample.compare(&lo).is_none() {
                                return Err(StorageError::Internal(format!(
                                    "inconsistent literal types across blocks in column '{col_name}'"
                                )));
                            }
                        } else {
                            col_sample = Some(lo.clone());
                        }
                        Some((lo, hi))
                    }
                    _ => {
                        return Err(StorageError::Internal(
                            "block index entry must have both min and max or neither".into(),
                        ));
                    }
                };
                entries.push(BlockColumnStats { bounds, null_count });
            }
        }

        reader.finish()?;
        Ok(Self {
            block_rows,
            row_count,
            columns,
            entries,
        })
    }
}

fn block_range(row_count: u64, block_rows: NonZeroU32, block_idx: usize) -> Range<u64> {
    let stride = u64::from(block_rows.get());
    let start = (block_idx as u64).saturating_mul(stride).min(row_count);
    let end = start.saturating_add(stride).min(row_count);
    start..end
}

fn find_duplicate_column<'a>(cols: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let mut seen = HashSet::new();
    cols.into_iter().find(|&col| !seen.insert(col))
}

#[derive(Default)]
enum BoundsAcc {
    #[default]
    Empty,
    Range(Literal, Literal),
    Invalid,
}

impl BoundsAcc {
    fn merge_owned(&mut self, min: Literal, max: Literal) -> bool {
        match self {
            Self::Invalid => false,
            Self::Empty => {
                *self = Self::Range(min, max);
                true
            }
            Self::Range(cur_min, cur_max) => {
                let (Some(min_ord), Some(max_ord)) = (min.compare(cur_min), max.compare(cur_max))
                else {
                    *self = Self::Invalid;
                    return false;
                };
                if min_ord.is_lt() {
                    *cur_min = min;
                }
                if max_ord.is_gt() {
                    *cur_max = max;
                }
                true
            }
        }
    }

    fn merge_array(&mut self, slice: &dyn Array) {
        if matches!(self, Self::Invalid) || slice.null_count() == slice.len() {
            return;
        }
        match min_max(slice) {
            Some((lo, hi)) => {
                let _ = self.merge_owned(lo, hi);
            }
            None => *self = Self::Invalid,
        }
    }

    fn merge_non_null(&mut self, bounds: Option<(&Literal, &Literal)>) -> bool {
        let Some((min, max)) = bounds else {
            *self = Self::Invalid;
            return false;
        };
        match self {
            Self::Invalid => false,
            Self::Empty => {
                *self = Self::Range(min.clone(), max.clone());
                true
            }
            Self::Range(cur_min, cur_max) => {
                let (Some(min_ord), Some(max_ord)) = (min.compare(cur_min), max.compare(cur_max))
                else {
                    *self = Self::Invalid;
                    return false;
                };
                if min_ord.is_lt() {
                    *cur_min = min.clone();
                }
                if max_ord.is_gt() {
                    *cur_max = max.clone();
                }
                true
            }
        }
    }

    fn into_option(self) -> Option<(Literal, Literal)> {
        match self {
            Self::Range(min, max) => Some((min, max)),
            Self::Empty | Self::Invalid => None,
        }
    }
}

#[cfg(test)]
#[path = "block_index_tests.rs"]
mod tests;
