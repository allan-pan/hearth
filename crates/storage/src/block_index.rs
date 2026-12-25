//! Compact per-block min, max, and null index embedded inside `.vortex` files.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::ops::Range;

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
    pub fn from_batch(batch: &RecordBatch, block_rows: NonZeroU32) -> Self {
        let total_rows = batch.num_rows();
        let stride = block_rows.get() as usize;
        let num_blocks = total_rows.div_ceil(stride);
        let schema = batch.schema();
        let columns: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        let mut entries = Vec::with_capacity(columns.len() * num_blocks);

        for column in batch.columns() {
            for block_idx in 0..num_blocks {
                let start = block_idx * stride;
                let len = stride.min(total_rows - start);
                let slice = column.slice(start, len);
                entries.push(BlockColumnStats {
                    bounds: min_max(slice.as_ref()),
                    null_count: slice.null_count() as u32,
                });
            }
        }

        Self {
            block_rows,
            row_count: total_rows as u64,
            columns,
            entries,
        }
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
                let mut overall: Option<(Literal, Literal)> = None;
                let mut bounds_valid = true;
                let mut null_count = 0u64;
                for stat in self.column_entries(col_idx) {
                    null_count += u64::from(stat.null_count);
                    if bounds_valid
                        && let Some((ref b_min, ref b_max)) = stat.bounds
                        && !merge_bounds(&mut overall, b_min, b_max)
                    {
                        overall = None;
                        bounds_valid = false;
                    }
                }
                let (min, max) = overall.unzip();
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
        let mut overall: Option<(Literal, Literal)> = None;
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
                    let (b_min, b_max) = stat.bounds.as_ref()?;
                    if !merge_bounds(&mut overall, b_min, b_max) {
                        return None;
                    }
                }
            }
        }

        if !covered_any {
            return None;
        }
        Some(match overall {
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
        let mut seen_cols = HashSet::with_capacity(columns.len());
        for col in &columns {
            if !seen_cols.insert(col.as_str()) {
                return Err(StorageError::Internal(format!(
                    "duplicate column '{col}' in block index"
                )));
            }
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

fn merge_bounds(acc: &mut Option<(Literal, Literal)>, min: &Literal, max: &Literal) -> bool {
    match acc {
        None => {
            *acc = Some((min.clone(), max.clone()));
            true
        }
        Some((cur_min, cur_max)) => {
            let Some(min_ord) = min.compare(cur_min) else {
                return false;
            };
            let Some(max_ord) = max.compare(cur_max) else {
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

#[cfg(test)]
#[expect(
    clippy::single_range_in_vec_init,
    reason = "tests intentionally pass single-element row-range slices"
)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
        StringViewArray, TimestampNanosecondArray,
    };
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
        let index = BlockIndex::from_batch(&batch, nonzero(2));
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
        let index = BlockIndex::from_batch(&all_types_batch(), nonzero(2));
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
        let index = BlockIndex::from_batch(&batch, DEFAULT_BLOCK_ROWS);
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
        let idx = BlockIndex::from_batch(&batch, nonzero(2));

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
        let idx = BlockIndex::from_batch(&batch, nonzero(2));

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
        let mut bytes = BlockIndex::from_batch(&batch, nonzero(2)).encode().unwrap();
        // Corrupt num_blocks (bytes 16..20: 4 magic + 4 block_rows + 8 row_count).
        bytes[16..20].copy_from_slice(&99u32.to_le_bytes());
        assert!(BlockIndex::decode(&bytes).is_err());

        // Trailing bytes rejected.
        let mut with_tail = BlockIndex::from_batch(&batch, nonzero(2)).encode().unwrap();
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
        let idx = BlockIndex::from_batch(&batch, nonzero(2));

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
}
