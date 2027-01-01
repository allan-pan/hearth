use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow::record_batch::RecordBatch;
use arrow::row::Rows;

use crate::error::{EngineError, EngineResult};
use crate::exec::join::hash_rows;

const EMPTY: u32 = u32::MAX;
const MIN_BUCKETS: usize = 16;

pub(crate) struct PartitionHashTable {
    batch: RecordBatch,
    keys: Rows,
    hashes: Vec<u64>,
    buckets: Vec<u32>,
    next: Vec<u32>,
    matched: Option<Vec<AtomicU64>>,
}

impl PartitionHashTable {
    pub(crate) fn build(
        batch: RecordBatch,
        keys: Rows,
        hashes: Option<Vec<u64>>,
        track_matches: bool,
    ) -> EngineResult<Self> {
        let num_rows = batch.num_rows();
        if keys.num_rows() != num_rows {
            return Err(EngineError::Execution(format!(
                "partition hash table key row count {} does not match batch row count {num_rows}",
                keys.num_rows()
            )));
        }
        if num_rows >= EMPTY as usize {
            return Err(EngineError::Execution(
                "hash join partition exceeds u32::MAX - 1 rows".to_string(),
            ));
        }

        let hashes = match hashes {
            Some(hashes) => {
                if hashes.len() != num_rows {
                    return Err(EngineError::Execution(format!(
                        "partition hash table hash count {} does not match batch row count {num_rows}",
                        hashes.len()
                    )));
                }
                hashes
            }
            None => {
                let mut computed = Vec::with_capacity(num_rows);
                hash_rows(&keys, &mut computed);
                computed
            }
        };

        let (buckets, next) = if num_rows == 0 {
            (Vec::new(), Vec::new())
        } else {
            let num_buckets = bucket_count_for(num_rows);
            let mask = num_buckets - 1;
            let mut buckets = vec![EMPTY; num_buckets];
            let mut next = vec![EMPTY; num_rows];
            for (row_idx, &hash) in hashes.iter().enumerate().rev() {
                let bucket = (hash as usize) & mask;
                next[row_idx] = buckets[bucket];
                buckets[bucket] = row_idx as u32;
            }
            (buckets, next)
        };

        let matched = track_matches.then(|| {
            (0..num_rows.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect()
        });
        Ok(Self {
            batch,
            keys,
            hashes,
            buckets,
            next,
            matched,
        })
    }

    pub(crate) fn batch(&self) -> &RecordBatch {
        &self.batch
    }

    #[cfg(test)]
    pub(crate) fn hashes(&self) -> &[u64] {
        &self.hashes
    }

    pub(crate) fn num_rows(&self) -> usize {
        self.batch.num_rows()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.batch.num_rows() == 0
    }

    #[inline]
    pub(crate) fn bucket_head(&self, hash: u64) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let head = self.buckets[(hash as usize) & mask];
        (head != EMPTY).then_some(head)
    }

    #[inline]
    pub(crate) fn probe_next(
        &self,
        cursor: &mut Option<u32>,
        hash: u64,
        key_bytes: &[u8],
    ) -> Option<u32> {
        let mut idx = (*cursor)?;
        loop {
            let i = idx as usize;
            let next = self.next[i];
            if self.hashes[i] == hash && self.keys.row(i).as_ref() == key_bytes {
                *cursor = (next != EMPTY).then_some(next);
                return Some(idx);
            }
            if next == EMPTY {
                *cursor = None;
                return None;
            }
            idx = next;
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn probe<'a>(&'a self, hash: u64, key_bytes: &'a [u8]) -> ProbeMatches<'a> {
        ProbeMatches {
            table: self,
            hash,
            key_bytes,
            cursor: self.bucket_head(hash),
        }
    }

    #[inline]
    pub(crate) fn mark_matched(&self, build_row: u32) {
        let row_idx = build_row as usize;
        debug_assert!(row_idx < self.num_rows());
        if let Some(words) = &self.matched {
            let word = &words[row_idx / 64];
            let mask = 1u64 << (row_idx % 64);
            if (word.load(Ordering::Relaxed) & mask) == 0 {
                word.fetch_or(mask, Ordering::Relaxed);
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn mark_matched_mut(&mut self, build_row: u32) {
        let (_, mut marker) = self.batch_and_marker_mut();
        marker.mark(build_row);
    }

    pub(crate) fn batch_and_marker_mut(&mut self) -> (&RecordBatch, MatchMarkerMut<'_>) {
        #[cfg(debug_assertions)]
        let num_rows = self.batch.num_rows();
        (
            &self.batch,
            MatchMarkerMut {
                matched: self.matched.as_deref_mut(),
                #[cfg(debug_assertions)]
                num_rows,
            },
        )
    }

    pub(crate) fn into_batch_and_key_bytes(self) -> (RecordBatch, usize) {
        let key_bytes: usize = self.keys.iter().map(|r| r.as_ref().len()).sum();
        (self.batch, key_bytes)
    }

    pub(crate) fn collect_unmatched(
        &self,
        start_row: usize,
        max_rows: usize,
        out: &mut Vec<u32>,
    ) -> usize {
        out.clear();
        let num_rows = self.num_rows();
        let Some(words) = &self.matched else {
            return num_rows;
        };
        if start_row >= num_rows {
            return num_rows;
        }
        if max_rows == 0 {
            return start_row;
        }

        let mut word_idx = start_row / 64;
        let mut bit_offset = start_row % 64;
        while word_idx < words.len() {
            let mut unmatched = !words[word_idx].load(Ordering::Relaxed);
            if bit_offset > 0 {
                unmatched &= !0u64 << bit_offset;
                bit_offset = 0;
            }
            let remaining = num_rows - word_idx * 64;
            if remaining < 64 {
                unmatched &= (1u64 << remaining) - 1;
            }
            while unmatched != 0 {
                let tz = unmatched.trailing_zeros() as usize;
                let row_idx = word_idx * 64 + tz;
                out.push(row_idx as u32);
                if out.len() == max_rows {
                    return row_idx + 1;
                }
                unmatched &= unmatched - 1;
            }
            word_idx += 1;
        }
        num_rows
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        self.batch
            .get_array_memory_size()
            .saturating_add(self.keys.size())
            .saturating_add(self.hashes.len().saturating_mul(size_of::<u64>()))
            .saturating_add(self.buckets.len().saturating_mul(size_of::<u32>()))
            .saturating_add(self.next.len().saturating_mul(size_of::<u32>()))
            .saturating_add(
                self.matched
                    .as_ref()
                    .map_or(0, |words| words.len().saturating_mul(size_of::<u64>())),
            )
    }

    pub(crate) fn estimate_index_bytes(num_rows: usize, track_matches: bool) -> usize {
        if num_rows == 0 {
            return 0;
        }
        let buckets = bucket_count_for(num_rows).saturating_mul(size_of::<u32>());
        let next = num_rows.saturating_mul(size_of::<u32>());
        let hashes = num_rows.saturating_mul(size_of::<u64>());
        let matched = if track_matches {
            num_rows.div_ceil(64).saturating_mul(size_of::<u64>())
        } else {
            0
        };
        buckets
            .saturating_add(next)
            .saturating_add(hashes)
            .saturating_add(matched)
    }

    pub(crate) fn estimate_total_bytes(
        data_bytes: usize,
        num_rows: usize,
        key_bytes: usize,
        track_matches: bool,
    ) -> usize {
        let key_rows_bytes = key_bytes
            .saturating_add(
                num_rows
                    .saturating_add(1)
                    .saturating_mul(size_of::<usize>()),
            )
            .saturating_add(size_of::<Rows>());
        data_bytes
            .saturating_add(Self::estimate_index_bytes(num_rows, track_matches))
            .saturating_add(key_rows_bytes)
    }
}

pub(crate) struct MatchMarkerMut<'a> {
    matched: Option<&'a mut [AtomicU64]>,
    #[cfg(debug_assertions)]
    num_rows: usize,
}

impl MatchMarkerMut<'_> {
    #[inline]
    pub(crate) fn mark(&mut self, build_row: u32) {
        let row_idx = build_row as usize;
        #[cfg(debug_assertions)]
        debug_assert!(row_idx < self.num_rows);
        if let Some(words) = &mut self.matched {
            let mask = 1u64 << (row_idx % 64);
            *words[row_idx / 64].get_mut() |= mask;
        }
    }
}

#[cfg(test)]
pub(crate) struct ProbeMatches<'a> {
    table: &'a PartitionHashTable,
    hash: u64,
    key_bytes: &'a [u8],
    cursor: Option<u32>,
}

#[cfg(test)]
impl Iterator for ProbeMatches<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        self.table
            .probe_next(&mut self.cursor, self.hash, self.key_bytes)
    }
}

fn bucket_count_for(num_rows: usize) -> usize {
    num_rows
        .saturating_mul(2)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX / 2 + 1)
        .max(MIN_BUCKETS)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::exec::hash_table::build_converter;
    use crate::exec::join::hash_key;

    fn i64_batch(keys: &[i64]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(keys.to_vec()))]).unwrap()
    }

    fn build_i64_table(keys: &[i64], track_matches: bool) -> PartitionHashTable {
        let batch = i64_batch(keys);
        let converter = build_converter(&[DataType::Int64]).unwrap();
        let rows = converter.convert_columns(batch.columns()).unwrap();
        PartitionHashTable::build(batch, rows, None, track_matches).unwrap()
    }

    #[test]
    fn empty_table_probes_empty_and_collects_no_unmatched() {
        let table = build_i64_table(&[], true);
        assert!(table.is_empty());
        assert_eq!(table.num_rows(), 0);
        assert!(table.hashes().is_empty());

        let converter = build_converter(&[DataType::Int64]).unwrap();
        let probe_col: ArrayRef = Arc::new(Int64Array::from(vec![1]));
        let probe_rows = converter.convert_columns(&[probe_col]).unwrap();
        let bytes = probe_rows.row(0);
        let h = hash_key(bytes.as_ref());
        assert_eq!(table.probe(h, bytes.as_ref()).count(), 0);

        let mut unmatched = vec![99];
        assert_eq!(table.collect_unmatched(0, 10, &mut unmatched), 0);
        assert!(unmatched.is_empty());
    }

    #[test]
    fn duplicate_keys_preserve_ascending_row_order_and_support_resumable_probing() {
        let table = build_i64_table(&[10, 20, 10, 30, 10, 20, 10], false);
        let converter = build_converter(&[DataType::Int64]).unwrap();
        let probe_col: ArrayRef = Arc::new(Int64Array::from(vec![10, 20, 30, 99]));
        let probe_rows = converter.convert_columns(&[probe_col]).unwrap();

        let probe_all = |idx: usize| -> Vec<u32> {
            let row = probe_rows.row(idx);
            let h = hash_key(row.as_ref());
            let mut iter = table.probe(h, row.as_ref());
            let matches: Vec<u32> = iter.by_ref().collect();
            assert_eq!(iter.next(), None);
            matches
        };

        assert_eq!(probe_all(0), vec![0, 2, 4, 6]);
        assert_eq!(probe_all(1), vec![1, 5]);
        assert_eq!(probe_all(2), vec![3]);
        assert!(probe_all(3).is_empty());

        let row0 = probe_rows.row(0);
        let h0 = hash_key(row0.as_ref());
        let mut resumed = Vec::new();
        let mut cursor = table.bucket_head(h0);
        while let Some(found) = table.probe_next(&mut cursor, h0, row0.as_ref()) {
            resumed.push(found);
        }
        assert_eq!(cursor, None);
        assert_eq!(resumed, vec![0, 2, 4, 6]);
    }

    #[test]
    fn hash_collisions_distinguish_distinct_keys_in_same_chain() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int64, false),
            Field::new("k2", DataType::Utf8View, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 1, 3, 2])),
                Arc::new(StringViewArray::from(vec!["a", "a", "b", "c", "a"])),
            ],
        )
        .unwrap();
        let converter = build_converter(&[DataType::Int64, DataType::Utf8View]).unwrap();
        let rows = converter.convert_columns(batch.columns()).unwrap();
        let forced_same_hash = vec![42u64; batch.num_rows()];

        let table = PartitionHashTable::build(batch, rows, Some(forced_same_hash), false).unwrap();

        let probe_k1: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 1, 9]));
        let probe_k2: ArrayRef = Arc::new(StringViewArray::from(vec!["a", "a", "b", "z"]));
        let probe_rows = converter.convert_columns(&[probe_k1, probe_k2]).unwrap();

        let matches: Vec<Vec<u32>> = probe_rows
            .iter()
            .map(|r| table.probe(42, r.as_ref()).collect())
            .collect();
        assert_eq!(matches, vec![vec![0], vec![1, 4], vec![2], vec![]]);
    }

    #[test]
    fn concurrent_match_marking_and_chunked_unmatched_collection() {
        let num_rows = 130usize;
        let keys: Vec<i64> = (0..num_rows as i64).collect();
        let table = Arc::new(build_i64_table(&keys, true));

        std::thread::scope(|scope| {
            for t in 0..4usize {
                let table = table.clone();
                scope.spawn(move || {
                    for row in (0..num_rows).filter(|r| r % 3 != 0 && (r + t) % 2 == 0) {
                        table.mark_matched(row as u32);
                    }
                    for row in (0..num_rows).filter(|r| r % 3 != 0) {
                        table.mark_matched(row as u32);
                    }
                });
            }
        });

        let expected: Vec<u32> = (0..num_rows as u32).filter(|r| r % 3 == 0).collect();

        for chunk_size in [1usize, 3, 7, 64, 200] {
            let mut got = Vec::new();
            let mut buf = Vec::new();
            let mut cursor = 0;
            while cursor < table.num_rows() {
                cursor = table.collect_unmatched(cursor, chunk_size, &mut buf);
                assert!(buf.len() <= chunk_size);
                got.extend_from_slice(&buf);
            }
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn exclusive_match_marking_word_boundaries_and_untracked_tables() {
        for num_rows in [1usize, 63, 64, 65, 128] {
            let keys: Vec<i64> = (0..num_rows as i64).collect();
            let mut table = build_i64_table(&keys, true);
            for row in (0..num_rows).step_by(2) {
                table.mark_matched_mut(row as u32);
            }
            let expected: Vec<u32> = (0..num_rows as u32).filter(|r| r % 2 == 1).collect();
            let mut buf = Vec::new();
            let next = table.collect_unmatched(0, num_rows + 5, &mut buf);
            assert_eq!(next, num_rows);
            assert_eq!(buf, expected);

            let exact_overhead = PartitionHashTable::estimate_index_bytes(num_rows, true);
            let actual_overhead =
                table.estimated_bytes() - table.batch().get_array_memory_size() - table.keys.size();
            assert_eq!(actual_overhead, exact_overhead);
        }

        let untracked = build_i64_table(&[1, 2, 3], false);
        let mut buf = vec![42];
        assert_eq!(untracked.collect_unmatched(0, 10, &mut buf), 3);
        assert!(buf.is_empty());
        assert_eq!(
            PartitionHashTable::estimate_index_bytes(usize::MAX, true),
            usize::MAX
        );
    }

    #[test]
    fn build_rejects_mismatched_key_or_hash_lengths() {
        let batch = i64_batch(&[1, 2, 3]);
        let converter = build_converter(&[DataType::Int64]).unwrap();
        let short_col: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        let short_rows = converter.convert_columns(&[short_col]).unwrap();
        assert!(PartitionHashTable::build(batch.clone(), short_rows, None, false).is_err());

        let valid_rows = converter.convert_columns(batch.columns()).unwrap();
        assert!(PartitionHashTable::build(batch, valid_rows, Some(vec![1, 2]), false).is_err());
    }
}
