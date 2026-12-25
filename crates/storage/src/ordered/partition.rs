//! Block-index-driven key-range partitioning on each snapshot's leading sort key.

use std::cmp::Ordering;

use arrow::datatypes::{DataType, TimeUnit};
use futures::future::try_join_all;

use crate::error::{StorageError, StorageResult};
use crate::runtime::StorageRuntime;
use crate::scan::{CmpOp, Predicate};
use crate::table::Snapshot;
use crate::value::Literal;

#[derive(Debug, Clone)]
pub enum KeyBound {
    Unbounded,
    Included(Literal),
    Excluded(Literal),
}

/// Disjoint partition range on a table's leading sort key (`snapshot.sort_key[0]`).
#[derive(Debug, Clone)]
pub struct KeyRange {
    pub lower: KeyBound,
    pub upper: KeyBound,
    /// True only on the final partition so trailing `NULL`s (`NULLS LAST`) land in one worker.
    pub include_nulls: bool,
}

impl KeyRange {
    pub fn full() -> Self {
        Self {
            lower: KeyBound::Unbounded,
            upper: KeyBound::Unbounded,
            include_nulls: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitAlignment {
    Exact,
    TimeBucketNanos(i64),
}

impl SplitAlignment {
    /// Returns `true` when `dt` is compatible with this split alignment strategy.
    pub fn supports_type(self, dt: &DataType) -> bool {
        match self {
            Self::Exact => true,
            Self::TimeBucketNanos(_) => {
                matches!(dt, DataType::Timestamp(TimeUnit::Nanosecond, None))
            }
        }
    }
}

/// Plans up to `target_workers` disjoint key-range partitions on each snapshot's leading sort key
/// (`snapshot.sort_key[0]`) using per-block minimum bounds from the snapshots' block indexes.
///
/// Falls back to a single unbounded [`KeyRange::full`] when `target_workers <= 1` or fewer than
/// two distinct aligned boundary candidates exist.
pub async fn plan_key_ranges(
    runtime: &StorageRuntime,
    snapshots: &[&Snapshot],
    alignment: SplitAlignment,
    target_workers: usize,
) -> StorageResult<Vec<KeyRange>> {
    if let SplitAlignment::TimeBucketNanos(interval) = alignment
        && interval <= 0
    {
        return Err(StorageError::Plan(
            "time bucket split alignment interval must be positive".into(),
        ));
    }
    if snapshots.is_empty() {
        return Ok(vec![KeyRange::full()]);
    }

    validate_leading_sort_keys(snapshots, alignment)?;

    if target_workers <= 1 {
        return Ok(vec![KeyRange::full()]);
    }

    let mut file_tasks = Vec::new();
    for snapshot in snapshots {
        let leading_col = snapshot.sort_key[0].as_str();
        for file in snapshot.files.iter() {
            file_tasks.push((file, leading_col));
        }
    }
    if file_tasks.is_empty() {
        return Ok(vec![KeyRange::full()]);
    }

    let opened = try_join_all(
        file_tasks
            .iter()
            .map(|(file, _)| runtime.open_cached(&file.path, file.size_bytes)),
    )
    .await?;

    let mut candidates = Vec::new();
    for (cached, (_, leading_col)) in opened.into_iter().zip(file_tasks.iter()) {
        let Some(col_idx) = cached.block_index.column_index(leading_col) else {
            continue;
        };
        for stat in cached.block_index.column_entries(col_idx) {
            let Some((ref lo, _)) = stat.bounds else {
                continue;
            };
            let snapped = match (alignment, lo) {
                (SplitAlignment::TimeBucketNanos(interval), Literal::TimestampNanos(ts)) => {
                    let Some(floored) = ts
                        .checked_div_euclid(interval)
                        .and_then(|q| q.checked_mul(interval))
                    else {
                        continue;
                    };
                    Literal::TimestampNanos(floored)
                }
                _ => lo.clone(),
            };
            candidates.push(snapped);
        }
    }

    let Some(first) = candidates.first() else {
        return Ok(vec![KeyRange::full()]);
    };
    if candidates.len() < 2 || !candidates.iter().all(|c| first.compare(c).is_some()) {
        return Ok(vec![KeyRange::full()]);
    }

    candidates.sort_by(|a, b| a.compare(b).expect("validated comparable"));

    let min_key = &candidates[0];
    let Some(second_distinct) = candidates
        .iter()
        .find(|c| c.compare(min_key) == Some(Ordering::Greater))
    else {
        return Ok(vec![KeyRange::full()]);
    };

    // Sample split points from the sorted (un-deduplicated) block distribution so skewed keys
    // are weighted by block count rather than distinct-key count. Clamp any split landing on
    // `min_key` to `second_distinct` so Partition 0 is always non-empty.
    let n = candidates.len();
    let mut split_points: Vec<Literal> = Vec::with_capacity(target_workers - 1);
    for i in 1..target_workers {
        let idx = ((i as u128 * n as u128) / target_workers as u128) as usize;
        let raw = &candidates[idx];
        let split = if raw.compare(min_key) == Some(Ordering::Equal) {
            second_distinct
        } else {
            raw
        };
        let is_new = split_points
            .last()
            .is_none_or(|prev| prev.compare(split) == Some(Ordering::Less));
        if is_new {
            split_points.push(split.clone());
        }
    }

    let partitions = split_points.len() + 1;
    let mut ranges = Vec::with_capacity(partitions);
    for idx in 0..partitions {
        let lower = if idx == 0 {
            KeyBound::Unbounded
        } else {
            KeyBound::Included(split_points[idx - 1].clone())
        };
        let upper = if idx + 1 == partitions {
            KeyBound::Unbounded
        } else {
            KeyBound::Excluded(split_points[idx].clone())
        };
        ranges.push(KeyRange {
            lower,
            upper,
            include_nulls: idx + 1 == partitions,
        });
    }

    Ok(ranges)
}

fn validate_leading_sort_keys(
    snapshots: &[&Snapshot],
    alignment: SplitAlignment,
) -> StorageResult<()> {
    let mut expected_type: Option<&DataType> = None;
    for snapshot in snapshots {
        let Some(col) = snapshot.sort_key.first() else {
            return Err(StorageError::Plan(
                "ordered scan requires a non-empty sort key".into(),
            ));
        };
        let field = snapshot.schema.field_with_name(col).map_err(|_| {
            StorageError::Plan(format!("sort key column '{col}' missing from schema"))
        })?;
        if let Some(prev) = expected_type {
            if prev != field.data_type() {
                return Err(StorageError::Plan(format!(
                    "mismatched leading sort key types across snapshots: {prev} vs {}",
                    field.data_type()
                )));
            }
        } else {
            expected_type = Some(field.data_type());
        }
    }
    let dt = expected_type.expect("snapshots validated non-empty");
    if !alignment.supports_type(dt) {
        return Err(StorageError::Plan(format!(
            "time bucket split alignment requires Timestamp(Nanosecond, None) leading sort key, got {dt}"
        )));
    }
    Ok(())
}

pub(super) fn range_to_predicate(column: &str, nullable: bool, range: &KeyRange) -> Predicate {
    let lower = match &range.lower {
        KeyBound::Unbounded => None,
        KeyBound::Included(v) => Some(Predicate::Compare {
            column: column.to_owned(),
            op: CmpOp::Ge,
            value: v.clone(),
        }),
        KeyBound::Excluded(v) => Some(Predicate::Compare {
            column: column.to_owned(),
            op: CmpOp::Gt,
            value: v.clone(),
        }),
    };
    let upper = match &range.upper {
        KeyBound::Unbounded => None,
        KeyBound::Included(v) => Some(Predicate::Compare {
            column: column.to_owned(),
            op: CmpOp::Le,
            value: v.clone(),
        }),
        KeyBound::Excluded(v) => Some(Predicate::Compare {
            column: column.to_owned(),
            op: CmpOp::Lt,
            value: v.clone(),
        }),
    };

    let non_null = match (lower, upper) {
        (None, None) => {
            if range.include_nulls || !nullable {
                return Predicate::True;
            }
            return Predicate::Not(Box::new(Predicate::IsNull {
                column: column.to_owned(),
            }));
        }
        (Some(a), Some(b)) => Predicate::And(vec![a, b]),
        (Some(a), None) | (None, Some(a)) => a,
    };

    if range.include_nulls && nullable {
        Predicate::Or(vec![
            non_null,
            Predicate::IsNull {
                column: column.to_owned(),
            },
        ])
    } else {
        non_null
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array, StringViewArray, TimestampNanosecondArray};
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
    use arrow::record_batch::RecordBatch;

    use super::*;
    use crate::ingest::{SyncPolicy, TableWriter, WriteConfig};
    use crate::table::TableSpec;

    fn sym_ts_schema(sym_col: &str) -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new(sym_col, DataType::Utf8View, false),
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
            Field::new("val", DataType::Int64, false),
        ]))
    }

    fn make_batch(schema: &SchemaRef, rows: &[(&str, i64, i64)]) -> RecordBatch {
        let syms: Vec<&str> = rows.iter().map(|r| r.0).collect();
        let ts: Vec<i64> = rows.iter().map(|r| r.1).collect();
        let vals: Vec<i64> = rows.iter().map(|r| r.2).collect();
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(StringViewArray::from(syms)) as ArrayRef,
                Arc::new(TimestampNanosecondArray::from(ts)) as ArrayRef,
                Arc::new(Int64Array::from(vals)) as ArrayRef,
            ],
        )
        .unwrap()
    }

    fn flush_table(
        rt: &Arc<StorageRuntime>,
        schema: SchemaRef,
        sort_key: &[&str],
        batches: Vec<RecordBatch>,
    ) -> (Snapshot, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let spec = TableSpec::new(schema, sort_key.iter().copied()).unwrap();
        let writer = TableWriter::create(
            Arc::clone(rt),
            dir.path().join("tbl"),
            spec,
            WriteConfig {
                sync: SyncPolicy::None,
                flush_rows: NonZeroUsize::new(10_000_000).unwrap(),
            },
        )
        .unwrap();
        for batch in batches {
            writer.append(batch).unwrap();
            writer.flush().unwrap();
        }
        let snap = writer.snapshot();
        drop(writer);
        (snap, dir)
    }

    #[test]
    fn time_bucket_alignment_snaps_boundaries_and_single_symbol_falls_back_to_one_worker() {
        let rt = Arc::new(StorageRuntime::new(2).unwrap());
        let schema = sym_ts_schema("sym");
        let minute = 60_000_000_000i64;

        let rows: Vec<(&str, i64, i64)> = (0..40_000i64)
            .map(|i| ("ONLY_ONE", i * 15_000_000 + 123_456, i))
            .collect();
        let batch = make_batch(&schema, &rows);
        let (ts_snap, _dir1) = flush_table(&rt, schema.clone(), &["ts"], vec![batch.clone()]);

        let ranges = rt
            .handle()
            .block_on(plan_key_ranges(
                &rt,
                &[&ts_snap],
                SplitAlignment::TimeBucketNanos(minute),
                4,
            ))
            .unwrap();
        assert!(ranges.len() >= 2);
        for (idx, range) in ranges.iter().enumerate() {
            assert_eq!(range.include_nulls, idx + 1 == ranges.len());
            if let KeyBound::Included(Literal::TimestampNanos(t))
            | KeyBound::Excluded(Literal::TimestampNanos(t)) = range.lower
            {
                assert_eq!(t.rem_euclid(minute), 0);
            }
            if let KeyBound::Included(Literal::TimestampNanos(t))
            | KeyBound::Excluded(Literal::TimestampNanos(t)) = range.upper
            {
                assert_eq!(t.rem_euclid(minute), 0);
            }
        }

        let (sym_snap, _dir2) = flush_table(&rt, schema, &["sym", "ts"], vec![batch]);
        let single_ranges = rt
            .handle()
            .block_on(plan_key_ranges(&rt, &[&sym_snap], SplitAlignment::Exact, 8))
            .unwrap();
        assert_eq!(single_ranges.len(), 1);
        assert!(matches!(single_ranges[0].lower, KeyBound::Unbounded));
        assert!(matches!(single_ranges[0].upper, KeyBound::Unbounded));
        assert!(single_ranges[0].include_nulls);
    }

    #[test]
    fn skewed_key_distribution_splits_by_block_volume() {
        let rt = Arc::new(StorageRuntime::new(2).unwrap());
        let schema = sym_ts_schema("sym");

        let mut rows: Vec<(&str, i64, i64)> = (0..81_920i64).map(|i| ("AAPL", i, i)).collect();
        rows.push(("B", 1, 1));
        rows.push(("C", 2, 2));
        rows.push(("D", 3, 3));
        rows.push(("E", 4, 4));
        let batch = make_batch(&schema, &rows);
        let (snap, _dir) = flush_table(&rt, schema, &["sym", "ts"], vec![batch]);

        let ranges = rt
            .handle()
            .block_on(plan_key_ranges(&rt, &[&snap], SplitAlignment::Exact, 2))
            .unwrap();
        assert_eq!(ranges.len(), 2);
        assert!(matches!(
            &ranges[0].upper,
            KeyBound::Excluded(Literal::Utf8(s)) if s == "B"
        ));
        assert!(matches!(
            &ranges[1].lower,
            KeyBound::Included(Literal::Utf8(s)) if s == "B"
        ));
    }

    #[test]
    fn plans_joint_ranges_across_snapshots_with_different_leading_column_names() {
        let rt = Arc::new(StorageRuntime::new(2).unwrap());
        let left_schema = sym_ts_schema("ticker");
        let right_schema = sym_ts_schema("symbol");

        let left_rows: Vec<(&str, i64, i64)> = (0..10_000i64)
            .map(|i| (if i < 5_000 { "AAPL" } else { "GOOG" }, i, i))
            .collect();
        let right_rows: Vec<(&str, i64, i64)> = (0..10_000i64)
            .map(|i| (if i < 5_000 { "MSFT" } else { "TSLA" }, i, i))
            .collect();

        let (left_snap, _d1) = flush_table(
            &rt,
            left_schema.clone(),
            &["ticker", "ts"],
            vec![make_batch(&left_schema, &left_rows)],
        );
        let (right_snap, _d2) = flush_table(
            &rt,
            right_schema.clone(),
            &["symbol", "ts"],
            vec![make_batch(&right_schema, &right_rows)],
        );

        let ranges = rt
            .handle()
            .block_on(plan_key_ranges(
                &rt,
                &[&left_snap, &right_snap],
                SplitAlignment::Exact,
                4,
            ))
            .unwrap();
        assert!(ranges.len() >= 2);
        assert!(matches!(ranges[0].lower, KeyBound::Unbounded));
        assert!(matches!(ranges.last().unwrap().upper, KeyBound::Unbounded));
        assert!(ranges.last().unwrap().include_nulls);
        assert!(ranges[..ranges.len() - 1].iter().all(|r| !r.include_nulls));
    }

    #[test]
    fn rejects_unsorted_snapshot_mismatched_types_and_bad_time_bucket() {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let schema = sym_ts_schema("sym");
        let unsorted = Snapshot::empty(schema.clone());

        assert!(
            rt.handle()
                .block_on(plan_key_ranges(&rt, &[&unsorted], SplitAlignment::Exact, 4))
                .is_err()
        );

        let mut sorted_sym = Snapshot::empty(schema.clone());
        sorted_sym.sort_key = Arc::from(["sym".to_owned()]);
        let mut sorted_ts = Snapshot::empty(schema);
        sorted_ts.sort_key = Arc::from(["ts".to_owned()]);

        assert!(
            rt.handle()
                .block_on(plan_key_ranges(
                    &rt,
                    &[&sorted_sym, &sorted_ts],
                    SplitAlignment::Exact,
                    4,
                ))
                .is_err()
        );
        assert!(
            rt.handle()
                .block_on(plan_key_ranges(
                    &rt,
                    &[&sorted_sym],
                    SplitAlignment::TimeBucketNanos(60_000_000_000),
                    4,
                ))
                .is_err()
        );
        assert!(
            rt.handle()
                .block_on(plan_key_ranges(
                    &rt,
                    &[&sorted_ts],
                    SplitAlignment::TimeBucketNanos(0),
                    4,
                ))
                .is_err()
        );
    }
}
