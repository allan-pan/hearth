use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use futures::StreamExt;
use vortex::array::stream::ArrayStreamAdapter;
use vortex::arrow::ArrowSessionExt;
use vortex::file::{WriteOptionsSessionExt, WriteStrategyBuilder};

use crate::block_index::{BLOCK_INDEX_METADATA_KEY, BlockIndex, DEFAULT_BLOCK_ROWS};
use crate::error::StorageResult;
use crate::runtime::StorageRuntime;
use crate::table::TableFile;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) fn is_temp_file_name(file_name: &str) -> bool {
    file_name.starts_with('.') && file_name.ends_with(".tmp")
}

/// Atomically writes and syncs `batch` to `dir/{id}.vortex`, returning its [`TableFile`].
///
/// Returns `AlreadyExists` rather than overwriting an existing file.
///
/// # Panics
///
/// Panics if called from a Tokio runtime thread (uses `block_on`).
pub fn write_tablefile(
    runtime: &StorageRuntime,
    dir: &Path,
    id: u64,
    batch: RecordBatch,
) -> StorageResult<TableFile> {
    let schema = batch.schema();
    write_tablefile_batches(runtime, dir, id, schema, vec![batch])
}

/// Atomically writes and syncs `batches` to `dir/{id}.vortex` without concatenating them in memory.
///
/// Validates matching batch schemas and unique column names via [`BlockIndex::from_batches`],
/// embeds the [`DEFAULT_BLOCK_ROWS`] block index, streams `batches` into Vortex aligned to
/// [`DEFAULT_BLOCK_ROWS`]-row blocks, and hard-links the synced temp file into place.
/// Returns `AlreadyExists` rather than overwriting an existing file.
///
/// # Panics
///
/// Panics if called from a Tokio runtime thread (uses `block_on`).
pub fn write_tablefile_batches(
    runtime: &StorageRuntime,
    dir: &Path,
    id: u64,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
) -> StorageResult<TableFile> {
    let path = TableFile::path_in(dir, id);
    let block_index = BlockIndex::from_batches(&schema, &batches, DEFAULT_BLOCK_ROWS)?;
    let index_bytes = block_index.encode()?;
    let stats = block_index.file_stats();
    let row_count = block_index.row_count();

    // hard_link fails with AlreadyExists instead of overwriting like rename.
    let temp = dir.join(format!(
        ".{id}.vortex.{}-{}.tmp",
        std::process::id(),
        NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let written = write_vortex(runtime, &temp, schema, batches, index_bytes)
        .and_then(|()| std::fs::hard_link(&temp, &path).map_err(Into::into));
    let cleaned = match std::fs::remove_file(&temp) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    };
    written?;
    cleaned?;

    let size_bytes = std::fs::metadata(&path)?.len();
    Ok(TableFile {
        id,
        path,
        row_count,
        size_bytes,
        stats,
    })
}

fn write_vortex(
    runtime: &StorageRuntime,
    path: &Path,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    index_bytes: Vec<u8>,
) -> StorageResult<()> {
    let session = runtime.session();
    let dtype = session.arrow().from_arrow_schema(&schema)?;
    let conv_session = session.clone();
    let stream = ArrayStreamAdapter::new(
        dtype,
        futures::stream::iter(batches.into_iter().filter(|b| b.num_rows() > 0))
            .map(move |batch| conv_session.arrow().from_arrow_record_batch(batch, &schema)),
    );
    // Keep physical Vortex blocks 1:1 aligned with BlockIndex row strides.
    let strategy = WriteStrategyBuilder::from_session(&session)
        .with_row_block_size(DEFAULT_BLOCK_ROWS.get() as usize)
        .with_data_block_target_bytes(None)
        .build();

    runtime.handle().block_on(async {
        let mut file = tokio::fs::File::create_new(path).await?;
        session
            .write_options()
            .with_strategy(strategy)
            .with_metadata_segment(BLOCK_INDEX_METADATA_KEY, index_bytes)
            .write(&mut file, stream)
            .await?;
        file.sync_all().await?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::StorageError;
    use crate::test_util::sample_batch;
    use crate::value::Literal;
    use arrow::array::{ArrayRef, Date32Array, Decimal128Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;
    use vortex::file::OpenOptionsSessionExt;

    fn read_written_vortex(rt: &StorageRuntime, path: &Path) -> (u64, Vec<u8>, Vec<usize>) {
        rt.handle().block_on(async {
            let opened = rt
                .session()
                .open_options()
                .include_metadata()
                .open_path(path)
                .await
                .unwrap();
            let row_count = opened.row_count();
            let index_bytes = opened
                .metadata_segment(BLOCK_INDEX_METADATA_KEY)
                .expect("block index metadata segment present")
                .as_slice()
                .to_vec();
            let mut stream = Box::pin(opened.scan().unwrap().into_array_stream().unwrap());
            let mut chunk_lens = Vec::new();
            while let Some(chunk) = stream.next().await {
                chunk_lens.push(chunk.unwrap().len());
            }
            (row_count, index_bytes, chunk_lens)
        })
    }

    #[test]
    fn date_and_decimal_stats_skip_nulls_and_keep_column_type() {
        let rt = StorageRuntime::new(1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("day", DataType::Date32, true),
            Field::new("price", DataType::Decimal128(15, 2), true),
        ]));
        let days = Arc::new(Date32Array::from(vec![Some(3), None, Some(1)])) as ArrayRef;
        let prices = Arc::new(
            Decimal128Array::from(vec![Some(250), None, Some(-125)])
                .with_precision_and_scale(15, 2)
                .unwrap(),
        ) as ArrayRef;
        let batch = RecordBatch::try_new(schema, vec![days, prices]).unwrap();

        let stats = write_tablefile(&rt, dir.path(), 1, batch).unwrap().stats;

        assert!(matches!(stats[0].min, Some(Literal::Date32(1))));
        assert!(matches!(stats[0].max, Some(Literal::Date32(3))));
        assert_eq!(stats[0].null_count, 1);

        assert!(matches!(
            stats[1].min,
            Some(Literal::Decimal128 {
                value: -125,
                precision: 15,
                scale: 2
            })
        ));
        assert!(matches!(
            stats[1].max,
            Some(Literal::Decimal128 {
                value: 250,
                precision: 15,
                scale: 2
            })
        ));
        assert_eq!(stats[1].null_count, 1);
    }

    #[test]
    fn writes_file_and_reports_size_rows_stats_and_block_index() {
        let rt = StorageRuntime::new(1).unwrap();
        let dir = tempfile::tempdir().unwrap();

        let file = write_tablefile(&rt, dir.path(), 2, sample_batch()).unwrap();

        assert_eq!(file.row_count, 3);
        assert_eq!(file.path, dir.path().join("2.vortex"));
        assert_eq!(
            file.size_bytes,
            std::fs::metadata(&file.path).unwrap().len()
        );
        assert!(file.size_bytes > 0);
        assert!(matches!(file.stats[0].min, Some(Literal::Int64(1))));
        assert!(matches!(file.stats[0].max, Some(Literal::Int64(3))));
        assert_eq!(file.stats[0].null_count, 0);
        assert!(matches!(&file.stats[1].min, Some(Literal::Utf8(s)) if s == "a"));
        assert!(matches!(&file.stats[1].max, Some(Literal::Utf8(s)) if s == "c"));
        assert_eq!(file.stats[1].null_count, 1);

        let (row_count, index_bytes, _) = read_written_vortex(&rt, &file.path);
        assert_eq!(row_count, 3);
        let index = BlockIndex::decode(&index_bytes).unwrap();
        assert_eq!(index.row_count(), 3);
        assert_eq!(index.num_blocks(), 1);
    }

    #[test]
    fn refuses_to_replace_an_existing_file_and_cleans_up() {
        let rt = StorageRuntime::new(1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let first = write_tablefile(&rt, dir.path(), 1, sample_batch()).unwrap();

        let second = write_tablefile(&rt, dir.path(), 1, sample_batch());

        assert!(matches!(
            second,
            Err(StorageError::Io(ref e)) if e.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert_eq!(
            std::fs::metadata(&first.path).unwrap().len(),
            first.size_bytes
        );
        let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(entries.len(), 1, "temporary file left behind");
    }

    #[test]
    fn multi_block_file_preserves_block_row_granularity() {
        use arrow::array::Int64Array;

        let rt = StorageRuntime::new(1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let block_rows = DEFAULT_BLOCK_ROWS.get() as usize;
        let total_rows = block_rows * 2 + 123;

        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let ids = Arc::new(Int64Array::from_iter_values(0..total_rows as i64)) as ArrayRef;
        let batch = RecordBatch::try_new(schema, vec![ids]).unwrap();

        let file = write_tablefile(&rt, dir.path(), 1, batch).unwrap();
        assert_eq!(file.row_count, total_rows as u64);

        let (row_count, index_bytes, chunk_lens) = read_written_vortex(&rt, &file.path);
        assert_eq!(row_count, total_rows as u64);
        assert_eq!(BlockIndex::decode(&index_bytes).unwrap().num_blocks(), 3);
        assert_eq!(chunk_lens, vec![block_rows, block_rows, 123]);
    }

    #[test]
    fn write_tablefile_batches_aligns_unaligned_batches_and_preserves_rows() {
        use arrow::array::{Int64Array, StringViewArray};

        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let block_rows = DEFAULT_BLOCK_ROWS.get() as usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("sym", DataType::Utf8View, true),
        ]));

        let batch_lens = [block_rows + 1_808, 0, block_rows - 1_192];
        let total_rows: usize = batch_lens.iter().sum();
        let mut next_id = 0i64;
        let batches: Vec<RecordBatch> = batch_lens
            .into_iter()
            .map(|len| {
                let start = next_id;
                next_id += len as i64;
                let syms: Vec<Option<&str>> = (start..next_id)
                    .map(|id| match id % 3 {
                        0 => Some("AAPL"),
                        1 => None,
                        _ => Some("MSFT"),
                    })
                    .collect();
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from_iter_values(start..next_id)) as ArrayRef,
                        Arc::new(StringViewArray::from(syms)) as ArrayRef,
                    ],
                )
                .unwrap()
            })
            .collect();
        let expected_index = BlockIndex::from_batches(&schema, &batches, DEFAULT_BLOCK_ROWS)
            .unwrap()
            .encode()
            .unwrap();

        let file = write_tablefile_batches(&rt, dir.path(), 7, schema.clone(), batches).unwrap();
        assert_eq!(file.row_count, total_rows as u64);
        assert!(matches!(file.stats[0].min, Some(Literal::Int64(0))));
        assert!(matches!(
            file.stats[0].max,
            Some(Literal::Int64(v)) if v == (total_rows as i64 - 1)
        ));
        assert!(matches!(&file.stats[1].min, Some(Literal::Utf8(s)) if s == "AAPL"));
        assert!(matches!(&file.stats[1].max, Some(Literal::Utf8(s)) if s == "MSFT"));
        assert_eq!(file.stats[1].null_count, (total_rows as u64 + 1) / 3);

        let (row_count, index_bytes, chunk_lens) = read_written_vortex(&rt, &file.path);
        assert_eq!(row_count, total_rows as u64);
        assert_eq!(index_bytes, expected_index);
        assert_eq!(
            chunk_lens,
            vec![block_rows, block_rows, total_rows - 2 * block_rows]
        );

        let snap = crate::table::Snapshot::from_files(0, schema, [file]);
        let scanned: Vec<RecordBatch> = crate::stream::scan(
            &rt,
            &snap,
            &crate::scan::Projection::new(["id", "sym"]),
            &crate::scan::Predicate::True,
            None,
        )
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
        let expected_ids: Vec<i64> = (0..total_rows as i64).collect();
        assert_eq!(crate::test_util::int64_values(&scanned), expected_ids);
        let null_syms: usize = scanned.iter().map(|b| b.column(1).null_count()).sum();
        assert_eq!(null_syms as u64, (total_rows as u64 + 1) / 3);
    }

    #[test]
    fn write_tablefile_batches_handles_empty_input_and_rejects_schema_mismatch() {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let empty = RecordBatch::new_empty(schema.clone());

        for (id, batches) in [(1u64, Vec::new()), (2u64, vec![empty.clone()])] {
            let empty_file =
                write_tablefile_batches(&rt, dir.path(), id, schema.clone(), batches).unwrap();
            assert_eq!(empty_file.row_count, 0);
            let (row_count, index_bytes, chunk_lens) = read_written_vortex(&rt, &empty_file.path);
            assert_eq!(row_count, 0);
            assert_eq!(BlockIndex::decode(&index_bytes).unwrap().num_blocks(), 0);
            assert!(chunk_lens.iter().all(|&len| len == 0));

            let snap = crate::table::Snapshot::from_files(0, schema.clone(), [empty_file]);
            let scanned: Vec<RecordBatch> = crate::stream::scan(
                &rt,
                &snap,
                &crate::scan::Projection::new(["id"]),
                &crate::scan::Predicate::True,
                None,
            )
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
            assert!(scanned.is_empty());
        }

        let wrong_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let wrong_batch = RecordBatch::new_empty(wrong_schema);
        let err = write_tablefile_batches(&rt, dir.path(), 3, schema, vec![empty, wrong_batch]);
        assert!(matches!(err, Err(StorageError::Plan(_))));
        assert!(!dir.path().join("3.vortex").exists());
        let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
        assert_eq!(entries.len(), 2, "failed write must not leave temp files");
    }
}
