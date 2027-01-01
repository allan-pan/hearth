#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "spill infrastructure wired by hash join build/probe operators"
    )
)]

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinError;

use crate::error::{EngineError, EngineResult};

pub(crate) const SPILL_IO_BUFFER_BYTES: usize = 64 * 1024;
pub(crate) const SPILL_COALESCE_MAX_BYTES: usize = SPILL_IO_BUFFER_BYTES * 4;
static SPILL_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) struct SpillDir {
    base: PathBuf,
    path: Mutex<Option<PathBuf>>,
    next_file_id: AtomicU64,
}

impl SpillDir {
    pub(crate) fn new(base_dir: Option<&Path>) -> Self {
        let base = base_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(std::env::temp_dir);
        Self {
            base,
            path: Mutex::new(None),
            next_file_id: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn path(&self) -> Option<PathBuf> {
        self.path.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn next_file_path(&self) -> EngineResult<PathBuf> {
        let dir_path = self.ensure_created()?;
        let seq = self.next_file_id.fetch_add(1, Ordering::Relaxed);
        Ok(dir_path.join(format!("spill-{seq}.ipc")))
    }

    fn ensure_created(&self) -> EngineResult<PathBuf> {
        let mut slot = self.path.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = slot.as_ref() {
            return Ok(existing.clone());
        }
        fs::create_dir_all(&self.base).map_err(spill_io_error)?;
        loop {
            let seq = SPILL_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = self
                .base
                .join(format!("hearth-spill-{}-{seq}", std::process::id()));
            match fs::create_dir(&candidate) {
                Ok(()) => {
                    *slot = Some(candidate.clone());
                    return Ok(candidate);
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(spill_io_error(err)),
            }
        }
    }
}

impl Drop for SpillDir {
    fn drop(&mut self) {
        if let Some(path) = self
            .path
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = fs::remove_dir_all(path);
        }
    }
}

pub(crate) struct MemoryTracker {
    limit: Option<usize>,
    used: AtomicUsize,
}

impl MemoryTracker {
    pub(crate) fn new(limit: Option<usize>) -> Self {
        Self {
            limit,
            used: AtomicUsize::new(0),
        }
    }

    pub(crate) fn limit(&self) -> Option<usize> {
        self.limit
    }

    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    pub(crate) fn is_over_limit(&self) -> bool {
        self.limit
            .is_some_and(|limit| self.used.load(Ordering::Acquire) > limit)
    }

    pub(crate) fn add(&self, bytes: usize) {
        if bytes > 0 {
            let _ = self
                .used
                .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_add(bytes))
                });
        }
    }

    pub(crate) fn release(&self, bytes: usize) {
        if bytes > 0 {
            let _ = self
                .used
                .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(bytes))
                });
        }
    }

    pub(crate) fn try_reserve(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let Some(limit) = self.limit else {
            self.add(bytes);
            return true;
        };
        self.used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(bytes).filter(|&next| next <= limit)
            })
            .is_ok()
    }
}

pub(crate) struct SpillFile {
    path: PathBuf,
    schema: SchemaRef,
    row_count: usize,
    byte_size: usize,
    _dir: Arc<SpillDir>,
}

impl SpillFile {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub(crate) fn row_count(&self) -> usize {
        self.row_count
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.byte_size
    }
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(crate) struct SpillWriter {
    dir: Arc<SpillDir>,
    path: Option<PathBuf>,
    schema: SchemaRef,
    row_count: usize,
    byte_size: usize,
    inner: Option<StreamWriter<BufWriter<File>>>,
}

impl SpillWriter {
    pub(crate) async fn create(
        dir: Arc<SpillDir>,
        schema: SchemaRef,
        runtime: &StorageRuntime,
    ) -> EngineResult<Self> {
        runtime
            .handle()
            .spawn_blocking(move || -> EngineResult<Self> {
                let path = dir.next_file_path()?;
                let file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .map_err(spill_io_error)?;
                let mut writer = Self {
                    dir,
                    path: Some(path),
                    schema,
                    row_count: 0,
                    byte_size: 0,
                    inner: None,
                };
                let buffered = BufWriter::with_capacity(SPILL_IO_BUFFER_BYTES, file);
                writer.inner = Some(StreamWriter::try_new(buffered, &writer.schema)?);
                Ok(writer)
            })
            .await
            .map_err(spill_join_error)?
    }

    pub(crate) async fn append_batch(
        &mut self,
        batch: RecordBatch,
        runtime: &StorageRuntime,
    ) -> EngineResult<()> {
        self.append_batches(vec![batch], runtime).await
    }

    pub(crate) async fn append_batches(
        &mut self,
        batches: Vec<RecordBatch>,
        runtime: &StorageRuntime,
    ) -> EngineResult<()> {
        let mut writer = self
            .inner
            .take()
            .ok_or_else(|| EngineError::Execution("spill writer failed or closed".to_string()))?;
        let non_empty: Vec<RecordBatch> =
            batches.into_iter().filter(|b| b.num_rows() > 0).collect();
        if non_empty.is_empty() {
            self.inner = Some(writer);
            return Ok(());
        }
        let rows: usize = non_empty.iter().map(RecordBatch::num_rows).sum();
        let bytes: usize = non_empty
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum();
        let schema = self.schema.clone();

        let writer = runtime
            .handle()
            .spawn_blocking(move || -> EngineResult<StreamWriter<BufWriter<File>>> {
                let mut start = 0;
                while start < non_empty.len() {
                    let mut end = start + 1;
                    let mut chunk_bytes = non_empty[start].get_array_memory_size();
                    while end < non_empty.len() {
                        let next_bytes = non_empty[end].get_array_memory_size();
                        if chunk_bytes.saturating_add(next_bytes) > SPILL_COALESCE_MAX_BYTES {
                            break;
                        }
                        chunk_bytes += next_bytes;
                        end += 1;
                    }
                    if end - start == 1 {
                        writer.write(&non_empty[start])?;
                    } else {
                        let combined = concat_batches(&schema, &non_empty[start..end])?;
                        writer.write(&combined)?;
                    }
                    start = end;
                }
                Ok(writer)
            })
            .await
            .map_err(spill_join_error)??;

        self.inner = Some(writer);
        self.row_count = self.row_count.saturating_add(rows);
        self.byte_size = self.byte_size.saturating_add(bytes);
        Ok(())
    }

    pub(crate) async fn finish(mut self, runtime: &StorageRuntime) -> EngineResult<SpillFile> {
        let mut writer = self
            .inner
            .take()
            .ok_or_else(|| EngineError::Execution("spill writer failed or closed".to_string()))?;

        runtime
            .handle()
            .spawn_blocking(move || -> EngineResult<()> {
                writer.finish()?;
                let mut buffered = writer.into_inner()?;
                buffered.flush().map_err(spill_io_error)?;
                Ok(())
            })
            .await
            .map_err(spill_join_error)??;

        let path = self.path.take().expect("unfinished writer owns path");
        Ok(SpillFile {
            path,
            schema: self.schema.clone(),
            row_count: self.row_count,
            byte_size: self.byte_size,
            _dir: self.dir.clone(),
        })
    }
}

impl Drop for SpillWriter {
    fn drop(&mut self) {
        self.inner.take();
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

#[derive(Default)]
pub(crate) struct SpillWriterSlot {
    inner: AsyncMutex<Option<SpillWriter>>,
}

impl SpillWriterSlot {
    pub(crate) async fn append_batches(
        &self,
        dir: &Arc<SpillDir>,
        schema: &SchemaRef,
        batches: Vec<RecordBatch>,
        runtime: &StorageRuntime,
    ) -> EngineResult<()> {
        if batches.iter().all(|b| b.num_rows() == 0) {
            return Ok(());
        }
        let mut guard = self.inner.lock().await;
        if guard.is_none() {
            *guard = Some(SpillWriter::create(dir.clone(), schema.clone(), runtime).await?);
        }
        guard
            .as_mut()
            .expect("writer initialized above")
            .append_batches(batches, runtime)
            .await
    }

    pub(crate) async fn take(&self) -> Option<SpillWriter> {
        self.inner.lock().await.take()
    }

    pub(crate) fn into_inner(self) -> Option<SpillWriter> {
        self.inner.into_inner()
    }
}

enum ReaderState {
    Open(Box<StreamReader<BufReader<File>>>),
    Eof,
    Failed,
}

pub(crate) struct SpillReader {
    state: ReaderState,
    _dir: Arc<SpillDir>,
}

impl SpillReader {
    pub(crate) async fn open(file: &SpillFile, runtime: &StorageRuntime) -> EngineResult<Self> {
        let path = file.path.clone();
        let dir = file._dir.clone();
        let dir_for_io = dir.clone();
        let reader = runtime
            .handle()
            .spawn_blocking(
                move || -> EngineResult<Box<StreamReader<BufReader<File>>>> {
                    let _keep_dir_alive = dir_for_io;
                    let file = File::open(&path).map_err(spill_io_error)?;
                    let buffered = BufReader::with_capacity(SPILL_IO_BUFFER_BYTES, file);
                    Ok(Box::new(StreamReader::try_new(buffered, None)?))
                },
            )
            .await
            .map_err(spill_join_error)??;

        Ok(Self {
            state: ReaderState::Open(reader),
            _dir: dir,
        })
    }

    pub(crate) async fn next_batch(
        &mut self,
        runtime: &StorageRuntime,
    ) -> EngineResult<Option<RecordBatch>> {
        let mut reader = match std::mem::replace(&mut self.state, ReaderState::Failed) {
            ReaderState::Open(reader) => reader,
            ReaderState::Eof => {
                self.state = ReaderState::Eof;
                return Ok(None);
            }
            ReaderState::Failed => {
                return Err(EngineError::Execution(
                    "spill reader failed or was cancelled".to_string(),
                ));
            }
        };

        let (reader, batch) = runtime
            .handle()
            .spawn_blocking(move || -> EngineResult<_> {
                let batch = reader.next().transpose()?;
                Ok((reader, batch))
            })
            .await
            .map_err(spill_join_error)??;

        self.state = match batch {
            Some(_) => ReaderState::Open(reader),
            None => ReaderState::Eof,
        };
        Ok(batch)
    }
}

fn spill_io_error(err: io::Error) -> EngineError {
    EngineError::Execution(format!("spill I/O error: {err}"))
}

fn spill_join_error(err: JoinError) -> EngineError {
    EngineError::Execution(format!("spill I/O task failed: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
        StringViewArray, TimestampNanosecondArray,
    };
    use arrow::datatypes::{DataType, Field, Schema, TimeUnit};

    fn test_runtime() -> Arc<StorageRuntime> {
        Arc::new(StorageRuntime::new(2).unwrap())
    }

    fn all_types_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i32", DataType::Int32, true),
            Field::new("i64", DataType::Int64, true),
            Field::new("f64", DataType::Float64, true),
            Field::new("dec", DataType::Decimal128(15, 2), true),
            Field::new("d32", DataType::Date32, true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
            Field::new("str", DataType::Utf8View, true),
            Field::new("b", DataType::Boolean, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![Some(-7), None, Some(42)])),
                Arc::new(Int64Array::from(vec![Some(100), Some(i64::MAX), None])),
                Arc::new(Float64Array::from(vec![Some(1.25), Some(-0.5), None])),
                Arc::new(
                    Decimal128Array::from(vec![Some(12345), None, Some(-999)])
                        .with_precision_and_scale(15, 2)
                        .unwrap(),
                ),
                Arc::new(Date32Array::from(vec![Some(19_000), None, Some(0)])),
                Arc::new(TimestampNanosecondArray::from(vec![
                    Some(1_700_000_000_000_000_000),
                    None,
                    Some(-10),
                ])),
                Arc::new(StringViewArray::from(vec![
                    Some("alpha"),
                    None,
                    Some("a longer utf8view string stored out of line"),
                ])),
                Arc::new(BooleanArray::from(vec![Some(true), Some(false), None])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn spill_dir_is_lazy_and_cleans_up_on_drop() {
        let root = tempfile::tempdir().unwrap();
        let dir = Arc::new(SpillDir::new(Some(root.path())));
        assert!(dir.path().is_none());

        let path = dir.ensure_created().unwrap();
        assert_eq!(dir.path(), Some(path.clone()));
        assert!(path.exists());

        let clone = dir.clone();
        drop(dir);
        assert!(path.exists());

        drop(clone);
        assert!(!path.exists());
    }

    #[test]
    fn spill_writer_reader_round_trips_all_hearth_types() {
        let rt = test_runtime();
        let root = tempfile::tempdir().unwrap();
        let dir = Arc::new(SpillDir::new(Some(root.path())));

        let batch1 = all_types_batch();
        let empty = RecordBatch::new_empty(batch1.schema());
        let batch2 = batch1.slice(1, 2);
        let expected_rows = batch1.num_rows() + batch2.num_rows();
        let expected_bytes = batch1.get_array_memory_size() + batch2.get_array_memory_size();

        let (file, read_batches) = rt.handle().block_on(async {
            let mut writer = SpillWriter::create(dir.clone(), batch1.schema(), &rt)
                .await
                .unwrap();
            writer.append_batch(batch1.clone(), &rt).await.unwrap();
            writer.append_batch(empty, &rt).await.unwrap();
            writer.append_batch(batch2.clone(), &rt).await.unwrap();
            let file = writer.finish(&rt).await.unwrap();

            let mut reader = SpillReader::open(&file, &rt).await.unwrap();
            let mut out = Vec::new();
            while let Some(b) = reader.next_batch(&rt).await.unwrap() {
                out.push(b);
            }
            assert!(reader.next_batch(&rt).await.unwrap().is_none());
            (file, out)
        });

        let dir_path = dir.path().unwrap();
        let file_path = file.path().to_path_buf();
        assert!(dir_path.exists());
        assert!(file_path.exists());
        assert_eq!(file.row_count(), expected_rows);
        assert_eq!(file.byte_size(), expected_bytes);
        assert_eq!(file.schema(), &batch1.schema());
        assert_eq!(read_batches, vec![batch1, batch2]);

        drop(file);
        assert!(!file_path.exists());
        assert!(dir_path.exists());

        drop(dir);
        assert!(!dir_path.exists());
    }

    #[test]
    fn unfinished_writer_removes_partial_file_on_drop() {
        let rt = test_runtime();
        let root = tempfile::tempdir().unwrap();
        let dir = Arc::new(SpillDir::new(Some(root.path())));
        let batch = all_types_batch();

        let file_path = rt.handle().block_on(async {
            let mut writer = SpillWriter::create(dir.clone(), batch.schema(), &rt)
                .await
                .unwrap();
            writer.append_batch(batch, &rt).await.unwrap();
            let path = writer.path.clone().unwrap();
            assert!(path.exists());
            drop(writer);
            path
        });

        assert!(!file_path.exists());
        assert!(dir.path().unwrap().exists());
    }

    #[test]
    fn memory_tracker_accounts_and_enforces_limit() {
        let unlimited = MemoryTracker::new(None);
        assert_eq!(unlimited.limit(), None);
        assert!(unlimited.try_reserve(usize::MAX / 2));
        assert!(!unlimited.is_over_limit());
        unlimited.release(usize::MAX / 2);
        assert_eq!(unlimited.used(), 0);

        let bounded = MemoryTracker::new(Some(100));
        assert_eq!(bounded.limit(), Some(100));
        assert!(bounded.try_reserve(60));
        assert!(!bounded.try_reserve(50));
        assert_eq!(bounded.used(), 60);
        assert!(!bounded.is_over_limit());

        bounded.add(50);
        assert_eq!(bounded.used(), 110);
        assert!(bounded.is_over_limit());
        assert!(bounded.try_reserve(0));

        bounded.release(110);
        assert_eq!(bounded.used(), 0);
        assert!(!bounded.is_over_limit());
    }

    #[test]
    fn spill_writer_append_batches_coalesces_small_and_chunks_large_writes() {
        let rt = test_runtime();
        let root = tempfile::tempdir().unwrap();
        let dir = Arc::new(SpillDir::new(Some(root.path())));
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));

        let small_batches: Vec<RecordBatch> = (0..4i64)
            .map(|i| {
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int64Array::from(vec![i, i + 10]))],
                )
                .unwrap()
            })
            .collect();

        // Each large batch is ~160 KiB (20,000 i64s), so 3 batches (~480 KiB) exceed the 256 KiB
        // coalesce cap and split across multiple chunks while small adjacent batches coalesce.
        let big_batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(
                (0..20_000i64).collect::<Vec<_>>(),
            ))],
        )
        .unwrap();
        let big_inputs = vec![big_batch.clone(), big_batch.clone(), big_batch.clone()];

        let (small_out, big_out) = rt.handle().block_on(async {
            let mut w1 = SpillWriter::create(dir.clone(), schema.clone(), &rt)
                .await
                .unwrap();
            w1.append_batches(small_batches.clone(), &rt).await.unwrap();
            let f1 = w1.finish(&rt).await.unwrap();
            let mut r1 = SpillReader::open(&f1, &rt).await.unwrap();
            let mut out1 = Vec::new();
            while let Some(b) = r1.next_batch(&rt).await.unwrap() {
                out1.push(b);
            }

            let mut w2 = SpillWriter::create(dir.clone(), schema.clone(), &rt)
                .await
                .unwrap();
            w2.append_batches(big_inputs.clone(), &rt).await.unwrap();
            let f2 = w2.finish(&rt).await.unwrap();
            let mut r2 = SpillReader::open(&f2, &rt).await.unwrap();
            let mut out2 = Vec::new();
            while let Some(b) = r2.next_batch(&rt).await.unwrap() {
                out2.push(b);
            }
            (out1, out2)
        });

        assert_eq!(small_out.len(), 1);
        assert_eq!(
            small_out[0],
            concat_batches(&schema, &small_batches).unwrap()
        );
        assert_eq!(big_out.len(), 3);
        assert_eq!(
            concat_batches(&schema, &big_out).unwrap(),
            concat_batches(&schema, &big_inputs).unwrap()
        );
    }
}
