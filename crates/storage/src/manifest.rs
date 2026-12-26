//! Append-only, CRC32C-checked binary manifest log (`manifest.log`).

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;

use crate::codec::{PayloadReader, PayloadWriter};
use crate::error::{StorageError, StorageResult};
use crate::table::{ColumnStats, TableFile, TableSpec};

const MANIFEST_FILENAME: &str = "manifest.log";
const FRAME_HEADER_LEN: usize = 8;

const TAG_INIT: u8 = 0x01;
const TAG_ADD_FILE: u8 = 0x02;
const TAG_REMOVE_FILE: u8 = 0x03;
const TAG_REPLACE_FILES: u8 = 0x04;

enum ManifestRecord {
    Init(TableSpec),
    AddFile {
        wal_lsn: u64,
        file: TableFile,
    },
    RemoveFile(u64),
    ReplaceFiles {
        added: Vec<TableFile>,
        removed: Vec<u64>,
    },
}

pub(crate) struct ManifestRecovered {
    pub(crate) spec: TableSpec,
    pub(crate) files: Vec<TableFile>,
    pub(crate) committed_lsn: u64,
    pub(crate) next_file_id: u64,
}

impl ManifestRecovered {
    pub(crate) fn empty(spec: TableSpec) -> Self {
        Self {
            spec,
            files: Vec::new(),
            committed_lsn: 0,
            next_file_id: 1,
        }
    }
}

pub(crate) struct ManifestLog {
    file: File,
}

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

impl ManifestLog {
    pub(crate) fn exists_in(dir: &Path) -> bool {
        dir.join(MANIFEST_FILENAME).is_file()
    }

    pub(crate) fn create(dir: &Path, spec: &TableSpec) -> StorageResult<Self> {
        let frame = encode_frame(&encode_init(spec)?)?;
        let path = dir.join(MANIFEST_FILENAME);
        let temp = dir.join(format!(
            ".{MANIFEST_FILENAME}.{}-{}.tmp",
            std::process::id(),
            NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));

        let written = (|| -> StorageResult<()> {
            let mut tmp_file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temp)?;
            tmp_file.write_all(&frame)?;
            tmp_file.sync_all()?;
            drop(tmp_file);
            std::fs::hard_link(&temp, &path)?;
            Ok(())
        })();
        let cleaned = match std::fs::remove_file(&temp) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        };
        written?;
        cleaned?;

        let mut file = OpenOptions::new().write(true).read(true).open(&path)?;
        file.seek(SeekFrom::End(0))?;
        Ok(ManifestLog { file })
    }

    pub(crate) fn open(dir: &Path) -> StorageResult<(Self, ManifestRecovered)> {
        let path = dir.join(MANIFEST_FILENAME);
        let mut file = OpenOptions::new().write(true).read(true).open(&path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;

        let (frames, valid_end, needs_truncate) = scan_frames(&bytes)?;
        let recovered = replay_frames(&frames, dir)?;

        if needs_truncate {
            file.set_len(valid_end as u64)?;
            file.sync_all()?;
        }
        file.seek(SeekFrom::Start(valid_end as u64))?;

        Ok((ManifestLog { file }, recovered))
    }

    pub(crate) fn read_only(dir: &Path) -> StorageResult<ManifestRecovered> {
        let bytes = std::fs::read(dir.join(MANIFEST_FILENAME))?;
        let (frames, _, _) = scan_frames(&bytes)?;
        replay_frames(&frames, dir)
    }

    pub(crate) fn append_add_file(&mut self, wal_lsn: u64, file: &TableFile) -> StorageResult<()> {
        let payload = encode_add_file(wal_lsn, file)?;
        self.write_frame(&payload)
    }

    #[allow(dead_code)]
    pub(crate) fn append_remove_file(&mut self, file_id: u64) -> StorageResult<()> {
        let payload = encode_remove_file(file_id);
        self.write_frame(&payload)
    }

    #[allow(dead_code)]
    pub(crate) fn append_replace_files(
        &mut self,
        added: &[TableFile],
        removed: &[u64],
    ) -> StorageResult<()> {
        let payload = encode_replace_files(added, removed)?;
        self.write_frame(&payload)
    }

    fn write_frame(&mut self, payload: &[u8]) -> StorageResult<()> {
        let frame = encode_frame(payload)?;
        self.file.write_all(&frame)?;
        self.file.sync_all()?;
        Ok(())
    }
}

fn encode_frame(payload: &[u8]) -> StorageResult<Vec<u8>> {
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| StorageError::Internal("manifest record exceeds u32 length".into()))?;
    let crc = crc32c::crc32c(payload);
    let mut frame = Vec::with_capacity(FRAME_HEADER_LEN + payload.len());
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.extend_from_slice(&crc.to_le_bytes());
    frame.extend_from_slice(payload);
    Ok(frame)
}

fn scan_frames(bytes: &[u8]) -> StorageResult<(Vec<&[u8]>, usize, bool)> {
    let mut frames = Vec::new();
    let mut offset = 0usize;
    let mut needs_truncate = false;

    while offset < bytes.len() {
        if bytes.len() - offset < FRAME_HEADER_LEN {
            needs_truncate = true;
            break;
        }
        let payload_len =
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let stored_crc = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
        let Some(record_end) = offset
            .checked_add(FRAME_HEADER_LEN)
            .and_then(|start| start.checked_add(payload_len))
        else {
            needs_truncate = true;
            break;
        };
        if record_end > bytes.len() {
            needs_truncate = true;
            break;
        }

        let payload = &bytes[offset + FRAME_HEADER_LEN..record_end];
        if crc32c::crc32c(payload) != stored_crc {
            if record_end == bytes.len() {
                needs_truncate = true;
                break;
            }
            return Err(StorageError::Internal(
                "corrupted manifest record in middle of manifest.log".into(),
            ));
        }

        frames.push(payload);
        offset = record_end;
    }

    Ok((frames, offset, needs_truncate))
}

fn replay_frames(frames: &[&[u8]], dir: &Path) -> StorageResult<ManifestRecovered> {
    let Some((first, rest)) = frames.split_first() else {
        return Err(StorageError::Internal(
            "manifest log missing init record".into(),
        ));
    };
    let ManifestRecord::Init(spec) = decode_record(first, dir)? else {
        return Err(StorageError::Internal(
            "first record in manifest.log must be Init".into(),
        ));
    };

    let mut files: BTreeMap<u64, TableFile> = BTreeMap::new();
    let mut committed_lsn = 0u64;
    let mut max_file_id = 0u64;

    for payload in rest {
        match decode_record(payload, dir)? {
            ManifestRecord::Init(_) => {
                return Err(StorageError::Internal(
                    "duplicate Init record in manifest.log".into(),
                ));
            }
            ManifestRecord::AddFile { wal_lsn, file } => {
                committed_lsn = committed_lsn.max(wal_lsn);
                insert_live_file(&mut files, &mut max_file_id, file)?;
            }
            ManifestRecord::RemoveFile(file_id) => {
                max_file_id = max_file_id.max(file_id);
                files.remove(&file_id);
            }
            ManifestRecord::ReplaceFiles { added, removed } => {
                for id in removed {
                    max_file_id = max_file_id.max(id);
                    files.remove(&id);
                }
                for file in added {
                    insert_live_file(&mut files, &mut max_file_id, file)?;
                }
            }
        }
    }

    let next_file_id = max_file_id
        .checked_add(1)
        .ok_or_else(|| StorageError::Internal("manifest file id overflow".into()))?;

    Ok(ManifestRecovered {
        spec,
        files: files.into_values().collect(),
        committed_lsn,
        next_file_id,
    })
}

fn insert_live_file(
    files: &mut BTreeMap<u64, TableFile>,
    max_file_id: &mut u64,
    file: TableFile,
) -> StorageResult<()> {
    match files.entry(file.id) {
        Entry::Occupied(_) => Err(StorageError::Internal(format!(
            "duplicate live file id {} in manifest.log",
            file.id
        ))),
        Entry::Vacant(slot) => {
            *max_file_id = (*max_file_id).max(file.id);
            slot.insert(file);
            Ok(())
        }
    }
}

fn encode_init(spec: &TableSpec) -> StorageResult<Vec<u8>> {
    let mut writer = PayloadWriter::new();
    writer.write_u8(TAG_INIT);
    write_spec(&mut writer, spec)?;
    Ok(writer.into_bytes())
}

fn encode_add_file(wal_lsn: u64, file: &TableFile) -> StorageResult<Vec<u8>> {
    let mut writer = PayloadWriter::new();
    writer.write_u8(TAG_ADD_FILE);
    writer.write_u64(wal_lsn);
    write_file(&mut writer, file)?;
    Ok(writer.into_bytes())
}

fn encode_remove_file(file_id: u64) -> Vec<u8> {
    let mut writer = PayloadWriter::new();
    writer.write_u8(TAG_REMOVE_FILE);
    writer.write_u64(file_id);
    writer.into_bytes()
}

fn validate_replace_files(added: &[TableFile], removed: &[u64]) -> StorageResult<()> {
    if removed.is_empty() {
        return Err(StorageError::Internal(
            "ReplaceFiles record must remove at least one file".into(),
        ));
    }
    let mut seen = HashSet::with_capacity(removed.len().saturating_add(added.len()));
    for &id in removed {
        if !seen.insert(id) {
            return Err(StorageError::Internal(format!(
                "duplicate removed file id {id} in ReplaceFiles record"
            )));
        }
    }
    for file in added {
        if !seen.insert(file.id) {
            let detail = if removed.contains(&file.id) {
                format!(
                    "file id {} appears in both added and removed in ReplaceFiles record",
                    file.id
                )
            } else {
                format!("duplicate added file id {} in ReplaceFiles record", file.id)
            };
            return Err(StorageError::Internal(detail));
        }
    }
    Ok(())
}

fn encode_replace_files(added: &[TableFile], removed: &[u64]) -> StorageResult<Vec<u8>> {
    validate_replace_files(added, removed)?;
    let mut writer = PayloadWriter::new();
    writer.write_u8(TAG_REPLACE_FILES);
    writer.write_list(added, write_file)?;
    writer.write_list(removed, |w, &id| {
        w.write_u64(id);
        Ok(())
    })?;
    Ok(writer.into_bytes())
}

fn decode_record(payload: &[u8], dir: &Path) -> StorageResult<ManifestRecord> {
    let mut reader = PayloadReader::new(payload);
    let record_type = reader.read_u8()?;
    let record = match record_type {
        TAG_INIT => ManifestRecord::Init(read_spec(&mut reader)?),
        TAG_ADD_FILE => {
            let wal_lsn = reader.read_u64()?;
            let file = read_file(&mut reader, dir)?;
            ManifestRecord::AddFile { wal_lsn, file }
        }
        TAG_REMOVE_FILE => ManifestRecord::RemoveFile(reader.read_u64()?),
        TAG_REPLACE_FILES => {
            let added = reader.read_list(|r| read_file(r, dir))?;
            let removed = reader.read_list(PayloadReader::read_u64)?;
            validate_replace_files(&added, &removed)?;
            ManifestRecord::ReplaceFiles { added, removed }
        }
        _ => {
            return Err(StorageError::Internal(format!(
                "invalid manifest record type: {record_type}"
            )));
        }
    };
    reader.finish()?;
    Ok(record)
}

fn encode_schema(schema: &SchemaRef) -> StorageResult<Vec<u8>> {
    let mut stream_writer = StreamWriter::try_new(Vec::new(), schema.as_ref())
        .map_err(|e| StorageError::Internal(format!("failed to create IPC writer: {e}")))?;
    stream_writer
        .finish()
        .map_err(|e| StorageError::Internal(format!("failed to write IPC schema: {e}")))?;
    stream_writer
        .into_inner()
        .map_err(|e| StorageError::Internal(format!("failed to finish IPC schema: {e}")))
}

fn decode_schema(bytes: &[u8]) -> StorageResult<SchemaRef> {
    let stream_reader = StreamReader::try_new(Cursor::new(bytes), None)
        .map_err(|e| StorageError::Internal(format!("failed to read IPC schema: {e}")))?;
    Ok(stream_reader.schema())
}

fn write_stats(writer: &mut PayloadWriter, stats: &ColumnStats) -> StorageResult<()> {
    writer.write_str(&stats.name)?;
    writer.write_u64(stats.null_count);
    writer.write_opt_literal(stats.min.as_ref())?;
    writer.write_opt_literal(stats.max.as_ref())?;
    Ok(())
}

fn read_stats(reader: &mut PayloadReader<'_>) -> StorageResult<ColumnStats> {
    let name = reader.read_str()?;
    let null_count = reader.read_u64()?;
    let min = reader.read_opt_literal()?;
    let max = reader.read_opt_literal()?;
    Ok(ColumnStats {
        name,
        min,
        max,
        null_count,
    })
}

fn write_spec(writer: &mut PayloadWriter, spec: &TableSpec) -> StorageResult<()> {
    let schema_ipc = encode_schema(spec.schema())?;
    writer.write_bytes(&schema_ipc)?;
    writer.write_list(spec.sort_key(), |w, col| w.write_str(col))
}

fn read_spec(reader: &mut PayloadReader<'_>) -> StorageResult<TableSpec> {
    let schema_ipc = reader.read_bytes()?;
    let schema = decode_schema(schema_ipc)?;
    let sort_key = reader.read_list(PayloadReader::read_str)?;
    TableSpec::new(schema, sort_key)
}

fn write_file(writer: &mut PayloadWriter, file: &TableFile) -> StorageResult<()> {
    writer.write_u64(file.id);
    writer.write_u64(file.row_count);
    writer.write_u64(file.size_bytes);
    writer.write_list(&file.stats, write_stats)
}

fn read_file(reader: &mut PayloadReader<'_>, dir: &Path) -> StorageResult<TableFile> {
    let id = reader.read_u64()?;
    let row_count = reader.read_u64()?;
    let size_bytes = reader.read_u64()?;
    let stats = reader.read_list(read_stats)?;
    Ok(TableFile {
        id,
        path: TableFile::path_in(dir, id),
        row_count,
        size_bytes,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema, TimeUnit};

    use super::*;
    use crate::value::Literal;

    fn sample_spec() -> TableSpec {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i32_col", DataType::Int32, true),
            Field::new("i64_col", DataType::Int64, false),
            Field::new("sym", DataType::Utf8View, false),
            Field::new("day", DataType::Date32, true),
            Field::new("price", DataType::Decimal128(15, 2), true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        ]));
        TableSpec::new(schema, ["sym", "ts"]).unwrap()
    }

    fn sample_file(id: u64, dir: &Path) -> TableFile {
        TableFile {
            id,
            path: TableFile::path_in(dir, id),
            row_count: 100,
            size_bytes: 4096,
            stats: vec![
                ColumnStats {
                    name: "i32_col".into(),
                    min: Some(Literal::Int32(-10)),
                    max: Some(Literal::Int32(42)),
                    null_count: 2,
                },
                ColumnStats {
                    name: "i64_col".into(),
                    min: Some(Literal::Int64(1)),
                    max: Some(Literal::Int64(9_000_000_000)),
                    null_count: 0,
                },
                ColumnStats {
                    name: "sym".into(),
                    min: Some(Literal::Utf8("AAPL".into())),
                    max: Some(Literal::Utf8("MSFT".into())),
                    null_count: 0,
                },
                ColumnStats {
                    name: "day".into(),
                    min: Some(Literal::Date32(19_000)),
                    max: Some(Literal::Date32(19_500)),
                    null_count: 1,
                },
                ColumnStats {
                    name: "price".into(),
                    min: Some(Literal::Decimal128 {
                        value: -125,
                        precision: 15,
                        scale: 2,
                    }),
                    max: Some(Literal::Decimal128 {
                        value: 99_999,
                        precision: 15,
                        scale: 2,
                    }),
                    null_count: 3,
                },
                ColumnStats {
                    name: "ts".into(),
                    min: Some(Literal::TimestampNanos(-500)),
                    max: Some(Literal::TimestampNanos(1_700_000_000_000_000_000)),
                    null_count: 0,
                },
                ColumnStats {
                    name: "all_null".into(),
                    min: None,
                    max: None,
                    null_count: 100,
                },
            ],
        }
    }

    #[test]
    fn round_trip_init_add_file_all_literal_variants_and_remove_file() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();

        let file1 = sample_file(1, &PathBuf::from("/original/ignored"));
        let file2 = TableFile {
            id: 2,
            path: PathBuf::from("/original/ignored2"),
            row_count: 50,
            size_bytes: 1024,
            stats: vec![],
        };
        log.append_add_file(10, &file1).unwrap();
        log.append_add_file(25, &file2).unwrap();
        log.append_remove_file(2).unwrap();
        drop(log);

        let moved_dir = tempfile::tempdir().unwrap();
        std::fs::copy(
            dir.path().join(MANIFEST_FILENAME),
            moved_dir.path().join(MANIFEST_FILENAME),
        )
        .unwrap();

        let (_log, recovered) = ManifestLog::open(moved_dir.path()).unwrap();
        assert_eq!(recovered.spec, spec);
        assert_eq!(recovered.committed_lsn, 25);
        assert_eq!(recovered.next_file_id, 3);
        assert_eq!(recovered.files.len(), 1);

        let got = &recovered.files[0];
        assert_eq!(got.id, 1);
        assert_eq!(got.path, TableFile::path_in(moved_dir.path(), 1));
        assert_eq!(got.row_count, 100);
        assert_eq!(got.size_bytes, 4096);
        assert_eq!(got.stats.len(), 7);
        assert!(matches!(got.stats[0].min, Some(Literal::Int32(-10))));
        assert!(matches!(got.stats[0].max, Some(Literal::Int32(42))));
        assert_eq!(got.stats[0].null_count, 2);
        assert!(matches!(got.stats[1].min, Some(Literal::Int64(1))));
        assert!(matches!(
            got.stats[1].max,
            Some(Literal::Int64(9_000_000_000))
        ));
        assert!(matches!(&got.stats[2].min, Some(Literal::Utf8(s)) if s == "AAPL"));
        assert!(matches!(&got.stats[2].max, Some(Literal::Utf8(s)) if s == "MSFT"));
        assert!(matches!(got.stats[3].min, Some(Literal::Date32(19_000))));
        assert!(matches!(got.stats[3].max, Some(Literal::Date32(19_500))));
        assert!(matches!(
            got.stats[4].min,
            Some(Literal::Decimal128 {
                value: -125,
                precision: 15,
                scale: 2
            })
        ));
        assert!(matches!(
            got.stats[4].max,
            Some(Literal::Decimal128 {
                value: 99_999,
                precision: 15,
                scale: 2
            })
        ));
        assert!(matches!(
            got.stats[5].min,
            Some(Literal::TimestampNanos(-500))
        ));
        assert!(matches!(
            got.stats[5].max,
            Some(Literal::TimestampNanos(1_700_000_000_000_000_000))
        ));
        assert!(got.stats[6].min.is_none());
        assert!(got.stats[6].max.is_none());
        assert_eq!(got.stats[6].null_count, 100);
    }

    #[test]
    fn truncated_trailing_record_recovers_and_allows_further_appends() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
        log.append_add_file(5, &sample_file(1, dir.path())).unwrap();
        let valid_len = std::fs::metadata(dir.path().join(MANIFEST_FILENAME))
            .unwrap()
            .len();

        log.append_add_file(12, &sample_file(2, dir.path()))
            .unwrap();
        drop(log);

        let path = dir.path().join(MANIFEST_FILENAME);
        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(valid_len + 12).unwrap();
        drop(file);

        let (mut log, recovered) = ManifestLog::open(dir.path()).unwrap();
        assert_eq!(recovered.files.len(), 1);
        assert_eq!(recovered.committed_lsn, 5);
        assert_eq!(recovered.next_file_id, 2);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), valid_len);

        log.append_add_file(15, &sample_file(2, dir.path()))
            .unwrap();
        drop(log);

        let (_log, recovered) = ManifestLog::open(dir.path()).unwrap();
        assert_eq!(recovered.files.len(), 2);
        assert_eq!(recovered.committed_lsn, 15);
        assert_eq!(recovered.next_file_id, 3);
    }

    #[test]
    fn crc_mismatch_on_final_record_truncates_and_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
        let valid_len = std::fs::metadata(dir.path().join(MANIFEST_FILENAME))
            .unwrap()
            .len();
        log.append_add_file(7, &sample_file(1, dir.path())).unwrap();
        drop(log);

        let path = dir.path().join(MANIFEST_FILENAME);
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();

        let (_log, recovered) = ManifestLog::open(dir.path()).unwrap();
        assert!(recovered.files.is_empty());
        assert_eq!(recovered.committed_lsn, 0);
        assert_eq!(recovered.next_file_id, 1);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), valid_len);
    }

    #[test]
    fn mid_file_corruption_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
        let after_init = std::fs::metadata(dir.path().join(MANIFEST_FILENAME))
            .unwrap()
            .len() as usize;
        log.append_add_file(5, &sample_file(1, dir.path())).unwrap();
        log.append_add_file(10, &sample_file(2, dir.path()))
            .unwrap();
        drop(log);

        let path = dir.path().join(MANIFEST_FILENAME);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[after_init + FRAME_HEADER_LEN] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();

        assert!(matches!(
            ManifestLog::open(dir.path()),
            Err(StorageError::Internal(_))
        ));
    }

    #[test]
    fn torn_init_returns_error_without_wiping_file() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let log = ManifestLog::create(dir.path(), &spec).unwrap();
        drop(log);

        let path = dir.path().join(MANIFEST_FILENAME);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.truncate(10);
        std::fs::write(&path, &bytes).unwrap();

        assert!(matches!(
            ManifestLog::open(dir.path()),
            Err(StorageError::Internal(_))
        ));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 10);
    }

    #[test]
    fn duplicate_init_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
        let init_payload = encode_init(&spec).unwrap();
        log.write_frame(&init_payload).unwrap();
        drop(log);

        assert!(matches!(
            ManifestLog::open(dir.path()),
            Err(StorageError::Internal(_))
        ));
    }

    #[test]
    fn corrupt_list_count_returns_error_without_oom() {
        let mut writer = PayloadWriter::new();
        writer.write_u8(TAG_ADD_FILE);
        writer.write_u64(1);
        writer.write_u64(1);
        writer.write_u64(0);
        writer.write_u64(0);
        writer.write_u32(u32::MAX);
        let payload = writer.into_bytes();

        assert!(matches!(
            decode_record(&payload, Path::new(".")),
            Err(StorageError::Internal(_))
        ));
    }

    #[test]
    fn read_only_recovers_valid_records_without_truncating_torn_tail() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
        log.append_add_file(5, &sample_file(1, dir.path())).unwrap();
        log.append_add_file(12, &sample_file(2, dir.path()))
            .unwrap();
        drop(log);

        let path = dir.path().join(MANIFEST_FILENAME);
        let valid_len = std::fs::metadata(&path).unwrap().len();
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03])
            .unwrap();
        drop(file);
        let torn_len = std::fs::metadata(&path).unwrap().len();
        assert!(torn_len > valid_len);

        let recovered = ManifestLog::read_only(dir.path()).unwrap();
        assert_eq!(recovered.spec, spec);
        assert_eq!(recovered.committed_lsn, 12);
        assert_eq!(recovered.next_file_id, 3);
        assert_eq!(recovered.files.len(), 2);
        assert_eq!(recovered.files[0].id, 1);
        assert_eq!(recovered.files[1].id, 2);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), torn_len);
    }

    #[test]
    fn round_trip_replace_files_preserves_lsn_and_advances_next_file_id() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();

        log.append_add_file(10, &sample_file(1, dir.path()))
            .unwrap();
        log.append_add_file(20, &sample_file(2, dir.path()))
            .unwrap();
        log.append_add_file(30, &sample_file(3, dir.path()))
            .unwrap();

        let added = vec![
            sample_file(4, &PathBuf::from("/ignored/4")),
            TableFile {
                id: 5,
                path: PathBuf::from("/ignored/5"),
                row_count: 250,
                size_bytes: 8192,
                stats: vec![],
            },
        ];
        log.append_replace_files(&added, &[1, 2]).unwrap();
        drop(log);

        let moved_dir = tempfile::tempdir().unwrap();
        std::fs::copy(
            dir.path().join(MANIFEST_FILENAME),
            moved_dir.path().join(MANIFEST_FILENAME),
        )
        .unwrap();

        let (_log, recovered) = ManifestLog::open(moved_dir.path()).unwrap();
        assert_eq!(recovered.spec, spec);
        assert_eq!(recovered.committed_lsn, 30);
        assert_eq!(recovered.next_file_id, 6);
        let ids: Vec<u64> = recovered.files.iter().map(|f| f.id).collect();
        assert_eq!(ids, vec![3, 4, 5]);
        assert_eq!(
            recovered.files[1].path,
            TableFile::path_in(moved_dir.path(), 4)
        );
        assert_eq!(recovered.files[1].stats.len(), 7);
        assert_eq!(recovered.files[2].row_count, 250);
        assert_eq!(recovered.files[2].size_bytes, 8192);
    }

    #[test]
    fn truncated_and_corrupted_trailing_replace_files_recover_pre_compaction_files() {
        for corrupt_crc in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let spec = sample_spec();
            let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
            log.append_add_file(5, &sample_file(1, dir.path())).unwrap();
            log.append_add_file(12, &sample_file(2, dir.path()))
                .unwrap();
            let path = dir.path().join(MANIFEST_FILENAME);
            let valid_len = std::fs::metadata(&path).unwrap().len();

            log.append_replace_files(&[sample_file(3, dir.path())], &[1, 2])
                .unwrap();
            drop(log);

            if corrupt_crc {
                let mut bytes = std::fs::read(&path).unwrap();
                let last = bytes.len() - 1;
                bytes[last] ^= 0xFF;
                std::fs::write(&path, &bytes).unwrap();
            } else {
                let file = OpenOptions::new().write(true).open(&path).unwrap();
                file.set_len(valid_len + 10).unwrap();
            }

            let (_log, recovered) = ManifestLog::open(dir.path()).unwrap();
            let ids: Vec<u64> = recovered.files.iter().map(|f| f.id).collect();
            assert_eq!(ids, vec![1, 2]);
            assert_eq!(recovered.committed_lsn, 12);
            assert_eq!(recovered.next_file_id, 3);
            assert_eq!(std::fs::metadata(&path).unwrap().len(), valid_len);
        }
    }

    #[test]
    fn mid_file_corrupted_replace_files_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
        log.append_add_file(5, &sample_file(1, dir.path())).unwrap();
        let path = dir.path().join(MANIFEST_FILENAME);
        let before_replace = std::fs::metadata(&path).unwrap().len() as usize;

        log.append_replace_files(&[sample_file(2, dir.path())], &[1])
            .unwrap();
        log.append_add_file(10, &sample_file(3, dir.path()))
            .unwrap();
        drop(log);

        let mut bytes = std::fs::read(&path).unwrap();
        bytes[before_replace + FRAME_HEADER_LEN] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();

        assert!(matches!(
            ManifestLog::open(dir.path()),
            Err(StorageError::Internal(_))
        ));
    }

    #[test]
    fn interleaved_add_replace_and_remove_replay_is_order_independent() {
        let spec = sample_spec();

        for add_before_replace in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
            log.append_add_file(10, &sample_file(1, dir.path()))
                .unwrap();
            log.append_add_file(20, &sample_file(2, dir.path()))
                .unwrap();
            log.append_add_file(25, &sample_file(3, dir.path()))
                .unwrap();
            if add_before_replace {
                log.append_add_file(30, &sample_file(4, dir.path()))
                    .unwrap();
                log.append_replace_files(&[sample_file(5, dir.path())], &[1, 2])
                    .unwrap();
            } else {
                log.append_replace_files(&[sample_file(5, dir.path())], &[1, 2])
                    .unwrap();
                log.append_add_file(30, &sample_file(4, dir.path()))
                    .unwrap();
            }
            log.append_remove_file(3).unwrap();
            drop(log);

            let (_, recovered) = ManifestLog::open(dir.path()).unwrap();
            let ids: Vec<u64> = recovered.files.iter().map(|f| f.id).collect();
            assert_eq!(ids, vec![4, 5]);
            assert_eq!(recovered.committed_lsn, 30);
            assert_eq!(recovered.next_file_id, 6);
        }
    }

    #[test]
    fn replace_files_rejects_invalid_invariants_and_supports_empty_added() {
        let dir = tempfile::tempdir().unwrap();
        let spec = sample_spec();
        let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
        log.append_add_file(5, &sample_file(1, dir.path())).unwrap();
        log.append_add_file(10, &sample_file(2, dir.path()))
            .unwrap();

        let dup_added = [sample_file(3, dir.path()), sample_file(3, dir.path())];
        assert!(matches!(
            log.append_replace_files(&dup_added[..1], &[]),
            Err(StorageError::Internal(_))
        ));
        assert!(matches!(
            log.append_replace_files(&dup_added[..1], &[1, 1]),
            Err(StorageError::Internal(_))
        ));
        assert!(matches!(
            log.append_replace_files(&dup_added, &[1]),
            Err(StorageError::Internal(_))
        ));
        assert!(matches!(
            log.append_replace_files(&[sample_file(1, dir.path())], &[1]),
            Err(StorageError::Internal(_))
        ));

        // Empty added is valid when removing files and survives reopen.
        log.append_replace_files(&[], &[1, 2]).unwrap();
        drop(log);
        let (_, recovered) = ManifestLog::open(dir.path()).unwrap();
        assert!(recovered.files.is_empty());
        assert_eq!(recovered.committed_lsn, 10);
        assert_eq!(recovered.next_file_id, 3);

        // Decode rejects empty removed list and ReplaceFiles before Init.
        let mut empty_removed = PayloadWriter::new();
        empty_removed.write_u8(TAG_REPLACE_FILES);
        empty_removed.write_u32(0);
        empty_removed.write_u32(0);
        assert!(matches!(
            decode_record(&empty_removed.into_bytes(), dir.path()),
            Err(StorageError::Internal(_))
        ));

        let payload = encode_replace_files(&[], &[7]).unwrap();
        let frames = [payload.as_slice()];
        assert!(matches!(
            replay_frames(&frames, Path::new(".")),
            Err(StorageError::Internal(_))
        ));
    }
}
