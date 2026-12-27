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

enum LogState {
    Healthy { file: File, valid_len: u64 },
    Poisoned,
}

pub(crate) struct ManifestLog {
    state: LogState,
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
        let valid_len = file.seek(SeekFrom::End(0))?;
        Ok(ManifestLog {
            state: LogState::Healthy { file, valid_len },
        })
    }

    pub(crate) fn open(dir: &Path) -> StorageResult<(Self, ManifestRecovered)> {
        let path = dir.join(MANIFEST_FILENAME);
        let mut file = OpenOptions::new().write(true).read(true).open(&path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;

        let (frames, valid_end, needs_truncate) = scan_frames(&bytes)?;
        let recovered = replay_frames(&frames, dir)?;

        let valid_len = valid_end as u64;
        if needs_truncate {
            file.set_len(valid_len)?;
            file.sync_all()?;
        }
        file.seek(SeekFrom::Start(valid_len))?;

        Ok((
            ManifestLog {
                state: LogState::Healthy { file, valid_len },
            },
            recovered,
        ))
    }

    pub(crate) fn read_only(dir: &Path) -> StorageResult<ManifestRecovered> {
        let bytes = std::fs::read(dir.join(MANIFEST_FILENAME))?;
        let (frames, _, _) = scan_frames(&bytes)?;
        replay_frames(&frames, dir)
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        matches!(self.state, LogState::Poisoned)
    }

    pub(crate) fn append_add_file(&mut self, wal_lsn: u64, file: &TableFile) -> StorageResult<()> {
        let payload = encode_add_file(wal_lsn, file)?;
        self.write_frame(&payload)
    }

    #[cfg(test)]
    pub(crate) fn append_remove_file(&mut self, file_id: u64) -> StorageResult<()> {
        let payload = encode_remove_file(file_id);
        self.write_frame(&payload)
    }

    pub(crate) fn append_replace_files(
        &mut self,
        added: &[TableFile],
        removed: &[u64],
    ) -> StorageResult<()> {
        let payload = encode_replace_files(added, removed)?;
        self.write_frame(&payload)
    }

    fn write_frame(&mut self, payload: &[u8]) -> StorageResult<()> {
        let LogState::Healthy { file, valid_len } = &mut self.state else {
            return Err(StorageError::Internal(
                "manifest log is poisoned after a failed write".into(),
            ));
        };
        let frame = encode_frame(payload)?;
        if let Err(err) = file.write_all(&frame) {
            let rolled_back =
                file.set_len(*valid_len).is_ok() && file.seek(SeekFrom::Start(*valid_len)).is_ok();
            if !rolled_back {
                self.state = LogState::Poisoned;
            }
            return Err(err.into());
        }
        if let Err(err) = file.sync_all() {
            self.state = LogState::Poisoned;
            return Err(err.into());
        }
        *valid_len += frame.len() as u64;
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

#[cfg(test)]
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
#[path = "manifest_tests.rs"]
mod tests;
