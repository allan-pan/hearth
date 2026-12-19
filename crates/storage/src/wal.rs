//! Segmented, CRC32C-checked write-ahead log (`wal-{segment_id:06}.log`).

use std::fs::{File, OpenOptions};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use arrow::record_batch::RecordBatch;

use crate::error::{StorageError, StorageResult};

const FRAME_HEADER_LEN: usize = 16;

pub(crate) struct WalRecovered {
    pub(crate) batches: Vec<RecordBatch>,
    pub(crate) last_lsn: u64,
}

struct ActiveSegment {
    id: u64,
    file: Arc<File>,
    max_lsn: u64,
}

struct ClosedSegment {
    id: u64,
    max_lsn: u64,
}

pub(crate) struct Wal {
    dir: PathBuf,
    active: Option<ActiveSegment>,
    next_segment_id: u64,
    closed: Vec<ClosedSegment>,
}

struct WalScan {
    recovered: WalRecovered,
    closed: Vec<ClosedSegment>,
    max_segment_id: u64,
    to_unlink: Vec<PathBuf>,
    to_truncate: Option<(PathBuf, usize)>,
}

impl Wal {
    pub(crate) fn open(dir: &Path, committed_lsn: u64) -> StorageResult<(Self, WalRecovered)> {
        let scan = scan_dir(dir, committed_lsn)?;

        // Phase 2: all segments validated; now apply truncation and obsolete-segment cleanup.
        if let Some((path, valid_end)) = scan.to_truncate {
            let file = OpenOptions::new().write(true).open(&path)?;
            file.set_len(valid_end as u64)?;
            file.sync_all()?;
        }
        for path in scan.to_unlink {
            remove_if_exists(&path)?;
        }

        let wal = Wal {
            dir: dir.to_path_buf(),
            active: None,
            next_segment_id: scan.max_segment_id + 1,
            closed: scan.closed,
        };
        Ok((wal, scan.recovered))
    }

    pub(crate) fn read_only(dir: &Path, committed_lsn: u64) -> StorageResult<WalRecovered> {
        Ok(scan_dir(dir, committed_lsn)?.recovered)
    }

    pub(crate) fn append(&mut self, lsn: u64, batch: &RecordBatch) -> StorageResult<()> {
        let frame = encode_frame(lsn, batch)?;
        match &mut self.active {
            Some(active) => {
                (&*active.file).write_all(&frame)?;
                active.max_lsn = active.max_lsn.max(lsn);
            }
            None => {
                let id = self.next_segment_id;
                let path = segment_path(&self.dir, id);
                let mut file = OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(&path)?;
                if let Err(err) = file.write_all(&frame) {
                    drop(file);
                    let _ = remove_if_exists(&path);
                    return Err(err.into());
                }
                self.next_segment_id += 1;
                self.active = Some(ActiveSegment {
                    id,
                    file: Arc::new(file),
                    max_lsn: lsn,
                });
            }
        }
        Ok(())
    }

    pub(crate) fn active_file(&self) -> Option<Arc<File>> {
        self.active.as_ref().map(|a| a.file.clone())
    }

    pub(crate) fn sync_data(&self) -> StorageResult<()> {
        if let Some(active) = &self.active {
            active.file.sync_data()?;
        }
        Ok(())
    }

    pub(crate) fn rotate(&mut self) {
        if let Some(active) = self.active.take() {
            self.closed.push(ClosedSegment {
                id: active.id,
                max_lsn: active.max_lsn,
            });
        }
    }

    pub(crate) fn unlink_up_to(&mut self, committed_lsn: u64) -> StorageResult<()> {
        let mut i = 0;
        while i < self.closed.len() {
            if self.closed[i].max_lsn <= committed_lsn {
                let path = segment_path(&self.dir, self.closed[i].id);
                remove_if_exists(&path)?;
                self.closed.remove(i);
            } else {
                i += 1;
            }
        }
        Ok(())
    }
}

fn scan_dir(dir: &Path, committed_lsn: u64) -> StorageResult<WalScan> {
    let mut segments = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if let Some(id) = name.to_str().and_then(parse_segment_id) {
            segments.push((id, entry.path()));
        }
    }
    segments.sort_by_key(|(id, _)| *id);

    let mut batches = Vec::new();
    let mut last_lsn = committed_lsn;
    let mut closed = Vec::new();
    let mut max_segment_id = 0u64;
    let mut to_unlink = Vec::new();
    let mut to_truncate: Option<(PathBuf, usize)> = None;

    let total = segments.len();
    for (index, (segment_id, path)) in segments.into_iter().enumerate() {
        let is_last = index + 1 == total;
        max_segment_id = max_segment_id.max(segment_id);

        let bytes = std::fs::read(&path)?;
        let scanned = scan_segment(&bytes, is_last)?;

        let mut seg_max_lsn: Option<u64> = None;
        for (lsn, payload) in scanned.frames {
            seg_max_lsn = Some(seg_max_lsn.map_or(lsn, |m| m.max(lsn)));
            last_lsn = last_lsn.max(lsn);
            if lsn > committed_lsn {
                batches.push(decode_batch(payload)?);
            }
        }

        match seg_max_lsn {
            Some(max_lsn) if max_lsn > committed_lsn => {
                if let Some(valid_end) = scanned.truncate_to {
                    to_truncate = Some((path, valid_end));
                }
                closed.push(ClosedSegment {
                    id: segment_id,
                    max_lsn,
                });
            }
            _ => {
                to_unlink.push(path);
            }
        }
    }

    Ok(WalScan {
        recovered: WalRecovered { batches, last_lsn },
        closed,
        max_segment_id,
        to_unlink,
        to_truncate,
    })
}

fn remove_if_exists(path: &Path) -> StorageResult<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn segment_path(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("wal-{id:06}.log"))
}

fn parse_segment_id(name: &str) -> Option<u64> {
    let digits = name.strip_prefix("wal-")?.strip_suffix(".log")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn encode_frame(lsn: u64, batch: &RecordBatch) -> StorageResult<Vec<u8>> {
    let mut writer = StreamWriter::try_new(vec![0u8; FRAME_HEADER_LEN], batch.schema().as_ref())?;
    writer.write(batch)?;
    writer.finish()?;
    let mut frame = writer.into_inner()?;

    let payload_len = u32::try_from(frame.len() - FRAME_HEADER_LEN)
        .map_err(|_| StorageError::Internal("WAL frame exceeds u32 length".into()))?;
    let crc = frame_crc(lsn, &frame[FRAME_HEADER_LEN..]);
    frame[0..4].copy_from_slice(&payload_len.to_le_bytes());
    frame[4..12].copy_from_slice(&lsn.to_le_bytes());
    frame[12..16].copy_from_slice(&crc.to_le_bytes());
    Ok(frame)
}

fn decode_batch(buf: &[u8]) -> StorageResult<RecordBatch> {
    let mut reader = StreamReader::try_new(Cursor::new(buf), None)?;
    let batch = reader
        .next()
        .transpose()?
        .ok_or_else(|| StorageError::Internal("WAL frame contains no record batch".into()))?;
    if reader.next().is_some() {
        return Err(StorageError::Internal(
            "WAL frame contains multiple record batches".into(),
        ));
    }
    Ok(batch)
}

fn frame_crc(lsn: u64, payload: &[u8]) -> u32 {
    let crc = crc32c::crc32c(&lsn.to_le_bytes());
    crc32c::crc32c_append(crc, payload)
}

struct ScannedSegment<'a> {
    frames: Vec<(u64, &'a [u8])>,
    truncate_to: Option<usize>,
}

enum FrameError {
    Truncated,
    CrcMismatch { at_eof: bool },
}

fn parse_frame(bytes: &[u8], offset: usize) -> Result<(u64, &[u8], usize), FrameError> {
    if bytes.len() - offset < FRAME_HEADER_LEN {
        return Err(FrameError::Truncated);
    }
    let payload_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
    let lsn = u64::from_le_bytes(bytes[offset + 4..offset + 12].try_into().unwrap());
    let stored_crc = u32::from_le_bytes(bytes[offset + 12..offset + 16].try_into().unwrap());

    let record_end = offset
        .checked_add(FRAME_HEADER_LEN)
        .and_then(|start| start.checked_add(payload_len))
        .filter(|&end| end <= bytes.len())
        .ok_or(FrameError::Truncated)?;

    let payload = &bytes[offset + FRAME_HEADER_LEN..record_end];
    if frame_crc(lsn, payload) != stored_crc {
        return Err(FrameError::CrcMismatch {
            at_eof: record_end == bytes.len(),
        });
    }
    Ok((lsn, payload, record_end))
}

fn scan_segment(bytes: &[u8], allow_torn_tail: bool) -> StorageResult<ScannedSegment<'_>> {
    let mut frames = Vec::new();
    let mut offset = 0usize;

    while offset < bytes.len() {
        match parse_frame(bytes, offset) {
            Ok((lsn, payload, next_offset)) => {
                frames.push((lsn, payload));
                offset = next_offset;
            }
            Err(FrameError::Truncated | FrameError::CrcMismatch { at_eof: true })
                if allow_torn_tail =>
            {
                return Ok(ScannedSegment {
                    frames,
                    truncate_to: Some(offset),
                });
            }
            Err(FrameError::Truncated) => {
                return Err(StorageError::Internal(
                    "truncated frame in non-final WAL segment".into(),
                ));
            }
            Err(FrameError::CrcMismatch { .. }) => {
                return Err(StorageError::Internal("CRC mismatch in WAL segment".into()));
            }
        }
    }

    Ok(ScannedSegment {
        frames,
        truncate_to: None,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::test_util::int64_values;

    fn batch_with_ids(ids: &[i64]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("tag", DataType::Utf8View, true),
        ]));
        let id_col = Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef;
        let tags: Vec<Option<String>> = ids
            .iter()
            .map(|id| {
                if id % 2 == 0 {
                    Some(format!("v{id}"))
                } else {
                    None
                }
            })
            .collect();
        let tag_col = Arc::new(StringViewArray::from(tags)) as ArrayRef;
        RecordBatch::try_new(schema, vec![id_col, tag_col]).unwrap()
    }

    #[test]
    fn write_rotate_replay_and_unlink_obsolete_segments() {
        let dir = tempfile::tempdir().unwrap();
        let (mut wal, recovered) = Wal::open(dir.path(), 0).unwrap();
        assert!(recovered.batches.is_empty());
        assert_eq!(recovered.last_lsn, 0);
        assert!(!segment_path(dir.path(), 1).exists());

        wal.append(1, &batch_with_ids(&[1, 2])).unwrap();
        wal.append(2, &batch_with_ids(&[3])).unwrap();
        wal.sync_data().unwrap();
        wal.rotate();

        wal.append(3, &batch_with_ids(&[4, 5])).unwrap();
        wal.sync_data().unwrap();
        wal.rotate();

        wal.append(4, &batch_with_ids(&[6])).unwrap();
        wal.sync_data().unwrap();

        // Unlink segment 1 (max_lsn = 2); segment 2 (max_lsn = 3) stays.
        wal.unlink_up_to(2).unwrap();
        assert!(!segment_path(dir.path(), 1).exists());
        assert!(segment_path(dir.path(), 2).exists());
        assert!(segment_path(dir.path(), 3).exists());

        // Calling unlink_up_to again for the same watermark is a no-op.
        wal.unlink_up_to(2).unwrap();
        drop(wal);

        // Reopen with committed_lsn = 3: segment 2 is unlinked, only LSN 4 replays.
        let (mut wal, recovered) = Wal::open(dir.path(), 3).unwrap();
        assert_eq!(recovered.last_lsn, 4);
        assert_eq!(int64_values(&recovered.batches), vec![6]);
        assert!(!segment_path(dir.path(), 2).exists());
        assert!(segment_path(dir.path(), 3).exists());
        assert!(!segment_path(dir.path(), 4).exists());

        // Once committed_lsn reaches 4, segment 3 (tracked in closed) unlinks cleanly.
        wal.unlink_up_to(4).unwrap();
        assert!(!segment_path(dir.path(), 3).exists());
    }

    #[test]
    fn open_and_rotate_do_not_create_empty_segments() {
        let dir = tempfile::tempdir().unwrap();
        let (mut wal, _) = Wal::open(dir.path(), 0).unwrap();
        wal.sync_data().unwrap();
        wal.rotate();
        wal.rotate();
        assert!(!segment_path(dir.path(), 1).exists());

        wal.append(1, &batch_with_ids(&[1])).unwrap();
        assert!(segment_path(dir.path(), 1).exists());
        wal.rotate();
        assert!(!segment_path(dir.path(), 2).exists());
    }

    #[test]
    fn truncated_and_corrupt_tail_on_last_segment_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let (mut wal, _) = Wal::open(dir.path(), 0).unwrap();
        wal.append(1, &batch_with_ids(&[10, 20])).unwrap();
        wal.sync_data().unwrap();
        let seg1 = segment_path(dir.path(), 1);
        let after_first = std::fs::metadata(&seg1).unwrap().len();

        wal.append(2, &batch_with_ids(&[30, 40])).unwrap();
        wal.sync_data().unwrap();
        drop(wal);

        // Truncate mid-frame on the last segment.
        let file = OpenOptions::new().write(true).open(&seg1).unwrap();
        file.set_len(after_first + 10).unwrap();
        drop(file);

        let (_wal, recovered) = Wal::open(dir.path(), 0).unwrap();
        assert_eq!(recovered.last_lsn, 1);
        assert_eq!(int64_values(&recovered.batches), vec![10, 20]);
        assert_eq!(std::fs::metadata(&seg1).unwrap().len(), after_first);

        // Corrupt the final byte of a second frame in the last segment.
        let dir2 = tempfile::tempdir().unwrap();
        let (mut wal, _) = Wal::open(dir2.path(), 0).unwrap();
        wal.append(1, &batch_with_ids(&[10])).unwrap();
        let seg = segment_path(dir2.path(), 1);
        let valid_len = std::fs::metadata(&seg).unwrap().len();
        wal.append(2, &batch_with_ids(&[20])).unwrap();
        wal.sync_data().unwrap();
        drop(wal);

        let mut bytes = std::fs::read(&seg).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&seg, &bytes).unwrap();

        let (_wal, recovered) = Wal::open(dir2.path(), 0).unwrap();
        assert_eq!(recovered.last_lsn, 1);
        assert_eq!(int64_values(&recovered.batches), vec![10]);
        assert_eq!(std::fs::metadata(&seg).unwrap().len(), valid_len);
    }

    #[test]
    fn mid_file_or_earlier_segment_corruption_returns_error_non_destructively() {
        // Mid-file corruption in segment 2 must not unlink obsolete segment 1.
        let dir = tempfile::tempdir().unwrap();
        let (mut wal, _) = Wal::open(dir.path(), 0).unwrap();
        wal.append(1, &batch_with_ids(&[1])).unwrap();
        wal.rotate();
        wal.append(2, &batch_with_ids(&[2])).unwrap();
        wal.append(3, &batch_with_ids(&[3])).unwrap();
        wal.sync_data().unwrap();
        drop(wal);

        let seg1 = segment_path(dir.path(), 1);
        let seg2 = segment_path(dir.path(), 2);
        let mut bytes = std::fs::read(&seg2).unwrap();
        bytes[FRAME_HEADER_LEN] ^= 0xFF;
        std::fs::write(&seg2, &bytes).unwrap();

        assert!(matches!(
            Wal::open(dir.path(), 1),
            Err(StorageError::Internal(_))
        ));
        assert!(seg1.exists());

        // Torn tail in an earlier (non-final) segment must also error.
        let dir2 = tempfile::tempdir().unwrap();
        let (mut wal, _) = Wal::open(dir2.path(), 0).unwrap();
        wal.append(1, &batch_with_ids(&[1])).unwrap();
        wal.rotate();
        wal.append(2, &batch_with_ids(&[2])).unwrap();
        wal.sync_data().unwrap();
        drop(wal);

        let earlier = segment_path(dir2.path(), 1);
        let mut earlier_bytes = std::fs::read(&earlier).unwrap();
        earlier_bytes.truncate(earlier_bytes.len() - 5);
        std::fs::write(&earlier, &earlier_bytes).unwrap();

        assert!(matches!(
            Wal::open(dir2.path(), 0),
            Err(StorageError::Internal(_))
        ));
    }

    #[test]
    fn ignores_non_wal_files_and_sorts_segments_numerically() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("manifest.log"), b"not a wal").unwrap();
        std::fs::write(dir.path().join("1.vortex"), b"not a wal").unwrap();
        std::fs::write(dir.path().join("wal-abc.log"), b"not a wal").unwrap();
        std::fs::write(dir.path().join("wal-+1.log"), b"not a wal").unwrap();

        let (mut wal, _) = Wal::open(dir.path(), 0).unwrap();
        wal.append(1, &batch_with_ids(&[100])).unwrap();
        wal.rotate();
        wal.append(2, &batch_with_ids(&[200])).unwrap();
        wal.sync_data().unwrap();
        drop(wal);

        std::fs::rename(
            segment_path(dir.path(), 1),
            segment_path(dir.path(), 999_999),
        )
        .unwrap();
        std::fs::rename(
            segment_path(dir.path(), 2),
            segment_path(dir.path(), 1_000_000),
        )
        .unwrap();

        let (mut wal, recovered) = Wal::open(dir.path(), 0).unwrap();
        assert_eq!(recovered.last_lsn, 2);
        assert_eq!(int64_values(&recovered.batches), vec![100, 200]);

        wal.append(3, &batch_with_ids(&[300])).unwrap();
        assert!(segment_path(dir.path(), 1_000_001).exists());
    }

    #[test]
    fn read_only_recovers_unflushed_batches_without_mutating_disk() {
        let dir = tempfile::tempdir().unwrap();
        let (mut wal, _) = Wal::open(dir.path(), 0).unwrap();

        // Segment 1: obsolete once committed_lsn == 2.
        wal.append(1, &batch_with_ids(&[10])).unwrap();
        wal.append(2, &batch_with_ids(&[20])).unwrap();
        wal.sync_data().unwrap();
        wal.rotate();

        // Segment 2: valid unflushed frames followed by torn trailing bytes.
        wal.append(3, &batch_with_ids(&[30, 40])).unwrap();
        wal.append(4, &batch_with_ids(&[50])).unwrap();
        wal.sync_data().unwrap();
        drop(wal);

        let seg1 = segment_path(dir.path(), 1);
        let seg2 = segment_path(dir.path(), 2);
        let valid_len = std::fs::metadata(&seg2).unwrap().len();
        let mut file = OpenOptions::new().append(true).open(&seg2).unwrap();
        file.write_all(&[0xFA, 0xCE, 0xB0, 0x0C, 0x11, 0x22, 0x33])
            .unwrap();
        drop(file);
        let torn_len = std::fs::metadata(&seg2).unwrap().len();
        assert!(torn_len > valid_len);

        let recovered = Wal::read_only(dir.path(), 2).unwrap();
        assert_eq!(recovered.last_lsn, 4);
        assert_eq!(int64_values(&recovered.batches), vec![30, 40, 50]);
        assert!(seg1.exists());
        assert_eq!(std::fs::metadata(&seg2).unwrap().len(), torn_len);
    }
}
