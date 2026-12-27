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

#[test]
fn failed_write_that_cannot_rollback_poisons_log_against_further_appends() {
    let dir = tempfile::tempdir().unwrap();
    let spec = sample_spec();
    let mut log = ManifestLog::create(dir.path(), &spec).unwrap();
    log.append_add_file(1, &sample_file(1, dir.path())).unwrap();
    assert!(!log.is_poisoned());
    drop(log);

    let path = dir.path().join(MANIFEST_FILENAME);
    let valid_len = std::fs::metadata(&path).unwrap().len();
    let readonly_file = OpenOptions::new().read(true).open(&path).unwrap();
    let mut broken_log = ManifestLog {
        state: LogState::Healthy {
            file: readonly_file,
            valid_len,
        },
    };

    assert!(matches!(
        broken_log.append_replace_files(&[sample_file(2, dir.path())], &[1]),
        Err(StorageError::Io(_))
    ));
    assert!(broken_log.is_poisoned());
    assert!(matches!(
        broken_log.append_add_file(2, &sample_file(3, dir.path())),
        Err(StorageError::Internal(_))
    ));
    assert!(matches!(
        broken_log.append_replace_files(&[sample_file(3, dir.path())], &[1]),
        Err(StorageError::Internal(_))
    ));
    assert_eq!(std::fs::metadata(&path).unwrap().len(), valid_len);
}
