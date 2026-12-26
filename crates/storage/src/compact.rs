use std::num::NonZeroU64;

use crate::block_index::BLOCK_ROWS;
use crate::error::{StorageError, StorageResult};
use crate::table::TableFile;

const DEFAULT_MIN_FILES: usize = 4;
const DEFAULT_MAX_FILES_PER_JOB: usize = 32;
const DEFAULT_TIER_SIZE_RATIO: NonZeroU64 = NonZeroU64::new(2).unwrap();
const DEFAULT_TARGET_FILE_ROWS: NonZeroU64 = NonZeroU64::new(256 * BLOCK_ROWS as u64).unwrap();
const DEFAULT_MAX_FILE_ROWS: NonZeroU64 =
    NonZeroU64::new(DEFAULT_TARGET_FILE_ROWS.get() * 2).unwrap();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionConfig {
    /// Spawn a background compactor thread. Default: `true`.
    pub enabled: bool,
    /// Minimum files in one size tier to trigger automatic compaction. Default: `4`.
    pub min_files: usize,
    /// Maximum files merged in one automatic compaction job. Default: `32`.
    pub max_files_per_job: usize,
    /// Maximum row-count ratio (`max_rows <= min_rows * tier_size_ratio`) inside a tier.
    /// A value of `1` groups only equal-row-count files. Default: `2`.
    pub tier_size_ratio: NonZeroU64,
    /// Target rows per compacted output file. Files with `row_count >= target_file_rows`
    /// are excluded from automatic size tiers. Default: `2_097_152` (256 * 8,192).
    pub target_file_rows: NonZeroU64,
    /// Hard cap per output file when a single leading sort key spans more than
    /// `target_file_rows`. Must satisfy `max_file_rows >= 2 * target_file_rows`.
    /// Default: `4_194_304` (512 * 8,192).
    pub max_file_rows: NonZeroU64,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_files: DEFAULT_MIN_FILES,
            max_files_per_job: DEFAULT_MAX_FILES_PER_JOB,
            tier_size_ratio: DEFAULT_TIER_SIZE_RATIO,
            target_file_rows: DEFAULT_TARGET_FILE_ROWS,
            max_file_rows: DEFAULT_MAX_FILE_ROWS,
        }
    }
}

impl CompactionConfig {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> StorageResult<()> {
        (*self).validated().map(|_| ())
    }

    pub(crate) fn validated(self) -> StorageResult<ValidatedCompactionConfig> {
        if self.min_files < 2 {
            return Err(StorageError::Plan(format!(
                "compaction min_files must be >= 2, got {}",
                self.min_files
            )));
        }
        if self.max_files_per_job < self.min_files {
            return Err(StorageError::Plan(format!(
                "compaction max_files_per_job ({}) must be >= min_files ({})",
                self.max_files_per_job, self.min_files
            )));
        }
        let min_max_rows =
            self.target_file_rows.get().checked_mul(2).ok_or_else(|| {
                StorageError::Plan("compaction target_file_rows is too large".into())
            })?;
        if self.max_file_rows.get() < min_max_rows {
            return Err(StorageError::Plan(format!(
                "compaction max_file_rows ({}) must be >= 2 * target_file_rows ({min_max_rows})",
                self.max_file_rows.get()
            )));
        }
        Ok(ValidatedCompactionConfig(self))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidatedCompactionConfig(CompactionConfig);

#[allow(dead_code)]
impl ValidatedCompactionConfig {
    pub(crate) fn get(&self) -> &CompactionConfig {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionStats {
    pub files_in: usize,
    pub files_out: usize,
    pub rows_compacted: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
}

#[allow(dead_code)]
pub(crate) fn pick_tier_job(
    files: &[TableFile],
    config: &ValidatedCompactionConfig,
) -> Option<Vec<TableFile>> {
    let config = config.get();
    if !config.enabled {
        return None;
    }

    let target_rows = config.target_file_rows.get();
    let mut eligible: Vec<&TableFile> =
        files.iter().filter(|f| f.row_count < target_rows).collect();
    if eligible.len() < config.min_files {
        return None;
    }

    eligible.sort_unstable_by_key(|f| (f.row_count, f.id));

    let ratio = config.tier_size_ratio.get();
    let mut tier_end = 0;
    for tier_start in 0..=eligible.len() - config.min_files {
        let limit = eligible[tier_start].row_count.max(1).saturating_mul(ratio);
        while tier_end < eligible.len() && eligible[tier_end].row_count <= limit {
            tier_end += 1;
        }

        let tier_len = tier_end - tier_start;
        if tier_len >= config.min_files {
            let take = tier_len.min(config.max_files_per_job);
            return Some(
                eligible[tier_start..tier_start + take]
                    .iter()
                    .map(|&f| f.clone())
                    .collect(),
            );
        }
        if tier_end == eligible.len() {
            break;
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn fake_file(id: u64, row_count: u64) -> TableFile {
        TableFile {
            id,
            path: TableFile::path_in(Path::new("."), id),
            row_count,
            size_bytes: row_count * 8,
            stats: Vec::new(),
        }
    }

    #[test]
    fn config_defaults_and_validation() {
        let default = CompactionConfig::default();
        assert!(default.enabled);
        assert_eq!(default.min_files, 4);
        assert_eq!(default.max_files_per_job, 32);
        assert_eq!(default.tier_size_ratio.get(), 2);
        assert_eq!(default.target_file_rows.get(), 2_097_152);
        assert_eq!(default.max_file_rows.get(), 4_194_304);
        default.validate().unwrap();

        let disabled = CompactionConfig::disabled();
        assert!(!disabled.enabled);
        disabled.validate().unwrap();

        for min_files in [0, 1] {
            let bad = CompactionConfig {
                min_files,
                ..default
            };
            assert!(matches!(bad.validate(), Err(StorageError::Plan(_))));
        }

        let bad_max_files = CompactionConfig {
            min_files: 4,
            max_files_per_job: 3,
            ..default
        };
        assert!(matches!(
            bad_max_files.validate(),
            Err(StorageError::Plan(_))
        ));

        let bad_max_rows = CompactionConfig {
            target_file_rows: NonZeroU64::new(1_000).unwrap(),
            max_file_rows: NonZeroU64::new(1_999).unwrap(),
            ..default
        };
        assert!(matches!(
            bad_max_rows.validate(),
            Err(StorageError::Plan(_))
        ));

        let overflow_target = CompactionConfig {
            target_file_rows: NonZeroU64::new(u64::MAX).unwrap(),
            max_file_rows: NonZeroU64::new(u64::MAX).unwrap(),
            ..default
        };
        assert!(matches!(
            overflow_target.validate(),
            Err(StorageError::Plan(_))
        ));
    }

    #[test]
    fn pick_tier_job_selects_lowest_eligible_tier_caps_max_files_and_breaks_ties_by_id() {
        let cfg = CompactionConfig {
            min_files: 3,
            max_files_per_job: 4,
            tier_size_ratio: NonZeroU64::new(2).unwrap(),
            target_file_rows: NonZeroU64::new(10_000).unwrap(),
            max_file_rows: NonZeroU64::new(20_000).unwrap(),
            enabled: true,
        }
        .validated()
        .unwrap();

        let files = vec![
            fake_file(20, 5_000),
            fake_file(21, 6_000),
            fake_file(22, 7_000),
            fake_file(1, 100),
            fake_file(2, 150),
            fake_file(14, 1_500),
            fake_file(12, 1_000),
            fake_file(10, 1_000),
            fake_file(15, 2_000),
            fake_file(13, 1_200),
        ];

        let picked = pick_tier_job(&files, &cfg).unwrap();
        let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
        assert_eq!(picked_ids, vec![10, 12, 13, 14]);
    }

    #[test]
    fn pick_tier_job_does_not_starve_tier_after_stray_smaller_file() {
        let cfg = CompactionConfig {
            min_files: 4,
            max_files_per_job: 8,
            tier_size_ratio: NonZeroU64::new(2).unwrap(),
            target_file_rows: NonZeroU64::new(100_000).unwrap(),
            max_file_rows: NonZeroU64::new(200_000).unwrap(),
            enabled: true,
        }
        .validated()
        .unwrap();

        let files = vec![
            fake_file(1, 5_500),
            fake_file(2, 10_000),
            fake_file(3, 10_000),
            fake_file(4, 12_000),
            fake_file(5, 12_000),
        ];
        let picked = pick_tier_job(&files, &cfg).unwrap();
        let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
        assert_eq!(picked_ids, vec![2, 3, 4, 5]);
    }

    #[test]
    fn pick_tier_job_respects_disabled_target_rows_ratio_one_and_zero_row_files() {
        let disabled = CompactionConfig::disabled().validated().unwrap();
        let small = vec![
            fake_file(1, 10),
            fake_file(2, 10),
            fake_file(3, 10),
            fake_file(4, 10),
        ];
        assert!(pick_tier_job(&small, &disabled).is_none());

        let cfg = CompactionConfig {
            min_files: 3,
            max_files_per_job: 8,
            tier_size_ratio: NonZeroU64::new(2).unwrap(),
            target_file_rows: NonZeroU64::new(1_000).unwrap(),
            max_file_rows: NonZeroU64::new(2_000).unwrap(),
            enabled: true,
        }
        .validated()
        .unwrap();

        let large_only = vec![
            fake_file(1, 1_000),
            fake_file(2, 1_000),
            fake_file(3, 1_500),
            fake_file(4, 2_000),
        ];
        assert!(pick_tier_job(&large_only, &cfg).is_none());

        let with_zero_rows = vec![
            fake_file(1, 0),
            fake_file(2, 1),
            fake_file(3, 2),
            fake_file(4, 5),
        ];
        let picked = pick_tier_job(&with_zero_rows, &cfg).unwrap();
        let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
        assert_eq!(picked_ids, vec![1, 2, 3]);

        let exact_ratio = CompactionConfig {
            min_files: 3,
            tier_size_ratio: NonZeroU64::new(1).unwrap(),
            ..CompactionConfig::default()
        }
        .validated()
        .unwrap();
        let mixed = vec![
            fake_file(1, 100),
            fake_file(2, 101),
            fake_file(3, 200),
            fake_file(4, 200),
            fake_file(5, 200),
        ];
        let picked = pick_tier_job(&mixed, &exact_ratio).unwrap();
        let picked_ids: Vec<u64> = picked.iter().map(|f| f.id).collect();
        assert_eq!(picked_ids, vec![3, 4, 5]);
    }
}
