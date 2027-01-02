mod args;
mod catalog;
mod editor;
mod error;
mod format;
mod input;
mod session;
mod timer;

use std::io::{self, IsTerminal};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use args::{CliAction, CliConfig, RunMode, USAGE, parse_args, version_string};
use catalog::DirCatalog;
use editor::RustylineInput;
use engine::Engine;
use error::{CliError, CliResult};
use session::Session;
use storage::runtime::StorageRuntime;

fn main() -> ExitCode {
    let stdin_is_tty = io::stdin().is_terminal();
    let action = match parse_args(std::env::args().skip(1), stdin_is_tty) {
        Ok(action) => action,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let config = match action {
        CliAction::Help => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        CliAction::Version => {
            println!("{}", version_string());
            return ExitCode::SUCCESS;
        }
        CliAction::Run(config) => config,
    };

    if let Err(msg) = run(config) {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

fn validate_spill_dir(path: &Path) -> CliResult<()> {
    if path.as_os_str().is_empty() {
        return Err(CliError::Recoverable(
            "--spill-dir path must not be empty".to_owned(),
        ));
    }
    let not_a_dir = || {
        CliError::Recoverable(format!(
            "spill directory '{}' is not a directory",
            path.display()
        ))
    };
    let broken_symlink = || {
        CliError::Recoverable(format!(
            "spill directory '{}' contains a broken symlink",
            path.display()
        ))
    };
    let invalid_io = |err: io::Error| {
        CliError::Recoverable(format!(
            "invalid spill directory '{}': {err}",
            path.display()
        ))
    };

    let normalized: PathBuf = path.components().collect();
    for candidate in normalized.ancestors() {
        if candidate.as_os_str().is_empty() {
            break;
        }
        match std::fs::symlink_metadata(candidate) {
            Ok(meta) if meta.is_dir() => return Ok(()),
            Ok(meta) if meta.file_type().is_symlink() => match std::fs::metadata(candidate) {
                Ok(target) if target.is_dir() => return Ok(()),
                Ok(_) => return Err(not_a_dir()),
                Err(err) if err.kind() == io::ErrorKind::NotFound => return Err(broken_symlink()),
                Err(err) if err.kind() == io::ErrorKind::NotADirectory => return Err(not_a_dir()),
                Err(err) => return Err(invalid_io(err)),
            },
            Ok(_) => return Err(not_a_dir()),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                if candidate.components().next_back() == Some(Component::ParentDir) {
                    return Err(CliError::Recoverable(format!(
                        "invalid spill directory '{}': '..' traverses a non-existent directory",
                        path.display()
                    )));
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotADirectory => return Err(not_a_dir()),
            Err(err) => return Err(invalid_io(err)),
        }
    }
    Ok(())
}

fn build_engine(config: &CliConfig, catalog: Arc<DirCatalog>) -> CliResult<Engine> {
    if let Some(spill_dir) = &config.spill_dir {
        validate_spill_dir(spill_dir)?;
    }
    let runtime = match config.threads {
        None => StorageRuntime::with_defaults(),
        Some(threads) => StorageRuntime::new(threads.get()),
    }
    .map_err(|e| CliError::Recoverable(format!("failed to initialize runtime: {e}")))?;
    let mut engine = Engine::new(Arc::new(runtime), catalog);
    if let Some(limit) = config.memory_limit {
        engine = engine.with_memory_limit(limit.get());
    }
    if let Some(spill_dir) = &config.spill_dir {
        engine = engine.with_spill_dir(spill_dir);
    }
    Ok(engine)
}

fn run(config: CliConfig) -> CliResult<()> {
    let catalog = Arc::new(DirCatalog::open(config.data_dir.clone())?);
    let engine = build_engine(&config, catalog.clone())?;
    let mut session = Session::new(catalog, engine, config.format, config.timer);

    match config.mode {
        RunMode::Command(sql) => {
            let mut out = io::stdout().lock();
            let mut err = io::stderr().lock();
            session.run_command(&sql, &mut out, &mut err)
        }
        RunMode::Script => {
            let mut stdin = io::stdin().lock();
            let mut out = io::stdout().lock();
            let mut err = io::stderr().lock();
            session.run_script(&mut stdin, &mut out, &mut err)
        }
        RunMode::Interactive => {
            let mut input = RustylineInput::new()?;
            let mut out = io::stdout();
            let mut err = io::stderr();
            session.run_interactive(&mut input, &mut out, &mut err)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use storage::compact::CompactionConfig;
    use storage::ingest::{SyncPolicy, WriteConfig};
    use storage::store::TableStore;
    use storage::table::TableSpec;

    use super::*;

    fn seed_join_store() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("pad", DataType::Utf8View, false),
        ]));
        let store = TableStore::open(
            rt,
            dir.path().to_path_buf(),
            WriteConfig {
                sync: SyncPolicy::EveryBatch,
                flush_rows: NonZeroUsize::new(10_000).unwrap(),
                compaction: CompactionConfig::default(),
            },
        )
        .unwrap();
        let pad = "x".repeat(256);
        for table in ["l", "r"] {
            let spec = TableSpec::new(schema.clone(), ["k"]).unwrap();
            let writer = store.create_table(table, spec).unwrap();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from_iter_values(0..400i64)) as ArrayRef,
                    Arc::new(StringViewArray::from(vec![pad.as_str(); 400])) as ArrayRef,
                ],
            )
            .unwrap();
            writer.append(batch).unwrap();
            writer.flush().unwrap();
        }
        dir
    }

    #[test]
    fn validate_spill_dir_handles_files_existing_dirs_and_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let existing_dir = tmp.path().join("existing");
        std::fs::create_dir(&existing_dir).unwrap();
        validate_spill_dir(&existing_dir).unwrap();
        validate_spill_dir(&tmp.path().join("new/nested/dir")).unwrap();
        validate_spill_dir(Path::new(".")).unwrap();
        validate_spill_dir(Path::new("nonexistent_rel_spill/nested")).unwrap();

        let err = validate_spill_dir(Path::new("")).unwrap_err();
        assert!(err.to_string().contains("must not be empty"), "{err}");

        let regular_file = tmp.path().join("not_a_dir");
        std::fs::write(&regular_file, b"x").unwrap();
        for bad in [
            regular_file.clone(),
            PathBuf::from(format!("{}/", regular_file.display())),
            regular_file.join("child"),
        ] {
            let err = validate_spill_dir(&bad).unwrap_err();
            assert!(
                err.to_string().contains("not a directory"),
                "{}: {err}",
                bad.display()
            );
        }

        for parent_traversal in [
            tmp.path().join("missing/.."),
            tmp.path().join("missing/../not_a_dir"),
        ] {
            let err = validate_spill_dir(&parent_traversal).unwrap_err();
            assert!(
                err.to_string().contains("non-existent"),
                "{}: {err}",
                parent_traversal.display()
            );
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let dir_link = tmp.path().join("dir_link");
            symlink(&existing_dir, &dir_link).unwrap();
            validate_spill_dir(&dir_link).unwrap();
            validate_spill_dir(&dir_link.join("child")).unwrap();

            let file_link = tmp.path().join("file_link");
            symlink(&regular_file, &file_link).unwrap();
            for bad in [file_link.clone(), file_link.join("child")] {
                let err = validate_spill_dir(&bad).unwrap_err();
                assert!(
                    err.to_string().contains("not a directory"),
                    "{}: {err}",
                    bad.display()
                );
            }

            let dangling = tmp.path().join("dangling");
            symlink(tmp.path().join("missing_target"), &dangling).unwrap();
            for bad in [
                dangling.clone(),
                PathBuf::from(format!("{}/", dangling.display())),
                dangling.join("child"),
            ] {
                let err = validate_spill_dir(&bad).unwrap_err();
                assert!(
                    err.to_string().contains("broken symlink"),
                    "{}: {err}",
                    bad.display()
                );
            }
        }
    }

    #[test]
    fn build_engine_wires_memory_limit_and_spill_dir() {
        let data_dir = seed_join_store();
        let catalog = Arc::new(DirCatalog::open(data_dir.path().to_path_buf()).unwrap());
        let tmp = tempfile::tempdir().unwrap();

        let regular_file = tmp.path().join("not_a_dir");
        std::fs::write(&regular_file, b"x").unwrap();
        let CliAction::Run(bad_cfg) = parse_args(
            [
                "--spill-dir",
                regular_file.to_str().unwrap(),
                data_dir.path().to_str().unwrap(),
            ],
            false,
        )
        .unwrap() else {
            panic!("expected Run");
        };
        let err = build_engine(&bad_cfg, catalog.clone()).err().unwrap();
        assert!(err.to_string().contains("not a directory"), "{err}");

        let spill_dir = tmp.path().join("created_on_spill");
        assert!(!spill_dir.exists());
        let CliAction::Run(cfg) = parse_args(
            [
                "--threads=2",
                "--memory-limit=64KiB",
                "--spill-dir",
                spill_dir.to_str().unwrap(),
                data_dir.path().to_str().unwrap(),
            ],
            false,
        )
        .unwrap() else {
            panic!("expected Run");
        };
        let engine = build_engine(&cfg, catalog).unwrap();
        assert!(
            !spill_dir.exists(),
            "startup validation must not eagerly create --spill-dir"
        );
        let res = engine
            .sql("SELECT l.k, l.pad, r.pad FROM l INNER JOIN r ON l.k = r.k")
            .unwrap();
        let total_rows: usize = res.batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 400);
        assert!(
            spill_dir.is_dir(),
            "expected spilled join to materialize configured --spill-dir"
        );
        assert!(
            std::fs::read_dir(&spill_dir).unwrap().next().is_none(),
            "expected spill subdir cleanup after query"
        );
    }
}
