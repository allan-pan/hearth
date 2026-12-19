mod args;
mod catalog;
mod editor;
mod error;
mod format;
mod input;
mod session;
mod timer;

use std::io::{self, IsTerminal};
use std::num::NonZeroUsize;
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

fn run(config: CliConfig) -> CliResult<()> {
    let catalog = Arc::new(DirCatalog::open(config.data_dir)?);
    let runtime = match (config.io_threads, config.cpu_threads) {
        (None, None) => StorageRuntime::with_defaults(),
        (io, cpu) => StorageRuntime::new(
            io.map_or(StorageRuntime::DEFAULT_IO_THREADS, NonZeroUsize::get),
            cpu.map_or_else(StorageRuntime::default_cpu_threads, NonZeroUsize::get),
        ),
    }
    .map_err(|e| CliError::Recoverable(format!("failed to initialize runtime: {e}")))?;
    let engine = Engine::new(Arc::new(runtime), catalog.clone());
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
