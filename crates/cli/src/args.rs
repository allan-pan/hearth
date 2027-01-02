//! Command-line argument parsing and configuration types for `hearth`.

use std::fmt;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::str::FromStr;

use crate::error::{CliError, CliResult};
use crate::timer::TimerMode;

pub(crate) const USAGE: &str = "\
Usage: hearth [OPTIONS] <DATA_DIR>
       hearth [OPTIONS] -d <DATA_DIR>

Query-only SQL CLI over a Hearth TableStore directory.

Options:
  -d, --data-dir <DIR>       Path to the TableStore data directory
  -c, --command <SQL>        Execute SQL or dot-command and exit
  -f, --format <FMT>         Output format: table, csv, json [default: table]
      --timer                Print query real/user/sys timing after each query
      --threads <N>          Worker threads [default: available cores]
      --memory-limit <SIZE>  Operator memory limit (B, K/M/G/T, KB/MB/GB/TB, KiB/MiB/GiB/TiB) [default: unlimited]
      --spill-dir <DIR>      Directory for temporary spill files [default: system temp dir]
  -h, --help                 Print help
  -V, --version              Print version";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Table,
    Csv,
    Json,
}

impl FromStr for OutputFormat {
    type Err = CliError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "table" => Ok(Self::Table),
            "csv" => Ok(Self::Csv),
            "json" => Ok(Self::Json),
            _ => Err(CliError::Recoverable(format!(
                "invalid output format '{s}' (expected table, csv, or json)"
            ))),
        }
    }
}

impl fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Table => f.write_str("table"),
            Self::Csv => f.write_str("csv"),
            Self::Json => f.write_str("json"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RunMode {
    Command(String),
    Script,
    Interactive,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CliConfig {
    pub(crate) data_dir: PathBuf,
    pub(crate) mode: RunMode,
    pub(crate) format: OutputFormat,
    pub(crate) timer: TimerMode,
    pub(crate) threads: Option<NonZeroUsize>,
    pub(crate) memory_limit: Option<NonZeroUsize>,
    pub(crate) spill_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliAction {
    Run(CliConfig),
    Help,
    Version,
}

pub(crate) fn version_string() -> String {
    format!("hearth {}", env!("CARGO_PKG_VERSION"))
}

pub(crate) fn parse_args<I, S>(args: I, stdin_is_tty: bool) -> CliResult<CliAction>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut data_dir: Option<PathBuf> = None;
    let mut command: Option<String> = None;
    let mut format = OutputFormat::Table;
    let mut timer = TimerMode::Off;
    let mut threads: Option<NonZeroUsize> = None;
    let mut memory_limit: Option<NonZeroUsize> = None;
    let mut spill_dir: Option<PathBuf> = None;
    let mut positional_only = false;

    let mut iter = args.into_iter().map(Into::into);
    while let Some(arg) = iter.next() {
        if positional_only {
            set_data_dir(&mut data_dir, arg)?;
            continue;
        }
        if arg == "--" {
            positional_only = true;
            continue;
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (arg.as_str(), None),
        };
        let mut next_or_inline = || -> CliResult<String> {
            match inline_val {
                Some(v) => Ok(v.to_owned()),
                None => next_value(&mut iter, flag),
            }
        };

        match (flag, inline_val) {
            ("-h" | "--help", None) => return Ok(CliAction::Help),
            ("-V" | "--version", None) => return Ok(CliAction::Version),
            ("-d" | "--data-dir", _) => set_data_dir(&mut data_dir, next_or_inline()?)?,
            ("-c" | "--command", _) => set_command(&mut command, next_or_inline()?)?,
            ("-f" | "--format", _) => format = next_or_inline()?.parse()?,
            ("--timer", None) => timer = TimerMode::On,
            ("--threads", _) => {
                threads = Some(parse_non_zero_usize("--threads", &next_or_inline()?)?);
            }
            ("--memory-limit", _) => {
                memory_limit = parse_memory_limit(&next_or_inline()?)?;
            }
            ("--spill-dir", _) => {
                spill_dir = Some(parse_spill_dir(next_or_inline()?)?);
            }
            _ if arg.starts_with('-') => {
                return Err(CliError::Recoverable(format!("unknown option: {arg}")));
            }
            _ => set_data_dir(&mut data_dir, arg)?,
        }
    }

    let Some(data_dir) = data_dir else {
        return Err(CliError::Recoverable(
            "missing required <DATA_DIR> argument".to_owned(),
        ));
    };

    let mode = match command {
        Some(sql) => RunMode::Command(sql),
        None if stdin_is_tty => RunMode::Interactive,
        None => RunMode::Script,
    };

    Ok(CliAction::Run(CliConfig {
        data_dir,
        mode,
        format,
        timer,
        threads,
        memory_limit,
        spill_dir,
    }))
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> CliResult<String> {
    iter.next()
        .ok_or_else(|| CliError::Recoverable(format!("option '{flag}' requires a value")))
}

fn set_data_dir(slot: &mut Option<PathBuf>, value: String) -> CliResult<()> {
    if value.is_empty() {
        return Err(CliError::Recoverable(
            "data directory path must not be empty".to_owned(),
        ));
    }
    if slot.is_some() {
        return Err(CliError::Recoverable(format!(
            "duplicate data directory argument: {value}"
        )));
    }
    *slot = Some(PathBuf::from(value));
    Ok(())
}

fn set_command(slot: &mut Option<String>, value: String) -> CliResult<()> {
    if slot.is_some() {
        return Err(CliError::Recoverable(
            "duplicate -c/--command option".to_owned(),
        ));
    }
    *slot = Some(value);
    Ok(())
}

fn parse_non_zero_usize(flag: &str, value: &str) -> CliResult<NonZeroUsize> {
    value.parse().map_err(|_| {
        CliError::Recoverable(format!("{flag} must be a positive integer, got '{value}'"))
    })
}

fn parse_memory_limit(value: &str) -> CliResult<Option<NonZeroUsize>> {
    if value.eq_ignore_ascii_case("unlimited") {
        return Ok(None);
    }
    let invalid = || {
        CliError::Recoverable(format!(
            "--memory-limit must be 'unlimited' or a positive byte size (e.g. 64K, 128MB, 1GiB), got '{value}'"
        ))
    };
    let too_large = || CliError::Recoverable(format!("--memory-limit is too large: '{value}'"));
    let digit_end = value
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(value.len());
    if digit_end == 0 {
        return Err(invalid());
    }
    let (digits, suffix) = value.split_at(digit_end);
    let multiplier: u64 = match suffix.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kib" => 1024,
        "kb" => 1_000,
        "m" | "mib" => 1024 * 1024,
        "mb" => 1_000_000,
        "g" | "gib" => 1024 * 1024 * 1024,
        "gb" => 1_000_000_000,
        "t" | "tib" => 1024 * 1024 * 1024 * 1024,
        "tb" => 1_000_000_000_000,
        _ => return Err(invalid()),
    };
    let amount: u64 = digits.parse().map_err(|_| too_large())?;
    let bytes = amount
        .checked_mul(multiplier)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(too_large)?;
    let limit = NonZeroUsize::new(bytes).ok_or_else(|| {
        CliError::Recoverable("--memory-limit must be greater than zero".to_owned())
    })?;
    Ok(Some(limit))
}

fn parse_spill_dir(value: String) -> CliResult<PathBuf> {
    if value.is_empty() {
        return Err(CliError::Recoverable(
            "--spill-dir path must not be empty".to_owned(),
        ));
    }
    Ok(PathBuf::from(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_positional_and_interactive_or_script_mode() {
        let interactive = parse_args(["/tmp/data"], true).unwrap();
        assert_eq!(
            interactive,
            CliAction::Run(CliConfig {
                data_dir: PathBuf::from("/tmp/data"),
                mode: RunMode::Interactive,
                format: OutputFormat::Table,
                timer: TimerMode::Off,
                threads: None,
                memory_limit: None,
                spill_dir: None,
            })
        );

        let script = parse_args(["/tmp/data"], false).unwrap();
        assert!(matches!(
            script,
            CliAction::Run(CliConfig {
                mode: RunMode::Script,
                ..
            })
        ));
    }

    #[test]
    fn parses_all_flags_and_equals_forms() {
        let action = parse_args(
            [
                "--data-dir=/var/hearth",
                "-c",
                "SELECT 1",
                "--format=CSV",
                "--timer",
                "--threads=4",
                "--memory-limit=512MiB",
                "--spill-dir",
                "/var/tmp/hearth-spill",
            ],
            true,
        )
        .unwrap();
        assert_eq!(
            action,
            CliAction::Run(CliConfig {
                data_dir: PathBuf::from("/var/hearth"),
                mode: RunMode::Command("SELECT 1".to_owned()),
                format: OutputFormat::Csv,
                timer: TimerMode::On,
                threads: NonZeroUsize::new(4),
                memory_limit: NonZeroUsize::new(512 * 1024 * 1024),
                spill_dir: Some(PathBuf::from("/var/tmp/hearth-spill")),
            })
        );

        let short = parse_args(["-d", "/data", "-f", "json"], false).unwrap();
        assert!(matches!(
            short,
            CliAction::Run(CliConfig {
                format: OutputFormat::Json,
                ..
            })
        ));
    }

    #[test]
    fn help_and_version_short_circuit() {
        assert_eq!(parse_args(["-h"], false).unwrap(), CliAction::Help);
        assert_eq!(parse_args(["--help"], true).unwrap(), CliAction::Help);
        assert_eq!(parse_args(["-V"], false).unwrap(), CliAction::Version);
        assert_eq!(parse_args(["--version"], true).unwrap(), CliAction::Version);
    }

    #[test]
    fn rejects_invalid_flags_duplicates_and_zero_threads() {
        assert!(parse_args(Vec::<String>::new(), true).is_err());
        assert!(parse_args(["/a", "/b"], true).is_err());
        assert!(parse_args(["-d", "/a", "/b"], true).is_err());
        assert!(parse_args(["/a", "--bogus"], true).is_err());
        assert!(parse_args(["-"], true).is_err());
        assert!(parse_args(["/a", "--threads", "0"], true).is_err());
        assert_eq!(
            parse_args(["/a", "--io-threads", "2"], true)
                .unwrap_err()
                .to_string(),
            "unknown option: --io-threads"
        );
        assert_eq!(
            parse_args(["/a", "--io-threads=2"], true)
                .unwrap_err()
                .to_string(),
            "unknown option: --io-threads=2"
        );
        assert!(parse_args(["/a", "--threads", "abc"], true).is_err());
        assert!(parse_args(["/a", "-f", "xml"], true).is_err());
        assert!(parse_args(["/a", "-c", "SELECT 1", "-c", "SELECT 2"], true).is_err());
        assert!(parse_args(["/a", "-c"], true).is_err());
    }

    #[test]
    fn rejects_help_and_version_with_inline_values() {
        assert!(parse_args(["--help=foo"], false).is_err());
        assert!(parse_args(["--version=1"], true).is_err());
        assert!(parse_args(["/a", "--timer=on"], true).is_err());
    }

    #[test]
    fn parses_memory_limit_suffixes_and_rejects_invalid_values() {
        for (input, expected) in [
            ("4096", 4096),
            ("4096B", 4096),
            ("4096b", 4096),
            ("64K", 64 * 1024),
            ("64k", 64 * 1024),
            ("64KiB", 64 * 1024),
            ("64kib", 64 * 1024),
            ("64KB", 64_000),
            ("64kb", 64_000),
            ("128M", 128 * 1024 * 1024),
            ("128MiB", 128 * 1024 * 1024),
            ("128MB", 128_000_000),
            ("1G", 1024 * 1024 * 1024),
            ("1GiB", 1024 * 1024 * 1024),
            ("2gb", 2_000_000_000),
            (
                &format!("{}K", usize::MAX / 1024),
                (usize::MAX / 1024) * 1024,
            ),
            (&usize::MAX.to_string(), usize::MAX),
        ] {
            let CliAction::Run(cfg) =
                parse_args(["/data", "--memory-limit", input], false).unwrap()
            else {
                panic!("expected Run for {input}");
            };
            assert_eq!(cfg.memory_limit, NonZeroUsize::new(expected), "{input}");
        }

        #[cfg(target_pointer_width = "64")]
        for (input, expected) in [
            ("1T", 1024 * 1024 * 1024 * 1024),
            ("1TiB", 1024 * 1024 * 1024 * 1024),
            ("1TB", 1_000_000_000_000),
            ("2tb", 2_000_000_000_000),
        ] {
            let CliAction::Run(cfg) =
                parse_args(["/data", "--memory-limit", input], false).unwrap()
            else {
                panic!("expected Run for {input}");
            };
            assert_eq!(cfg.memory_limit, NonZeroUsize::new(expected), "{input}");
        }

        for zero in ["0", "0B", "0K", "0KB", "0MiB", "0GB", "0TB"] {
            let err = parse_args(["/data", "--memory-limit", zero], false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("greater than zero"), "{zero}: {err}");
        }

        let mul_overflow = format!("{}K", usize::MAX / 1024 + 1);
        for overflow in [mul_overflow.as_str(), "999999999999999999999999999999"] {
            let err = parse_args(["/data", "--memory-limit", overflow], false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("too large"), "{overflow}: {err}");
        }

        for malformed in [
            "",
            "-64K",
            "+64K",
            "1.5G",
            "MiB",
            "10PB",
            "10ki",
            "64K ",
            " 64K",
            "999999999999999999999999999999foo",
        ] {
            let err = parse_args(["/data", "--memory-limit", malformed], false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("positive byte size"), "{malformed}: {err}");
        }

        assert!(parse_args(["/data", "--memory-limit"], false).is_err());
        assert!(parse_args(["/data", "--memory-limit="], false).is_err());
        assert!(parse_args(["/data", "--spill-dir"], false).is_err());
        assert!(parse_args(["/data", "--spill-dir="], false).is_err());
        assert!(parse_args(["/data", "--spill-dir", ""], false).is_err());

        let CliAction::Run(cfg) = parse_args(
            [
                "/data",
                "--memory-limit=64K",
                "--memory-limit=128KiB",
                "--spill-dir=/a",
                "--spill-dir=/b",
            ],
            false,
        )
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(cfg.memory_limit, NonZeroUsize::new(128 * 1024));
        assert_eq!(cfg.spill_dir, Some(PathBuf::from("/b")));

        for val in ["unlimited", "UNLIMITED", "Unlimited"] {
            let CliAction::Run(cfg) = parse_args(
                ["/data", "--memory-limit=64K", "--memory-limit", val],
                false,
            )
            .unwrap() else {
                panic!("expected Run for {val}");
            };
            assert_eq!(cfg.memory_limit, None, "{val}");
        }
    }
}
