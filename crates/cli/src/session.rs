//! Interactive, script, and one-shot SQL session execution.

use std::io::{BufRead, Write};
use std::ops::ControlFlow;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use engine::Engine;
use engine::catalog::Catalog;

use crate::args::OutputFormat;
use crate::catalog::DirCatalog;
use crate::error::{CliError, CliResult};
use crate::format::{format_result, format_schema, format_tables};
use crate::input::{InputAction, META_HELP, MetaCommand, SqlBuffer};
use crate::timer::{QueryTimer, QueryTiming, TimerMode};

pub(crate) enum LineEvent {
    Line(String),
    Interrupted,
    Eof,
}

pub(crate) trait LineInput {
    fn read_line(&mut self, prompt: &str) -> CliResult<LineEvent>;
    fn record_history(&mut self, entry: &str);
}

pub(crate) struct Session {
    catalog: Arc<DirCatalog>,
    engine: Engine,
    format: OutputFormat,
    timer: TimerMode,
}

impl Session {
    pub(crate) fn new(
        catalog: Arc<DirCatalog>,
        engine: Engine,
        format: OutputFormat,
        timer: TimerMode,
    ) -> Self {
        Self {
            catalog,
            engine,
            format,
            timer,
        }
    }

    pub(crate) fn run_command(
        &mut self,
        sql: &str,
        out: &mut impl Write,
        err: &mut impl Write,
    ) -> CliResult<()> {
        self.run_script(&mut sql.as_bytes(), out, err)
    }

    pub(crate) fn run_script(
        &mut self,
        reader: &mut impl BufRead,
        out: &mut impl Write,
        err: &mut impl Write,
    ) -> CliResult<()> {
        let mut buffer = SqlBuffer::new();
        let mut line = String::new();

        loop {
            line.clear();
            let eof = reader.read_line(&mut line)? == 0;
            let actions = if eof {
                buffer.finish()?.into_iter().collect()
            } else {
                buffer.push_line(&line)?
            };
            if let ControlFlow::Break(()) = self.execute_actions(actions, out, err, false)? {
                return Ok(());
            }
            if eof {
                return Ok(());
            }
        }
    }

    pub(crate) fn run_interactive(
        &mut self,
        input: &mut impl LineInput,
        out: &mut impl Write,
        err: &mut impl Write,
    ) -> CliResult<()> {
        let mut buffer = SqlBuffer::new();

        loop {
            let prompt = if buffer.is_empty() {
                "hearth> "
            } else {
                "   ...> "
            };

            let (eof, actions) = match input.read_line(prompt) {
                Ok(LineEvent::Interrupted) => {
                    buffer.clear();
                    continue;
                }
                Ok(LineEvent::Eof) => (true, buffer.finish().map(|opt| opt.into_iter().collect())),
                Ok(LineEvent::Line(line)) => (false, buffer.push_line(&line)),
                Err(e) if e.is_recoverable() => {
                    writeln!(err, "error: {e}")?;
                    err.flush()?;
                    continue;
                }
                Err(e) => return Err(e),
            };

            let run_result = actions.and_then(|actions| {
                for action in &actions {
                    if let Some(entry) = action.history_entry() {
                        input.record_history(&entry);
                    }
                }
                self.execute_actions(actions, out, err, true)
            });
            match run_result {
                Ok(ControlFlow::Continue(())) if eof => return Ok(()),
                Ok(ControlFlow::Continue(())) => {}
                Ok(ControlFlow::Break(())) => return Ok(()),
                Err(e) if e.is_recoverable() => {
                    writeln!(err, "error: {e}")?;
                    err.flush()?;
                    if eof {
                        return Ok(());
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn execute_actions(
        &mut self,
        actions: Vec<InputAction>,
        out: &mut impl Write,
        err: &mut impl Write,
        interactive: bool,
    ) -> CliResult<ControlFlow<()>> {
        for action in actions {
            if let ControlFlow::Break(()) = self.execute_action(action, out, err, interactive)? {
                return Ok(ControlFlow::Break(()));
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    fn execute_action(
        &mut self,
        action: InputAction,
        out: &mut impl Write,
        err: &mut impl Write,
        interactive: bool,
    ) -> CliResult<ControlFlow<()>> {
        match action {
            InputAction::Sql(sql) => self.execute_sql(&sql, out, err, interactive)?,
            InputAction::Meta(cmd) => match cmd {
                MetaCommand::Help => writeln!(out, "{META_HELP}")?,
                MetaCommand::Tables => {
                    let tables = self.catalog.tables();
                    format_tables(&tables, out)?;
                }
                MetaCommand::Schema(name) => {
                    let lookup = name.to_ascii_lowercase();
                    let Some(snapshot) = self.catalog.table(&lookup) else {
                        return Err(CliError::Recoverable(format!("unknown table: {name}")));
                    };
                    format_schema(&snapshot, out)?;
                }
                MetaCommand::Explain(sql) => {
                    let plan = self.engine.explain(&sql)?;
                    write!(out, "{plan}")?;
                }
                MetaCommand::Format(fmt) => {
                    self.format = fmt;
                    if interactive {
                        writeln!(out, "output format set to {fmt}")?;
                    }
                }
                MetaCommand::Timer(mode) => {
                    self.timer = mode;
                    if interactive {
                        writeln!(out, "timer set to {mode}")?;
                    }
                }
                MetaCommand::Reload => {
                    let count = self.catalog.reload()?;
                    if interactive {
                        let label = if count == 1 { "table" } else { "tables" };
                        writeln!(out, "reloaded {count} {label}")?;
                    }
                }
                MetaCommand::Quit => return Ok(ControlFlow::Break(())),
            },
        }
        out.flush()?;
        Ok(ControlFlow::Continue(()))
    }

    fn execute_sql(
        &self,
        sql: &str,
        out: &mut impl Write,
        err: &mut impl Write,
        interactive: bool,
    ) -> CliResult<()> {
        let show_row_footer = interactive && self.format == OutputFormat::Table;
        let timer = QueryTimer::start(self.timer, show_row_footer);
        let result = self.engine.sql(sql)?;
        let timing = timer.elapsed();
        format_result(&result, self.format, out)?;

        let row_summary = || {
            let rows: usize = result.batches.iter().map(RecordBatch::num_rows).sum();
            (rows, if rows == 1 { "row" } else { "rows" })
        };

        match timing {
            QueryTiming::None => {}
            QueryTiming::Wall(real) => {
                let (rows, label) = row_summary();
                writeln!(
                    out,
                    "({rows} {label} in {:.2} ms)",
                    real.as_secs_f64() * 1000.0
                )?;
            }
            QueryTiming::Full(full) => {
                if show_row_footer {
                    let (rows, label) = row_summary();
                    writeln!(out, "({rows} {label})")?;
                }
                out.flush()?;
                writeln!(err, "{full}")?;
                err.flush()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::{self, Cursor};
    use std::num::NonZeroUsize;

    use arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use storage::compact::CompactionConfig;
    use storage::ingest::{SyncPolicy, WriteConfig};
    use storage::runtime::StorageRuntime;
    use storage::store::TableStore;
    use storage::table::TableSpec;
    use tempfile::TempDir;

    use super::*;

    fn seed_store() -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("sym", DataType::Utf8View, true),
        ]));
        let spec = TableSpec::new(schema.clone(), ["id"]).unwrap();
        let store = TableStore::open(
            rt,
            dir.path().to_path_buf(),
            WriteConfig {
                sync: SyncPolicy::EveryBatch,
                flush_rows: NonZeroUsize::new(100).unwrap(),
                compaction: CompactionConfig::default(),
            },
        )
        .unwrap();
        let writer = store.create_table("ticks", spec).unwrap();

        let flushed = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(StringViewArray::from(vec![Some("AAPL"), None])) as ArrayRef,
            ],
        )
        .unwrap();
        writer.append(flushed).unwrap();
        writer.flush().unwrap();

        let live = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![3])) as ArrayRef,
                Arc::new(StringViewArray::from(vec![Some("MSFT")])) as ArrayRef,
            ],
        )
        .unwrap();
        writer.append(live).unwrap();
        dir
    }

    fn make_session(dir: &TempDir, format: OutputFormat) -> Session {
        make_session_with_timer(dir, format, TimerMode::Off)
    }

    fn make_session_with_timer(dir: &TempDir, format: OutputFormat, timer: TimerMode) -> Session {
        let rt = Arc::new(StorageRuntime::new(1).unwrap());
        let catalog = Arc::new(DirCatalog::open(dir.path().to_path_buf()).unwrap());
        let engine = Engine::new(rt, catalog.clone());
        Session::new(catalog, engine, format, timer)
    }

    struct MockLineInput {
        events: VecDeque<CliResult<LineEvent>>,
        prompts: Vec<String>,
        history: Vec<String>,
    }

    impl MockLineInput {
        fn from_lines(lines: impl IntoIterator<Item = &'static str>) -> Self {
            Self {
                events: lines
                    .into_iter()
                    .map(|s| Ok(LineEvent::Line(s.to_owned())))
                    .collect(),
                prompts: Vec::new(),
                history: Vec::new(),
            }
        }
    }

    impl LineInput for MockLineInput {
        fn read_line(&mut self, prompt: &str) -> CliResult<LineEvent> {
            self.prompts.push(prompt.to_owned());
            self.events.pop_front().unwrap_or(Ok(LineEvent::Eof))
        }

        fn record_history(&mut self, entry: &str) {
            self.history.push(entry.to_owned());
        }
    }

    #[test]
    fn command_mode_queries_flushed_and_wal_rows_and_dot_commands() {
        let dir = seed_store();
        let mut session = make_session(&dir, OutputFormat::Csv);

        let mut out = Vec::new();
        let mut err = Vec::new();
        session
            .run_command("SELECT id, sym FROM ticks ORDER BY id", &mut out, &mut err)
            .unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "id,sym\n1,AAPL\n2,\n3,MSFT\n"
        );
        assert!(err.is_empty());

        let mut multi = Vec::new();
        session
            .run_command(
                "SELECT count(*) AS n FROM ticks; SELECT id FROM ticks WHERE id = 3",
                &mut multi,
                &mut err,
            )
            .unwrap();
        assert_eq!(String::from_utf8(multi).unwrap(), "n\n3\nid\n3\n");

        let mut tables_out = Vec::new();
        session
            .run_command(".tables", &mut tables_out, &mut err)
            .unwrap();
        let tables_text = String::from_utf8(tables_out).unwrap();
        assert!(tables_text.contains("ticks"));
        assert!(tables_text.contains("3"));

        let mut schema_out = Vec::new();
        session
            .run_command(".schema ticks", &mut schema_out, &mut err)
            .unwrap();
        let schema_text = String::from_utf8(schema_out).unwrap();
        assert!(schema_text.contains("id"));
        assert!(schema_text.contains("sym"));

        let mut explain_out = Vec::new();
        session
            .run_command(".explain SELECT id FROM ticks", &mut explain_out, &mut err)
            .unwrap();
        assert!(String::from_utf8(explain_out).unwrap().contains("Scan"));
        assert!(err.is_empty());
    }

    #[test]
    fn script_mode_omits_prompts_and_stops_on_first_error() {
        let dir = seed_store();
        let mut session = make_session(&dir, OutputFormat::Table);

        let script = ".format csv\nSELECT id\nFROM ticks\nORDER BY id;\nSELECT * FROM missing;\nSELECT id FROM ticks;\n";
        let mut reader = Cursor::new(script.as_bytes());
        let mut out = Vec::new();
        let mut err = Vec::new();

        let res = session.run_script(&mut reader, &mut out, &mut err);
        assert!(res.is_err());
        assert_eq!(String::from_utf8(out).unwrap(), "id\n1\n2\n3\n");
        assert!(err.is_empty());
    }

    #[test]
    fn interactive_mode_prints_footers_recovers_from_errors_reloads_and_quits() {
        let dir = seed_store();
        let mut session = make_session(&dir, OutputFormat::Table);
        let mut input = MockLineInput::from_lines([
            "SELECT id",
            "FROM ticks WHERE id = 1;",
            "SELECT * FROM nope;",
            ".reload",
            ".quit",
            "SELECT id FROM ticks;",
        ]);
        let mut out = Vec::new();
        let mut err = Vec::new();

        session
            .run_interactive(&mut input, &mut out, &mut err)
            .unwrap();

        let out_text = String::from_utf8(out).unwrap();
        let err_text = String::from_utf8(err).unwrap();
        assert_eq!(
            input.prompts,
            vec!["hearth> ", "   ...> ", "hearth> ", "hearth> ", "hearth> "]
        );
        assert_eq!(
            input.history,
            vec![
                "SELECT id\nFROM ticks WHERE id = 1;",
                "SELECT * FROM nope;",
                ".reload",
            ]
        );
        assert!(out_text.contains("(1 row in "));
        assert!(out_text.contains("reloaded 1 table"));
        assert!(!out_text.contains("| 3 |"));
        assert!(err_text.contains("error:"));
    }

    #[test]
    fn schema_lookup_is_case_insensitive() {
        let dir = seed_store();
        let mut session = make_session(&dir, OutputFormat::Table);

        let mut out = Vec::new();
        let mut err = Vec::new();
        session
            .run_command(".schema TICKS", &mut out, &mut err)
            .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("id"));
        assert!(text.contains("sym"));
    }

    #[test]
    fn command_mode_stops_at_quit_before_later_invalid_commands() {
        let dir = seed_store();
        let mut session = make_session(&dir, OutputFormat::Csv);

        let mut out = Vec::new();
        let mut err = Vec::new();
        session
            .run_command(
                "SELECT id FROM ticks WHERE id = 1;\n.quit\n.bogus",
                &mut out,
                &mut err,
            )
            .unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "id\n1\n");
    }

    struct BrokenWrite;

    impl Write for BrokenWrite {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
    }

    #[test]
    fn broken_pipe_aborts_interactive_session_for_all_formats() {
        let dir = seed_store();

        for format in [OutputFormat::Table, OutputFormat::Csv, OutputFormat::Json] {
            let mut session = make_session(&dir, format);
            let mut input = MockLineInput::from_lines(["SELECT id FROM ticks;"]);
            let mut out = BrokenWrite;
            let mut err = Vec::new();
            let res = session.run_interactive(&mut input, &mut out, &mut err);
            assert!(
                matches!(
                    res,
                    Err(CliError::StreamIo(ref e)) if e.kind() == io::ErrorKind::BrokenPipe
                ),
                "expected StreamIo(BrokenPipe) for format {format}, got {res:?}"
            );
            assert!(err.is_empty());
        }
    }

    #[test]
    fn interrupted_and_recoverable_read_errors_keep_interactive_session_alive() {
        let dir = seed_store();
        let mut session = make_session(&dir, OutputFormat::Csv);
        let mut input = MockLineInput {
            events: VecDeque::from([
                Ok(LineEvent::Line("SELECT id".to_owned())),
                Ok(LineEvent::Interrupted),
                Err(CliError::Recoverable("invalid utf-8".to_owned())),
                Ok(LineEvent::Line(
                    "SELECT id FROM ticks WHERE id = 1;".to_owned(),
                )),
                Ok(LineEvent::Line(".tables".to_owned())),
                Ok(LineEvent::Eof),
            ]),
            prompts: Vec::new(),
            history: Vec::new(),
        };
        let mut out = Vec::new();
        let mut err = Vec::new();

        session
            .run_interactive(&mut input, &mut out, &mut err)
            .unwrap();

        assert_eq!(
            input.prompts,
            vec![
                "hearth> ", "   ...> ", "hearth> ", "hearth> ", "hearth> ", "hearth> "
            ]
        );
        assert_eq!(
            input.history,
            vec!["SELECT id FROM ticks WHERE id = 1;", ".tables"]
        );
        assert!(String::from_utf8(out).unwrap().contains("id\n1\n"));
        assert!(String::from_utf8(err).unwrap().contains("invalid utf-8"));
    }

    #[test]
    fn timer_command_prints_real_user_sys_and_toggles_off() {
        let dir = seed_store();
        let mut session = make_session(&dir, OutputFormat::Table);
        let mut input = MockLineInput::from_lines([
            ".timer on",
            "SELECT id FROM ticks WHERE id = 1;",
            ".timer off",
            "SELECT id FROM ticks WHERE id = 1;",
        ]);
        let mut out = Vec::new();
        let mut err = Vec::new();

        session
            .run_interactive(&mut input, &mut out, &mut err)
            .unwrap();

        let out_text = String::from_utf8(out).unwrap();
        let err_text = String::from_utf8(err).unwrap();
        assert!(out_text.contains("timer set to on"));
        assert!(out_text.contains("timer set to off"));
        assert!(!out_text.contains("Run Time (s):"));
        assert!(out_text.contains("(1 row)\n"));
        assert!(out_text.contains("(1 row in "));
        assert_eq!(err_text.matches("Run Time (s): real ").count(), 1);
        #[cfg(unix)]
        assert!(err_text.contains(" user ") && err_text.contains(" sys "));
    }

    #[test]
    fn timer_writes_to_stderr_without_corrupting_csv_or_json_stdout() {
        let dir = seed_store();

        let mut csv_session = make_session_with_timer(&dir, OutputFormat::Csv, TimerMode::On);
        let mut csv_out = Vec::new();
        let mut csv_err = Vec::new();
        csv_session
            .run_command(
                "SELECT id FROM ticks WHERE id = 1",
                &mut csv_out,
                &mut csv_err,
            )
            .unwrap();
        assert_eq!(String::from_utf8(csv_out).unwrap(), "id\n1\n");
        assert!(
            String::from_utf8(csv_err)
                .unwrap()
                .starts_with("Run Time (s): real ")
        );

        let mut json_session = make_session_with_timer(&dir, OutputFormat::Json, TimerMode::On);
        let mut reader = Cursor::new(b"SELECT id FROM ticks WHERE id = 1;\n".as_slice());
        let mut json_out = Vec::new();
        let mut json_err = Vec::new();
        json_session
            .run_script(&mut reader, &mut json_out, &mut json_err)
            .unwrap();
        assert_eq!(String::from_utf8(json_out).unwrap(), "{\"id\":1}\n");
        assert!(
            String::from_utf8(json_err)
                .unwrap()
                .starts_with("Run Time (s): real ")
        );
    }
}
