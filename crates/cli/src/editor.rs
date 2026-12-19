//! Interactive line editor backed by `rustyline` with persistent history.

use std::path::PathBuf;

use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;

use crate::error::{CliError, CliResult};
use crate::session::{LineEvent, LineInput};

pub(crate) struct RustylineInput {
    editor: DefaultEditor,
    history_path: Option<PathBuf>,
}

impl RustylineInput {
    pub(crate) fn new() -> CliResult<Self> {
        let mut editor = DefaultEditor::new()
            .map_err(|e| CliError::Recoverable(format!("failed to initialize line editor: {e}")))?;
        let history_path = std::env::var_os("HOME")
            .filter(|h| !h.is_empty())
            .map(|h| PathBuf::from(h).join(".hearth_history"));
        if let Some(path) = &history_path {
            let _ = editor.load_history(path);
        }
        Ok(Self {
            editor,
            history_path,
        })
    }
}

impl LineInput for RustylineInput {
    fn read_line(&mut self, prompt: &str) -> CliResult<LineEvent> {
        match self.editor.readline(prompt) {
            Ok(line) => Ok(LineEvent::Line(line)),
            Err(ReadlineError::Interrupted) => Ok(LineEvent::Interrupted),
            Err(ReadlineError::Eof) => Ok(LineEvent::Eof),
            Err(ReadlineError::Io(e)) => Err(CliError::StreamIo(e)),
            Err(other) => Err(CliError::Recoverable(other.to_string())),
        }
    }

    fn record_history(&mut self, entry: &str) {
        let _ = self.editor.add_history_entry(entry);
    }
}

impl Drop for RustylineInput {
    fn drop(&mut self) {
        if let Some(path) = &self.history_path {
            let _ = self.editor.save_history(path);
        }
    }
}
