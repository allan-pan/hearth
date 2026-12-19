//! Incremental SQL statement splitter and REPL dot-command parser.

use crate::args::OutputFormat;
use crate::error::{CliError, CliResult};
use crate::timer::TimerMode;

pub(crate) const META_HELP: &str = "\
Commands:
  .help                      Show this help message
  .tables                    List tables in the data directory
  .schema <table>            Show columns and sort key for a table
  .explain <sql>             Show bound, optimized, and physical plans
  .format <table|csv|json>   Switch output format
  .timer <on|off>            Toggle query real/user/sys timing
  .reload                    Reload tables from the data directory
  .quit, .exit               Exit the session";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MetaCommand {
    Help,
    Tables,
    Schema(String),
    Explain(String),
    Format(OutputFormat),
    Timer(TimerMode),
    Reload,
    Quit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InputAction {
    Sql(String),
    Meta(MetaCommand),
}

impl InputAction {
    pub(crate) fn history_entry(&self) -> Option<String> {
        match self {
            Self::Sql(sql) => Some(format!("{sql};")),
            Self::Meta(MetaCommand::Quit) => None,
            Self::Meta(MetaCommand::Help) => Some(".help".to_owned()),
            Self::Meta(MetaCommand::Tables) => Some(".tables".to_owned()),
            Self::Meta(MetaCommand::Reload) => Some(".reload".to_owned()),
            Self::Meta(MetaCommand::Schema(table)) => Some(format!(".schema {table}")),
            Self::Meta(MetaCommand::Explain(sql)) => Some(format!(".explain {sql}")),
            Self::Meta(MetaCommand::Format(fmt)) => Some(format!(".format {fmt}")),
            Self::Meta(MetaCommand::Timer(mode)) => Some(format!(".timer {mode}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quote {
    Single,
    Double,
}

impl Quote {
    fn delim(self) -> char {
        match self {
            Self::Single => '\'',
            Self::Double => '"',
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanState {
    Normal,
    Quoted(Quote),
    LineComment,
    BlockComment,
}

#[derive(Debug)]
pub(crate) struct SqlBuffer {
    buf: String,
    state: ScanState,
}

impl SqlBuffer {
    pub(crate) fn new() -> Self {
        Self {
            buf: String::new(),
            state: ScanState::Normal,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.state == ScanState::Normal && self.buf.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.state = ScanState::Normal;
    }

    pub(crate) fn push_line(&mut self, line: &str) -> CliResult<Vec<InputAction>> {
        if self.is_empty() {
            let trimmed = line.trim();
            if trimmed.starts_with('.') {
                return parse_meta_command(trimmed).map(|cmd| vec![InputAction::Meta(cmd)]);
            }
        }

        let line = line
            .strip_suffix("\r\n")
            .or_else(|| line.strip_suffix('\n'))
            .unwrap_or(line);

        let mut actions = Vec::new();
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            match self.state {
                ScanState::Normal => match c {
                    ';' => {
                        if !self.buf.is_empty() {
                            actions.push(InputAction::Sql(self.buf.trim().to_owned()));
                            self.buf.clear();
                        }
                    }
                    '\'' => {
                        self.buf.push(c);
                        self.state = ScanState::Quoted(Quote::Single);
                    }
                    '"' => {
                        self.buf.push(c);
                        self.state = ScanState::Quoted(Quote::Double);
                    }
                    '-' if chars.peek() == Some(&'-') => {
                        chars.next();
                        if !self.buf.is_empty() {
                            self.buf.push_str("--");
                        }
                        self.state = ScanState::LineComment;
                    }
                    '/' if chars.peek() == Some(&'*') => {
                        chars.next();
                        if !self.buf.is_empty() {
                            self.buf.push_str("/*");
                        }
                        self.state = ScanState::BlockComment;
                    }
                    c if c.is_whitespace() => {
                        if !self.buf.is_empty() {
                            self.buf.push(c);
                        }
                    }
                    _ => self.buf.push(c),
                },
                ScanState::Quoted(quote) => {
                    let delim = quote.delim();
                    self.buf.push(c);
                    if c == delim {
                        if chars.peek() == Some(&delim) {
                            self.buf.push(chars.next().unwrap());
                        } else {
                            self.state = ScanState::Normal;
                        }
                    }
                }
                ScanState::LineComment => {
                    if c == '\n' {
                        if !self.buf.is_empty() {
                            self.buf.push('\n');
                        }
                        self.state = ScanState::Normal;
                    } else if !self.buf.is_empty() {
                        self.buf.push(c);
                    }
                }
                ScanState::BlockComment => {
                    if c == '*' && chars.peek() == Some(&'/') {
                        chars.next();
                        if !self.buf.is_empty() {
                            self.buf.push_str("*/");
                        }
                        self.state = ScanState::Normal;
                    } else if !self.buf.is_empty() {
                        self.buf.push(c);
                    }
                }
            }
        }

        if self.state == ScanState::LineComment {
            self.state = ScanState::Normal;
        }
        if !self.buf.is_empty() {
            self.buf.push('\n');
        }

        Ok(actions)
    }

    pub(crate) fn finish(&mut self) -> CliResult<Option<InputAction>> {
        let state = self.state;
        let buf = std::mem::take(&mut self.buf);
        self.state = ScanState::Normal;

        match state {
            ScanState::Quoted(Quote::Single) => Err(CliError::Recoverable(
                "unterminated single-quoted string".to_owned(),
            )),
            ScanState::Quoted(Quote::Double) => Err(CliError::Recoverable(
                "unterminated double-quoted identifier".to_owned(),
            )),
            ScanState::BlockComment => Err(CliError::Recoverable(
                "unterminated block comment".to_owned(),
            )),
            ScanState::Normal | ScanState::LineComment => {
                if buf.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(InputAction::Sql(buf.trim().to_owned())))
                }
            }
        }
    }
}

impl Default for SqlBuffer {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_meta_command(trimmed: &str) -> CliResult<MetaCommand> {
    let (cmd, rest) = match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };

    match cmd {
        ".help" => require_no_args(cmd, rest, MetaCommand::Help),
        ".tables" => require_no_args(cmd, rest, MetaCommand::Tables),
        ".reload" => require_no_args(cmd, rest, MetaCommand::Reload),
        ".quit" | ".exit" => require_no_args(cmd, rest, MetaCommand::Quit),
        ".schema" => Ok(MetaCommand::Schema(
            require_one_arg(rest, "usage: .schema <table>")?.to_owned(),
        )),
        ".format" => Ok(MetaCommand::Format(
            require_one_arg(rest, "usage: .format <table|csv|json>")?.parse()?,
        )),
        ".timer" => Ok(MetaCommand::Timer(
            require_one_arg(rest, "usage: .timer <on|off>")?.parse()?,
        )),
        ".explain" => {
            if rest.is_empty() {
                return Err(CliError::Recoverable("usage: .explain <sql>".to_owned()));
            }
            Ok(MetaCommand::Explain(rest.to_owned()))
        }
        _ => Err(CliError::Recoverable(format!(
            "unknown command: {cmd} (try .help)"
        ))),
    }
}

fn require_no_args(cmd: &str, rest: &str, result: MetaCommand) -> CliResult<MetaCommand> {
    if !rest.is_empty() {
        return Err(CliError::Recoverable(format!("{cmd} takes no arguments")));
    }
    Ok(result)
}

fn require_one_arg<'a>(rest: &'a str, usage: &str) -> CliResult<&'a str> {
    let mut parts = rest.split_whitespace();
    let Some(arg) = parts.next() else {
        return Err(CliError::Recoverable(usage.to_owned()));
    };
    if parts.next().is_some() {
        return Err(CliError::Recoverable(usage.to_owned()));
    }
    Ok(arg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dot_commands_when_buffer_empty() {
        let mut buf = SqlBuffer::new();
        assert_eq!(
            buf.push_line("  .help  ").unwrap(),
            vec![InputAction::Meta(MetaCommand::Help)]
        );
        assert_eq!(
            buf.push_line(".tables").unwrap(),
            vec![InputAction::Meta(MetaCommand::Tables)]
        );
        assert_eq!(
            buf.push_line(".schema orders").unwrap(),
            vec![InputAction::Meta(MetaCommand::Schema("orders".to_owned()))]
        );
        assert_eq!(
            buf.push_line(".explain SELECT 1 FROM orders").unwrap(),
            vec![InputAction::Meta(MetaCommand::Explain(
                "SELECT 1 FROM orders".to_owned()
            ))]
        );
        assert_eq!(
            buf.push_line(".format json").unwrap(),
            vec![InputAction::Meta(MetaCommand::Format(OutputFormat::Json))]
        );
        assert_eq!(
            buf.push_line(".timer on").unwrap(),
            vec![InputAction::Meta(MetaCommand::Timer(TimerMode::On))]
        );
        assert_eq!(
            buf.push_line(".timer OFF").unwrap(),
            vec![InputAction::Meta(MetaCommand::Timer(TimerMode::Off))]
        );
        assert_eq!(
            buf.push_line(".reload").unwrap(),
            vec![InputAction::Meta(MetaCommand::Reload)]
        );
        assert_eq!(
            buf.push_line(".quit").unwrap(),
            vec![InputAction::Meta(MetaCommand::Quit)]
        );
        assert_eq!(
            buf.push_line(".exit").unwrap(),
            vec![InputAction::Meta(MetaCommand::Quit)]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn rejects_malformed_dot_commands() {
        let mut buf = SqlBuffer::new();
        assert!(buf.push_line(".unknown").is_err());
        assert!(buf.push_line(".tables extra").is_err());
        assert!(buf.push_line(".schema").is_err());
        assert!(buf.push_line(".schema a b").is_err());
        assert!(buf.push_line(".format").is_err());
        assert!(buf.push_line(".format xml").is_err());
        assert!(buf.push_line(".timer").is_err());
        assert!(buf.push_line(".timer maybe").is_err());
        assert!(buf.push_line(".timer on off").is_err());
        assert!(buf.push_line(".explain   ").is_err());
    }

    #[test]
    fn splits_multiple_and_multiline_statements() {
        let mut buf = SqlBuffer::new();
        let actions = buf.push_line("SELECT 1; SELECT 2;").unwrap();
        assert_eq!(
            actions,
            vec![
                InputAction::Sql("SELECT 1".to_owned()),
                InputAction::Sql("SELECT 2".to_owned()),
            ]
        );
        assert!(buf.is_empty());

        assert!(buf.push_line("SELECT id").unwrap().is_empty());
        assert!(!buf.is_empty());
        let actions = buf.push_line("FROM orders;").unwrap();
        assert_eq!(
            actions,
            vec![InputAction::Sql("SELECT id\nFROM orders".to_owned())]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn ignores_semicolons_in_quotes_and_comments() {
        let mut buf = SqlBuffer::new();
        let actions = buf
            .push_line("SELECT 'a;b', 'it''s;ok', \"col;name\" FROM t; -- trailing; comment")
            .unwrap();
        assert_eq!(
            actions,
            vec![InputAction::Sql(
                "SELECT 'a;b', 'it''s;ok', \"col;name\" FROM t".to_owned()
            )]
        );
        assert!(buf.is_empty());

        assert!(buf.push_line("SELECT /* comment;").unwrap().is_empty());
        assert!(!buf.is_empty());
        let actions = buf.push_line("still; comment */ 1;").unwrap();
        assert_eq!(
            actions,
            vec![InputAction::Sql(
                "SELECT /* comment;\nstill; comment */ 1".to_owned()
            )]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn finish_handles_trailing_statement_and_unterminated_tokens() {
        let mut buf = SqlBuffer::new();
        assert!(buf.push_line("SELECT 1").unwrap().is_empty());
        assert_eq!(
            buf.finish().unwrap(),
            Some(InputAction::Sql("SELECT 1".to_owned()))
        );
        assert!(buf.is_empty());

        assert!(buf.push_line("-- comment only").unwrap().is_empty());
        assert!(buf.is_empty());
        assert_eq!(buf.finish().unwrap(), None);

        assert!(buf.push_line("SELECT 'oops").unwrap().is_empty());
        assert!(buf.finish().is_err());
        assert!(buf.is_empty());

        assert!(buf.push_line("SELECT \"oops").unwrap().is_empty());
        assert!(buf.finish().is_err());

        assert!(buf.push_line("/* oops").unwrap().is_empty());
        assert!(buf.finish().is_err());
    }

    #[test]
    fn leading_multiline_block_comment_leaves_buffer_empty() {
        let mut buf = SqlBuffer::new();
        assert!(buf.push_line("/* leading comment").unwrap().is_empty());
        assert!(!buf.is_empty());
        assert!(buf.buf.is_empty());

        assert!(buf.push_line("   still commenting */").unwrap().is_empty());
        assert!(buf.is_empty());
        assert!(buf.buf.is_empty());

        assert_eq!(
            buf.push_line(".tables").unwrap(),
            vec![InputAction::Meta(MetaCommand::Tables)]
        );
        assert!(buf.is_empty());
        assert!(buf.buf.is_empty());

        assert!(buf.push_line("/* another\n").unwrap().is_empty());
        assert!(buf.push_line("   block comment */").unwrap().is_empty());
        assert!(buf.is_empty());
        assert!(buf.buf.is_empty());
        assert_eq!(
            buf.push_line("SELECT 1;").unwrap(),
            vec![InputAction::Sql("SELECT 1".to_owned())]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn preserves_blank_lines_inside_multiline_quoted_strings() {
        for (l1, l2, l3) in [
            ("SELECT 'hello", "", "world';"),
            ("SELECT 'hello\n", "\n", "world';\n"),
            ("SELECT 'hello\r\n", "\r\n", "world';\r\n"),
        ] {
            let mut buf = SqlBuffer::new();
            assert!(buf.push_line(l1).unwrap().is_empty());
            assert!(buf.push_line(l2).unwrap().is_empty());
            let actions = buf.push_line(l3).unwrap();
            assert_eq!(
                actions,
                vec![InputAction::Sql("SELECT 'hello\n\nworld'".to_owned())]
            );
            assert!(buf.is_empty());
        }
    }

    #[test]
    fn formats_canonical_history_entries_and_skips_quit() {
        assert_eq!(
            InputAction::Sql("SELECT 1".to_owned()).history_entry(),
            Some("SELECT 1;".to_owned())
        );
        assert_eq!(
            InputAction::Meta(MetaCommand::Schema("ticks".to_owned())).history_entry(),
            Some(".schema ticks".to_owned())
        );
        assert_eq!(
            InputAction::Meta(MetaCommand::Format(OutputFormat::Csv)).history_entry(),
            Some(".format csv".to_owned())
        );
        assert_eq!(
            InputAction::Meta(MetaCommand::Timer(TimerMode::On)).history_entry(),
            Some(".timer on".to_owned())
        );
        assert_eq!(
            InputAction::Meta(MetaCommand::Timer(TimerMode::Off)).history_entry(),
            Some(".timer off".to_owned())
        );
        assert_eq!(InputAction::Meta(MetaCommand::Quit).history_entry(), None);
    }
}
