//! Result and metadata formatting for table, CSV, and NDJSON output.

use std::io::{self, Write};

use arrow::record_batch::RecordBatch;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use engine::QueryResult;
use storage::table::Snapshot;

use crate::args::OutputFormat;
use crate::error::CliResult;

struct Column<'a> {
    name: &'a str,
    right_align: bool,
}

pub(crate) fn format_result(
    result: &QueryResult,
    format: OutputFormat,
    out: &mut impl Write,
) -> CliResult<()> {
    match format {
        OutputFormat::Table => format_result_table(result, out),
        OutputFormat::Csv => format_result_csv(result, out),
        OutputFormat::Json => format_result_json(result, out),
    }
}

pub(crate) fn format_tables(tables: &[(String, Snapshot)], out: &mut impl Write) -> CliResult<()> {
    let columns = [
        Column {
            name: "table",
            right_align: false,
        },
        Column {
            name: "columns",
            right_align: true,
        },
        Column {
            name: "files",
            right_align: true,
        },
        Column {
            name: "live_batches",
            right_align: true,
        },
        Column {
            name: "rows",
            right_align: true,
        },
        Column {
            name: "sort_key",
            right_align: false,
        },
    ];
    let rows: Vec<Vec<String>> = tables
        .iter()
        .map(|(name, snap)| {
            vec![
                name.clone(),
                snap.schema.fields().len().to_string(),
                snap.files.len().to_string(),
                snap.mem_batches.len().to_string(),
                snap.row_count().to_string(),
                snap.sort_key.join(", "),
            ]
        })
        .collect();
    write_ascii_table(&columns, &rows, out)?;
    Ok(())
}

pub(crate) fn format_schema(snapshot: &Snapshot, out: &mut impl Write) -> CliResult<()> {
    let columns = [
        Column {
            name: "column",
            right_align: false,
        },
        Column {
            name: "type",
            right_align: false,
        },
        Column {
            name: "nullable",
            right_align: false,
        },
        Column {
            name: "sort_key",
            right_align: true,
        },
    ];
    let rows: Vec<Vec<String>> = snapshot
        .schema
        .fields()
        .iter()
        .map(|field| {
            let sort_pos = snapshot
                .sort_key
                .iter()
                .position(|k| k == field.name())
                .map(|idx| (idx + 1).to_string())
                .unwrap_or_default();
            vec![
                field.name().clone(),
                field.data_type().to_string(),
                if field.is_nullable() { "yes" } else { "no" }.to_owned(),
                sort_pos,
            ]
        })
        .collect();
    write_ascii_table(&columns, &rows, out)?;
    Ok(())
}

fn format_result_table(result: &QueryResult, out: &mut impl Write) -> CliResult<()> {
    let columns: Vec<Column<'_>> = result
        .schema
        .fields()
        .iter()
        .map(|f| Column {
            name: f.name().as_str(),
            right_align: f.data_type().is_numeric(),
        })
        .collect();

    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in &result.batches {
        let formatters: Vec<ArrayFormatter<'_>> = batch
            .columns()
            .iter()
            .map(|col| ArrayFormatter::try_new(col.as_ref(), &options))
            .collect::<Result<_, _>>()?;
        for row_idx in 0..batch.num_rows() {
            let row = formatters
                .iter()
                .map(|fmt| fmt.value(row_idx).to_string())
                .collect();
            rows.push(row);
        }
    }

    write_ascii_table(&columns, &rows, out)?;
    Ok(())
}

fn format_result_csv(result: &QueryResult, out: &mut impl Write) -> CliResult<()> {
    let mut writer = arrow::csv::WriterBuilder::new()
        .with_header(true)
        .build(out);
    if result.batches.is_empty() {
        let empty = RecordBatch::new_empty(result.schema.clone());
        writer.write(&empty)?;
    } else {
        for batch in &result.batches {
            writer.write(batch)?;
        }
    }
    Ok(())
}

fn format_result_json(result: &QueryResult, out: &mut impl Write) -> CliResult<()> {
    let mut writer = arrow::json::LineDelimitedWriter::new(out);
    for batch in &result.batches {
        writer.write(batch)?;
    }
    writer.finish()?;
    Ok(())
}

fn write_ascii_table(
    columns: &[Column<'_>],
    rows: &[Vec<String>],
    out: &mut impl Write,
) -> io::Result<()> {
    let mut widths: Vec<usize> = columns.iter().map(|c| c.name.chars().count()).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.chars().count());
        }
    }

    let mut border = String::from("+");
    for &w in &widths {
        border.extend(std::iter::repeat_n('-', w + 2));
        border.push('+');
    }

    writeln!(out, "{border}")?;
    write!(out, "|")?;
    for (col, &w) in columns.iter().zip(&widths) {
        let name = col.name;
        write!(out, " {name:<w$} |")?;
    }
    writeln!(out)?;
    writeln!(out, "{border}")?;

    if !rows.is_empty() {
        for row in rows {
            write!(out, "|")?;
            for ((cell, &w), col) in row.iter().zip(&widths).zip(columns) {
                if col.right_align {
                    write!(out, " {cell:>w$} |")?;
                } else {
                    write!(out, " {cell:<w$} |")?;
                }
            }
            writeln!(out)?;
        }
        writeln!(out, "{border}")?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;

    fn sample_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]))
    }

    fn sample_result() -> QueryResult {
        let schema = sample_schema();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 100])) as ArrayRef,
                Arc::new(StringViewArray::from(vec![Some("alice"), None])) as ArrayRef,
            ],
        )
        .unwrap();
        QueryResult {
            schema,
            batches: vec![batch],
        }
    }

    #[test]
    fn formats_table_with_nulls_and_right_aligned_numbers() {
        let mut out = Vec::new();
        format_result(&sample_result(), OutputFormat::Table, &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert_eq!(
            rendered,
            concat!(
                "+-----+-------+\n",
                "| id  | name  |\n",
                "+-----+-------+\n",
                "|   1 | alice |\n",
                "| 100 | NULL  |\n",
                "+-----+-------+\n",
            )
        );
    }

    #[test]
    fn formats_empty_result_headers_for_table_csv_and_json() {
        let empty = QueryResult {
            schema: sample_schema(),
            batches: vec![],
        };

        let mut table_out = Vec::new();
        format_result(&empty, OutputFormat::Table, &mut table_out).unwrap();
        assert_eq!(
            String::from_utf8(table_out).unwrap(),
            concat!("+----+------+\n", "| id | name |\n", "+----+------+\n")
        );

        let mut csv_out = Vec::new();
        format_result(&empty, OutputFormat::Csv, &mut csv_out).unwrap();
        assert_eq!(String::from_utf8(csv_out).unwrap(), "id,name\n");

        let mut json_out = Vec::new();
        format_result(&empty, OutputFormat::Json, &mut json_out).unwrap();
        assert_eq!(String::from_utf8(json_out).unwrap(), "");
    }

    #[test]
    fn formats_csv_and_json_rows() {
        let result = sample_result();

        let mut csv_out = Vec::new();
        format_result(&result, OutputFormat::Csv, &mut csv_out).unwrap();
        assert_eq!(
            String::from_utf8(csv_out).unwrap(),
            "id,name\n1,alice\n100,\n"
        );

        let mut json_out = Vec::new();
        format_result(&result, OutputFormat::Json, &mut json_out).unwrap();
        let lines: Vec<&str> = std::str::from_utf8(&json_out).unwrap().lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"id\":1") && lines[0].contains("\"name\":\"alice\""));
        assert!(lines[1].contains("\"id\":100"));
    }
}
