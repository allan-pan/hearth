//! Scan requests: which columns to read ([`Projection`]) and which rows to keep ([`Predicate`]).

use std::cmp::Ordering;
use std::fmt;

use arrow::datatypes::{Field, Schema};

use crate::error::{StorageError, StorageResult};
use crate::value::Literal;

#[derive(Debug, Clone)]
pub struct Projection {
    pub columns: Vec<String>,
}

impl Projection {
    pub fn new<S: Into<String>>(columns: impl IntoIterator<Item = S>) -> Self {
        Self {
            columns: columns.into_iter().map(Into::into).collect(),
        }
    }

    pub fn all(schema: &Schema) -> Self {
        Self::new(schema.fields().iter().map(|f| f.name().as_str()))
    }

    pub fn is_all(&self, schema: &Schema) -> bool {
        self.columns.len() == schema.fields().len()
            && self
                .columns
                .iter()
                .zip(schema.fields())
                .all(|(col, field)| col == field.name())
    }

    pub(crate) fn resolve_indices(&self, schema: &Schema) -> StorageResult<Vec<usize>> {
        self.columns
            .iter()
            .map(|name| {
                schema
                    .index_of(name)
                    .map_err(|_| StorageError::Plan(format!("unknown column {name}")))
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Row filter using SQL NULL semantics: comparisons with NULL and their `NOT` are not true.
#[derive(Debug, Clone)]
pub enum Predicate {
    Compare {
        column: String,
        op: CmpOp,
        value: Literal,
    },
    In {
        column: String,
        values: Vec<Literal>,
    },
    IsNull {
        column: String,
    },
    And(Vec<Predicate>),
    Or(Vec<Predicate>),
    Not(Box<Predicate>),
    True,
}

impl Predicate {
    pub fn compare(column: impl Into<String>, op: CmpOp, value: impl Into<Literal>) -> Self {
        Predicate::Compare {
            column: column.into(),
            op,
            value: value.into(),
        }
    }

    /// Coerces literals to their column types.
    ///
    /// Errors on unknown columns, lossy conversions, or `IS NULL` on a non-nullable column.
    pub fn coerce(&self, schema: &Schema) -> StorageResult<Predicate> {
        let all = |parts: &[Predicate]| -> StorageResult<Vec<Predicate>> {
            parts.iter().map(|p| p.coerce(schema)).collect()
        };
        Ok(match self {
            Predicate::Compare { column, op, value } => Predicate::Compare {
                column: column.clone(),
                op: *op,
                value: value.coerce_to(field(schema, column)?)?,
            },
            Predicate::In { column, values } => {
                let field = field(schema, column)?;
                Predicate::In {
                    column: column.clone(),
                    values: values
                        .iter()
                        .map(|v| v.coerce_to(field))
                        .collect::<StorageResult<_>>()?,
                }
            }
            Predicate::IsNull { column } => {
                if !field(schema, column)?.is_nullable() {
                    return Err(StorageError::Plan(format!(
                        "column {column} is not nullable"
                    )));
                }
                self.clone()
            }
            Predicate::And(parts) => Predicate::And(all(parts)?),
            Predicate::Or(parts) => Predicate::Or(all(parts)?),
            Predicate::Not(inner) => Predicate::Not(Box::new(inner.coerce(schema)?)),
            Predicate::True => Predicate::True,
        })
    }
}

impl fmt::Display for CmpOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CmpOp::Eq => "=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        })
    }
}

impl fmt::Display for Predicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Predicate::True => f.write_str("true"),
            Predicate::Compare { column, op, value } => write!(f, "{column} {op} {value}"),
            Predicate::In { column, values } => fmt_in(f, column, false, values),
            Predicate::IsNull { column } => write!(f, "{column} IS NULL"),
            Predicate::Not(inner) => match inner.as_ref() {
                Predicate::Compare {
                    column,
                    op: CmpOp::Eq,
                    value,
                } => write!(f, "{column} <> {value}"),
                Predicate::In { column, values } => fmt_in(f, column, true, values),
                Predicate::IsNull { column } => write!(f, "{column} IS NOT NULL"),
                other => write!(f, "NOT ({other})"),
            },
            Predicate::And(parts) if parts.is_empty() => f.write_str("true"),
            Predicate::And(parts) => {
                fmt_bool_chain(f, parts, " AND ", |p| matches!(p, Predicate::Or(_)))
            }
            Predicate::Or(parts) if parts.is_empty() => f.write_str("false"),
            Predicate::Or(parts) => fmt_bool_chain(f, parts, " OR ", |_| false),
        }
    }
}

fn fmt_in(
    f: &mut fmt::Formatter<'_>,
    column: &str,
    negated: bool,
    values: &[Literal],
) -> fmt::Result {
    let not = if negated { " NOT" } else { "" };
    write!(f, "{column}{not} IN (")?;
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        write!(f, "{value}")?;
    }
    f.write_str(")")
}

fn fmt_bool_chain(
    f: &mut fmt::Formatter<'_>,
    parts: &[Predicate],
    sep: &str,
    needs_parens: impl Fn(&Predicate) -> bool,
) -> fmt::Result {
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            f.write_str(sep)?;
        }
        if needs_parens(part) {
            write!(f, "({part})")?;
        } else {
            write!(f, "{part}")?;
        }
    }
    Ok(())
}

fn field<'a>(schema: &'a Schema, column: &str) -> StorageResult<&'a Field> {
    schema
        .field_with_name(column)
        .map_err(|_| StorageError::Plan(format!("unknown column {column}")))
}

pub(crate) struct ColumnStatView<'a> {
    pub bounds: Option<(&'a Literal, &'a Literal)>,
    pub null_count: u64,
}

pub(crate) fn can_match_stats<'a>(
    predicate: &Predicate,
    row_count: u64,
    lookup: &impl Fn(&str) -> Option<ColumnStatView<'a>>,
) -> bool {
    let check_bounds = |column: &str, check: &dyn Fn(&Literal, &Literal) -> bool| {
        lookup(column).is_none_or(|stat| {
            if stat.null_count >= row_count {
                return false;
            }
            stat.bounds.is_none_or(|(min, max)| check(min, max))
        })
    };

    match predicate {
        Predicate::Compare { column, op, value } => {
            check_bounds(column, &|min, max| may_hold(*op, min, max, value))
        }
        Predicate::In { column, values } => {
            if values.is_empty() {
                return false;
            }
            check_bounds(column, &|min, max| {
                values.iter().any(|v| may_hold(CmpOp::Eq, min, max, v))
            })
        }
        Predicate::IsNull { column } => lookup(column).is_none_or(|stat| stat.null_count > 0),
        Predicate::And(parts) => parts.iter().all(|p| can_match_stats(p, row_count, lookup)),
        Predicate::Or(parts) => parts.iter().any(|p| can_match_stats(p, row_count, lookup)),
        Predicate::Not(_) => true,
        Predicate::True => true,
    }
}

fn may_hold(op: CmpOp, min: &Literal, max: &Literal, value: &Literal) -> bool {
    let min_vs_value = min.compare(value);
    let max_vs_value = max.compare(value);
    match op {
        CmpOp::Lt => min_vs_value.is_none_or(Ordering::is_lt),
        CmpOp::Le => min_vs_value.is_none_or(Ordering::is_le),
        CmpOp::Gt => max_vs_value.is_none_or(Ordering::is_gt),
        CmpOp::Ge => max_vs_value.is_none_or(Ordering::is_ge),
        CmpOp::Eq => {
            min_vs_value.is_none_or(Ordering::is_le) && max_vs_value.is_none_or(Ordering::is_ge)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::sample_batch;

    fn schema() -> std::sync::Arc<Schema> {
        sample_batch().schema()
    }

    #[test]
    fn known_projection_column_is_valid() {
        assert_eq!(
            Projection::new(["name"])
                .resolve_indices(&schema())
                .unwrap(),
            vec![1]
        );
    }

    #[test]
    fn unknown_projection_column_is_error() {
        assert!(
            Projection::new(["missing"])
                .resolve_indices(&schema())
                .is_err()
        );
    }

    #[test]
    fn coerce_converts_comparison_literal() {
        let coerced = Predicate::compare("id", CmpOp::Eq, "5")
            .coerce(&schema())
            .unwrap();
        assert!(matches!(
            coerced,
            Predicate::Compare {
                op: CmpOp::Eq,
                value: Literal::Int64(5),
                ..
            }
        ));
    }

    #[test]
    fn coerce_converts_every_in_value() {
        let p = Predicate::In {
            column: "id".to_string(),
            values: vec!["1".into(), 2i64.into()],
        };
        let Predicate::In { values, .. } = p.coerce(&schema()).unwrap() else {
            panic!("expected IN");
        };
        assert!(matches!(values[..], [Literal::Int64(1), Literal::Int64(2)]));
    }

    #[test]
    fn coerce_rejects_type_mismatch() {
        let p = Predicate::compare("id", CmpOp::Eq, "two");
        assert!(p.coerce(&schema()).is_err());
    }

    #[test]
    fn coerce_rejects_missing_column() {
        let p = Predicate::compare("missing", CmpOp::Eq, 1i64);
        assert!(p.coerce(&schema()).is_err());
    }

    #[test]
    fn coerce_fails_if_any_part_fails() {
        let p = Predicate::And(vec![
            Predicate::compare("id", CmpOp::Eq, 1i64),
            Predicate::compare("missing", CmpOp::Eq, 1i64),
        ]);
        assert!(p.coerce(&schema()).is_err());
    }

    #[test]
    fn is_null_on_nullable_column_is_valid() {
        let p = Predicate::IsNull {
            column: "name".to_string(),
        };
        assert!(p.coerce(&schema()).is_ok());
    }

    #[test]
    fn is_null_on_non_nullable_column_is_error() {
        let p = Predicate::IsNull {
            column: "id".to_string(),
        };
        assert!(p.coerce(&schema()).is_err());
    }
}
