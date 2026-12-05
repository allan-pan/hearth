//! Lowering engine filter expressions into storage scan [`Predicate`]s.

use arrow::datatypes::Schema;
use storage::scan::{CmpOp, Predicate};
use storage::value::Literal;

use crate::expr::{BinaryOp, Expr, ScalarValue};

pub(super) fn pushdown_predicate(predicate: &Expr, scan_schema: &Schema) -> Predicate {
    let mut conjuncts = Vec::new();
    split_and(predicate, &mut conjuncts);
    let mut parts: Vec<Predicate> = conjuncts
        .into_iter()
        .filter_map(|conjunct| expr_to_predicate(conjunct, scan_schema))
        .filter_map(|candidate| candidate.coerce(scan_schema).ok())
        .collect();
    match parts.len() {
        0 => Predicate::True,
        1 => parts.pop().unwrap(),
        _ => Predicate::And(parts),
    }
}

fn split_and<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    match expr {
        Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => {
            split_and(left, out);
            split_and(right, out);
        }
        other => out.push(other),
    }
}

fn expr_to_predicate(expr: &Expr, schema: &Schema) -> Option<Predicate> {
    match expr {
        Expr::Binary { left, op, right } => match op {
            BinaryOp::And => {
                let mut parts = Vec::new();
                collect_binary(expr, BinaryOp::And, schema, &mut parts)?;
                Some(Predicate::And(parts))
            }
            BinaryOp::Or => {
                let mut parts = Vec::new();
                collect_binary(expr, BinaryOp::Or, schema, &mut parts)?;
                Some(Predicate::Or(parts))
            }
            BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::Lt
            | BinaryOp::LtEq
            | BinaryOp::Gt
            | BinaryOp::GtEq => {
                let (index, cmp_op, val) = match (left.as_ref(), right.as_ref()) {
                    (Expr::Column { index, .. }, Expr::Literal(val)) => (*index, *op, val),
                    (Expr::Literal(val), Expr::Column { index, .. }) => {
                        (*index, flip_cmp(*op), val)
                    }
                    _ => return None,
                };
                let column = schema.field(index).name().clone();
                let value = scalar_to_literal(val)?;
                Some(compare_predicate(column, cmp_op, value))
            }
            BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply => None,
        },
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let Expr::Column { index, .. } = expr.as_ref() else {
                return None;
            };
            let values = list
                .iter()
                .map(|item| match item {
                    Expr::Literal(v) => scalar_to_literal(v),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            let pred = Predicate::In {
                column: schema.field(*index).name().clone(),
                values,
            };
            Some(maybe_not(pred, *negated))
        }
        Expr::IsNull { expr, negated } => {
            let Expr::Column { index, .. } = expr.as_ref() else {
                return None;
            };
            let pred = Predicate::IsNull {
                column: schema.field(*index).name().clone(),
            };
            Some(maybe_not(pred, *negated))
        }
        Expr::Not(inner) => Some(Predicate::Not(Box::new(expr_to_predicate(inner, schema)?))),
        Expr::Column { .. }
        | Expr::Literal(_)
        | Expr::Cast { .. }
        | Expr::Aggregate(_)
        | Expr::AddInterval { .. }
        | Expr::TimeBucket { .. } => None,
    }
}

fn collect_binary(
    expr: &Expr,
    target: BinaryOp,
    schema: &Schema,
    out: &mut Vec<Predicate>,
) -> Option<()> {
    match expr {
        Expr::Binary { left, op, right } if *op == target => {
            collect_binary(left, target, schema, out)?;
            collect_binary(right, target, schema, out)
        }
        other => {
            out.push(expr_to_predicate(other, schema)?);
            Some(())
        }
    }
}

fn maybe_not(pred: Predicate, negated: bool) -> Predicate {
    if negated {
        Predicate::Not(Box::new(pred))
    } else {
        pred
    }
}

fn flip_cmp(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Lt => BinaryOp::Gt,
        BinaryOp::LtEq => BinaryOp::GtEq,
        BinaryOp::Gt => BinaryOp::Lt,
        BinaryOp::GtEq => BinaryOp::LtEq,
        other => other,
    }
}

fn compare_predicate(column: String, op: BinaryOp, value: Literal) -> Predicate {
    let cmp = match op {
        BinaryOp::NotEq => {
            return Predicate::Not(Box::new(Predicate::Compare {
                column,
                op: CmpOp::Eq,
                value,
            }));
        }
        BinaryOp::Eq => CmpOp::Eq,
        BinaryOp::Lt => CmpOp::Lt,
        BinaryOp::LtEq => CmpOp::Le,
        BinaryOp::Gt => CmpOp::Gt,
        BinaryOp::GtEq => CmpOp::Ge,
        _ => unreachable!("non-comparison op passed to compare_predicate"),
    };
    Predicate::Compare {
        column,
        op: cmp,
        value,
    }
}

fn scalar_to_literal(value: &ScalarValue) -> Option<Literal> {
    match value {
        ScalarValue::Int32(v) => Some(Literal::Int32(*v)),
        ScalarValue::Int64(v) => Some(Literal::Int64(*v)),
        ScalarValue::Utf8(s) => Some(Literal::Utf8(s.clone())),
        ScalarValue::Date32(d) => Some(Literal::Date32(*d)),
        ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        } => Some(Literal::Decimal128 {
            value: *value,
            precision: *precision,
            scale: *scale,
        }),
        ScalarValue::TimestampNanos(nano) => Some(Literal::TimestampNanos(*nano)),
        ScalarValue::Boolean(_) | ScalarValue::Float64(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use sqlparser::dialect::GenericDialect;
    use sqlparser::parser::Parser;
    use storage::runtime::StorageRuntime;
    use storage::table::Snapshot;

    use crate::catalog::MemoryCatalog;
    use crate::expr::{BinaryOp, Expr, ScalarValue};
    use crate::logical::LogicalPlan;
    use crate::physical::{PhysicalPlan, plan};
    use crate::sql;

    fn plan_people(query: &str) -> PhysicalPlan {
        let mut catalog = MemoryCatalog::new();
        catalog.register(
            "people",
            Snapshot {
                version: 0,
                files: Vec::new(),
                schema: Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("name", DataType::Utf8View, true),
                ])),
            },
        );
        let statements = Parser::parse_sql(&GenericDialect {}, query).unwrap();
        let logical = sql::bind(statements, &catalog).unwrap();
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        plan(&logical, runtime).unwrap()
    }

    #[test]
    fn predicate_pushdown_after_projection_pruning_uses_projected_schema() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let snapshot = Snapshot {
            version: 0,
            files: Vec::new(),
            schema: Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8View, true),
            ])),
        };
        let scan = LogicalPlan::Scan {
            table: "people".into(),
            snapshot,
            projection: Some(vec![1]),
        };
        let logical = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: Expr::Binary {
                left: Box::new(Expr::Column {
                    index: 0,
                    name: "name".into(),
                }),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(ScalarValue::Utf8("alice".into()))),
            },
        };
        let physical = plan(&logical, runtime).unwrap();
        assert_eq!(
            physical.to_string(),
            "P1: Scan(people, cols=[name], filter=[name = 'alice']) → Filter: #0 name = 'alice' → CollectSink"
        );
    }

    #[test]
    fn predicate_pushdown_handles_compare_flipped_not_eq_in_is_null_and_partial_and() {
        let physical = plan_people(
            "SELECT id FROM people \
             WHERE 10 < id \
               AND id <> 20 \
               AND id IN (11, 12) \
               AND name IS NOT NULL \
               AND id IS NULL \
               AND id + 1 > 5",
        );
        assert_eq!(
            physical.to_string(),
            concat!(
                "P1: Scan(people, filter=[id > 10 AND id <> 20 AND id IN (11, 12) AND name IS NOT NULL]) ",
                "→ Filter: 10 < #0 id AND #0 id <> 20 AND #0 id IN (11, 12) AND #1 name IS NOT NULL AND #0 id IS NULL AND #0 id + 1 > 5 ",
                "→ Project: #0 id → CollectSink",
            )
        );
    }

    #[test]
    fn predicate_pushdown_handles_nested_and_or_not_and_skips_unsupported_types() {
        let nested_or =
            plan_people("SELECT id FROM people WHERE (id = 1 AND name = 'a') OR id = 2");
        assert_eq!(
            nested_or.to_string(),
            "P1: Scan(people, filter=[id = 1 AND name = 'a' OR id = 2]) → Filter: #0 id = 1 AND #1 name = 'a' OR #0 id = 2 → Project: #0 id → CollectSink"
        );

        let nested_not = plan_people("SELECT id FROM people WHERE NOT (id = 1 AND name = 'a')");
        assert_eq!(
            nested_not.to_string(),
            "P1: Scan(people, filter=[NOT (id = 1 AND name = 'a')]) → Filter: NOT (#0 id = 1 AND #1 name = 'a') → Project: #0 id → CollectSink"
        );

        let partial_or_skipped = plan_people("SELECT id FROM people WHERE id = 1 OR id + 1 > 5");
        assert_eq!(
            partial_or_skipped.to_string(),
            "P1: Scan(people) → Filter: #0 id = 1 OR #0 id + 1 > 5 → Project: #0 id → CollectSink"
        );

        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let mut cat = MemoryCatalog::new();
        cat.register(
            "metrics",
            Snapshot {
                version: 0,
                files: Vec::new(),
                schema: Arc::new(Schema::new(vec![
                    Field::new("flag", DataType::Boolean, false),
                    Field::new("score", DataType::Float64, false),
                ])),
            },
        );
        let statements = Parser::parse_sql(
            &GenericDialect {},
            "SELECT flag FROM metrics WHERE flag = true AND score > 1.5",
        )
        .unwrap();
        let logical = sql::bind(statements, &cat).unwrap();
        let unsupported = plan(&logical, runtime).unwrap();
        assert_eq!(
            unsupported.to_string(),
            "P1: Scan(metrics) → Filter: #0 flag = true AND #1 score > CAST(1.5 AS Float64) → Project: #0 flag → CollectSink"
        );
    }

    #[test]
    fn timestamp_predicate_pushes_down_to_scan() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let mut cat = MemoryCatalog::new();
        cat.register(
            "ticks",
            Snapshot {
                version: 0,
                files: Vec::new(),
                schema: Arc::new(Schema::new(vec![Field::new(
                    "ts",
                    crate::types::TIMESTAMP_NANOS,
                    false,
                )])),
            },
        );
        let statements = Parser::parse_sql(
            &GenericDialect {},
            "SELECT ts FROM ticks WHERE ts >= '2026-01-01 09:30:00'",
        )
        .unwrap();
        let logical = sql::bind(statements, &cat).unwrap();
        let physical = plan(&logical, runtime).unwrap();
        assert_eq!(
            physical.to_string(),
            "P1: Scan(ticks, filter=[ts >= timestamp '2026-01-01 09:30:00.000000000']) → Filter: #0 ts >= timestamp '2026-01-01 09:30:00.000000000' → Project: #0 ts → CollectSink"
        );
    }
}
