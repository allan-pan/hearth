//! Constant folding and safe algebraic boolean simplifications.

use arrow::datatypes::Schema;

use crate::error::EngineResult;
use crate::exec::evaluate_constant;
use crate::expr::{AggExpr, BinaryOp, Expr, ScalarValue, SortKey};
use crate::logical::{LogicalPlan, join_filter_schema};
use crate::optimizer::Rule;

pub struct ConstantFolding;

impl Rule for ConstantFolding {
    fn name(&self) -> &'static str {
        "constant_folding"
    }

    fn apply(&self, plan: LogicalPlan) -> EngineResult<LogicalPlan> {
        Ok(fold_plan(plan))
    }
}

fn fold_plan(plan: LogicalPlan) -> LogicalPlan {
    match plan {
        LogicalPlan::Scan { .. } => plan,
        LogicalPlan::Project { input, exprs } => {
            let input = fold_plan(*input);
            let schema = input.schema();
            let exprs = exprs
                .into_iter()
                .map(|(expr, alias)| (fold_expr(expr, &schema, true), alias))
                .collect();
            LogicalPlan::Project {
                input: Box::new(input),
                exprs,
            }
        }
        LogicalPlan::Filter { input, predicate } => {
            let input = fold_plan(*input);
            let schema = input.schema();
            let predicate = fold_expr(predicate, &schema, false);
            if predicate == Expr::Literal(ScalarValue::Boolean(true)) {
                return input;
            }
            LogicalPlan::Filter {
                input: Box::new(input),
                predicate,
            }
        }
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggregates,
        } => {
            let input = fold_plan(*input);
            let schema = input.schema();
            let group_by = group_by
                .into_iter()
                .map(|expr| fold_expr(expr, &schema, true))
                .collect();
            let aggregates = aggregates
                .into_iter()
                .map(|agg| match agg {
                    AggExpr::CountAll => AggExpr::CountAll,
                    AggExpr::Call { func, expr } => AggExpr::Call {
                        func,
                        expr: fold_expr(expr, &schema, false),
                    },
                })
                .collect();
            LogicalPlan::Aggregate {
                input: Box::new(input),
                group_by,
                aggregates,
            }
        }
        LogicalPlan::Sort { input, keys } => {
            let input = fold_plan(*input);
            let schema = input.schema();
            let keys = keys
                .into_iter()
                .map(
                    |SortKey {
                         expr,
                         ascending,
                         nulls_first,
                     }| SortKey {
                        expr: fold_expr(expr, &schema, false),
                        ascending,
                        nulls_first,
                    },
                )
                .collect();
            LogicalPlan::Sort {
                input: Box::new(input),
                keys,
            }
        }
        LogicalPlan::Limit { input, skip, fetch } => LogicalPlan::Limit {
            input: Box::new(fold_plan(*input)),
            skip,
            fetch,
        },
        LogicalPlan::AsofJoin(mut join) => {
            join.left = fold_plan(join.left);
            join.right = fold_plan(join.right);
            let left_schema = join.left.schema();
            let right_schema = join.right.schema();
            join.eq_keys = fold_eq_keys(join.eq_keys, &left_schema, &right_schema);
            join.left_timestamp = fold_expr(join.left_timestamp, &left_schema, false);
            join.right_timestamp = fold_expr(join.right_timestamp, &right_schema, false);
            LogicalPlan::AsofJoin(join)
        }
        LogicalPlan::Join(mut join) => {
            join.left = fold_plan(join.left);
            join.right = fold_plan(join.right);
            let left_schema = join.left.schema();
            let right_schema = join.right.schema();
            join.eq_keys = fold_eq_keys(join.eq_keys, &left_schema, &right_schema);
            if let Some(filter) = join.filter {
                let filter_schema = join_filter_schema(&left_schema, &right_schema);
                let folded = fold_expr(filter, &filter_schema, false);
                join.filter =
                    (folded != Expr::Literal(ScalarValue::Boolean(true))).then_some(folded);
            }
            LogicalPlan::Join(join)
        }
    }
}

fn fold_eq_keys(
    eq_keys: Vec<(Expr, Expr)>,
    left_schema: &Schema,
    right_schema: &Schema,
) -> Vec<(Expr, Expr)> {
    eq_keys
        .into_iter()
        .map(|(l, r)| {
            (
                fold_expr(l, left_schema, false),
                fold_expr(r, right_schema, false),
            )
        })
        .collect()
}

fn fold_expr(expr: Expr, schema: &Schema, preserve_nullability: bool) -> Expr {
    if let Expr::Column { index, mut name } = expr {
        let expected = schema.field(index).name();
        if name != *expected {
            name = expected.clone();
        }
        return Expr::Column { index, name };
    }

    let expr = expr.map_children(|child| fold_expr(child, schema, preserve_nullability));

    if can_fold_now(&expr)
        && let Some(value) = evaluate_constant(&expr)
    {
        return Expr::Literal(value);
    }

    simplify(expr, schema, preserve_nullability)
}

fn simplify(expr: Expr, schema: &Schema, preserve_nullability: bool) -> Expr {
    let can_absorb = |x: &Expr| x.is_infallible() && (!preserve_nullability || !x.nullable(schema));
    match expr {
        Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => match (*left, *right) {
            (Expr::Literal(ScalarValue::Boolean(true)), x)
            | (x, Expr::Literal(ScalarValue::Boolean(true))) => x,
            (Expr::Literal(ScalarValue::Boolean(false)), x)
            | (x, Expr::Literal(ScalarValue::Boolean(false)))
                if can_absorb(&x) =>
            {
                Expr::Literal(ScalarValue::Boolean(false))
            }
            (left, right) => Expr::Binary {
                left: Box::new(left),
                op: BinaryOp::And,
                right: Box::new(right),
            },
        },
        Expr::Binary {
            left,
            op: BinaryOp::Or,
            right,
        } => match (*left, *right) {
            (Expr::Literal(ScalarValue::Boolean(false)), x)
            | (x, Expr::Literal(ScalarValue::Boolean(false))) => x,
            (Expr::Literal(ScalarValue::Boolean(true)), x)
            | (x, Expr::Literal(ScalarValue::Boolean(true)))
                if can_absorb(&x) =>
            {
                Expr::Literal(ScalarValue::Boolean(true))
            }
            (left, right) => Expr::Binary {
                left: Box::new(left),
                op: BinaryOp::Or,
                right: Box::new(right),
            },
        },
        Expr::Not(inner) => match *inner {
            Expr::Not(double_inner) => *double_inner,
            other => Expr::Not(Box::new(other)),
        },
        Expr::IsNull { expr, negated } if !expr.nullable(schema) && expr.is_infallible() => {
            Expr::Literal(ScalarValue::Boolean(negated))
        }
        other => other,
    }
}

fn can_fold_now(expr: &Expr) -> bool {
    !matches!(
        expr,
        Expr::Column { .. } | Expr::Literal(_) | Expr::Aggregate(_)
    ) && expr.all_children(|child| matches!(child, Expr::Literal(_)))
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field};

    use super::*;
    use crate::expr::AggFunc;
    use crate::optimizer::Optimizer;
    use crate::optimizer::test_util::{bin, col, scan};

    fn scan_orders() -> LogicalPlan {
        scan(
            "orders",
            vec![
                Field::new("qty", DataType::Int32, false),
                Field::new("discount", DataType::Decimal128(15, 2), false),
                Field::new("note", DataType::Utf8View, true),
                Field::new("flag", DataType::Boolean, true),
            ],
        )
    }

    fn dec(value: i128, precision: u8, scale: i8) -> Expr {
        Expr::Literal(ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        })
    }

    fn optimize(plan: LogicalPlan) -> LogicalPlan {
        Optimizer::with_rules(vec![Box::new(ConstantFolding)])
            .optimize(plan)
            .unwrap()
    }

    #[test]
    fn folds_decimal_and_integer_arithmetic_in_filter() {
        let plan = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                bin(
                    col(1, "discount"),
                    BinaryOp::GtEq,
                    bin(dec(6, 15, 2), BinaryOp::Subtract, dec(1, 15, 2)),
                ),
                BinaryOp::And,
                bin(
                    col(1, "discount"),
                    BinaryOp::LtEq,
                    bin(dec(6, 15, 2), BinaryOp::Add, dec(1, 15, 2)),
                ),
            ),
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            "Filter: #1 discount >= 0.05 AND #1 discount <= 0.07\n  Scan: orders\n"
        );
    }

    #[test]
    fn folds_nested_ops_cast_in_list_and_is_null() {
        let exprs = vec![
            (
                bin(
                    bin(
                        Expr::Literal(ScalarValue::Int64(2)),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int64(3)),
                    ),
                    BinaryOp::Multiply,
                    Expr::Literal(ScalarValue::Int64(4)),
                ),
                "arith".into(),
            ),
            (
                Expr::Cast {
                    expr: Box::new(Expr::Literal(ScalarValue::Int32(7))),
                    to: DataType::Int64,
                },
                "casted".into(),
            ),
            (
                Expr::InList {
                    expr: Box::new(Expr::Literal(ScalarValue::Int64(2))),
                    list: vec![
                        Expr::Literal(ScalarValue::Int64(1)),
                        Expr::Literal(ScalarValue::Int64(2)),
                    ],
                    negated: false,
                },
                "in_hit".into(),
            ),
            (
                Expr::IsNull {
                    expr: Box::new(col(0, "qty")),
                    negated: true,
                },
                "non_null".into(),
            ),
            (
                Expr::IsNull {
                    expr: Box::new(col(2, "note")),
                    negated: false,
                },
                "nullable_stays".into(),
            ),
        ];
        let plan = LogicalPlan::Project {
            input: Box::new(scan_orders()),
            exprs,
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            "Project: 20 AS arith, 7 AS casted, true AS in_hit, true AS non_null, #2 note IS NULL AS nullable_stays\n  Scan: orders\n"
        );
    }

    #[test]
    fn applies_boolean_identities_and_removes_true_filter() {
        let true_filter = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                Expr::Literal(ScalarValue::Int64(1)),
                BinaryOp::Eq,
                Expr::Literal(ScalarValue::Int64(1)),
            ),
        };
        assert_eq!(optimize(true_filter).to_string(), "Scan: orders\n");

        let identities = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                Expr::Not(Box::new(Expr::Not(Box::new(bin(
                    col(3, "flag"),
                    BinaryOp::Or,
                    Expr::Literal(ScalarValue::Boolean(false)),
                ))))),
                BinaryOp::And,
                Expr::Literal(ScalarValue::Boolean(true)),
            ),
        };
        assert_eq!(
            optimize(identities).to_string(),
            "Filter: #3 flag\n  Scan: orders\n"
        );
    }

    #[test]
    fn filter_short_circuit_respects_fallibility_and_project_nullability() {
        let infallible_false = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                bin(
                    col(0, "qty"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int32(0)),
                ),
                BinaryOp::And,
                Expr::Literal(ScalarValue::Boolean(false)),
            ),
        };
        assert_eq!(
            optimize(infallible_false).to_string(),
            "Filter: false\n  Scan: orders\n"
        );

        let fallible_false = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                bin(
                    bin(
                        col(0, "qty"),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int32(1)),
                    ),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int32(0)),
                ),
                BinaryOp::And,
                Expr::Literal(ScalarValue::Boolean(false)),
            ),
        };
        assert_eq!(
            optimize(fallible_false).to_string(),
            "Filter: #0 qty + 1 > 0 AND false\n  Scan: orders\n"
        );

        let nullable_project = LogicalPlan::Project {
            input: Box::new(scan_orders()),
            exprs: vec![
                (
                    bin(
                        col(3, "flag"),
                        BinaryOp::And,
                        Expr::Literal(ScalarValue::Boolean(false)),
                    ),
                    "nullable_out".into(),
                ),
                (
                    bin(
                        bin(
                            col(0, "qty"),
                            BinaryOp::Gt,
                            Expr::Literal(ScalarValue::Int32(0)),
                        ),
                        BinaryOp::And,
                        Expr::Literal(ScalarValue::Boolean(false)),
                    ),
                    "non_null_out".into(),
                ),
            ],
        };
        let out = optimize(nullable_project);
        assert!(out.schema().field(0).is_nullable());
        assert!(!out.schema().field(1).is_nullable());
        assert_eq!(
            out.to_string(),
            "Project: #3 flag AND false AS nullable_out, false AS non_null_out\n  Scan: orders\n"
        );
    }

    #[test]
    fn leaves_overflow_and_invalid_cast_unfolded() {
        let plan = LogicalPlan::Project {
            input: Box::new(scan_orders()),
            exprs: vec![
                (
                    bin(
                        Expr::Literal(ScalarValue::Int32(i32::MAX)),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int32(1)),
                    ),
                    "overflow".into(),
                ),
                (
                    Expr::Cast {
                        expr: Box::new(Expr::Literal(ScalarValue::Utf8("nope".into()))),
                        to: DataType::Int64,
                    },
                    "bad_cast".into(),
                ),
            ],
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            "Project: 2147483647 + 1 AS overflow, CAST('nope' AS Int64) AS bad_cast\n  Scan: orders\n"
        );
    }

    #[test]
    fn refreshes_project_column_name_above_folded_aggregate() {
        let agg = LogicalPlan::Aggregate {
            input: Box::new(scan_orders()),
            group_by: Vec::new(),
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: bin(
                    col(0, "qty"),
                    BinaryOp::Add,
                    bin(
                        Expr::Literal(ScalarValue::Int32(1)),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int32(2)),
                    ),
                ),
            }],
        };
        let plan = LogicalPlan::Project {
            input: Box::new(agg.clone()),
            exprs: vec![(col(0, "SUM(#0 qty + (1 + 2))"), "total".into())],
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            "Project: #0 SUM(#0 qty + 3) AS total\n  Aggregate: group by [], aggregates [SUM(#0 qty + 3)]\n    Scan: orders\n"
        );

        let stacked = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Filter {
                input: Box::new(agg),
                predicate: bin(
                    col(0, "SUM(#0 qty + (1 + 2))"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(0)),
                ),
            }),
            exprs: vec![(col(0, "SUM(#0 qty + (1 + 2))"), "total".into())],
        };
        let out = optimize(stacked);
        assert_eq!(
            out.to_string(),
            "Project: #0 SUM(#0 qty + 3) AS total\n  Filter: #0 SUM(#0 qty + 3) > 0\n    Aggregate: group by [], aggregates [SUM(#0 qty + 3)]\n      Scan: orders\n"
        );
    }

    #[test]
    fn folds_constants_in_asof_join_expressions_and_children() {
        use crate::logical::{AsofJoin, AsofJoinType, AsofMatchOp};

        let left = LogicalPlan::Filter {
            input: Box::new(scan(
                "trades",
                vec![
                    Field::new("ts", DataType::Int64, false),
                    Field::new("sym", DataType::Int64, false),
                ],
            )),
            predicate: bin(
                Expr::Literal(ScalarValue::Int64(1)),
                BinaryOp::Eq,
                Expr::Literal(ScalarValue::Int64(1)),
            ),
        };
        let right = LogicalPlan::Filter {
            input: Box::new(scan(
                "quotes",
                vec![
                    Field::new("bid", DataType::Int64, false),
                    Field::new("sym", DataType::Int64, false),
                    Field::new("ts", DataType::Int64, false),
                ],
            )),
            predicate: bin(
                col(0, "bid"),
                BinaryOp::Gt,
                bin(
                    Expr::Literal(ScalarValue::Int64(2)),
                    BinaryOp::Add,
                    Expr::Literal(ScalarValue::Int64(3)),
                ),
            ),
        };
        let plan = LogicalPlan::AsofJoin(Box::new(AsofJoin {
            left,
            right,
            join_type: AsofJoinType::Left,
            eq_keys: vec![(
                bin(
                    col(1, "sym"),
                    BinaryOp::Add,
                    bin(
                        Expr::Literal(ScalarValue::Int64(1)),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int64(2)),
                    ),
                ),
                bin(
                    col(1, "sym"),
                    BinaryOp::Add,
                    bin(
                        Expr::Literal(ScalarValue::Int64(4)),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int64(5)),
                    ),
                ),
            )],
            match_op: AsofMatchOp::GtEq,
            left_timestamp: bin(
                col(0, "ts"),
                BinaryOp::Add,
                bin(
                    Expr::Literal(ScalarValue::Int64(10)),
                    BinaryOp::Add,
                    Expr::Literal(ScalarValue::Int64(20)),
                ),
            ),
            right_timestamp: bin(
                col(2, "ts"),
                BinaryOp::Subtract,
                bin(
                    Expr::Literal(ScalarValue::Int64(6)),
                    BinaryOp::Subtract,
                    Expr::Literal(ScalarValue::Int64(1)),
                ),
            ),
        }));
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            concat!(
                "AsofJoin: LEFT, match (#0 ts + 30 >= #2 ts - 5), on [#1 sym + 3 = #1 sym + 9]\n",
                "  Scan: trades\n",
                "  Filter: #0 bid > 5\n",
                "    Scan: quotes\n",
            )
        );
    }

    #[test]
    fn folds_constants_in_join_keys_filter_and_children() {
        use crate::logical::{Join, JoinType};

        let left = LogicalPlan::Filter {
            input: Box::new(scan(
                "people",
                vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("age", DataType::Int64, false),
                ],
            )),
            predicate: bin(
                Expr::Literal(ScalarValue::Int64(1)),
                BinaryOp::Eq,
                Expr::Literal(ScalarValue::Int64(1)),
            ),
        };
        let right = LogicalPlan::Filter {
            input: Box::new(scan(
                "orders",
                vec![
                    Field::new("user_id", DataType::Int64, false),
                    Field::new("amount", DataType::Int64, false),
                ],
            )),
            predicate: bin(
                col(1, "amount"),
                BinaryOp::Gt,
                bin(
                    Expr::Literal(ScalarValue::Int64(2)),
                    BinaryOp::Add,
                    Expr::Literal(ScalarValue::Int64(3)),
                ),
            ),
        };

        let plan = LogicalPlan::Join(Box::new(Join {
            left,
            right,
            join_type: JoinType::Inner,
            eq_keys: vec![(
                bin(
                    col(0, "id"),
                    BinaryOp::Add,
                    bin(
                        Expr::Literal(ScalarValue::Int64(1)),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int64(2)),
                    ),
                ),
                bin(
                    col(0, "user_id"),
                    BinaryOp::Add,
                    bin(
                        Expr::Literal(ScalarValue::Int64(4)),
                        BinaryOp::Add,
                        Expr::Literal(ScalarValue::Int64(5)),
                    ),
                ),
            )],
            filter: Some(bin(
                col(1, "age"),
                BinaryOp::Lt,
                bin(
                    col(3, "amount"),
                    BinaryOp::Subtract,
                    bin(
                        Expr::Literal(ScalarValue::Int64(10)),
                        BinaryOp::Subtract,
                        Expr::Literal(ScalarValue::Int64(3)),
                    ),
                ),
            )),
        }));
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Join: INNER, on [#0 id + 3 = #0 user_id + 9], filter [#1 age < #3 amount - 7]\n",
                "  Scan: people\n",
                "  Filter: #1 amount > 5\n",
                "    Scan: orders\n",
            )
        );
    }

    #[test]
    fn join_filter_drops_folded_true_using_pre_null_padding_schema_and_keeps_false() {
        use crate::logical::{Join, JoinType};

        let make_join = |filter: Expr| {
            LogicalPlan::Join(Box::new(Join {
                left: scan("l", vec![Field::new("id", DataType::Int64, false)]),
                right: scan("r", vec![Field::new("id", DataType::Int64, false)]),
                join_type: JoinType::Left,
                eq_keys: vec![(col(0, "id"), col(0, "id"))],
                filter: Some(filter),
            }))
        };

        // In LEFT JOIN, `r.id` is non-nullable before null padding, so `r.id IS NOT NULL` folds to
        // true and drops the residual filter altogether.
        let true_filter = make_join(Expr::IsNull {
            expr: Box::new(col(1, "id")),
            negated: true,
        });
        assert_eq!(
            optimize(true_filter).to_string(),
            concat!(
                "Join: LEFT, on [#0 id = #0 id]\n",
                "  Scan: l\n",
                "  Scan: r\n",
            )
        );

        let false_filter = make_join(bin(
            Expr::Literal(ScalarValue::Int64(1)),
            BinaryOp::Eq,
            Expr::Literal(ScalarValue::Int64(2)),
        ));
        assert_eq!(
            optimize(false_filter).to_string(),
            concat!(
                "Join: LEFT, on [#0 id = #0 id], filter [false]\n",
                "  Scan: l\n",
                "  Scan: r\n",
            )
        );
    }
}
