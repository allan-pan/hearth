//! Predicate pushdown: split `AND` conjuncts and move filters as close to `Scan` as valid.

use crate::error::EngineResult;
use crate::expr::{BinaryOp, Expr};
use crate::logical::LogicalPlan;
use crate::optimizer::Rule;

pub struct PredicatePushdown;

impl Rule for PredicatePushdown {
    fn name(&self) -> &'static str {
        "predicate_pushdown"
    }

    fn apply(&self, plan: LogicalPlan) -> EngineResult<LogicalPlan> {
        Ok(push_down(plan, Vec::new()))
    }
}

fn push_down(plan: LogicalPlan, pending: Vec<Expr>) -> LogicalPlan {
    match plan {
        LogicalPlan::Filter { input, predicate } => {
            let (infallible, fallible): (Vec<_>, Vec<_>) =
                pending.into_iter().partition(Expr::is_infallible);
            let mut next = Vec::new();
            split_conjuncts(predicate, &mut next);
            next.extend(infallible);
            wrap_filter(push_down(*input, next), fallible)
        }
        LogicalPlan::Sort { input, keys } => LogicalPlan::Sort {
            input: Box::new(push_down(*input, pending)),
            keys,
        },
        LogicalPlan::Project { input, exprs } => {
            let pushed = pending
                .into_iter()
                .map(|conjunct| substitute(conjunct, &exprs))
                .collect();
            LogicalPlan::Project {
                input: Box::new(push_down(*input, pushed)),
                exprs,
            }
        }
        LogicalPlan::Limit { .. }
        | LogicalPlan::Aggregate { .. }
        | LogicalPlan::Scan { .. }
        | LogicalPlan::AsofJoin(_) => wrap_filter(
            plan.map_children(|child| push_down(child, Vec::new())),
            pending,
        ),
    }
}

fn split_conjuncts(expr: Expr, out: &mut Vec<Expr>) {
    match expr {
        Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => {
            split_conjuncts(*left, out);
            split_conjuncts(*right, out);
        }
        _ => out.push(expr),
    }
}

fn wrap_filter(input: LogicalPlan, conjuncts: Vec<Expr>) -> LogicalPlan {
    match conjuncts.into_iter().reduce(|left, right| Expr::Binary {
        left: Box::new(left),
        op: BinaryOp::And,
        right: Box::new(right),
    }) {
        Some(predicate) => LogicalPlan::Filter {
            input: Box::new(input),
            predicate,
        },
        None => input,
    }
}

fn substitute(expr: Expr, project_exprs: &[(Expr, String)]) -> Expr {
    match expr {
        Expr::Column { index, .. } => project_exprs[index].0.clone(),
        other => other.map_children(|child| substitute(child, project_exprs)),
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field};

    use super::*;
    use crate::expr::{AggExpr, AggFunc, ScalarValue, SortKey};
    use crate::optimizer::Optimizer;
    use crate::optimizer::test_util::{bin, col, scan};

    fn scan_orders() -> LogicalPlan {
        scan(
            "orders",
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("price", DataType::Int64, false),
                Field::new("qty", DataType::Int64, false),
            ],
        )
    }

    fn optimize(plan: LogicalPlan) -> LogicalPlan {
        Optimizer::with_rules(vec![Box::new(PredicatePushdown)])
            .optimize(plan)
            .unwrap()
    }

    #[test]
    fn pushes_filter_through_project_with_renamed_and_computed_columns() {
        let project = LogicalPlan::Project {
            input: Box::new(scan_orders()),
            exprs: vec![
                (col(2, "qty"), "quantity".into()),
                (
                    bin(col(1, "price"), BinaryOp::Multiply, col(2, "qty")),
                    "total".into(),
                ),
            ],
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(project),
            predicate: bin(
                bin(
                    col(0, "quantity"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(5)),
                ),
                BinaryOp::And,
                bin(
                    col(1, "total"),
                    BinaryOp::GtEq,
                    Expr::Literal(ScalarValue::Int64(100)),
                ),
            ),
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            concat!(
                "Project: #2 qty AS quantity, #1 price * #2 qty AS total\n",
                "  Filter: #2 qty > 5 AND #1 price * #2 qty >= 100\n",
                "    Scan: orders\n",
            )
        );
    }

    #[test]
    fn pushes_filter_through_sort() {
        let sort = LogicalPlan::Sort {
            input: Box::new(scan_orders()),
            keys: vec![SortKey {
                expr: col(1, "price"),
                ascending: false,
                nulls_first: false,
            }],
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(sort),
            predicate: bin(
                col(2, "qty"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(10)),
            ),
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            concat!(
                "Sort: #1 price DESC NULLS LAST\n",
                "  Filter: #2 qty > 10\n",
                "    Scan: orders\n",
            )
        );
    }

    #[test]
    fn merges_adjacent_filters() {
        let inner = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                col(1, "price"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(10)),
            ),
        };
        let outer = LogicalPlan::Filter {
            input: Box::new(inner),
            predicate: bin(
                col(2, "qty"),
                BinaryOp::Lt,
                Expr::Literal(ScalarValue::Int64(5)),
            ),
        };
        let out = optimize(outer);
        assert_eq!(
            out.to_string(),
            concat!("Filter: #1 price > 10 AND #2 qty < 5\n", "  Scan: orders\n",)
        );
    }

    #[test]
    fn keeps_fallible_outer_conjuncts_above_inner_filter_while_merging_infallible_ones() {
        let inner = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                col(2, "qty"),
                BinaryOp::Lt,
                Expr::Literal(ScalarValue::Int64(10)),
            ),
        };
        let outer = LogicalPlan::Filter {
            input: Box::new(inner),
            predicate: bin(
                bin(
                    bin(col(1, "price"), BinaryOp::Multiply, col(2, "qty")),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(100)),
                ),
                BinaryOp::And,
                bin(
                    col(0, "id"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(0)),
                ),
            ),
        };
        let out = optimize(outer);
        assert_eq!(
            out.to_string(),
            concat!(
                "Filter: #1 price * #2 qty > 100\n",
                "  Filter: #2 qty < 10 AND #0 id > 0\n",
                "    Scan: orders\n",
            )
        );
    }

    #[test]
    fn keeps_fallible_projected_predicate_above_inner_filter() {
        let inner = LogicalPlan::Filter {
            input: Box::new(scan_orders()),
            predicate: bin(
                col(2, "qty"),
                BinaryOp::Lt,
                Expr::Literal(ScalarValue::Int64(10)),
            ),
        };
        let project = LogicalPlan::Project {
            input: Box::new(inner),
            exprs: vec![(
                bin(col(1, "price"), BinaryOp::Multiply, col(2, "qty")),
                "total".into(),
            )],
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(project),
            predicate: bin(
                col(0, "total"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(100)),
            ),
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            concat!(
                "Project: #1 price * #2 qty AS total\n",
                "  Filter: #1 price * #2 qty > 100\n",
                "    Filter: #2 qty < 10\n",
                "      Scan: orders\n",
            )
        );
    }

    #[test]
    fn does_not_split_or_and_pushes_through_sort_and_project() {
        let project = LogicalPlan::Project {
            input: Box::new(scan_orders()),
            exprs: vec![(col(1, "price"), "p".into()), (col(2, "qty"), "q".into())],
        };
        let sort = LogicalPlan::Sort {
            input: Box::new(project),
            keys: vec![SortKey {
                expr: col(0, "p"),
                ascending: true,
                nulls_first: false,
            }],
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(sort),
            predicate: bin(
                bin(
                    col(0, "p"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(10)),
                ),
                BinaryOp::Or,
                bin(
                    col(1, "q"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(5)),
                ),
            ),
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            concat!(
                "Sort: #0 p ASC NULLS LAST\n",
                "  Project: #1 price AS p, #2 qty AS q\n",
                "    Filter: #1 price > 10 OR #2 qty > 5\n",
                "      Scan: orders\n",
            )
        );
    }

    #[test]
    fn stops_at_limit_but_still_pushes_filters_below_limit() {
        let below_limit = LogicalPlan::Filter {
            input: Box::new(LogicalPlan::Project {
                input: Box::new(scan_orders()),
                exprs: vec![(col(1, "price"), "p".into())],
            }),
            predicate: bin(
                col(0, "p"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(1)),
            ),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(LogicalPlan::Limit {
                input: Box::new(below_limit),
                skip: 0,
                fetch: Some(10),
            }),
            predicate: bin(
                col(0, "p"),
                BinaryOp::Lt,
                Expr::Literal(ScalarValue::Int64(100)),
            ),
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            concat!(
                "Filter: #0 p < 100\n",
                "  Limit: skip 0, fetch 10\n",
                "    Project: #1 price AS p\n",
                "      Filter: #1 price > 1\n",
                "        Scan: orders\n",
            )
        );
    }

    #[test]
    fn stops_at_aggregate_but_still_pushes_filters_below_aggregate() {
        let below_agg = LogicalPlan::Filter {
            input: Box::new(LogicalPlan::Project {
                input: Box::new(scan_orders()),
                exprs: vec![(col(0, "id"), "id".into()), (col(2, "qty"), "qty".into())],
            }),
            predicate: bin(
                col(1, "qty"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(0)),
            ),
        };
        let agg = LogicalPlan::Aggregate {
            input: Box::new(below_agg),
            group_by: vec![col(0, "id")],
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(1, "qty"),
            }],
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(agg),
            predicate: bin(
                col(1, "SUM(#1 qty)"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(50)),
            ),
        };
        let out = optimize(plan);
        assert_eq!(
            out.to_string(),
            concat!(
                "Filter: #1 SUM(#1 qty) > 50\n",
                "  Aggregate: group by [#0 id], aggregates [SUM(#1 qty)]\n",
                "    Project: #0 id, #2 qty\n",
                "      Filter: #2 qty > 0\n",
                "        Scan: orders\n",
            )
        );
    }

    #[test]
    fn asof_join_is_a_barrier_that_still_pushes_predicates_inside_children() {
        use crate::logical::{AsofJoin, AsofJoinType, AsofMatchOp};

        let left = LogicalPlan::Filter {
            input: Box::new(LogicalPlan::Project {
                input: Box::new(scan_orders()),
                exprs: vec![(col(0, "id"), "id".into()), (col(2, "qty"), "qty".into())],
            }),
            predicate: bin(
                col(1, "qty"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(0)),
            ),
        };
        let right = LogicalPlan::Filter {
            input: Box::new(LogicalPlan::Project {
                input: Box::new(scan_orders()),
                exprs: vec![
                    (col(0, "id"), "id".into()),
                    (col(1, "price"), "price".into()),
                ],
            }),
            predicate: bin(
                col(1, "price"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(10)),
            ),
        };
        let join = LogicalPlan::AsofJoin(Box::new(AsofJoin {
            left,
            right,
            join_type: AsofJoinType::Left,
            eq_keys: Vec::new(),
            match_op: AsofMatchOp::GtEq,
            left_timestamp: col(0, "id"),
            right_timestamp: col(0, "id"),
        }));
        let plan = LogicalPlan::Filter {
            input: Box::new(join),
            predicate: bin(
                col(0, "id"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(5)),
            ),
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Filter: #0 id > 5\n",
                "  AsofJoin: LEFT, match (#0 id >= #0 id), on []\n",
                "    Project: #0 id, #2 qty\n",
                "      Filter: #2 qty > 0\n",
                "        Scan: orders\n",
                "    Project: #0 id, #1 price\n",
                "      Filter: #1 price > 10\n",
                "        Scan: orders\n",
            )
        );
    }
}
