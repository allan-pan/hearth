//! Predicate pushdown: split `AND` conjuncts and move filters as close to `Scan` as valid.

use crate::error::EngineResult;
use crate::expr::{Expr, ReferencedSides};
use crate::logical::{Join, JoinType, LogicalPlan};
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
            predicate.split_conjuncts(&mut next);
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
        LogicalPlan::Join(join) => push_down_join(join, pending),
        LogicalPlan::Limit { .. }
        | LogicalPlan::Aggregate { .. }
        | LogicalPlan::Scan { .. }
        | LogicalPlan::AsofJoin(_) => wrap_filter(
            plan.map_children(|child| push_down(child, Vec::new())),
            pending,
        ),
    }
}

fn push_down_join(mut join: Box<Join>, pending: Vec<Expr>) -> LogicalPlan {
    let left_len = join.left.schema().fields().len();
    let mut left_pending = Vec::new();
    let mut right_pending = Vec::new();

    let mut route = |conjuncts: Vec<Expr>, push_left: bool, push_right: bool| {
        let mut kept = Vec::new();
        for conjunct in conjuncts {
            if !conjunct.is_infallible() {
                kept.push(conjunct);
                continue;
            }
            match conjunct.referenced_sides(left_len) {
                ReferencedSides::LeftOnly if push_left => left_pending.push(conjunct),
                ReferencedSides::RightOnly if push_right => {
                    right_pending.push(conjunct.shift_right_column_indices(left_len));
                }
                _ => kept.push(conjunct),
            }
        }
        kept
    };

    let mut on_conjuncts = Vec::new();
    if let Some(filter) = join.filter.take() {
        filter.split_conjuncts(&mut on_conjuncts);
    }
    let remaining_filter = route(
        on_conjuncts,
        matches!(join.join_type, JoinType::Inner | JoinType::Right),
        matches!(join.join_type, JoinType::Inner | JoinType::Left),
    );
    let stay_above = route(
        pending,
        matches!(join.join_type, JoinType::Inner | JoinType::Left),
        matches!(join.join_type, JoinType::Inner | JoinType::Right),
    );

    join.left = push_down(join.left, left_pending);
    join.right = push_down(join.right, right_pending);
    join.filter = Expr::conjunction(remaining_filter);
    wrap_filter(LogicalPlan::Join(join), stay_above)
}

fn wrap_filter(input: LogicalPlan, conjuncts: Vec<Expr>) -> LogicalPlan {
    match Expr::conjunction(conjuncts) {
        Some(predicate) => LogicalPlan::Filter {
            input: Box::new(input),
            predicate,
        },
        None => input,
    }
}

fn substitute(expr: Expr, project_exprs: &[(Expr, String)]) -> Expr {
    expr.map_columns(|index, _| project_exprs[index].0.clone())
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field};

    use super::*;
    use crate::expr::{AggExpr, AggFunc, BinaryOp, ScalarValue, SortKey};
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

    fn scan_pair() -> (LogicalPlan, LogicalPlan) {
        let left = scan(
            "l",
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("x", DataType::Int64, false),
            ],
        );
        let right = scan(
            "r",
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("y", DataType::Int64, false),
            ],
        );
        (left, right)
    }

    #[test]
    fn join_where_pushdown_respects_outer_join_null_rules() {
        let where_pred = || {
            Expr::conjunction([
                bin(
                    col(1, "x"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(1)),
                ),
                bin(
                    col(3, "y"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(2)),
                ),
                bin(col(1, "x"), BinaryOp::Lt, col(3, "y")),
                Expr::Literal(ScalarValue::Boolean(false)),
            ])
            .unwrap()
        };

        let make_plan = |join_type| {
            let (left, right) = scan_pair();
            LogicalPlan::Filter {
                input: Box::new(LogicalPlan::Join(Box::new(Join {
                    left,
                    right,
                    join_type,
                    eq_keys: vec![(col(0, "id"), col(0, "id"))],
                    filter: None,
                }))),
                predicate: where_pred(),
            }
        };

        assert_eq!(
            optimize(make_plan(JoinType::Inner)).to_string(),
            concat!(
                "Filter: #1 x < #3 y AND false\n",
                "  Join: INNER, on [#0 id = #0 id]\n",
                "    Filter: #1 x > 1\n",
                "      Scan: l\n",
                "    Filter: #1 y > 2\n",
                "      Scan: r\n",
            )
        );
        assert_eq!(
            optimize(make_plan(JoinType::Left)).to_string(),
            concat!(
                "Filter: #3 y > 2 AND #1 x < #3 y AND false\n",
                "  Join: LEFT, on [#0 id = #0 id]\n",
                "    Filter: #1 x > 1\n",
                "      Scan: l\n",
                "    Scan: r\n",
            )
        );
        assert_eq!(
            optimize(make_plan(JoinType::Right)).to_string(),
            concat!(
                "Filter: #1 x > 1 AND #1 x < #3 y AND false\n",
                "  Join: RIGHT, on [#0 id = #0 id]\n",
                "    Scan: l\n",
                "    Filter: #1 y > 2\n",
                "      Scan: r\n",
            )
        );
        assert_eq!(
            optimize(make_plan(JoinType::Full)).to_string(),
            concat!(
                "Filter: #1 x > 1 AND #3 y > 2 AND #1 x < #3 y AND false\n",
                "  Join: FULL, on [#0 id = #0 id]\n",
                "    Scan: l\n",
                "    Scan: r\n",
            )
        );
    }

    #[test]
    fn join_residual_on_pushdown_respects_outer_join_semantics() {
        let on_filter = || {
            Expr::conjunction([
                bin(
                    col(1, "x"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(1)),
                ),
                bin(
                    col(3, "y"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(2)),
                ),
                bin(col(1, "x"), BinaryOp::Lt, col(3, "y")),
                Expr::Literal(ScalarValue::Boolean(false)),
            ])
        };

        let make_plan = |join_type| {
            let (left, right) = scan_pair();
            LogicalPlan::Join(Box::new(Join {
                left,
                right,
                join_type,
                eq_keys: vec![(col(0, "id"), col(0, "id"))],
                filter: on_filter(),
            }))
        };

        assert_eq!(
            optimize(make_plan(JoinType::Inner)).to_string(),
            concat!(
                "Join: INNER, on [#0 id = #0 id], filter [#1 x < #3 y AND false]\n",
                "  Filter: #1 x > 1\n",
                "    Scan: l\n",
                "  Filter: #1 y > 2\n",
                "    Scan: r\n",
            )
        );
        assert_eq!(
            optimize(make_plan(JoinType::Left)).to_string(),
            concat!(
                "Join: LEFT, on [#0 id = #0 id], filter [#1 x > 1 AND #1 x < #3 y AND false]\n",
                "  Scan: l\n",
                "  Filter: #1 y > 2\n",
                "    Scan: r\n",
            )
        );
        assert_eq!(
            optimize(make_plan(JoinType::Right)).to_string(),
            concat!(
                "Join: RIGHT, on [#0 id = #0 id], filter [#3 y > 2 AND #1 x < #3 y AND false]\n",
                "  Filter: #1 x > 1\n",
                "    Scan: l\n",
                "  Scan: r\n",
            )
        );
        assert_eq!(
            optimize(make_plan(JoinType::Full)).to_string(),
            concat!(
                "Join: FULL, on [#0 id = #0 id], filter [#1 x > 1 AND #3 y > 2 AND #1 x < #3 y AND false]\n",
                "  Scan: l\n",
                "  Scan: r\n",
            )
        );
    }

    #[test]
    fn join_does_not_push_fallible_where_or_on_predicates() {
        let (left, right) = scan_pair();
        let fallible_left = bin(
            bin(
                col(1, "x"),
                BinaryOp::Add,
                Expr::Literal(ScalarValue::Int64(1)),
            ),
            BinaryOp::Gt,
            Expr::Literal(ScalarValue::Int64(0)),
        );
        let fallible_right = bin(
            bin(
                col(3, "y"),
                BinaryOp::Multiply,
                Expr::Literal(ScalarValue::Int64(2)),
            ),
            BinaryOp::Gt,
            Expr::Literal(ScalarValue::Int64(0)),
        );
        let join = LogicalPlan::Join(Box::new(Join {
            left,
            right,
            join_type: JoinType::Inner,
            eq_keys: vec![(col(0, "id"), col(0, "id"))],
            filter: Some(fallible_right),
        }));
        let plan = LogicalPlan::Filter {
            input: Box::new(join),
            predicate: fallible_left,
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Filter: #1 x + 1 > 0\n",
                "  Join: INNER, on [#0 id = #0 id], filter [#3 y * 2 > 0]\n",
                "    Scan: l\n",
                "    Scan: r\n",
            )
        );
    }

    #[test]
    fn pushes_where_predicates_through_chained_three_way_join() {
        let a = scan(
            "a",
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("av", DataType::Int64, false),
            ],
        );
        let b = scan(
            "b",
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("cid", DataType::Int64, false),
                Field::new("bv", DataType::Int64, false),
            ],
        );
        let c = scan(
            "c",
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("cv", DataType::Int64, false),
            ],
        );
        let ab = LogicalPlan::Join(Box::new(Join {
            left: a,
            right: b,
            join_type: JoinType::Inner,
            eq_keys: vec![(col(0, "id"), col(0, "id"))],
            filter: None,
        }));
        let abc = LogicalPlan::Join(Box::new(Join {
            left: ab,
            right: c,
            join_type: JoinType::Inner,
            eq_keys: vec![(col(3, "cid"), col(0, "id"))],
            filter: None,
        }));
        let plan = LogicalPlan::Filter {
            input: Box::new(abc),
            predicate: Expr::conjunction([
                bin(
                    col(1, "av"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(1)),
                ),
                bin(
                    col(4, "bv"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(2)),
                ),
                bin(
                    col(6, "cv"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(3)),
                ),
                bin(col(1, "av"), BinaryOp::Lt, col(4, "bv")),
            ])
            .unwrap(),
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Join: INNER, on [#3 cid = #0 id]\n",
                "  Filter: #1 av < #4 bv\n",
                "    Join: INNER, on [#0 id = #0 id]\n",
                "      Filter: #1 av > 1\n",
                "        Scan: a\n",
                "      Filter: #2 bv > 2\n",
                "        Scan: b\n",
                "  Filter: #1 cv > 3\n",
                "    Scan: c\n",
            )
        );
    }

    #[test]
    fn left_join_simultaneously_pushes_where_to_left_and_on_to_right() {
        let (left, right) = scan_pair();
        let join = LogicalPlan::Join(Box::new(Join {
            left,
            right,
            join_type: JoinType::Left,
            eq_keys: vec![(col(0, "id"), col(0, "id"))],
            filter: Expr::conjunction([
                bin(
                    col(1, "x"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(10)),
                ),
                bin(
                    col(3, "y"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int64(20)),
                ),
            ]),
        }));
        let plan = LogicalPlan::Filter {
            input: Box::new(join),
            predicate: Expr::conjunction([
                bin(
                    col(1, "x"),
                    BinaryOp::Lt,
                    Expr::Literal(ScalarValue::Int64(100)),
                ),
                Expr::IsNull {
                    expr: Box::new(col(3, "y")),
                    negated: false,
                },
            ])
            .unwrap(),
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Filter: #3 y IS NULL\n",
                "  Join: LEFT, on [#0 id = #0 id], filter [#1 x > 10]\n",
                "    Filter: #1 x < 100\n",
                "      Scan: l\n",
                "    Filter: #1 y > 20\n",
                "      Scan: r\n",
            )
        );
    }
}
