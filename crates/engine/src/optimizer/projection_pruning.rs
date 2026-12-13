//! Projection pruning: narrow `Scan` columns to what the query actually references.

use std::collections::BTreeSet;

use arrow::datatypes::{DataType, Schema, SchemaRef};
use storage::table::Snapshot;

use crate::error::EngineResult;
use crate::expr::{AggExpr, Expr, SortKey};
use crate::logical::LogicalPlan;
use crate::optimizer::Rule;

pub struct ProjectionPruning;

impl Rule for ProjectionPruning {
    fn name(&self) -> &'static str {
        "projection_pruning"
    }

    fn apply(&self, plan: LogicalPlan) -> EngineResult<LogicalPlan> {
        Ok(prune(plan, None).0)
    }
}

enum OutputChange {
    None,
    Reindexed(Vec<usize>),
    Renamed(SchemaRef),
}

fn prune(plan: LogicalPlan, required: Option<BTreeSet<usize>>) -> (LogicalPlan, OutputChange) {
    match plan {
        LogicalPlan::Scan {
            table,
            snapshot,
            projection,
        } => prune_scan(table, snapshot, projection, required),
        plan @ (LogicalPlan::Project { .. }
        | LogicalPlan::Filter { .. }
        | LogicalPlan::Aggregate { .. }
        | LogicalPlan::Sort { .. }
        | LogicalPlan::Limit { .. }) => prune_unary(plan, required),
        plan @ LogicalPlan::AsofJoin(_) => (
            plan.map_children(|child| prune(child, None).0),
            OutputChange::None,
        ),
    }
}

fn prune_scan(
    table: String,
    snapshot: Snapshot,
    projection: Option<Vec<usize>>,
    required: Option<BTreeSet<usize>>,
) -> (LogicalPlan, OutputChange) {
    let Some(mut required) = required else {
        return (
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
            },
            OutputChange::None,
        );
    };

    let num_cols = projection
        .as_deref()
        .map_or(snapshot.schema.fields().len(), <[usize]>::len);
    if required.is_empty() && num_cols > 0 {
        required.insert(fallback_position(
            &snapshot.schema,
            projection.as_deref(),
            num_cols,
        ));
    }
    if required.len() == num_cols {
        return (
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
            },
            OutputChange::None,
        );
    }

    let kept: Vec<usize> = required.into_iter().collect();
    let new_cols: Vec<usize> = kept
        .iter()
        .map(|&pos| projection.as_deref().map_or(pos, |cols| cols[pos]))
        .collect();
    (
        LogicalPlan::Scan {
            table,
            snapshot,
            projection: Some(new_cols),
        },
        OutputChange::Reindexed(kept),
    )
}

fn prune_unary(
    plan: LogicalPlan,
    required: Option<BTreeSet<usize>>,
) -> (LogicalPlan, OutputChange) {
    let resets_schema = matches!(
        plan,
        LogicalPlan::Project { .. } | LogicalPlan::Aggregate { .. }
    );
    let mut child_required = if resets_schema {
        Some(BTreeSet::new())
    } else {
        required
    };

    if let Some(ref mut cols) = child_required {
        visit_unary_exprs(&plan, |expr| expr.collect_columns(cols));
    }

    let mut child_change = OutputChange::None;
    let plan = plan.map_children(|child| {
        let (pruned, change) = prune(child, child_required.take());
        child_change = change;
        pruned
    });

    let plan = match &child_change {
        OutputChange::None => plan,
        OutputChange::Reindexed(kept) => map_unary_exprs(plan, |expr| remap_expr(expr, kept)),
        OutputChange::Renamed(input_schema) => {
            map_unary_exprs(plan, |expr| refresh_names(expr, input_schema))
        }
    };

    let out_change = match (&plan, child_change) {
        (LogicalPlan::Project { .. }, _) | (LogicalPlan::Aggregate { .. }, OutputChange::None) => {
            OutputChange::None
        }
        (LogicalPlan::Aggregate { .. }, _) => OutputChange::Renamed(plan.schema()),
        (_, change) => change,
    };
    (plan, out_change)
}

fn visit_unary_exprs(plan: &LogicalPlan, mut f: impl FnMut(&Expr)) {
    match plan {
        LogicalPlan::Filter { predicate, .. } => f(predicate),
        LogicalPlan::Project { exprs, .. } => {
            for (expr, _) in exprs {
                f(expr);
            }
        }
        LogicalPlan::Aggregate {
            group_by,
            aggregates,
            ..
        } => {
            for expr in group_by {
                f(expr);
            }
            for agg in aggregates {
                if let AggExpr::Call { expr, .. } = agg {
                    f(expr);
                }
            }
        }
        LogicalPlan::Sort { keys, .. } => {
            for key in keys {
                f(&key.expr);
            }
        }
        LogicalPlan::Limit { .. } => {}
        LogicalPlan::Scan { .. } | LogicalPlan::AsofJoin(_) => {
            unreachable!("visit_unary_exprs only handles unary plans")
        }
    }
}

fn map_unary_exprs(plan: LogicalPlan, mut f: impl FnMut(Expr) -> Expr) -> LogicalPlan {
    match plan {
        LogicalPlan::Filter { input, predicate } => LogicalPlan::Filter {
            input,
            predicate: f(predicate),
        },
        LogicalPlan::Project { input, exprs } => LogicalPlan::Project {
            input,
            exprs: exprs
                .into_iter()
                .map(|(expr, alias)| (f(expr), alias))
                .collect(),
        },
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggregates,
        } => LogicalPlan::Aggregate {
            input,
            group_by: group_by.into_iter().map(&mut f).collect(),
            aggregates: aggregates
                .into_iter()
                .map(|agg| match agg {
                    AggExpr::CountAll => AggExpr::CountAll,
                    AggExpr::Call { func, expr } => AggExpr::Call {
                        func,
                        expr: f(expr),
                    },
                })
                .collect(),
        },
        LogicalPlan::Sort { input, keys } => LogicalPlan::Sort {
            input,
            keys: keys
                .into_iter()
                .map(|key| SortKey {
                    expr: f(key.expr),
                    ..key
                })
                .collect(),
        },
        LogicalPlan::Limit { .. } => plan,
        LogicalPlan::Scan { .. } | LogicalPlan::AsofJoin(_) => {
            unreachable!("map_unary_exprs only handles unary plans")
        }
    }
}

fn remap_expr(expr: Expr, kept: &[usize]) -> Expr {
    match expr {
        Expr::Column { index, name } => Expr::Column {
            index: kept
                .binary_search(&index)
                .expect("referenced column must be kept"),
            name,
        },
        other => other.map_children(|child| remap_expr(child, kept)),
    }
}

fn refresh_names(expr: Expr, input_schema: &Schema) -> Expr {
    match expr {
        Expr::Column { index, .. } => Expr::Column {
            index,
            name: input_schema.field(index).name().clone(),
        },
        other => other.map_children(|child| refresh_names(child, input_schema)),
    }
}

fn fallback_position(schema: &Schema, projection: Option<&[usize]>, num_cols: usize) -> usize {
    (0..num_cols)
        .filter_map(|pos| {
            let col = projection.map_or(pos, |cols| cols[pos]);
            fallback_width(schema.field(col).data_type()).map(|width| (width, pos))
        })
        .min_by_key(|&(width, pos)| (width, pos))
        .map_or(0, |(_, pos)| pos)
}

fn fallback_width(dt: &DataType) -> Option<usize> {
    match dt {
        DataType::Boolean => Some(0),
        other => other.primitive_width(),
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field};

    use super::*;
    use crate::expr::{AggExpr, AggFunc, BinaryOp, ScalarValue, SortKey};
    use crate::optimizer::Optimizer;
    use crate::optimizer::test_util::{bin, col, scan};

    fn scan_items() -> LogicalPlan {
        scan(
            "items",
            vec![
                Field::new("note", DataType::Utf8View, true),
                Field::new("id", DataType::Int64, false),
                Field::new("qty", DataType::Int32, false),
                Field::new("active", DataType::Boolean, false),
            ],
        )
    }

    fn optimize(plan: LogicalPlan) -> LogicalPlan {
        Optimizer::with_rules(vec![Box::new(ProjectionPruning)])
            .optimize(plan)
            .unwrap()
    }

    #[test]
    fn select_star_and_unprojected_roots_keep_projection_none() {
        let select_star = LogicalPlan::Project {
            input: Box::new(scan_items()),
            exprs: vec![
                (col(0, "note"), "note".into()),
                (col(1, "id"), "id".into()),
                (col(2, "qty"), "qty".into()),
                (col(3, "active"), "active".into()),
            ],
        };
        assert_eq!(
            optimize(select_star).to_string(),
            concat!(
                "Project: #0 note, #1 id, #2 qty, #3 active\n",
                "  Scan: items\n",
            )
        );

        let filter_root = LogicalPlan::Filter {
            input: Box::new(scan_items()),
            predicate: bin(
                col(2, "qty"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int32(1)),
            ),
        };
        assert_eq!(
            optimize(filter_root).to_string(),
            concat!("Filter: #2 qty > 1\n", "  Scan: items\n",)
        );

        let limit_root = LogicalPlan::Limit {
            input: Box::new(scan_items()),
            skip: 0,
            fetch: Some(5),
        };
        assert_eq!(
            optimize(limit_root).to_string(),
            concat!("Limit: skip 0, fetch 5\n", "  Scan: items\n",)
        );
    }

    #[test]
    fn prunes_unused_columns_and_remaps_filter_and_project() {
        let plan = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Filter {
                input: Box::new(scan_items()),
                predicate: bin(
                    col(2, "qty"),
                    BinaryOp::Gt,
                    Expr::Literal(ScalarValue::Int32(1)),
                ),
            }),
            exprs: vec![(col(1, "id"), "id".into())],
        };
        let pruned = optimize(plan);
        let expected = concat!(
            "Project: #0 id\n",
            "  Filter: #1 qty > 1\n",
            "    Scan: items [id, qty]\n",
        );
        assert_eq!(pruned.to_string(), expected);
        assert_eq!(optimize(pruned).to_string(), expected);
    }

    #[test]
    fn narrows_pre_projected_scan() {
        let LogicalPlan::Scan {
            table, snapshot, ..
        } = scan_items()
        else {
            unreachable!()
        };
        let pre_projected = LogicalPlan::Scan {
            table,
            snapshot,
            projection: Some(vec![1, 2, 3]),
        };
        let plan = LogicalPlan::Project {
            input: Box::new(pre_projected),
            exprs: vec![(col(1, "qty"), "qty".into())],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!("Project: #0 qty\n", "  Scan: items [qty]\n",)
        );
    }

    #[test]
    fn count_star_keeps_narrowest_fixed_width_fallback_column() {
        let plan = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Aggregate {
                input: Box::new(scan_items()),
                group_by: Vec::new(),
                aggregates: vec![AggExpr::CountAll],
            }),
            exprs: vec![(col(0, "COUNT(*)"), "cnt".into())],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Project: #0 COUNT(*) AS cnt\n",
                "  Aggregate: group by [], aggregates [COUNT(*)]\n",
                "    Scan: items [active]\n",
            )
        );
    }

    #[test]
    fn count_star_falls_back_to_first_column_when_all_variable_width() {
        let texts = scan(
            "texts",
            vec![
                Field::new("a", DataType::Utf8View, true),
                Field::new("b", DataType::Utf8View, true),
            ],
        );
        let plan = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Aggregate {
                input: Box::new(texts),
                group_by: Vec::new(),
                aggregates: vec![AggExpr::CountAll],
            }),
            exprs: vec![(col(0, "COUNT(*)"), "cnt".into())],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Project: #0 COUNT(*) AS cnt\n",
                "  Aggregate: group by [], aggregates [COUNT(*)]\n",
                "    Scan: texts [a]\n",
            )
        );
    }

    #[test]
    fn group_by_aggregate_and_order_by_prunes_and_refreshes_project_names() {
        let agg = LogicalPlan::Aggregate {
            input: Box::new(scan_items()),
            group_by: vec![col(3, "active")],
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(2, "qty"),
            }],
        };
        let having = LogicalPlan::Filter {
            input: Box::new(agg),
            predicate: bin(
                col(1, "SUM(#2 qty)"),
                BinaryOp::Gt,
                Expr::Literal(ScalarValue::Int64(0)),
            ),
        };
        let project = LogicalPlan::Project {
            input: Box::new(having),
            exprs: vec![
                (col(0, "active"), "active".into()),
                (col(1, "SUM(#2 qty)"), "total_qty".into()),
            ],
        };
        let plan = LogicalPlan::Sort {
            input: Box::new(project),
            keys: vec![SortKey {
                expr: col(1, "total_qty"),
                ascending: false,
                nulls_first: false,
            }],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Sort: #1 total_qty DESC NULLS LAST\n",
                "  Project: #0 active, #1 SUM(#0 qty) AS total_qty\n",
                "    Filter: #1 SUM(#0 qty) > 0\n",
                "      Aggregate: group by [#1 active], aggregates [SUM(#0 qty)]\n",
                "        Scan: items [qty, active]\n",
            )
        );
    }

    #[test]
    fn tpch_q6_prunes_16_column_lineitem_to_4_columns() {
        let lineitem = scan(
            "lineitem",
            vec![
                Field::new("l_orderkey", DataType::Int64, false),
                Field::new("l_partkey", DataType::Int64, false),
                Field::new("l_suppkey", DataType::Int64, false),
                Field::new("l_linenumber", DataType::Int32, false),
                Field::new("l_quantity", DataType::Decimal128(15, 2), false),
                Field::new("l_extendedprice", DataType::Decimal128(15, 2), false),
                Field::new("l_discount", DataType::Decimal128(15, 2), false),
                Field::new("l_tax", DataType::Decimal128(15, 2), false),
                Field::new("l_returnflag", DataType::Utf8View, false),
                Field::new("l_linestatus", DataType::Utf8View, false),
                Field::new("l_shipdate", DataType::Date32, false),
                Field::new("l_commitdate", DataType::Date32, false),
                Field::new("l_receiptdate", DataType::Date32, false),
                Field::new("l_shipinstruct", DataType::Utf8View, false),
                Field::new("l_shipmode", DataType::Utf8View, false),
                Field::new("l_comment", DataType::Utf8View, false),
            ],
        );
        let filter = LogicalPlan::Filter {
            input: Box::new(lineitem),
            predicate: bin(
                bin(
                    col(10, "l_shipdate"),
                    BinaryOp::GtEq,
                    Expr::Literal(ScalarValue::Date32(8766)),
                ),
                BinaryOp::And,
                bin(
                    col(4, "l_quantity"),
                    BinaryOp::Lt,
                    Expr::Literal(ScalarValue::Decimal128 {
                        value: 2400,
                        precision: 15,
                        scale: 2,
                    }),
                ),
            ),
        };
        let agg = LogicalPlan::Aggregate {
            input: Box::new(filter),
            group_by: Vec::new(),
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: bin(
                    col(5, "l_extendedprice"),
                    BinaryOp::Multiply,
                    col(6, "l_discount"),
                ),
            }],
        };
        let plan = LogicalPlan::Project {
            input: Box::new(agg),
            exprs: vec![(
                col(0, "SUM(#5 l_extendedprice * #6 l_discount)"),
                "revenue".into(),
            )],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Project: #0 SUM(#1 l_extendedprice * #2 l_discount) AS revenue\n",
                "  Aggregate: group by [], aggregates [SUM(#1 l_extendedprice * #2 l_discount)]\n",
                "    Filter: #3 l_shipdate >= date '1994-01-01' AND #0 l_quantity < 24.00\n",
                "      Scan: lineitem [l_quantity, l_extendedprice, l_discount, l_shipdate]\n",
            )
        );
    }

    #[test]
    fn asof_join_is_a_barrier_that_still_prunes_projects_inside_children() {
        use crate::logical::{AsofJoin, AsofJoinType, AsofMatchOp};

        let left = LogicalPlan::Project {
            input: Box::new(scan_items()),
            exprs: vec![(col(1, "id"), "id".into())],
        };
        let right = scan_items();
        let join = LogicalPlan::AsofJoin(Box::new(AsofJoin {
            left,
            right,
            join_type: AsofJoinType::Inner,
            eq_keys: Vec::new(),
            match_op: AsofMatchOp::GtEq,
            left_timestamp: col(0, "id"),
            right_timestamp: col(1, "id"),
        }));
        let plan = LogicalPlan::Project {
            input: Box::new(join),
            exprs: vec![(col(0, "id"), "id".into())],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Project: #0 id\n",
                "  AsofJoin: INNER, match (#0 id >= #1 id), on []\n",
                "    Project: #0 id\n",
                "      Scan: items [id]\n",
                "    Scan: items\n",
            )
        );
    }
}
