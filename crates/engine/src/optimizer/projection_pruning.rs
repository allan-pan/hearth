//! Projection pruning: narrow `Scan` columns to what the query actually references.

use std::collections::BTreeSet;

use arrow::datatypes::{DataType, Schema, SchemaRef};
use storage::table::Snapshot;

use crate::error::EngineResult;
use crate::expr::{AggExpr, Expr, SortKey};
use crate::logical::{Join, LogicalPlan, join_schema};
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

#[derive(Default)]
struct OutputChange {
    kept: Option<Vec<usize>>,
    renamed_schema: Option<SchemaRef>,
}

impl OutputChange {
    fn is_none(&self) -> bool {
        self.kept.is_none() && self.renamed_schema.is_none()
    }

    fn reindexed(kept: Vec<usize>) -> Self {
        Self {
            kept: Some(kept),
            renamed_schema: None,
        }
    }

    fn renamed(schema: SchemaRef) -> Self {
        Self {
            kept: None,
            renamed_schema: Some(schema),
        }
    }

    fn concat(
        self,
        old_left_len: usize,
        right: Self,
        old_right_len: usize,
        build_schema: impl FnOnce(Option<SchemaRef>, Option<SchemaRef>) -> SchemaRef,
    ) -> Self {
        let kept = match (self.kept, right.kept) {
            (None, None) => None,
            (left_kept, right_kept) => {
                let mut combined = left_kept.unwrap_or_else(|| (0..old_left_len).collect());
                match right_kept {
                    Some(right_kept) => {
                        combined.extend(right_kept.into_iter().map(|i| i + old_left_len));
                    }
                    None => combined.extend(old_left_len..(old_left_len + old_right_len)),
                }
                debug_assert!(combined.windows(2).all(|w| w[0] < w[1]));
                Some(combined)
            }
        };
        let renamed_schema = (self.renamed_schema.is_some() || right.renamed_schema.is_some())
            .then(|| build_schema(self.renamed_schema, right.renamed_schema));
        Self {
            kept,
            renamed_schema,
        }
    }

    fn apply(&self, expr: Expr) -> Expr {
        if self.is_none() {
            return expr;
        }
        expr.map_columns(|index, name| {
            let index = match &self.kept {
                Some(kept) => kept
                    .binary_search(&index)
                    .expect("referenced column must be kept"),
                None => index,
            };
            let name = match &self.renamed_schema {
                Some(schema) => schema.field(index).name().clone(),
                None => name,
            };
            Expr::Column { index, name }
        })
    }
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
        LogicalPlan::Join(join) => prune_join(join, required),
        plan @ LogicalPlan::AsofJoin(_) => (
            plan.map_children(|child| prune(child, None).0),
            OutputChange::default(),
        ),
    }
}

fn prune_join(
    mut join: Box<Join>,
    required: Option<BTreeSet<usize>>,
) -> (LogicalPlan, OutputChange) {
    let old_left_len = join.left.schema().fields().len();
    let old_right_len = join.right.schema().fields().len();

    let (left_req, right_req) = match required {
        None => (None, None),
        Some(req) => {
            let mut left_req = BTreeSet::new();
            let mut right_req = BTreeSet::new();
            let mut require_combined = |index: usize| {
                if index < old_left_len {
                    left_req.insert(index);
                } else {
                    right_req.insert(index - old_left_len);
                }
            };
            for index in req {
                require_combined(index);
            }
            if let Some(filter) = &join.filter {
                filter.visit_columns(&mut require_combined);
            }
            for (left_expr, right_expr) in &join.eq_keys {
                left_expr.visit_columns(|i| {
                    left_req.insert(i);
                });
                right_expr.visit_columns(|i| {
                    right_req.insert(i);
                });
            }
            (Some(left_req), Some(right_req))
        }
    };

    let (new_left, left_change) = prune(join.left, left_req);
    let (new_right, right_change) = prune(join.right, right_req);
    join.left = new_left;
    join.right = new_right;

    if !left_change.is_none() || !right_change.is_none() {
        join.eq_keys = join
            .eq_keys
            .into_iter()
            .map(|(l, r)| (left_change.apply(l), right_change.apply(r)))
            .collect();
    }

    let out_change = left_change.concat(
        old_left_len,
        right_change,
        old_right_len,
        |left_renamed, right_renamed| {
            let left_schema = left_renamed.unwrap_or_else(|| join.left.schema());
            let right_schema = right_renamed.unwrap_or_else(|| join.right.schema());
            join_schema(&left_schema, &right_schema, join.join_type)
        },
    );
    join.filter = join.filter.map(|filter| out_change.apply(filter));
    (LogicalPlan::Join(join), out_change)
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
            OutputChange::default(),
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
            OutputChange::default(),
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
        OutputChange::reindexed(kept),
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
        visit_unary_exprs(&plan, |expr| {
            expr.visit_columns(|i| {
                cols.insert(i);
            });
        });
    }

    let mut child_change = OutputChange::default();
    let plan = plan.map_children(|child| {
        let (pruned, change) = prune(child, child_required.take());
        child_change = change;
        pruned
    });

    let plan = if child_change.is_none() {
        plan
    } else {
        map_unary_exprs(plan, |expr| child_change.apply(expr))
    };

    let out_change = match (&plan, child_change) {
        (LogicalPlan::Project { .. }, _) => OutputChange::default(),
        (LogicalPlan::Aggregate { .. }, change) if change.is_none() => OutputChange::default(),
        (LogicalPlan::Aggregate { .. }, _) => OutputChange::renamed(plan.schema()),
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
        LogicalPlan::Scan { .. } | LogicalPlan::AsofJoin(_) | LogicalPlan::Join(_) => {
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
        LogicalPlan::Scan { .. } | LogicalPlan::AsofJoin(_) | LogicalPlan::Join(_) => {
            unreachable!("map_unary_exprs only handles unary plans")
        }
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

    #[test]
    fn prunes_and_remaps_single_join_keys_filter_and_parent_project() {
        use crate::logical::JoinType;

        let left = scan(
            "people",
            vec![
                Field::new("unused_l", DataType::Utf8View, true),
                Field::new("id", DataType::Int64, false),
                Field::new("age", DataType::Int32, false),
                Field::new("name", DataType::Utf8View, true),
            ],
        );
        let right = scan(
            "orders",
            vec![
                Field::new("unused_r", DataType::Utf8View, true),
                Field::new("user_id", DataType::Int64, false),
                Field::new("amount", DataType::Int64, false),
                Field::new("note", DataType::Utf8View, true),
            ],
        );
        let join = LogicalPlan::Join(Box::new(Join {
            left,
            right,
            join_type: JoinType::Left,
            eq_keys: vec![(col(1, "id"), col(1, "user_id"))],
            filter: Some(bin(col(2, "age"), BinaryOp::Lt, col(6, "amount"))),
        }));
        let plan = LogicalPlan::Project {
            input: Box::new(join),
            exprs: vec![
                (col(3, "name"), "name".into()),
                (col(6, "amount"), "amount".into()),
            ],
        };
        let pruned = optimize(plan);
        let expected = concat!(
            "Project: #2 name, #4 amount\n",
            "  Join: LEFT, on [#0 id = #0 user_id], filter [#1 age < #4 amount]\n",
            "    Scan: people [id, age, name]\n",
            "    Scan: orders [user_id, amount]\n",
        );
        assert_eq!(pruned.to_string(), expected);
        assert_eq!(optimize(pruned).to_string(), expected);
    }

    #[test]
    fn prunes_chained_three_way_join_under_aggregate_project_and_sort() {
        use crate::logical::JoinType;

        let lineitem = scan(
            "lineitem",
            vec![
                Field::new("l_orderkey", DataType::Int64, false),
                Field::new("l_partkey", DataType::Int64, false),
                Field::new("l_extendedprice", DataType::Int64, false),
                Field::new("l_comment", DataType::Utf8View, false),
            ],
        );
        let orders = scan(
            "orders",
            vec![
                Field::new("o_orderkey", DataType::Int64, false),
                Field::new("o_custkey", DataType::Int64, false),
                Field::new("o_orderdate", DataType::Int32, false),
                Field::new("o_comment", DataType::Utf8View, false),
            ],
        );
        let customer = scan(
            "customer",
            vec![
                Field::new("c_custkey", DataType::Int64, false),
                Field::new("c_name", DataType::Utf8View, false),
                Field::new("c_mktsegment", DataType::Utf8View, false),
            ],
        );
        let lo = LogicalPlan::Join(Box::new(Join {
            left: lineitem,
            right: orders,
            join_type: JoinType::Inner,
            eq_keys: vec![(col(0, "l_orderkey"), col(0, "o_orderkey"))],
            filter: None,
        }));
        let loc = LogicalPlan::Join(Box::new(Join {
            left: lo,
            right: customer,
            join_type: JoinType::Inner,
            eq_keys: vec![(col(5, "o_custkey"), col(0, "c_custkey"))],
            filter: None,
        }));
        let agg = LogicalPlan::Aggregate {
            input: Box::new(loc),
            group_by: vec![col(0, "l_orderkey"), col(6, "o_orderdate")],
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(2, "l_extendedprice"),
            }],
        };
        let project = LogicalPlan::Project {
            input: Box::new(agg),
            exprs: vec![
                (col(0, "l_orderkey"), "l_orderkey".into()),
                (col(2, "SUM(#2 l_extendedprice)"), "revenue".into()),
                (col(1, "o_orderdate"), "o_orderdate".into()),
            ],
        };
        let plan = LogicalPlan::Sort {
            input: Box::new(project),
            keys: vec![SortKey {
                expr: col(1, "revenue"),
                ascending: false,
                nulls_first: false,
            }],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Sort: #1 revenue DESC NULLS LAST\n",
                "  Project: #0 l_orderkey, #2 SUM(#1 l_extendedprice) AS revenue, #1 o_orderdate\n",
                "    Aggregate: group by [#0 l_orderkey, #4 o_orderdate], aggregates [SUM(#1 l_extendedprice)]\n",
                "      Join: INNER, on [#3 o_custkey = #0 c_custkey]\n",
                "        Join: INNER, on [#0 l_orderkey = #0 o_orderkey]\n",
                "          Scan: lineitem [l_orderkey, l_extendedprice]\n",
                "          Scan: orders [o_orderkey, o_custkey, o_orderdate]\n",
                "        Scan: customer [c_custkey]\n",
            )
        );
    }

    #[test]
    fn root_join_keeps_all_columns_and_count_star_keeps_only_join_keys() {
        use crate::logical::JoinType;

        let make_join = || {
            LogicalPlan::Join(Box::new(Join {
                left: scan_items(),
                right: scan_items(),
                join_type: JoinType::Inner,
                eq_keys: vec![(col(1, "id"), col(1, "id"))],
                filter: None,
            }))
        };

        assert_eq!(
            optimize(make_join()).to_string(),
            concat!(
                "Join: INNER, on [#1 id = #1 id]\n",
                "  Scan: items\n",
                "  Scan: items\n",
            )
        );

        let count_star = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Aggregate {
                input: Box::new(make_join()),
                group_by: Vec::new(),
                aggregates: vec![AggExpr::CountAll],
            }),
            exprs: vec![(col(0, "COUNT(*)"), "cnt".into())],
        };
        assert_eq!(
            optimize(count_star).to_string(),
            concat!(
                "Project: #0 COUNT(*) AS cnt\n",
                "  Aggregate: group by [], aggregates [COUNT(*)]\n",
                "    Join: INNER, on [#0 id = #0 id]\n",
                "      Scan: items [id]\n",
                "      Scan: items [id]\n",
            )
        );
    }

    #[test]
    fn join_propagates_both_reindexed_left_and_renamed_right_aggregate_to_parent() {
        use crate::logical::JoinType;

        let left = scan_items();
        let right_agg = LogicalPlan::Aggregate {
            input: Box::new(scan_items()),
            group_by: vec![col(1, "id")],
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(2, "qty"),
            }],
        };
        let join = LogicalPlan::Join(Box::new(Join {
            left,
            right: right_agg,
            join_type: JoinType::Inner,
            eq_keys: vec![(col(1, "id"), col(0, "id"))],
            filter: Some(bin(col(2, "qty"), BinaryOp::Lt, col(5, "SUM(#2 qty)"))),
        }));
        let plan = LogicalPlan::Project {
            input: Box::new(join),
            exprs: vec![
                (col(1, "id"), "id".into()),
                (col(5, "SUM(#2 qty)"), "total_qty".into()),
            ],
        };
        assert_eq!(
            optimize(plan).to_string(),
            concat!(
                "Project: #0 id, #3 SUM(#1 qty) AS total_qty\n",
                "  Join: INNER, on [#0 id = #0 id], filter [#1 qty < #3 SUM(#1 qty)]\n",
                "    Scan: items [id, qty]\n",
                "    Aggregate: group by [#0 id], aggregates [SUM(#1 qty)]\n",
                "      Scan: items [id, qty]\n",
            )
        );
    }

    #[test]
    fn join_handles_unpruned_left_with_pruned_right_and_chained_renamed_plus_reindexed() {
        use crate::logical::JoinType;

        // Unpruned left (only 1 col) joined with pruned right (4 -> 1 col).
        let narrow_left = scan("ids", vec![Field::new("id", DataType::Int64, false)]);
        let right_only_pruned = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Join(Box::new(Join {
                left: narrow_left,
                right: scan_items(),
                join_type: JoinType::Inner,
                eq_keys: vec![(col(0, "id"), col(1, "id"))],
                filter: None,
            }))),
            exprs: vec![(col(0, "id"), "id".into()), (col(2, "id"), "rid".into())],
        };
        assert_eq!(
            optimize(right_only_pruned).to_string(),
            concat!(
                "Project: #0 id, #1 id AS rid\n",
                "  Join: INNER, on [#0 id = #0 id]\n",
                "    Scan: ids\n",
                "    Scan: items [id]\n",
            )
        );

        // Chained join where inner join returns BOTH kept + renamed_schema, plus root Join over
        // Aggregate (verifying Optimizer::optimize's schema_preserved check).
        let right_agg = LogicalPlan::Aggregate {
            input: Box::new(scan_items()),
            group_by: vec![col(1, "id")],
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: col(2, "qty"),
            }],
        };
        let inner = LogicalPlan::Join(Box::new(Join {
            left: scan_items(),
            right: right_agg.clone(),
            join_type: JoinType::Left,
            eq_keys: vec![(col(1, "id"), col(0, "id"))],
            filter: None,
        }));
        let outer = LogicalPlan::Join(Box::new(Join {
            left: inner,
            right: scan("ids", vec![Field::new("id", DataType::Int64, false)]),
            join_type: JoinType::Inner,
            eq_keys: vec![(col(1, "id"), col(0, "id"))],
            filter: Some(bin(col(5, "SUM(#2 qty)"), BinaryOp::Gt, col(6, "id"))),
        }));
        let chained = LogicalPlan::Project {
            input: Box::new(outer),
            exprs: vec![(col(5, "SUM(#2 qty)"), "total".into())],
        };
        assert_eq!(
            optimize(chained).to_string(),
            concat!(
                "Project: #2 SUM(#1 qty) AS total\n",
                "  Join: INNER, on [#0 id = #0 id], filter [#2 SUM(#1 qty) > #3 id]\n",
                "    Join: LEFT, on [#0 id = #0 id]\n",
                "      Scan: items [id]\n",
                "      Aggregate: group by [#0 id], aggregates [SUM(#1 qty)]\n",
                "        Scan: items [id, qty]\n",
                "    Scan: ids\n",
            )
        );

        let root_join_over_agg = LogicalPlan::Join(Box::new(Join {
            left: scan("ids", vec![Field::new("id", DataType::Int64, false)]),
            right: right_agg,
            join_type: JoinType::Left,
            eq_keys: vec![(col(0, "id"), col(0, "id"))],
            filter: None,
        }));
        assert_eq!(
            optimize(root_join_over_agg).to_string(),
            concat!(
                "Join: LEFT, on [#0 id = #0 id]\n",
                "  Scan: ids\n",
                "  Aggregate: group by [#0 id], aggregates [SUM(#1 qty)]\n",
                "    Scan: items [id, qty]\n",
            )
        );
    }
}
