//! Logical plans.
use std::fmt;
use std::sync::Arc;

use arrow::datatypes::{Field, Schema, SchemaRef};
use storage::table::Snapshot;

use crate::expr::{AggExpr, BinaryOp, Expr, SortKey};

#[derive(Debug, Clone)]
pub enum LogicalPlan {
    Scan {
        table: String,
        snapshot: Snapshot,
        projection: Option<Vec<usize>>,
    },
    Project {
        input: Box<LogicalPlan>,
        exprs: Vec<(Expr, String)>,
    },
    Filter {
        input: Box<LogicalPlan>,
        predicate: Expr,
    },
    Aggregate {
        input: Box<LogicalPlan>,
        group_by: Vec<Expr>,
        aggregates: Vec<AggExpr>,
    },
    Sort {
        input: Box<LogicalPlan>,
        keys: Vec<SortKey>,
    },
    Limit {
        input: Box<LogicalPlan>,
        skip: usize,
        fetch: Option<usize>,
    },
    AsofJoin(Box<AsofJoin>),
    Join(Box<Join>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinType {
    Inner,
    Left,
    Right,
    Full,
}

impl JoinType {
    pub fn left_nullable(self) -> bool {
        matches!(self, Self::Right | Self::Full)
    }

    pub fn right_nullable(self) -> bool {
        matches!(self, Self::Left | Self::Full)
    }

    pub fn emits_unmatched_probe(self) -> bool {
        matches!(self, Self::Left | Self::Full)
    }

    pub fn emits_unmatched_build(self) -> bool {
        matches!(self, Self::Right | Self::Full)
    }

    pub fn allows_probe_runtime_filter(self) -> bool {
        matches!(self, Self::Inner | Self::Right)
    }
}

impl fmt::Display for JoinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inner => write!(f, "INNER"),
            Self::Left => write!(f, "LEFT"),
            Self::Right => write!(f, "RIGHT"),
            Self::Full => write!(f, "FULL"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Join {
    pub left: LogicalPlan,
    pub right: LogicalPlan,
    pub join_type: JoinType,
    pub eq_keys: Vec<(Expr, Expr)>,
    pub filter: Option<Expr>,
}

#[derive(Debug, Clone)]
pub struct AsofJoin {
    pub left: LogicalPlan,
    pub right: LogicalPlan,
    pub match_op: AsofMatchOp,
    pub eq_keys: Vec<(Expr, Expr)>,
    pub join_type: AsofJoinType,
    pub left_timestamp: Expr,
    pub right_timestamp: Expr,
}

impl LogicalPlan {
    pub fn schema(&self) -> SchemaRef {
        match self {
            LogicalPlan::Scan {
                snapshot,
                projection,
                ..
            } => {
                if let Some(indices) = projection {
                    Arc::new(
                        snapshot
                            .schema
                            .project(indices)
                            .expect("Failed to project schema"),
                    )
                } else {
                    snapshot.schema.clone()
                }
            }
            LogicalPlan::Filter { input, .. } => input.schema(),
            LogicalPlan::Project { input, exprs } => project_schema(&input.schema(), exprs),
            LogicalPlan::Aggregate {
                group_by,
                aggregates,
                input,
            } => aggregate_schema(&input.schema(), group_by, aggregates),
            LogicalPlan::Sort { input, .. } => input.schema(),
            LogicalPlan::Limit { input, .. } => input.schema(),
            LogicalPlan::AsofJoin(join) => {
                asof_join_schema(&join.left.schema(), &join.right.schema(), join.join_type)
            }
            LogicalPlan::Join(join) => {
                join_schema(&join.left.schema(), &join.right.schema(), join.join_type)
            }
        }
    }

    pub fn map_children(self, mut f: impl FnMut(LogicalPlan) -> LogicalPlan) -> LogicalPlan {
        match self {
            LogicalPlan::Scan { .. } => self,
            LogicalPlan::Project { input, exprs } => LogicalPlan::Project {
                input: Box::new(f(*input)),
                exprs,
            },
            LogicalPlan::Filter { input, predicate } => LogicalPlan::Filter {
                input: Box::new(f(*input)),
                predicate,
            },
            LogicalPlan::Aggregate {
                input,
                group_by,
                aggregates,
            } => LogicalPlan::Aggregate {
                input: Box::new(f(*input)),
                group_by,
                aggregates,
            },
            LogicalPlan::Sort { input, keys } => LogicalPlan::Sort {
                input: Box::new(f(*input)),
                keys,
            },
            LogicalPlan::Limit { input, skip, fetch } => LogicalPlan::Limit {
                input: Box::new(f(*input)),
                skip,
                fetch,
            },
            LogicalPlan::AsofJoin(mut join) => {
                join.left = f(join.left);
                join.right = f(join.right);
                LogicalPlan::AsofJoin(join)
            }
            LogicalPlan::Join(mut join) => {
                join.left = f(join.left);
                join.right = f(join.right);
                LogicalPlan::Join(join)
            }
        }
    }

    fn fmt_indented(&self, f: &mut fmt::Formatter<'_>, depth: usize) -> fmt::Result {
        write!(f, "{:indent$}", "", indent = depth * 2)?;
        match self {
            LogicalPlan::Scan {
                table,
                snapshot,
                projection,
            } => match projection {
                Some(indices) => {
                    write!(f, "Scan: {table} [")?;
                    fmt_joined(f, indices, |f, &col| {
                        write!(f, "{}", snapshot.schema.field(col).name())
                    })?;
                    writeln!(f, "]")
                }
                None => writeln!(f, "Scan: {table}"),
            },
            LogicalPlan::Filter { input, predicate } => {
                writeln!(f, "Filter: {predicate}")?;
                input.fmt_indented(f, depth + 1)
            }
            LogicalPlan::Project { input, exprs } => {
                write!(f, "Project: ")?;
                fmt_joined(f, exprs, |f, (expr, alias)| expr.fmt_aliased(f, alias))?;
                writeln!(f)?;
                input.fmt_indented(f, depth + 1)
            }
            LogicalPlan::Aggregate {
                input,
                group_by,
                aggregates,
            } => {
                write!(f, "Aggregate: group by [")?;
                fmt_joined(f, group_by, |f, expr| write!(f, "{expr}"))?;
                write!(f, "], aggregates [")?;
                fmt_joined(f, aggregates, |f, agg| write!(f, "{agg}"))?;
                writeln!(f, "]")?;
                input.fmt_indented(f, depth + 1)
            }
            LogicalPlan::Sort { input, keys } => {
                write!(f, "Sort: ")?;
                fmt_joined(f, keys, |f, key| write!(f, "{key}"))?;
                writeln!(f)?;
                input.fmt_indented(f, depth + 1)
            }
            LogicalPlan::Limit { input, skip, fetch } => {
                write!(f, "Limit: skip {skip}, fetch ")?;
                match fetch {
                    Some(n) => writeln!(f, "{n}")?,
                    None => writeln!(f, "all")?,
                }
                input.fmt_indented(f, depth + 1)
            }
            LogicalPlan::AsofJoin(join) => {
                write!(
                    f,
                    "AsofJoin: {}, match ({} {} {}), on [",
                    join.join_type, join.left_timestamp, join.match_op, join.right_timestamp
                )?;
                fmt_joined(f, &join.eq_keys, |f, (left_expr, right_expr)| {
                    write!(f, "{left_expr} = {right_expr}")
                })?;
                writeln!(f, "]")?;
                join.left.fmt_indented(f, depth + 1)?;
                join.right.fmt_indented(f, depth + 1)
            }
            LogicalPlan::Join(join) => {
                write!(f, "Join: {}, on [", join.join_type)?;
                fmt_joined(f, &join.eq_keys, |f, (left_expr, right_expr)| {
                    write!(f, "{left_expr} = {right_expr}")
                })?;
                write!(f, "]")?;
                if let Some(filter) = &join.filter {
                    write!(f, ", filter [{filter}]")?;
                }
                writeln!(f)?;
                join.left.fmt_indented(f, depth + 1)?;
                join.right.fmt_indented(f, depth + 1)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsofJoinType {
    Left,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "sqlparser 0.64 only parses ASOF JOIN (left)")
    )]
    Inner,
}

impl From<AsofJoinType> for JoinType {
    fn from(join_type: AsofJoinType) -> Self {
        match join_type {
            AsofJoinType::Left => Self::Left,
            AsofJoinType::Inner => Self::Inner,
        }
    }
}

impl fmt::Display for AsofJoinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AsofJoinType::Left => write!(f, "LEFT"),
            AsofJoinType::Inner => write!(f, "INNER"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsofMatchOp {
    GtEq,
    Gt,
    LtEq,
    Lt,
}

impl AsofMatchOp {
    pub fn from_binary_op(op: BinaryOp) -> Option<Self> {
        match op {
            BinaryOp::GtEq => Some(Self::GtEq),
            BinaryOp::Gt => Some(Self::Gt),
            BinaryOp::LtEq => Some(Self::LtEq),
            BinaryOp::Lt => Some(Self::Lt),
            _ => None,
        }
    }

    pub fn flip(self) -> Self {
        match self {
            Self::GtEq => Self::LtEq,
            Self::Gt => Self::Lt,
            Self::LtEq => Self::GtEq,
            Self::Lt => Self::Gt,
        }
    }
}

impl fmt::Display for AsofMatchOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AsofMatchOp::GtEq => write!(f, ">="),
            AsofMatchOp::Gt => write!(f, ">"),
            AsofMatchOp::LtEq => write!(f, "<="),
            AsofMatchOp::Lt => write!(f, "<"),
        }
    }
}

pub fn join_schema(left_schema: &Schema, right_schema: &Schema, join_type: JoinType) -> SchemaRef {
    let mut fields = Vec::with_capacity(left_schema.fields().len() + right_schema.fields().len());
    for (schema, make_nullable) in [
        (left_schema, join_type.left_nullable()),
        (right_schema, join_type.right_nullable()),
    ] {
        fields.extend(schema.fields().iter().map(|f| {
            if make_nullable && !f.is_nullable() {
                Arc::new(f.as_ref().clone().with_nullable(true))
            } else {
                f.clone()
            }
        }));
    }
    Arc::new(Schema::new(fields))
}

/// Schema against which a [`Join`]'s residual `filter` evaluates: `left ++ right` before any
/// outer-join null padding.
pub fn join_filter_schema(left_schema: &Schema, right_schema: &Schema) -> SchemaRef {
    join_schema(left_schema, right_schema, JoinType::Inner)
}

pub fn asof_join_schema(
    left_schema: &Schema,
    right_schema: &Schema,
    join_type: AsofJoinType,
) -> SchemaRef {
    join_schema(left_schema, right_schema, join_type.into())
}

pub fn project_schema(input: &Schema, exprs: &[(Expr, String)]) -> SchemaRef {
    let fields: Vec<Field> = exprs
        .iter()
        .map(|(expr, name)| Field::new(name, expr.data_type(input), expr.nullable(input)))
        .collect();
    Arc::new(Schema::new(fields))
}

pub fn aggregate_schema(input: &Schema, group_by: &[Expr], aggregates: &[AggExpr]) -> SchemaRef {
    let keys = group_by.iter().map(|expr| {
        Field::new(
            aggregate_key_name(expr),
            expr.data_type(input),
            expr.nullable(input),
        )
    });
    let results = aggregates
        .iter()
        .map(|agg| Field::new(agg.to_string(), agg.data_type(input), agg.nullable()));
    Arc::new(Schema::new(keys.chain(results).collect::<Vec<_>>()))
}

pub fn aggregate_key_name(key: &Expr) -> String {
    match key {
        Expr::Column { name, .. } => name.clone(),
        _ => key.to_string(),
    }
}

impl fmt::Display for LogicalPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_indented(f, 0)
    }
}

fn fmt_joined<T>(
    f: &mut fmt::Formatter<'_>,
    items: &[T],
    mut fmt_item: impl FnMut(&mut fmt::Formatter<'_>, &T) -> fmt::Result,
) -> fmt::Result {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            write!(f, ", ")?;
        }
        fmt_item(f, item)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::DataType;

    use super::*;
    use crate::expr::{AggExpr, AggFunc, BinaryOp, ScalarValue, SortKey};

    fn people() -> LogicalPlan {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        LogicalPlan::Scan {
            table: "people".into(),
            snapshot: Snapshot::empty(schema),
            projection: None,
        }
    }

    fn column(index: usize, name: &str) -> Expr {
        Expr::Column {
            index,
            name: name.into(),
        }
    }

    fn name_then_id() -> LogicalPlan {
        LogicalPlan::Project {
            input: Box::new(people()),
            exprs: vec![
                (column(1, "name"), "name".into()),
                (column(0, "id"), "id".into()),
            ],
        }
    }

    #[test]
    fn display_indents_input_under_project() {
        assert_eq!(
            name_then_id().to_string(),
            "Project: #1 name, #0 id\n  Scan: people\n"
        );
    }

    #[test]
    fn display_shows_alias_only_when_renamed() {
        let plan = LogicalPlan::Project {
            input: Box::new(people()),
            exprs: vec![(column(0, "id"), "key".into())],
        };
        assert_eq!(plan.to_string(), "Project: #0 id AS key\n  Scan: people\n");
    }

    #[test]
    fn scan_schema_is_the_table_schema() {
        let schema = people().schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, ["id", "name"]);
    }

    fn id_is_one() -> LogicalPlan {
        LogicalPlan::Filter {
            input: Box::new(people()),
            predicate: Expr::Binary {
                left: Box::new(column(0, "id")),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(ScalarValue::Int64(1))),
            },
        }
    }

    #[test]
    fn display_puts_each_node_above_its_input() {
        let plan = LogicalPlan::Project {
            input: Box::new(id_is_one()),
            exprs: vec![(column(1, "name"), "name".into())],
        };
        assert_eq!(
            plan.to_string(),
            "Project: #1 name\n  Filter: #0 id = 1\n    Scan: people\n"
        );
    }

    #[test]
    fn filter_schema_is_its_input_schema() {
        assert_eq!(id_is_one().schema(), people().schema());
    }

    #[test]
    fn project_schema_follows_expression_order_types_and_nullability() {
        let schema = name_then_id().schema();
        assert_eq!(
            schema.fields().to_vec(),
            [
                Arc::new(Field::new("name", DataType::Utf8View, true)),
                Arc::new(Field::new("id", DataType::Int64, false)),
            ]
        );
    }

    fn sum_of_id() -> AggExpr {
        AggExpr::Call {
            func: AggFunc::Sum,
            expr: column(0, "id"),
        }
    }

    /// `select name, count(*), sum(id) from people group by name`, without the Project.
    fn count_by_name() -> LogicalPlan {
        LogicalPlan::Aggregate {
            input: Box::new(people()),
            group_by: vec![column(1, "name")],
            aggregates: vec![AggExpr::CountAll, sum_of_id()],
        }
    }

    #[test]
    fn aggregate_display_lists_keys_then_aggregates() {
        assert_eq!(
            count_by_name().to_string(),
            "Aggregate: group by [#1 name], aggregates [COUNT(*), SUM(#0 id)]\n  Scan: people\n"
        );
    }

    #[test]
    fn aggregate_without_keys_shows_an_empty_group_by() {
        let plan = LogicalPlan::Aggregate {
            input: Box::new(people()),
            group_by: Vec::new(),
            aggregates: vec![sum_of_id()],
        };
        assert_eq!(
            plan.to_string(),
            "Aggregate: group by [], aggregates [SUM(#0 id)]\n  Scan: people\n"
        );
        assert_eq!(
            plan.schema().fields().to_vec(),
            [Arc::new(Field::new("SUM(#0 id)", DataType::Int64, true))]
        );
    }

    #[test]
    fn aggregate_schema_is_keys_then_aggregates() {
        assert_eq!(
            count_by_name().schema().fields().to_vec(),
            [
                Arc::new(Field::new("name", DataType::Utf8View, true)),
                Arc::new(Field::new("COUNT(*)", DataType::Int64, false)),
                Arc::new(Field::new("SUM(#0 id)", DataType::Int64, true)),
            ]
        );
    }

    #[test]
    fn aggregate_key_expression_is_named_by_its_text() {
        let plan = LogicalPlan::Aggregate {
            input: Box::new(people()),
            group_by: vec![Expr::Binary {
                left: Box::new(column(0, "id")),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(ScalarValue::Int64(1))),
            }],
            aggregates: vec![AggExpr::CountAll],
        };
        assert_eq!(
            plan.schema().field(0),
            &Field::new("#0 id = 1", DataType::Boolean, false)
        );
    }

    #[test]
    fn project_over_aggregate_refers_to_its_outputs() {
        let plan = LogicalPlan::Project {
            input: Box::new(count_by_name()),
            exprs: vec![
                (column(0, "name"), "name".into()),
                (column(2, "SUM(#0 id)"), "total".into()),
            ],
        };
        assert_eq!(
            plan.to_string(),
            "Project: #0 name, #2 SUM(#0 id) AS total\n  \
             Aggregate: group by [#1 name], aggregates [COUNT(*), SUM(#0 id)]\n    \
             Scan: people\n"
        );
        assert_eq!(
            plan.schema().fields().to_vec(),
            [
                Arc::new(Field::new("name", DataType::Utf8View, true)),
                Arc::new(Field::new("total", DataType::Int64, true)),
            ]
        );
    }

    fn key(expr: Expr, ascending: bool, nulls_first: bool) -> SortKey {
        SortKey {
            expr,
            ascending,
            nulls_first,
        }
    }

    #[test]
    fn sort_key_display() {
        assert_eq!(
            key(column(0, "id"), true, false).to_string(),
            "#0 id ASC NULLS LAST"
        );
        assert_eq!(
            key(column(1, "name"), false, true).to_string(),
            "#1 name DESC NULLS FIRST"
        );
    }

    #[test]
    fn sort_keeps_its_input_schema() {
        let plan = LogicalPlan::Sort {
            input: Box::new(name_then_id()),
            keys: vec![
                key(column(1, "id"), false, true),
                key(column(0, "name"), true, false),
            ],
        };
        assert_eq!(plan.schema(), name_then_id().schema());
        assert_eq!(
            plan.to_string(),
            "Sort: #1 id DESC NULLS FIRST, #0 name ASC NULLS LAST\n  \
             Project: #1 name, #0 id\n    \
             Scan: people\n"
        );
    }

    #[test]
    fn limit_keeps_its_input_schema() {
        let limit = |skip, fetch| LogicalPlan::Limit {
            input: Box::new(people()),
            skip,
            fetch,
        };
        assert_eq!(limit(0, Some(10)).schema(), people().schema());
        assert_eq!(
            limit(0, Some(10)).to_string(),
            "Limit: skip 0, fetch 10\n  Scan: people\n"
        );
        assert_eq!(
            limit(5, None).to_string(),
            "Limit: skip 5, fetch all\n  Scan: people\n"
        );
    }

    #[test]
    fn projected_scan_narrows_schema_and_displays_column_names() {
        let LogicalPlan::Scan {
            table, snapshot, ..
        } = people()
        else {
            unreachable!()
        };
        let plan = LogicalPlan::Scan {
            table,
            snapshot,
            projection: Some(vec![1]),
        };
        let schema = plan.schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, ["name"]);
        assert_eq!(plan.to_string(), "Scan: people [name]\n");
    }

    fn quotes() -> LogicalPlan {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("bid", DataType::Int64, false),
        ]));
        LogicalPlan::Scan {
            table: "quotes".into(),
            snapshot: Snapshot::empty(schema),
            projection: None,
        }
    }

    #[test]
    fn asof_join_schema_marks_right_nullable_only_for_left_join() {
        let left_join = LogicalPlan::AsofJoin(Box::new(AsofJoin {
            left: people(),
            right: quotes(),
            join_type: AsofJoinType::Left,
            eq_keys: vec![(column(0, "id"), column(1, "bid"))],
            match_op: AsofMatchOp::GtEq,
            left_timestamp: column(0, "id"),
            right_timestamp: column(0, "ts"),
        }));
        assert_eq!(
            left_join.schema().fields().to_vec(),
            [
                Arc::new(Field::new("id", DataType::Int64, false)),
                Arc::new(Field::new("name", DataType::Utf8View, true)),
                Arc::new(Field::new("ts", DataType::Int64, true)),
                Arc::new(Field::new("bid", DataType::Int64, true)),
            ]
        );
        assert_eq!(
            left_join.to_string(),
            concat!(
                "AsofJoin: LEFT, match (#0 id >= #0 ts), on [#0 id = #1 bid]\n",
                "  Scan: people\n",
                "  Scan: quotes\n",
            )
        );

        let inner_join = LogicalPlan::AsofJoin(Box::new(AsofJoin {
            left: people(),
            right: quotes(),
            join_type: AsofJoinType::Inner,
            eq_keys: Vec::new(),
            match_op: AsofMatchOp::Lt,
            left_timestamp: column(0, "id"),
            right_timestamp: column(0, "ts"),
        }));
        assert_eq!(
            inner_join.schema().fields().to_vec(),
            [
                Arc::new(Field::new("id", DataType::Int64, false)),
                Arc::new(Field::new("name", DataType::Utf8View, true)),
                Arc::new(Field::new("ts", DataType::Int64, false)),
                Arc::new(Field::new("bid", DataType::Int64, false)),
            ]
        );
        assert_eq!(
            inner_join.to_string(),
            concat!(
                "AsofJoin: INNER, match (#0 id < #0 ts), on []\n",
                "  Scan: people\n",
                "  Scan: quotes\n",
            )
        );
        assert_eq!(AsofMatchOp::Gt.to_string(), ">");
        assert_eq!(AsofMatchOp::LtEq.to_string(), "<=");
    }

    #[test]
    fn join_schema_nullability_and_display_cover_all_join_types() {
        let cases = [
            (JoinType::Inner, "INNER", [false, true, false, false]),
            (JoinType::Left, "LEFT", [false, true, true, true]),
            (JoinType::Right, "RIGHT", [true, true, false, false]),
            (JoinType::Full, "FULL", [true, true, true, true]),
        ];
        for (join_type, label, expected_nullability) in cases {
            let plan = LogicalPlan::Join(Box::new(Join {
                left: people(),
                right: quotes(),
                join_type,
                eq_keys: vec![(column(0, "id"), column(1, "bid"))],
                filter: None,
            }));
            let got: Vec<bool> = plan
                .schema()
                .fields()
                .iter()
                .map(|f| f.is_nullable())
                .collect();
            assert_eq!(got, expected_nullability, "join_type={label}");
            assert_eq!(
                join_type.emits_unmatched_probe(),
                matches!(join_type, JoinType::Left | JoinType::Full),
                "join_type={label}"
            );
            assert_eq!(
                join_type.emits_unmatched_build(),
                matches!(join_type, JoinType::Right | JoinType::Full),
                "join_type={label}"
            );
            assert_eq!(
                join_type.allows_probe_runtime_filter(),
                matches!(join_type, JoinType::Inner | JoinType::Right),
                "join_type={label}"
            );
            assert_eq!(
                plan.to_string(),
                format!("Join: {label}, on [#0 id = #1 bid]\n  Scan: people\n  Scan: quotes\n")
            );
        }

        let filtered = LogicalPlan::Join(Box::new(Join {
            left: people(),
            right: quotes(),
            join_type: JoinType::Inner,
            eq_keys: vec![
                (column(0, "id"), column(1, "bid")),
                (column(0, "id"), column(0, "ts")),
            ],
            filter: Some(Expr::Binary {
                left: Box::new(column(0, "id")),
                op: BinaryOp::Gt,
                right: Box::new(column(2, "ts")),
            }),
        }));
        assert_eq!(
            filtered.to_string(),
            concat!(
                "Join: INNER, on [#0 id = #1 bid, #0 id = #0 ts], filter [#0 id > #2 ts]\n",
                "  Scan: people\n",
                "  Scan: quotes\n",
            )
        );
    }

    #[test]
    fn join_map_children_transforms_both_sides() {
        let plan = LogicalPlan::Join(Box::new(Join {
            left: people(),
            right: quotes(),
            join_type: JoinType::Inner,
            eq_keys: vec![(column(0, "id"), column(1, "bid"))],
            filter: None,
        }));
        let mapped = plan.map_children(|child| LogicalPlan::Limit {
            input: Box::new(child),
            skip: 0,
            fetch: Some(1),
        });
        assert_eq!(
            mapped.to_string(),
            concat!(
                "Join: INNER, on [#0 id = #1 bid]\n",
                "  Limit: skip 0, fetch 1\n",
                "    Scan: people\n",
                "  Limit: skip 0, fetch 1\n",
                "    Scan: quotes\n",
            )
        );
    }
}
