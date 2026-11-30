//! Logical plan optimizer: `Rule` trait and `Optimizer` runner.

#[cfg(debug_assertions)]
use arrow::datatypes::Schema;

use crate::error::EngineResult;
#[cfg(debug_assertions)]
use crate::expr::Expr;
use crate::logical::LogicalPlan;

mod constant_folding;

pub trait Rule {
    fn name(&self) -> &'static str;
    fn apply(&self, plan: LogicalPlan) -> EngineResult<LogicalPlan>;
}

pub struct Optimizer {
    rules: Vec<Box<dyn Rule>>,
}

impl Default for Optimizer {
    fn default() -> Self {
        Self {
            rules: vec![Box::new(constant_folding::ConstantFolding)],
        }
    }
}

impl Optimizer {
    pub fn none() -> Self {
        Self { rules: Vec::new() }
    }

    #[cfg(test)]
    pub fn with_rules(rules: Vec<Box<dyn Rule>>) -> Self {
        Self { rules }
    }

    pub fn optimize(&self, mut plan: LogicalPlan) -> EngineResult<LogicalPlan> {
        for rule in &self.rules {
            #[cfg(debug_assertions)]
            let before_schema = plan.schema();
            plan = rule.apply(plan)?;
            #[cfg(debug_assertions)]
            debug_assert!(
                schema_preserved(&before_schema, &plan),
                "rule `{}` changed plan schema:\nbefore: {before_schema}\nafter:  {}",
                rule.name(),
                plan.schema(),
            );
        }
        Ok(plan)
    }
}

#[cfg(debug_assertions)]
fn schema_origin(mut plan: &LogicalPlan) -> &LogicalPlan {
    loop {
        match plan {
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::Limit { input, .. } => plan = input,
            LogicalPlan::Scan { .. }
            | LogicalPlan::Project { .. }
            | LogicalPlan::Aggregate { .. } => return plan,
        }
    }
}

#[cfg(debug_assertions)]
fn schema_preserved(before: &Schema, after: &LogicalPlan) -> bool {
    let after_schema = after.schema();
    let LogicalPlan::Aggregate { group_by, .. } = schema_origin(after) else {
        return before == after_schema.as_ref();
    };
    if before.fields().len() != after_schema.fields().len() {
        return false;
    }
    before
        .fields()
        .iter()
        .zip(after_schema.fields())
        .enumerate()
        .all(|(idx, (a, b))| {
            let preserve_name = matches!(group_by.get(idx), Some(Expr::Column { .. }));
            (!preserve_name || a.name() == b.name())
                && a.data_type() == b.data_type()
                && a.is_nullable() == b.is_nullable()
        })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use storage::table::Snapshot;

    use super::*;
    use crate::expr::{AggExpr, AggFunc, ScalarValue};

    struct NoopRule;

    impl Rule for NoopRule {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn apply(&self, plan: LogicalPlan) -> EngineResult<LogicalPlan> {
            Ok(plan)
        }
    }

    struct DropColumnRule;

    impl Rule for DropColumnRule {
        fn name(&self) -> &'static str {
            "drop_column"
        }

        fn apply(&self, plan: LogicalPlan) -> EngineResult<LogicalPlan> {
            match plan {
                LogicalPlan::Scan {
                    table, snapshot, ..
                } => Ok(LogicalPlan::Scan {
                    table,
                    snapshot,
                    projection: Some(vec![0]),
                }),
                other => Ok(other),
            }
        }
    }

    struct ReindexAggregateInputRule;

    impl Rule for ReindexAggregateInputRule {
        fn name(&self) -> &'static str {
            "reindex_aggregate_input"
        }

        fn apply(&self, plan: LogicalPlan) -> EngineResult<LogicalPlan> {
            match plan {
                LogicalPlan::Limit { input, skip, fetch } => Ok(LogicalPlan::Limit {
                    input: Box::new(self.apply(*input)?),
                    skip,
                    fetch,
                }),
                LogicalPlan::Aggregate {
                    input, group_by, ..
                } => Ok(LogicalPlan::Aggregate {
                    input,
                    group_by,
                    aggregates: vec![AggExpr::Call {
                        func: AggFunc::Sum,
                        expr: Expr::Column {
                            index: 0,
                            name: "renamed".into(),
                        },
                    }],
                }),
                other => Ok(other),
            }
        }
    }

    fn scan_people() -> LogicalPlan {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ]));
        LogicalPlan::Scan {
            table: "people".into(),
            snapshot: Snapshot {
                version: 0,
                files: Vec::new(),
                schema,
            },
            projection: None,
        }
    }

    #[test]
    fn optimizer_runs_rules_and_preserves_schema() {
        let opt = Optimizer::with_rules(vec![Box::new(NoopRule)]);
        let plan = scan_people();
        let before = plan.schema();
        let out = opt.optimize(plan).unwrap();
        assert_eq!(out.schema(), before);
    }

    #[test]
    fn aggregate_under_limit_allows_synthesized_agg_name_change_while_keeping_group_key_name() {
        let opt = Optimizer::with_rules(vec![Box::new(ReindexAggregateInputRule)]);
        let agg = LogicalPlan::Aggregate {
            input: Box::new(scan_people()),
            group_by: vec![Expr::Column {
                index: 1,
                name: "name".into(),
            }],
            aggregates: vec![AggExpr::Call {
                func: AggFunc::Sum,
                expr: Expr::Column {
                    index: 0,
                    name: "id".into(),
                },
            }],
        };
        let plan = LogicalPlan::Limit {
            input: Box::new(agg),
            skip: 0,
            fetch: Some(5),
        };
        let out = opt.optimize(plan).unwrap();
        let schema = out.schema();
        assert_eq!(schema.field(0).name(), "name");
        assert_eq!(schema.field(1).data_type(), &DataType::Int64);
        assert!(schema.field(1).is_nullable());
    }

    #[test]
    #[should_panic(expected = "changed plan schema")]
    fn debug_assert_catches_schema_violation() {
        let opt = Optimizer::with_rules(vec![Box::new(DropColumnRule)]);
        let _ = opt.optimize(scan_people());
    }

    #[test]
    fn optimizer_none_leaves_filter_unchanged() {
        let plan = LogicalPlan::Filter {
            input: Box::new(scan_people()),
            predicate: Expr::Literal(ScalarValue::Boolean(true)),
        };
        let before = plan.to_string();
        let out = Optimizer::none().optimize(plan).unwrap();
        assert_eq!(out.to_string(), before);
    }
}
