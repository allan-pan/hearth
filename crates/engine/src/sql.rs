//! Binds sqlparser's AST into a `LogicalPlan`.
use std::ops::Range;
use std::sync::Arc;

use arrow::datatypes::{Schema, SchemaRef};
use sqlparser::ast::{GroupByExpr, Ident, Query, Select, SelectFlavor, SetExpr, Statement};

use crate::catalog::Catalog;
use crate::error::{EngineError, EngineResult};
use crate::expr::Expr;
use crate::logical::LogicalPlan;

mod aggregate;
mod bind_expr;
mod coerce;
mod dates;
mod from;
mod order;
mod projection;
#[cfg(test)]
mod tests;

use aggregate::{bind_aggregation, reject_aggregates};
use bind_expr::{bind_expr, require_boolean};
use from::bind_from;
use order::{bind_limit, bind_order_by};
use projection::bind_projection;

pub(super) struct BindScope {
    schema: SchemaRef,
    relations: Vec<(String, Range<usize>)>,
    unselected: Option<SchemaRef>,
}

impl BindScope {
    pub(super) fn from_table(schema: SchemaRef, qualifier: String) -> Self {
        let len = schema.fields().len();
        Self {
            schema,
            relations: vec![(qualifier, 0..len)],
            unselected: None,
        }
    }

    pub(super) fn order_by(output: SchemaRef, input: SchemaRef) -> Self {
        Self {
            schema: output,
            relations: Vec::new(),
            unselected: Some(input),
        }
    }

    pub(super) fn schema(&self) -> &Schema {
        &self.schema
    }

    fn relation_range(&self, qualifier: &str) -> Option<Range<usize>> {
        self.relations
            .iter()
            .find(|(q, _)| q == qualifier)
            .map(|(_, range)| range.clone())
    }

    pub(super) fn join(
        mut self,
        right: BindScope,
        right_nullable: bool,
    ) -> EngineResult<BindScope> {
        for (qualifier, _) in &right.relations {
            if self.relation_range(qualifier).is_some() {
                return Err(EngineError::Bind(format!(
                    "duplicate table or alias {qualifier} in FROM"
                )));
            }
        }
        let left_len = self.schema.fields().len();
        let right_fields = right.schema.fields().iter().map(|f| {
            if right_nullable {
                Arc::new(f.as_ref().clone().with_nullable(true))
            } else {
                f.clone()
            }
        });
        let fields: Vec<_> = self
            .schema
            .fields()
            .iter()
            .cloned()
            .chain(right_fields)
            .collect();
        self.relations.extend(
            right
                .relations
                .into_iter()
                .map(|(q, range)| (q, (range.start + left_len)..(range.end + left_len))),
        );
        Ok(BindScope {
            schema: Arc::new(Schema::new(fields)),
            relations: self.relations,
            unselected: None,
        })
    }

    fn resolve_unique(
        &self,
        range: Range<usize>,
        name: &str,
        missing: impl FnOnce() -> EngineError,
        ambiguous_name: &str,
    ) -> EngineResult<Expr> {
        let mut matches = range.filter_map(|index| {
            let field = self.schema.field(index);
            (field.name() == name).then_some((index, field))
        });
        match (matches.next(), matches.next()) {
            (None, _) => Err(missing()),
            (Some((index, field)), None) => Ok(Expr::Column {
                index,
                name: field.name().clone(),
            }),
            (Some(_), Some(_)) => Err(EngineError::Bind(format!(
                "ambiguous column {ambiguous_name}"
            ))),
        }
    }

    pub(super) fn resolve_qualified(&self, qualifier: &str, name: &str) -> EngineResult<Expr> {
        let Some(range) = self.relation_range(qualifier) else {
            return Err(EngineError::Bind(format!(
                "table qualifier {qualifier} not found in scope"
            )));
        };
        self.resolve_unique(
            range,
            name,
            || EngineError::Bind(format!("column {qualifier}.{name} does not exist")),
            &format!("{qualifier}.{name}"),
        )
    }

    pub(super) fn resolve_unqualified(&self, name: &str) -> EngineResult<Expr> {
        self.resolve_unique(
            0..self.schema.fields().len(),
            name,
            || {
                if self
                    .unselected
                    .as_ref()
                    .is_some_and(|schema| schema.fields().iter().any(|f| f.name() == name))
                {
                    not_supported("ORDER BY a column that is not selected")
                } else {
                    EngineError::Bind(format!("column {name} does not exist"))
                }
            },
            name,
        )
    }

    pub(super) fn expand_qualified(&self, qualifier: &str) -> EngineResult<Vec<(Expr, String)>> {
        let Some(range) = self.relation_range(qualifier) else {
            return Err(EngineError::Bind(format!(
                "table qualifier {qualifier} not found in scope"
            )));
        };
        Ok(range
            .map(|index| {
                let name = self.schema.field(index).name().clone();
                (
                    Expr::Column {
                        index,
                        name: name.clone(),
                    },
                    name,
                )
            })
            .collect())
    }
}

pub fn bind(statements: Vec<Statement>, catalog: &dyn Catalog) -> EngineResult<LogicalPlan> {
    let count = statements.len();
    let Ok([statement]) = <[Statement; 1]>::try_from(statements) else {
        return Err(not_supported(&format!(
            "running {count} statements at once (exactly one is supported)"
        )));
    };
    match statement {
        Statement::Query(query) => bind_query(*query, catalog),
        _ => Err(not_supported("statements other than SELECT")),
    }
}

fn bind_query(query: Query, catalog: &dyn Catalog) -> EngineResult<LogicalPlan> {
    let Query {
        with,
        body,
        order_by,
        limit_clause,
        fetch,
        locks,
        for_clause,
        settings,
        format_clause,
        pipe_operators,
    } = query;

    let unsupported = [
        ("WITH", with.is_some()),
        ("FETCH", fetch.is_some()),
        ("FOR UPDATE/SHARE", !locks.is_empty()),
        ("FOR XML/JSON", for_clause.is_some()),
        ("SETTINGS", settings.is_some()),
        ("FORMAT", format_clause.is_some()),
        ("pipe operators", !pipe_operators.is_empty()),
    ];
    reject_present(&unsupported)?;

    let Projection { input, exprs } = match *body {
        SetExpr::Select(select) => bind_select(*select, catalog)?,
        SetExpr::SetOperation { op, .. } => return Err(not_supported(&op.to_string())),
        _ => return Err(not_supported("query bodies other than SELECT")),
    };
    let input_schema = input.schema();
    let mut plan = LogicalPlan::Project {
        input: Box::new(input),
        exprs,
    };
    if let Some(order_by) = order_by {
        let output_scope = BindScope::order_by(plan.schema(), input_schema);
        let keys = bind_order_by(order_by, &output_scope)?;
        plan = LogicalPlan::Sort {
            input: Box::new(plan),
            keys,
        };
    }
    if let Some(limit_clause) = limit_clause {
        let (skip, fetch) = bind_limit(limit_clause)?;
        plan = LogicalPlan::Limit {
            input: Box::new(plan),
            skip,
            fetch,
        };
    }
    Ok(plan)
}

struct Projection {
    input: LogicalPlan,
    exprs: Vec<(Expr, String)>,
}

fn bind_select(select: Select, catalog: &dyn Catalog) -> EngineResult<Projection> {
    let Select {
        select_token: _,
        optimizer_hints,
        distinct,
        select_modifiers,
        top,
        top_before_distinct: _,
        projection,
        exclude,
        into,
        from,
        lateral_views,
        prewhere,
        selection,
        connect_by,
        group_by,
        cluster_by,
        distribute_by,
        sort_by,
        having,
        named_window,
        qualify,
        window_before_qualify: _,
        value_table_mode,
        flavor,
    } = select;

    let group_by = match group_by {
        GroupByExpr::Expressions(exprs, modifiers) if modifiers.is_empty() => exprs,
        GroupByExpr::Expressions(..) => return Err(not_supported("GROUP BY modifiers")),
        GroupByExpr::All(_) => return Err(not_supported("GROUP BY ALL")),
    };
    let unsupported = [
        ("optimizer hints", !optimizer_hints.is_empty()),
        ("DISTINCT", distinct.is_some()),
        ("SELECT modifiers", select_modifiers.is_some()),
        ("TOP", top.is_some()),
        ("SELECT * EXCLUDE", exclude.is_some()),
        ("SELECT INTO", into.is_some()),
        ("LATERAL VIEW", !lateral_views.is_empty()),
        ("PREWHERE", prewhere.is_some()),
        ("CONNECT BY", !connect_by.is_empty()),
        ("CLUSTER BY", !cluster_by.is_empty()),
        ("DISTRIBUTE BY", !distribute_by.is_empty()),
        ("SORT BY", !sort_by.is_empty()),
        ("HAVING", having.is_some()),
        ("WINDOW", !named_window.is_empty()),
        ("QUALIFY", qualify.is_some()),
        ("SELECT AS VALUE/STRUCT", value_table_mode.is_some()),
        (
            "FROM-first syntax",
            !matches!(flavor, SelectFlavor::Standard),
        ),
    ];
    reject_present(&unsupported)?;

    let (scan, scope) = bind_from(from, catalog)?;
    let input = match selection {
        Some(predicate) => {
            let predicate = bind_expr(predicate, &scope)?;
            reject_aggregates(&predicate, "WHERE")?;
            require_boolean(&predicate, scope.schema(), "WHERE")?;
            LogicalPlan::Filter {
                input: Box::new(scan),
                predicate,
            }
        }
        None => scan,
    };
    let exprs = bind_projection(projection, &scope)?;
    if !group_by.is_empty() || exprs.iter().any(|(expr, _)| expr.contains_aggregate()) {
        return bind_aggregation(input, group_by, exprs, &scope);
    }
    Ok(Projection { input, exprs })
}

fn normalize(ident: &Ident) -> String {
    match ident.quote_style {
        None => ident.value.to_lowercase(),
        Some(_) => ident.value.clone(),
    }
}

fn reject_present(clauses: &[(&str, bool)]) -> EngineResult<()> {
    match clauses.iter().find(|(_, present)| *present) {
        Some((clause, _)) => Err(not_supported(clause)),
        None => Ok(()),
    }
}

fn not_supported(what: &str) -> EngineError {
    EngineError::NotSupported(format!("{what} is not supported yet"))
}
