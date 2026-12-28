use sqlparser::ast::{
    self, Join, JoinConstraint, JoinOperator, ObjectName, ObjectNamePart, TableAlias, TableFactor,
    TableWithJoins,
};

use super::aggregate::reject_aggregates;
use super::bind_expr::{bind_expr, require_boolean};
use super::{BindScope, normalize, not_supported, reject_present};
use crate::catalog::Catalog;
use crate::error::{EngineError, EngineResult};
use crate::expr::{BinaryOp, Expr};
use crate::logical::{
    AsofJoin, AsofJoinType, AsofMatchOp, Join as LogicalJoin, JoinType, LogicalPlan,
};
use crate::types::is_asof_match_type;

pub(super) fn bind_from(
    from: Vec<TableWithJoins>,
    catalog: &dyn Catalog,
) -> EngineResult<(LogicalPlan, BindScope)> {
    let count = from.len();
    let Ok([TableWithJoins { relation, joins }]) = <[TableWithJoins; 1]>::try_from(from) else {
        return Err(match count {
            0 => not_supported("SELECT without FROM"),
            _ => not_supported("more than one table in FROM"),
        });
    };

    let (mut plan, mut scope) = bind_table_factor(relation, catalog)?;
    for join in joins {
        (plan, scope) = bind_join(plan, scope, join, catalog)?;
    }
    Ok((plan, scope))
}

fn bind_table_factor(
    relation: TableFactor,
    catalog: &dyn Catalog,
) -> EngineResult<(LogicalPlan, BindScope)> {
    let TableFactor::Table {
        name,
        alias,
        args,
        with_hints,
        version,
        with_ordinality,
        partitions,
        json_path,
        sample,
        index_directives,
        inheritance,
    } = relation
    else {
        return Err(not_supported("FROM items other than a table name"));
    };
    let unsupported = [
        ("table functions", args.is_some()),
        ("table hints", !with_hints.is_empty()),
        ("time travel (FOR SYSTEM_TIME)", version.is_some()),
        ("WITH ORDINALITY", with_ordinality),
        ("PARTITION", !partitions.is_empty()),
        ("JSON paths in FROM", json_path.is_some()),
        ("TABLESAMPLE", sample.is_some()),
        ("index hints", !index_directives.is_empty()),
        ("ONLY / table inheritance", inheritance.is_some()),
    ];
    reject_present(&unsupported)?;
    let table = table_name(name)?;
    let qualifier = match alias {
        Some(TableAlias {
            explicit: _,
            name,
            columns,
            at,
        }) => {
            reject_present(&[
                ("table column aliases", !columns.is_empty()),
                ("AT aliases", at.is_some()),
            ])?;
            normalize(&name)
        }
        None => table.clone(),
    };
    let snapshot = catalog
        .table(&table)
        .ok_or_else(|| EngineError::Bind(format!("table {table} does not exist")))?;
    let schema = snapshot.schema.clone();
    Ok((
        LogicalPlan::Scan {
            table,
            snapshot,
            projection: None,
        },
        BindScope::from_table(schema, qualifier),
    ))
}

fn bind_join(
    left: LogicalPlan,
    left_scope: BindScope,
    join: Join,
    catalog: &dyn Catalog,
) -> EngineResult<(LogicalPlan, BindScope)> {
    let Join {
        relation,
        global,
        join_operator,
    } = join;
    if global {
        return Err(not_supported("GLOBAL JOIN"));
    }
    let (join_type, constraint) = match join_operator {
        JoinOperator::AsOf {
            match_condition,
            constraint,
        } => {
            return bind_asof_join(
                left,
                left_scope,
                relation,
                match_condition,
                constraint,
                catalog,
            );
        }
        JoinOperator::Join(c) | JoinOperator::Inner(c) => (JoinType::Inner, c),
        JoinOperator::Left(c) | JoinOperator::LeftOuter(c) => (JoinType::Left, c),
        JoinOperator::Right(c) | JoinOperator::RightOuter(c) => (JoinType::Right, c),
        JoinOperator::FullOuter(c) => (JoinType::Full, c),
        JoinOperator::CrossJoin(_) => return Err(not_supported("CROSS JOIN")),
        JoinOperator::Semi(_) | JoinOperator::LeftSemi(_) | JoinOperator::RightSemi(_) => {
            return Err(not_supported("SEMI JOIN"));
        }
        JoinOperator::Anti(_) | JoinOperator::LeftAnti(_) | JoinOperator::RightAnti(_) => {
            return Err(not_supported("ANTI JOIN"));
        }
        _ => return Err(not_supported("this JOIN type")),
    };
    bind_equijoin(left, left_scope, relation, join_type, constraint, catalog)
}

fn bind_asof_join(
    left: LogicalPlan,
    left_scope: BindScope,
    relation: TableFactor,
    match_condition: ast::Expr,
    constraint: JoinConstraint,
    catalog: &dyn Catalog,
) -> EngineResult<(LogicalPlan, BindScope)> {
    let on_expr = extract_on_expr(constraint)?;
    let (right, right_scope) = bind_table_factor(relation, catalog)?;
    let join_type = AsofJoinType::Left;
    let left_len = left_scope.schema().fields().len();
    let combined_scope = left_scope.join(right_scope, join_type.into())?;

    let (match_op, left_timestamp, right_timestamp) =
        bind_match_condition(match_condition, &combined_scope, left_len)?;
    let eq_keys = match on_expr {
        None => Vec::new(),
        Some(expr) => bind_asof_on(expr, &combined_scope, left_len)?,
    };

    let plan = LogicalPlan::AsofJoin(Box::new(AsofJoin {
        left,
        right,
        match_op,
        eq_keys,
        join_type,
        left_timestamp,
        right_timestamp,
    }));
    Ok((plan, combined_scope))
}

fn bind_equijoin(
    left: LogicalPlan,
    left_scope: BindScope,
    relation: TableFactor,
    join_type: JoinType,
    constraint: JoinConstraint,
    catalog: &dyn Catalog,
) -> EngineResult<(LogicalPlan, BindScope)> {
    let on_expr =
        extract_on_expr(constraint)?.ok_or_else(|| not_supported("JOIN without ON clause"))?;

    let (right, right_scope) = bind_table_factor(relation, catalog)?;
    let left_len = left_scope.schema().fields().len();
    let combined_scope = left_scope.join(right_scope, join_type)?;

    let bound = bind_expr(on_expr, &combined_scope)?;
    reject_aggregates(&bound, "JOIN ON")?;
    require_boolean(&bound, combined_scope.schema(), "JOIN ON")?;

    let mut conjuncts = Vec::new();
    bound.split_conjuncts(&mut conjuncts);

    let mut eq_keys = Vec::new();
    let mut filter_conjuncts = Vec::new();
    for conjunct in conjuncts {
        match try_extract_eq_key(conjunct, left_len) {
            Ok(pair) => eq_keys.push(pair),
            Err(residual) => filter_conjuncts.push(residual),
        }
    }

    if eq_keys.is_empty() {
        return Err(not_supported(
            "non-equijoin (JOIN ON requires at least one equality between left and right columns)",
        ));
    }

    let plan = LogicalPlan::Join(Box::new(LogicalJoin {
        left,
        right,
        join_type,
        eq_keys,
        filter: Expr::conjunction(filter_conjuncts),
    }));
    Ok((plan, combined_scope))
}

fn extract_on_expr(constraint: JoinConstraint) -> EngineResult<Option<ast::Expr>> {
    match constraint {
        JoinConstraint::None => Ok(None),
        JoinConstraint::On(expr) => Ok(Some(expr)),
        JoinConstraint::Using(_) | JoinConstraint::UsingAlias(..) => {
            Err(not_supported("JOIN ... USING"))
        }
        JoinConstraint::Natural => Err(not_supported("NATURAL JOIN")),
    }
}

fn try_extract_eq_key(conjunct: Expr, left_len: usize) -> Result<(Expr, Expr), Expr> {
    let Expr::Binary {
        left,
        op: BinaryOp::Eq,
        right,
    } = conjunct
    else {
        return Err(conjunct);
    };
    match (
        referenced_sides(&left, left_len),
        referenced_sides(&right, left_len),
    ) {
        (ReferencedSides::LeftOnly, ReferencedSides::RightOnly) => {
            Ok((*left, shift_right_column_indices(*right, left_len)))
        }
        (ReferencedSides::RightOnly, ReferencedSides::LeftOnly) => {
            Ok((*right, shift_right_column_indices(*left, left_len)))
        }
        _ => Err(Expr::Binary {
            left,
            op: BinaryOp::Eq,
            right,
        }),
    }
}

fn bind_match_condition(
    expr: ast::Expr,
    combined_scope: &BindScope,
    left_len: usize,
) -> EngineResult<(AsofMatchOp, Expr, Expr)> {
    let bound = bind_expr(expr, combined_scope)?;
    reject_aggregates(&bound, "ASOF JOIN MATCH_CONDITION")?;

    let Expr::Binary { left, op, right } = bound else {
        return Err(EngineError::Bind(
            "ASOF JOIN MATCH_CONDITION must be a single >, >=, <, or <= comparison".to_string(),
        ));
    };
    let Some(match_op) = AsofMatchOp::from_binary_op(op) else {
        return Err(EngineError::Bind(format!(
            "ASOF JOIN MATCH_CONDITION must use >, >=, <, or <=, got {op}"
        )));
    };

    let ts_type = left.data_type(combined_scope.schema());
    let pair = orient_pair(*left, *right, left_len, "ASOF JOIN MATCH_CONDITION")?;
    let match_op = if pair.swapped {
        match_op.flip()
    } else {
        match_op
    };

    if !is_asof_match_type(&ts_type) {
        return Err(EngineError::Bind(format!(
            "ASOF JOIN MATCH_CONDITION requires a timestamp, integer, or date type, got {ts_type}"
        )));
    }
    Ok((match_op, pair.left, pair.right))
}

fn bind_asof_on(
    expr: ast::Expr,
    combined_scope: &BindScope,
    left_len: usize,
) -> EngineResult<Vec<(Expr, Expr)>> {
    let bound = bind_expr(expr, combined_scope)?;
    reject_aggregates(&bound, "ASOF JOIN ON")?;

    let mut conjuncts = Vec::new();
    bound.split_conjuncts(&mut conjuncts);
    conjuncts
        .into_iter()
        .map(|conjunct| {
            let Expr::Binary {
                left,
                op: BinaryOp::Eq,
                right,
            } = conjunct
            else {
                return Err(EngineError::Bind(format!(
                    "ASOF JOIN ON only supports equality comparisons combined with AND, got {conjunct}"
                )));
            };
            let pair = orient_pair(*left, *right, left_len, "ASOF JOIN ON")?;
            Ok((pair.left, pair.right))
        })
        .collect()
}

struct OrientedPair {
    left: Expr,
    right: Expr,
    swapped: bool,
}

fn orient_pair(lhs: Expr, rhs: Expr, left_len: usize, clause: &str) -> EngineResult<OrientedPair> {
    let (l_side, r_side) = (
        referenced_sides(&lhs, left_len),
        referenced_sides(&rhs, left_len),
    );
    match (l_side, r_side) {
        (ReferencedSides::LeftOnly, ReferencedSides::RightOnly) => Ok(OrientedPair {
            left: lhs,
            right: shift_right_column_indices(rhs, left_len),
            swapped: false,
        }),
        (ReferencedSides::RightOnly, ReferencedSides::LeftOnly) => Ok(OrientedPair {
            left: rhs,
            right: shift_right_column_indices(lhs, left_len),
            swapped: true,
        }),
        _ => {
            for (expr, side) in [(&lhs, l_side), (&rhs, r_side)] {
                match side {
                    ReferencedSides::None => {
                        return Err(EngineError::Bind(format!(
                            "{clause} operand {expr} must reference a table column"
                        )));
                    }
                    ReferencedSides::Both => {
                        return Err(EngineError::Bind(format!(
                            "{clause} operand {expr} cannot reference both sides of the join"
                        )));
                    }
                    ReferencedSides::LeftOnly | ReferencedSides::RightOnly => {}
                }
            }
            Err(EngineError::Bind(format!(
                "{clause} must compare a left-side expression with a right-side expression"
            )))
        }
    }
}

#[derive(Clone, Copy)]
enum ReferencedSides {
    None,
    LeftOnly,
    RightOnly,
    Both,
}

fn referenced_sides(expr: &Expr, left_len: usize) -> ReferencedSides {
    let (mut has_left, mut has_right) = (false, false);
    expr.visit_columns(|index| {
        if index < left_len {
            has_left = true;
        } else {
            has_right = true;
        }
    });
    match (has_left, has_right) {
        (false, false) => ReferencedSides::None,
        (true, false) => ReferencedSides::LeftOnly,
        (false, true) => ReferencedSides::RightOnly,
        (true, true) => ReferencedSides::Both,
    }
}

fn shift_right_column_indices(expr: Expr, left_len: usize) -> Expr {
    expr.map_columns(|index, name| Expr::Column {
        index: index - left_len,
        name,
    })
}

fn table_name(name: ObjectName) -> EngineResult<String> {
    let ObjectName(parts) = name;
    match <[ObjectNamePart; 1]>::try_from(parts) {
        Ok([ObjectNamePart::Identifier(ident)]) => Ok(normalize(&ident)),
        Ok([ObjectNamePart::Function(_)]) => Err(not_supported("computed table names")),
        Err(_) => Err(not_supported("qualified table names (schema.table)")),
    }
}
