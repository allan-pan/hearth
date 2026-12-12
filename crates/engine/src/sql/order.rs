use crate::error::{EngineError, EngineResult};
use crate::expr::{Expr, SortKey};
use crate::sql::{BindScope, bind_expr, not_supported, reject_aggregates};
use sqlparser::ast;

pub(super) fn bind_order_by(
    order_by: ast::OrderBy,
    output: &BindScope,
    projected: &BindScope,
) -> EngineResult<Vec<SortKey>> {
    let ast::OrderBy { kind, interpolate } = order_by;
    if interpolate.is_some() {
        return Err(not_supported("ORDER BY INTERPOLATE"));
    }
    let items = match kind {
        ast::OrderByKind::Expressions(items) => items,
        ast::OrderByKind::All(_) => return Err(not_supported("ORDER BY ALL")),
    };
    items
        .into_iter()
        .map(|item| sort_key(item, output, projected))
        .collect()
}

fn sort_key(
    item: ast::OrderByExpr,
    output: &BindScope,
    projected: &BindScope,
) -> EngineResult<SortKey> {
    let ast::OrderByExpr {
        expr,
        options: ast::OrderByOptions { sort, nulls_first },
        with_fill,
    } = item;
    if with_fill.is_some() {
        return Err(not_supported("ORDER BY ... WITH FILL"));
    }
    if nulls_first.is_some() {
        return Err(not_supported("ORDER BY ... NULLS FIRST/LAST"));
    }
    let ascending = match sort {
        None | Some(ast::OrderBySort::Asc) => true,
        Some(ast::OrderBySort::Desc) => false,
        Some(ast::OrderBySort::Using(_)) => return Err(not_supported("ORDER BY ... USING")),
    };
    let expr = order_expr(expr, output, projected)?;
    Ok(SortKey {
        expr,
        ascending,
        nulls_first: !ascending,
    })
}

fn order_expr(expr: ast::Expr, output: &BindScope, projected: &BindScope) -> EngineResult<Expr> {
    match expr {
        ast::Expr::Value(ast::ValueWithSpan {
            value: ast::Value::Number(n, _),
            ..
        }) => match n.parse::<usize>() {
            Ok(pos) if (1..=output.schema().fields().len()).contains(&pos) => Ok(Expr::Column {
                index: pos - 1,
                name: output.schema().field(pos - 1).name().clone(),
            }),
            _ => Err(EngineError::Bind(format!(
                "ORDER BY position must be a positive integer within range, got {n}"
            ))),
        },
        _ => match bind_expr(expr.clone(), output) {
            Ok(bound_expr) => {
                reject_aggregates(&bound_expr, "ORDER BY")?;
                Ok(bound_expr)
            }
            Err(error)
                if !matches!(&error, EngineError::Bind(msg) if msg.contains("ambiguous"))
                    && bind_expr(expr, projected).is_ok() =>
            {
                Err(not_supported("ORDER BY a column that is not selected"))
            }
            Err(error) => Err(error),
        },
    }
}

pub(super) fn bind_limit(limit_clause: ast::LimitClause) -> EngineResult<(usize, Option<usize>)> {
    match limit_clause {
        ast::LimitClause::LimitOffset {
            limit,
            offset,
            limit_by,
        } => {
            if !limit_by.is_empty() {
                return Err(not_supported("LIMIT BY"));
            }
            let fetch = limit.map(|limit| row_count(limit, "LIMIT")).transpose()?;
            let skip = match offset {
                Some(offset) => row_count(offset.value, "OFFSET")?,
                None => 0,
            };
            Ok((skip, fetch))
        }
        ast::LimitClause::OffsetCommaLimit { .. } => Err(not_supported("LIMIT with a comma")),
    }
}

fn row_count(expr: ast::Expr, clause: &str) -> EngineResult<usize> {
    match expr {
        ast::Expr::Value(ast::ValueWithSpan {
            value: ast::Value::Number(text, _),
            ..
        }) => text.parse::<usize>().map_err(|_| {
            EngineError::Bind(format!(
                "the {clause} clause must be a non-negative integer, got {text}"
            ))
        }),
        other => Err(EngineError::Bind(format!(
            "the {clause} clause must be a non-negative integer, got {other}"
        ))),
    }
}
