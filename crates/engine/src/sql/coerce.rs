//! Type coercion: converting the operands of a comparison or arithmetic to types that fit.
use arrow::datatypes::{DECIMAL128_MAX_SCALE, DataType, Schema};

use crate::error::{EngineError, EngineResult};
use crate::expr::{BinaryOp, Expr, ScalarValue};
use crate::types::{arithmetic_signature, common_type, is_numeric};

pub(super) fn coerce_pair(left: Expr, right: Expr, input: &Schema) -> EngineResult<(Expr, Expr)> {
    let [left, right] = <[Expr; 2]>::try_from(coerce_operands(vec![left, right], input)?)
        .expect("coerce_operands keeps the expression count");
    Ok((left, right))
}

pub(super) fn coerce_to(
    expr: Expr,
    target: &DataType,
    input: &Schema,
    context: &str,
) -> EngineResult<Expr> {
    let from = expr.data_type(input);
    if from == *target {
        return Ok(expr);
    }
    if let Some(casted) = literal_as(&expr, target) {
        return Ok(casted);
    }
    if common_type(&from, target).as_ref() == Some(target) {
        return Ok(convert(expr, &from, target));
    }
    Err(EngineError::Bind(format!(
        "{context} needs {target}, got {expr} of type {from}"
    )))
}

pub(super) fn coerce_operands(exprs: Vec<Expr>, input: &Schema) -> EngineResult<Vec<Expr>> {
    let types: Vec<DataType> = exprs.iter().map(|expr| expr.data_type(input)).collect();
    for target in &types {
        let fitted: Option<Vec<Expr>> = exprs
            .iter()
            .zip(&types)
            .map(|(expr, from)| {
                if from == target {
                    Some(expr.clone())
                } else {
                    literal_as(expr, target)
                }
            })
            .collect();
        if let Some(fitted) = fitted {
            return Ok(fitted);
        }
    }

    let mut common = types[0].clone();
    for (expr, from) in exprs.iter().zip(&types).skip(1) {
        common = common_type(&common, from)
            .ok_or_else(|| cannot_compare(&exprs[0], &common, expr, from))?;
    }
    Ok(exprs
        .into_iter()
        .zip(&types)
        .map(|(expr, from)| convert(expr, from, &common))
        .collect())
}

fn literal_as(expr: &Expr, to: &DataType) -> Option<Expr> {
    match expr {
        Expr::Literal(value) => value.cast_to(to).map(Expr::Literal),
        _ => None,
    }
}

fn convert(expr: Expr, from: &DataType, to: &DataType) -> Expr {
    if from == to {
        return expr;
    }
    literal_as(&expr, to).unwrap_or_else(|| Expr::Cast {
        expr: Box::new(expr),
        to: to.clone(),
    })
}

fn cannot_compare(left: &Expr, l: &DataType, right: &Expr, r: &DataType) -> EngineError {
    EngineError::Bind(format!(
        "cannot compare {left} of type {l} with {right} of type {r}"
    ))
}

pub(super) fn coerce_arithmetic(
    op: BinaryOp,
    left: Expr,
    right: Expr,
    input: &Schema,
) -> EngineResult<(Expr, Expr)> {
    let (l, r) = (left.data_type(input), right.data_type(input));
    if !is_numeric(&l) || !is_numeric(&r) {
        return Err(EngineError::Bind(format!(
            "{op} needs numbers, got {left} of type {l} and {right} of type {r}"
        )));
    }
    let (left, right) = match (&l, &r) {
        (DataType::Decimal128(..), DataType::Decimal128(..)) => (left, right),
        (DataType::Decimal128(..), DataType::Int32 | DataType::Int64) => {
            (left, narrowest_decimal_literal(right))
        }
        (DataType::Int32 | DataType::Int64, DataType::Decimal128(..)) => {
            (narrowest_decimal_literal(left), right)
        }
        _ => coerce_pair(left, right, input)?,
    };
    let (l, r) = (left.data_type(input), right.data_type(input));
    let signature = arithmetic_signature(op, &l, &r).ok_or_else(|| {
        EngineError::Bind(format!(
            "{left} {op} {right} needs more than {DECIMAL128_MAX_SCALE} digits after the decimal point"
        ))
    })?;
    Ok((
        convert(left, &l, &signature.left),
        convert(right, &r, &signature.right),
    ))
}

fn narrowest_decimal_literal(expr: Expr) -> Expr {
    match &expr {
        Expr::Literal(value) => narrowest_decimal(value).map_or(expr, Expr::Literal),
        _ => expr,
    }
}

fn narrowest_decimal(value: &ScalarValue) -> Option<ScalarValue> {
    let n = match value {
        ScalarValue::Int32(n) => i128::from(*n),
        ScalarValue::Int64(n) => i128::from(*n),
        _ => return None,
    };
    let digits = n.unsigned_abs().checked_ilog10().map_or(1, |d| d + 1);
    value.cast_to(&DataType::Decimal128(u8::try_from(digits).ok()?, 0))
}
