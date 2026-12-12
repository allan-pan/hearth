use arrow::datatypes::{Date32Type, IntervalDayTimeType};
use sqlparser::ast::{self, DateTimeField};

use super::bind_expr::bind_expr;
use super::coerce::coerce_to;
use super::{BindScope, not_supported};
use crate::error::{EngineError, EngineResult};
use crate::expr::{Expr, Interval, PositiveNanos, ScalarValue};
use crate::types::{TIMESTAMP_NANOS, is_timestamp_nanos};

const NANOS_PER_MICRO: i64 = 1_000;
const NANOS_PER_MILLI: i64 = 1_000 * NANOS_PER_MICRO;
const NANOS_PER_SECOND: i64 = 1_000 * NANOS_PER_MILLI;
const NANOS_PER_MINUTE: i64 = 60 * NANOS_PER_SECOND;
const NANOS_PER_HOUR: i64 = 60 * NANOS_PER_MINUTE;
const NANOS_PER_DAY: i64 = 24 * NANOS_PER_HOUR;

enum SqlInterval {
    Months(i32),
    Days(i32),
    SubDayNanos(i64),
}

pub(super) fn bind_interval(
    target_expr: ast::Expr,
    subtract: bool,
    interval: ast::Interval,
    input: &BindScope,
) -> EngineResult<Expr> {
    let target = bind_expr(target_expr, input)?;
    if is_timestamp_nanos(&target.data_type(input.schema())) {
        let interval = to_timestamp_interval(parse_sql_interval(&interval, subtract)?)?;
        return Ok(Expr::AddInterval {
            expr: Box::new(target),
            interval,
        });
    }

    let days = match target {
        Expr::Literal(ScalarValue::Date32(days)) => days,
        Expr::Literal(other) => {
            return Err(EngineError::Bind(format!(
                "cannot add an interval to {other}"
            )));
        }
        other => return Err(not_supported(&format!("intervals on {other}"))),
    };
    let shifted = match parse_sql_interval(&interval, subtract)? {
        SqlInterval::Days(d) => {
            Date32Type::add_day_time_opt(days, IntervalDayTimeType::make_value(d, 0))
        }
        SqlInterval::Months(months) => Date32Type::add_year_months_opt(days, months),
        SqlInterval::SubDayNanos(_) => {
            return Err(not_supported(&format!("the interval {interval}")));
        }
    };
    let days =
        shifted.ok_or_else(|| EngineError::Bind("date arithmetic is out of range".to_string()))?;
    Ok(Expr::Literal(ScalarValue::Date32(days)))
}

pub(super) fn bind_time_bucket(
    args: Vec<ast::FunctionArg>,
    input: &BindScope,
) -> EngineResult<Expr> {
    let Ok([interval_arg, ts_arg]) = <[ast::FunctionArg; 2]>::try_from(args) else {
        return Err(EngineError::Bind(
            "time_bucket takes exactly two arguments".to_string(),
        ));
    };
    let (
        ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(interval_expr)),
        ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(ts_expr)),
    ) = (interval_arg, ts_arg)
    else {
        return Err(EngineError::Bind(
            "invalid argument to time_bucket".to_string(),
        ));
    };

    let interval = parse_bucket_interval(interval_expr)?;
    let ts = coerce_to(
        bind_expr(ts_expr, input)?,
        &TIMESTAMP_NANOS,
        input.schema(),
        "time_bucket",
    )?;
    Ok(Expr::TimeBucket {
        interval,
        expr: Box::new(ts),
    })
}

fn parse_bucket_interval(expr: ast::Expr) -> EngineResult<PositiveNanos> {
    let nanos = match expr {
        ast::Expr::Value(ast::ValueWithSpan {
            value: ast::Value::SingleQuotedString(text),
            ..
        }) => parse_duration_shorthand(&text)?,
        ast::Expr::Interval(interval) => {
            match to_timestamp_interval(parse_sql_interval(&interval, false)?)? {
                Interval::Nanos(nanos) => nanos,
                Interval::Months(_) => {
                    return Err(EngineError::Bind(
                        "time_bucket does not support calendar intervals (MONTH/YEAR)".to_string(),
                    ));
                }
            }
        }
        other => {
            return Err(EngineError::Bind(format!(
                "time_bucket interval must be a string literal or INTERVAL, got {other}"
            )));
        }
    };
    PositiveNanos::new(nanos).ok_or_else(|| {
        EngineError::Bind("time_bucket interval must be strictly positive".to_string())
    })
}

#[derive(Clone, Copy)]
enum IntervalUnit {
    Nanosecond,
    Microsecond,
    Millisecond,
    Second,
    Minute,
    Hour,
    Day,
    Month,
    Year,
}

impl IntervalUnit {
    fn from_field(field: &DateTimeField) -> Option<Self> {
        match field {
            DateTimeField::Nanosecond | DateTimeField::Nanoseconds => Some(Self::Nanosecond),
            DateTimeField::Microsecond | DateTimeField::Microseconds => Some(Self::Microsecond),
            DateTimeField::Millisecond | DateTimeField::Milliseconds => Some(Self::Millisecond),
            DateTimeField::Second | DateTimeField::Seconds => Some(Self::Second),
            DateTimeField::Minute | DateTimeField::Minutes => Some(Self::Minute),
            DateTimeField::Hour | DateTimeField::Hours => Some(Self::Hour),
            DateTimeField::Day | DateTimeField::Days => Some(Self::Day),
            DateTimeField::Month | DateTimeField::Months => Some(Self::Month),
            DateTimeField::Year | DateTimeField::Years => Some(Self::Year),
            _ => None,
        }
    }

    fn from_shorthand(unit: &str) -> Option<Self> {
        match unit {
            "ns" => Some(Self::Nanosecond),
            "us" => Some(Self::Microsecond),
            "ms" => Some(Self::Millisecond),
            "s" => Some(Self::Second),
            "m" => Some(Self::Minute),
            "h" => Some(Self::Hour),
            "d" => Some(Self::Day),
            _ => None,
        }
    }

    fn from_sql_name(unit: &str) -> Option<Self> {
        let lower = unit.to_ascii_lowercase();
        Self::from_shorthand(&lower).or(match lower.as_str() {
            "nanosecond" | "nanoseconds" => Some(Self::Nanosecond),
            "microsecond" | "microseconds" => Some(Self::Microsecond),
            "millisecond" | "milliseconds" => Some(Self::Millisecond),
            "second" | "seconds" => Some(Self::Second),
            "minute" | "minutes" => Some(Self::Minute),
            "hour" | "hours" => Some(Self::Hour),
            "day" | "days" => Some(Self::Day),
            "month" | "months" => Some(Self::Month),
            "year" | "years" => Some(Self::Year),
            _ => None,
        })
    }

    fn nanos(self) -> Option<i64> {
        match self {
            Self::Nanosecond => Some(1),
            Self::Microsecond => Some(NANOS_PER_MICRO),
            Self::Millisecond => Some(NANOS_PER_MILLI),
            Self::Second => Some(NANOS_PER_SECOND),
            Self::Minute => Some(NANOS_PER_MINUTE),
            Self::Hour => Some(NANOS_PER_HOUR),
            Self::Day => Some(NANOS_PER_DAY),
            Self::Month | Self::Year => None,
        }
    }
}

fn parse_duration_shorthand(text: &str) -> EngineResult<i64> {
    let invalid = || {
        EngineError::Bind(format!(
            "invalid time_bucket interval '{text}' (expected <positive_int>(ns|us|ms|s|m|h|d))"
        ))
    };
    let split = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    let (digits, unit) = text.split_at(split);
    if digits.is_empty() {
        return Err(invalid());
    }
    let scale = IntervalUnit::from_shorthand(unit)
        .and_then(IntervalUnit::nanos)
        .ok_or_else(invalid)?;
    let amount = digits.parse::<i64>().map_err(|_| invalid())?;
    amount
        .checked_mul(scale)
        .ok_or_else(|| EngineError::Bind(format!("time_bucket interval '{text}' is out of range")))
}

fn to_timestamp_interval(interval: SqlInterval) -> EngineResult<Interval> {
    match interval {
        SqlInterval::Months(months) => Ok(Interval::Months(months)),
        SqlInterval::SubDayNanos(nanos) => Ok(Interval::Nanos(nanos)),
        SqlInterval::Days(days) => i64::from(days)
            .checked_mul(NANOS_PER_DAY)
            .map(Interval::Nanos)
            .ok_or_else(|| EngineError::Bind("interval arithmetic is out of range".to_string())),
    }
}

fn parse_sql_interval(interval: &ast::Interval, subtract: bool) -> EngineResult<SqlInterval> {
    let unsupported = || not_supported(&format!("the interval {interval}"));
    let overflow = || EngineError::Bind("interval arithmetic is out of range".to_string());
    let ast::Interval {
        value,
        leading_field,
        leading_precision,
        last_field,
        fractional_seconds_precision,
    } = interval;
    if leading_precision.is_some() || last_field.is_some() || fractional_seconds_precision.is_some()
    {
        return Err(unsupported());
    }
    let (amount, unit) = match (value.as_ref(), leading_field) {
        (
            ast::Expr::Value(ast::ValueWithSpan {
                value: ast::Value::SingleQuotedString(text) | ast::Value::Number(text, _),
                ..
            }),
            Some(field),
        ) => (
            text.trim().parse::<i64>().map_err(|_| unsupported())?,
            IntervalUnit::from_field(field).ok_or_else(unsupported)?,
        ),
        (
            ast::Expr::Value(ast::ValueWithSpan {
                value: ast::Value::SingleQuotedString(text),
                ..
            }),
            None,
        ) => parse_quoted_interval(text).ok_or_else(unsupported)?,
        _ => return Err(unsupported()),
    };
    let amount = if subtract {
        amount.checked_neg().ok_or_else(overflow)?
    } else {
        amount
    };
    match unit {
        IntervalUnit::Day => i32::try_from(amount)
            .map(SqlInterval::Days)
            .map_err(|_| overflow()),
        IntervalUnit::Month => i32::try_from(amount)
            .map(SqlInterval::Months)
            .map_err(|_| overflow()),
        IntervalUnit::Year => amount
            .checked_mul(12)
            .and_then(|m| i32::try_from(m).ok())
            .map(SqlInterval::Months)
            .ok_or_else(overflow),
        sub_day => amount
            .checked_mul(sub_day.nanos().expect("sub-day unit has nanos"))
            .map(SqlInterval::SubDayNanos)
            .ok_or_else(overflow),
    }
}

fn parse_quoted_interval(text: &str) -> Option<(i64, IntervalUnit)> {
    let mut parts = text.split_whitespace();
    let amount = parts.next()?.parse::<i64>().ok()?;
    let unit = IntervalUnit::from_sql_name(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some((amount, unit))
}
