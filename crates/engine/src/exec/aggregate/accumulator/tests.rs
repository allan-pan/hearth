use arrow::datatypes::Field;

use super::*;
use crate::expr::Expr;

fn schema_of(data_type: DataType) -> Schema {
    Schema::new(vec![Field::new("x", data_type, true)])
}

fn call(func: AggFunc) -> AggExpr {
    AggExpr::Call {
        func,
        expr: Expr::Column {
            index: 0,
            name: "x".into(),
        },
    }
}

#[test]
fn count_all_and_count_with_nulls_and_scalars() {
    let schema = schema_of(DataType::Int64);
    let mut count_all = Accumulator::new(&AggExpr::CountAll, &schema).unwrap();
    let mut count = Accumulator::new(&call(AggFunc::Count), &schema).unwrap();
    count_all.resize(3);
    count.resize(3);

    let arr = ColumnarValue::Array(Arc::new(Int64Array::from(vec![
        Some(10),
        None,
        None,
        Some(20),
    ])));
    let gids = [0, 0, 1, 2];
    count_all.update_batch(None, &gids).unwrap();
    count.update_batch(Some(&arr), &gids).unwrap();

    let non_null_scalar = ColumnarValue::Scalar(Arc::new(Int64Array::from(vec![Some(1)])));
    let null_scalar = ColumnarValue::Scalar(Arc::new(Int64Array::from(vec![None::<i64>])));
    count.update_batch(Some(&non_null_scalar), &[2]).unwrap();
    count.update_batch(Some(&null_scalar), &[1]).unwrap();

    assert_eq!(
        count_all
            .finalize()
            .unwrap()
            .as_primitive::<Int64Type>()
            .values(),
        &[2, 1, 1]
    );
    assert_eq!(
        count
            .finalize()
            .unwrap()
            .as_primitive::<Int64Type>()
            .values(),
        &[1, 0, 2]
    );
}

#[test]
fn sum_int32_int64_float64_and_decimal128() {
    let mut sum_i32 = Accumulator::new(&call(AggFunc::Sum), &schema_of(DataType::Int32)).unwrap();
    sum_i32.resize(2);
    let arr = ColumnarValue::Array(Arc::new(Int32Array::from(vec![Some(5), None, Some(7)])));
    sum_i32.update_batch(Some(&arr), &[0, 1, 0]).unwrap();
    let out = sum_i32.finalize().unwrap();
    let out = out.as_primitive::<Int64Type>();
    assert_eq!(out.value(0), 12);
    assert!(out.is_null(1));

    let mut sum_f64 = Accumulator::new(&call(AggFunc::Sum), &schema_of(DataType::Float64)).unwrap();
    sum_f64.resize(2);
    let arr = ColumnarValue::Array(Arc::new(Float64Array::from(vec![
        Some(1.5),
        Some(2.25),
        None,
    ])));
    sum_f64.update_batch(Some(&arr), &[0, 0, 1]).unwrap();
    let out = sum_f64.finalize().unwrap();
    let out = out.as_primitive::<Float64Type>();
    assert_eq!(out.value(0), 3.75);
    assert!(out.is_null(1));

    let mut sum_dec =
        Accumulator::new(&call(AggFunc::Sum), &schema_of(DataType::Decimal128(10, 2))).unwrap();
    sum_dec.resize(2);
    let arr = ColumnarValue::Array(Arc::new(
        Decimal128Array::from(vec![Some(1050), Some(250), None])
            .with_precision_and_scale(10, 2)
            .unwrap(),
    ));
    sum_dec.update_batch(Some(&arr), &[0, 0, 1]).unwrap();
    let out = sum_dec.finalize().unwrap();
    assert_eq!(out.data_type(), &DataType::Decimal128(38, 2));
    let out = out.as_primitive::<Decimal128Type>();
    assert_eq!(out.value(0), 1300);
    assert!(out.is_null(1));
}

#[test]
fn sum_and_avg_overflow_return_execution_error() {
    let mut sum_i64 = Accumulator::new(&call(AggFunc::Sum), &schema_of(DataType::Int64)).unwrap();
    sum_i64.resize(1);
    let arr = ColumnarValue::Array(Arc::new(Int64Array::from(vec![i64::MAX, 1])));
    assert!(matches!(
        sum_i64.update_single(Some(&arr), 2),
        Err(EngineError::Execution(_))
    ));

    let max_38: i128 = 10_i128.pow(38) - 1;
    let mut sum_dec =
        Accumulator::new(&call(AggFunc::Sum), &schema_of(DataType::Decimal128(38, 0))).unwrap();
    sum_dec.resize(1);
    let arr = ColumnarValue::Array(Arc::new(
        Decimal128Array::from(vec![max_38, 1])
            .with_precision_and_scale(38, 0)
            .unwrap(),
    ));
    assert!(matches!(
        sum_dec.update_single(Some(&arr), 2),
        Err(EngineError::Execution(_))
    ));

    let mut avg_dec =
        Accumulator::new(&call(AggFunc::Avg), &schema_of(DataType::Decimal128(38, 0))).unwrap();
    avg_dec.resize(1);
    let arr = ColumnarValue::Array(Arc::new(
        Decimal128Array::from(vec![max_38, max_38])
            .with_precision_and_scale(38, 0)
            .unwrap(),
    ));
    assert!(matches!(
        avg_dec.update_single(Some(&arr), 2),
        Err(EngineError::Execution(_))
    ));
}

#[test]
fn avg_int_float_and_decimal_precision() {
    let mut avg_i64 = Accumulator::new(&call(AggFunc::Avg), &schema_of(DataType::Int64)).unwrap();
    avg_i64.resize(2);
    let arr = ColumnarValue::Array(Arc::new(Int64Array::from(vec![
        Some(i64::MAX),
        Some(i64::MAX),
        None,
    ])));
    avg_i64.update_batch(Some(&arr), &[0, 0, 1]).unwrap();
    let out = avg_i64.finalize().unwrap();
    let out = out.as_primitive::<Float64Type>();
    assert_eq!(out.value(0), i64::MAX as f64);
    assert!(out.is_null(1));

    let mut avg_dec =
        Accumulator::new(&call(AggFunc::Avg), &schema_of(DataType::Decimal128(10, 2))).unwrap();
    avg_dec.resize(1);
    let arr = ColumnarValue::Array(Arc::new(
        Decimal128Array::from(vec![100, 200, 300])
            .with_precision_and_scale(10, 2)
            .unwrap(),
    ));
    avg_dec.update_single(Some(&arr), 3).unwrap();
    let out = avg_dec.finalize().unwrap();
    assert_eq!(out.as_primitive::<Float64Type>().value(0), 2.0);
}

#[test]
fn min_and_max_across_all_types_including_float_nan() {
    let mut min_f = Accumulator::new(&call(AggFunc::Min), &schema_of(DataType::Float64)).unwrap();
    let mut max_f = Accumulator::new(&call(AggFunc::Max), &schema_of(DataType::Float64)).unwrap();
    min_f.resize(1);
    max_f.resize(1);
    let arr = ColumnarValue::Array(Arc::new(Float64Array::from(vec![1.0, f64::NAN, -2.5])));
    min_f.update_single(Some(&arr), 3).unwrap();
    max_f.update_single(Some(&arr), 3).unwrap();
    assert_eq!(
        min_f
            .finalize()
            .unwrap()
            .as_primitive::<Float64Type>()
            .value(0),
        -2.5
    );
    assert!(
        max_f
            .finalize()
            .unwrap()
            .as_primitive::<Float64Type>()
            .value(0)
            .is_nan()
    );

    let mut min_s = Accumulator::new(&call(AggFunc::Min), &schema_of(DataType::Utf8View)).unwrap();
    let mut max_s = Accumulator::new(&call(AggFunc::Max), &schema_of(DataType::Utf8View)).unwrap();
    min_s.resize(2);
    max_s.resize(2);
    let arr = ColumnarValue::Array(Arc::new(StringViewArray::from(vec![
        Some("banana"),
        Some("apple"),
        None,
    ])));
    min_s.update_batch(Some(&arr), &[0, 0, 1]).unwrap();
    max_s.update_batch(Some(&arr), &[0, 0, 1]).unwrap();
    let out_min = min_s.finalize().unwrap();
    let out_max = max_s.finalize().unwrap();
    assert_eq!(out_min.as_string_view().value(0), "apple");
    assert!(out_min.is_null(1));
    assert_eq!(out_max.as_string_view().value(0), "banana");
    assert!(out_max.is_null(1));

    let mut min_b = Accumulator::new(&call(AggFunc::Min), &schema_of(DataType::Boolean)).unwrap();
    let mut max_b = Accumulator::new(&call(AggFunc::Max), &schema_of(DataType::Boolean)).unwrap();
    min_b.resize(1);
    max_b.resize(1);
    let arr = ColumnarValue::Array(Arc::new(BooleanArray::from(vec![true, false, true])));
    min_b.update_single(Some(&arr), 3).unwrap();
    max_b.update_single(Some(&arr), 3).unwrap();
    assert!(!min_b.finalize().unwrap().as_boolean().value(0));
    assert!(max_b.finalize().unwrap().as_boolean().value(0));

    let mut min_d = Accumulator::new(&call(AggFunc::Min), &schema_of(DataType::Date32)).unwrap();
    min_d.resize(1);
    let arr = ColumnarValue::Array(Arc::new(Date32Array::from(vec![200, 100, 300])));
    min_d.update_single(Some(&arr), 3).unwrap();
    assert_eq!(
        min_d
            .finalize()
            .unwrap()
            .as_primitive::<Date32Type>()
            .value(0),
        100
    );
}

#[test]
fn update_single_matches_update_batch_with_scalar_and_array() {
    let schema = schema_of(DataType::Int64);
    let scalar = ColumnarValue::Scalar(Arc::new(Int64Array::from(vec![3])));
    let mut single = Accumulator::new(&call(AggFunc::Sum), &schema).unwrap();
    let mut batch = Accumulator::new(&call(AggFunc::Sum), &schema).unwrap();
    single.resize(1);
    batch.resize(1);

    single.update_single(Some(&scalar), 4).unwrap();
    batch.update_batch(Some(&scalar), &[0, 0, 0, 0]).unwrap();

    assert_eq!(
        single
            .finalize()
            .unwrap()
            .as_primitive::<Int64Type>()
            .value(0),
        batch
            .finalize()
            .unwrap()
            .as_primitive::<Int64Type>()
            .value(0)
    );
}

#[test]
fn merge_from_combines_groups_checks_overflow_and_rejects_mismatched_scale() {
    let schema = schema_of(DataType::Int64);
    let mut target = Accumulator::new(&call(AggFunc::Sum), &schema).unwrap();
    let mut source = Accumulator::new(&call(AggFunc::Sum), &schema).unwrap();
    target.resize(3);
    source.resize(3);

    let target_arr = ColumnarValue::Array(Arc::new(Int64Array::from(vec![Some(10), None])));
    target.update_batch(Some(&target_arr), &[0, 1]).unwrap();

    let source_arr =
        ColumnarValue::Array(Arc::new(Int64Array::from(vec![Some(5), Some(20), None])));
    source.update_batch(Some(&source_arr), &[0, 1, 2]).unwrap();

    target.merge_from(source, &[0, 1, 2]).unwrap();
    let out = target.finalize().unwrap();
    let out = out.as_primitive::<Int64Type>();
    assert_eq!(out.value(0), 15);
    assert_eq!(out.value(1), 20);
    assert!(out.is_null(2));

    let mut left = Accumulator::new(&call(AggFunc::Sum), &schema).unwrap();
    let mut right = Accumulator::new(&call(AggFunc::Sum), &schema).unwrap();
    left.resize(1);
    right.resize(1);
    left.update_single(
        Some(&ColumnarValue::Scalar(Arc::new(Int64Array::from(vec![
            i64::MAX,
        ])))),
        1,
    )
    .unwrap();
    right
        .update_single(
            Some(&ColumnarValue::Scalar(Arc::new(Int64Array::from(vec![1])))),
            1,
        )
        .unwrap();
    assert!(matches!(
        left.merge_from(right, &[0]),
        Err(EngineError::Execution(_))
    ));

    let mut scale2 =
        Accumulator::new(&call(AggFunc::Sum), &schema_of(DataType::Decimal128(10, 2))).unwrap();
    let scale4 =
        Accumulator::new(&call(AggFunc::Sum), &schema_of(DataType::Decimal128(10, 4))).unwrap();
    assert!(matches!(
        scale2.merge_from(scale4, &[]),
        Err(EngineError::Execution(_))
    ));
}

#[test]
fn min_and_max_handle_timestamp_nanos_with_nulls_pre_epoch_and_merge() {
    let schema = schema_of(crate::types::TIMESTAMP_NANOS);
    let mut min_a = Accumulator::new(&call(AggFunc::Min), &schema).unwrap();
    let mut min_b = Accumulator::new(&call(AggFunc::Min), &schema).unwrap();
    let mut max_a = Accumulator::new(&call(AggFunc::Max), &schema).unwrap();
    min_a.resize(2);
    min_b.resize(2);
    max_a.resize(2);

    let batch_a = ColumnarValue::Array(Arc::new(TimestampNanosecondArray::from(vec![
        Some(1_000),
        None,
        Some(-500),
    ])));
    let batch_b = ColumnarValue::Array(Arc::new(TimestampNanosecondArray::from(vec![
        Some(-2_000),
        Some(5_000),
    ])));
    min_a.update_batch(Some(&batch_a), &[0, 1, 0]).unwrap();
    min_b.update_batch(Some(&batch_b), &[0, 1]).unwrap();
    min_a.merge_from(min_b, &[0, 1]).unwrap();

    max_a.update_batch(Some(&batch_a), &[0, 1, 0]).unwrap();

    let min_out = min_a.finalize().unwrap();
    let min_out = min_out.as_primitive::<TimestampNanosecondType>();
    assert_eq!(min_out.value(0), -2_000);
    assert_eq!(min_out.value(1), 5_000);

    let max_out = max_a.finalize().unwrap();
    let max_out = max_out.as_primitive::<TimestampNanosecondType>();
    assert_eq!(max_out.value(0), 1_000);
    assert!(max_out.is_null(1));
}
