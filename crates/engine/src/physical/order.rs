use arrow::datatypes::Schema;
use storage::ordered::SplitAlignment;
use storage::table::Snapshot;

use crate::exec::{StreamingAggMode, StreamingAsofMode};
use crate::expr::{Expr, PositiveNanos, SortKey};
use crate::logical::{AsofJoin, AsofMatchOp, LogicalPlan, aggregate_schema};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyOrigin {
    Exact,
    TimeBucket(PositiveNanos),
    Unaligned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequiredAlignment {
    Split(SplitAlignment),
    SingleWorkerOnly,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderKey {
    pub expr: Expr,
    pub aliases: Vec<Expr>,
    pub coarsened: Vec<(Expr, KeyOrigin)>,
    pub ascending: bool,
    pub nulls_first: bool,
    pub non_null: bool,
    pub origin: KeyOrigin,
}

impl OrderKey {
    fn asc_nulls_last(expr: Expr, non_null: bool) -> Self {
        Self {
            expr,
            aliases: Vec::new(),
            coarsened: Vec::new(),
            ascending: true,
            nulls_first: false,
            non_null,
            origin: KeyOrigin::Exact,
        }
    }

    fn from_sort_key(key: &SortKey, schema: &Schema) -> Self {
        Self {
            expr: key.expr.clone(),
            aliases: Vec::new(),
            coarsened: Vec::new(),
            ascending: key.ascending,
            nulls_first: key.nulls_first,
            non_null: !key.expr.nullable(schema),
            origin: KeyOrigin::Exact,
        }
    }

    fn with_mapped_expr(&self, expr: Expr, origin: KeyOrigin) -> Self {
        Self {
            expr,
            aliases: Vec::new(),
            coarsened: Vec::new(),
            ascending: self.ascending,
            nulls_first: self.nulls_first,
            non_null: self.non_null,
            origin,
        }
    }

    fn matches_exact(&self, target: &Expr) -> bool {
        self.expr.eq_ignoring_column_names(target)
            || self
                .aliases
                .iter()
                .any(|a| a.eq_ignoring_column_names(target))
    }

    fn find_coarsened(&self, target: &Expr) -> Option<KeyOrigin> {
        self.coarsened
            .iter()
            .find(|(c, _)| c.eq_ignoring_column_names(target))
            .map(|(_, origin)| *origin)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Ordering {
    pub keys: Vec<OrderKey>,
}

pub struct StreamingAggPlan {
    pub mode: StreamingAggMode,
    pub required_alignment: RequiredAlignment,
    pub output_order: Ordering,
}

pub struct StreamingAsofPlan {
    pub mode: StreamingAsofMode,
    pub left_keys: Vec<Expr>,
    pub right_keys: Vec<Expr>,
}

struct ExprMatch {
    origin: KeyOrigin,
    injective: bool,
}

impl Ordering {
    pub fn from_sort_keys(keys: &[SortKey], schema: &Schema) -> Self {
        Self {
            keys: keys
                .iter()
                .map(|k| OrderKey::from_sort_key(k, schema))
                .collect(),
        }
    }

    pub fn satisfies(&self, required: &[SortKey]) -> bool {
        if self.keys.len() < required.len() {
            return false;
        }
        for (i, req) in required.iter().enumerate() {
            let provided = &self.keys[i];
            if provided.ascending != req.ascending {
                return false;
            }
            if !provided.non_null && provided.nulls_first != req.nulls_first {
                return false;
            }
            let Some(m) = match_projected_key(provided, &req.expr) else {
                return false;
            };
            if !m.injective {
                return i + 1 == required.len();
            }
        }
        true
    }

    pub fn project(&self, exprs: &[(Expr, String)]) -> Self {
        let mut out = Vec::new();
        for key in &self.keys {
            let mut exact_matches: Vec<(Expr, KeyOrigin)> = Vec::new();
            let mut coarsened_matches: Vec<(Expr, KeyOrigin)> = Vec::new();

            for (out_idx, (e, alias)) in exprs.iter().enumerate() {
                let Some(m) = match_evaluating_expr(key, e) else {
                    continue;
                };
                let col = Expr::Column {
                    index: out_idx,
                    name: alias.clone(),
                };
                if m.injective {
                    exact_matches.push((col, m.origin));
                } else {
                    coarsened_matches.push((col, m.origin));
                }
            }

            if !exact_matches.is_empty() {
                let mut exact_iter = exact_matches.into_iter();
                let (primary, origin) = exact_iter.next().expect("non-empty exact_matches");
                let mut next_key = key.with_mapped_expr(primary, origin);
                next_key.aliases = exact_iter.map(|(col, _)| col).collect();
                next_key.coarsened = coarsened_matches;
                out.push(next_key);
                continue;
            }

            if !coarsened_matches.is_empty() {
                let mut coarse_iter = coarsened_matches.into_iter();
                let (primary, origin) = coarse_iter.next().expect("non-empty coarsened_matches");
                let mut next_key = key.with_mapped_expr(primary, origin);
                next_key.coarsened = coarse_iter.collect();
                out.push(next_key);
            }
            break;
        }
        Self { keys: out }
    }
}

pub fn scan_ordering(snapshot: &Snapshot, projection: Option<&[usize]>) -> Ordering {
    if snapshot.sort_key.is_empty() {
        return Ordering::default();
    }
    let mut keys = Vec::new();
    for col_name in snapshot.sort_key.iter() {
        let Ok(schema_idx) = snapshot.schema.index_of(col_name) else {
            break;
        };
        let out_idx = match projection {
            Some(indices) => match indices.iter().position(|&idx| idx == schema_idx) {
                Some(pos) => pos,
                None => break,
            },
            None => schema_idx,
        };
        let field = snapshot.schema.field(schema_idx);
        keys.push(OrderKey::asc_nulls_last(
            Expr::Column {
                index: out_idx,
                name: field.name().clone(),
            },
            !field.is_nullable(),
        ));
    }
    Ordering { keys }
}

pub fn match_streaming_aggregate(
    input_order: &Ordering,
    group_by: &[Expr],
    agg_schema: &Schema,
) -> Option<StreamingAggPlan> {
    if group_by.is_empty() || input_order.keys.is_empty() {
        return None;
    }

    let mut matched_positions: Vec<usize> = Vec::new();
    let mut output_keys: Vec<OrderKey> = Vec::new();
    let mut required_alignment = RequiredAlignment::SingleWorkerOnly;

    for key in &input_order.keys {
        let Some((pos, m)) = find_best_match(
            key,
            (0..group_by.len())
                .filter(|pos| !matched_positions.contains(pos))
                .map(|pos| (pos, &group_by[pos])),
        ) else {
            break;
        };
        if matched_positions.is_empty() {
            required_alignment = match m.origin {
                KeyOrigin::Exact => RequiredAlignment::Split(SplitAlignment::Exact),
                KeyOrigin::TimeBucket(interval) => {
                    RequiredAlignment::Split(SplitAlignment::TimeBucketNanos(interval.as_nanos()))
                }
                KeyOrigin::Unaligned => RequiredAlignment::SingleWorkerOnly,
            };
        }
        matched_positions.push(pos);
        output_keys.push(key.with_mapped_expr(
            Expr::Column {
                index: pos,
                name: agg_schema.field(pos).name().clone(),
            },
            m.origin,
        ));
        if !m.injective {
            break;
        }
    }

    if matched_positions.is_empty() {
        return None;
    }

    let mode = if matched_positions.len() == group_by.len() {
        StreamingAggMode::FullKey
    } else {
        StreamingAggMode::PrefixHash {
            prefix_positions: matched_positions,
        }
    };

    Some(StreamingAggPlan {
        mode,
        required_alignment,
        output_order: Ordering { keys: output_keys },
    })
}

pub fn match_streaming_asof(
    left_order: &Ordering,
    right_order: &Ordering,
    join: &AsofJoin,
) -> Option<StreamingAsofPlan> {
    match_asof_key_and_time(left_order, right_order, join)
        .or_else(|| match_asof_time_only(left_order, right_order, join))
}

fn match_asof_key_and_time(
    left_order: &Ordering,
    right_order: &Ordering,
    join: &AsofJoin,
) -> Option<StreamingAsofPlan> {
    let eq_len = join.eq_keys.len();
    if left_order.keys.len() <= eq_len || right_order.keys.len() <= eq_len {
        return None;
    }

    let mut used = vec![false; eq_len];
    let mut ordered_left = Vec::with_capacity(eq_len);
    let mut ordered_right = Vec::with_capacity(eq_len);

    for k in 0..eq_len {
        let lk_ord = &left_order.keys[k];
        let rk_ord = &right_order.keys[k];
        if !is_asc_nulls_last(lk_ord) || !is_asc_nulls_last(rk_ord) {
            return None;
        }
        let (idx, (le, re)) = join.eq_keys.iter().enumerate().find(|(idx, (le, re))| {
            !used[*idx] && lk_ord.matches_exact(le) && rk_ord.matches_exact(re)
        })?;
        used[idx] = true;
        ordered_left.push(le.clone());
        ordered_right.push(re.clone());
    }

    let lts_ord = &left_order.keys[eq_len];
    let rts_ord = &right_order.keys[eq_len];
    if is_asc_nulls_last(lts_ord)
        && is_asc_nulls_last(rts_ord)
        && lts_ord.matches_exact(&join.left_timestamp)
        && rts_ord.matches_exact(&join.right_timestamp)
    {
        return Some(StreamingAsofPlan {
            mode: StreamingAsofMode::KeyAndTime,
            left_keys: ordered_left,
            right_keys: ordered_right,
        });
    }
    None
}

fn match_asof_time_only(
    left_order: &Ordering,
    right_order: &Ordering,
    join: &AsofJoin,
) -> Option<StreamingAsofPlan> {
    if join.eq_keys.is_empty() || !matches!(join.match_op, AsofMatchOp::GtEq | AsofMatchOp::Gt) {
        return None;
    }
    let (Some(lts_ord), Some(rts_ord)) = (left_order.keys.first(), right_order.keys.first()) else {
        return None;
    };
    if is_asc_nulls_last(lts_ord)
        && is_asc_nulls_last(rts_ord)
        && lts_ord.matches_exact(&join.left_timestamp)
        && rts_ord.matches_exact(&join.right_timestamp)
    {
        let (left_keys, right_keys) = join.eq_keys.iter().cloned().unzip();
        return Some(StreamingAsofPlan {
            mode: StreamingAsofMode::TimeOnly,
            left_keys,
            right_keys,
        });
    }
    None
}

pub fn potential_ordering(logical: &LogicalPlan) -> Ordering {
    match logical {
        LogicalPlan::Scan {
            snapshot,
            projection,
            ..
        } => scan_ordering(snapshot, projection.as_deref()),
        LogicalPlan::Filter { input, .. } => potential_ordering(input),
        LogicalPlan::Project { input, exprs } => potential_ordering(input).project(exprs),
        LogicalPlan::Limit { fetch: Some(0), .. } => Ordering::default(),
        LogicalPlan::Limit { input, .. } => potential_ordering(input),
        LogicalPlan::Sort { input, keys } => {
            let input_order = potential_ordering(input);
            if input_order.satisfies(keys) {
                input_order
            } else {
                Ordering::from_sort_keys(keys, &input.schema())
            }
        }
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggregates,
        } => {
            if group_by.is_empty() {
                return Ordering::default();
            }
            let input_order = potential_ordering(input);
            let agg_schema = aggregate_schema(&input.schema(), group_by, aggregates);
            match_streaming_aggregate(&input_order, group_by, &agg_schema)
                .filter(|plan| matches!(plan.required_alignment, RequiredAlignment::Split(_)))
                .map(|plan| plan.output_order)
                .unwrap_or_default()
        }
        LogicalPlan::AsofJoin(join) => potential_ordering(&join.left),
        LogicalPlan::Join(_) => Ordering::default(),
    }
}

fn is_asc_nulls_last(key: &OrderKey) -> bool {
    key.ascending && (key.non_null || !key.nulls_first)
}

fn coarsen_origin(origin: KeyOrigin, bucket: PositiveNanos) -> KeyOrigin {
    match origin {
        KeyOrigin::Exact => KeyOrigin::TimeBucket(bucket),
        KeyOrigin::TimeBucket(inner) if bucket.as_nanos() % inner.as_nanos() == 0 => {
            KeyOrigin::TimeBucket(bucket)
        }
        KeyOrigin::TimeBucket(inner) if inner.as_nanos() % bucket.as_nanos() == 0 => {
            KeyOrigin::TimeBucket(inner)
        }
        KeyOrigin::TimeBucket(_) | KeyOrigin::Unaligned => KeyOrigin::Unaligned,
    }
}

fn match_projected_key(key: &OrderKey, target: &Expr) -> Option<ExprMatch> {
    if key.matches_exact(target) {
        return Some(ExprMatch {
            origin: key.origin,
            injective: true,
        });
    }
    key.find_coarsened(target).map(|origin| ExprMatch {
        origin,
        injective: false,
    })
}

fn match_evaluating_expr(key: &OrderKey, target: &Expr) -> Option<ExprMatch> {
    if let Some(m) = match_projected_key(key, target) {
        return Some(m);
    }
    if let Expr::TimeBucket { interval, expr } = target {
        if key.matches_exact(expr) {
            return Some(ExprMatch {
                origin: coarsen_origin(key.origin, *interval),
                injective: false,
            });
        }
        if let Some(origin) = key.find_coarsened(expr) {
            return Some(ExprMatch {
                origin: coarsen_origin(origin, *interval),
                injective: false,
            });
        }
    }
    None
}

fn find_best_match<'a, I>(key: &OrderKey, candidates: I) -> Option<(usize, ExprMatch)>
where
    I: IntoIterator<Item = (usize, &'a Expr)>,
{
    let mut bucket_match: Option<(usize, ExprMatch)> = None;
    for (idx, expr) in candidates {
        let Some(m) = match_evaluating_expr(key, expr) else {
            continue;
        };
        if m.injective {
            return Some((idx, m));
        }
        if bucket_match.is_none() {
            bucket_match = Some((idx, m));
        }
    }
    bucket_match
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::expr::PositiveNanos;
    use crate::logical::AsofJoinType;
    use crate::types::TIMESTAMP_NANOS;

    fn col(index: usize, name: &str) -> Expr {
        Expr::Column {
            index,
            name: name.into(),
        }
    }

    fn asc_key(index: usize, name: &str, non_null: bool) -> OrderKey {
        OrderKey::asc_nulls_last(col(index, name), non_null)
    }

    #[test]
    fn satisfies_handles_projected_time_bucket_and_rejects_unprojected_or_mismatched_keys() {
        let minute = PositiveNanos::new(60_000_000_000).unwrap();
        let sym_ts = Ordering {
            keys: vec![asc_key(0, "sym", false), asc_key(1, "ts", true)],
        };

        let projected = sym_ts.project(&[
            (col(0, "sym"), "sym".into()),
            (
                Expr::TimeBucket {
                    interval: minute,
                    expr: Box::new(col(1, "ts")),
                },
                "bucket".into(),
            ),
        ]);
        assert!(projected.satisfies(&[
            SortKey {
                expr: col(0, "s_alias"),
                ascending: true,
                nulls_first: false,
            },
            SortKey {
                expr: col(1, "bucket"),
                ascending: true,
                nulls_first: true,
            },
        ]));

        assert!(!sym_ts.satisfies(&[
            SortKey {
                expr: col(0, "sym"),
                ascending: true,
                nulls_first: false,
            },
            SortKey {
                expr: Expr::TimeBucket {
                    interval: minute,
                    expr: Box::new(col(1, "ts")),
                },
                ascending: true,
                nulls_first: false,
            },
        ]));

        assert!(!sym_ts.satisfies(&[SortKey {
            expr: col(0, "sym"),
            ascending: true,
            nulls_first: true,
        }]));

        let ts_sym = Ordering {
            keys: vec![asc_key(1, "ts", true), asc_key(0, "sym", true)],
        };
        let ts_bucket_proj = ts_sym.project(&[
            (
                Expr::TimeBucket {
                    interval: minute,
                    expr: Box::new(col(1, "ts")),
                },
                "bucket".into(),
            ),
            (col(0, "sym"), "sym".into()),
        ]);
        assert!(!ts_bucket_proj.satisfies(&[
            SortKey {
                expr: col(0, "bucket"),
                ascending: true,
                nulls_first: false,
            },
            SortKey {
                expr: col(1, "sym"),
                ascending: true,
                nulls_first: false,
            },
        ]));
    }

    #[test]
    fn match_streaming_aggregate_handles_permutations_and_prefix_hash_alignment() {
        let minute = PositiveNanos::new(60_000_000_000).unwrap();
        let bucket = Expr::TimeBucket {
            interval: minute,
            expr: Box::new(col(1, "ts")),
        };

        let agg_schema = Schema::new(vec![
            Field::new("bucket", TIMESTAMP_NANOS, false),
            Field::new("sym", DataType::Utf8View, false),
        ]);
        let sym_ts = Ordering {
            keys: vec![asc_key(0, "sym", true), asc_key(1, "ts", true)],
        };
        let plan =
            match_streaming_aggregate(&sym_ts, &[bucket.clone(), col(0, "sym")], &agg_schema)
                .unwrap();
        assert_eq!(plan.mode, StreamingAggMode::FullKey);
        assert_eq!(
            plan.required_alignment,
            RequiredAlignment::Split(SplitAlignment::Exact)
        );
        assert_eq!(plan.output_order.keys.len(), 2);
        assert!(
            plan.output_order.keys[0]
                .expr
                .eq_ignoring_column_names(&col(1, "sym"))
        );
        assert!(
            plan.output_order.keys[1]
                .expr
                .eq_ignoring_column_names(&col(0, "bucket"))
        );

        let ts_only = Ordering {
            keys: vec![asc_key(1, "ts", true)],
        };
        let prefix_plan =
            match_streaming_aggregate(&ts_only, &[bucket, col(0, "sym")], &agg_schema).unwrap();
        assert_eq!(
            prefix_plan.mode,
            StreamingAggMode::PrefixHash {
                prefix_positions: vec![0]
            }
        );
        assert_eq!(
            prefix_plan.required_alignment,
            RequiredAlignment::Split(SplitAlignment::TimeBucketNanos(60_000_000_000))
        );
        assert_eq!(prefix_plan.output_order.keys.len(), 1);
    }

    #[test]
    fn project_and_nested_time_bucket_track_key_origin_alignment() {
        let m1 = PositiveNanos::new(60_000_000_000).unwrap();
        let m2 = PositiveNanos::new(120_000_000_000).unwrap();
        let m3 = PositiveNanos::new(180_000_000_000).unwrap();
        let m4 = PositiveNanos::new(240_000_000_000).unwrap();

        let ts_ord = Ordering {
            keys: vec![asc_key(0, "ts", true)],
        };
        let projected_2m = ts_ord.project(&[(
            Expr::TimeBucket {
                interval: m2,
                expr: Box::new(col(0, "ts")),
            },
            "b2".into(),
        )]);
        assert_eq!(projected_2m.keys[0].origin, KeyOrigin::TimeBucket(m2));

        let agg_schema = Schema::new(vec![Field::new("b", TIMESTAMP_NANOS, false)]);

        let exact_plan =
            match_streaming_aggregate(&projected_2m, &[col(0, "b2")], &agg_schema).unwrap();
        assert_eq!(
            exact_plan.required_alignment,
            RequiredAlignment::Split(SplitAlignment::TimeBucketNanos(m2.as_nanos()))
        );

        let div_plan = match_streaming_aggregate(
            &projected_2m,
            &[Expr::TimeBucket {
                interval: m4,
                expr: Box::new(col(0, "b2")),
            }],
            &agg_schema,
        )
        .unwrap();
        assert_eq!(
            div_plan.required_alignment,
            RequiredAlignment::Split(SplitAlignment::TimeBucketNanos(m4.as_nanos()))
        );

        let finer_plan = match_streaming_aggregate(
            &projected_2m,
            &[Expr::TimeBucket {
                interval: m1,
                expr: Box::new(col(0, "b2")),
            }],
            &agg_schema,
        )
        .unwrap();
        assert_eq!(
            finer_plan.required_alignment,
            RequiredAlignment::Split(SplitAlignment::TimeBucketNanos(m2.as_nanos()))
        );

        let unaligned_plan = match_streaming_aggregate(
            &projected_2m,
            &[Expr::TimeBucket {
                interval: m3,
                expr: Box::new(col(0, "b2")),
            }],
            &agg_schema,
        )
        .unwrap();
        assert_eq!(
            unaligned_plan.required_alignment,
            RequiredAlignment::SingleWorkerOnly
        );
    }

    #[test]
    fn project_preserves_aliases_and_coarsened_buckets_alongside_raw_keys() {
        let m1 = PositiveNanos::new(60_000_000_000).unwrap();
        let m5 = PositiveNanos::new(300_000_000_000).unwrap();

        let sym_ts = Ordering {
            keys: vec![asc_key(0, "sym", true), asc_key(1, "ts", true)],
        };
        let projected = sym_ts.project(&[
            (col(0, "sym"), "s1".into()),
            (col(0, "sym"), "s2".into()),
            (
                Expr::TimeBucket {
                    interval: m1,
                    expr: Box::new(col(1, "ts")),
                },
                "b1".into(),
            ),
            (col(1, "ts"), "ts".into()),
            (
                Expr::TimeBucket {
                    interval: m5,
                    expr: Box::new(col(1, "ts")),
                },
                "b5".into(),
            ),
        ]);

        assert!(projected.satisfies(&[
            SortKey {
                expr: col(1, "s2"),
                ascending: true,
                nulls_first: false,
            },
            SortKey {
                expr: col(2, "b1"),
                ascending: true,
                nulls_first: false,
            },
        ]));
        assert!(projected.satisfies(&[
            SortKey {
                expr: col(0, "s1"),
                ascending: true,
                nulls_first: false,
            },
            SortKey {
                expr: col(4, "b5"),
                ascending: true,
                nulls_first: false,
            },
        ]));
    }

    #[test]
    fn scan_ordering_stops_when_leading_sort_key_is_unprojected() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("sym", DataType::Utf8View, false),
            Field::new("ts", TIMESTAMP_NANOS, false),
            Field::new("price", DataType::Int64, false),
        ]));
        let mut snap = Snapshot::empty(schema);
        snap.sort_key = Arc::from(["sym".to_owned(), "ts".to_owned()]);

        assert!(scan_ordering(&snap, Some(&[1, 2])).keys.is_empty());
        let ord = scan_ordering(&snap, Some(&[2, 0]));
        assert_eq!(ord.keys.len(), 1);
        assert!(ord.keys[0].expr.eq_ignoring_column_names(&col(1, "sym")));
    }

    #[test]
    fn match_streaming_asof_and_potential_ordering_cover_modes_and_sort_keys() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("sym", DataType::Utf8View, false),
            Field::new("ts", TIMESTAMP_NANOS, false),
            Field::new("val", DataType::Int64, false),
        ]));
        let mut snap = Snapshot::empty(schema);
        snap.sort_key = Arc::from(["sym".to_owned(), "ts".to_owned()]);

        let scan = LogicalPlan::Scan {
            table: "t".into(),
            snapshot: snap,
            projection: None,
        };
        let pot = potential_ordering(&scan);
        assert_eq!(pot.keys.len(), 2);

        let join = AsofJoin {
            left: scan.clone(),
            right: scan.clone(),
            join_type: AsofJoinType::Left,
            match_op: AsofMatchOp::GtEq,
            eq_keys: vec![(col(0, "sym"), col(0, "sym"))],
            left_timestamp: col(1, "ts"),
            right_timestamp: col(1, "ts"),
        };
        let key_and_time = match_streaming_asof(&pot, &pot, &join).unwrap();
        assert_eq!(key_and_time.mode, StreamingAsofMode::KeyAndTime);
        assert_eq!(key_and_time.left_keys.len(), 1);
        assert_eq!(key_and_time.right_keys.len(), 1);

        let ts_only = Ordering {
            keys: vec![asc_key(1, "ts", true)],
        };
        let time_only = match_streaming_asof(&ts_only, &ts_only, &join).unwrap();
        assert_eq!(time_only.mode, StreamingAsofMode::TimeOnly);
        assert_eq!(time_only.left_keys.len(), 1);
        assert_eq!(time_only.right_keys.len(), 1);

        let mut lte_join = join;
        lte_join.match_op = AsofMatchOp::LtEq;
        assert!(match_streaming_asof(&ts_only, &ts_only, &lte_join).is_none());

        let sort_plan = LogicalPlan::Sort {
            input: Box::new(scan),
            keys: vec![SortKey {
                expr: col(2, "val"),
                ascending: false,
                nulls_first: true,
            }],
        };
        let sorted_pot = potential_ordering(&sort_plan);
        assert_eq!(sorted_pot.keys.len(), 1);
        assert!(!sorted_pot.keys[0].ascending);
        assert!(sorted_pot.keys[0].non_null);
    }
}
