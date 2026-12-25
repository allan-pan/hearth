use arrow::datatypes::{DataType, Field, Schema};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use storage::table::Snapshot;

use super::*;
use crate::catalog::MemoryCatalog;
use crate::sql;

fn sorted_snapshot(schema: SchemaRef, sort_key: &[&str]) -> Snapshot {
    let mut snap = Snapshot::empty(schema);
    snap.sort_key = Arc::from(sort_key.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>());
    snap
}

fn sorted_market_catalog(trades_key: &[&str], quotes_key: &[&str]) -> MemoryCatalog {
    let mut catalog = MemoryCatalog::new();
    let trades = Arc::new(Schema::new(vec![
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("price", DataType::Int64, false),
    ]));
    let quotes = Arc::new(Schema::new(vec![
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("bid", DataType::Int64, false),
    ]));
    let fx = Arc::new(Schema::new(vec![
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("rate", DataType::Int64, false),
    ]));
    catalog.register("trades", sorted_snapshot(trades, trades_key));
    catalog.register("quotes", sorted_snapshot(quotes, quotes_key));
    catalog.register("fx", sorted_snapshot(fx, &["ts"]));
    catalog
}

fn plan_optimized_sql(query: &str, catalog: &MemoryCatalog) -> EngineResult<PhysicalPlan> {
    let statements = Parser::parse_sql(&GenericDialect {}, query)?;
    let logical = sql::bind(statements, catalog)?;
    let optimized = crate::optimizer::Optimizer::default().optimize(logical)?;
    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    plan(&optimized, runtime)
}

#[test]
fn plain_scan_on_sorted_table_stays_unordered() {
    let cat = sorted_market_catalog(&["symbol", "ts"], &["symbol", "ts"]);
    let physical = plan_optimized_sql("SELECT price FROM trades WHERE price > 10", &cat).unwrap();
    assert!(physical.to_string().starts_with("P1: Scan(trades"));
    assert!(!physical.to_string().contains("OrderedScan"));
}

#[test]
fn sorted_table_selects_streaming_aggregate_and_eliminates_redundant_sort() {
    let cat = sorted_market_catalog(&["symbol", "ts"], &["symbol", "ts"]);

    let ohlcv = plan_optimized_sql(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, SUM(price) \
         FROM trades \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY symbol, bucket",
        &cat,
    )
    .unwrap();
    let explain = ohlcv.to_string();
    assert!(explain.contains("OrderedScan(trades"), "{explain}");
    assert!(
        explain.contains("StreamingAggregateSink(full)"),
        "{explain}"
    );
    assert!(!explain.contains("SortSink"), "{explain}");
    assert_eq!(ohlcv.pipelines.len(), 2);
    assert!(ohlcv.pipelines[0].is_parallelizable(&[]));
    assert!(!ohlcv.pipelines[1].is_parallelizable(&ohlcv.pipelines[..1]));

    let reordered_ok = plan_optimized_sql(
        "SELECT time_bucket('1m', ts) AS bucket, symbol, COUNT(*) \
         FROM trades \
         GROUP BY time_bucket('1m', ts), symbol \
         ORDER BY symbol, bucket",
        &cat,
    )
    .unwrap();
    assert!(
        reordered_ok
            .to_string()
            .contains("StreamingAggregateSink(full)")
    );
    assert!(!reordered_ok.to_string().contains("SortSink"));

    let reordered_needs_sort = plan_optimized_sql(
        "SELECT time_bucket('1m', ts) AS bucket, symbol, COUNT(*) \
         FROM trades \
         GROUP BY time_bucket('1m', ts), symbol \
         ORDER BY bucket, symbol",
        &cat,
    )
    .unwrap();
    assert!(
        reordered_needs_sort
            .to_string()
            .contains("StreamingAggregateSink(full)")
    );
    assert!(reordered_needs_sort.to_string().contains("SortSink"));
}

#[test]
fn ts_only_table_selects_prefix_hash_streaming_aggregate_with_time_bucket_alignment() {
    let cat = sorted_market_catalog(&["ts"], &["ts"]);
    let physical = plan_optimized_sql(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, SUM(price) \
         FROM trades \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY bucket",
        &cat,
    )
    .unwrap();
    let explain = physical.to_string();
    assert!(
        explain.contains("OrderedScan(trades") && explain.contains("align=60000000000ns"),
        "{explain}"
    );
    assert!(
        explain.contains("StreamingAggregateSink(prefix=[1])"),
        "{explain}"
    );
    assert!(!explain.contains("SortSink"), "{explain}");
}

#[test]
fn sorted_asof_join_selects_key_and_time_or_time_only_and_chains_streaming_agg_without_sort() {
    let cat = sorted_market_catalog(&["symbol", "ts"], &["symbol", "ts"]);
    let asof_ohlcv = plan_optimized_sql(
        "SELECT t.symbol, time_bucket('1m', t.ts) AS bucket, AVG(t.price - q.bid) \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         GROUP BY t.symbol, time_bucket('1m', t.ts) \
         ORDER BY symbol, bucket",
        &cat,
    )
    .unwrap();
    let explain = asof_ohlcv.to_string();
    assert!(explain.contains("StreamingAsof(key_and_time,"), "{explain}");
    assert!(
        explain.contains("StreamingAggregateSink(full)"),
        "{explain}"
    );
    assert!(!explain.contains("AsofBuildSink"), "{explain}");
    assert!(!explain.contains("HashAggregateSink"), "{explain}");
    assert!(!explain.contains("SortSink"), "{explain}");
    assert_eq!(asof_ohlcv.pipelines.len(), 2);
    assert!(asof_ohlcv.pipelines[0].is_parallelizable(&[]));
    assert!(!asof_ohlcv.pipelines[1].is_parallelizable(&asof_ohlcv.pipelines[..1]));

    let three_way = plan_optimized_sql(
        "SELECT t.price, q.bid, f.rate \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         ASOF JOIN fx f MATCH_CONDITION (t.ts >= f.ts)",
        &cat,
    )
    .unwrap();
    let three_explain = three_way.to_string();
    assert!(three_explain.contains("AsofBuildSink"), "{three_explain}");
    assert!(
        three_explain.contains("StreamingAsof(key_and_time,"),
        "{three_explain}"
    );
    assert!(three_explain.contains("AsofProbe"), "{three_explain}");
    assert_eq!(three_way.pipelines.len(), 2);

    let ts_cat = sorted_market_catalog(&["ts"], &["ts"]);
    let time_only = plan_optimized_sql(
        "SELECT t.price, q.bid \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol",
        &ts_cat,
    )
    .unwrap();
    assert!(time_only.to_string().contains("StreamingAsof(time_only,"));
    assert!(!time_only.pipelines[0].is_parallelizable(&[]));

    let lte_fallback = plan_optimized_sql(
        "SELECT t.price, q.bid \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts <= q.ts) ON t.symbol = q.symbol",
        &ts_cat,
    )
    .unwrap();
    assert!(lte_fallback.to_string().contains("AsofBuildSink"));
    assert!(!lte_fallback.to_string().contains("StreamingAsof"));
}

#[test]
fn eliminates_redundant_sort_and_top_n_and_pushes_filters_into_ordered_scan() {
    let cat = sorted_market_catalog(&["symbol", "ts"], &["symbol", "ts"]);

    let sorted_scan = plan_optimized_sql(
        "SELECT symbol, ts, price FROM trades WHERE symbol = 'AAPL' ORDER BY symbol, ts",
        &cat,
    )
    .unwrap();
    let s_explain = sorted_scan.to_string();
    assert!(
        s_explain.contains("OrderedScan(trades") && s_explain.contains("filter=[symbol = 'AAPL']"),
        "{s_explain}"
    );
    assert!(!s_explain.contains("SortSink"), "{s_explain}");
    assert_eq!(sorted_scan.pipelines.len(), 1);
    assert!(sorted_scan.pipelines[0].is_parallelizable(&[]));

    let top_n_elim = plan_optimized_sql(
        "SELECT symbol, ts, price FROM trades ORDER BY symbol, ts LIMIT 10 OFFSET 2",
        &cat,
    )
    .unwrap();
    let t_explain = top_n_elim.to_string();
    assert!(t_explain.contains("OrderedScan(trades"), "{t_explain}");
    assert!(t_explain.contains("Limit: skip 2, fetch 10"), "{t_explain}");
    assert!(!t_explain.contains("TopNSink"), "{t_explain}");
    assert_eq!(top_n_elim.pipelines.len(), 1);
    assert!(!top_n_elim.pipelines[0].is_parallelizable(&[]));

    let desc_top_n = plan_optimized_sql(
        "SELECT symbol, ts FROM trades ORDER BY symbol DESC LIMIT 10",
        &cat,
    )
    .unwrap();
    let d_explain = desc_top_n.to_string();
    assert!(d_explain.contains("Scan(trades"), "{d_explain}");
    assert!(!d_explain.contains("OrderedScan"), "{d_explain}");
    assert!(d_explain.contains("TopNSink"), "{d_explain}");

    use crate::expr::{Expr, SortKey};
    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let null_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, true),
        Field::new("id", DataType::Int64, false),
    ]));
    let nullable_sort = LogicalPlan::Sort {
        input: Box::new(LogicalPlan::Scan {
            table: "t".into(),
            snapshot: sorted_snapshot(null_schema, &["sym", "id"]),
            projection: None,
        }),
        keys: vec![SortKey {
            expr: Expr::Column {
                index: 0,
                name: "sym".into(),
            },
            ascending: true,
            nulls_first: true,
        }],
    };
    let nulls_first = plan(&nullable_sort, runtime.clone()).unwrap();
    assert!(nulls_first.to_string().contains("SortSink"));
    assert!(!nulls_first.to_string().contains("OrderedScan"));

    let non_null_schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8View, false),
        Field::new("id", DataType::Int64, false),
    ]));
    let non_null_sort = LogicalPlan::Sort {
        input: Box::new(LogicalPlan::Scan {
            table: "t".into(),
            snapshot: sorted_snapshot(non_null_schema, &["sym", "id"]),
            projection: None,
        }),
        keys: vec![SortKey {
            expr: Expr::Column {
                index: 0,
                name: "sym".into(),
            },
            ascending: true,
            nulls_first: true,
        }],
    };
    let non_null_plan = plan(&non_null_sort, runtime).unwrap();
    assert!(non_null_plan.to_string().contains("OrderedScan(t)"));
    assert!(!non_null_plan.to_string().contains("SortSink"));
}

#[test]
fn split_alignment_propagates_and_enforces_across_project_sort_and_asof() {
    use crate::expr::{AggExpr, AggFunc, Expr, PositiveNanos, SortKey};
    use crate::logical::{AsofJoin, AsofJoinType, AsofMatchOp};

    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let m1 = PositiveNanos::new(60_000_000_000).unwrap();
    let m2 = PositiveNanos::new(120_000_000_000).unwrap();
    let m3 = PositiveNanos::new(180_000_000_000).unwrap();

    let ts_schema = Arc::new(Schema::new(vec![
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("price", DataType::Int64, false),
    ]));
    let ts_scan = LogicalPlan::Scan {
        table: "trades".into(),
        snapshot: sorted_snapshot(ts_schema, &["ts"]),
        projection: None,
    };

    let proj_1m = LogicalPlan::Project {
        input: Box::new(ts_scan.clone()),
        exprs: vec![
            (
                Expr::TimeBucket {
                    interval: m1,
                    expr: Box::new(Expr::Column {
                        index: 0,
                        name: "ts".into(),
                    }),
                },
                "b".into(),
            ),
            (
                Expr::Column {
                    index: 1,
                    name: "symbol".into(),
                },
                "symbol".into(),
            ),
            (
                Expr::Column {
                    index: 2,
                    name: "price".into(),
                },
                "price".into(),
            ),
        ],
    };
    let agg_over_proj = LogicalPlan::Aggregate {
        input: Box::new(proj_1m),
        group_by: vec![
            Expr::Column {
                index: 0,
                name: "b".into(),
            },
            Expr::Column {
                index: 1,
                name: "symbol".into(),
            },
        ],
        aggregates: vec![AggExpr::Call {
            func: AggFunc::Sum,
            expr: Expr::Column {
                index: 2,
                name: "price".into(),
            },
        }],
    };
    let p_proj = plan(&agg_over_proj, runtime.clone()).unwrap();
    let e_proj = p_proj.to_string();
    assert!(
        e_proj.contains("OrderedScan(trades, align=60000000000ns)"),
        "{e_proj}"
    );
    assert!(
        e_proj.contains("StreamingAggregateSink(prefix=[0])"),
        "{e_proj}"
    );

    let proj_2m = LogicalPlan::Project {
        input: Box::new(ts_scan.clone()),
        exprs: vec![
            (
                Expr::TimeBucket {
                    interval: m2,
                    expr: Box::new(Expr::Column {
                        index: 0,
                        name: "ts".into(),
                    }),
                },
                "b2".into(),
            ),
            (
                Expr::Column {
                    index: 2,
                    name: "price".into(),
                },
                "price".into(),
            ),
        ],
    };
    let agg_non_div = LogicalPlan::Aggregate {
        input: Box::new(proj_2m),
        group_by: vec![Expr::TimeBucket {
            interval: m3,
            expr: Box::new(Expr::Column {
                index: 0,
                name: "b2".into(),
            }),
        }],
        aggregates: vec![AggExpr::CountAll],
    };
    let p_non_div = plan(&agg_non_div, runtime.clone()).unwrap();
    let e_non_div = p_non_div.to_string();
    assert!(e_non_div.contains("Scan(trades)"), "{e_non_div}");
    assert!(!e_non_div.contains("OrderedScan"), "{e_non_div}");
    assert!(e_non_div.contains("HashAggregateSink"), "{e_non_div}");
    assert!(!e_non_div.contains("StreamingAggregateSink"), "{e_non_div}");

    let sort_then_agg = LogicalPlan::Aggregate {
        input: Box::new(LogicalPlan::Sort {
            input: Box::new(ts_scan),
            keys: vec![SortKey {
                expr: Expr::Column {
                    index: 0,
                    name: "ts".into(),
                },
                ascending: true,
                nulls_first: false,
            }],
        }),
        group_by: vec![Expr::TimeBucket {
            interval: m1,
            expr: Box::new(Expr::Column {
                index: 0,
                name: "ts".into(),
            }),
        }],
        aggregates: vec![AggExpr::CountAll],
    };
    let p_sort_agg = plan(&sort_then_agg, runtime.clone()).unwrap();
    let e_sort_agg = p_sort_agg.to_string();
    assert!(
        e_sort_agg.contains("OrderedScan(trades, align=60000000000ns)"),
        "{e_sort_agg}"
    );
    assert!(
        e_sort_agg.contains("StreamingAggregateSink(full)"),
        "{e_sort_agg}"
    );
    assert!(!e_sort_agg.contains("SortSink"), "{e_sort_agg}");

    let ts_id_schema = Arc::new(Schema::new(vec![
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let left_scan = LogicalPlan::Scan {
        table: "l".into(),
        snapshot: sorted_snapshot(ts_id_schema.clone(), &["ts", "id"]),
        projection: None,
    };
    let right_scan = LogicalPlan::Scan {
        table: "r".into(),
        snapshot: sorted_snapshot(ts_id_schema, &["ts", "id"]),
        projection: None,
    };
    let asof_then_agg = LogicalPlan::Aggregate {
        input: Box::new(LogicalPlan::AsofJoin(Box::new(AsofJoin {
            left: left_scan,
            right: right_scan,
            join_type: AsofJoinType::Left,
            match_op: AsofMatchOp::GtEq,
            eq_keys: vec![(
                Expr::Column {
                    index: 0,
                    name: "ts".into(),
                },
                Expr::Column {
                    index: 0,
                    name: "ts".into(),
                },
            )],
            left_timestamp: Expr::Column {
                index: 1,
                name: "id".into(),
            },
            right_timestamp: Expr::Column {
                index: 1,
                name: "id".into(),
            },
        }))),
        group_by: vec![Expr::TimeBucket {
            interval: m1,
            expr: Box::new(Expr::Column {
                index: 0,
                name: "ts".into(),
            }),
        }],
        aggregates: vec![AggExpr::CountAll],
    };
    let p_asof_agg = plan(&asof_then_agg, runtime).unwrap();
    let e_asof_agg = p_asof_agg.to_string();
    assert!(
        e_asof_agg.contains("StreamingAsof(key_and_time,")
            && e_asof_agg.contains("align=60000000000ns"),
        "{e_asof_agg}"
    );
    assert!(
        e_asof_agg.contains("StreamingAggregateSink(full)"),
        "{e_asof_agg}"
    );
    assert!(p_asof_agg.pipelines[0].is_parallelizable(&[]));
}

#[test]
fn asof_fallback_preserves_left_order_and_streaming_asof_handles_reordered_keys_and_ops() {
    use crate::expr::{BinaryOp, Expr, ScalarValue};
    use crate::logical::{AsofJoin, AsofJoinType, AsofMatchOp};

    let mixed_cat = sorted_market_catalog(&["symbol", "ts"], &[]);
    let mixed = plan_optimized_sql(
        "SELECT t.symbol, time_bucket('1m', t.ts) AS bucket, AVG(t.price - q.bid) \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         GROUP BY t.symbol, time_bucket('1m', t.ts) \
         ORDER BY symbol, bucket",
        &mixed_cat,
    )
    .unwrap();
    let m_explain = mixed.to_string();
    assert!(m_explain.contains("AsofBuildSink"), "{m_explain}");
    assert!(m_explain.contains("OrderedScan(trades"), "{m_explain}");
    assert!(m_explain.contains("AsofProbe"), "{m_explain}");
    assert!(
        m_explain.contains("StreamingAggregateSink(full)"),
        "{m_explain}"
    );
    assert!(!m_explain.contains("SortSink"), "{m_explain}");

    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let multi_schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, false),
        Field::new("k2", DataType::Utf8View, false),
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let build_side = |name: &str| LogicalPlan::Project {
        input: Box::new(LogicalPlan::Filter {
            input: Box::new(LogicalPlan::Scan {
                table: name.into(),
                snapshot: sorted_snapshot(multi_schema.clone(), &["k1", "k2", "ts"]),
                projection: None,
            }),
            predicate: Expr::Binary {
                left: Box::new(Expr::Column {
                    index: 3,
                    name: "v".into(),
                }),
                op: BinaryOp::Gt,
                right: Box::new(Expr::Literal(ScalarValue::Int64(0))),
            },
        }),
        exprs: vec![
            (
                Expr::Column {
                    index: 1,
                    name: "k2".into(),
                },
                "k2".into(),
            ),
            (
                Expr::Column {
                    index: 0,
                    name: "k1".into(),
                },
                "k1".into(),
            ),
            (
                Expr::Column {
                    index: 2,
                    name: "ts".into(),
                },
                "ts".into(),
            ),
        ],
    };
    let reordered_asof = LogicalPlan::AsofJoin(Box::new(AsofJoin {
        left: build_side("lhs"),
        right: build_side("rhs"),
        join_type: AsofJoinType::Inner,
        match_op: AsofMatchOp::GtEq,
        eq_keys: vec![
            (
                Expr::Column {
                    index: 0,
                    name: "k2".into(),
                },
                Expr::Column {
                    index: 0,
                    name: "k2".into(),
                },
            ),
            (
                Expr::Column {
                    index: 1,
                    name: "k1".into(),
                },
                Expr::Column {
                    index: 1,
                    name: "k1".into(),
                },
            ),
        ],
        left_timestamp: Expr::Column {
            index: 2,
            name: "ts".into(),
        },
        right_timestamp: Expr::Column {
            index: 2,
            name: "ts".into(),
        },
    }));
    let p_reordered = plan(&reordered_asof, runtime).unwrap();
    let e_reordered = p_reordered.to_string();
    assert!(
        e_reordered.contains("StreamingAsof(key_and_time, INNER, lhs >= rhs"),
        "{e_reordered}"
    );
    assert!(
        e_reordered.contains("keys=[(#1 k1, #1 k1), (#0 k2, #0 k2)]"),
        "{e_reordered}"
    );
    assert!(e_reordered.contains("left_filter=[v > 0]"), "{e_reordered}");
    assert!(
        e_reordered.contains("right_filter=[v > 0]"),
        "{e_reordered}"
    );
    assert!(p_reordered.pipelines[0].is_parallelizable(&[]));
}

#[test]
fn slot_source_parallelizability_matrix_for_ordered_upstreams() {
    use crate::expr::{AggExpr, Expr, SortKey};

    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let cat = sorted_market_catalog(&["symbol", "ts"], &["symbol", "ts"]);

    let re_sorted = plan_optimized_sql(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, SUM(price) AS total \
         FROM trades \
         GROUP BY symbol, time_bucket('1m', ts) \
         ORDER BY total DESC",
        &cat,
    )
    .unwrap();
    assert_eq!(re_sorted.pipelines.len(), 3);
    assert!(re_sorted.pipelines[0].produces_ordered(&[]));
    assert!(
        re_sorted.pipelines[1].is_parallelizable(&re_sorted.pipelines[..1]),
        "Slot(Ordered) -> Project -> SortSink should be parallelizable"
    );
    assert!(
        !re_sorted.pipelines[2].is_parallelizable(&re_sorted.pipelines[..2]),
        "Slot(Ordered) -> CollectSink must stay single-worker"
    );

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("grp", DataType::Int64, false),
    ]));
    let limited_over_sort = LogicalPlan::Aggregate {
        input: Box::new(LogicalPlan::Limit {
            input: Box::new(LogicalPlan::Sort {
                input: Box::new(LogicalPlan::Scan {
                    table: "t".into(),
                    snapshot: Snapshot::empty(schema),
                    projection: None,
                }),
                keys: vec![SortKey {
                    expr: Expr::Column {
                        index: 0,
                        name: "id".into(),
                    },
                    ascending: true,
                    nulls_first: false,
                }],
            }),
            skip: 2,
            fetch: None,
        }),
        group_by: vec![Expr::Column {
            index: 1,
            name: "grp".into(),
        }],
        aggregates: vec![AggExpr::CountAll],
    };
    let p_lim = plan(&limited_over_sort, runtime).unwrap();
    let e_lim = p_lim.to_string();
    assert!(e_lim.contains("Limit: skip 2, fetch all"), "{e_lim}");
    assert_eq!(p_lim.pipelines.len(), 3);
    assert!(p_lim.pipelines[0].produces_ordered(&[]));
    assert!(
        !p_lim.pipelines[1].is_parallelizable(&p_lim.pipelines[..1]),
        "Slot(Ordered) -> Limit -> HashAggregateSink must stay single-worker"
    );
}

#[test]
fn planner_handles_projected_coarsenings_aliases_keyless_asof_and_projection_pruning() {
    let cat = sorted_market_catalog(&["symbol", "ts"], &["symbol", "ts"]);

    let raw_and_bucket = plan_optimized_sql(
        "SELECT symbol, time_bucket('1m', ts) AS bucket, ts, price \
         FROM trades \
         ORDER BY symbol, bucket",
        &cat,
    )
    .unwrap();
    assert!(raw_and_bucket.to_string().contains("OrderedScan(trades"));
    assert!(!raw_and_bucket.to_string().contains("SortSink"));

    let dup_alias = plan_optimized_sql(
        "SELECT symbol AS s1, symbol AS s2, ts FROM trades ORDER BY s2, ts",
        &cat,
    )
    .unwrap();
    assert!(dup_alias.to_string().contains("OrderedScan(trades"));
    assert!(!dup_alias.to_string().contains("SortSink"));

    let ts_cat = sorted_market_catalog(&["ts"], &["ts"]);
    let dual_bucket = plan_optimized_sql(
        "SELECT time_bucket('1m', ts) AS b1, time_bucket('5m', ts) AS b5 \
         FROM trades \
         ORDER BY b5",
        &ts_cat,
    )
    .unwrap();
    assert!(dual_bucket.to_string().contains("OrderedScan(trades"));
    assert!(!dual_bucket.to_string().contains("SortSink"));

    let keyless = plan_optimized_sql(
        "SELECT t.price, q.bid FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts)",
        &ts_cat,
    )
    .unwrap();
    let k_explain = keyless.to_string();
    assert!(
        k_explain.contains("StreamingAsof(key_and_time,") && k_explain.contains("keys=[]"),
        "{k_explain}"
    );
    assert!(!keyless.pipelines[0].is_parallelizable(&[]));

    let pruned_lead = plan_optimized_sql("SELECT ts FROM trades ORDER BY ts", &cat).unwrap();
    let pl_explain = pruned_lead.to_string();
    assert!(
        pl_explain.contains("Scan(trades, cols=[ts])"),
        "{pl_explain}"
    );
    assert!(!pl_explain.contains("OrderedScan"), "{pl_explain}");
    assert!(pl_explain.contains("SortSink"), "{pl_explain}");

    let pruned_filter = plan_optimized_sql(
        "SELECT symbol, price FROM trades WHERE symbol = 'AAPL' ORDER BY symbol",
        &cat,
    )
    .unwrap();
    let pf_explain = pruned_filter.to_string();
    assert!(
        pf_explain.contains("OrderedScan(trades")
            && pf_explain.contains("filter=[symbol = 'AAPL']"),
        "{pf_explain}"
    );
    assert!(!pf_explain.contains("SortSink"), "{pf_explain}");
}
