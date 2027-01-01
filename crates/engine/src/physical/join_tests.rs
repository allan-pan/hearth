use arrow::datatypes::{DataType, Field, Schema};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use storage::table::Snapshot;

use super::*;
use crate::catalog::MemoryCatalog;
use crate::error::EngineError;
use crate::expr::Expr;
use crate::logical::{Join, JoinType};
use crate::sql;

fn plan_sql_with(query: &str, catalog: &MemoryCatalog) -> EngineResult<PhysicalPlan> {
    let statements = Parser::parse_sql(&GenericDialect {}, query)?;
    let logical = sql::bind(statements, catalog)?;
    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    plan(&logical, runtime)
}

fn join_catalog() -> MemoryCatalog {
    let mut catalog = MemoryCatalog::new();
    let orders = Arc::new(Schema::new(vec![
        Field::new("o_id", DataType::Int64, false),
        Field::new("cust_id", DataType::Int64, false),
        Field::new("amount", DataType::Int64, false),
    ]));
    let mut sorted_orders = Snapshot::empty(orders);
    sorted_orders.sort_key = Arc::from(["o_id".to_owned()]);
    let customers = Arc::new(Schema::new(vec![
        Field::new("c_id", DataType::Int64, false),
        Field::new("nation_id", DataType::Int64, false),
        Field::new("tier", DataType::Int64, false),
    ]));
    let nations = Arc::new(Schema::new(vec![
        Field::new("n_id", DataType::Int64, false),
        Field::new("name", DataType::Utf8View, false),
    ]));
    catalog.register("orders", sorted_orders);
    catalog.register("customers", Snapshot::empty(customers));
    catalog.register("nations", Snapshot::empty(nations));
    catalog
}

fn id_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

fn id_probe() -> HashProbeOp {
    let schema = id_schema();
    HashProbeOp::new(
        SlotId(1),
        JoinType::Inner,
        vec![Expr::Column {
            index: 0,
            name: "id".into(),
        }],
        None,
        schema.clone(),
        join_schema(&schema, &schema, JoinType::Inner),
    )
    .unwrap()
}

fn id_build() -> HashBuildSink {
    HashBuildSink::new(
        id_schema(),
        vec![Expr::Column {
            index: 0,
            name: "id".into(),
        }],
        JoinType::Inner,
    )
    .unwrap()
}

#[test]
fn plans_hash_join_variants_residual_filter_and_chained_joins_in_topological_order() {
    let cat = join_catalog();
    let inner_with_residual = plan_sql_with(
        "SELECT o.o_id, c.tier FROM orders o INNER JOIN customers c \
         ON o.cust_id = c.c_id AND o.amount > c.tier",
        &cat,
    )
    .unwrap();
    assert_eq!(
        inner_with_residual.to_string(),
        concat!(
            "P1: Scan(customers) → HashBuildSink: INNER, keys=[#0 c_id]\n",
            "P2: Scan(orders) → HashProbeOp: INNER, build=P1, keys=[#1 cust_id], filter=[#2 amount > #5 tier] → Project: #0 o_id, #5 tier → CollectSink"
        )
    );
    assert!(inner_with_residual.pipelines[0].is_parallelizable(&[]));
    assert!(
        inner_with_residual.pipelines[1].is_parallelizable(&inner_with_residual.pipelines[..1])
    );
    assert!(!inner_with_residual.pipelines[0].produces_ordered(&[]));
    assert!(
        !inner_with_residual.pipelines[1].produces_ordered(&inner_with_residual.pipelines[..1])
    );

    let full_join = plan_sql_with(
        "SELECT o.o_id, c.c_id FROM orders o FULL OUTER JOIN customers c ON o.cust_id = c.c_id",
        &cat,
    )
    .unwrap();
    assert_eq!(
        full_join.to_string(),
        concat!(
            "P1: Scan(customers) → HashBuildSink: FULL, keys=[#0 c_id]\n",
            "P2: Scan(orders) → HashProbeOp: FULL, build=P1, keys=[#1 cust_id] → Project: #0 o_id, #3 c_id → CollectSink"
        )
    );

    let three_way = plan_sql_with(
        "SELECT o.o_id, n.name \
         FROM orders o \
         INNER JOIN customers c ON o.cust_id = c.c_id \
         LEFT JOIN nations n ON c.nation_id = n.n_id",
        &cat,
    )
    .unwrap();
    assert_eq!(
        three_way.to_string(),
        concat!(
            "P1: Scan(customers) → HashBuildSink: INNER, keys=[#0 c_id]\n",
            "P2: Scan(nations) → HashBuildSink: LEFT, keys=[#0 n_id]\n",
            "P3: Scan(orders) → HashProbeOp: INNER, build=P1, keys=[#1 cust_id] → HashProbeOp: LEFT, build=P2, keys=[#4 nation_id] → Project: #0 o_id, #7 name → CollectSink"
        )
    );

    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let scan_of = |name: &str| {
        let snap = crate::catalog::Catalog::table(&cat, name).unwrap();
        LogicalPlan::Scan {
            table: name.into(),
            snapshot: snap,
            projection: None,
        }
    };
    let col = |index: usize, name: &str| Expr::Column {
        index,
        name: name.into(),
    };

    let customers_join_nations = LogicalPlan::Join(Box::new(Join {
        left: scan_of("customers"),
        right: scan_of("nations"),
        join_type: JoinType::Inner,
        eq_keys: vec![(col(1, "nation_id"), col(0, "n_id"))],
        filter: None,
    }));
    let right_deep_logical = LogicalPlan::Join(Box::new(Join {
        left: scan_of("orders"),
        right: customers_join_nations.clone(),
        join_type: JoinType::Inner,
        eq_keys: vec![(col(1, "cust_id"), col(0, "c_id"))],
        filter: None,
    }));
    let right_deep = plan(&right_deep_logical, runtime.clone()).unwrap();
    assert_eq!(
        right_deep.to_string(),
        concat!(
            "P1: Scan(nations) → HashBuildSink: INNER, keys=[#0 n_id]\n",
            "P2: Scan(customers) → HashProbeOp: INNER, build=P1, keys=[#1 nation_id] → HashBuildSink: INNER, keys=[#0 c_id]\n",
            "P3: Scan(orders) → HashProbeOp: INNER, build=P2, keys=[#1 cust_id] → CollectSink"
        )
    );

    let orders_join_customers = LogicalPlan::Join(Box::new(Join {
        left: scan_of("orders"),
        right: scan_of("customers"),
        join_type: JoinType::Inner,
        eq_keys: vec![(col(1, "cust_id"), col(0, "c_id"))],
        filter: None,
    }));
    let bushy_logical = LogicalPlan::Join(Box::new(Join {
        left: orders_join_customers,
        right: customers_join_nations,
        join_type: JoinType::Inner,
        eq_keys: vec![(col(0, "o_id"), col(0, "c_id"))],
        filter: None,
    }));
    let bushy = plan(&bushy_logical, runtime).unwrap();
    assert_eq!(
        bushy.to_string(),
        concat!(
            "P1: Scan(customers) → HashBuildSink: INNER, keys=[#0 c_id]\n",
            "P2: Scan(nations) → HashBuildSink: INNER, keys=[#0 n_id]\n",
            "P3: Scan(customers) → HashProbeOp: INNER, build=P2, keys=[#1 nation_id] → HashBuildSink: INNER, keys=[#0 c_id]\n",
            "P4: Scan(orders) → HashProbeOp: INNER, build=P1, keys=[#1 cust_id] → HashProbeOp: INNER, build=P3, keys=[#0 o_id] → CollectSink"
        )
    );
}

#[test]
fn hash_join_breaks_ordering_for_sort_and_group_by_and_skips_scan_pushdowns() {
    let cat = join_catalog();

    let ordered_after_join = plan_sql_with(
        "SELECT o.o_id FROM orders o INNER JOIN customers c ON o.cust_id = c.c_id ORDER BY o_id",
        &cat,
    )
    .unwrap();
    assert_eq!(
        ordered_after_join.to_string(),
        concat!(
            "P1: Scan(customers) → HashBuildSink: INNER, keys=[#0 c_id]\n",
            "P2: Scan(orders) → HashProbeOp: INNER, build=P1, keys=[#1 cust_id] → Project: #0 o_id → SortSink: #0 o_id ASC NULLS LAST\n",
            "P3: SlotSource(P2) → CollectSink"
        )
    );

    let grouped_on_left_sort_key = plan_sql_with(
        "SELECT o.o_id, COUNT(*) FROM orders o INNER JOIN customers c ON o.cust_id = c.c_id GROUP BY o.o_id",
        &cat,
    )
    .unwrap();
    assert!(matches!(
        grouped_on_left_sort_key.pipelines[1].sink,
        PhysicalSink::Aggregate(_)
    ));

    let limit_over_join = plan_sql_with(
        "SELECT o.o_id FROM orders o INNER JOIN customers c ON o.cust_id = c.c_id LIMIT 5",
        &cat,
    )
    .unwrap();
    let PhysicalSource::Scan(probe_scan) = &limit_over_join.pipelines[1].source else {
        panic!("expected Scan source for probe pipeline");
    };
    assert_eq!(probe_scan.limit, None);

    let filter_over_join = plan_sql_with(
        "SELECT o.o_id FROM orders o LEFT JOIN customers c ON o.cust_id = c.c_id WHERE o.amount > 10",
        &cat,
    )
    .unwrap();
    let PhysicalSource::Scan(probe_scan) = &filter_over_join.pipelines[1].source else {
        panic!("expected Scan source for probe pipeline");
    };
    assert!(matches!(probe_scan.predicate, Predicate::True));

    let limit_zero = plan_sql_with(
        "SELECT o.o_id FROM orders o INNER JOIN customers c ON o.cust_id = c.c_id LIMIT 0",
        &cat,
    )
    .unwrap();
    assert_eq!(limit_zero.to_string(), "P1: Empty → CollectSink");
    assert_eq!(
        ordered_partitioning(&limit_zero.pipelines[0].source, &[], &[]),
        OrderedPartitioning::Unordered
    );
    assert!(!limit_zero.pipelines[0].produces_ordered(&[]));
    assert!(!limit_zero.pipelines[0].is_parallelizable(&[]));
}

#[test]
fn hash_join_stream_order_respects_upstream_limit_and_ordered_sources() {
    let mut cat = MemoryCatalog::new();
    cat.register("people", Snapshot::empty(id_schema()));
    let ordered_upstream = plan_sql_with("SELECT id FROM people ORDER BY id", &cat).unwrap();
    let upstream = &ordered_upstream.pipelines[..1];

    let probe_then_limit = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
        operators: vec![
            PhysicalOperator::HashProbe(id_probe()),
            PhysicalOperator::Limit(LimitOp {
                skip: 0,
                fetch: Some(5),
            }),
        ],
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert_eq!(
        ordered_partitioning(
            &probe_then_limit.source,
            &probe_then_limit.operators,
            upstream
        ),
        OrderedPartitioning::Unordered
    );
    assert!(!probe_then_limit.produces_ordered(upstream));
    assert!(probe_then_limit.is_parallelizable(upstream));

    let limit_then_probe_slot = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
        operators: vec![
            PhysicalOperator::Limit(LimitOp {
                skip: 0,
                fetch: Some(5),
            }),
            PhysicalOperator::HashProbe(id_probe()),
        ],
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert_eq!(
        ordered_partitioning(
            &limit_then_probe_slot.source,
            &limit_then_probe_slot.operators,
            upstream
        ),
        OrderedPartitioning::Unordered
    );
    assert!(!limit_then_probe_slot.produces_ordered(upstream));
    assert!(!limit_then_probe_slot.is_parallelizable(upstream));

    let ordered_slot_to_build = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
        operators: Vec::new(),
        sink: PhysicalSink::HashBuild(id_build()),
    };
    assert!(ordered_slot_to_build.is_parallelizable(upstream));
    assert!(!ordered_slot_to_build.produces_ordered(upstream));

    let ordered_slot_limit_to_build = Pipeline {
        source: PhysicalSource::Slot(SlotSource::new(SlotId(0))),
        operators: vec![PhysicalOperator::Limit(LimitOp {
            skip: 0,
            fetch: Some(5),
        })],
        sink: PhysicalSink::HashBuild(id_build()),
    };
    assert!(!ordered_slot_limit_to_build.is_parallelizable(upstream));
    assert!(!ordered_slot_limit_to_build.produces_ordered(upstream));

    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let mut sorted_snap = Snapshot::empty(id_schema());
    sorted_snap.sort_key = Arc::from(["id".to_owned()]);
    let limit_then_probe_ordered_scan = Pipeline {
        source: PhysicalSource::OrderedScan(OrderedScanSource::new(
            "sorted_ids",
            runtime,
            sorted_snap,
            Projection::new(["id"]),
            SplitAlignment::Exact,
        )),
        operators: vec![
            PhysicalOperator::Limit(LimitOp {
                skip: 0,
                fetch: Some(5),
            }),
            PhysicalOperator::HashProbe(id_probe()),
        ],
        sink: PhysicalSink::Collect(CollectSink),
    };
    assert!(!limit_then_probe_ordered_scan.is_parallelizable(&[]));
    assert!(!limit_then_probe_ordered_scan.produces_ordered(&[]));
}

#[test]
fn plans_mixed_asof_and_hash_joins_preserving_single_worker_streaming_asof() {
    let mut cat = MemoryCatalog::new();
    let trades_schema = Arc::new(Schema::new(vec![
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("price", DataType::Int64, false),
    ]));
    let quotes_schema = Arc::new(Schema::new(vec![
        Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
        Field::new("symbol", DataType::Utf8View, false),
        Field::new("bid", DataType::Int64, false),
    ]));
    cat.register("trades", Snapshot::empty(trades_schema.clone()));
    cat.register("quotes", Snapshot::empty(quotes_schema.clone()));
    let mut trades_by_ts = Snapshot::empty(trades_schema);
    trades_by_ts.sort_key = Arc::from(["ts".to_owned()]);
    let mut quotes_by_ts = Snapshot::empty(quotes_schema);
    quotes_by_ts.sort_key = Arc::from(["ts".to_owned()]);
    cat.register("trades_by_ts", trades_by_ts);
    cat.register("quotes_by_ts", quotes_by_ts);
    cat.register(
        "symbols",
        Snapshot::empty(Arc::new(Schema::new(vec![
            Field::new("symbol", DataType::Utf8View, false),
            Field::new("sector", DataType::Utf8View, false),
        ]))),
    );

    let time_only_asof_then_hash = plan_sql_with(
        "SELECT t.price, q.bid, s.sector \
         FROM trades_by_ts t \
         ASOF JOIN quotes_by_ts q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         INNER JOIN symbols s ON t.symbol = s.symbol",
        &cat,
    )
    .unwrap();
    assert!(matches!(
        time_only_asof_then_hash.pipelines[1].source,
        PhysicalSource::StreamingAsof(_)
    ));
    assert!(
        !time_only_asof_then_hash.pipelines[1]
            .is_parallelizable(&time_only_asof_then_hash.pipelines[..1])
    );

    let hash_then_asof = plan_sql_with(
        "SELECT t.price, s.sector, q.bid \
         FROM trades t \
         INNER JOIN symbols s ON t.symbol = s.symbol \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol",
        &cat,
    )
    .unwrap();
    assert_eq!(
        hash_then_asof.to_string(),
        concat!(
            "P1: Scan(symbols) → HashBuildSink: INNER, keys=[#0 symbol]\n",
            "P2: Scan(quotes) → AsofBuildSink: ts=#0 ts, keys=[#1 symbol]\n",
            "P3: Scan(trades) → HashProbeOp: INNER, build=P1, keys=[#1 symbol] → AsofProbe: LEFT, build=P2, ts=#0 ts, op=>=, keys=[#1 symbol] → Project: #2 price, #4 sector, #7 bid → CollectSink"
        )
    );
}

#[test]
fn physical_planner_rejects_invalid_hash_join_keys_and_filter() {
    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let left_schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let right_schema = Arc::new(Schema::new(vec![Field::new(
        "k",
        DataType::Utf8View,
        false,
    )]));
    let left = LogicalPlan::Scan {
        table: "l".into(),
        snapshot: Snapshot::empty(left_schema.clone()),
        projection: None,
    };
    let right_str = LogicalPlan::Scan {
        table: "r".into(),
        snapshot: Snapshot::empty(right_schema),
        projection: None,
    };
    let right_i64 = LogicalPlan::Scan {
        table: "r".into(),
        snapshot: Snapshot::empty(left_schema),
        projection: None,
    };

    let empty_keys = LogicalPlan::Join(Box::new(Join {
        left: left.clone(),
        right: right_i64.clone(),
        join_type: JoinType::Inner,
        eq_keys: Vec::new(),
        filter: None,
    }));
    let err = plan(&empty_keys, runtime.clone()).err().unwrap();
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("at least one")));

    let mismatched_keys = LogicalPlan::Join(Box::new(Join {
        left: left.clone(),
        right: right_str,
        join_type: JoinType::Inner,
        eq_keys: vec![(
            Expr::Column {
                index: 0,
                name: "k".into(),
            },
            Expr::Column {
                index: 0,
                name: "k".into(),
            },
        )],
        filter: None,
    }));
    let err = plan(&mismatched_keys, runtime.clone()).err().unwrap();
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("do not match")));

    let bad_filter = LogicalPlan::Join(Box::new(Join {
        left,
        right: right_i64,
        join_type: JoinType::Inner,
        eq_keys: vec![(
            Expr::Column {
                index: 0,
                name: "k".into(),
            },
            Expr::Column {
                index: 0,
                name: "k".into(),
            },
        )],
        filter: Some(Expr::Column {
            index: 0,
            name: "k".into(),
        }),
    }));
    let err = plan(&bad_filter, runtime).err().unwrap();
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("Boolean")));
}
