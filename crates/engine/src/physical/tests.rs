use arrow::datatypes::{DataType, Field, Schema};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use storage::table::Snapshot;

use super::*;
use crate::catalog::MemoryCatalog;
use crate::sql;

fn catalog() -> MemoryCatalog {
    let mut catalog = MemoryCatalog::new();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8View, true),
    ]));
    catalog.register("people", Snapshot::empty(schema));
    catalog
}

fn plan_sql_with(query: &str, catalog: &MemoryCatalog) -> EngineResult<PhysicalPlan> {
    let statements = Parser::parse_sql(&GenericDialect {}, query)?;
    let logical = sql::bind(statements, catalog)?;
    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    plan(&logical, runtime)
}

fn plan_sql(query: &str) -> EngineResult<PhysicalPlan> {
    plan_sql_with(query, &catalog())
}

#[test]
fn plans_scan_filter_project_limit() {
    let physical =
        plan_sql("SELECT name AS label, id FROM people WHERE id > 1 LIMIT 10 OFFSET 2").unwrap();
    assert_eq!(
        physical.to_string(),
        "P1: Scan(people, filter=[id > 1]) → Filter: #0 id > 1 → Project: #1 name AS label, #0 id → Limit: skip 2, fetch 10 → CollectSink"
    );
    assert_eq!(physical.schema.field(0).name(), "label");
    assert_eq!(physical.schema.field(1).name(), "id");
}

#[test]
fn limit_zero_replaces_pipeline_with_empty_source_and_keeps_schema() {
    let physical = plan_sql("SELECT name AS label FROM people WHERE id > 1 LIMIT 0").unwrap();
    assert_eq!(physical.to_string(), "P1: Empty → CollectSink");
    assert_eq!(physical.schema.fields().len(), 1);
    assert_eq!(physical.schema.field(0).name(), "label");
    assert_eq!(physical.schema.field(0).data_type(), &DataType::Utf8View);
}

#[test]
fn plans_ungrouped_aggregate_as_two_pipelines() {
    let physical = plan_sql("SELECT COUNT(*), SUM(id) AS total FROM people WHERE id > 1").unwrap();
    assert_eq!(
        physical.to_string(),
        concat!(
            "P1: Scan(people, filter=[id > 1]) → Filter: #0 id > 1 → UngroupedAggregateSink: aggregates [COUNT(*), SUM(#0 id)]\n",
            "P2: SlotSource(P1) → Project: #0 COUNT(*), #1 SUM(#0 id) AS total → CollectSink"
        )
    );
    assert_eq!(physical.schema.fields().len(), 2);
    assert_eq!(physical.schema.field(0).data_type(), &DataType::Int64);
    assert_eq!(physical.schema.field(1).name(), "total");
    assert_eq!(physical.schema.field(1).data_type(), &DataType::Int64);
}

#[test]
fn plans_grouped_aggregate_as_two_pipelines() {
    let physical = plan_sql("SELECT name, COUNT(*), SUM(id) FROM people GROUP BY name").unwrap();
    assert_eq!(
        physical.to_string(),
        concat!(
            "P1: Scan(people) → HashAggregateSink: group by [#1 name], aggregates [COUNT(*), SUM(#0 id)]\n",
            "P2: SlotSource(P1) → Project: #0 name, #1 COUNT(*), #2 SUM(#0 id) AS SUM(id) → CollectSink"
        )
    );
    assert_eq!(physical.schema.fields().len(), 3);
    assert_eq!(physical.schema.field(0).name(), "name");
    assert_eq!(physical.schema.field(0).data_type(), &DataType::Utf8View);
}

#[test]
fn limit_zero_over_aggregate_collapses_to_empty_pipeline() {
    let physical = plan_sql("SELECT COUNT(*) AS cnt FROM people LIMIT 0").unwrap();
    assert_eq!(physical.to_string(), "P1: Empty → CollectSink");
    assert_eq!(physical.schema.fields().len(), 1);
    assert_eq!(physical.schema.field(0).name(), "cnt");
    assert_eq!(physical.schema.field(0).data_type(), &DataType::Int64);
}

#[test]
fn plans_order_by_as_two_pipelines() {
    let physical = plan_sql("SELECT id, name FROM people ORDER BY id, name DESC").unwrap();
    assert_eq!(
        physical.to_string(),
        concat!(
            "P1: Scan(people) → Project: #0 id, #1 name → SortSink: #0 id ASC NULLS LAST, #1 name DESC NULLS FIRST\n",
            "P2: SlotSource(P1) → CollectSink"
        )
    );
    assert_eq!(physical.schema.fields().len(), 2);
    assert_eq!(physical.schema.field(0).name(), "id");
    assert_eq!(physical.schema.field(1).name(), "name");
}

#[test]
fn plans_group_by_and_order_by_as_three_pipelines() {
    let physical =
        plan_sql("SELECT name, COUNT(*) AS cnt FROM people GROUP BY name ORDER BY name").unwrap();
    assert_eq!(
        physical.to_string(),
        concat!(
            "P1: Scan(people) → HashAggregateSink: group by [#1 name], aggregates [COUNT(*)]\n",
            "P2: SlotSource(P1) → Project: #0 name, #1 COUNT(*) AS cnt → SortSink: #0 name ASC NULLS LAST\n",
            "P3: SlotSource(P2) → CollectSink"
        )
    );
}

#[test]
fn plans_fused_order_by_limit_and_offset_as_top_n() {
    let limit_only = plan_sql("SELECT id FROM people ORDER BY id LIMIT 5").unwrap();
    assert_eq!(
        limit_only.to_string(),
        concat!(
            "P1: Scan(people) → Project: #0 id → TopNSink: skip 0, fetch 5, by [#0 id ASC NULLS LAST]\n",
            "P2: SlotSource(P1) → CollectSink"
        )
    );

    let limit_offset = plan_sql("SELECT id FROM people ORDER BY id LIMIT 5 OFFSET 2").unwrap();
    assert_eq!(
        limit_offset.to_string(),
        concat!(
            "P1: Scan(people) → Project: #0 id → TopNSink: skip 2, fetch 5, by [#0 id ASC NULLS LAST]\n",
            "P2: SlotSource(P1) → CollectSink"
        )
    );
}

#[test]
fn order_by_offset_only_and_large_limit_fall_back_to_sort_and_limit() {
    let offset_only = plan_sql("SELECT id FROM people ORDER BY id OFFSET 2").unwrap();
    assert_eq!(
        offset_only.to_string(),
        concat!(
            "P1: Scan(people) → Project: #0 id → SortSink: #0 id ASC NULLS LAST\n",
            "P2: SlotSource(P1) → Limit: skip 2, fetch all → CollectSink"
        )
    );

    let at_max = format!(
        "SELECT id FROM people ORDER BY id LIMIT 1 OFFSET {}",
        TOP_N_MAX_K - 1
    );
    let exact_top_n = plan_sql(&at_max).unwrap();
    assert_eq!(
        exact_top_n.to_string(),
        format!(
            "P1: Scan(people) → Project: #0 id → TopNSink: skip {}, fetch 1, by [#0 id ASC NULLS LAST]\nP2: SlotSource(P1) → CollectSink",
            TOP_N_MAX_K - 1
        )
    );

    let above_max = format!(
        "SELECT id FROM people ORDER BY id LIMIT 1 OFFSET {}",
        TOP_N_MAX_K
    );
    let combined_fallback = plan_sql(&above_max).unwrap();
    assert_eq!(
        combined_fallback.to_string(),
        format!(
            "P1: Scan(people) → Project: #0 id → SortSink: #0 id ASC NULLS LAST\nP2: SlotSource(P1) → Limit: skip {}, fetch 1 → CollectSink",
            TOP_N_MAX_K
        )
    );

    let overflow = format!(
        "SELECT id FROM people ORDER BY id LIMIT 1 OFFSET {}",
        usize::MAX
    );
    let overflow_fallback = plan_sql(&overflow).unwrap();
    assert_eq!(
        overflow_fallback.to_string(),
        format!(
            "P1: Scan(people) → Project: #0 id → SortSink: #0 id ASC NULLS LAST\nP2: SlotSource(P1) → Limit: skip {}, fetch 1 → CollectSink",
            usize::MAX
        )
    );
}

#[test]
fn limit_zero_over_sort_collapses_to_empty_pipeline() {
    let physical = plan_sql("SELECT id AS pid FROM people ORDER BY pid LIMIT 0").unwrap();
    assert_eq!(physical.to_string(), "P1: Empty → CollectSink");
    assert_eq!(physical.schema.fields().len(), 1);
    assert_eq!(physical.schema.field(0).name(), "pid");
    assert_eq!(physical.schema.field(0).data_type(), &DataType::Int64);
}

#[test]
fn projected_scan_narrows_scan_source_and_physical_schema() {
    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let snapshot = Snapshot::empty(Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8View, true),
    ])));
    let logical = LogicalPlan::Scan {
        table: "people".into(),
        snapshot,
        projection: Some(vec![1]),
    };
    let physical = plan(&logical, runtime).unwrap();
    assert_eq!(physical.schema.fields().len(), 1);
    assert_eq!(physical.schema.field(0).name(), "name");
    let PhysicalSource::Scan(scan) = &physical.pipelines[0].source else {
        panic!("expected Scan source");
    };
    assert_eq!(scan.projection.columns, vec!["name"]);
}

#[test]
fn limit_pushdown_pushes_through_project_only_and_skips_filter_agg_sort_offset_overflow() {
    let project_limit = plan_sql("SELECT name FROM people LIMIT 10 OFFSET 5").unwrap();
    assert_eq!(
        project_limit.to_string(),
        "P1: Scan(people, limit=15) → Project: #1 name → Limit: skip 5, fetch 10 → CollectSink"
    );

    let offset_only = plan_sql("SELECT name FROM people OFFSET 5").unwrap();
    assert_eq!(
        offset_only.to_string(),
        "P1: Scan(people) → Project: #1 name → Limit: skip 5, fetch all → CollectSink"
    );

    let over_filter = plan_sql("SELECT name FROM people WHERE id > 1 LIMIT 10").unwrap();
    assert_eq!(
        over_filter.to_string(),
        "P1: Scan(people, filter=[id > 1]) → Filter: #0 id > 1 → Project: #1 name → Limit: skip 0, fetch 10 → CollectSink"
    );

    let over_agg = plan_sql("SELECT COUNT(*) FROM people LIMIT 1").unwrap();
    assert_eq!(
        over_agg.to_string(),
        concat!(
            "P1: Scan(people) → UngroupedAggregateSink: aggregates [COUNT(*)]\n",
            "P2: SlotSource(P1) → Project: #0 COUNT(*) → Limit: skip 0, fetch 1 → CollectSink"
        )
    );

    let overflow_sql = format!("SELECT name FROM people LIMIT 1 OFFSET {}", usize::MAX);
    let overflow = plan_sql(&overflow_sql).unwrap();
    assert_eq!(
        overflow.to_string(),
        format!(
            "P1: Scan(people) → Project: #1 name → Limit: skip {}, fetch 1 → CollectSink",
            usize::MAX
        )
    );
}

#[test]
fn ordered_breakers_mark_downstream_pipeline_non_parallelizable() {
    let sorted = plan_sql("SELECT id FROM people ORDER BY id").unwrap();
    assert!(sorted.pipelines[0].is_parallelizable(&[]));
    assert!(!sorted.pipelines[1].is_parallelizable(&sorted.pipelines[..1]));

    let top_n = plan_sql("SELECT id FROM people ORDER BY id LIMIT 5").unwrap();
    assert!(top_n.pipelines[0].is_parallelizable(&[]));
    assert!(!top_n.pipelines[1].is_parallelizable(&top_n.pipelines[..1]));

    let grouped = plan_sql("SELECT name, COUNT(*) FROM people GROUP BY name").unwrap();
    assert!(grouped.pipelines[0].is_parallelizable(&[]));
    assert!(grouped.pipelines[1].is_parallelizable(&grouped.pipelines[..1]));
}

fn market_catalog() -> MemoryCatalog {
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
    catalog.register("trades", Snapshot::empty(trades));
    catalog.register("quotes", Snapshot::empty(quotes));
    catalog.register("fx", Snapshot::empty(fx));
    catalog
}

#[test]
fn plans_asof_join_and_chained_asof_join_in_topological_order() {
    let market = market_catalog();
    let two_way = plan_sql_with(
        "SELECT t.price, q.bid FROM trades t ASOF JOIN quotes q \
         MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol",
        &market,
    )
    .unwrap();
    assert_eq!(
        two_way.to_string(),
        concat!(
            "P1: Scan(quotes) → AsofBuildSink: ts=#0 ts, keys=[#1 symbol]\n",
            "P2: Scan(trades) → AsofProbe: LEFT, build=P1, ts=#0 ts, op=>=, keys=[#1 symbol] → Project: #2 price, #5 bid → CollectSink"
        )
    );
    assert!(two_way.pipelines[0].is_parallelizable(&[]));
    assert!(two_way.pipelines[1].is_parallelizable(&two_way.pipelines[..1]));

    let three_way = plan_sql_with(
        "SELECT t.price, q.bid, f.rate \
         FROM trades t \
         ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol \
         ASOF JOIN fx f MATCH_CONDITION (t.ts >= f.ts)",
        &market,
    )
    .unwrap();
    assert_eq!(
        three_way.to_string(),
        concat!(
            "P1: Scan(quotes) → AsofBuildSink: ts=#0 ts, keys=[#1 symbol]\n",
            "P2: Scan(fx) → AsofBuildSink: ts=#0 ts, keys=[]\n",
            "P3: Scan(trades) → AsofProbe: LEFT, build=P1, ts=#0 ts, op=>=, keys=[#1 symbol] → AsofProbe: LEFT, build=P2, ts=#0 ts, op=>=, keys=[] → Project: #2 price, #5 bid, #7 rate → CollectSink"
        )
    );

    let limit_zero = plan_sql_with(
        "SELECT t.price, q.bid FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) LIMIT 0",
        &market,
    )
    .unwrap();
    assert_eq!(limit_zero.to_string(), "P1: Empty → CollectSink");
}

#[test]
fn physical_planner_rejects_mismatched_asof_build_and_probe_types() {
    use crate::error::EngineError;
    use crate::expr::Expr;
    use crate::logical::{AsofJoin, AsofJoinType, AsofMatchOp};

    let runtime = Arc::new(StorageRuntime::new(1).unwrap());
    let left = LogicalPlan::Scan {
        table: "left".into(),
        snapshot: Snapshot::empty(Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Date32, false),
            Field::new("sym", DataType::Utf8View, false),
        ]))),
        projection: None,
    };
    let right = LogicalPlan::Scan {
        table: "right".into(),
        snapshot: Snapshot::empty(Arc::new(Schema::new(vec![
            Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
            Field::new("sym", DataType::Int64, false),
        ]))),
        projection: None,
    };

    let ts_mismatch = LogicalPlan::AsofJoin(Box::new(AsofJoin {
        left: left.clone(),
        right: right.clone(),
        join_type: AsofJoinType::Left,
        match_op: AsofMatchOp::GtEq,
        eq_keys: Vec::new(),
        left_timestamp: Expr::Column {
            index: 0,
            name: "ts".into(),
        },
        right_timestamp: Expr::Column {
            index: 0,
            name: "ts".into(),
        },
    }));
    let err = plan(&ts_mismatch, runtime.clone()).err().unwrap();
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("timestamp type")));

    let left_ns = LogicalPlan::Scan {
        table: "left".into(),
        snapshot: Snapshot::empty(Arc::new(Schema::new(vec![
            Field::new("ts", crate::types::TIMESTAMP_NANOS, false),
            Field::new("sym", DataType::Utf8View, false),
        ]))),
        projection: None,
    };
    let key_mismatch = LogicalPlan::AsofJoin(Box::new(AsofJoin {
        left: left_ns,
        right,
        join_type: AsofJoinType::Left,
        match_op: AsofMatchOp::GtEq,
        eq_keys: vec![(
            Expr::Column {
                index: 1,
                name: "sym".into(),
            },
            Expr::Column {
                index: 1,
                name: "sym".into(),
            },
        )],
        left_timestamp: Expr::Column {
            index: 0,
            name: "ts".into(),
        },
        right_timestamp: Expr::Column {
            index: 0,
            name: "ts".into(),
        },
    }));
    let err = plan(&key_mismatch, runtime).err().unwrap();
    assert!(matches!(err, EngineError::Execution(msg) if msg.contains("key types")));
}
