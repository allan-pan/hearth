//! ASOF JOIN SQL binding: MATCH_CONDITION, ON, operand flipping, coercion, and chained joins.
use super::*;
use crate::types::TIMESTAMP_NANOS;

fn bind_asof(sql: &str) -> EngineResult<LogicalPlan> {
    let mut catalog = MemoryCatalog::new();
    catalog.register(
        "trades",
        table(vec![
            Field::new("ts", TIMESTAMP_NANOS, false),
            Field::new("symbol", DataType::Utf8View, false),
            Field::new("venue", DataType::Utf8View, false),
            Field::new("price", DataType::Int64, false),
        ]),
    );
    catalog.register(
        "quotes",
        table(vec![
            Field::new("bid", DataType::Int64, false),
            Field::new("ask", DataType::Int64, false),
            Field::new("symbol", DataType::Utf8View, false),
            Field::new("venue", DataType::Utf8View, false),
            Field::new("ts", TIMESTAMP_NANOS, false),
        ]),
    );
    catalog.register(
        "fx",
        table(vec![
            Field::new("ts", TIMESTAMP_NANOS, false),
            Field::new("rate", DataType::Int64, false),
        ]),
    );
    catalog.register(
        "events_i32",
        table(vec![
            Field::new("ts", DataType::Int32, false),
            Field::new("k", DataType::Int32, false),
        ]),
    );
    catalog.register(
        "events_i64",
        table(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("k", DataType::Int64, false),
        ]),
    );
    catalog.register(
        "daily",
        table(vec![
            Field::new("day", DataType::Date32, false),
            Field::new("symbol", DataType::Utf8View, false),
        ]),
    );
    let statements = Parser::parse_sql(&GenericDialect {}, sql).unwrap();
    bind(statements, &catalog)
}

fn asof_plan(sql: &str) -> String {
    bind_asof(sql).unwrap().to_string()
}

fn asof_bind_error(sql: &str) -> String {
    expect_bind_error(sql, bind_asof(sql))
}

fn asof_not_supported(sql: &str) -> String {
    expect_not_supported(sql, bind_asof(sql))
}

#[test]
fn binds_basic_asof_join_with_on_and_nullable_right_schema() {
    let plan = bind_asof(
        "SELECT t.ts, t.symbol, t.price, q.bid, q.ask
         FROM trades t
         ASOF JOIN quotes q
           MATCH_CONDITION (t.ts >= q.ts)
           ON t.symbol = q.symbol",
    )
    .unwrap();
    assert_eq!(
        plan.to_string(),
        concat!(
            "Project: #0 ts, #1 symbol, #3 price, #4 bid, #5 ask\n",
            "  AsofJoin: LEFT, match (#0 ts >= #4 ts), on [#1 symbol = #2 symbol]\n",
            "    Scan: trades\n",
            "    Scan: quotes\n",
        )
    );
    let schema = plan.schema();
    assert!(!schema.field(0).is_nullable());
    assert!(!schema.field(2).is_nullable());
    assert!(schema.field(3).is_nullable());
    assert!(schema.field(4).is_nullable());
}

#[test]
fn binds_all_four_match_ops_and_flips_reversed_operands() {
    let cases = [
        ("t.ts >= q.ts", ">="),
        ("t.ts > q.ts", ">"),
        ("t.ts <= q.ts", "<="),
        ("t.ts < q.ts", "<"),
        ("q.ts <= t.ts", ">="),
        ("q.ts < t.ts", ">"),
        ("q.ts >= t.ts", "<="),
        ("q.ts > t.ts", "<"),
    ];
    for (cond, expected_op) in cases {
        let sql = format!(
            "SELECT t.price, q.bid FROM trades t ASOF JOIN quotes q MATCH_CONDITION ({cond}) ON q.symbol = t.symbol"
        );
        assert_eq!(
            asof_plan(&sql),
            format!(
                "Project: #3 price, #4 bid\n  AsofJoin: LEFT, match (#0 ts {expected_op} #4 ts), on [#1 symbol = #2 symbol]\n    Scan: trades\n    Scan: quotes\n"
            ),
            "cond = {cond}"
        );
    }
}

#[test]
fn binds_optional_on_and_multi_key_on_with_parentheses() {
    assert_eq!(
        asof_plan(
            "SELECT t.price, q.bid
             FROM trades t
             ASOF JOIN quotes q MATCH_CONDITION ((t.ts >= q.ts))"
        ),
        concat!(
            "Project: #3 price, #4 bid\n",
            "  AsofJoin: LEFT, match (#0 ts >= #4 ts), on []\n",
            "    Scan: trades\n",
            "    Scan: quotes\n",
        )
    );

    assert_eq!(
        asof_plan(
            "SELECT t.price, q.bid
             FROM trades t
             ASOF JOIN quotes q
               MATCH_CONDITION (t.ts >= q.ts)
               ON (t.symbol = q.symbol) AND (q.venue = t.venue)"
        ),
        concat!(
            "Project: #3 price, #4 bid\n",
            "  AsofJoin: LEFT, match (#0 ts >= #4 ts), on [#1 symbol = #2 symbol, #2 venue = #3 venue]\n",
            "    Scan: trades\n",
            "    Scan: quotes\n",
        )
    );
}

#[test]
fn coerces_match_condition_and_on_keys_across_sides() {
    assert_eq!(
        asof_plan(
            "SELECT a.ts, b.ts AS b_ts
             FROM events_i32 a
             ASOF JOIN events_i64 b
               MATCH_CONDITION (a.ts >= b.ts)
               ON a.k = b.k"
        ),
        concat!(
            "Project: #0 ts, #2 ts AS b_ts\n",
            "  AsofJoin: LEFT, match (CAST(#0 ts AS Int64) >= #0 ts), on [CAST(#1 k AS Int64) = #1 k]\n",
            "    Scan: events_i32\n",
            "    Scan: events_i64\n",
        )
    );

    assert_eq!(
        asof_plan(
            "SELECT d.day, q.bid
             FROM daily d
             ASOF JOIN quotes q
               MATCH_CONDITION (d.day <= q.ts)
               ON d.symbol = q.symbol"
        ),
        concat!(
            "Project: #0 day, #2 bid\n",
            "  AsofJoin: LEFT, match (CAST(#0 day AS Timestamp(ns)) <= #4 ts), on [#1 symbol = #2 symbol]\n",
            "    Scan: daily\n",
            "    Scan: quotes\n",
        )
    );
}

#[test]
fn binds_chained_three_table_asof_join_and_self_join() {
    assert_eq!(
        asof_plan(
            "SELECT t.*, q.bid, f.rate
             FROM trades t
             ASOF JOIN quotes q
               MATCH_CONDITION (t.ts >= q.ts)
               ON t.symbol = q.symbol
             ASOF JOIN fx f
               MATCH_CONDITION (q.ts >= f.ts)"
        ),
        concat!(
            "Project: #0 ts, #1 symbol, #2 venue, #3 price, #4 bid, #10 rate\n",
            "  AsofJoin: LEFT, match (#8 ts >= #0 ts), on []\n",
            "    AsofJoin: LEFT, match (#0 ts >= #4 ts), on [#1 symbol = #2 symbol]\n",
            "      Scan: trades\n",
            "      Scan: quotes\n",
            "    Scan: fx\n",
        )
    );

    assert_eq!(
        asof_plan(
            "SELECT t1.price, t2.price AS prev_price
             FROM trades t1
             ASOF JOIN trades t2
               MATCH_CONDITION (t1.ts > t2.ts)
               ON t1.symbol = t2.symbol"
        ),
        concat!(
            "Project: #3 price, #7 price AS prev_price\n",
            "  AsofJoin: LEFT, match (#0 ts > #0 ts), on [#1 symbol = #1 symbol]\n",
            "    Scan: trades\n",
            "    Scan: trades\n",
        )
    );
}

#[test]
fn rejects_duplicate_qualifiers_and_ambiguous_columns() {
    assert!(
        asof_bind_error(
            "SELECT trades.price FROM trades ASOF JOIN trades MATCH_CONDITION (trades.ts >= trades.ts)"
        )
        .contains("duplicate")
    );
    assert!(
        asof_bind_error(
            "SELECT t.price FROM trades t ASOF JOIN quotes t MATCH_CONDITION (t.ts >= t.ts)"
        )
        .contains("duplicate")
    );
    assert!(
        asof_bind_error(
            "SELECT t.price FROM trades t
             ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts)
             ASOF JOIN fx q MATCH_CONDITION (t.ts >= q.ts)"
        )
        .contains("duplicate")
    );
    assert!(
        asof_bind_error(
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (ts >= q.ts)"
        )
        .contains("ambiguous")
    );
    assert!(
        asof_bind_error(
            "SELECT ts FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts)"
        )
        .contains("ambiguous")
    );
}

#[test]
fn rejects_invalid_match_condition_and_on_clauses() {
    let cases = [
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts IS NOT NULL)",
            "MATCH_CONDITION must be a single",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts = q.ts)",
            "MATCH_CONDITION must use",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts AND t.symbol = q.symbol)",
            "MATCH_CONDITION must use",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= t.ts)",
            "left-side expression with a right-side expression",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.price + q.bid >= 0)",
            "cannot reference both sides",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= timestamp '2024-01-01 00:00:00')",
            "must reference a table column",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.symbol >= q.symbol)",
            "requires a timestamp, integer, or date type",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.price > q.bid",
            "only supports equality comparisons",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = q.symbol OR t.venue = q.venue",
            "only supports equality comparisons",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON t.symbol = t.venue",
            "left-side expression with a right-side expression",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (MAX(t.ts) >= q.ts)",
            "aggregate functions are not allowed",
        ),
        (
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) ON MAX(t.symbol) = q.symbol",
            "aggregate functions are not allowed",
        ),
    ];
    for (sql, expected) in cases {
        let msg = asof_bind_error(sql);
        assert!(msg.contains(expected), "{sql:?} gave {msg:?}");
    }
}

#[test]
fn rejects_unsupported_join_forms() {
    assert!(
        asof_not_supported(
            "SELECT t.price FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts) USING (symbol)"
        )
        .contains("USING")
    );
    assert!(
        asof_not_supported(
            "SELECT t.price FROM trades t GLOBAL ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts)"
        )
        .contains("GLOBAL")
    );
    assert!(
        asof_not_supported(
            "SELECT t.price FROM trades t LEFT JOIN quotes q ON t.symbol = q.symbol"
        )
        .contains("JOIN")
    );
}

#[test]
fn rebases_compound_right_side_expressions_and_supports_where_group_by_order_by() {
    assert_eq!(
        asof_plan(
            "SELECT t.symbol, SUM(t.price) AS total_price, MAX(q.bid) AS max_bid
             FROM trades t
             ASOF JOIN quotes q
               MATCH_CONDITION (q.ts + INTERVAL '1 second' <= t.ts)
               ON t.symbol = q.symbol
             WHERE t.price > 0
             GROUP BY t.symbol
             ORDER BY total_price DESC"
        ),
        concat!(
            "Sort: #1 total_price DESC NULLS FIRST\n",
            "  Project: #0 symbol, #1 SUM(#3 price) AS total_price, #2 MAX(#4 bid) AS max_bid\n",
            "    Aggregate: group by [#1 symbol], aggregates [SUM(#3 price), MAX(#4 bid)]\n",
            "      Filter: #3 price > 0\n",
            "        AsofJoin: LEFT, match (#0 ts >= #4 ts + INTERVAL '1000000000 ns'), on [#1 symbol = #2 symbol]\n",
            "          Scan: trades\n",
            "          Scan: quotes\n",
        )
    );
}
