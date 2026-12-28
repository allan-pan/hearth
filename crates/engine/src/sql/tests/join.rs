//! SQL equijoin binding: INNER, LEFT, RIGHT, FULL, residual ON predicates, coercion, and errors.
use super::*;

#[test]
fn binds_all_four_join_types_and_sets_output_nullability() {
    let cases = [
        ("JOIN", "INNER", [false, true, false, false]),
        ("INNER JOIN", "INNER", [false, true, false, false]),
        ("LEFT JOIN", "LEFT", [false, true, true, true]),
        ("LEFT OUTER JOIN", "LEFT", [false, true, true, true]),
        ("RIGHT JOIN", "RIGHT", [true, true, false, false]),
        ("RIGHT OUTER JOIN", "RIGHT", [true, true, false, false]),
        ("FULL JOIN", "FULL", [true, true, true, true]),
        ("FULL OUTER JOIN", "FULL", [true, true, true, true]),
    ];

    for (sql_join, label, expected_nullability) in cases {
        let sql = format!(
            "SELECT p.id, p.name, o.id AS oid, o.shipdate \
             FROM people p {sql_join} orders o ON p.id = o.id"
        );
        let plan = bind_sql(&sql).unwrap();
        assert_eq!(
            plan.to_string(),
            format!(
                "Project: #0 id, #1 name, #2 id AS oid, #3 shipdate\n  \
                 Join: {label}, on [#0 id = #0 id]\n    \
                 Scan: people\n    \
                 Scan: orders\n"
            ),
            "sql_join={sql_join}"
        );
        let got: Vec<bool> = plan
            .schema()
            .fields()
            .iter()
            .map(|f| f.is_nullable())
            .collect();
        assert_eq!(got, expected_nullability, "sql_join={sql_join}");
    }
}

#[test]
fn flips_reversed_keys_and_splits_compound_on_into_eq_keys_and_residual_filter() {
    let plan = plan_text(
        "SELECT p.id, i.qty \
         FROM people p \
         LEFT JOIN items i \
           ON i.id = p.id \
          AND i.qty > 10 \
          AND p.id < i.qty \
          AND p.id = p.id",
    );
    assert_eq!(
        plan,
        concat!(
            "Project: #0 id, #3 qty\n",
            "  Join: LEFT, on [#0 id = #0 id], filter [#3 qty > 10 AND #0 id < CAST(#3 qty AS Int64) AND #0 id = #0 id]\n",
            "    Scan: people\n",
            "    Scan: items\n",
        )
    );
}

#[test]
fn coerces_key_types_and_binds_compound_key_expressions_and_chained_joins() {
    let coerced = plan_text(
        "SELECT p.id, i.qty \
         FROM people p \
         JOIN items i ON p.id = i.qty AND p.id + 1 = i.id",
    );
    assert_eq!(
        coerced,
        concat!(
            "Project: #0 id, #3 qty\n",
            "  Join: INNER, on [#0 id = CAST(#1 qty AS Int64), #0 id + 1 = #0 id]\n",
            "    Scan: people\n",
            "    Scan: items\n",
        )
    );

    let chained = plan_text(
        "SELECT p.name, o.shipdate, i.price \
         FROM people p \
         JOIN orders o ON p.id = o.id \
         RIGHT JOIN items i ON o.id = i.id",
    );
    assert_eq!(
        chained,
        concat!(
            "Project: #1 name, #3 shipdate, #6 price\n",
            "  Join: RIGHT, on [#2 id = #0 id]\n",
            "    Join: INNER, on [#0 id = #0 id]\n",
            "      Scan: people\n",
            "      Scan: orders\n",
            "    Scan: items\n",
        )
    );
    let schema = schema_of(
        "SELECT p.id, o.shipdate, i.price \
         FROM people p \
         JOIN orders o ON p.id = o.id \
         RIGHT JOIN items i ON o.id = i.id",
    );
    assert_eq!(
        schema,
        vec![
            field("id", DataType::Int64, true),
            field("shipdate", DataType::Date32, true),
            field("price", DataType::Decimal128(15, 2), false),
        ]
    );
}

#[test]
fn rejects_unsupported_join_forms_and_non_equijoins() {
    let cases = [
        (
            "SELECT p.id FROM people p CROSS JOIN orders o",
            "CROSS JOIN",
        ),
        (
            "SELECT p.id FROM people p NATURAL JOIN orders o",
            "NATURAL JOIN",
        ),
        (
            "SELECT p.id FROM people p JOIN orders o USING (id)",
            "USING",
        ),
        (
            "SELECT p.id FROM people p JOIN orders o ON p.id > o.id",
            "non-equijoin",
        ),
        (
            "SELECT p.id FROM people p JOIN orders o ON p.id = 1 AND o.id = 1",
            "non-equijoin",
        ),
        (
            "SELECT p.id FROM people p JOIN orders o ON p.id = o.id OR p.id = 1",
            "non-equijoin",
        ),
        (
            "SELECT p.id FROM people p JOIN orders o ON p.id + o.id = 10",
            "non-equijoin",
        ),
        (
            "SELECT p.id FROM people p LEFT SEMI JOIN orders o ON p.id = o.id",
            "SEMI JOIN",
        ),
        (
            "SELECT p.id FROM people p LEFT ANTI JOIN orders o ON p.id = o.id",
            "ANTI JOIN",
        ),
    ];
    for (sql, expected) in cases {
        let msg = not_supported_message(sql);
        assert!(msg.contains(expected), "{sql:?} gave {msg:?}");
    }
}

#[test]
fn rejects_invalid_on_clauses_duplicate_aliases_and_ambiguous_columns() {
    let cases = [
        (
            "SELECT p.id FROM people p JOIN orders o ON p.id + o.id",
            "boolean",
        ),
        (
            "SELECT p.id FROM people p JOIN orders o ON MAX(p.id) = o.id",
            "aggregate functions are not allowed",
        ),
        (
            "SELECT people.id FROM people JOIN people ON people.id = people.id",
            "duplicate",
        ),
        (
            "SELECT id FROM people p JOIN orders o ON p.id = o.id",
            "ambiguous",
        ),
        (
            "SELECT p.id FROM people p JOIN orders o ON id = o.id",
            "ambiguous",
        ),
    ];
    for (sql, expected) in cases {
        let msg = bind_error_message(sql);
        assert!(msg.contains(expected), "{sql:?} gave {msg:?}");
    }
}
