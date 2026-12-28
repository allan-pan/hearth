//! SELECT lists, FROM and the statements and clauses accepted.
use super::*;

#[test]
fn binds_columns_in_select_order() {
    assert_eq!(
        plan_text("select name, id from people"),
        "Project: #1 name, #0 id\n  Scan: people\n"
    );
}

#[test]
fn wildcard_expands_to_every_column_in_schema_order() {
    assert_eq!(
        plan_text("select * from people"),
        "Project: #0 id, #1 name\n  Scan: people\n"
    );
}

#[test]
fn alias_names_the_output_column_and_is_case_folded() {
    assert_eq!(
        plan_text("select id as Key from people"),
        "Project: #0 id AS key\n  Scan: people\n"
    );
}

#[test]
fn unquoted_names_are_case_insensitive() {
    assert_eq!(
        plan_text("SELECT NAME FROM People"),
        "Project: #1 name\n  Scan: people\n"
    );
}

#[test]
fn quoted_names_keep_their_case() {
    assert_eq!(
        plan_text(r#"select "name" from "people""#),
        "Project: #1 name\n  Scan: people\n"
    );
    assert!(bind_error_message(r#"select id from "People""#).contains("People"));
    assert!(bind_error_message(r#"select "Name" from people"#).contains("Name"));
}

#[test]
fn unknown_names_are_bind_errors_that_name_them() {
    assert!(bind_error_message("select nme from people").contains("nme"));
    assert!(bind_error_message("select id from persons").contains("persons"));
}

#[test]
fn unsupported_clauses_are_rejected_by_name() {
    let cases = [
        ("select id from people having id = 1", "HAVING"),
        ("select distinct id from people", "DISTINCT"),
        ("select id from people group by all", "GROUP BY ALL"),
        ("select id from people fetch first 1 rows only", "FETCH"),
        ("with p as (select id from people) select id from p", "WITH"),
        ("select id from people union select id from people", "UNION"),
    ];
    for (sql, clause) in cases {
        let msg = not_supported_message(sql);
        assert!(msg.contains(clause), "{sql:?} gave {msg:?}");
    }
}

#[test]
fn unsupported_from_items_are_rejected() {
    let cases = [
        ("select 1", "without FROM"),
        ("select id from people, people", "more than one table"),
        (
            "select p1.id from people p1 cross join people p2",
            "CROSS JOIN",
        ),
        ("select id from people as p(a, b)", "column alias"),
        ("select id from myschema.people", "qualified"),
        (
            "select id from (select id from people)",
            "other than a table",
        ),
    ];
    for (sql, expected) in cases {
        let msg = not_supported_message(sql);
        assert!(msg.contains(expected), "{sql:?} gave {msg:?}");
    }
}

#[test]
fn unsupported_select_items_are_rejected() {
    let cases = [
        ("select id / 2 from people", "/"),
        (
            "select myschema.people.* from people",
            "more than one qualifier",
        ),
        ("select * exclude (id) from people", "EXCLUDE"),
        ("select p.* exclude (id) from people p", "EXCLUDE"),
    ];
    for (sql, expected) in cases {
        let msg = not_supported_message(sql);
        assert!(msg.contains(expected), "{sql:?} gave {msg:?}");
    }
}

#[test]
fn only_a_single_query_statement_is_accepted() {
    assert!(
        not_supported_message("select id from people; select id from people")
            .contains("2 statements")
    );
    assert!(not_supported_message("delete from people").contains("other than SELECT"));
}

#[test]
fn table_aliases_and_qualified_columns_bind_in_select_where_and_group_by() {
    assert_eq!(
        plan_text("SELECT p.name, p.id FROM people p WHERE p.id > 1"),
        concat!(
            "Project: #1 name, #0 id\n",
            "  Filter: #0 id > 1\n",
            "    Scan: people\n",
        )
    );
    assert_eq!(
        plan_text("SELECT P.name, SUM(P.id) FROM people AS p GROUP BY P.name"),
        concat!(
            "Project: #0 name, #1 SUM(#0 id) AS SUM(P.id)\n",
            "  Aggregate: group by [#1 name], aggregates [SUM(#0 id)]\n",
            "    Scan: people\n",
        )
    );
    assert_eq!(
        plan_text("SELECT people.name FROM people WHERE people.id = 1"),
        concat!(
            "Project: #1 name\n",
            "  Filter: #0 id = 1\n",
            "    Scan: people\n",
        )
    );
    assert_eq!(
        plan_text(r#"SELECT "P".name FROM people AS "P""#),
        "Project: #1 name\n  Scan: people\n"
    );
}

#[test]
fn qualified_column_errors_and_three_part_identifiers() {
    assert!(bind_error_message("SELECT people.id FROM people p").contains("people"));
    assert!(bind_error_message("SELECT q.id FROM people p").contains("q"));
    assert!(bind_error_message("SELECT p.missing FROM people p").contains("missing"));
    assert!(bind_error_message(r#"SELECT p.id FROM people AS "P""#).contains("p"));
    assert!(not_supported_message("SELECT db.p.id FROM people p").contains("more than two"));
}

#[test]
fn qualified_wildcard_expands_table_columns_and_rejects_unknown_qualifiers() {
    assert_eq!(
        plan_text("SELECT people.* FROM people"),
        "Project: #0 id, #1 name\n  Scan: people\n"
    );
    assert_eq!(
        plan_text("SELECT P.*, p.id AS extra FROM people AS p"),
        "Project: #0 id, #1 name, #0 id AS extra\n  Scan: people\n"
    );
    assert_eq!(
        plan_text(r#"SELECT "P".* FROM people AS "P""#),
        "Project: #0 id, #1 name\n  Scan: people\n"
    );
    assert!(bind_error_message("SELECT people.* FROM people p").contains("people"));
    assert!(bind_error_message("SELECT q.* FROM people p").contains("q"));
    assert!(bind_error_message(r#"SELECT p.* FROM people AS "P""#).contains("p"));
}
