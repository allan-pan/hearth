use sqlparser::ast::{ObjectName, ObjectNamePart, TableAlias, TableFactor, TableWithJoins};

use super::{BindScope, normalize, not_supported, reject_present};
use crate::catalog::Catalog;
use crate::error::{EngineError, EngineResult};
use crate::logical::LogicalPlan;

pub(super) fn bind_from(
    from: Vec<TableWithJoins>,
    catalog: &dyn Catalog,
) -> EngineResult<(LogicalPlan, BindScope)> {
    let count = from.len();
    let Ok([TableWithJoins { relation, joins }]) = <[TableWithJoins; 1]>::try_from(from) else {
        return Err(match count {
            0 => not_supported("SELECT without FROM"),
            _ => not_supported("more than one table in FROM"),
        });
    };
    if !joins.is_empty() {
        return Err(not_supported("JOIN"));
    }

    let TableFactor::Table {
        name,
        alias,
        args,
        with_hints,
        version,
        with_ordinality,
        partitions,
        json_path,
        sample,
        index_directives,
        inheritance,
    } = relation
    else {
        return Err(not_supported("FROM items other than a table name"));
    };
    let unsupported = [
        ("table functions", args.is_some()),
        ("table hints", !with_hints.is_empty()),
        ("time travel (FOR SYSTEM_TIME)", version.is_some()),
        ("WITH ORDINALITY", with_ordinality),
        ("PARTITION", !partitions.is_empty()),
        ("JSON paths in FROM", json_path.is_some()),
        ("TABLESAMPLE", sample.is_some()),
        ("index hints", !index_directives.is_empty()),
        ("ONLY / table inheritance", inheritance.is_some()),
    ];
    reject_present(&unsupported)?;
    let table = table_name(name)?;
    let qualifier = match alias {
        Some(TableAlias {
            explicit: _,
            name,
            columns,
            at,
        }) => {
            reject_present(&[
                ("table column aliases", !columns.is_empty()),
                ("AT aliases", at.is_some()),
            ])?;
            normalize(&name)
        }
        None => table.clone(),
    };
    let snapshot = catalog
        .table(&table)
        .ok_or_else(|| EngineError::Bind(format!("table {table} does not exist")))?;
    let schema = snapshot.schema.clone();
    Ok((
        LogicalPlan::Scan {
            table,
            snapshot,
            projection: None,
        },
        BindScope::from_table(schema, qualifier),
    ))
}

fn table_name(name: ObjectName) -> EngineResult<String> {
    let ObjectName(parts) = name;
    match <[ObjectNamePart; 1]>::try_from(parts) {
        Ok([ObjectNamePart::Identifier(ident)]) => Ok(normalize(&ident)),
        Ok([ObjectNamePart::Function(_)]) => Err(not_supported("computed table names")),
        Err(_) => Err(not_supported("qualified table names (schema.table)")),
    }
}
