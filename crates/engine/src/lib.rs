//! Query engine. Reads tables through the `storage` crate.
use crate::catalog::Catalog;
use crate::error::EngineResult;
use crate::logical::LogicalPlan;
use crate::optimizer::Optimizer;
use crate::physical::PhysicalPlan;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
use std::sync::Arc;
use storage::runtime::StorageRuntime;

pub mod catalog;
pub mod error;
mod exec;
mod expr;
mod logical;
mod optimizer;
mod physical;
mod sql;
mod types;

pub struct QueryResult {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
}

pub struct Engine {
    runtime: Arc<StorageRuntime>,
    catalog: Arc<dyn Catalog>,
    optimizer: Optimizer,
    executor: exec::Executor,
}

impl Engine {
    pub fn new(runtime: Arc<StorageRuntime>, catalog: Arc<dyn Catalog>) -> Self {
        let threads = runtime.cpu_threads();
        Self {
            runtime,
            catalog,
            optimizer: Optimizer::default(),
            executor: exec::Executor::new(threads),
        }
    }

    pub fn sql(&self, sql: &str) -> EngineResult<QueryResult> {
        let logical = self.bind(sql)?;
        let (_, physical) = self.optimize_and_plan(logical)?;
        self.executor.execute(physical)
    }

    pub fn without_optimizer(self) -> Self {
        self.with_optimizer(Optimizer::none())
    }

    fn with_optimizer(self, optimizer: Optimizer) -> Self {
        Self { optimizer, ..self }
    }

    pub fn with_threads(self, threads: usize) -> Self {
        Self {
            executor: exec::Executor::new(threads),
            ..self
        }
    }

    pub fn explain(&self, sql: &str) -> EngineResult<String> {
        let logical = self.bind(sql)?;
        let bound = logical.to_string();
        let (optimized, physical) = self.optimize_and_plan(logical)?;
        Ok(format!(
            "== Bound Logical Plan ==\n{bound}== Optimized Logical Plan ==\n{optimized}== Physical Plan ==\n{physical}\n"
        ))
    }

    fn bind(&self, sql: &str) -> EngineResult<LogicalPlan> {
        let statements = Parser::parse_sql(&GenericDialect {}, sql)?;
        sql::bind(statements, self.catalog.as_ref())
    }

    fn optimize_and_plan(&self, logical: LogicalPlan) -> EngineResult<(LogicalPlan, PhysicalPlan)> {
        let optimized = self.optimizer.optimize(logical)?;
        let physical = physical::plan(&optimized, self.runtime.clone())?;
        Ok((optimized, physical))
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field, Schema};
    use storage::table::Snapshot;

    use super::*;
    use crate::catalog::MemoryCatalog;

    #[test]
    fn explain_renders_bound_optimized_and_physical_plans() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let mut catalog = MemoryCatalog::new();
        catalog.register(
            "people",
            Snapshot {
                version: 0,
                files: Vec::new(),
                schema: Arc::new(Schema::new(vec![
                    Field::new("id", DataType::Int64, false),
                    Field::new("name", DataType::Utf8View, true),
                ])),
            },
        );
        let engine = Engine::new(runtime, Arc::new(catalog)).without_optimizer();
        let out = engine
            .explain("SELECT name FROM people WHERE id > 1")
            .unwrap();
        assert_eq!(
            out,
            concat!(
                "== Bound Logical Plan ==\n",
                "Project: #1 name\n",
                "  Filter: #0 id > 1\n",
                "    Scan: people\n",
                "== Optimized Logical Plan ==\n",
                "Project: #1 name\n",
                "  Filter: #0 id > 1\n",
                "    Scan: people\n",
                "== Physical Plan ==\n",
                "P1: Scan(people, filter=[id > 1]) → Filter: #0 id > 1 → Project: #1 name → CollectSink\n",
            )
        );
    }

    #[test]
    fn engine_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Engine>();
    }

    #[test]
    #[should_panic]
    fn with_threads_zero_panics() {
        let runtime = Arc::new(StorageRuntime::new(1, 1).unwrap());
        let catalog = Arc::new(MemoryCatalog::new());
        let _ = Engine::new(runtime, catalog).with_threads(0);
    }

    #[test]
    fn pool_initializes_lazily_only_on_parallel_execution() {
        let runtime = Arc::new(StorageRuntime::new(1, 2).unwrap());
        let mut catalog = MemoryCatalog::new();
        catalog.register(
            "people",
            Snapshot {
                version: 0,
                files: Vec::new(),
                schema: Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)])),
            },
        );
        let catalog = Arc::new(catalog);

        let engine = Engine::new(runtime.clone(), catalog.clone()).with_threads(2);
        assert!(!engine.executor.has_pool());
        engine.explain("SELECT id FROM people").unwrap();
        assert!(!engine.executor.has_pool());

        let single = Engine::new(runtime.clone(), catalog.clone()).with_threads(1);
        single.sql("SELECT id FROM people").unwrap();
        assert!(!single.executor.has_pool());

        engine.sql("SELECT id FROM people").unwrap();
        assert!(engine.executor.has_pool());
    }
}
