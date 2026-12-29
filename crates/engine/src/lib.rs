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
use std::path::PathBuf;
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

#[derive(Debug)]
pub struct QueryResult {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
}

pub struct Engine {
    ctx: exec::ExecContext,
    catalog: Arc<dyn Catalog>,
    optimizer: Optimizer,
    threads: usize,
}

impl Engine {
    pub fn new(runtime: Arc<StorageRuntime>, catalog: Arc<dyn Catalog>) -> Self {
        let threads = runtime.threads();
        Self {
            ctx: exec::ExecContext::new(runtime),
            catalog,
            optimizer: Optimizer::default(),
            threads,
        }
    }

    /// Parses, binds (capturing catalog snapshots), optimizes, and plans `sql`
    /// synchronously, then returns a `'static` future that executes the plan on
    /// the engine's shared [`StorageRuntime`].
    ///
    /// Safe to await from any async executor. Dropping the returned future
    /// cancels active scans and aborts spawned worker and finalize tasks.
    pub fn sql_async(
        &self,
        sql: &str,
    ) -> impl Future<Output = EngineResult<QueryResult>> + Send + 'static + use<> {
        let physical = self
            .bind(sql)
            .and_then(|logical| self.optimize_and_plan(logical))
            .map(|(_, physical)| physical);
        let ctx = self.ctx.clone();
        let threads = self.threads;
        async move {
            let physical = physical?;
            exec::execute_async(physical, &ctx, threads).await
        }
    }

    /// # Panics
    ///
    /// Panics if called from a Tokio runtime thread (uses `block_on`).
    /// Async callers should use [`Engine::sql_async`].
    pub fn sql(&self, sql: &str) -> EngineResult<QueryResult> {
        self.ctx.runtime.handle().block_on(self.sql_async(sql))
    }

    pub fn without_optimizer(self) -> Self {
        Self {
            optimizer: Optimizer::none(),
            ..self
        }
    }

    /// Sets per-pipeline worker task parallelism on the shared [`StorageRuntime`].
    ///
    /// # Panics
    ///
    /// Panics if `threads == 0`.
    pub fn with_threads(self, threads: usize) -> Self {
        assert!(threads > 0, "number of threads must be greater than zero");
        Self { threads, ..self }
    }

    /// Sets an approximate in-memory byte budget for spill-capable operators such as hash joins.
    ///
    /// # Panics
    ///
    /// Panics if `bytes == 0`.
    pub fn with_memory_limit(mut self, bytes: usize) -> Self {
        assert!(bytes > 0, "memory limit must be greater than zero");
        self.ctx.memory_limit = Some(bytes);
        self
    }

    /// Sets the parent directory for temporary per-query spill files.
    pub fn with_spill_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.ctx.spill_dir = Some(dir.into());
        self
    }

    /// Disables build-to-probe runtime filters (min/max pruning and Bloom filters).
    pub fn without_runtime_filters(mut self) -> Self {
        self.ctx.enable_runtime_filters = false;
        self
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
        let physical = physical::plan(&optimized, self.ctx.runtime.clone())?;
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
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
        let mut catalog = MemoryCatalog::new();
        catalog.register(
            "people",
            Snapshot::empty(Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8View, true),
            ]))),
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
    fn engine_and_query_result_are_send_sync_and_sql_async_is_send_static() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send_static<T: Send + 'static>(_: T) {}
        fn check_future(engine: &Engine, sql: &str) {
            assert_send_static(engine.sql_async(sql));
        }
        assert_send_sync::<Engine>();
        assert_send_sync::<QueryResult>();
        let _ = check_future;
    }

    #[test]
    #[should_panic]
    fn with_threads_zero_panics() {
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
        let catalog = Arc::new(MemoryCatalog::new());
        let _ = Engine::new(runtime, catalog).with_threads(0);
    }

    #[test]
    fn with_threads_runs_single_and_parallel_on_shared_runtime() {
        let runtime = Arc::new(StorageRuntime::new(2).unwrap());
        let mut catalog = MemoryCatalog::new();
        catalog.register(
            "people",
            Snapshot::empty(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int64,
                false,
            )]))),
        );
        let catalog = Arc::new(catalog);

        let single = Engine::new(runtime.clone(), catalog.clone()).with_threads(1);
        assert!(
            single
                .sql("SELECT id FROM people")
                .unwrap()
                .batches
                .is_empty()
        );

        let parallel = Engine::new(runtime, catalog).with_threads(2);
        assert!(
            parallel
                .sql("SELECT id FROM people")
                .unwrap()
                .batches
                .is_empty()
        );
    }

    #[test]
    #[should_panic(expected = "memory limit must be greater than zero")]
    fn with_memory_limit_zero_panics() {
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
        let catalog = Arc::new(MemoryCatalog::new());
        let _ = Engine::new(runtime, catalog).with_memory_limit(0);
    }

    #[test]
    fn engine_builder_configures_memory_spill_and_runtime_filters() {
        let runtime = Arc::new(StorageRuntime::new(1).unwrap());
        let catalog = Arc::new(MemoryCatalog::new());
        let default_engine = Engine::new(runtime.clone(), catalog.clone());
        assert_eq!(default_engine.ctx.memory_limit, None);
        assert_eq!(default_engine.ctx.spill_dir, None);
        assert!(default_engine.ctx.enable_runtime_filters);

        let configured = Engine::new(runtime, catalog)
            .with_memory_limit(64 * 1024 * 1024)
            .with_spill_dir("/var/tmp/hearth-spill")
            .without_runtime_filters();
        assert_eq!(configured.ctx.memory_limit, Some(64 * 1024 * 1024));
        assert_eq!(
            configured.ctx.spill_dir,
            Some(PathBuf::from("/var/tmp/hearth-spill"))
        );
        assert!(!configured.ctx.enable_runtime_filters);
    }
}
