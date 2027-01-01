use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{Array, Int64Array, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;

use crate::error::EngineResult;
use crate::exec::hash_table::build_converter;
use crate::exec::join::build::{HashBuildSink, HashBuildState};
use crate::exec::join::probe::HashProbeOp;
use crate::exec::join::{hash_key, partition_of};
use crate::exec::{
    CollectSink, ExecContext, LimitOp, PhysicalOperator, SlotId, SlotValue, Source, drive_async,
};
use crate::expr::Expr;
use crate::logical::{JoinType, join_schema};

pub(super) type KvJoinRow = (Option<i64>, Option<String>, Option<i64>, Option<String>);

pub(super) const ALL_JOIN_TYPES: [JoinType; 4] = [
    JoinType::Inner,
    JoinType::Left,
    JoinType::Right,
    JoinType::Full,
];

pub(super) fn test_ctx(threads: usize) -> ExecContext {
    ExecContext::new(Arc::new(StorageRuntime::new(threads).unwrap()))
}

pub(super) fn bounded_ctx(threads: usize, limit: usize, spill_dir: PathBuf) -> ExecContext {
    let mut ctx = test_ctx(threads);
    ctx.memory_limit = Some(limit);
    ctx.spill_dir = Some(spill_dir);
    ctx
}

pub(super) fn kv_schema(k_name: &str, v_name: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(k_name, DataType::Int64, true),
        Field::new(v_name, DataType::Utf8View, true),
    ]))
}

pub(super) fn kv_batch(schema: &SchemaRef, rows: &[(Option<i64>, Option<&str>)]) -> RecordBatch {
    let ks: Vec<Option<i64>> = rows.iter().map(|r| r.0).collect();
    let vs: Vec<Option<&str>> = rows.iter().map(|r| r.1).collect();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ks)),
            Arc::new(StringViewArray::from(vs)),
        ],
    )
    .unwrap()
}

pub(super) fn col(index: usize, name: &str) -> Expr {
    Expr::Column {
        index,
        name: name.to_string(),
    }
}

pub(super) fn partition_of_i64(key: i64) -> usize {
    let converter = build_converter(&[DataType::Int64]).unwrap();
    let rows = converter
        .convert_columns(&[Arc::new(Int64Array::from(vec![key]))])
        .unwrap();
    partition_of(hash_key(rows.row(0).as_ref()))
}

pub(super) struct JoinRun<'a> {
    pub(super) left_schema: &'a SchemaRef,
    pub(super) right_schema: &'a SchemaRef,
    pub(super) left_keys: Vec<Expr>,
    pub(super) right_keys: Vec<Expr>,
    pub(super) join_type: JoinType,
    pub(super) filter: Option<Expr>,
    pub(super) limit: Option<LimitOp>,
}

pub(super) fn run_join_result(
    spec: JoinRun<'_>,
    build_batches: Vec<Vec<RecordBatch>>,
    probe_batches: Vec<Vec<RecordBatch>>,
    ctx: &ExecContext,
) -> EngineResult<(Arc<HashBuildState>, Vec<RecordBatch>)> {
    let build = build_state_result(
        spec.right_schema.clone(),
        spec.right_keys,
        spec.join_type,
        build_batches,
        ctx,
    )?;
    let op = make_probe(
        spec.join_type,
        spec.left_keys,
        spec.filter,
        spec.left_schema,
        spec.right_schema,
    );
    let out = run_probe_result(op, build.clone(), probe_batches, spec.limit, ctx)?;
    Ok((build, out))
}

pub(super) struct PerWorkerSource {
    pub(super) worker_batches: Vec<Vec<RecordBatch>>,
}

impl Source for PerWorkerSource {
    type Global = ();
    type Local = VecDeque<RecordBatch>;

    async fn init_global(
        &self,
        _slots: &[SlotValue],
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Global> {
        Ok(())
    }

    fn init_local(&self, _global: &Self::Global, worker_id: usize) -> Self::Local {
        self.worker_batches
            .get(worker_id)
            .cloned()
            .unwrap_or_default()
            .into()
    }

    async fn next(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
    ) -> EngineResult<Option<RecordBatch>> {
        Ok(local.pop_front())
    }
}

pub(super) fn build_state(
    right_schema: SchemaRef,
    right_keys: Vec<Expr>,
    join_type: JoinType,
    worker_batches: Vec<Vec<RecordBatch>>,
    ctx: &ExecContext,
) -> Arc<HashBuildState> {
    build_state_result(right_schema, right_keys, join_type, worker_batches, ctx).unwrap()
}

pub(super) fn build_state_result(
    right_schema: SchemaRef,
    right_keys: Vec<Expr>,
    join_type: JoinType,
    worker_batches: Vec<Vec<RecordBatch>>,
    ctx: &ExecContext,
) -> EngineResult<Arc<HashBuildState>> {
    let workers = worker_batches.len().max(1);
    let sink = HashBuildSink::new(right_schema, right_keys, join_type)?;
    ctx.runtime.handle().block_on(async {
        drive_async(
            PerWorkerSource { worker_batches },
            Vec::<PhysicalOperator>::new(),
            sink,
            &[],
            ctx,
            workers,
        )
        .await
    })
}

pub(super) fn make_probe(
    join_type: JoinType,
    left_keys: Vec<Expr>,
    filter: Option<Expr>,
    left_schema: &SchemaRef,
    right_schema: &SchemaRef,
) -> HashProbeOp {
    let out_schema = join_schema(left_schema, right_schema, join_type);
    HashProbeOp::new(
        SlotId(0),
        join_type,
        left_keys,
        filter,
        left_schema.clone(),
        out_schema,
    )
    .unwrap()
}

pub(super) fn run_probe(
    op: HashProbeOp,
    build: Arc<HashBuildState>,
    probe_batches: Vec<Vec<RecordBatch>>,
    limit: Option<LimitOp>,
    ctx: &ExecContext,
) -> Vec<RecordBatch> {
    run_probe_result(op, build, probe_batches, limit, ctx).unwrap()
}

pub(super) fn run_probe_result(
    op: HashProbeOp,
    build: Arc<HashBuildState>,
    probe_batches: Vec<Vec<RecordBatch>>,
    limit: Option<LimitOp>,
    ctx: &ExecContext,
) -> EngineResult<Vec<RecordBatch>> {
    let workers = probe_batches.len().max(1);
    let mut ops = vec![PhysicalOperator::HashProbe(op)];
    if let Some(limit) = limit {
        ops.push(PhysicalOperator::Limit(limit));
    }
    let slots = [SlotValue::HashBuild(build)];
    ctx.runtime.handle().block_on(async {
        drive_async(
            PerWorkerSource {
                worker_batches: probe_batches,
            },
            ops,
            CollectSink,
            &slots,
            ctx,
            workers,
        )
        .await
    })
}

pub(super) fn collect_kv_join_rows(batches: &[RecordBatch]) -> Vec<KvJoinRow> {
    let mut rows = Vec::new();
    for batch in batches {
        let lk = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let lv = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        let rk = batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let rv = batch
            .column(3)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push((
                lk.is_valid(i).then(|| lk.value(i)),
                lv.is_valid(i).then(|| lv.value(i).to_string()),
                rk.is_valid(i).then(|| rk.value(i)),
                rv.is_valid(i).then(|| rv.value(i).to_string()),
            ));
        }
    }
    rows.sort();
    rows
}
