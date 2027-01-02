use std::fmt;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use arrow::array::BooleanArray;
use arrow::compute::filter_record_batch;
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use storage::runtime::StorageRuntime;
use tokio::task::JoinSet;

use crate::error::{EngineError, EngineResult};
use crate::exec::hash_table::{GroupConverter, build_converter};
use crate::exec::join::build_spill::{
    BuildSpillPool, FinalizedSpills, PartitionBuffer, SCATTER_FLUSH_ROWS,
    reconcile_built_drain_headroom,
};
use crate::exec::join::runtime_filter::{
    KeyBounds, MinMaxAccumulator, RuntimeFilterDemand, RuntimeFilters, SplitBlockBloom,
};
use crate::exec::join::table::PartitionHashTable;
use crate::exec::join::{
    BatchBuffer, NUM_PARTITIONS, compact_utf8_view, concat_or_pop, eval_join_keys, hash_key,
    partition_of, schema_has_utf8_view, take_partition_batch, worker_staging_byte_cap,
};
use crate::exec::spill::{SpillDir, SpillFile};
use crate::exec::{ExecContext, Sink, SinkResult};
use crate::expr::Expr;
use crate::logical::JoinType;

pub(crate) struct SpilledBuild {
    pub(crate) file: SpillFile,
    pub(crate) key_bytes: usize,
}

impl SpilledBuild {
    pub(crate) fn projected_table_bytes(&self, track_matches: bool) -> usize {
        PartitionHashTable::estimate_total_bytes(
            self.file.byte_size(),
            self.file.row_count(),
            self.key_bytes,
            track_matches,
        )
    }
}

pub(crate) enum BuildPartition {
    Empty,
    Resident(PartitionHashTable),
    Spilled(SpilledBuild),
}

pub(crate) enum BuildNullKeys {
    Resident(Vec<RecordBatch>),
    Spilled(SpillFile),
}

pub struct HashBuildState {
    pub(crate) join_type: JoinType,
    pub(crate) right_schema: SchemaRef,
    pub(crate) right_keys: Vec<Expr>,
    pub(crate) key_types: Vec<DataType>,
    pub(crate) converter: GroupConverter,
    pub(crate) partitions: Box<[BuildPartition; NUM_PARTITIONS]>,
    pub(crate) null_keys: BuildNullKeys,
    pub(crate) runtime_filters: Option<RuntimeFilters>,
    pub(crate) spill_dir: Arc<SpillDir>,
    has_spilled: bool,
}

impl HashBuildState {
    pub(crate) fn has_spilled(&self) -> bool {
        self.has_spilled
    }

    pub(crate) fn pinned_resident_bytes(&self) -> usize {
        let tables_bytes: usize = self
            .partitions
            .iter()
            .filter_map(|p| match p {
                BuildPartition::Resident(t) => Some(t.estimated_bytes()),
                BuildPartition::Empty | BuildPartition::Spilled(_) => None,
            })
            .sum();
        let nulls_bytes: usize = match &self.null_keys {
            BuildNullKeys::Resident(batches) => {
                batches.iter().map(RecordBatch::get_array_memory_size).sum()
            }
            BuildNullKeys::Spilled(_) => 0,
        };
        let bloom_bytes = match &self.runtime_filters {
            Some(RuntimeFilters::Active {
                bloom: Some(bloom), ..
            }) => bloom.byte_size(),
            _ => 0,
        };
        tables_bytes
            .saturating_add(nulls_bytes)
            .saturating_add(bloom_bytes)
    }
}

pub struct HashBuildSink {
    pub(super) right_schema: SchemaRef,
    right_keys: Vec<Expr>,
    pub(super) key_types: Vec<DataType>,
    converter: GroupConverter,
    pub(super) join_type: JoinType,
    has_utf8_view: bool,
    runtime_filter_demand: RuntimeFilterDemand,
}

impl HashBuildSink {
    pub fn new(
        right_schema: SchemaRef,
        right_keys: Vec<Expr>,
        join_type: JoinType,
    ) -> EngineResult<Self> {
        if right_keys.is_empty() {
            return Err(EngineError::Execution(
                "hash join build requires at least one equality key".to_string(),
            ));
        }
        let key_types: Vec<DataType> = right_keys
            .iter()
            .map(|expr| expr.data_type(&right_schema))
            .collect();
        let converter = build_converter(&key_types)?;
        let has_utf8_view = schema_has_utf8_view(&right_schema);
        let runtime_filter_demand = if join_type.allows_probe_runtime_filter() {
            RuntimeFilterDemand::MinMaxAndBloom
        } else {
            RuntimeFilterDemand::None
        };
        Ok(Self {
            right_schema,
            right_keys,
            key_types,
            converter,
            join_type,
            has_utf8_view,
            runtime_filter_demand,
        })
    }

    pub(crate) fn key_types(&self) -> &[DataType] {
        &self.key_types
    }

    pub(crate) fn set_runtime_filter_demand(&mut self, demand: RuntimeFilterDemand) {
        self.runtime_filter_demand = if self.join_type.allows_probe_runtime_filter() {
            demand
        } else {
            RuntimeFilterDemand::None
        };
    }

    #[cfg(test)]
    pub(crate) fn runtime_filter_demand(&self) -> RuntimeFilterDemand {
        self.runtime_filter_demand
    }

    async fn build_resident_partitions(
        &self,
        mut resident: Vec<(usize, PartitionBuffer)>,
        task_count: usize,
        mut bloom: Option<SplitBlockBloom>,
        out: &mut [BuildPartition; NUM_PARTITIONS],
        runtime: &StorageRuntime,
    ) -> EngineResult<Option<Arc<SplitBlockBloom>>> {
        let track_matches = self.join_type.emits_unmatched_build();
        if resident.is_empty() || task_count <= 1 {
            for (part_id, buffer) in resident {
                if let Some(bloom) = bloom.as_mut() {
                    for &hash in &buffer.hashes {
                        bloom.insert_mut(hash);
                    }
                }
                let table = build_partition_table(
                    buffer,
                    &self.right_schema,
                    &self.right_keys,
                    &self.converter,
                    track_matches,
                )?;
                out[part_id] = BuildPartition::Resident(table);
            }
            return Ok(bloom.map(Arc::new));
        }

        resident.sort_by_key(|(_, buffer)| buffer.row_count());
        let bloom = bloom.map(Arc::new);
        let queue = Arc::new(Mutex::new(resident));
        let mut join_set = JoinSet::new();
        for _ in 0..task_count {
            let queue = queue.clone();
            let schema = self.right_schema.clone();
            let right_keys = self.right_keys.clone();
            let converter = self.converter.clone();
            let bloom = bloom.clone();
            join_set.spawn_on(
                async move {
                    let mut local_built = Vec::new();
                    loop {
                        let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
                        let Some((part_id, buffer)) = next else {
                            break;
                        };
                        if let Some(bloom) = bloom.as_deref() {
                            for &hash in &buffer.hashes {
                                bloom.insert(hash);
                            }
                        }
                        let table = match build_partition_table(
                            buffer,
                            &schema,
                            &right_keys,
                            &converter,
                            track_matches,
                        ) {
                            Ok(table) => table,
                            Err(err) => {
                                queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
                                return Err(err);
                            }
                        };
                        local_built.push((part_id, table));
                        tokio::task::consume_budget().await;
                    }
                    Ok::<_, EngineError>(local_built)
                },
                runtime.handle(),
            );
        }

        while let Some(joined) = join_set.join_next().await {
            match joined {
                Ok(Ok(local_built)) => {
                    for (part_id, table) in local_built {
                        out[part_id] = BuildPartition::Resident(table);
                    }
                }
                Ok(Err(err)) => {
                    queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    return Err(err);
                }
                Err(join_err) if join_err.is_panic() => {
                    queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    std::panic::resume_unwind(join_err.into_panic());
                }
                Err(join_err) => {
                    queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    return Err(EngineError::Execution(format!(
                        "hash join build finalize task failed: {join_err}"
                    )));
                }
            }
        }
        Ok(bloom)
    }
}

pub struct BuildGlobal {
    pool: BuildSpillPool,
    min_max: Vec<MinMaxAccumulator>,
    runtime_filter_demand: RuntimeFilterDemand,
    staging_byte_cap: Option<usize>,
    total_non_null_rows: usize,
}

pub struct BuildLocal {
    staging: Box<[PartitionBuffer; NUM_PARTITIONS]>,
    null_staging: BatchBuffer,
    staging_bytes: usize,
    part_indices: Box<[Vec<u32>; NUM_PARTITIONS]>,
    part_hashes: Box<[Vec<u64>; NUM_PARTITIONS]>,
    part_key_bytes: [usize; NUM_PARTITIONS],
    min_max: Vec<MinMaxAccumulator>,
    non_null_rows: usize,
}

impl BuildLocal {
    async fn flush_partition(&mut self, part_id: usize, global: &BuildGlobal) -> EngineResult<()> {
        if self.staging[part_id].is_empty() {
            return Ok(());
        }
        let buffer = std::mem::take(&mut self.staging[part_id]);
        self.staging_bytes = self.staging_bytes.saturating_sub(buffer.total_bytes());
        global.pool.append_partition(part_id, buffer).await
    }

    async fn flush_null_staging(&mut self, global: &BuildGlobal) -> EngineResult<()> {
        if self.null_staging.is_empty() {
            return Ok(());
        }
        let buffer = std::mem::take(&mut self.null_staging);
        self.staging_bytes = self.staging_bytes.saturating_sub(buffer.bytes);
        global.pool.append_null_buffer(buffer).await
    }

    async fn enforce_budget(&mut self, global: &BuildGlobal) -> EngineResult<()> {
        if let Some(cap) = global.staging_byte_cap
            && self.staging_bytes > cap
        {
            let target = cap / 2;
            while self.staging_bytes > target {
                let (part_id, pbytes) = self
                    .staging
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, buf)| buf.total_bytes())
                    .map(|(idx, buf)| (idx, buf.total_bytes()))
                    .expect("staging has NUM_PARTITIONS buckets");
                if self.null_staging.bytes > pbytes {
                    self.flush_null_staging(global).await?;
                } else if pbytes > 0 {
                    self.flush_partition(part_id, global).await?;
                } else {
                    break;
                }
            }
        }
        global.pool.evict_if_over_limit().await
    }
}

impl Sink for HashBuildSink {
    type Global = BuildGlobal;
    type Local = BuildLocal;
    type Output = Arc<HashBuildState>;

    fn init_global(&self, ctx: &ExecContext, worker_count: usize) -> EngineResult<Self::Global> {
        if ctx.memory_limit == Some(0) {
            return Err(EngineError::Execution(
                "hash join memory limit must be greater than zero".to_string(),
            ));
        }
        let runtime_filter_demand =
            if ctx.enable_runtime_filters && self.join_type.allows_probe_runtime_filter() {
                self.runtime_filter_demand
            } else {
                RuntimeFilterDemand::None
            };
        let min_max = if runtime_filter_demand.tracks_min_max() {
            self.key_types.iter().map(MinMaxAccumulator::new).collect()
        } else {
            Vec::new()
        };
        let staging_byte_cap = worker_staging_byte_cap(ctx.memory_limit, worker_count);
        Ok(BuildGlobal {
            pool: BuildSpillPool::new(
                self.right_schema.clone(),
                runtime_filter_demand.tracks_bloom(),
                ctx.memory_limit,
                ctx.spill_dir.as_deref(),
                ctx.runtime.clone(),
            ),
            min_max,
            runtime_filter_demand,
            staging_byte_cap,
            total_non_null_rows: 0,
        })
    }

    fn init_local(&self, global: &Self::Global) -> Self::Local {
        let min_max = if global.runtime_filter_demand.tracks_min_max() {
            self.key_types.iter().map(MinMaxAccumulator::new).collect()
        } else {
            Vec::new()
        };
        BuildLocal {
            staging: Box::new(std::array::from_fn(|_| PartitionBuffer::default())),
            null_staging: BatchBuffer::default(),
            staging_bytes: 0,
            part_indices: Box::new(std::array::from_fn(|_| Vec::new())),
            part_hashes: Box::new(std::array::from_fn(|_| Vec::new())),
            part_key_bytes: [0; NUM_PARTITIONS],
            min_max,
            non_null_rows: 0,
        }
    }

    async fn sink(
        &self,
        global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        let num_rows = input.num_rows();
        if num_rows == 0 {
            return Ok(SinkResult::NeedMoreInput);
        }
        if num_rows >= u32::MAX as usize {
            return Err(EngineError::Execution(
                "hash join build batch exceeds u32::MAX - 1 rows".to_string(),
            ));
        }

        let keys = eval_join_keys(&input, &self.right_keys)?;
        let null_count = keys.valid.as_ref().map_or(0, |v| v.null_count());
        if let Some(valid) = keys.valid.as_ref() {
            if self.join_type.emits_unmatched_build() {
                let null_batch = if null_count == num_rows {
                    input.clone()
                } else {
                    let null_mask = BooleanArray::new(!valid.inner(), None);
                    let filtered = filter_record_batch(&input, &null_mask)?;
                    debug_assert!(filtered.num_rows() > 0);
                    if self.has_utf8_view {
                        compact_utf8_view(filtered)?
                    } else {
                        filtered
                    }
                };
                let added = local.null_staging.push(null_batch);
                local.staging_bytes = local.staging_bytes.saturating_add(added);
                if local.null_staging.rows >= SCATTER_FLUSH_ROWS {
                    local.flush_null_staging(global).await?;
                }
            }
            if null_count == num_rows {
                if self.join_type.emits_unmatched_build() {
                    local.enforce_budget(global).await?;
                }
                return Ok(SinkResult::NeedMoreInput);
            }
        }

        let batch_non_null = num_rows - null_count;
        local.non_null_rows = local
            .non_null_rows
            .checked_add(batch_non_null)
            .ok_or_else(|| EngineError::Execution("hash join build row count overflow".into()))?;

        if global.runtime_filter_demand.tracks_min_max() {
            for (acc, array) in local.min_max.iter_mut().zip(&keys.arrays) {
                acc.update(array.as_ref(), keys.valid.as_ref());
            }
        }

        let key_rows = self.converter.convert_columns(&keys.arrays)?;
        for (row_idx, row) in key_rows.iter().enumerate() {
            if !keys.is_valid(row_idx) {
                continue;
            }
            let bytes = row.as_ref();
            let hash = hash_key(bytes);
            let part_id = partition_of(hash);
            local.part_indices[part_id].push(row_idx as u32);
            local.part_hashes[part_id].push(hash);
            local.part_key_bytes[part_id] =
                local.part_key_bytes[part_id].saturating_add(bytes.len());
        }

        for part_id in 0..NUM_PARTITIONS {
            let added_rows = local.part_indices[part_id].len();
            if added_rows == 0 {
                continue;
            }
            let full_batch = added_rows == num_rows;
            let part_batch =
                take_partition_batch(&input, &local.part_indices[part_id], self.has_utf8_view)?;
            local.part_indices[part_id].clear();
            let batch_bytes = local.staging[part_id].data.push(part_batch);
            local.staging[part_id]
                .hashes
                .append(&mut local.part_hashes[part_id]);
            local.staging[part_id].key_bytes = local.staging[part_id]
                .key_bytes
                .saturating_add(local.part_key_bytes[part_id]);
            local.part_key_bytes[part_id] = 0;
            debug_assert_eq!(
                local.staging[part_id].row_count(),
                local.staging[part_id].hashes.len()
            );
            let added_bytes =
                batch_bytes.saturating_add(added_rows.saturating_mul(size_of::<u64>()));
            local.staging_bytes = local.staging_bytes.saturating_add(added_bytes);
            if local.staging[part_id].should_flush() {
                local.flush_partition(part_id, global).await?;
            }
            if global
                .staging_byte_cap
                .is_some_and(|cap| local.staging_bytes > cap)
            {
                local.enforce_budget(global).await?;
            }
            if full_batch {
                break;
            }
        }

        local.enforce_budget(global).await?;
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, mut local: Self::Local) -> EngineResult<()> {
        for part_id in 0..NUM_PARTITIONS {
            if !local.staging[part_id].is_empty() {
                let buffer = std::mem::take(&mut local.staging[part_id]);
                global.pool.combine_partition(part_id, buffer);
            }
        }
        for (dst, src) in global.min_max.iter_mut().zip(local.min_max) {
            dst.merge(src);
        }
        global.pool.combine_null_buffer(local.null_staging);
        global.total_non_null_rows = global
            .total_non_null_rows
            .checked_add(local.non_null_rows)
            .ok_or_else(|| EngineError::Execution("hash join build row count overflow".into()))?;
        Ok(())
    }

    async fn finalize(
        &self,
        global: Self::Global,
        ctx: &ExecContext,
        worker_count: usize,
    ) -> EngineResult<Self::Output> {
        let BuildGlobal {
            pool,
            min_max,
            runtime_filter_demand,
            staging_byte_cap: _,
            total_non_null_rows,
        } = global;
        let FinalizedSpills {
            resident,
            mut built_partitions,
            null_keys,
            spill_dir,
            has_spilled,
            spilled_bloom,
            bloom_headroom,
        } = pool
            .finish_spills(self.join_type.emits_unmatched_build(), total_non_null_rows)
            .await?;

        if total_non_null_rows == 0 {
            return Ok(Arc::new(HashBuildState {
                join_type: self.join_type,
                right_schema: self.right_schema.clone(),
                right_keys: self.right_keys.clone(),
                key_types: self.key_types.clone(),
                converter: self.converter.clone(),
                partitions: built_partitions,
                null_keys,
                runtime_filters: runtime_filter_demand
                    .tracks_empty()
                    .then_some(RuntimeFilters::Empty),
                spill_dir,
                has_spilled: false,
            }));
        }

        let task_count = worker_count.max(1).min(resident.len());

        let bloom = if has_spilled {
            spilled_bloom
        } else if runtime_filter_demand.tracks_bloom() {
            SplitBlockBloom::for_row_count_within(total_non_null_rows, bloom_headroom)
        } else {
            None
        };

        let bloom = self
            .build_resident_partitions(
                resident,
                task_count,
                bloom,
                &mut built_partitions,
                &ctx.runtime,
            )
            .await?;

        let runtime_filters = if runtime_filter_demand.tracks_min_max() {
            let key_ranges: Vec<Option<KeyBounds>> =
                min_max.into_iter().map(MinMaxAccumulator::finish).collect();
            (key_ranges.iter().any(Option::is_some) || bloom.is_some()).then(|| {
                RuntimeFilters::Active {
                    key_ranges,
                    bloom,
                    converter: self.converter.clone(),
                }
            })
        } else {
            None
        };

        let mut state = HashBuildState {
            join_type: self.join_type,
            right_schema: self.right_schema.clone(),
            right_keys: self.right_keys.clone(),
            key_types: self.key_types.clone(),
            converter: self.converter.clone(),
            partitions: built_partitions,
            null_keys,
            runtime_filters,
            spill_dir,
            has_spilled,
        };
        if has_spilled && let Some(limit) = ctx.memory_limit {
            reconcile_built_drain_headroom(
                &mut state,
                limit,
                self.join_type.emits_unmatched_build(),
                &ctx.runtime,
            )
            .await?;
        }
        Ok(Arc::new(state))
    }
}

impl fmt::Display for HashBuildSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HashBuildSink: {}, keys=[", self.join_type)?;
        for (i, key) in self.right_keys.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{key}")?;
        }
        write!(f, "]")
    }
}

fn build_partition_table(
    mut buffer: PartitionBuffer,
    schema: &SchemaRef,
    right_keys: &[Expr],
    converter: &GroupConverter,
    track_matches: bool,
) -> EngineResult<PartitionHashTable> {
    let batch = concat_or_pop(schema, &mut buffer.data.batches)?;
    let keys = eval_join_keys(&batch, right_keys)?;
    debug_assert!(
        keys.all_valid(),
        "null-key rows must be separated before partitioning"
    );
    let key_rows = converter.convert_columns(&keys.arrays)?;
    PartitionHashTable::build(batch, key_rows, Some(buffer.hashes), track_matches)
}
