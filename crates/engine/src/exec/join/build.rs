use std::fmt;
use std::sync::{Arc, Mutex};

use arrow::array::{BooleanArray, UInt32Array};
use arrow::compute::{concat_batches, filter_record_batch, take_record_batch};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use tokio::task::JoinSet;

use crate::error::{EngineError, EngineResult};
use crate::exec::hash_table::{GroupConverter, build_converter};
use crate::exec::join::runtime_filter::{
    KeyMinMax, MinMaxAccumulator, RuntimeFilters, SplitBlockBloom,
};
use crate::exec::join::table::PartitionHashTable;
use crate::exec::join::{NUM_PARTITIONS, eval_join_keys, hash_key, partition_of};
use crate::exec::{ExecContext, Sink, SinkResult};
use crate::expr::Expr;
use crate::logical::JoinType;

const PARTITION_FLUSH_ROWS: usize = 1_024;

pub struct HashBuildState {
    pub(crate) right_schema: SchemaRef,
    pub(crate) key_types: Vec<DataType>,
    pub(crate) converter: GroupConverter,
    pub(crate) partitions: Box<[Option<PartitionHashTable>; NUM_PARTITIONS]>,
    pub(crate) null_key_batches: Vec<RecordBatch>,
    pub(crate) runtime_filters: Option<RuntimeFilters>,
}

pub struct HashBuildSink {
    right_schema: SchemaRef,
    right_keys: Vec<Expr>,
    key_types: Vec<DataType>,
    converter: GroupConverter,
    join_type: JoinType,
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
        Ok(Self {
            right_schema,
            right_keys,
            key_types,
            converter,
            join_type,
        })
    }
}

#[derive(Default)]
struct PartitionBuffer {
    batches: Vec<RecordBatch>,
    hashes: Vec<u64>,
}

impl PartitionBuffer {
    fn row_count(&self) -> usize {
        self.hashes.len()
    }

    fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    fn should_flush(&self) -> bool {
        self.row_count() >= PARTITION_FLUSH_ROWS
    }

    fn drain_into(&mut self, dst: &mut PartitionBuffer) {
        if self.batches.is_empty() {
            return;
        }
        dst.batches.append(&mut self.batches);
        dst.hashes.append(&mut self.hashes);
    }
}

pub struct BuildGlobal {
    partitions: Box<[Mutex<PartitionBuffer>; NUM_PARTITIONS]>,
    min_max: Vec<MinMaxAccumulator>,
    collect_rf: bool,
    null_key_batches: Vec<RecordBatch>,
    total_non_null_rows: usize,
}

pub struct BuildLocal {
    staging: Box<[PartitionBuffer; NUM_PARTITIONS]>,
    part_indices: Box<[Vec<u32>; NUM_PARTITIONS]>,
    min_max: Vec<MinMaxAccumulator>,
    null_key_batches: Vec<RecordBatch>,
    non_null_rows: usize,
}

impl BuildLocal {
    fn flush_partition(&mut self, part_id: usize, global: &BuildGlobal) {
        if self.staging[part_id].is_empty() {
            return;
        }
        let mut slot = global.partitions[part_id]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.staging[part_id].drain_into(&mut slot);
    }
}

impl Sink for HashBuildSink {
    type Global = BuildGlobal;
    type Local = BuildLocal;
    type Output = Arc<HashBuildState>;

    fn init_global(&self, ctx: &ExecContext, _worker_count: usize) -> EngineResult<Self::Global> {
        let collect_rf = self.join_type.allows_probe_runtime_filter() && ctx.enable_runtime_filters;
        let min_max = if collect_rf {
            self.key_types.iter().map(MinMaxAccumulator::new).collect()
        } else {
            Vec::new()
        };
        Ok(BuildGlobal {
            partitions: Box::new(std::array::from_fn(|_| {
                Mutex::new(PartitionBuffer::default())
            })),
            min_max,
            collect_rf,
            null_key_batches: Vec::new(),
            total_non_null_rows: 0,
        })
    }

    fn init_local(&self, global: &Self::Global) -> Self::Local {
        let min_max = if global.collect_rf {
            self.key_types.iter().map(MinMaxAccumulator::new).collect()
        } else {
            Vec::new()
        };
        BuildLocal {
            staging: Box::new(std::array::from_fn(|_| PartitionBuffer::default())),
            part_indices: Box::new(std::array::from_fn(|_| Vec::new())),
            min_max,
            null_key_batches: Vec::new(),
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
            if null_count == num_rows {
                if self.join_type.emits_unmatched_build() {
                    local.null_key_batches.push(input);
                }
                return Ok(SinkResult::NeedMoreInput);
            }
            if self.join_type.emits_unmatched_build() {
                let null_mask = BooleanArray::new(!valid.inner(), None);
                let null_batch = filter_record_batch(&input, &null_mask)?;
                debug_assert!(null_batch.num_rows() > 0);
                local.null_key_batches.push(null_batch);
            }
        }

        let batch_non_null = num_rows - null_count;
        local.non_null_rows = local
            .non_null_rows
            .checked_add(batch_non_null)
            .ok_or_else(|| EngineError::Execution("hash join build row count overflow".into()))?;

        if global.collect_rf {
            for (acc, array) in local.min_max.iter_mut().zip(&keys.arrays) {
                acc.update(array.as_ref(), keys.valid.as_ref());
            }
        }

        let key_rows = self.converter.convert_columns(&keys.arrays)?;
        for (row_idx, row) in key_rows.iter().enumerate() {
            if !keys.is_valid(row_idx) {
                continue;
            }
            let hash = hash_key(row.as_ref());
            let part_id = partition_of(hash);
            local.part_indices[part_id].push(row_idx as u32);
            local.staging[part_id].hashes.push(hash);
        }

        for part_id in 0..NUM_PARTITIONS {
            if local.part_indices[part_id].is_empty() {
                continue;
            }
            let full_batch = local.part_indices[part_id].len() == num_rows;
            let part_batch = if full_batch {
                input.clone()
            } else {
                let index_array =
                    UInt32Array::from_iter_values(local.part_indices[part_id].iter().copied());
                take_record_batch(&input, &index_array)?
            };
            local.part_indices[part_id].clear();
            local.staging[part_id].batches.push(part_batch);
            if local.staging[part_id].should_flush() {
                local.flush_partition(part_id, global);
            }
            if full_batch {
                break;
            }
        }

        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, mut local: Self::Local) -> EngineResult<()> {
        for part_id in 0..NUM_PARTITIONS {
            local.staging[part_id].drain_into(
                global.partitions[part_id]
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner()),
            );
        }
        for (dst, src) in global.min_max.iter_mut().zip(local.min_max) {
            dst.merge(src);
        }
        if global.null_key_batches.is_empty() {
            global.null_key_batches = local.null_key_batches;
        } else {
            global.null_key_batches.extend(local.null_key_batches);
        }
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
            partitions,
            min_max,
            collect_rf,
            null_key_batches,
            total_non_null_rows,
        } = global;

        if total_non_null_rows == 0 {
            return Ok(Arc::new(HashBuildState {
                right_schema: self.right_schema.clone(),
                key_types: self.key_types.clone(),
                converter: self.converter.clone(),
                partitions: Box::new(std::array::from_fn(|_| None)),
                null_key_batches,
                runtime_filters: collect_rf.then_some(RuntimeFilters::Empty),
            }));
        }

        let track_matches = self.join_type.emits_unmatched_build();
        let mut non_empty: Vec<(usize, PartitionBuffer)> = partitions
            .into_iter()
            .enumerate()
            .filter_map(|(part_id, slot)| {
                let buffer = slot.into_inner().unwrap_or_else(|e| e.into_inner());
                (!buffer.is_empty()).then_some((part_id, buffer))
            })
            .collect();
        // Sort ascending so worker `.pop()` claims largest partitions first.
        non_empty.sort_by_key(|(_, buffer)| buffer.row_count());

        let task_count = worker_count.max(1).min(non_empty.len());
        let mut built_partitions: Box<[Option<PartitionHashTable>; NUM_PARTITIONS]> =
            Box::new(std::array::from_fn(|_| None));
        let mut bloom = collect_rf
            .then(|| SplitBlockBloom::for_row_count(total_non_null_rows))
            .flatten();

        let bloom = if task_count <= 1 {
            for (part_id, buffer) in non_empty.into_iter().rev() {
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
                built_partitions[part_id] = Some(table);
            }
            bloom.map(Arc::new)
        } else {
            let bloom = bloom.map(Arc::new);
            let queue = Arc::new(Mutex::new(non_empty));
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
                    ctx.runtime.handle(),
                );
            }

            while let Some(joined) = join_set.join_next().await {
                match joined {
                    Ok(Ok(local_built)) => {
                        for (part_id, table) in local_built {
                            built_partitions[part_id] = Some(table);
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
            bloom
        };

        let runtime_filters = if collect_rf {
            let key_ranges: Vec<Option<KeyMinMax>> =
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

        Ok(Arc::new(HashBuildState {
            right_schema: self.right_schema.clone(),
            key_types: self.key_types.clone(),
            converter: self.converter.clone(),
            partitions: built_partitions,
            null_key_batches,
            runtime_filters,
        }))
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

fn concat_or_pop(schema: &SchemaRef, batches: &mut Vec<RecordBatch>) -> EngineResult<RecordBatch> {
    if batches.len() == 1 {
        Ok(batches.pop().unwrap())
    } else {
        let batch = concat_batches(schema, batches.iter())?;
        batches.clear();
        Ok(batch)
    }
}

fn build_partition_table(
    mut buffer: PartitionBuffer,
    schema: &SchemaRef,
    right_keys: &[Expr],
    converter: &GroupConverter,
    track_matches: bool,
) -> EngineResult<PartitionHashTable> {
    let batch = concat_or_pop(schema, &mut buffer.batches)?;
    let keys = eval_join_keys(&batch, right_keys)?;
    debug_assert!(
        keys.all_valid(),
        "null-key rows must be separated before partitioning"
    );
    let key_rows = converter.convert_columns(&keys.arrays)?;
    PartitionHashTable::build(batch, key_rows, Some(buffer.hashes), track_matches)
}
