//! Sequential async file-run readers and zero-merge disjoint streaming.

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use futures::{Stream, StreamExt};
use vortex::array::ArrayRef as VortexArrayRef;
use vortex::error::VortexResult;
use vortex::expr::Expression;
use vortex::file::VortexFile;
use vortex::layout::scan::repeated_scan::RepeatedScan;
use vortex::session::VortexSession;

use crate::error::StorageResult;
use crate::ordered::OrderedScanShared;
use crate::stream::{CancelToken, PrefetchReader, to_record_batch};

type VortexArrayStream = Pin<Box<dyn Stream<Item = VortexResult<VortexArrayRef>> + Send>>;

#[derive(Clone)]
pub(super) struct FileRunSpec {
    pub(super) file: VortexFile,
    pub(super) ranges: Vec<Range<u64>>,
    pub(super) block_rows: NonZeroU32,
}

fn prepare_file_scan(
    file: &VortexFile,
    proj_expr: &Expression,
    filter_expr: Option<&Expression>,
) -> StorageResult<RepeatedScan<VortexArrayRef>> {
    let dtype = file.dtype();
    let bound_proj = proj_expr.bind(dtype)?;
    let bound_filter = filter_expr.map(|f| f.bind(dtype)).transpose()?;
    let mut builder = file.scan()?.with_concurrency(1).with_projection(bound_proj);
    if let Some(f) = bound_filter {
        builder = builder.with_filter(f);
    }
    Ok(builder.prepare()?)
}

fn pop_block_subrange(
    ranges: &mut VecDeque<Range<u64>>,
    max_rows: NonZeroU32,
) -> Option<Range<u64>> {
    let front = ranges.front_mut()?;
    let stride = u64::from(max_rows.get());
    let start = front.start;
    let next_boundary = (start / stride).saturating_add(1).saturating_mul(stride);
    let end = next_boundary.min(front.end);
    front.start = end;
    if front.start >= front.end {
        ranges.pop_front();
    }
    Some(start..end)
}

/// Pulls one `block_rows`-aligned slice at a time from a single file run on demand.
pub(super) struct SequentialRunReader {
    ranges: VecDeque<Range<u64>>,
    block_rows: NonZeroU32,
    prepared: Option<RepeatedScan<VortexArrayRef>>,
    active_stream: Option<VortexArrayStream>,
}

impl SequentialRunReader {
    pub(super) fn new(
        spec: FileRunSpec,
        proj_expr: &Expression,
        filter_expr: Option<&Expression>,
    ) -> StorageResult<Self> {
        let ranges: VecDeque<Range<u64>> = spec
            .ranges
            .into_iter()
            .filter(|r| r.start < r.end)
            .collect();
        let prepared = if ranges.is_empty() {
            None
        } else {
            Some(prepare_file_scan(&spec.file, proj_expr, filter_expr)?)
        };
        Ok(Self {
            ranges,
            block_rows: spec.block_rows,
            prepared,
            active_stream: None,
        })
    }

    fn finish(&mut self) {
        self.active_stream = None;
        self.ranges.clear();
        self.prepared = None;
    }

    async fn next_array(&mut self, cancel: &CancelToken) -> Option<StorageResult<VortexArrayRef>> {
        loop {
            if cancel.stopped() {
                self.finish();
                return None;
            }
            if let Some(stream) = self.active_stream.as_mut() {
                match cancel.or_cancel(stream.next()).await {
                    None => {
                        self.finish();
                        return None;
                    }
                    Some(None) => {
                        self.active_stream = None;
                        tokio::task::consume_budget().await;
                    }
                    Some(Some(Err(e))) => {
                        self.finish();
                        return Some(Err(e.into()));
                    }
                    Some(Some(Ok(array))) if array.is_empty() => {
                        tokio::task::consume_budget().await;
                    }
                    Some(Some(Ok(array))) => return Some(Ok(array)),
                }
                continue;
            }

            let Some(range) = pop_block_subrange(&mut self.ranges, self.block_rows) else {
                self.finish();
                return None;
            };
            let stream_res = if self.ranges.is_empty() {
                self.prepared.take()?.execute_stream(Some(range))
            } else {
                self.prepared.as_ref()?.execute_stream(Some(range))
            };
            match stream_res {
                Ok(stream) => self.active_stream = Some(stream),
                Err(e) => {
                    self.finish();
                    return Some(Err(e.into()));
                }
            }
        }
    }

    pub(super) async fn next_batch(
        &mut self,
        session: &VortexSession,
        schema: &SchemaRef,
        cancel: &CancelToken,
    ) -> Option<StorageResult<RecordBatch>> {
        loop {
            let array = match self.next_array(cancel).await? {
                Ok(array) => array,
                Err(e) => return Some(Err(e)),
            };
            match to_record_batch(session, array, schema) {
                Ok(batch) if batch.num_rows() == 0 => {
                    tokio::task::consume_budget().await;
                }
                Ok(batch) => return Some(Ok(batch)),
                Err(e) => {
                    self.finish();
                    return Some(Err(e));
                }
            }
        }
    }
}

async fn prefetch_file_run(
    shared: Arc<OrderedScanShared>,
    spec: FileRunSpec,
    proj_expr: Expression,
    filter_expr: Option<Expression>,
    tx: tokio::sync::mpsc::Sender<VortexArrayRef>,
) -> StorageResult<()> {
    if shared.cancel.stopped() {
        return Ok(());
    }
    let mut reader = SequentialRunReader::new(spec, &proj_expr, filter_expr.as_ref())?;
    loop {
        let Some(Ok(permit)) = shared.cancel.or_cancel(tx.reserve()).await else {
            return Ok(());
        };
        match reader.next_array(&shared.cancel).await {
            None => return Ok(()),
            Some(Err(e)) => return Err(e),
            Some(Ok(array)) => permit.send(array),
        }
    }
}

fn spawn_file_run(
    shared: &Arc<OrderedScanShared>,
    spec: FileRunSpec,
    proj_expr: Expression,
    filter_expr: Option<Expression>,
) -> PrefetchReader {
    let shared_task = Arc::clone(shared);
    PrefetchReader::spawn(&shared.runtime, move |tx| {
        prefetch_file_run(shared_task, spec, proj_expr, filter_expr, tx)
    })
}

pub(super) struct DisjointReader {
    pending: VecDeque<FileRunSpec>,
    active: Option<PrefetchReader>,
    filter_expr: Option<Expression>,
}

impl DisjointReader {
    pub(super) fn new(runs: Vec<FileRunSpec>, filter_expr: Option<Expression>) -> Self {
        Self {
            pending: VecDeque::from(runs),
            active: None,
            filter_expr,
        }
    }

    pub(super) async fn next_batch(
        &mut self,
        shared: &Arc<OrderedScanShared>,
    ) -> Option<StorageResult<RecordBatch>> {
        loop {
            if let Some(reader) = self.active.as_mut() {
                match reader
                    .next_batch(&shared.session, &shared.output_schema, &shared.cancel)
                    .await
                {
                    Some(res) => return Some(res),
                    None if shared.cancel.stopped() => {
                        self.active = None;
                        return None;
                    }
                    None => self.active = None,
                }
            }
            if shared.cancel.stopped() {
                return None;
            }
            let next_spec = self.pending.pop_front()?;
            self.active = Some(spawn_file_run(
                shared,
                next_spec,
                shared.output_projection.clone(),
                self.filter_expr.clone(),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pop_block_subrange_snaps_aligned_and_unaligned_ranges_to_block_boundaries() {
        let block = NonZeroU32::new(8).unwrap();
        let mut ranges = VecDeque::from(vec![0..20, 25..34]);
        let mut slices = Vec::new();
        while let Some(r) = pop_block_subrange(&mut ranges, block) {
            slices.push(r);
        }
        assert_eq!(slices, vec![0..8, 8..16, 16..20, 25..32, 32..34]);
    }
}
