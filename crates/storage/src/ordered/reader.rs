//! Sequential async file-run reader and zero-merge disjoint streaming.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use vortex::expr::Expression;
use vortex::file::VortexFile;

use crate::error::StorageResult;
use crate::ordered::OrderedScanShared;
use crate::stream::{PrefetchReader, stream_vortex_ranges};

#[derive(Clone)]
pub(super) struct FileRunSpec {
    pub(super) file: VortexFile,
    pub(super) ranges: Vec<Range<u64>>,
}

pub(super) fn spawn_file_run(
    shared: &Arc<OrderedScanShared>,
    spec: FileRunSpec,
    proj_expr: Expression,
    filter_expr: Option<Expression>,
) -> PrefetchReader {
    let shared_task = Arc::clone(shared);
    PrefetchReader::spawn(&shared.runtime, move |tx| async move {
        let dtype = spec.file.dtype();
        let bound_proj = proj_expr.bind(dtype)?;
        let bound_filter = filter_expr.as_ref().map(|f| f.bind(dtype)).transpose()?;
        stream_vortex_ranges(
            &spec.file,
            &spec.ranges,
            &bound_proj,
            bound_filter.as_ref(),
            &shared_task.cancel,
            &tx,
            || {},
        )
        .await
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
