use arrow::record_batch::RecordBatch;

use crate::error::EngineResult;
use crate::exec::{ExecContext, Sink, SinkResult};

pub struct CollectSink;

impl Sink for CollectSink {
    type Global = Vec<RecordBatch>;
    type Local = Vec<RecordBatch>;
    type Output = Vec<RecordBatch>;

    fn init_global(&self, _ctx: &ExecContext, _worker_count: usize) -> EngineResult<Self::Global> {
        Ok(Vec::new())
    }

    fn init_local(&self, _global: &Self::Global) -> Self::Local {
        Vec::new()
    }

    async fn sink(
        &self,
        _global: &Self::Global,
        local: &mut Self::Local,
        input: RecordBatch,
    ) -> EngineResult<SinkResult> {
        local.push(input);
        Ok(SinkResult::NeedMoreInput)
    }

    fn combine(&self, global: &mut Self::Global, local: Self::Local) -> EngineResult<()> {
        global.extend(local);
        Ok(())
    }

    async fn finalize(
        &self,
        global: Self::Global,
        _ctx: &ExecContext,
        _worker_count: usize,
    ) -> EngineResult<Self::Output> {
        Ok(global)
    }
}
