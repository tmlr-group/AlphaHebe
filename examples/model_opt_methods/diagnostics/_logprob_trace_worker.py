"""Diagnostic-only worker RPCs; does not change model computation."""

from alphahebe.integrations.diana.serving.fp32_gdn import FP32GDNWorker
from examples.model_opt_methods.diagnostics._logprob_trace import start_vllm_trace, stop_vllm_trace


class TraceWorker(FP32GDNWorker):
    def start_hebe_trace(self, directory, identity):
        return start_vllm_trace(self.model_runner.model, directory=directory, identity=identity)

    def stop_hebe_trace(self):
        return stop_vllm_trace(self.model_runner.model)
