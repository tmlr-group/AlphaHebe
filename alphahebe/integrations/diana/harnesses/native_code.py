"""Use Diana's direct model transport with an exact source-code answer contract."""

from dataclasses import replace

from alphadiana.harness.direct_llm.agent import DirectLLMAgent
from alphadiana.harness.registry import register_agent


@register_agent("native_code")
class NativeCodeAgent(DirectLLMAgent):
    """Preserve model content verbatim for the original native program scorer.

    DirectLLMAgent's ordinary answer extractor is intended for short answers.
    Source submissions must retain all content, including invalid fences/prose;
    neither this adapter nor the scorer repairs the model's program.
    """

    name = "native_code"

    def solve(self, task, sandbox=None):
        response = super().solve(task, sandbox=sandbox)
        if response.answer is None:
            return response
        return replace(response, answer=response.raw_output)
