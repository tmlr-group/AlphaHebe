"""Provider-neutral Self-Harness multi-hook prompt optimization with two-split gating."""

from alphahebe.optimization.methods.text.self_harness.hooks import (
    PROMPT_HOOK_ALIASES,
    PROMPT_HOOKS,
    compile_hook_state,
    extract_hook_state_from_python,
    initial_hook_state,
    merge_compatible_hooks,
    render_hook_surface_python,
    unwrap_nested_prompt_hooks,
)
from alphahebe.optimization.methods.text.self_harness.optimizer import (
    PROMPT,
    SelfHarnessOptimizer,
    format_prior_eval_observations,
)
from alphahebe.optimization.methods.text.self_harness.proposer import (
    UPSTREAM_REVISION,
    SelfHarnessPromptProposer,
    build_causal_diagnosis_brief,
    load_upstream,
)

__all__ = [
    "PROMPT",
    "PROMPT_HOOKS",
    "PROMPT_HOOK_ALIASES",
    "UPSTREAM_REVISION",
    "SelfHarnessOptimizer",
    "SelfHarnessPromptProposer",
    "build_causal_diagnosis_brief",
    "compile_hook_state",
    "extract_hook_state_from_python",
    "format_prior_eval_observations",
    "initial_hook_state",
    "load_upstream",
    "merge_compatible_hooks",
    "render_hook_surface_python",
    "unwrap_nested_prompt_hooks",
]
