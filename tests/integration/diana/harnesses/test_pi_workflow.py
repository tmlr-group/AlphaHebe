import copy
import json
import os
import shutil
import subprocess

import pytest

from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.diana.harnesses.pi_workflow import (
    INITIAL_PI_WORKFLOW,
    PI_WORKFLOW_KEY,
    PiWorkflowArtifactAdapter,
    _extension_source,
    validate_pi_workflow,
)

_REVIEW = {"operator": "review", "when": "code_present", "guidance": "Check geometric constraints."}
_REPAIR = {"operator": "revise", "when": "code_missing", "guidance": "Produce the required source."}


def test_pi_workflow_artifact_validates_only_its_graph():
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", PI_WORKFLOW_KEY))}))
    adapter = PiWorkflowArtifactAdapter(None, "pi-workflow", policy=policy)
    baseline = {
        "name": "pi",
        "version": "native",
        "config": {"max_turns": 18, PI_WORKFLOW_KEY: INITIAL_PI_WORKFLOW},
    }
    child = copy.deepcopy(baseline)
    child["config"][PI_WORKFLOW_KEY]["steps"].append(_REVIEW)
    changed, mutation = adapter.parse_artifact(baseline, json.dumps(child))
    assert changed == child
    assert mutation.paths == ('["config", "pi_workflow"]',)

    child["config"]["max_turns"] = 19
    with pytest.raises(PermissionError, match="outside its mutation allowlist"):
        adapter.parse_artifact(baseline, json.dumps(child))


@pytest.mark.parametrize(
    "graph",
    [
        {"draft_guidance": "", "steps": [_REVIEW | {"operator": "arbitrary_code"}]},
        {"draft_guidance": "", "steps": [_REVIEW | {"when": "outside_budget"}]},
        {"draft_guidance": "", "steps": [_REVIEW | {"tools": ["bash"]}]},
        {"draft_guidance": "", "steps": [_REVIEW] * 3},
        {"draft_guidance": 1, "steps": []},
        {"draft_guidance": "bad\0guidance", "steps": []},
    ],
)
def test_pi_workflow_rejects_unsupported_graphs(graph):
    with pytest.raises(ValueError, match="Pi workflow"):
        validate_pi_workflow(graph)


def test_rendered_extension_executes_conditional_review_and_respects_turn_cap(tmp_path):
    node = os.environ.get("ALPHAHEBE_TEST_NODE") or shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to run the compiled Pi extension")
    graph = {"draft_guidance": "Propose an initial draft.", "steps": [_REVIEW, _REPAIR]}
    (tmp_path / "baseline.mjs").write_text(_extension_source(INITIAL_PI_WORKFLOW, 3))
    (tmp_path / "candidate.mjs").write_text(_extension_source(graph, 3))
    (tmp_path / "short.mjs").write_text(_extension_source(graph, 1))
    runner = tmp_path / "test.mjs"
    runner.write_text(
        r"""
import assert from "node:assert/strict";
import baseline from "./baseline.mjs";
import candidate from "./candidate.mjs";
import short from "./short.mjs";

function open(register) {
  const hooks = {};
  const followUps = [];
  register({
    on(event, handler) { hooks[event] = handler; },
    sendUserMessage(text, options) { followUps.push({ text, options }); },
  });
  return { hooks, followUps };
}
const block = "\x60".repeat(3);
const valid = block + "python\nprint(42)\n" + block;
const complete = (text, stopReason = "stop") => ({
  message: { role: "assistant", stopReason, content: [{ type: "text", text }] },
});

assert.deepEqual(Object.keys(open(baseline).hooks), []);
const review = open(candidate);
const start = review.hooks.before_agent_start({ systemPrompt: "Original instructions." });
assert.equal(start.systemPrompt,
  "Original instructions.\n\nDraft guidance: Propose an initial draft.");
review.hooks.turn_end(complete(valid));
assert.equal(review.followUps.length, 1);
assert.equal(review.followUps[0].options.deliverAs, "followUp");
assert.match(review.followUps[0].text, /Review the latest proposed program/);
assert.match(review.followUps[0].text, /Check geometric constraints/);
review.hooks.turn_end(complete("Text lacking a program"));
assert.equal(review.followUps.length, 2);
assert.match(review.followUps[1].text, /Produce the required source/);
review.hooks.turn_end(complete(valid));
assert.equal(review.followUps.length, 2);

const repairFirst = open(candidate);
repairFirst.hooks.turn_end(complete("Tool checks continue.", "toolUse"));
assert.equal(repairFirst.followUps.length, 0);
repairFirst.hooks.turn_end(complete("Unfinished"));
assert.equal(repairFirst.followUps.length, 1);
assert.match(repairFirst.followUps[0].text, /Produce the required source/);
assert.doesNotMatch(repairFirst.followUps[0].text, /Check geometric constraints/);

const reasoningOnly = open(candidate);
reasoningOnly.hooks.turn_end(complete(""));
assert.equal(reasoningOnly.followUps.length, 0);
const capped = open(short);
capped.hooks.turn_end(complete(valid));
assert.equal(capped.followUps.length, 0);
"""
    )
    subprocess.run([node, str(runner)], check=True, timeout=10)
