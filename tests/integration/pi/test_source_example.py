"""Portable source recipe and real example-module wiring, without a model call."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from alphahebe.workflows.fixed import load_pipeline_config

ROOT = Path(__file__).resolve().parents[3]


def test_source_recipe_declares_source_authority_and_medium_roles():
    config = load_pipeline_config(
        ROOT / "tests/fixtures/legacy_examples/workflows/fixed/pi-source-program.yaml"
    )
    assert config.task["adapter"] == "pi-native-program"
    assert config.candidate["kind"] == "source"
    assert set(config.candidate["options"]) == {"workspace", "revision", "mutable_files"}
    assert config.optimizer_config.thinking_level == "medium"
    assert config.optimizer_config.timeout_seconds is None
    assert config.optimizer_config.request_timeout_seconds == 180
    assert config.models["target"]["options"]["thinking_level"] == "medium"
    assert config.execution["options"]["harness"]["entrypoint"] == "main.mjs"
    expected = {
        path.name
        for path in (ROOT / "tests/fixtures/legacy_examples/integrations/pi_harness").glob("*.mjs")
    }
    assert set(config.candidate["options"]["mutable_files"]) == expected


def test_source_example_executes_modules_and_submits_one_draft():
    node = os.environ.get("ALPHAHEBE_TEST_NODE") or shutil.which("node")
    if not node:
        pytest.skip("Node is required to execute the example modules")
    script = """
import {pathToFileURL} from 'node:url';
const {default:run} = await import(pathToFileURL(process.argv[1]).href);
const submitted = [], observed = {prompts:[], disposed:false};
await run({
  input: {problem:'CONSTRUCTED public example input'},
  createSession: async ({systemPrompt,tools}) => ({
    messages: [
      {role:'user',content:'CONSTRUCTED public example input'},
      {role:'assistant',stopReason:'toolUse',content:[
        {type:'toolCall',id:'constructed-tool-call',name:'submit_answer',
          arguments:{text:'def solve(): return 1'}},
      ]},
      {role:'toolResult',toolCallId:'constructed-tool-call',toolName:'submit_answer',isError:false},
      {role:'assistant',stopReason:'stop',content:[{type:'text',text:'Done.'}]},
    ],
    prompt: async (text) => {
      observed.prompts.push(text);
      observed.systemPrompt = systemPrompt;
      await tools[0].execute('constructed-tool-call', {text:'def solve(): return 1'});
    },
    dispose: async () => { observed.disposed = true; },
  }),
  submit: async (text) => { submitted.push(text); },
});
console.log(JSON.stringify({submitted,...observed}));
"""
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            script,
            str(ROOT / "tests/fixtures/legacy_examples/integrations/pi_harness/main.mjs"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    observed = json.loads(result.stdout)
    assert observed["submitted"] == ["def solve(): return 1"]
    assert observed["prompts"] == ["CONSTRUCTED public example input"]
    assert observed["disposed"]
    assert "independent original verifier" in observed["systemPrompt"]
