"""In-memory Codex SSE tests: no credentials, HTTP server or live model."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.integration.pi.test_session import real_pi as real_pi

_MODULE = Path(__file__).parents[3] / "alphahebe/integrations/pi/codex_stream.mjs"
_HELPERS = """
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const {coalesceCodexToolArguments} = await import(pathToFileURL(process.argv[1]));
const input = JSON.parse(readFileSync(0, 'utf8'));
const encoder = new TextEncoder();
function frame(value, ending='\\n') {
  return 'data: ' + (typeof value === 'string' ? value : JSON.stringify(value)) + ending + ending;
}
function responseFromWire(wire, chunkSize=11, options={}) {
  const bytes = encoder.encode(wire);
  let position = 0;
  return new Response(new ReadableStream({
    pull(controller) {
      if (position === bytes.length) { controller.close(); return; }
      controller.enqueue(bytes.subarray(position, position + chunkSize));
      position = Math.min(bytes.length, position + chunkSize);
    },
  }), options);
}
function decode(wire) {
  return wire.replace(/\\r\\n/g, '\\n').split('\\n\\n').flatMap((chunk) => {
    const rows = chunk.split('\\n').filter((line) => line.startsWith('data:'));
    if (!rows.length) return [];
    const text = rows.map((line) => line.slice(5).trim()).join('\\n');
    if (!text || text === '[DONE]') return [];
    return [JSON.parse(text)];
  });
}
function start(index=0) {
  return {type:'response.output_item.added',output_index:index,
    item:{type:'function_call',id:'item-'+index,call_id:'call-'+index,name:'propose',arguments:''}};
}
function delta(text,index=0) {
  return {type:'response.function_call_arguments.delta',output_index:index,
    item_id:'item-'+index,delta:text,sequence_number:17};
}
function finalized(text,index=0) {
  return {type:'response.function_call_arguments.done',output_index:index,
    item_id:'item-'+index,arguments:text};
}
const completed = {type:'response.completed',response:{status:'completed'}};
"""


@pytest.fixture
def node():
    executable = shutil.which(os.environ.get("ALPHAHEBE_TEST_NODE") or "node")
    if executable is None:
        pytest.skip("Install Node and set ALPHAHEBE_TEST_NODE for in-memory stream tests")
    return executable


def run_node(node, tmp_path, script, data=None, *, sdk=None):
    result = subprocess.run(
        [
            node,
            "--max-old-space-size=128",
            "--input-type=module",
            "-e",
            _HELPERS + script,
            str(_MODULE),
            str(sdk or ""),
        ],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={"PATH": os.defpath, "HOME": str(tmp_path), "LANG": "en_US.UTF-8"},
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_fragmented_unicode_stream_preserves_metadata_and_canonical_arguments(
    node, tmp_path, ending
):
    observed = run_node(
        node,
        tmp_path,
        """
const original = [start(),delta('{"text":"early 用户'),
  delta(' draft"}'),finalized('{"text":"canonical 🌟"}'),completed];
const wire = original.map((row) => frame(row,input)).join('') + frame('[DONE]',input);
const transformed = await coalesceCodexToolArguments(responseFromWire(wire,1));
console.log(JSON.stringify({events:decode(await transformed.text()),original}));
""",
        ending,
    )
    expected = observed["original"]
    for event in expected:
        if event["type"] == "response.function_call_arguments.delta":
            event["delta"] = ""
    assert observed["events"] == expected


def test_interleaved_calls_can_finalize_with_arguments_or_output_item_done(node, tmp_path):
    observed = run_node(
        node,
        tmp_path,
        """
const itemDone = {type:'response.output_item.done',output_index:1,
  item:{type:'function_call',id:'item-1',call_id:'call-1',name:'propose',arguments:'{"second":2}'}};
const original = [start(0),start(1),delta('first',0),delta('second',1),
  finalized('{"first":1}',0),itemDone,completed];
const wire = original.map((row) => frame(row)).join('') + frame('[DONE]');
console.log(JSON.stringify({events:decode(await (await coalesceCodexToolArguments(
  responseFromWire(wire))).text()),original}));
""",
    )
    expected = observed["original"]
    for event in expected:
        if event["type"] == "response.function_call_arguments.delta":
            event["delta"] = ""
    assert observed["events"] == expected


@pytest.mark.parametrize("terminal", ["completed", "done", "incomplete", "done-marker", "eof"])
def test_suppressed_arguments_require_authoritative_finalization(node, tmp_path, terminal):
    observed = run_node(
        node,
        tmp_path,
        """
let wire = frame(start()) + frame(delta('{"incomplete":'));
if (input === 'done-marker') wire += frame('[DONE]');
else if (input !== 'eof') wire += frame({type:'response.'+input,response:{status:input}});
try {
  await (await coalesceCodexToolArguments(responseFromWire(wire))).text();
  console.log(JSON.stringify({failed:false}));
} catch (error) { console.log(JSON.stringify({failed:true,message:error.message})); }
""",
        terminal,
    )
    assert observed == {"failed": True, "message": "Codex tool arguments ended before finalization"}


def test_nonstring_final_arguments_do_not_satisfy_finalization(node, tmp_path):
    observed = run_node(
        node,
        tmp_path,
        """
const wire = [start(),delta('partial'),finalized(42),completed].map((row)=>frame(row)).join('');
try { await (await coalesceCodexToolArguments(responseFromWire(wire))).text();
  console.log(JSON.stringify({failed:false})); }
catch(error) { console.log(JSON.stringify({failed:true,message:error.message})); }
""",
    )
    assert observed["failed"]
    assert observed["message"] == "Codex tool arguments ended before finalization"


@pytest.mark.parametrize("failure", ["error", "response.failed", "failed", "cancelled"])
def test_provider_errors_are_not_replaced_by_coalescer_finalization_error(node, tmp_path, failure):
    observed = run_node(
        node,
        tmp_path,
        """
const failure = ['failed','cancelled'].includes(input)
  ? {type:'response.done',response:{status:input,error:{message:'constructed provider denial'}}}
  : {type:input,error:{message:'constructed provider denial'}};
const original=[start(),delta('partial'),failure];
const wire=original.map((row)=>frame(row)).join('')+frame('[DONE]');
const events=decode(await (await coalesceCodexToolArguments(responseFromWire(wire))).text());
console.log(JSON.stringify({events,failure}));
""",
        failure,
    )
    assert observed["events"][-1] == observed["failure"]


def test_unrelated_frames_and_unknown_output_indices_are_byte_preserved(node, tmp_path):
    observed = run_node(
        node,
        tmp_path,
        """
const original=': keep heartbeat\\n\\n' +
  'event: custom\\nid: keep-id\\ndata: ' +
  '{ "type": "response.output_text.delta", "delta": "hello 用户" }\\n\\n' +
  frame(delta('unknown-index',99)) + 'data: not-json\\n\\n';
const text=await (await coalesceCodexToolArguments(responseFromWire(original,3))).text();
console.log(JSON.stringify({same:text===original}));
""",
    )
    assert observed["same"]


def test_response_status_headers_and_non_sse_mime_are_honored(node, tmp_path):
    observed = run_node(
        node,
        tmp_path,
        """
const wire=[start(),delta('partial'),finalized('{}'),completed].map(row=>frame(row)).join('');
const result=await coalesceCodexToolArguments(responseFromWire(wire,7,{
  status:201,statusText:'Created',headers:{'content-type':'application/octet-stream',
    'content-length':'999999','content-encoding':'gzip','x-keep':'yes'}}));
console.log(JSON.stringify({status:result.status,statusText:result.statusText,
  headers:Object.fromEntries(result.headers),events:decode(await result.text())}));
""",
    )
    assert (observed["status"], observed["statusText"]) == (201, "Created")
    assert observed["headers"]["content-type"] == "application/octet-stream"
    assert observed["headers"]["x-keep"] == "yes"
    assert "content-length" not in observed["headers"]
    assert "content-encoding" not in observed["headers"]
    assert observed["events"][1]["delta"] == ""


def test_http_error_and_bodyless_response_are_passthrough(node, tmp_path):
    observed = run_node(
        node,
        tmp_path,
        """
const failed=new Response('constructed upstream unavailable',{status:503});
const result=await coalesceCodexToolArguments(failed);
const empty=new Response(null,{status:204});
const emptyResult=await coalesceCodexToolArguments(empty);
console.log(JSON.stringify({status:result.status,text:await result.text(),
  emptyStatus:emptyResult.status,emptyBody:emptyResult.body}));
""",
    )
    assert observed == {
        "status": 503,
        "text": "constructed upstream unavailable",
        "emptyStatus": 204,
        "emptyBody": None,
    }


def test_upstream_read_error_and_cancellation_propagate(node, tmp_path):
    observed = run_node(
        node,
        tmp_path,
        """
let failure;
try {
  const failed=new Response(new ReadableStream({
    start(c){c.error(new Error('constructed read failure'));}
  }));
  await (await coalesceCodexToolArguments(failed)).text();
} catch(error) { failure=error.message; }
let cancelled=0;
let confirmCancellation;
const cancellation=new Promise(resolve=>{confirmCancellation=resolve;});
const upstream=new Response(new ReadableStream({
  pull(c){c.enqueue(encoder.encode(': heartbeat\\n\\n'));},
  cancel(){cancelled+=1;confirmCancellation();},
}));
const result=await coalesceCodexToolArguments(upstream);
const reader=result.body.getReader();
await reader.read();
await reader.cancel('constructed cancellation');
let timer;
try {
  await Promise.race([cancellation,new Promise((_,reject)=>{
    timer=setTimeout(()=>reject(new Error('Upstream cancellation did not propagate')),1000);
  })]);
} finally {clearTimeout(timer);}
console.log(JSON.stringify({failure,cancelled}));
""",
    )
    assert observed == {"failure": "constructed read failure", "cancelled": 1}


def test_many_small_deltas_reduce_prefix_work_without_changing_final_arguments(node, tmp_path):
    observed = run_node(
        node,
        tmp_path,
        """
const argumentsText=JSON.stringify({source:'x'.repeat(4096)});
const events=[start(),...[...argumentsText].map(char=>delta(char)),
  finalized(argumentsText),completed];
function work(rows){let prefix='',total=0;for(const row of rows){
  if(row.type==='response.function_call_arguments.delta'){prefix+=row.delta;total+=prefix.length;}
  if(row.type==='response.function_call_arguments.done')total+=row.arguments.length;
}return total;}
const transformed=decode(await (await coalesceCodexToolArguments(responseFromWire(
  events.map(row=>frame(row)).join(''),127))).text());
const final=transformed.find(row=>row.type==='response.function_call_arguments.done');
console.log(JSON.stringify({before:work(events),after:work(transformed),
  countBefore:events.length,countAfter:transformed.length,exactFinal:final.arguments===argumentsText,
  parsed:JSON.parse(final.arguments)}));
""",
    )
    assert observed["exactFinal"]
    assert observed["countBefore"] == observed["countAfter"]
    assert observed["parsed"] == {"source": "x" * 4096}
    assert observed["before"] > 500 * observed["after"]


def test_pinned_sdk_final_message_usage_and_tool_arguments_remain_identical(real_pi, tmp_path):
    node, sdk = real_pi
    observed = run_node(
        node,
        tmp_path,
        """
const {join,dirname}=await import('node:path');
const {findPackageJSON}=await import('node:module');
const aiManifest=findPackageJSON('@earendil-works/pi-ai',
  pathToFileURL(join(process.argv[2],'dist/index.js')));
if(!aiManifest) throw new Error('Pinned SDK model runtime is unavailable');
const ai=join(dirname(aiManifest),'dist');
const {processResponsesStream}=await import(
  pathToFileURL(join(ai,'api/openai-responses-shared.js')));
const argumentsText=JSON.stringify({source:'export const result = "用户";\\n'.repeat(64)});
const item={type:'function_call',id:'item-0',call_id:'call-0',name:'propose',
  arguments:argumentsText};
const events=[start(),...[...argumentsText].map(char=>delta(char)),finalized(argumentsText),
  {type:'response.output_item.done',output_index:0,item},
  {type:'response.completed',response:{status:'completed',usage:{input_tokens:42,output_tokens:17,
    total_tokens:59,input_tokens_details:{cached_tokens:3},output_tokens_details:{reasoning_tokens:4}}}}];
async function consume(rows){
  const output={role:'assistant',content:[],api:'openai-codex-responses',provider:'openai-codex',
    model:'constructed',stopReason:'pending',timestamp:0,
    usage:{input:0,output:0,cacheRead:0,cacheWrite:0,totalTokens:0,
      cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}};
  async function* iterate(){yield* rows;}
  await processResponsesStream(iterate(),output,{push(){}},
    {id:'constructed',provider:'openai-codex',
    cost:{input:0,output:0,cacheRead:0,cacheWrite:0}},{});
  return output;
}
const transformed=decode(await (await coalesceCodexToolArguments(responseFromWire(
  events.map(row=>frame(row)).join(''),127))).text());
console.log(JSON.stringify({original:await consume(events),coalesced:await consume(transformed)}));
""",
        sdk=sdk.resolve(),
    )
    assert observed["coalesced"] == observed["original"]
    assert observed["coalesced"]["stopReason"] == "toolUse"
    assert observed["coalesced"]["content"][0]["arguments"]["source"].startswith(
        "export const result"
    )
