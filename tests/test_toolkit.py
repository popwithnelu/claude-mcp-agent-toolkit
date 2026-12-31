import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.claude_client import ClaudeAgent, validate_structured
from evals.harness import load_cases, run_evals
from mcp_server.server import handle
from mcp_server.tools import PROMPTS, TOOLS, calculator, complete_argument, document_search, file_summarizer, render_prompt, text_stats, word_frequency

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_tools_work():
    assert calculator("2 + 3 * 4") == 14
    assert document_search("model context protocol")[0]["doc_id"] == "mcp-intro"
    summary = file_summarizer(os.path.join(ROOT, "evals", "golden_cases.json"))
    assert summary["word_count"] > 0 and summary["summary"]


def test_calculator_rejects_code():
    try:
        calculator("__import__('os')")
        raise AssertionError("should have raised")
    except Exception:
        pass


def test_mcp_protocol_handlers():
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "claude-mcp-agent-toolkit"
    tools = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert {t["name"] for t in tools["result"]["tools"]} == set(TOOLS)
    call = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                   "params": {"name": "calculator", "arguments": {"expression": "10 / 4"}}})
    assert json.loads(call["result"]["content"][0]["text"]) == 2.5


def test_mcp_server_stdio_roundtrip():
    proc = subprocess.run(
        [sys.executable, "-m", "mcp_server.server"],
        input='{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n',
        capture_output=True, text=True, cwd=ROOT, timeout=30)
    out = json.loads(proc.stdout.strip().splitlines()[0])
    assert out["id"] == 1 and len(out["result"]["tools"]) == len(TOOLS)


def test_text_stats_tool():
    stats = text_stats("Cats chase mice. Cats sleep all day!")
    assert stats["words"] == 7 and stats["sentences"] == 2
    assert stats["avg_words_per_sentence"] == 3.5
    assert stats["top_words"][0] == {"word": "cats", "count": 2}
    assert text_stats("")["sentences"] == 0
    call = handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                   "params": {"name": "text_stats", "arguments": {"text": "One two. Three."}}})
    assert json.loads(call["result"]["content"][0]["text"])["words"] == 3


def test_word_frequency_tool():
    freq = word_frequency("The cat and the dog. The cat sleeps.", limit=2)
    assert freq["total_words"] == 8 and freq["distinct_words"] == 3
    assert freq["frequencies"] == [{"word": "cat", "count": 2}, {"word": "dog", "count": 1}]
    assert word_frequency("") == {"total_words": 0, "distinct_words": 0, "frequencies": []}
    try:
        word_frequency("hello", limit=0)
        raise AssertionError("should have raised")
    except ValueError:
        pass
    call = handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                   "params": {"name": "word_frequency", "arguments": {"text": "Models use tools. Tools help models."}}})
    assert json.loads(call["result"]["content"][0]["text"])["frequencies"][0] == {"word": "models", "count": 2}


def test_mock_agent_and_structured_output():
    agent = ClaudeAgent(TOOLS)
    assert agent.mode == "mock"
    result = agent.run("Calculate: 6 * 7")
    assert "42" in result["answer"] and validate_structured(result)


def test_eval_harness():
    cases = load_cases(os.path.join(ROOT, "evals", "golden_cases.json"))
    report = run_evals(cases)
    assert report["mean"] == 1.0 and report["mode"] == "mock"


def test_mcp_resources_and_ping():
    assert handle({"jsonrpc": "2.0", "id": 6, "method": "ping"})["result"] == {}
    listed = handle({"jsonrpc": "2.0", "id": 7, "method": "resources/list"})
    uris = {r["uri"] for r in listed["result"]["resources"]}
    assert "docs://mcp-intro" in uris
    read = handle({"jsonrpc": "2.0", "id": 8, "method": "resources/read",
                   "params": {"uri": "docs://mcp-intro"}})
    assert "Model Context Protocol" in read["result"]["contents"][0]["text"]
    missing = handle({"jsonrpc": "2.0", "id": 9, "method": "resources/read",
                      "params": {"uri": "docs://nope"}})
    assert missing["error"]["code"] == -32602


def test_mcp_prompts():
    listed = handle({"jsonrpc": "2.0", "id": 10, "method": "prompts/list"})
    assert {p["name"] for p in listed["result"]["prompts"]} == set(PROMPTS)
    got = handle({"jsonrpc": "2.0", "id": 11, "method": "prompts/get",
                  "params": {"name": "summarize-doc", "arguments": {"doc_id": "mcp-intro"}}})
    text = got["result"]["messages"][0]["content"]["text"]
    assert "Model Context Protocol" in text and got["result"]["messages"][0]["role"] == "user"
    tool_prompt = render_prompt("explain-tool", {"tool_name": "calculator"})
    assert "calculator" in tool_prompt["messages"][0]["content"]["text"]
    for bad in ({"name": "nope", "arguments": {}},
                {"name": "summarize-doc", "arguments": {}},
                {"name": "summarize-doc", "arguments": {"doc_id": "nope"}},
                {"name": "explain-tool", "arguments": {"tool_name": "nope"}}):
        err = handle({"jsonrpc": "2.0", "id": 12, "method": "prompts/get", "params": bad})
        assert err["error"]["code"] == -32602


def test_mcp_completions():
    docs = complete_argument({"type": "ref/prompt", "name": "summarize-doc"},
                             {"name": "doc_id", "value": "m"})
    assert docs["completion"] == {"values": ["mcp-intro"], "total": 1, "hasMore": False}
    tools = complete_argument({"type": "ref/prompt", "name": "explain-tool"},
                              {"name": "tool_name", "value": "word"})
    assert tools["completion"]["values"] == ["word_frequency"]
    resources = handle({"jsonrpc": "2.0", "id": 13, "method": "completion/complete",
                        "params": {"ref": {"type": "ref/resource", "uri": "docs://{doc_id}"},
                                   "argument": {"name": "doc_id", "value": "docs://r"}}})
    assert resources["result"]["completion"]["values"] == ["docs://rag-guide"]
    empty = complete_argument({"type": "ref/resource", "uri": "docs://{doc_id}"},
                              {"name": "doc_id", "value": "docs://nope"})
    assert empty["completion"]["total"] == 0
    for bad in ({"ref": {"type": "ref/prompt", "name": "nope"}, "argument": {"name": "doc_id", "value": ""}},
                {"ref": {"type": "ref/prompt", "name": "summarize-doc"}, "argument": {"name": "nope", "value": ""}},
                {"ref": {"type": "ref/nope"}, "argument": {"name": "x", "value": ""}}):
        err = handle({"jsonrpc": "2.0", "id": 14, "method": "completion/complete", "params": bad})
        assert err["error"]["code"] == -32602
