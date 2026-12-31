"""Minimal MCP-style server over stdio (JSON-RPC 2.0, newline-delimited).

Implements the core MCP handshake and methods — initialize, ping, tools/list,
tools/call, resources/list, resources/read, prompts/list, prompts/get,
completion/complete — with no external dependencies, so it runs anywhere. It is
wire-compatible with the shapes MCP clients exchange; the official `mcp`
SDK can wrap the same TOOLS registry when installed.

Run: python -m mcp_server.server   (speaks JSON-RPC on stdin/stdout)
"""
import json
import sys

from .tools import DOCS, PROMPTS, TOOLS, complete_argument, render_prompt

PROTOCOL_VERSION = "2024-11-05"


def handle(request: dict) -> dict | None:
    method = request.get("method")
    req_id = request.get("id")
    if method == "initialize":
        result = {"protocolVersion": PROTOCOL_VERSION,
                  "capabilities": {"tools": {}, "resources": {}, "prompts": {}, "completions": {}},
                  "serverInfo": {"name": "claude-mcp-agent-toolkit", "version": "0.1.0"}}
    elif method == "notifications/initialized":
        return None
    elif method == "ping":
        result = {}
    elif method == "resources/list":
        result = {"resources": [{"uri": f"docs://{doc_id}", "name": doc_id,
                                 "mimeType": "text/plain"} for doc_id in DOCS]}
    elif method == "resources/read":
        uri = request.get("params", {}).get("uri", "")
        doc_id = uri.removeprefix("docs://")
        if doc_id not in DOCS:
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32602, "message": f"unknown resource: {uri}"}}
        result = {"contents": [{"uri": uri, "mimeType": "text/plain", "text": DOCS[doc_id]}]}
    elif method == "prompts/list":
        result = {"prompts": [{"name": n, "description": p["description"],
                               "arguments": p["arguments"]} for n, p in PROMPTS.items()]}
    elif method == "prompts/get":
        params = request.get("params", {})
        try:
            result = render_prompt(params.get("name"), params.get("arguments", {}))
        except ValueError as exc:
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32602, "message": str(exc)}}
    elif method == "completion/complete":
        params = request.get("params", {})
        try:
            result = complete_argument(params.get("ref", {}), params.get("argument", {}))
        except ValueError as exc:
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32602, "message": str(exc)}}
    elif method == "tools/list":
        result = {"tools": [{"name": n, "description": t["description"],
                             "inputSchema": t["input_schema"]} for n, t in TOOLS.items()]}
    elif method == "tools/call":
        params = request.get("params", {})
        tool = TOOLS.get(params.get("name"))
        if tool is None:
            return {"jsonrpc": "2.0", "id": req_id,
                    "error": {"code": -32602, "message": f"unknown tool: {params.get('name')}"}}
        try:
            out = tool["handler"](params.get("arguments", {}))
            result = {"content": [{"type": "text", "text": json.dumps(out)}], "isError": False}
        except Exception as exc:  # tool errors are returned, not raised, per MCP convention
            result = {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        response = handle(json.loads(line))
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
