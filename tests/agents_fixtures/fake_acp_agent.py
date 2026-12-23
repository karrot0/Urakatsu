"""A stand-in ACP agent for tests: OpenCode-style model options, a permission request for one of
Urakatsu's tools and one for its own shell, then a call into the session's MCP server."""

import json
import sys
import threading
import urllib.request

state = {"mcp": None, "model": None, "mode": "ask", "prompts": 0}
lock = threading.Lock()
pending = {}
next_id = [1000]


def send(message):
    with lock:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def ask(method, params):
    event = threading.Event()
    with lock:
        next_id[0] += 1
        request_id = next_id[0]
    pending[request_id] = [event, None]
    send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
    event.wait(30)
    return pending.pop(request_id)[1]


def mcp(payload):
    request = urllib.request.Request(state["mcp"], data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    return json.loads(body) if body else None


def update(session, kind, text):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": session, "update": {"sessionUpdate": kind, "content": {"type": "text", "text": text}}}})


def prompt(request_id, params):
    session = params["sessionId"]
    state["prompts"] += 1
    text = params["prompt"][0]["text"]
    update(session, "agent_thought_chunk", "thinking")
    if "Urakatsu" not in text and state["prompts"] == 1:
        update(session, "agent_message_chunk", "missing instructions")
    own = ask("session/request_permission", {"sessionId": session, "toolCall": {"toolCallId": "t1", "name": "mcp__urakatsu__get_page_count", "title": "urakatsu: get_page_count"}, "options": [{"optionId": "yes", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"}]})
    shell = ask("session/request_permission", {"sessionId": session, "toolCall": {"toolCallId": "t2", "name": "Bash", "title": "touch /tmp/x"}, "options": [{"optionId": "yes", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"}]})
    listed = mcp({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = [tool["name"] for tool in listed["result"]["tools"]]
    called = mcp({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_page_count", "arguments": {}}})
    result = called["result"]["content"][0]["text"]
    summary = {"model": state["model"], "mode": state["mode"], "own": own["outcome"].get("optionId"), "shell": shell["outcome"].get("optionId"), "tools": names, "result": result, "prompts": state["prompts"], "first": text[:12]}
    update(session, "agent_message_chunk", json.dumps(summary))
    send({"jsonrpc": "2.0", "id": request_id, "result": {"stopReason": "end_turn"}})


for line in sys.stdin:
    message = json.loads(line)
    if "method" not in message:
        entry = pending.get(message.get("id"))
        if entry:
            entry[1] = message.get("result")
            entry[0].set()
        continue
    method, params, request_id = message["method"], message.get("params") or {}, message.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": request_id, "result": {"protocolVersion": 1, "agentCapabilities": {"mcpCapabilities": {"http": True}, "promptCapabilities": {"image": True}}}})
    elif method == "session/new":
        servers = params.get("mcpServers") or []
        if servers:
            state["mcp"] = servers[0]["url"]
        options = [{"value": "fake/large", "name": "Fake / Large"}, {"value": "fake/small", "name": "Fake / Small"}]
        send({"jsonrpc": "2.0", "id": request_id, "result": {"sessionId": "s1", "modes": {"currentModeId": "ask", "availableModes": [{"id": "ask"}, {"id": "allowAll"}]}, "configOptions": [{"id": "model", "category": "model", "type": "select", "currentValue": "fake/large", "options": options}]}})
    elif method == "session/set_config_option":
        state["model"] = params["value"]
        send({"jsonrpc": "2.0", "id": request_id, "result": {}})
    elif method == "session/set_mode":
        state["mode"] = params["modeId"]
        send({"jsonrpc": "2.0", "id": request_id, "result": {}})
    elif method == "session/prompt":
        threading.Thread(target=prompt, args=(request_id, params), daemon=True).start()
    elif request_id is not None:
        send({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "nope"}})
