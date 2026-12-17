"""A stdio MCP server that forwards to Urakatsu's loopback MCP endpoint (``cli_agents.McpServer``).

For agent CLIs that start MCP servers only as commands (Antigravity): the CLI runs
``python -m urakatsu.agents.mcp_stdio <url>`` and talks MCP over its stdin and stdout, one
JSON-RPC message per line; each message is POSTed to ``<url>`` and the answer written back.
Requests are forwarded concurrently, since a tool call can take minutes. Standard library only,
so it starts fast.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request

_write = threading.Lock()


def _emit(message: object) -> None:
    with _write:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def _forward(url: str, line: str) -> None:
    try:
        message = json.loads(line)
    except ValueError:
        return
    request = urllib.request.Request(
        url,
        data=line.encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            body = response.read()
    except (urllib.error.URLError, OSError) as error:
        if isinstance(message, dict) and message.get("id") is not None:
            _emit({"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32000, "message": f"Urakatsu is not reachable: {error}"}})
        return
    if not body:
        return  # a notification
    reply = json.loads(body)
    for item in reply if isinstance(reply, list) else [reply]:
        _emit(item)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write("usage: python -m urakatsu.agents.mcp_stdio <url>\n")
        return 2
    url = argv[1]
    for line in sys.stdin:
        if line.strip():
            threading.Thread(target=_forward, args=(url, line), daemon=True).start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
