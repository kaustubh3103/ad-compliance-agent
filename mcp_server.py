"""
MCP server for Ad Compliance Agent: lets MCP clients (Claude Desktop, Cursor, MCP Inspector)
start compliance audits and read their results.

Run (stdio transport, started by the MCP client itself):
    uv --directory D:\\ComplianceQAPipeline run python mcp_server.py

Note: in mcp 2.x the class formerly called FastMCP is named MCPServer; usage is the same.
"""

import sys
import uuid
import threading
import contextlib

from mcp.server.mcpserver import MCPServer

# Reuse the graph, the run config and the rule search we already have.
from main import make_config, app
from backend.src.graph.tools import search_rules

mcp = MCPServer("ad-compliance-agent")

# Audits started by THIS server process: thread_id -> background thread / crash message.
running_audits: dict = {}
crashed_audits: dict = {}


def run_audit(thread_id: str, video_url: str):
    """Runs one audit in the background. The checkpointer saves progress after every node."""
    inputs = {"video_url": video_url, "video_id": thread_id, "compliance_results": [], "errors": []}
    try:
        # stdio transport: the MCP protocol uses stdout, so any print (e.g. yt-dlp's download
        # progress) would corrupt it. Send everything printed during the audit to stderr instead.
        with contextlib.redirect_stdout(sys.stderr):
            app.invoke(inputs, make_config(thread_id, video_url))
    except Exception as e:
        crashed_audits[thread_id] = f"{type(e).__name__}: {e}"


@mcp.tool()
def start_audit(video_url: str) -> dict:
    """Start a compliance audit of a YouTube video. Audits take a few minutes, so this returns
    a thread_id immediately; call get_audit_result(thread_id) later to see the result."""
    thread_id = f"vid_{uuid.uuid4().hex[:8]}"
    # daemon=True: the thread does not keep the server alive when the client closes it.
    worker = threading.Thread(target=run_audit, args=(thread_id, video_url), daemon=True)
    running_audits[thread_id] = worker
    worker.start()
    return {"thread_id": thread_id, "status": "running"}


@mcp.tool()
def get_audit_result(thread_id: str) -> dict:
    """Get the status and result of an audit started with start_audit (or by main.py).
    status is one of: running, needs_review, done, error, stopped, not_found."""
    worker = running_audits.get(thread_id)
    if worker is not None and worker.is_alive():
        return {"thread_id": thread_id, "status": "running"}

    snapshot = app.get_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values
    if not values and thread_id not in crashed_audits:
        return {"thread_id": thread_id, "status": "not_found"}

    result = {
        "thread_id": thread_id,
        "decided_by": values.get("decided_by"),
        "final_status": values.get("final_status"),
        "issues": values.get("compliance_results", []),
        "summary": values.get("final_report"),
        "errors": values.get("errors", []),
    }

    if thread_id in crashed_audits:
        return {**result, "status": "error", "errors": result["errors"] + [crashed_audits[thread_id]]}
    if snapshot.next == ("human_review",):
        # Paused by interrupt(): its payload holds the issues waiting for a human decision.
        payload = snapshot.interrupts[0].value if snapshot.interrupts else {}
        return {**result, "status": "needs_review",
                "uncertain_issues": payload.get("uncertain_issues", []),
                "how_to_review": f"uv run python main.py --resume {thread_id}"}
    if values.get("final_status") == "ERROR":
        return {**result, "status": "error"}
    if not snapshot.next:
        return {**result, "status": "done"}
    # Started but not finished, and no longer running (e.g. the server was restarted).
    return {**result, "status": "stopped", "next_step": snapshot.next,
            "how_to_continue": f"uv run python main.py --resume {thread_id}"}


@mcp.tool()
def list_rules(topic: str) -> str:
    """Search the compliance rulebooks (FTC influencer guide, YouTube ad specs) for a topic.
    Returns rule text tagged with [source: file, page N]."""
    return search_rules.invoke({"query": topic})


if __name__ == "__main__":
    mcp.run(transport="stdio")
