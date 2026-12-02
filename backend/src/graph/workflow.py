"""
Workflow Definition for the Brand Guardian AI.

This module defines the graph that orchestrates the video compliance audit.
It connects the nodes (functional units) using the StateGraph primitive from LangGraph.

Architecture:
    START --route_start--> upload_video --[errors?]--> extract_insights --[errors?]--> auditor --> END
              |                  | yes                        | yes
              |                  v                            v
              |                 END (ERROR)                  END (ERROR)
              |
              +-- transcript_segments already given (tests/evals) --> auditor

Persistence: a SQLite checkpointer saves the state after every node (per thread_id),
so a crashed run can be resumed from the last finished node.
"""

import os
import sqlite3

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import RetryPolicy

# Import the State Schema
from backend.src.graph.state import VideoAuditState

# Import the Functional Nodes
from backend.src.graph.nodes import (
    upload_video_node,
    extract_insights_node,
    audit_content_node,
    is_transient_error,
)

# One database file in the project root, whichever folder a script is started from.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
CHECKPOINT_DB = os.path.join(PROJECT_ROOT, "checkpoints.db")

# Retry a node up to 3 times (waits ~0.5s, 1s, ... between tries) but ONLY for temporary
# errors; a bad URL or a missing transcript would fail the same way every time.
retry_policy = RetryPolicy(max_attempts=3, retry_on=is_transient_error)


# --- ROUTERS (plain Python: they only read the state and return the next node's name) ---
def route_start(state: VideoAuditState) -> str:
    """Tests/evals pass a ready transcript -> skip the slow video steps."""
    if state.get("transcript_segments"):
        return "auditor"
    return "upload_video"


def route_after_upload(state: VideoAuditState) -> str:
    """Stop early if the upload failed (no point waiting for Azure)."""
    if state.get("errors"):
        return END
    return "extract_insights"


def route_after_extract(state: VideoAuditState) -> str:
    """Stop if extraction failed or the video had no transcript (the node records it as an error)."""
    if state.get("errors"):
        return END
    return "auditor"


def create_graph():
    """
    Constructs and compiles the LangGraph workflow.

    Returns:
        CompiledGraph: A runnable graph object ready for execution.
    """
    # 1. Initialize the Graph with the State Schema
    workflow = StateGraph(VideoAuditState)

    # 2. Add Nodes (The Workers)
    workflow.add_node("upload_video", upload_video_node, retry_policy=retry_policy)
    workflow.add_node("extract_insights", extract_insights_node, retry_policy=retry_policy)
    workflow.add_node("auditor", audit_content_node, retry_policy=retry_policy)

    # 3. Define Edges (The Logic Flow)
    # The dict maps each router return value to a node, so the graph diagram shows every branch.
    workflow.add_conditional_edges(START, route_start,
                                   {"upload_video": "upload_video", "auditor": "auditor"})
    workflow.add_conditional_edges("upload_video", route_after_upload,
                                   {"extract_insights": "extract_insights", END: END})
    workflow.add_conditional_edges("extract_insights", route_after_extract,
                                   {"auditor": "auditor", END: END})
    workflow.add_edge("auditor", END)

    # 4. Compile the Graph with a checkpointer
    # check_same_thread=False: LangGraph may use the connection from a different thread.
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    app = workflow.compile(checkpointer=SqliteSaver(conn))

    return app

# Expose the runnable app for import by the API or CLI
app = create_graph()
