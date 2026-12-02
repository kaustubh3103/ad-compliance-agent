"""
Workflow Definition for the Brand Guardian AI.

This module defines the graph that orchestrates the video compliance audit.
It connects the nodes (functional units) using the StateGraph primitive from LangGraph.

Architecture:
    START --route_start--> upload_video --[errors?]--> extract_insights --[errors?]--> quick_check
              |                  | yes                        | yes                       |
              |                  v                            v              route_after_quick_check
              |                 END (ERROR)                  END (ERROR)        |               |
              |                                                             decided       escalated
              +-- transcript_segments given (tests/evals) --> quick_check      |               |
                                                                              END   start_investigation
                                                                                              |
                                                                    tools  <--tool calls--  investigator
                                                                      |                       |
                                                                      +------results--------->+
                                                                                              | no tool calls
                                                                                         write_report
                                                                     uncertain issues? |          | no
                                                         human_review (interrupt) --> END        END

Persistence: a SQLite checkpointer saves the state after every node (per thread_id),
so a crashed run can be resumed from the last finished node.
"""

import os
import sqlite3

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import RetryPolicy
from langgraph.prebuilt import ToolNode, tools_condition

# Import the State Schema
from backend.src.graph.state import VideoAuditState

# Import the Functional Nodes
from backend.src.graph.nodes import (
    upload_video_node,
    extract_insights_node,
    quick_check_node,
    start_investigation_node,
    investigator_node,
    write_report_node,
    human_review_node,
    is_transient_error,
)
from backend.src.graph.tools import tools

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
        return "quick_check"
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
    return "quick_check"


def route_after_quick_check(state: VideoAuditState) -> str:
    """The quick check node already decided (and saved) whether to escalate; just follow it."""
    if state.get("quick_check", {}).get("escalated"):
        return "investigator"
    return END


def route_after_report(state: VideoAuditState) -> str:
    """write_report already decided: NEEDS_REVIEW means a human must confirm uncertain issues."""
    if state.get("final_status") == "NEEDS_REVIEW":
        return "human_review"
    return END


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
    workflow.add_node("quick_check", quick_check_node, retry_policy=retry_policy)
    workflow.add_node("start_investigation", start_investigation_node)
    workflow.add_node("investigator", investigator_node, retry_policy=retry_policy)
    # ToolNode runs every tool call in the investigator's last message and adds the results
    # as ToolMessages (it also fills the InjectedState parameters).
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_node("write_report", write_report_node, retry_policy=retry_policy)
    workflow.add_node("human_review", human_review_node)

    # 3. Define Edges (The Logic Flow)
    # The dict maps each router return value to a node, so the graph diagram shows every branch.
    workflow.add_conditional_edges(START, route_start,
                                   {"upload_video": "upload_video", "quick_check": "quick_check"})
    workflow.add_conditional_edges("upload_video", route_after_upload,
                                   {"extract_insights": "extract_insights", END: END})
    workflow.add_conditional_edges("extract_insights", route_after_extract,
                                   {"quick_check": "quick_check", END: END})
    workflow.add_conditional_edges("quick_check", route_after_quick_check,
                                   {"investigator": "start_investigation", END: END})
    workflow.add_edge("start_investigation", "investigator")

    # The agent loop: tools_condition checks the investigator's last message.
    # Tool calls -> "tools", which always goes back to the investigator; no tool calls -> report.
    # recursion_limit (set in the run config) caps how many steps this loop can take.
    workflow.add_conditional_edges("investigator", tools_condition,
                                   {"tools": "tools", END: "write_report"})
    workflow.add_edge("tools", "investigator")
    workflow.add_conditional_edges("write_report", route_after_report,
                                   {"human_review": "human_review", END: END})
    workflow.add_edge("human_review", END)

    # 4. Compile the Graph with a checkpointer
    # check_same_thread=False: LangGraph may use the connection from a different thread.
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    app = workflow.compile(checkpointer=SqliteSaver(conn))

    return app

# Expose the runnable app for import by the API or CLI
app = create_graph()
