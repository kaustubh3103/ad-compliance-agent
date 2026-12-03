"""
Main Execution Entry Point for Brand Guardian AI.

Usage:
    uv run python main.py                       # start a new audit
    uv run python main.py --resume <thread_id>  # continue a crashed/stopped audit

Every audit runs on its own thread_id. The SQLite checkpointer saves the state after each
node, so --resume continues from the last finished node (no re-download / re-upload).
"""

import os
import uuid
import argparse
import logging

# Load environment variables BEFORE importing the graph (it creates the Azure clients at import).
from dotenv import load_dotenv
load_dotenv(override=True)

# Import the compiled graph (with checkpointer). nodes.py also quiets the azure/httpx loggers.
from backend.src.graph.workflow import app
from langgraph.types import Command

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("brand-guardian-runner")

VIDEO_URL = "https://youtu.be/dT7S75eYhcQ"


def make_config(thread_id: str, video_url: str) -> dict:
    """
    Run config:
    - thread_id: which saved conversation/state to use in checkpoints.db
    - recursion_limit: max node steps per run (safety stop against endless loops)
    - run_name/tags/metadata: make the run easy to find and filter in LangSmith
    """
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 25,
        "run_name": f"audit:{thread_id}",
        "tags": ["brand-guardian"],
        "metadata": {"video_url": video_url, "model": os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")},
    }


def run_graph(inputs, config):
    """
    Streams the graph and prints each node as it finishes.
    inputs=None means 'resume'; inputs=Command(resume=...) answers a human review.
    Returns the interrupt payload if the graph paused for human review, else None.
    """
    # stream_mode="updates" yields {node_name: what_that_node_returned} after every node.
    for update in app.stream(inputs, config, stream_mode="updates"):
        for node_name, changes in update.items():
            # A paused graph (interrupt) shows up as a special "__interrupt__" update.
            if node_name == "__interrupt__":
                return changes[0].value
            changed = list((changes or {}).keys()) or ["(skipped, nothing changed)"]
            print(f"  ✓ {node_name:<17} -> {', '.join(changed)}")
    return None


def ask_human(payload: dict) -> list:
    """Shows each uncertain issue and asks approve/reject. Returns the approved indexes."""
    print("\n=== HUMAN REVIEW NEEDED ===")
    approved = []
    for issue in payload["uncertain_issues"]:
        print(f"\n#{issue['index']} [{issue['severity']}] {issue['category']}  (confidence {issue['confidence']})")
        print(f"    {issue['description']}")
        print(f"    Evidence: \"{issue['evidence']}\" (at {issue.get('timestamp') or 'unknown time'})")
        print(f"    Rule:     {issue['rule_source']} - \"{issue['rule_quote']}\"")
        if input("    Approve this issue? [y/n]: ").strip().lower().startswith("y"):
            approved.append(issue["index"])
    return approved


def run_until_done(inputs, config):
    """Runs the graph; each time it pauses for review, asks the human and resumes the same thread."""
    pending_review = run_graph(inputs, config)
    while pending_review:
        approved = ask_human(pending_review)
        # Command(resume=...) continues the paused thread; interrupt() returns this value.
        pending_review = run_graph(Command(resume=approved), config)


def print_report(state: dict, thread_id: str):
    """Prints the final compliance report from the saved state."""
    print("\n=== COMPLIANCE AUDIT REPORT ===")
    print(f"Thread ID:   {thread_id}")
    print(f"Video ID:    {state.get('video_id')}")
    print(f"Status:      {state.get('final_status')}")
    print(f"Decided by:  {state.get('decided_by') or '(not decided yet)'}")

    # Show the cascade routing: why the quick check escalated (or not).
    quick = state.get("quick_check")
    if quick:
        print(f"Quick check: {quick.get('verdict')} (confidence {quick.get('confidence')}), "
              f"escalated: {quick.get('escalated')}")
        for reason in quick.get("escalation_reasons", []):
            print(f"    reason: {reason}")

    # ERROR = the system failed, so show WHY instead of an empty report.
    if state.get("final_status") == "ERROR":
        print("\n[ ERRORS ]")
        for error in state.get("errors", []):
            print(f"- {error}")
        return

    print("\n[ VIOLATIONS DETECTED ]")
    results = state.get("compliance_results", [])
    if results:
        for issue in results:
            print(f"- [{issue.get('severity')}] {issue.get('category')}: {issue.get('description')}")
            print(f"    Evidence:  \"{issue.get('evidence')}\" (at {issue.get('timestamp') or 'unknown time'})")
            print(f"    Rule:      {issue.get('rule_source')}")
    else:
        print("No violations found.")

    print("\n[ FINAL SUMMARY ]")
    print(state.get("final_report"))


def start_new_audit():
    """Starts a fresh audit on a new thread_id."""
    video_id = f"vid_{uuid.uuid4().hex[:8]}"
    thread_id = video_id  # one thread per audit
    config = make_config(thread_id, VIDEO_URL)

    print(f"\n--- STARTING AUDIT  (thread_id: {thread_id}) ---")
    print(f"If it stops, continue with:  uv run python main.py --resume {thread_id}\n")

    inputs = {"video_url": VIDEO_URL, "video_id": video_id, "compliance_results": [], "errors": []}
    run_until_done(inputs, config)
    print_report(app.get_state(config).values, thread_id)


def resume_audit(thread_id: str):
    """Continues a saved audit from its last finished node."""
    snapshot = app.get_state({"configurable": {"thread_id": thread_id}})

    if not snapshot.values:
        print(f"No saved audit found for thread_id '{thread_id}'.")
        return

    # state.next = the node(s) that would run next. Empty -> the graph already reached END.
    if not snapshot.next:
        print(f"Audit '{thread_id}' is already finished. Nothing to resume.")
        print_report(snapshot.values, thread_id)
        return

    print(f"\n--- RESUMING AUDIT  (thread_id: {thread_id}) from: {snapshot.next} ---\n")
    config = make_config(thread_id, snapshot.values.get("video_url", ""))
    # None = no new input, continue from the checkpoint. If the thread is waiting at
    # human_review, the node runs again, pauses again, and we ask for the review.
    run_until_done(None, config)
    print_report(app.get_state(config).values, thread_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ad Compliance Agent: video compliance audit")
    parser.add_argument("--resume", metavar="THREAD_ID", help="continue a stopped audit")
    args = parser.parse_args()

    try:
        if args.resume:
            resume_audit(args.resume)
        else:
            start_new_audit()
    except KeyboardInterrupt:
        print("\nStopped. Progress up to the last finished node is saved; use --resume <thread_id>.")
    except Exception as e:
        logger.error(f"Workflow Execution Failed: {e}")
        raise
