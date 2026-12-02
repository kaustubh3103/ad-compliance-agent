"""
Inspect a saved audit in checkpoints.db.

Usage:
    uv run python backend/scripts/check_state.py <thread_id>
"""

import os
import sys

# Running this file directly puts backend/scripts on sys.path, not the project root,
# so add the root to make "backend.src..." imports work.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.src.graph.workflow import app


def main(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}

    # get_state = the LATEST checkpoint of this thread
    snapshot = app.get_state(config)
    if not snapshot.values:
        print(f"No checkpoints found for thread_id '{thread_id}'.")
        return

    values = snapshot.values
    print(f"=== CURRENT STATE  (thread_id: {thread_id}) ===")
    print(f"next:           {snapshot.next}   {'(finished)' if not snapshot.next else ''}")
    print(f"final_status:   {values.get('final_status')}")
    print(f"azure_video_id: {values.get('azure_video_id')}")
    print(f"errors:         {values.get('errors')}")
    print(f"saved fields:   {sorted(values.keys())}")

    # get_state_history = every checkpoint, newest first -> reverse to read it in order
    print("\n=== CHECKPOINT HISTORY (oldest first) ===")
    previous_next = ("input",)  # the very first checkpoint just stores the input
    for snap in reversed(list(app.get_state_history(config))):
        step = snap.metadata.get("step")
        # The node that just ran = whatever the previous checkpoint said would run next.
        ran = ", ".join(previous_next)
        print(f"step {step:>2} | after: {ran:<17} | next: {str(snap.next):<24} | {snap.created_at}")
        previous_next = snap.next


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: uv run python backend/scripts/check_state.py <thread_id>")
        sys.exit(1)
    main(sys.argv[1])
