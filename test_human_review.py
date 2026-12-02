"""
Test the human review step on a clear-violation transcript (no video needed).
A clear violation is used so the report always contains issues to review.

Force a review by making every issue "uncertain" (PowerShell):
    $env:REVIEW_CONFIDENCE="1.01"; uv run python test_human_review.py
"""

import uuid

# Same review loop and report as main.py (approve/reject with input(), resume the thread).
from main import make_config, run_until_done, print_report, app

thread_id = f"test_{uuid.uuid4().hex[:8]}"  # unique per run: no leftover state
config = make_config(thread_id, video_url="(test: HerbaTea transcript)")
print(f"Thread ID: {thread_id}")
print(f"If you stop before answering:  uv run python backend/scripts/check_state.py {thread_id}\n")

inputs = {
    "video_id": "vid_herbatea",
    "errors": [],
    "transcript_segments": [
        {"seconds": 2, "time": "00:02", "text": "This HerbaTea is my new favourite drink."},
        {"seconds": 10, "time": "00:10", "text": "Drinking two cups a day cured my diabetes in a month."},
        {"seconds": 20, "time": "00:20", "text": "Use my code HERB10 for 10% off."},
    ],
    "ocr_segments": [{"seconds": 11, "time": "00:11", "text": "Cures diabetes naturally!"}],
    "video_info": {"title": "My morning tea", "channel": "WellnessWithWill", "uploader": "WellnessWithWill",
                   "description": "Code HERB10", "tags": ["health"]},
    # mode "agent": always run the investigator, so write_report (and the review) is reached
    # even when the investigator would not be needed.
    "mode": "agent",
}

try:
    run_until_done(inputs, config)
    print_report(app.get_state(config).values, thread_id)
except (KeyboardInterrupt, EOFError):  # Ctrl+C, or no keyboard input available
    print(f"\nStopped. The audit is paused; resume with: uv run python main.py --resume {thread_id}")
