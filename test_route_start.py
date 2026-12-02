import uuid

from backend.src.graph.workflow import app

# Unique thread per run: with the checkpointer, reusing a thread_id would carry over old
# state (and "errors", which uses operator.add, would keep growing).
thread_id = f"test_{uuid.uuid4().hex[:8]}"
print("Thread ID:", thread_id)

result = app.invoke({
    "video_id": "vid_eval",
    "errors": [],
    "transcript_segments": [
        {"seconds": 3, "time": "00:03", "text": "GlowCo sent me this serum for free, use code GLOW15!"}
    ],
    "ocr_segments": [
        {"seconds": 5, "time": "00:05", "text": "GlowCo"}
    ],
}, config={"configurable": {"thread_id": thread_id}})

print("Status:", result["final_status"])
print("Errors:", result["errors"])
print("Decided by:", result.get("decided_by"))

quick = result.get("quick_check", {})
print(f"Quick check: {quick.get('verdict')} (confidence {quick.get('confidence')}), escalated: {quick.get('escalated')}")
for reason in quick.get("escalation_reasons", []):
    print("  reason:", reason)
for issue in result["compliance_results"]:
    print(issue)
