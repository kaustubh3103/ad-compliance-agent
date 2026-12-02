import uuid

from backend.src.graph.workflow import app

# A clean video (no brands, codes or claims) should be decided by the quick check alone.
thread_id = f"test_{uuid.uuid4().hex[:8]}"
print("Thread ID:", thread_id)

result = app.invoke({
    "video_id": "vid_clean",
    "errors": [],
    "transcript_segments": [
        {"seconds": 0, "time": "00:00", "text": "Today we make a simple tomato pasta."},
        {"seconds": 8, "time": "00:08", "text": "Boil the pasta, fry garlic, add tomatoes and basil."},
    ],
    "ocr_segments": [],
}, config={"configurable": {"thread_id": thread_id}})

quick = result.get("quick_check", {})
print("Status:", result["final_status"])
print("Decided by:", result.get("decided_by"))
print(f"Quick check: {quick.get('verdict')} (confidence {quick.get('confidence')}), escalated: {quick.get('escalated')}")
for reason in quick.get("escalation_reasons", []):
    print("  reason:", reason)
