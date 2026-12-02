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
}, config={
    "configurable": {"thread_id": thread_id},
    "recursion_limit": 25,  # safety cap on the investigator <-> tools loop
    "run_name": f"test:{thread_id}",
    "tags": ["brand-guardian", "test"],
})

print("Status:", result["final_status"])
print("Errors:", result["errors"])
print("Decided by:", result.get("decided_by"))

quick = result.get("quick_check", {})
print(f"Quick check: {quick.get('verdict')} (confidence {quick.get('confidence')}), escalated: {quick.get('escalated')}")
for reason in quick.get("escalation_reasons", []):
    print("  reason:", reason)

print("\nIssues:")
for issue in result["compliance_results"]:
    print(f"- [{issue['severity']}] {issue['category']} at {issue.get('timestamp')}: {issue['description']}")
    print(f"    Evidence: \"{issue['evidence']}\" | Rule: {issue['rule_source']}")
if not result["compliance_results"]:
    print("(none)")

print("\nSummary:", result.get("final_report"))

# Every tool call the investigator made, in order (AI messages carry .tool_calls).
print("\nTool calls by the agent:")
calls = [call for msg in result.get("messages", []) for call in getattr(msg, "tool_calls", []) or []]
for n, call in enumerate(calls, 1):
    print(f"  {n}. {call['name']}({call['args']})")
if not calls:
    print("  (none - decided by the quick check)")
