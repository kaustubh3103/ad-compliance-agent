from backend.src.graph.workflow import app

result = app.invoke({
    "video_id": "vid_eval",
    "errors": [],
    "transcript_segments": [
        {"seconds": 3, "time": "00:03", "text": "GlowCo sent me this serum for free, use code GLOW15!"}
    ],
    "ocr_segments": [
        {"seconds": 5, "time": "00:05", "text": "GlowCo"}
    ],
})

print("Status:", result["final_status"])
for issue in result["compliance_results"]:
    print(issue)