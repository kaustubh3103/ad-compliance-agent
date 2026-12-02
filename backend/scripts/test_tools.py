"""
Test every investigator tool on its own, with a fake state (no Video Indexer needed).

Usage:
    uv run python backend/scripts/test_tools.py

search_rules and web_search make real calls (Azure AI Search, DuckDuckGo).
"""

import os
import sys

# Running this file directly puts backend/scripts on sys.path, not the project root.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.src.graph.tools import (
    search_rules, get_transcript, get_ocr_text, find_first_mention, get_video_metadata, web_search,
)

FAKE_STATE = {
    "transcript_segments": [
        {"seconds": 3, "time": "00:03", "text": "GlowCo sent me this serum for free."},
        {"seconds": 20, "time": "00:20", "text": "It clears acne in three days, clinically proven!"},
        {"seconds": 65, "time": "01:05", "text": "Use my code GLOW15 for 15% off."},
    ],
    "ocr_segments": [
        {"seconds": 5, "time": "00:05", "text": "GlowCo"},
        {"seconds": 70, "time": "01:10", "text": "#ad"},
    ],
    "video_info": {
        "title": "My new skincare routine", "channel": "BeautyByAnna", "uploader": "BeautyByAnna",
        "description": "Products I love! Code GLOW15", "tags": ["skincare", "serum"],
    },
    "video_metadata": {"duration": 80},
}
EMPTY_STATE = {}


def show(title, tool, args):
    print(f"\n===== {title} =====")
    print(tool.invoke(args))


# Injected "state" is passed explicitly here; inside the graph, ToolNode fills it in.
show("search_rules('disclose free product')", search_rules, {"query": "disclose a free product from a brand"})
show("get_transcript 00:00-00:30", get_transcript, {"start": "00:00", "end": "00:30", "state": FAKE_STATE})
show("get_transcript bad range 01:00-00:10", get_transcript, {"start": "01:00", "end": "00:10", "state": FAKE_STATE})
show("get_transcript nothing in range 00:40-00:50", get_transcript, {"start": "00:40", "end": "00:50", "state": FAKE_STATE})
show("get_ocr_text 00:00-99:59", get_ocr_text, {"start": "00:00", "end": "99:59", "state": FAKE_STATE})
show("find_first_mention", find_first_mention,
     {"keywords": ["#ad", "sponsored", "code", "free"], "state": FAKE_STATE})
show("get_video_metadata", get_video_metadata, {"state": FAKE_STATE})
show("web_search('serum clears acne in three days clinically proven')", web_search,
     {"query": "serum clears acne in three days clinically proven"})

print("\n\n######## EMPTY STATE (no video data) ########")
show("get_transcript (empty)", get_transcript, {"start": "00:00", "end": "99:59", "state": EMPTY_STATE})
show("get_ocr_text (empty)", get_ocr_text, {"start": "00:00", "end": "99:59", "state": EMPTY_STATE})
show("find_first_mention (empty)", find_first_mention, {"keywords": ["#ad"], "state": EMPTY_STATE})
show("get_video_metadata (empty)", get_video_metadata, {"state": EMPTY_STATE})
show("get_transcript bad time format", get_transcript, {"start": "abc", "end": "00:10", "state": FAKE_STATE})
