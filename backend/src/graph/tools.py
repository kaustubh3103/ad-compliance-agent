"""
The 6 tools of the investigator agent.

The docstring of each tool is what the LLM reads to decide when and how to call it.
Every tool catches its own errors and returns a readable message instead of raising,
so one failing tool never crashes the whole audit.

InjectedState: parameters typed `Annotated[dict, InjectedState]` are filled in by ToolNode
with the current graph state. The LLM never sees them, so it cannot pass wrong data;
it only chooses the visible arguments (e.g. start/end).
"""

from typing import Annotated, List

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import InjectedState

MAX_TOOL_OUTPUT = 1500  # keep tool results short so the conversation stays cheap

web_search_engine = DuckDuckGoSearchRun()


def to_seconds(mm_ss: str) -> int:
    """'01:05' -> 65, '1:02:03' -> 3723, '45' -> 45."""
    seconds = 0
    for part in mm_ss.strip().split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


def segments_in_range(segments: List[dict], start: str, end: str) -> str:
    """Formats the segments whose time is between start and end (inclusive)."""
    start_s, end_s = to_seconds(start), to_seconds(end)
    if start_s > end_s:
        return f"Invalid range: start {start} is after end {end}."
    lines = [f"[{s['time']}] {s['text']}" for s in segments if start_s <= s["seconds"] <= end_s]
    if not lines:
        return f"Nothing found between {start} and {end}."
    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


@tool
def search_rules(query: str) -> str:
    """Search the official compliance rulebooks (FTC influencer guide, YouTube ad specs).
    Use this BEFORE reporting any violation, to find and quote the exact rule.
    Returns rule text blocks tagged with [source: file, page N]."""
    try:
        # Imported here, not at the top: nodes.py imports this file, so a top-level import
        # of nodes would be circular.
        from backend.src.graph.nodes import vector_store, format_rules
        docs = vector_store.similarity_search(query, k=3)
        if not docs:
            return "No matching rules found."
        return format_rules(docs)[:MAX_TOOL_OUTPUT * 2]
    except Exception as e:
        return f"search_rules failed: {e}"


@tool
def get_transcript(start: str, end: str, state: Annotated[dict, InjectedState]) -> str:
    """Get what was SAID in the video between two times, given as mm:ss (e.g. '00:00', '01:30').
    Use '00:00' to '99:59' to read the whole transcript."""
    try:
        segments = state.get("transcript_segments") or []
        if not segments:
            return "No transcript available for this video."
        return segments_in_range(segments, start, end)
    except Exception as e:
        return f"get_transcript failed: {e}"


@tool
def get_ocr_text(start: str, end: str, state: Annotated[dict, InjectedState]) -> str:
    """Get the text SHOWN ON SCREEN (OCR) between two times, given as mm:ss (e.g. '00:00', '01:30')."""
    try:
        segments = state.get("ocr_segments") or []
        if not segments:
            return "No on-screen text available for this video."
        return segments_in_range(segments, start, end)
    except Exception as e:
        return f"get_ocr_text failed: {e}"


@tool
def find_first_mention(keywords: List[str], state: Annotated[dict, InjectedState]) -> str:
    """Find WHEN each keyword is first said or shown (transcript + on-screen text), case-insensitive.
    Use it to check disclosure timing, e.g. ['#ad', 'sponsored', 'paid partnership', 'code']."""
    try:
        segments = [("said", s) for s in state.get("transcript_segments") or []]
        segments += [("on screen", s) for s in state.get("ocr_segments") or []]
        segments.sort(key=lambda item: item[1]["seconds"])

        results = []
        for keyword in keywords:
            match = next((item for item in segments if keyword.lower() in item[1]["text"].lower()), None)
            if match:
                where, seg = match
                results.append(f"'{keyword}': first {where} at {seg['time']} -> \"{seg['text']}\"")
            else:
                results.append(f"'{keyword}': not found in transcript or on-screen text")
        return "\n".join(results)
    except Exception as e:
        return f"find_first_mention failed: {e}"


@tool
def get_video_metadata(state: Annotated[dict, InjectedState]) -> str:
    """Get the video's YouTube title, channel/uploader, description, tags and duration.
    Use it to see who posted the video (brand's own channel vs. influencer) and whether
    the description contains a disclosure such as #ad."""
    try:
        info = state.get("video_info") or {}
        duration = (state.get("video_metadata") or {}).get("duration")
        if not info and duration is None:
            return "No video metadata available."
        return (
            f"Title: {info.get('title') or '(unknown)'}\n"
            f"Channel: {info.get('channel') or '(unknown)'} | Uploader: {info.get('uploader') or '(unknown)'}\n"
            f"Duration: {duration if duration is not None else '(unknown)'} seconds\n"
            f"Tags: {', '.join(info.get('tags') or []) or '(none)'}\n"
            f"Description: {(info.get('description') or '(empty)')[:MAX_TOOL_OUTPUT]}"
        )
    except Exception as e:
        return f"get_video_metadata failed: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web (DuckDuckGo). Use ONLY to check a specific factual product claim
    made in the video (e.g. 'clinically proven to cure acne'). Not for finding rules."""
    try:
        return web_search_engine.invoke(query)[:MAX_TOOL_OUTPUT]
    except Exception as e:
        return f"web_search failed: {e}"


# The list given to llm.bind_tools(...) and ToolNode(...)
tools = [search_rules, get_transcript, get_ocr_text, find_first_mention, get_video_metadata, web_search]
