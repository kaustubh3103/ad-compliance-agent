"""
Evaluate the final cascade system on the labeled test set (backend/data/eval_set.json).

Usage:
    uv run python backend/scripts/evaluate.py

Each case runs once through the graph. route_start skips the video nodes because the case
already contains transcript_segments. Results go to backend/data/eval_results.json and to
the LangSmith project "brand-guardian-eval".
"""

import os
import re
import sys
import json
import time
import uuid
from datetime import datetime, timezone

# Running this file directly puts backend/scripts on sys.path, not the project root.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from langchain_core.callbacks import get_usage_metadata_callback

from backend.src.graph.workflow import app
from backend.src.graph.nodes import normalize, segments_to_lines

# Set AFTER importing the graph: nodes.py reloads .env with override=True, which would
# otherwise switch the project back to the production one.
os.environ["LANGCHAIN_PROJECT"] = "brand-guardian-eval"
os.environ["LANGSMITH_PROJECT"] = "brand-guardian-eval"

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data"))
EVAL_SET = os.path.join(DATA_DIR, "eval_set.json")
RESULTS_FILE = os.path.join(DATA_DIR, "eval_results.json")


def video_text(case: dict) -> str:
    """All text a viewer could see: transcript, OCR, title, description, channel, tags."""
    info = case.get("video_info", {})
    parts = segments_to_lines(case["transcript_segments"]) + segments_to_lines(case["ocr_segments"])
    parts += [info.get("title", ""), info.get("description", ""), info.get("channel", ""),
              info.get("uploader", ""), " ".join(info.get("tags", []))]
    return normalize("\n".join(parts))


def is_grounded(issue: dict, source: str) -> bool:
    """
    Grounded = the evidence is real quoted video text AND a rule source is cited.
    The model often stitches several segments into one evidence string (e.g. two lines with
    their [mm:ss] prefixes), so we split it into pieces and require EVERY piece to be found.
    """
    evidence = issue.get("evidence", "")
    # Split at [mm:ss] prefixes, line breaks and sentence ends.
    pieces = re.split(r"\[\d{1,2}:\d{2}\]|\n|(?<=[.!?])\s+", evidence)
    pieces = [normalize(p).strip("\"' ") for p in pieces]
    pieces = [p for p in pieces if p]
    has_rule = bool(issue.get("rule_source", "").strip())
    return bool(pieces) and has_rule and all(p in source for p in pieces)


def run_case(case: dict) -> dict:
    """Runs one case through the graph and collects what we measure."""
    thread_id = f"eval_{case['name']}_{uuid.uuid4().hex[:8]}"  # unique: no leftover state
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 25,
        "run_name": f"eval:{case['name']}",
        "tags": ["brand-guardian", "eval"],
    }
    inputs = {
        "video_id": case["name"],
        "errors": [],
        "transcript_segments": case["transcript_segments"],
        "ocr_segments": case["ocr_segments"],
        "video_info": case["video_info"],
        "video_metadata": case.get("video_metadata", {}),
        "eval_mode": True,  # never pause for human review during evals
    }

    start = time.perf_counter()
    try:
        # Counts the tokens of every LLM call made inside this block.
        with get_usage_metadata_callback() as usage:
            state = app.invoke(inputs, config)
        tokens = sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values())
    except Exception as e:  # e.g. GraphRecursionError: record it and keep going
        state, tokens = {"final_status": "ERROR", "errors": [f"{type(e).__name__}: {e}"]}, 0
    latency = time.perf_counter() - start

    source = video_text(case)
    issues = state.get("compliance_results", []) or []
    tool_calls = [{"name": c["name"], "args": c["args"]}
                  for m in state.get("messages", []) or [] for c in getattr(m, "tool_calls", []) or []]
    quick = state.get("quick_check", {}) or {}

    return {
        "name": case["name"],
        "thread_id": thread_id,
        "expected_violation": case["expected_violation"],
        "final_status": state.get("final_status"),
        "decided_by": state.get("decided_by"),
        "escalated": quick.get("escalated"),
        "quick_check_verdict": quick.get("verdict"),
        "escalation_reasons": quick.get("escalation_reasons", []),
        "tool_calls": tool_calls,
        "issues": [{**issue, "grounded": is_grounded(issue, source)} for issue in issues],
        "summary": state.get("final_report"),
        "errors": state.get("errors", []),
        "latency_s": round(latency, 2),
        "tokens": tokens,
    }


def summarize(results: list) -> dict:
    """Precision/recall/F1 on PASS/FAIL cases, plus cascade, grounding, cost and latency numbers."""
    decided = [r for r in results if r["final_status"] in ("PASS", "FAIL")]
    tp = sum(1 for r in decided if r["final_status"] == "FAIL" and r["expected_violation"])
    fp = sum(1 for r in decided if r["final_status"] == "FAIL" and not r["expected_violation"])
    fn = sum(1 for r in decided if r["final_status"] == "PASS" and r["expected_violation"])
    tn = sum(1 for r in decided if r["final_status"] == "PASS" and not r["expected_violation"])

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    all_issues = [i for r in results for i in r["issues"]]
    escalated = [r for r in results if r["escalated"]]

    return {
        "cases": len(results),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "needs_review": sum(1 for r in results if r["final_status"] == "NEEDS_REVIEW"),
        "errors": sum(1 for r in results if r["final_status"] == "ERROR"),
        "pct_decided_by_quick_check": round(100 * sum(1 for r in results if r["decided_by"] == "quick_check") / len(results), 1),
        "issues_reported": len(all_issues),
        "pct_issues_grounded": round(100 * sum(i["grounded"] for i in all_issues) / len(all_issues), 1) if all_issues else None,
        "avg_tool_calls_per_escalated_case": round(sum(len(r["tool_calls"]) for r in escalated) / len(escalated), 2) if escalated else 0,
        "avg_latency_s": round(sum(r["latency_s"] for r in results) / len(results), 2),
        "avg_tokens": round(sum(r["tokens"] for r in results) / len(results)),
    }


def main():
    with open(EVAL_SET, encoding="utf-8") as f:
        cases = json.load(f)

    results = []
    for n, case in enumerate(cases, 1):
        print(f"[{n}/{len(cases)}] {case['name']} ...", flush=True)
        results.append(run_case(case))

    summary = summarize(results)

    # --- Per-case table ---
    print(f"\n{'case':<36} {'expected':<9} {'got':<13} {'decided_by':<13} {'tools':>5} {'secs':>6}  match")
    print("-" * 95)
    for r in results:
        expected = "FAIL" if r["expected_violation"] else "PASS"
        match = "ok" if r["final_status"] == expected else "MISMATCH"
        print(f"{r['name']:<36} {expected:<9} {str(r['final_status']):<13} {str(r['decided_by']):<13} "
              f"{len(r['tool_calls']):>5} {r['latency_s']:>6}  {match}")

    # --- Summary table ---
    print("\n=== SUMMARY ===")
    print(f"Cases:                              {summary['cases']}")
    print(f"Precision / Recall / F1:            {summary['precision']} / {summary['recall']} / {summary['f1']}")
    print(f"TP / FP / FN / TN:                  {summary['tp']} / {summary['fp']} / {summary['fn']} / {summary['tn']}")
    print(f"NEEDS_REVIEW / ERROR (not in F1):   {summary['needs_review']} / {summary['errors']}")
    print(f"Decided by quick check alone:       {summary['pct_decided_by_quick_check']}%")
    print(f"Issues grounded:                    {summary['pct_issues_grounded']}% of {summary['issues_reported']} issues")
    print(f"Avg tool calls per escalated case:  {summary['avg_tool_calls_per_escalated_case']}")
    print(f"Avg latency per case:               {summary['avg_latency_s']} s")
    print(f"Avg tokens per case:                {summary['avg_tokens']}")

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "run_at": datetime.now(timezone.utc).isoformat(),
            "model": os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
            "fast_model": os.getenv("AZURE_OPENAI_FAST_DEPLOYMENT") or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
            "summary": summary,
            "cases": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
