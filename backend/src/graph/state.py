import operator
from typing import Annotated, List, Dict, Optional, Any, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# 1. LLM output schemas (Pydantic)
# The LLM is forced to return exactly these fields via with_structured_output,
# so we never parse free text or JSON strings by hand.
class ComplianceIssue(BaseModel):
    category: str = Field(description="e.g. FTC_DISCLOSURE, MISLEADING_CLAIM")
    severity: Literal["CRITICAL", "WARNING"]
    description: str = Field(description="What exactly is wrong")
    evidence: str = Field(description="Exact quote from transcript/OCR/metadata")
    timestamp: Optional[str] = Field(default=None, description="mm:ss if known")
    rule_source: str = Field(description="Rule document and page, e.g. 'influencer-guide.pdf p3'")
    rule_quote: str = Field(description="Short quote of the violated rule")
    confidence: float = Field(ge=0, le=1, description="How sure you are this is a real violation (0-1)")


class AuditResult(BaseModel):
    issues: List[ComplianceIssue]
    summary: str = Field(description="2-4 sentence summary")


class QuickCheckResult(BaseModel):
    """Level 1 of the cascade: one cheap LLM call that may say UNSURE."""
    verdict: Literal["PASS", "FAIL", "UNSURE"]
    confidence: float = Field(ge=0, le=1, description="How sure you are about the verdict (0-1)")
    issues: List[ComplianceIssue]
    reason: str = Field(description="Why this verdict; what looks suspicious")


# 2. Global graph state (TypedDict)
class VideoAuditState(TypedDict):
    """
    Defines the data schema for the LangGraph execution context.
    """
    # --- Input Parameters ---
    video_url: str
    video_id: str

    # --- Ingestion & Extraction Data ---
    # Populated by the upload_video and extract_insights nodes.
    local_file_path: Optional[str]
    azure_video_id: str             # Set after upload; if present, upload is skipped (no re-upload)
    video_metadata: Dict[str, Any]  # e.g., {"duration": 15, "resolution": "1080p"}
    transcript: Optional[str]       # Speech-to-text as "[mm:ss] text" lines
    ocr_text: List[str]             # On-screen text as "[mm:ss] text" strings
    # Same data as structured segments: [{"seconds": int, "time": "mm:ss", "text": str}]
    # Used later by the agent tools to look up a time range.
    transcript_segments: List[dict]
    ocr_segments: List[dict]
    video_info: Dict[str, Any]      # From YouTube: {"title", "description", "tags"}

    # --- Analysis Output ---
    # Stored as plain dicts (ComplianceIssue.model_dump()) so the state stays
    # JSON-serialisable for checkpointing later. No reducer: only the auditor writes it.
    compliance_results: List[dict]

    # --- Cascade control ---
    # mode (input, default "cascade"): "single" = quick check only, "agent" = always investigate.
    # Used by evals to compare the three designs.
    mode: Literal["cascade", "single", "agent"]
    eval_mode: bool                 # input: True = never pause for human review (evals/tests)
    # input (optional): review threshold for THIS audit, e.g. 1.01 to force a review in a demo.
    # Saved in the checkpoint, so a resumed review uses the same threshold.
    review_confidence: float
    quick_check: Dict[str, Any]     # QuickCheckResult.model_dump() + "escalation_reasons" + "escalated"
    decided_by: Literal["quick_check", "investigator", "human"]

    # --- Investigator agent conversation ---
    # add_messages APPENDS new messages (AI replies, tool results) instead of replacing the list.
    messages: Annotated[list, add_messages]

    # --- Final Deliverables ---
    final_status: Literal["PASS", "FAIL", "ERROR", "NEEDS_REVIEW"]
    final_report: str               # Summary for the frontend

    # --- System Observability ---
    # operator.add appends errors from any node instead of overwriting them.
    errors: Annotated[List[str], operator.add]
