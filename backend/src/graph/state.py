import operator
from typing import Annotated, List, Dict, Optional, Any, Literal, TypedDict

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


# 2. Global graph state (TypedDict)
class VideoAuditState(TypedDict):
    """
    Defines the data schema for the LangGraph execution context.
    """
    # --- Input Parameters ---
    video_url: str
    video_id: str

    # --- Ingestion & Extraction Data ---
    # Populated by the Indexer Node.
    local_file_path: Optional[str]
    video_metadata: Dict[str, Any]  # e.g., {"duration": 15, "resolution": "1080p"}
    transcript: Optional[str]       # Full extracted speech-to-text
    ocr_text: List[str]             # List of recognized on-screen text

    # --- Analysis Output ---
    # Stored as plain dicts (ComplianceIssue.model_dump()) so the state stays
    # JSON-serialisable for checkpointing later. No reducer: only the auditor writes it.
    compliance_results: List[dict]

    # --- Final Deliverables ---
    final_status: Literal["PASS", "FAIL", "ERROR", "NEEDS_REVIEW"]
    final_report: str               # Summary for the frontend

    # --- System Observability ---
    # operator.add appends errors from any node instead of overwriting them.
    errors: Annotated[List[str], operator.add]
