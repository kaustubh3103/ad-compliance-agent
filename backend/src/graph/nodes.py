import os
import logging
from typing import Dict, Any, List

# Quiet noisy library loggers FIRST: the Azure clients below are created at import time and
# would print HTTP logs immediately. Doing it here makes every script that imports the graph quiet.
for noisy_logger in ("azure", "httpx", "httpx2"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

import openai
import requests
from azure.core.exceptions import ServiceRequestError, ServiceResponseError
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.vectorstores import AzureSearch
from langchain_core.messages import SystemMessage, HumanMessage

# Import the State schema and LLM output models.
from backend.src.graph.state import VideoAuditState, ComplianceIssue, AuditResult

# Import the Service
from backend.src.services.video_indexer import VideoIndexerService

# Load .env before creating the clients below (they read it at import time).
load_dotenv(override=True)

# Configure Logger
logger = logging.getLogger("brand-guardian")
logging.basicConfig(level=logging.INFO)

# --- CLIENTS (created ONCE when the module is imported, reused by every run) ---
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    temperature=0.0,
)

embeddings = AzureOpenAIEmbeddings(
    azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)

vector_store = AzureSearch(
    azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
    azure_search_key=os.getenv("AZURE_SEARCH_API_KEY"),
    index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
    embedding_function=embeddings.embed_query,
)

# function_calling: the model fills AuditResult as a tool call (visible in LangSmith),
# then Pydantic validates it (e.g. severity must be CRITICAL/WARNING, confidence 0-1).
structured_llm = llm.with_structured_output(AuditResult, method="function_calling")


# --- HELPERS ---
def is_transient_error(e: Exception) -> bool:
    """
    True for temporary problems that are worth retrying (network down, timeout, rate limit,
    server error). Used by RetryPolicy in workflow.py; nodes re-raise these instead of
    turning them into status ERROR, so LangGraph can retry the node.
    """
    if isinstance(e, (requests.ConnectionError, requests.Timeout,
                      openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError,
                      ServiceRequestError, ServiceResponseError)):
        return True
    # Video Indexer HTTP errors: retry only 429 (too many requests) and 5xx (server side).
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return e.response.status_code == 429 or e.response.status_code >= 500
    return False


def decide_status(issues: List[ComplianceIssue]) -> str:
    """Final verdict is decided in Python, not by the LLM: any CRITICAL issue -> FAIL."""
    if any(issue.severity == "CRITICAL" for issue in issues):
        return "FAIL"
    return "PASS"


def format_rules(docs) -> str:
    """Tag each retrieved chunk with its source + page so the LLM can cite it."""
    blocks = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        # PyPDFLoader pages are 0-based; humans read 1-based page numbers.
        page_label = f"page {page + 1}" if isinstance(page, int) else "page ?"
        blocks.append(f"[source: {source}, {page_label}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def segments_to_lines(segments: List[dict]) -> List[str]:
    """[{"time": "00:45", "text": "hi"}] -> ["[00:45] hi"] (same format extract_data produces)."""
    return [f"[{s['time']}] {s['text']}" for s in segments]


# --- NODE 1: UPLOAD (YouTube -> Video Indexer) ---
# Split from extraction so that, with a checkpointer (Part B), a run that crashes while
# waiting on Azure resumes at extract_insights and never downloads/uploads again.
def upload_video_node(state: VideoAuditState) -> Dict[str, Any]:
    """Downloads the YouTube video and uploads it to Azure Video Indexer."""
    # Already uploaded (e.g. resumed run) -> nothing to do.
    if state.get("azure_video_id"):
        logger.info("--- [Node: Upload] Skipped, video already uploaded ---")
        return {}

    video_url = state.get("video_url") or ""
    video_id_input = state.get("video_id", "vid_demo")
    logger.info(f"--- [Node: Upload] Processing: {video_url} ---")

    # Unique name per video, so two audits running at once don't overwrite each other's file.
    local_filename = f"temp_{video_id_input}.mp4"

    try:
        if "youtube.com" not in video_url and "youtu.be" not in video_url:
            raise ValueError(f"Not a YouTube URL: '{video_url}'")

        vi_service = VideoIndexerService()

        # 1. DOWNLOAD (+ title/description/channel from YouTube)
        local_path, video_info = vi_service.download_youtube_video(video_url, output_path=local_filename)

        # 2. UPLOAD
        azure_video_id = vi_service.upload_video(local_path, video_name=video_id_input)
        logger.info(f"Upload Success. Azure ID: {azure_video_id}")

        return {"azure_video_id": azure_video_id, "video_info": video_info}

    except Exception as e:
        if is_transient_error(e):
            raise  # temporary problem -> let RetryPolicy run this node again
        logger.error(f"Upload Failed: {e}")
        # ERROR (not FAIL): the system failed; the video itself was not judged.
        return {"errors": [f"upload_video: {e}"], "final_status": "ERROR"}

    finally:
        # Runs on success AND on error, so failed runs don't leave videos on disk.
        if os.path.exists(local_filename):
            os.remove(local_filename)


# --- NODE 2: EXTRACT INSIGHTS (wait for Azure, then parse) ---
def extract_insights_node(state: VideoAuditState) -> Dict[str, Any]:
    """Waits for Video Indexer to finish and extracts timestamped transcript + OCR."""
    azure_video_id = state["azure_video_id"]
    logger.info(f"--- [Node: Extract] Waiting for Azure video {azure_video_id} ---")

    try:
        vi_service = VideoIndexerService()
        raw_insights = vi_service.wait_for_processing(azure_video_id)
        clean_data = vi_service.extract_data(raw_insights)

        # No speech -> nothing for the auditor to check; report it as an error so the
        # router only has to look at "errors".
        if not clean_data["transcript"]:
            clean_data["errors"] = ["extract_insights: no speech transcript found in the video"]
            clean_data["final_status"] = "ERROR"

        logger.info("--- [Node: Extract] Extraction Complete ---")
        return clean_data

    except Exception as e:
        if is_transient_error(e):
            raise  # temporary problem -> let RetryPolicy run this node again
        logger.error(f"Extraction Failed: {e}")
        return {"errors": [f"extract_insights: {e}"], "final_status": "ERROR"}


# --- NODE 2: THE COMPLIANCE AUDITOR ---
def audit_content_node(state: VideoAuditState) -> Dict[str, Any]:
    """
    Performs Retrieval-Augmented Generation (RAG) to audit the content.
    """
    logger.info("--- [Node: Auditor] querying Knowledge Base & LLM ---")

    # Tests/evals may pass only segments (route_start skips the video nodes),
    # so build the "[mm:ss] text" lines from them when the strings are missing.
    transcript = state.get("transcript") or "\n".join(segments_to_lines(state.get("transcript_segments", [])))
    ocr_text = state.get("ocr_text") or segments_to_lines(state.get("ocr_segments", []))

    if not transcript:
        logger.warning("No transcript available. Skipping Audit.")
        # ERROR (not FAIL): the system could not audit; the video itself was not judged.
        return {
            "final_status": "ERROR",
            "final_report": "Audit skipped because video processing failed (No Transcript)."
        }

    # RAG Retrieval (improved in Phase 4)
    query_text = f"{transcript} {' '.join(ocr_text)}"
    docs = vector_store.similarity_search(query_text, k=3)

    # Without rules the LLM would invent citations, so stop here instead.
    if not docs:
        logger.error("No rules retrieved. Is the search index empty? Run index_documents.py.")
        return {
            "errors": ["No compliance rules found in the knowledge base."],
            "final_status": "ERROR",
            "final_report": "Audit skipped: knowledge base returned no rules."
        }

    retrieved_rules = format_rules(docs)

    system_prompt = f"""You are a Senior Brand Compliance Auditor.

OFFICIAL REGULATORY RULES:
{retrieved_rules}

INSTRUCTIONS:
1. Analyze the video metadata, transcript and on-screen text (OCR) provided by the user.
2. Only report a violation if you can BOTH quote the exact evidence from the video AND
   quote the rule it breaks from the rules above, with its source and page.
3. Never invent rules. If no provided rule is broken, return an empty issues list.
4. Use CRITICAL for clear regulatory breaches, WARNING for minor or uncertain problems.
"""

    user_message = f"""VIDEO METADATA: {state.get('video_metadata', {})}
TRANSCRIPT: {transcript}
ON-SCREEN TEXT (OCR): {ocr_text}
"""

    try:
        result: AuditResult = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ])

        return {
            # model_dump() -> plain dicts, so the state stays JSON-serialisable.
            "compliance_results": [issue.model_dump() for issue in result.issues],
            "final_status": decide_status(result.issues),
            "final_report": result.summary,
        }

    except Exception as e:
        if is_transient_error(e):
            raise  # temporary problem -> let RetryPolicy run this node again
        logger.error(f"System Error in Auditor Node: {str(e)}")
        return {
            "errors": [str(e)],
            "final_status": "ERROR"
        }
