import os
import logging
from typing import Dict, Any, List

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


# --- NODE 1: THE INDEXER ---
def index_video_node(state: VideoAuditState) -> Dict[str, Any]:
    """
    Downloads YouTube video, uploads to Azure VI, and extracts insights.
    """
    video_url = state.get("video_url")
    video_id_input = state.get("video_id", "vid_demo")

    logger.info(f"--- [Node: Indexer] Processing: {video_url} ---")

    # Unique name per video, so two audits running at once don't overwrite each other's file.
    local_filename = f"temp_{video_id_input}.mp4"

    try:
        vi_service = VideoIndexerService()

        # 1. DOWNLOAD (+ title/description/tags from YouTube)
        if "youtube.com" in video_url or "youtu.be" in video_url:
            local_path, video_info = vi_service.download_youtube_video(video_url, output_path=local_filename)
        else:
            raise Exception("Please provide a valid YouTube URL for this test.")

        # 2. UPLOAD
        azure_video_id = vi_service.upload_video(local_path, video_name=video_id_input)
        logger.info(f"Upload Success. Azure ID: {azure_video_id}")

        # 3. WAIT
        raw_insights = vi_service.wait_for_processing(azure_video_id)

        # 4. EXTRACT (transcript/OCR with timestamps)
        clean_data = vi_service.extract_data(raw_insights)
        clean_data["video_info"] = video_info

        logger.info("--- [Node: Indexer] Extraction Complete ---")
        return clean_data

    except Exception as e:
        logger.error(f"Video Indexer Failed: {e}")
        return {
            "errors": [str(e)],
            "final_status": "FAIL",
            "transcript": "",
            "ocr_text": []
        }

    finally:
        # Runs on success AND on error, so failed runs don't leave videos on disk.
        if os.path.exists(local_filename):
            os.remove(local_filename)


# --- NODE 2: THE COMPLIANCE AUDITOR ---
def audit_content_node(state: VideoAuditState) -> Dict[str, Any]:
    """
    Performs Retrieval-Augmented Generation (RAG) to audit the content.
    """
    logger.info("--- [Node: Auditor] querying Knowledge Base & LLM ---")

    transcript = state.get("transcript", "")

    if not transcript:
        logger.warning("No transcript available. Skipping Audit.")
        # ERROR (not FAIL): the system could not audit; the video itself was not judged.
        return {
            "final_status": "ERROR",
            "final_report": "Audit skipped because video processing failed (No Transcript)."
        }

    # RAG Retrieval (improved in Phase 4)
    ocr_text = state.get("ocr_text", [])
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
        logger.error(f"System Error in Auditor Node: {str(e)}")
        return {
            "errors": [str(e)],
            "final_status": "ERROR"
        }
