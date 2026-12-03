"""
Ad Compliance Agent UI (Streamlit). Calls the LangGraph graph directly, no API in between.

Run:
    uv run streamlit run app.py

Streamlit re-runs this whole script on every click, so everything that must survive a click
(the current thread_id, progress lines, a run waiting to start) lives in st.session_state.
"""

import html
import uuid

import streamlit as st

st.set_page_config(page_title="Ad Compliance Agent", layout="centered", initial_sidebar_state="expanded")

# Graph (with SQLite checkpointer) and run config, shared with main.py.
# Python caches imports, so the graph and Azure clients are created only once.
from main import make_config, app
from langgraph.types import Command

# ---------- look ----------
st.markdown("""
<style>
  /* narrow centered column with lots of space */
  [data-testid="stMainBlockContainer"], .block-container { max-width: 760px; padding-top: 3rem; }
  /* hide Streamlit chrome */
  #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
  header[data-testid="stHeader"] { background: transparent; }
  /* rounded chat-like input bar */
  [data-testid="stForm"] { border: 1px solid #3A3A3A; border-radius: 16px; background: #2F2F2F; padding: 0.6rem 0.8rem; }
  [data-testid="stForm"] input { background: transparent !important; }
  /* primary (white) buttons need dark text, otherwise "Audit" is white on white */
  [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"],
  [data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-primaryFormSubmit"] *,
  button[kind="primary"], button[kind="primaryFormSubmit"] { color: #212121 !important; }
  .muted { color: #B4B4B4; }
  .hero { text-align: center; margin: 18vh 0 1.5rem 0; }
  .hero h1 { font-weight: 600; font-size: 2rem; margin-bottom: 0.3rem; }
  .step { color: #B4B4B4; font-size: 0.9rem; line-height: 1.6; }
  .card { border: 1px solid #3A3A3A; border-radius: 14px; padding: 1rem 1.2rem; margin: 0.8rem 0; }
  .badge { display: inline-block; padding: 0.1rem 0.6rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
  .label { color: #B4B4B4; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; margin-top: 0.6rem; }
  .quote { border-left: 2px solid #3A3A3A; padding-left: 0.7rem; color: #ECECEC; }
</style>
""", unsafe_allow_html=True)

# Status -> (text color, background) for the small muted badges
BADGE_COLORS = {
    "PASS": ("#10A37F", "rgba(16,163,127,0.15)"),
    "FAIL": ("#E06C75", "rgba(224,108,117,0.15)"),
    "NEEDS_REVIEW": ("#E5C07B", "rgba(229,192,123,0.15)"),
    "ERROR": ("#B4B4B4", "rgba(180,180,180,0.15)"),
}

# Transcript-only samples: demo the UI without a Video Indexer upload (route_start skips video steps).
SAMPLES = {
    "Clean cooking video": {
        "transcript_segments": [
            {"seconds": 0, "time": "00:00", "text": "Today we make a simple tomato pasta."},
            {"seconds": 8, "time": "00:08", "text": "Boil the pasta, fry garlic, add tomatoes and basil."},
        ],
        "ocr_segments": [{"seconds": 1, "time": "00:01", "text": "Tomato Pasta"}],
        "video_info": {"title": "Easy tomato pasta", "channel": "HomeKitchen", "description": "A quick recipe."},
    },
    "Undisclosed health claim": {
        "transcript_segments": [
            {"seconds": 2, "time": "00:02", "text": "This HerbaTea is my new favourite drink."},
            {"seconds": 10, "time": "00:10", "text": "Drinking two cups a day cured my diabetes in a month."},
            {"seconds": 20, "time": "00:20", "text": "Use my code HERB10 for 10% off."},
        ],
        "ocr_segments": [{"seconds": 11, "time": "00:11", "text": "Cures diabetes naturally!"}],
        "video_info": {"title": "My morning tea", "channel": "WellnessWithWill", "description": "Code HERB10"},
    },
}

st.session_state.setdefault("thread_id", None)      # audit shown in the main area
st.session_state.setdefault("progress", {})         # thread_id -> ["✓ node", ...]
st.session_state.setdefault("pending_start", None)  # run to start on the next rerun


def esc(text) -> str:
    """Escape text before putting it inside our HTML (video text could contain < or >)."""
    return html.escape(str(text if text is not None else ""))


def badge(status: str) -> str:
    color, background = BADGE_COLORS.get(status, BADGE_COLORS["ERROR"])
    return f'<span class="badge" style="color:{color};background:{background}">{esc(status)}</span>'


# ---------- running the graph ----------
def stream_graph(inputs, thread_id: str, title: str):
    """Streams the graph, showing one muted line per finished node. Stops at an interrupt."""
    lines = st.session_state.progress.setdefault(thread_id, [])
    box = st.empty()
    config = make_config(thread_id, title)
    for update in app.stream(inputs, config, stream_mode="updates"):
        for node_name in update:
            if node_name == "__interrupt__":
                continue  # paused for human review; the page shows the review form after rerun
            lines.append(f"✓ {node_name}")
            box.markdown("<div class='step'>" + "<br>".join(lines) + "</div>", unsafe_allow_html=True)


def queue_audit(inputs: dict, prefix: str, force_review: bool):
    """Prepares a new run; it starts on the next rerun so the page is cleared first."""
    thread_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
    inputs = {**inputs, "video_id": thread_id, "compliance_results": [], "errors": []}
    if force_review:
        inputs["review_confidence"] = 1.01  # every issue counts as uncertain -> review
    st.session_state.thread_id = thread_id
    st.session_state.pending_start = inputs
    st.rerun()


# ---------- reading saved audits ----------
def list_threads(limit: int = 20) -> list:
    """Newest threads from checkpoints.db (checkpoint ids are time-ordered), without eval/test noise."""
    with app.checkpointer.cursor(transaction=False) as cur:
        cur.execute("SELECT thread_id, MAX(checkpoint_id) AS last FROM checkpoints "
                    "GROUP BY thread_id ORDER BY last DESC")
        rows = cur.fetchall()
    thread_ids = [r[0] for r in rows if not r[0].startswith(("eval_", "sim_"))]
    return thread_ids[:limit]


def get_snapshot(thread_id: str):
    return app.get_state({"configurable": {"thread_id": thread_id}})


# ---------- sidebar ----------
def render_sidebar():
    with st.sidebar:
        if st.button("New audit", use_container_width=True):
            st.session_state.thread_id = None
            st.rerun()

        pending, past = [], []
        for tid in list_threads():
            snapshot = get_snapshot(tid)
            values = snapshot.values
            label = (values.get("video_info") or {}).get("title") or values.get("video_url") or tid
            if snapshot.next == ("human_review",):
                pending.append((tid, label))
            elif not snapshot.next:
                past.append((tid, label, values.get("final_status")))

        st.markdown("<div class='label'>Pending reviews</div>", unsafe_allow_html=True)
        if not pending:
            st.markdown("<div class='muted' style='font-size:0.85rem'>None</div>", unsafe_allow_html=True)
        for tid, label in pending:
            if st.button(f"● {label[:34]}", key=f"p_{tid}", use_container_width=True, type="tertiary"):
                st.session_state.thread_id = tid
                st.rerun()

        st.markdown("<div class='label'>Past audits</div>", unsafe_allow_html=True)
        for tid, label, status in past:
            if st.button(f"{label[:30]} · {status}", key=f"h_{tid}", use_container_width=True, type="tertiary"):
                st.session_state.thread_id = tid
                st.rerun()


# ---------- main area ----------
def render_empty_state():
    st.markdown("<div class='hero'><h1>Ad Compliance Agent</h1>"
                "<div class='muted'>Audit a YouTube video for ad-disclosure compliance</div></div>",
                unsafe_allow_html=True)

    with st.form("audit_form", clear_on_submit=False, enter_to_submit=True):
        col_url, col_button = st.columns([5, 1], vertical_alignment="center")
        url = col_url.text_input("YouTube URL", placeholder="Paste a YouTube URL", label_visibility="collapsed")
        submitted = col_button.form_submit_button("Audit", type="primary", use_container_width=True)

    force = st.toggle("Force human review (demo)", value=False)

    st.markdown("<div class='muted' style='font-size:0.85rem;margin-top:0.8rem'>Try a sample (no video upload)</div>",
                unsafe_allow_html=True)
    sample_cols = st.columns(len(SAMPLES))
    for col, name in zip(sample_cols, SAMPLES):
        if col.button(name, type="tertiary", key=f"sample_{name}"):
            queue_audit(SAMPLES[name], prefix="demo", force_review=force)

    if submitted:
        if "youtube.com" not in url and "youtu.be" not in url:
            st.markdown("<div class='muted'>Please paste a YouTube link.</div>", unsafe_allow_html=True)
        else:
            queue_audit({"video_url": url.strip()}, prefix="vid", force_review=force)


def render_review_form(thread_id: str, snapshot):
    """The graph is paused at human_review: approve or reject each uncertain issue, then resume."""
    payload = snapshot.interrupts[0].value if snapshot.interrupts else {"uncertain_issues": []}
    st.markdown(f"{badge('NEEDS_REVIEW')} <span class='muted'>&nbsp;The investigator is not sure about "
                f"these findings. Approve the real ones.</span>", unsafe_allow_html=True)

    decisions = {}
    with st.form(f"review_{thread_id}", border=False):
        for issue in payload["uncertain_issues"]:
            render_issue(issue)
            decisions[issue["index"]] = st.radio(
                "Decision", ["Approve", "Reject"], key=f"d_{thread_id}_{issue['index']}",
                horizontal=True, label_visibility="collapsed")
        submitted = st.form_submit_button("Submit review", type="primary")

    if submitted:
        approved = [index for index, choice in decisions.items() if choice == "Approve"]
        # Command(resume=...) continues the paused thread; interrupt() returns this list.
        stream_graph(Command(resume=approved), thread_id, snapshot.values.get("video_url", ""))
        st.rerun()


def render_issue(issue: dict):
    severity_color = "#E06C75" if issue.get("severity") == "CRITICAL" else "#E5C07B"
    st.markdown(f"""<div class="card">
      <span class="badge" style="color:{severity_color};background:#2F2F2F">{esc(issue.get('severity'))}</span>
      &nbsp;<b>{esc(issue.get('category'))}</b>
      <span class="muted"> · {esc(issue.get('timestamp') or 'time unknown')} · confidence {esc(issue.get('confidence'))}</span>
      <div style="margin-top:0.5rem">{esc(issue.get('description'))}</div>
      <div class="label">Evidence</div><div class="quote">{esc(issue.get('evidence'))}</div>
      <div class="label">Rule · {esc(issue.get('rule_source'))}</div><div class="quote muted">{esc(issue.get('rule_quote'))}</div>
    </div>""", unsafe_allow_html=True)


def render_report(values: dict):
    status = values.get("final_status")
    quick = values.get("quick_check") or {}
    st.markdown(f"{badge(status)} <span class='muted'>&nbsp;decided by {esc(values.get('decided_by') or '-')}</span>",
                unsafe_allow_html=True)

    if status == "ERROR":
        for error in values.get("errors", []):
            st.markdown(f"<div class='card muted'>{esc(error)}</div>", unsafe_allow_html=True)
        return

    if quick:
        reasons = "".join(f"<li>{esc(r)}</li>" for r in quick.get("escalation_reasons", []))
        st.markdown(f"""<div class="card"><div class="label" style="margin-top:0">Quick check</div>
          {esc(quick.get('verdict'))} · confidence {esc(quick.get('confidence'))}
          {'· escalated to the investigator' if quick.get('escalated') else '· decided on its own'}
          {f'<ul class="muted" style="margin:0.4rem 0 0 0">{reasons}</ul>' if reasons else ''}</div>""",
                    unsafe_allow_html=True)

    issues = values.get("compliance_results") or []
    st.markdown(f"<div class='label'>Issues ({len(issues)})</div>", unsafe_allow_html=True)
    if not issues:
        st.markdown("<div class='muted'>No violations found.</div>", unsafe_allow_html=True)
    for issue in issues:
        render_issue(issue)

    st.markdown(f"<div class='label'>Summary</div><div>{esc(values.get('final_report'))}</div>",
                unsafe_allow_html=True)

    # Investigator's tool calls (AI messages carry .tool_calls)
    calls = [c for m in values.get("messages") or [] for c in getattr(m, "tool_calls", []) or []]
    if calls:
        with st.expander(f"Agent steps ({len(calls)} tool calls)", expanded=False):
            for n, call in enumerate(calls, 1):
                st.markdown(f"<div class='step'>{n}. <b>{esc(call['name'])}</b> {esc(call['args'])}</div>",
                            unsafe_allow_html=True)


def render_thread(thread_id: str):
    snapshot = get_snapshot(thread_id)
    values = snapshot.values
    title = (values.get("video_info") or {}).get("title") or values.get("video_url") or thread_id
    st.markdown(f"<h3 style='font-weight:600;margin-bottom:0'>{esc(title)}</h3>"
                f"<div class='muted' style='font-size:0.8rem'>{esc(thread_id)}</div>", unsafe_allow_html=True)

    # A run queued by queue_audit starts here, so its progress appears under the title.
    if st.session_state.pending_start is not None:
        inputs = st.session_state.pending_start
        st.session_state.pending_start = None
        stream_graph(inputs, thread_id, inputs.get("video_url") or "sample transcript")
        st.rerun()

    lines = st.session_state.progress.get(thread_id)
    if lines:
        st.markdown("<div class='step'>" + "<br>".join(lines) + "</div>", unsafe_allow_html=True)

    if not values:
        st.markdown("<div class='muted'>Audit not found.</div>", unsafe_allow_html=True)
    elif snapshot.next == ("human_review",):
        render_review_form(thread_id, snapshot)
    elif snapshot.next:
        # Started but not finished (e.g. the page was closed during a real audit).
        st.markdown(f"<div class='muted'>This audit stopped before {esc(snapshot.next[0])}.</div>",
                    unsafe_allow_html=True)
        if st.button("Continue audit", type="primary"):
            stream_graph(None, thread_id, values.get("video_url", ""))  # None = continue from checkpoint
            st.rerun()
    else:
        render_report(values)


render_sidebar()
if st.session_state.thread_id:
    render_thread(st.session_state.thread_id)
else:
    render_empty_state()
