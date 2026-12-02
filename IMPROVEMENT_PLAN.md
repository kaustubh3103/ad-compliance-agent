# Brand Guardian – Final Improvement Plan (v2)

Focus of this project: **agents + agent evaluation** (production RAG is covered by the RailTel log analyser).
Paste **one phase at a time** into the VS Code agent. Test and understand each phase before starting the next.

---

## Final architecture

```
START
  │  (route_start: skip video steps if transcript_segments already given → used by evals/tests)
  ▼
upload_video ──► extract_insights ──► [errors?] ──yes──► END (status = ERROR)
(YouTube → Video Indexer)                   │ no
                                          ┌─┘
                                          ▼
                                    quick_check            Level 1: one structured LLM call (cheap, fast)
                                          │
                     ┌────────────────────┼─────────────────────┐
              confident PASS        confident FAIL           UNSURE
                     │                    │                     ▼
                     ▼                    ▼               investigator ⇄ tools     Level 2: the ONLY agent
                    END                  END                    │                  (6 tools, recursion_limit 15)
                                                                ▼
                                                          write_report             structured AuditResult
                                                                │
                                              low-confidence issues?
                                                 │ no            │ yes
                                                 ▼               ▼
                                                END        human_review           Level 3: interrupt(), rare
                                                                 ▼
                                                                END
```

- One agent only. Multi-agent is not needed for one job ("check this video against the rules").
  A future visual agent (GPT-4o vision) is the point where splitting would be justified.
- Final PASS/FAIL is always decided **in Python**, never by the LLM.
- SQLite checkpointer saves progress after every node (crash recovery, human review, history).

### The 6 agent tools

| Tool | Type | Purpose |
|---|---|---|
| `search_rules(query)` | internal | Find rules (source + page) in Azure AI Search |
| `get_transcript(start, end)` | internal | What was said in a mm:ss range |
| `get_ocr_text(start, end)` | internal | What was shown on screen in a mm:ss range |
| `find_first_mention(keywords)` | internal | When "#ad", "sponsored", etc. first appear |
| `get_video_metadata()` | external (yt-dlp, free) | Title, description, tags |
| `web_search(query)` | external (DuckDuckGo) | Check backing for specific claims ("clinically proven") |

### Final file layout

```
backend/src/graph/
  state.py       Pydantic models + VideoAuditState
  nodes.py       all nodes + prompts
  tools.py       the 6 tools                      (NEW)
  workflow.py    graph + checkpointer
backend/src/services/video_indexer.py             timestamps, metadata, timeout
backend/scripts/
  index_documents.py                              no duplicate chunks
  test_tools.py                                   test tools alone (NEW)
  evaluate.py + ../data/eval_set.json             agent evaluation (NEW)
mcp_server.py                                     expose engine via MCP (NEW)
main.py                                           streaming + resume + human review in terminal
```

---

## Fast track (recommended order if time is short)

| Order | Phase | Why |
|---|---|---|
| 1 | Phase 3 (Part A: node split + error routing, Part B: SQLite + resume) | Persistence + reliability |
| 2 | Phase 4 – quick check | Cheap first level of the cascade |
| 3 | Phase 5 – investigator agent + tools | The core "agents" part |
| 4 | Phase 7 – evals (start with 15 cases) | Your resume numbers |
| 5 | Phase 6 – human review | Small, if time allows |
| 6 | Phase 8 – MCP server | Small, if time allows |
| later | Phase 6.5 – FastAPI update | Only if you will demo the API |

---

## Rules for the agent (paste these first, every time)

```
You are helping me improve my LangGraph project "Brand Guardian" (video compliance audit).
I learned LangGraph from the CampusX tutorials. Use these repos as the REFERENCE for patterns,
so the code looks familiar to me:
  https://github.com/campusx-official/langgraph-tutorials
  https://github.com/campusx-official/chatbot-in-langgraph
Do not copy their style blindly: if a different approach is clearly simpler or better for this
project, use it and tell me why in one line.
Rules:
1. Keep the code SIMPLE and readable. I must be able to explain every line in an interview.
2. Prefer: module-level clients (llm = AzureChatOpenAI(...) created once, not inside nodes),
   TypedDict state, Pydantic BaseModel + Field + Literal for LLM output schemas, plain functions as nodes.
3. Core concepts to use: StateGraph, add_conditional_edges, operator.add, add_messages,
   with_structured_output, @tool, bind_tools, ToolNode, tools_condition, InjectedState,
   SqliteSaver + thread_id, stream, get_state, interrupt + Command(resume=...), RetryPolicy, FastMCP.
   If you use something I may not know (e.g. InjectedState, RetryPolicy, recursion_limit),
   explain it in 2-3 lines.
   No extra frameworks and no unnecessary classes or abstractions.
4. Do ONLY the phase I give you. Do not touch other files unless the phase says so.
5. Keep the existing folder structure and import style (backend.src....).
6. Never hardcode API keys; read everything from .env with os.getenv.
7. Short comments explaining WHY. After changing code, tell me (a) what changed and why,
   (b) exactly how to test it.
8. If an API differs in my installed version, or something is unclear, ask me before guessing.
```

---

## Phase 1 – Pydantic structured output + deterministic status

Files: `state.py`, `nodes.py`

```
Phase 1. Files: backend/src/graph/state.py, backend/src/graph/nodes.py

1. In state.py add Pydantic models (keep VideoAuditState as a TypedDict):

   class ComplianceIssue(BaseModel):
       category: str            = Field(description="e.g. FTC_DISCLOSURE, MISLEADING_CLAIM")
       severity: Literal["CRITICAL", "WARNING"]
       description: str         = Field(description="What exactly is wrong")
       evidence: str            = Field(description="Exact quote from transcript/OCR/metadata")
       timestamp: Optional[str] = Field(default=None, description="mm:ss if known")
       rule_source: str         = Field(description="Rule document and page, e.g. 'influencer-guide.pdf p3'")
       rule_quote: str          = Field(description="Short quote of the violated rule")
       confidence: float        = Field(ge=0, le=1)

   class AuditResult(BaseModel):
       issues: List[ComplianceIssue]
       summary: str = Field(description="2-4 sentence summary")

   - Delete the old ComplianceIssue TypedDict.
   - VideoAuditState: compliance_results: List[dict] (store model_dump() so state stays
     JSON-serialisable). Remove operator.add from compliance_results (one writer only).
     Keep operator.add on errors.
   - final_status: Literal["PASS", "FAIL", "ERROR", "NEEDS_REVIEW"]

2. In nodes.py rewrite audit_content_node:
   - Build the prompt as f-strings sent with SystemMessage + HumanMessage (simplest now that
     there is no JSON template inside the prompt; ChatPromptTemplate is also fine).
   - llm.with_structured_output(AuditResult). Delete the regex/json.loads/markdown cleanup.
   - Prompt: only report a violation if you can quote evidence AND the rule it breaks from the
     provided rules. Never invent rules.
   - Add a helper decide_status(issues) in Python: any CRITICAL -> "FAIL", else "PASS".

3. Create the clients ONCE at module level at the top of nodes.py (today they are re-created
   inside the node on every call):
   llm = AzureChatOpenAI(...), embeddings = AzureOpenAIEmbeddings(...), vector_store = AzureSearch(...),
   structured_llm = llm.with_structured_output(AuditResult).
   Read the embedding deployment from AZURE_OPENAI_EMBEDDING_DEPLOYMENT.

Do not change workflow.py, server.py or main.py except fixing imports.
```

**Test:** run `main.py`. The output is always valid, `severity` is only CRITICAL/WARNING, and the LangSmith trace shows a structured (function-call) output.

---

## Phase 2 – Timestamps, metadata, safe polling, clean indexing

Files: `video_indexer.py`, `state.py`, `nodes.py` (indexer node only), `index_documents.py`

```
Phase 2. Files: backend/src/services/video_indexer.py, backend/src/graph/state.py,
backend/src/graph/nodes.py (index_video_node only), backend/scripts/index_documents.py

1. video_indexer.py
   - extract_data returns timestamped segments for transcript and OCR:
       [{"seconds": int, "time": "mm:ss", "text": str}]   (use instances[0].start of each insight)
     Also keep a plain "transcript" string (lines like "[00:45] text") for prompts.
   - download_youtube_video uses ydl.extract_info(url, download=True) and also returns
     {"title", "description", "tags", "uploader", "channel", "channel_id"}.
     (uploader/channel let the agent tell an official brand ad from an influencer post.)
   - wait_for_processing: add max_wait_seconds=900, raise a clear error on timeout.
     Reuse the VI access token while polling; refresh only on 401.

2. state.py: add transcript_segments: List[dict], ocr_segments: List[dict], video_info: dict.

3. nodes.py index_video_node: save the new fields. Temp filename based on video_id
   (not a fixed name) and delete the file in a finally block.

4. index_documents.py: give every chunk a deterministic id (hash of source + page + chunk index)
   and pass ids= to add_documents, so re-running does not create duplicates. Keep page metadata.
   Create the text splitter once, outside the loop.
```

**Test:** the transcript in the trace shows `[mm:ss]` prefixes. Running `index_documents.py` twice doesn't double the document count.

---

## Phase 3 – Graph structure, error routing, retries, persistence

Files: `nodes.py`, `workflow.py`, `main.py`, `server.py` (minimal), `.gitignore`

```
Phase 3. Files: backend/src/graph/nodes.py, backend/src/graph/workflow.py, main.py,
backend/src/api/server.py (only to pass config), .gitignore

1. Split index_video_node into two nodes so checkpoints are meaningful (no Blob Storage – direct
   upload stays as it is):
   a) upload_video_node: download from YouTube -> upload to Video Indexer -> save azure_video_id
      and video_info in state. If azure_video_id already exists in state, skip (no re-upload).
   b) extract_insights_node: wait_for_processing(azure_video_id) -> extract_data.
   Resuming after a crash during the wait must NOT download or upload again.
   On any error: append to "errors" and set final_status="ERROR".
   Also remove the unused azure-storage-blob dependency and the AZURE_STORAGE_* variables from
   .env.example/README if present, so the project does not claim Blob Storage.

3. route_start (conditional edge from START): if transcript_segments already exist in the input
   -> go straight to the audit step (used by tests/evals); else -> upload_video.
   Also add a conditional edge after upload_video: if errors -> END.

4. After extract_insights: conditional edge -> END if errors or no transcript, else -> auditor.

5. Retries: add RetryPolicy(max_attempts=3) to upload_video, extract_insights
   and the LLM nodes. It is LangGraph's built-in retry, so it needs less code than writing retry
   loops by hand (check whether my langgraph version uses retry_policy= or retry=).

6. Persistence: SqliteSaver(sqlite3.connect("checkpoints.db", check_same_thread=False)),
   compile(checkpointer=...). Every run uses config={"configurable": {"thread_id": video_id},
   "recursion_limit": 25}. Add checkpoints.db to .gitignore.

7. main.py: use app.stream(inputs, config, stream_mode="updates") and print each finished node.
   Add LangSmith-friendly config: "run_name": f"audit:{video_id}", "tags": ["brand-guardian"],
   "metadata": {"video_url": ..., "model": ...}.
   Add a --resume <thread_id> option that calls app.invoke(None, config) to continue.
```

**Test:** kill the process (Ctrl+C) while it's waiting on Azure. Then run `main.py --resume <thread_id>`. It should continue from `extract_insights` without downloading or uploading again.

---

## Phase 4 – Level 1: quick check (the cascade entry)

Files: `state.py`, `nodes.py`, `workflow.py`

```
Phase 4. Files: backend/src/graph/state.py, backend/src/graph/nodes.py, backend/src/graph/workflow.py

1. Turn audit_content_node into quick_check_node:
   - Retrieve rules once: similarity_search(video title + first ~1000 chars of transcript, k=6),
     formatted as "[source: <file>, page <n>]\n<text>".
   - Use a cheaper deployment if available (env AZURE_OPENAI_FAST_DEPLOYMENT, fallback to the
     main chat deployment).
   - Structured output:
       class QuickCheckResult(BaseModel):
           verdict: Literal["PASS", "FAIL", "UNSURE"]
           confidence: float = Field(ge=0, le=1)
           issues: List[ComplianceIssue]
           reason: str = Field(description="Why this verdict; what looks suspicious")
   - Prompt: answer UNSURE whenever the video is long, has product mentions, discount codes,
     strong claims, or anything you cannot verify from the provided rules.

2. state.py: add quick_check: dict, decided_by: Literal["quick_check", "investigator", "human"],
   mode: Literal["cascade", "single", "agent"]  (default "cascade"; used by evals).

3. route_after_quick_check (Python):
   - mode == "single"  -> finalize with quick check result
   - mode == "agent"   -> investigator
   - cascade: verdict UNSURE or confidence < 0.8 -> investigator; else finalize.
   Finalize = save issues, final_status = decide_status(issues), decided_by = "quick_check".
   (For now, route the investigator branch to END; Phase 5 builds it.)
```

**Test:** a clearly clean transcript ends at the quick check. A suspicious one is routed toward the investigator.

---

## Phase 5 – Level 2: the investigator agent + 6 tools

Files: `tools.py` (new), `state.py`, `nodes.py`, `workflow.py`, `scripts/test_tools.py` (new)

```
Phase 5. Same pattern as a LangGraph tool-calling chatbot (bind_tools, ToolNode,
tools_condition, add_messages). Files: backend/src/graph/tools.py (new), state.py, nodes.py,
workflow.py, backend/scripts/test_tools.py (new)

1. state.py: add messages: Annotated[list, add_messages].

2. tools.py – 6 tools with @tool and clear docstrings (the docstring is what the LLM reads):
   - search_rules(query: str): vector_store.similarity_search (import from nodes or create in tools.py), k=3, return "[source, page]\ntext" blocks.
   - get_transcript(start: str, end: str, state: Annotated[dict, InjectedState]):
       segments whose seconds fall in the mm:ss range.
       (NEW concept – explain it: CampusX's RAG chatbot made the LLM pass thread_id to the tool;
       InjectedState instead lets ToolNode pass the graph state in automatically, and the LLM
       never sees this parameter.)
   - get_ocr_text(start, end, state): same for OCR.
   - find_first_mention(keywords: List[str], state): earliest match across transcript + OCR.
   - get_video_metadata(state): title, description, tags from video_info.
   - web_search = DuckDuckGoSearchRun() (wrap in a @tool with try/except and short output).
   Every tool: try/except, return a readable error string instead of raising.

3. scripts/test_tools.py: call every tool with fake sample state and print results
   (no Azure Video Indexer needed). Write this BEFORE wiring the graph.

4. nodes.py
   - start_investigation: when routed to the investigator, add a HumanMessage like
     "Audit this <duration> video titled '<title>'. Quick check was unsure because: <reason>."
   - investigator_node (same as CampusX chat_node): [SystemMessage(INVESTIGATOR_PROMPT)] + state["messages"]
     -> llm_with_tools.invoke(...) -> return {"messages": [response]}
     (llm_with_tools = llm.bind_tools(tools) at module level)
   - INVESTIGATOR_PROMPT rules:
       * call search_rules before reporting any violation; never invent rules
       * every issue needs evidence (quote + timestamp) and a rule citation (source + page)
       * check disclosures with find_first_mention and get_video_metadata
       * use web_search only for specific factual claims; mark them "needs substantiation"
       * stop when every suspicious moment has been checked
   - write_report_node: llm.with_structured_output(AuditResult) over the conversation ->
     compliance_results, final_report, final_status = decide_status(...), decided_by="investigator".

5. workflow.py:
   graph.add_node("investigator", investigator_node)
   graph.add_node("tools", ToolNode(tools))
   graph.add_conditional_edges("investigator", tools_condition, {"tools": "tools", END: "write_report"})
   graph.add_edge("tools", "investigator")
```

**Test:**
1. Run `test_tools.py`. All tools return sensible output on the fake data.
2. Run the graph on one hand-written transcript (thanks to `route_start`, no Video Indexer is needed) and read the LangSmith trace: which tools it called and in what order.
3. Run the full pipeline on a real YouTube video.

---

## Phase 6 – Level 3: human review (only when unsure)

Files: `nodes.py`, `workflow.py`, `main.py`

```
Phase 6. Files: backend/src/graph/nodes.py, backend/src/graph/workflow.py, main.py

1. After write_report, conditional edge:
   any issue confidence < 0.7, or any CRITICAL issue with confidence < 0.85 -> human_review, else END.
   Skip human review when state has eval_mode=True (add eval_mode: bool to state).
2. human_review_node: interrupt({"uncertain_issues": [...]}) -> receives a list of approved
   issue indexes -> drop rejected issues -> final_status = decide_status(...), decided_by="human".
3. main.py (same as CampusX chatbot_with_hitl.py): check result.get("__interrupt__"); if present,
   show interrupts[0].value in the terminal, ask approve/reject per issue with input(), then
   resume with app.invoke(Command(resume=[...]), config) on the same thread_id.
```

**Test:** temporarily raise the thresholds to force a review. The graph pauses, waits for your input, and resumes with your decision applied.

---

## Phase 6.5 – Update the FastAPI backend

Files: `backend/src/api/server.py`

```
Phase 6.5. File: backend/src/api/server.py (keep telemetry.py as it is)

1. Delete the duplicate ComplianceIssue / response models; import the Pydantic models from
   backend/src/graph/state.py.
2. POST /audit {video_url} -> create thread_id, run the graph in a background task
   (FastAPI BackgroundTasks), return {"thread_id": ...} immediately.
   Reason: an audit takes minutes, and calling invoke() inside an async endpoint blocks
   the whole server.
3. GET /audit/{thread_id} -> read app.get_state(config): return status ("running",
   "needs_review", "done", "error"), decided_by, issues, summary.
   If the graph is paused at human_review, include the uncertain issues.
4. POST /audit/{thread_id}/review {approved: [indexes]} -> resume with
   Command(resume=...) on the same thread_id.
5. Keep GET /health.
```

**Test:** with `uvicorn` running, open `/docs` (Swagger). `POST /audit` returns a thread_id right away. Polling `GET /audit/{id}` shows "running", then "done" or "needs_review". Sending a review resumes the audit.

---

## Phase 7 – Agent evaluation (where the resume numbers come from)

Files: `scripts/evaluate.py` (new), `data/eval_set.json` (new)

```
Phase 7. Files: backend/scripts/evaluate.py (new), backend/data/eval_set.json (new)

1. eval_set.json: 20-30 hand-written cases (half violating, half clean), each with:
   name, transcript_segments, ocr_segments, video_info, expected_violation (bool),
   expected_categories (list), optional expected_tools (e.g. ["find_first_mention"]).
   Include tricky cases: disclosure only in description, #ad only at the end, health claims,
   clean videos that mention a brand without sponsorship.

2. evaluate.py runs the graph on every case (route_start skips video steps, eval_mode=True)
   in three modes: single (quick check only), agent (investigator on everything), cascade.
   For each mode print a table:
   - precision / recall / F1 for "has violation"
   - % issues with non-empty evidence AND rule_source (grounding)
   - avg tool calls per case, % invalid tool calls, % cases using web_search without a claim
   - expected_tools hit rate (trajectory check)
   - % escalated to investigator (cascade only)
   - avg latency and avg tokens/cost per case (use LangSmith run data or a token callback)
3. Save results to eval_results.json. Optional: upload the dataset to LangSmith and run it as
   an experiment so versions can be compared.
```

**Test:** you get one comparison table for single vs. agent vs. cascade. Goal: the cascade gets close to agent accuracy at near single-prompt cost.

---

## Phase 8 – Expose the engine as an MCP server

Files: `mcp_server.py` (new)

```
Phase 8. File: mcp_server.py (new, project root). Use FastMCP (same library as the CampusX
math MCP server), run with transport="stdio". CampusX built the MCP CLIENT side; here we build
the SERVER side for our engine.

Tools:
- start_audit(video_url) -> starts the graph in a background thread with a new thread_id,
  returns the thread_id immediately (audits take minutes).
- get_audit_result(thread_id) -> reads app.get_state(config) from the SQLite checkpointer and
  returns status, decided_by, issues, summary (or "still running").
- list_rules(topic) -> calls search_rules.
Add a short README section showing how to connect it in Claude Desktop / Cursor.
```

**Test:** connect the server in Claude Desktop or Cursor, ask it to audit a YouTube link, then ask for the result.

---

## Later (only after all phases work)

- Phase 9: a visual agent (GPT-4o vision on keyframes). This is the first justified reason for multi-agent; prove it with Phase 7 evals.
- Switch `SqliteSaver` → `PostgresSaver` when deploying with multiple workers.

---

## Resume bullets (fill in after Phase 7)

**Azure Multi-Modal Compliance Orchestration Engine** | LangGraph, Azure OpenAI, Azure AI Search, Video Indexer, LangSmith, MCP

- Built a 3-level cascade audit system in LangGraph: a structured-output quick check resolves X% of videos, uncertain cases escalate to a tool-calling investigator agent (6 tools: rule search, time-range transcript/OCR lookup, disclosure timing, metadata, web verification), and low-confidence findings go to human review via interrupts.
- Achieved X F1 on a 30-case benchmark with Y% of findings grounded in quoted evidence and cited rules. The cascade matched agent-only accuracy within Z points at N× lower cost.
- Evaluated agent trajectories (tool selection, invalid calls, step count, cost) across single-pass, agent and cascade designs, and added fault-tolerant execution with a SQLite checkpointer (resumable audits without re-downloading or re-uploading).
- Exposed the engine as an MCP server so Claude Desktop and Cursor can trigger and query audits.
