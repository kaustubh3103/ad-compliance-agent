# Ad Compliance Agent

An AI agent that checks YouTube ads and influencer videos for hidden sponsorships and misleading
claims – and shows the exact proof.

![Architecture](docs/images/architecture.png)

## The problem

Brands and agencies must make sure sponsored videos follow advertising rules. For example, the FTC
requires a clear "ad" or "sponsored" disclosure and bans unproven health claims. Checking every
video by hand is slow and expensive.

## What it does

- **Watches the video:** reads what is said and what is shown on screen, with timestamps.
- **Checks it against the official rules** and decides PASS or FAIL.
- **Shows the proof:** the exact quote, the time in the video, and the rule it breaks.

## How it works

1. **Quick check** – a fast, cheap AI check for every video.
2. **Investigator agent** – only for suspicious videos; it uses tools to look up the transcript,
   on-screen text, video details and the rulebook.
3. **Human review** – only when the AI is unsure, a person approves or rejects.

Progress is saved after every step, so a crash never repeats work.

## Results

3 runs on 16 hand-labeled test videos:

| Accuracy (F1) | Precision | Decided by the quick check alone | Speed and cost |
|---|---|---|---|
| 0.93 – 1.0 | 1.0 (never failed a clean video) | 37.5% | ~9 seconds and ~$0.003 per video |

Test videos are synthetic examples written for this project.

## See it in action

**Paste a YouTube link, or try a sample without uploading a video**
![Ad Compliance Agent UI](docs/images/ui.png)

**Real video audit: the agent checked the channel and correctly passed an official brand ad.**
![Report of a real video audit](docs/images/ui_report.png)

**The agent investigating step by step**
![Agent trace](docs/images/trace_agent.png)

**Crashed run resumed without redoing work**
![Resumed run](docs/images/resume_thread.png)

**Use it from Claude Desktop or Cursor via MCP**
![MCP Inspector](docs/images/mcp_inspector.png)

## Built with

LangGraph · Azure OpenAI (GPT-4.1-mini) · Azure Video Indexer · Azure AI Search · LangSmith · MCP · Streamlit

## Run it

Needs: Azure OpenAI, Azure AI Search, Azure Video Indexer and a LangSmith key.

```
copy .env.example .env        # then fill it in
az login                      # Video Indexer uses your Azure login
uv sync
uv run python backend/scripts/index_documents.py   # load the rules once
uv run streamlit run app.py                         # UI
uv run python main.py                               # CLI (add --resume <thread_id> to continue a run)
```

**MCP server** (tools: `start_audit`, `get_audit_result`, `list_rules`). Add this to
`%APPDATA%\Claude\claude_desktop_config.json`, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "ad-compliance-agent": {
      "command": "uv",
      "args": ["--directory", "D:\\ComplianceQAPipeline", "run", "python", "mcp_server.py"]
    }
  }
}
```

Test it locally with `uv run python test_mcp_client.py <thread_id>`, or in the browser with
`npx @modelcontextprotocol/inspector uv --directory D:\ComplianceQAPipeline run python mcp_server.py`.

## Limitations

- Results can change slightly between runs, so borderline videos may get different answers.
- The rulebook is small (one FTC guide), so some rule types, like detailed health claims, are barely covered.
- Tested on 16 short, written examples; real videos will be harder.

More details: [backend/data/eval_notes.md](backend/data/eval_notes.md)
