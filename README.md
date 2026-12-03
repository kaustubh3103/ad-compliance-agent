# Brand Guardian – Video Compliance Audit (LangGraph)

## MCP server

`mcp_server.py` exposes the audit engine as an MCP server (official MCP Python SDK, stdio transport),
so MCP clients such as Claude Desktop can start audits and read results.

| Tool | What it does |
|---|---|
| `start_audit(video_url)` | Starts an audit of a YouTube video in the background and returns a `thread_id` immediately |
| `get_audit_result(thread_id)` | Status (`running`, `needs_review`, `done`, `error`, `stopped`, `not_found`), `decided_by`, issues and summary. For `needs_review` it lists the uncertain issues |
| `list_rules(topic)` | Searches the compliance rulebooks; returns rule text with `[source: file, page N]` |

Audits that need human review are finished in the terminal: `uv run python main.py --resume <thread_id>`.

### Connect it in Claude Desktop

Add this to `%APPDATA%\Claude\claude_desktop_config.json` (Windows), then restart Claude Desktop:

```json
{
  "mcpServers": {
    "brand-guardian": {
      "command": "uv",
      "args": ["--directory", "D:\\ComplianceQAPipeline", "run", "python", "mcp_server.py"]
    }
  }
}
```

Then ask Claude, for example: *"Audit https://youtu.be/dT7S75eYhcQ for compliance"*, and a few
minutes later: *"What is the result of audit vid_xxxxxxxx?"*

### Test it locally

```
# Small client script: lists tools, searches rules, reads an existing audit
uv run python test_mcp_client.py <finished_thread_id>

# Same, plus one real audit (uploads one video to Video Indexer)
uv run python test_mcp_client.py <finished_thread_id> --audit https://youtu.be/dT7S75eYhcQ

# Browser UI (MCP Inspector, needs Node.js)
npx @modelcontextprotocol/inspector uv --directory D:\ComplianceQAPipeline run python mcp_server.py
```

Note: audits run inside the server process. If the client closes the server mid-audit, progress is
kept in `checkpoints.db`; `get_audit_result` then reports `stopped`, and
`uv run python main.py --resume <thread_id>` finishes it.
