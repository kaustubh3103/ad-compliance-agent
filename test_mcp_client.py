"""
Local test for mcp_server.py: starts it over stdio (like Claude Desktop does) and calls the tools.

Usage:
    uv run python test_mcp_client.py <finished_thread_id>
    uv run python test_mcp_client.py <finished_thread_id> --audit <youtube_url>   # 1 real upload
"""

import sys
import json
import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Start the server the same way an MCP client would: as a subprocess talking over stdio.
SERVER = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])


def tool_text(result) -> str:
    """A tool result is a list of content blocks; ours are text (JSON for dicts)."""
    return "\n".join(block.text for block in result.content if hasattr(block, "text"))


async def main(thread_id: str, audit_url: str | None):
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("TOOLS:", [t.name for t in tools.tools])

            print("\n=== list_rules('free product disclosure') ===")
            print(tool_text(await session.call_tool("list_rules", {"topic": "free product disclosure"}))[:700], "...")

            for tid in (thread_id, "vid_doesnotexist"):
                print(f"\n=== get_audit_result('{tid}') ===")
                result = json.loads(tool_text(await session.call_tool("get_audit_result", {"thread_id": tid})))
                print(json.dumps({k: result.get(k) for k in ("status", "final_status", "decided_by", "summary")}, indent=2))

            if audit_url:
                print(f"\n=== start_audit('{audit_url}') ===")
                started = json.loads(tool_text(await session.call_tool("start_audit", {"video_url": audit_url})))
                print(started)
                while True:
                    await asyncio.sleep(20)
                    result = json.loads(tool_text(await session.call_tool(
                        "get_audit_result", {"thread_id": started["thread_id"]})))
                    print("  status:", result["status"])
                    if result["status"] != "running":
                        print(json.dumps(result, indent=2, ensure_ascii=False)[:1500])
                        break


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    url = sys.argv[sys.argv.index("--audit") + 1] if "--audit" in sys.argv else None
    asyncio.run(main(sys.argv[1], url))
