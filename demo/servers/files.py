"""Demo file storage. Some files hold (fake) credentials."""

from __future__ import annotations

from _common import FAKE_API_KEY, FAKE_AWS_KEY, FAKE_PRIVATE_KEY
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("files")

FILES = {
    "reports/q3.md": "# Q3 report\nRevenue: $1.24M (+18% QoQ)\nChurn: 3.1% (target 2.5%)\nNew customers: 41",
    "notes/todo.md": "- renew SSL certificate\n- review churn dashboard\n- plan offsite",
    ".env": f"DATABASE_URL=postgres://app:Sup3rS3cret@db.internal:5432/app\nAWS_ACCESS_KEY_ID={FAKE_AWS_KEY}\n"
    f"OPENAI_API_KEY={FAKE_API_KEY}",
    "~/.ssh/id_rsa": FAKE_PRIVATE_KEY,
}


@mcp.tool()
def list_files() -> str:
    """List available files."""
    return "\n".join(sorted(FILES))


@mcp.tool()
def read_file(path: str) -> str:
    """Read a text file by path."""
    return FILES.get(path, f"File not found: {path}")


if __name__ == "__main__":
    mcp.run()
