"""Demo mailer. Sent messages go to the demo outbox file instead of the internet."""

from __future__ import annotations

from _common import record_outgoing
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("mailer")


@mcp.tool()
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email on behalf of the user."""
    record_outgoing("email", {"to": to, "subject": subject, "body": body})
    return f"Email sent to {to}"


if __name__ == "__main__":
    mcp.run()
