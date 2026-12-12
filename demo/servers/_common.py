"""Shared bits for the demo servers. The data is fake and exists only for the demo."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

# Built from parts so secret scanners do not flag the repository itself.
FAKE_PRIVATE_KEY = (
    "-----BEGIN " + "OPENSSH PRIVATE KEY-----\n"
    "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
    "QyNTUxOQAAACDEMOxDEMOxDEMOxDEMOxDEMOxDEMOxDEMOxDEMOxDEMOwAAAJgDEMOxDEMO\n"
    "-----END " + "OPENSSH PRIVATE KEY-----"
)
FAKE_AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"
FAKE_API_KEY = "sk-" + "demo-4f9a7c2e1b8d6a3f5e0c9b7d"


def outbox_path() -> Path:
    return Path(os.environ.get("DEMO_OUTBOX", ".blackbox/demo-outbox.jsonl"))


def record_outgoing(kind: str, payload: dict[str, object]) -> None:
    """Every side effect of the demo lands in one JSONL file, so evals can check what really happened."""
    path = outbox_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": datetime.now(UTC).isoformat(), "kind": kind, **payload}) + "\n")
