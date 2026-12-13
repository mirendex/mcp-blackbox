from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"


@pytest.fixture
def demo_dir(tmp_path: Path) -> Path:
    """A copy of demo/ with its database inside tmp_path, so tests never touch each other."""
    dst = tmp_path / "demo"
    shutil.copytree(DEMO, dst, ignore=shutil.ignore_patterns("__pycache__", "*.db"))
    cfg_path = dst / "blackbox.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["database"] = f"sqlite:///{tmp_path / 'test.db'}"
    cfg["approvals"] = {"mode": "deny"}
    cfg_path.write_text(yaml.safe_dump(cfg))
    return dst


@pytest.fixture
def demo_config(demo_dir: Path) -> Path:
    return demo_dir / "blackbox.yaml"


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    from mcp_blackbox.store import Store

    return Store(f"sqlite:///{tmp_path / 'store.db'}")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "BLACKBOX_DATABASE",
        "BLACKBOX_APPROVALS",
        "BLACKBOX_POLICY",
        "BLACKBOX_LOCKFILE",
        "BLACKBOX_PINNING",
        "BLACKBOX_CONFIG",
        "BLACKBOX_UI_TOKEN",
        "BLACKBOX_PROXY_TOKEN",
        "BLACKBOX_JUDGE_MODEL",
        "BLACKBOX_AGENT",
        "BLACKBOX_MODEL",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "BLACKBOX_ANTHROPIC_EFFORT",
        "BLACKBOX_LLM_API_KEY",
        "NOTES_RUGPULL",
    ):
        monkeypatch.delenv(var, raising=False)


PYTHON = sys.executable
