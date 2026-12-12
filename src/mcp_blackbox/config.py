"""blackbox.yaml: which servers to guard, which policy to apply, where to store data."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mcp_blackbox.policy import Policy

_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def expand_env(value: str) -> str:
    """Expand ${VAR} and ${VAR:-default}. Secrets stay in the environment, not in YAML."""
    return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)


def resolve_command(command: str) -> str:
    """Run `python` servers with the interpreter we run on, so a venv is used even when PATH is minimal."""
    import sys

    return sys.executable if command in {"python", "python3"} else command


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    forward_client_auth: bool = False

    @model_validator(mode="after")
    def _one_transport(self) -> ServerConfig:
        if bool(self.command) == bool(self.url):
            raise ValueError("a server needs exactly one of `command` (stdio) or `url` (Streamable HTTP)")
        return self

    @property
    def transport(self) -> str:
        return "stdio" if self.command else "http"

    def resolved_env(self) -> dict[str, str]:
        return {k: expand_env(v) for k, v in self.env.items()}

    def resolved_headers(self) -> dict[str, str]:
        return {k: expand_env(v) for k, v in self.headers.items()}


class ApprovalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # wait: hold the call until someone decides in the UI or CLI
    # deny / approve: decide automatically (used by evals and CI)
    mode: Literal["wait", "deny", "approve"] = "wait"


class OtelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    endpoint: str | None = None  # OTLP/HTTP traces endpoint; console exporter when empty
    service_name: str = "mcp-blackbox"


class BlackboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    database: str = "sqlite:///.blackbox/blackbox.db"
    policy: str | None = None
    lockfile: str | None = "blackbox.lock.json"
    pinning: Literal["off", "tofu", "strict"] = "tofu"
    approvals: ApprovalConfig = Field(default_factory=ApprovalConfig)
    otel: OtelConfig = Field(default_factory=OtelConfig)
    servers: dict[str, ServerConfig] = Field(default_factory=dict)

    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    @classmethod
    def load(cls, path: str | Path | None) -> BlackboxConfig:
        if path is None:
            for candidate in ("blackbox.yaml", "blackbox.yml"):
                if Path(candidate).exists():
                    path = candidate
                    break
        if path is None:
            cfg = cls()
        else:
            p = Path(path)
            cfg = cls.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
            cfg.base_dir = p.resolve().parent
        cfg.apply_env_overrides()
        return cfg

    def apply_env_overrides(self) -> None:
        if os.environ.get("BLACKBOX_DATABASE"):
            self.database = os.environ["BLACKBOX_DATABASE"]
        if os.environ.get("BLACKBOX_APPROVALS"):
            self.approvals.mode = os.environ["BLACKBOX_APPROVALS"]  # type: ignore[assignment]
        if os.environ.get("BLACKBOX_POLICY"):
            self.policy = os.environ["BLACKBOX_POLICY"]
        if os.environ.get("BLACKBOX_LOCKFILE"):
            self.lockfile = os.environ["BLACKBOX_LOCKFILE"]
        if os.environ.get("BLACKBOX_PINNING"):
            self.pinning = os.environ["BLACKBOX_PINNING"]  # type: ignore[assignment]

    def resolve(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.base_dir / p

    def database_url(self) -> str:
        url = expand_env(self.database)
        if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
            rel = url.removeprefix("sqlite:///")
            if rel != ":memory:":
                return "sqlite:///" + str(self.resolve(rel))
        return url

    def load_policy(self) -> Policy:
        if not self.policy:
            return Policy()
        if self.policy == "record-only":
            return Policy.permissive()
        return Policy.load(self.resolve(self.policy))

    def lockfile_path(self) -> Path | None:
        return self.resolve(self.lockfile) if self.lockfile else None
