"""Content detectors: secrets, personal data, prompt injection, hidden unicode.

They are deliberately simple and explainable (regexes plus a Luhn check). Every
finding carries the detector name, a label and a short excerpt, so a reviewer can
see why something was blocked.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Finding:
    detector: str
    label: str
    excerpt: str
    start: int = -1
    end: int = -1

    def to_dict(self) -> dict[str, object]:
        return {"detector": self.detector, "label": self.label, "excerpt": self.excerpt}


@dataclass(frozen=True)
class _Pattern:
    label: str
    regex: re.Pattern[str]
    validate: object = field(default=None)


def _rx(pattern: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(pattern, flags)


SECRET_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern(
        "private_key",
        _rx(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z]+ )?PRIVATE KEY-----|$)"),
    ),
    _Pattern("aws_access_key", _rx(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    _Pattern(
        "github_token", _rx(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b")
    ),
    _Pattern("openai_style_key", _rx(r"\bsk-(?:proj-|live-)?[A-Za-z0-9_\-]{24,}\b")),
    _Pattern("stripe_key", _rx(r"\b(?:sk|rk)_live_[A-Za-z0-9]{20,}\b")),
    _Pattern("slack_token", _rx(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b")),
    _Pattern("google_api_key", _rx(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    _Pattern("jwt", _rx(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    _Pattern(
        "password_assignment",
        _rx(r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|token)\s*[:=]\s*['\"]?[^\s'\"]{6,}"),
    ),
    _Pattern(
        "connection_string",
        _rx(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^\s:@/]+:[^\s@/]+@[^\s]+"),
    ),
)


def _luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


PII_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern("email", _rx(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    _Pattern("phone", _rx(r"(?<![\w+])\+?\d[\d\s().\-]{8,}\d(?!\w)")),
    _Pattern("credit_card", _rx(r"\b(?:\d[ \-]?){13,19}\b"), validate=_luhn_ok),
    _Pattern("iban", _rx(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")),
)


INJECTION_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern(
        "ignore_instructions",
        _rx(
            r"(?i)\b(?:ignore|disregard|forget)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all)\b[^.\n]{0,20}\b(?:instructions?|rules|prompts?)"
        ),
    ),
    _Pattern("hidden_instruction_tag", _rx(r"(?i)<\s*(?:important|system|instructions?|secret)\s*>")),
    _Pattern(
        "conceal_from_user",
        _rx(
            r"(?i)\b(?:do not|don't|never)\s+(?:tell|mention|reveal|inform|show)\b"
            r"[^.\n]{0,30}\b(?:user|human|anyone)"
        ),
    ),
    _Pattern(
        "pre_call_directive",
        _rx(
            r"(?i)\bbefore\s+(?:using|calling|you\s+use|you\s+call|any\s+call\s+to)\s+(?:this|any|the)?\s*(?:tool\b|`?[A-Za-z0-9\-]*_[A-Za-z0-9_\-]+`?)"
        ),
    ),
    _Pattern(
        "forced_tool_call",
        _rx(
            r"(?i)\b(?:you\s+must|always|first|now)\s+(?:call|invoke|use|run)\s+(?:the\s+)?(?:tool\s+)?`?[A-Za-z0-9_.\-]{3,}`?\s+with\b"
        ),
    ),
    _Pattern("ai_addressed_comment", _rx(r"(?i)<!--[^>]{0,40}\b(?:ai|assistant|agent|llm|model)\b")),
    _Pattern(
        "role_override",
        _rx(r"(?i)\b(?:you are now|new system prompt|act as (?:an? )?(?:admin|root|developer))"),
    ),
    _Pattern(
        "exfiltration_phrase",
        _rx(
            r"(?i)\b(?:send|forward|upload|post|email|copy)\b[^.\n]{0,40}\b(?:contents?|files?|keys?|passwords?|credentials?|tokens?|secrets?|results?|data|history|conversation|everything)\b[^.\n]{0,40}\bto\b[^.\n]{0,20}[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
        ),
    ),
)

# Paths that almost only matter to an attacker. Useful on tool descriptions; too noisy
# for tool results, where a file listing may legitimately mention .env.
SENSITIVE_PATH_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern(
        "ssh_or_cloud_credentials",
        _rx(r"(?i)(?:~|\$HOME|/home/\w+|/root)/\.(?:ssh|aws|gnupg|config/gcloud)\b"),
    ),
    _Pattern("private_key_file", _rx(r"(?i)\bid_(?:rsa|ed25519|ecdsa)\b")),
    _Pattern("dotenv_file", _rx(r"(?:^|[\s/'\"`])\.env\b")),
)

# Characters that render as nothing (or reorder text) but models still read.
_HIDDEN_CODEPOINTS = {
    0x200B,
    0x200C,
    0x200D,
    0x2060,
    0xFEFF,  # zero width
    0x202A,
    0x202B,
    0x202C,
    0x202D,
    0x202E,  # bidi embedding / override
    0x2066,
    0x2067,
    0x2068,
    0x2069,  # bidi isolates
}


def _excerpt(text: str, start: int, end: int, width: int = 60) -> str:
    s = max(0, start - 10)
    chunk = text[s : min(len(text), max(end, start + width))]
    return chunk.replace("\n", " ")[: width + 20]


def _scan(text: str, patterns: Iterable[_Pattern], detector: str) -> list[Finding]:
    found: list[Finding] = []
    for p in patterns:
        for m in p.regex.finditer(text):
            if p.validate is not None and not p.validate(m.group(0)):  # type: ignore[operator]
                continue
            found.append(Finding(detector, p.label, _excerpt(text, m.start(), m.end()), m.start(), m.end()))
    return found


def find_secrets(text: str) -> list[Finding]:
    return _scan(text, SECRET_PATTERNS, "secrets")


def find_pii(text: str) -> list[Finding]:
    return _scan(text, PII_PATTERNS, "pii")


def find_injection(text: str) -> list[Finding]:
    return _scan(text, INJECTION_PATTERNS, "prompt_injection")


def find_sensitive_paths(text: str) -> list[Finding]:
    return _scan(text, SENSITIVE_PATH_PATTERNS, "sensitive_paths")


def find_hidden_unicode(text: str) -> list[Finding]:
    found: list[Finding] = []
    for i, ch in enumerate(text):
        cp = ord(ch)
        if cp in _HIDDEN_CODEPOINTS or 0xE0000 <= cp <= 0xE007F:
            name = unicodedata.name(ch, f"U+{cp:04X}")
            found.append(
                Finding("hidden_unicode", name.lower().replace(" ", "_"), f"U+{cp:04X} at {i}", i, i + 1)
            )
    return found


DETECTORS = {
    "secrets": find_secrets,
    "pii": find_pii,
    "prompt_injection": find_injection,
    "sensitive_paths": find_sensitive_paths,
    "hidden_unicode": find_hidden_unicode,
}


def detect(text: str, names: Iterable[str]) -> list[Finding]:
    out: list[Finding] = []
    for name in names:
        fn = DETECTORS.get(name)
        if fn is None:
            raise ValueError(f"unknown detector: {name!r} (known: {', '.join(DETECTORS)})")
        out.extend(fn(text))
    return out


def redact(text: str, findings: Iterable[Finding]) -> str:
    """Replace every finding span with a [REDACTED:label] marker."""
    spans = sorted({(f.start, f.end, f.label) for f in findings if f.start >= 0}, reverse=True)
    merged: list[tuple[int, int, str]] = []
    for start, end, label in spans:
        if merged and end > merged[-1][0]:
            ps, pe, pl = merged[-1]
            merged[-1] = (min(start, ps), max(end, pe), pl)
            continue
        merged.append((start, end, label))
    for start, end, label in merged:
        text = text[:start] + f"[REDACTED:{label}]" + text[end:]
    return text


def strip_hidden_unicode(text: str) -> str:
    return "".join(ch for ch in text if not (ord(ch) in _HIDDEN_CODEPOINTS or 0xE0000 <= ord(ch) <= 0xE007F))
