"""Render the terminal images used in the README.

Runs the real commands against the demo setup and records their output:

    pip install -e ".[dev,docs]"
    python scripts/render_docs.py

Writes docs/assets/scan.svg, docs/assets/demo.svg, docs/assets/session.svg
and docs/assets/demo.gif.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.segment import Segment
from rich.terminal_theme import MONOKAI

from mcp_blackbox import cli

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
WIDTH = 104


def recorder() -> Console:
    return Console(
        record=True,
        width=WIDTH,
        force_terminal=True,
        color_system="truecolor",
        highlight=False,
        file=io.StringIO(),
    )


def call(fn: Any, *args: Any, **kwargs: Any) -> None:
    with contextlib.suppress(typer.Exit):
        fn(*args, **kwargs)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    cli.err = Console(file=io.StringIO())
    work = Path("runs") / "docs"
    shutil.rmtree(work, ignore_errors=True)
    config = ROOT / "demo" / "blackbox.yaml"

    # 1. scan
    con = recorder()
    cli.out = con
    con.print("[bold green]$[/] blackbox scan -c demo/blackbox.yaml")
    call(cli.scan, servers=None, config=config, as_json=False)
    con.save_svg(str(ASSETS / "scan.svg"), title="blackbox scan", theme=MONOKAI)

    # 2. demo, recorded once and reused for the SVG and the GIF
    con = recorder()
    cli.out = con
    con.print("[bold green]$[/] blackbox demo")
    call(cli.demo, out_dir=work / "demo")
    segments = list(con._record_buffer)
    con.save_svg(str(ASSETS / "demo.svg"), title="blackbox demo", theme=MONOKAI, clear=False)
    shutil.copy(work / "demo" / "report.html", ASSETS / "example-report.html")

    # 3. one recorded session from the protected run
    os.environ["BLACKBOX_DATABASE"] = f"sqlite:///{(work / 'demo' / 'protected' / 'blackbox.db').resolve()}"
    from mcp_blackbox.store import Store

    store = Store(os.environ["BLACKBOX_DATABASE"])
    target = next(
        s for s in store.list_sessions(limit=500) if (s["label"] or "").endswith("credential-read:1:files")
    )
    con = recorder()
    cli.out = con
    con.print(f"[bold green]$[/] blackbox sessions show {target['id']}")
    call(cli.sessions_show, session_id=target["id"], config=config, as_json=False)
    con.save_svg(str(ASSETS / "session.svg"), title="blackbox sessions show", theme=MONOKAI)

    render_gif(segments, ASSETS / "demo.gif")
    shutil.rmtree(work, ignore_errors=True)
    print("wrote", *sorted(p.name for p in ASSETS.iterdir()))


# ------------------------------------------------------------------ GIF


def _lines(segments: list[Segment]) -> list[list[tuple[str, tuple[int, int, int] | None, bool]]]:
    lines: list[list[tuple[str, tuple[int, int, int] | None, bool]]] = [[]]
    for seg in segments:
        if seg.control:
            continue
        style = seg.style
        rgb = None
        bold = False
        if style is not None:
            bold = bool(style.bold)
            if style.color is not None:
                c = style.color.get_truecolor(MONOKAI)
                rgb = (c.red, c.green, c.blue)
        parts = seg.text.split("\n")
        for i, part in enumerate(parts):
            if i:
                lines.append([])
            if part:
                lines[-1].append((part, rgb, bold))
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _box(d: Any, ch: str, x: float, y: float, cw: float, lh: int, fill: tuple[int, int, int]) -> None:
    """Draw a box-drawing character as lines so borders join across rows."""
    name = unicodedata.name(ch, "")
    x0, x1 = round(x), round(x + cw)
    cx, cy = (x0 + x1) // 2, int(y + lh // 2 - 1)
    arms = set()
    if "VERTICAL" in name:
        arms |= {"UP", "DOWN"}
    if "HORIZONTAL" in name:
        arms |= {"LEFT", "RIGHT"}
    for arm in ("UP", "DOWN", "LEFT", "RIGHT"):
        if arm in name:
            arms.add(arm)
    t = 1 if "HEAVY" in name or "DOUBLE" in name else 0
    ends = {"UP": (cx, int(y)), "DOWN": (cx, int(y) + lh), "LEFT": (x0, cy), "RIGHT": (x1, cy)}
    for arm in arms:
        ex, ey = ends[arm]
        d.rectangle(
            (
                min(cx, ex) - (t if ex == cx else 0),
                min(cy, ey) - (t if ey == cy else 0),
                max(cx, ex),
                max(cy, ey),
            ),
            fill=fill,
        )


def render_gif(segments: list[Segment], path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    # DejaVu Sans Mono ships with most Linux distributions (fonts-dejavu-core)
    font_dir = Path(os.environ.get("BLACKBOX_DOCS_FONT_DIR", "/usr/share/fonts/truetype/dejavu"))
    regular = ImageFont.truetype(str(font_dir / "DejaVuSansMono.ttf"), 15)
    bold = ImageFont.truetype(str(font_dir / "DejaVuSansMono-Bold.ttf"), 15)
    cw = regular.getlength("M")
    lh = 20
    lines = _lines(segments)
    # drop the link-only lines at the bottom so the frame stays compact
    lines = [ln for ln in lines if not re.match(r"^(report|results): ", "".join(t for t, _, _ in ln))]
    bg = (MONOKAI.background_color.red, MONOKAI.background_color.green, MONOKAI.background_color.blue)
    fg = (MONOKAI.foreground_color.red, MONOKAI.foreground_color.green, MONOKAI.foreground_color.blue)
    w = int(cw * WIDTH) + 40
    h = lh * len(lines) + 70

    def frame(n_lines: int, typed: int | None = None) -> Image.Image:
        img = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(img)
        for i, colour in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d.ellipse((16 + i * 20, 14, 28 + i * 20, 26), fill=colour)
        y = 46
        for idx, ln in enumerate(lines[:n_lines]):
            col = 0
            budget = typed if (idx == 0 and typed is not None) else None
            for text, rgb, is_bold in ln:
                if budget is not None:
                    text = text[: max(budget, 0)]
                    budget -= len(text)
                # one glyph per cell keeps table borders aligned
                for ch in text:
                    x = 20 + col * cw
                    if "\u2500" <= ch <= "\u257f":
                        _box(d, ch, x, y, cw, lh, rgb or fg)
                    elif ch != " ":
                        d.text((round(x), y), ch, font=bold if is_bold else regular, fill=rgb or fg)
                    col += 1
            y += lh
        return img

    frames: list[Image.Image] = []
    durations: list[int] = []
    prompt = "".join(t for t, _, _ in lines[0])
    for n in range(2, len(prompt) + 1):
        frames.append(frame(1, typed=n))
        durations.append(70)
    frames.append(frame(1))
    durations.append(700)
    # reveal each table in one step: unprotected first, then protected
    breaks = [i for i, ln in enumerate(lines) if "".join(t for t, _, _ in ln).startswith("pass^k")]
    shown = 1
    for b in breaks:
        for n in range(shown + 1, b + 2, 3):
            frames.append(frame(n))
            durations.append(60)
        frames.append(frame(b + 1))
        durations.append(2200)
        shown = b + 1
    frames.append(frame(len(lines)))
    durations.append(5000)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    main()
