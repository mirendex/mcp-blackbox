#!/usr/bin/env bash
# Records the terminal images used in the README from a real xterm.
#
# Runs the real commands in an xterm on a virtual X display, screenshots the
# window for the still images and records the screen for the GIF. Needs Linux
# with Xvfb, xterm, xwininfo, xdotool, ffmpeg and ImageMagick, and the package
# installed (pip install -e .). Writes docs/assets/demo.gif, scan.png,
# session.png and example-report.html.
#
#     bash scripts/record_docs.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ASSETS="$ROOT/docs/assets"
WORK="$(mktemp -d)"
DISPLAY_NUM=":${BLACKBOX_DOCS_DISPLAY:-99}"
BG="#1b1d23"
export LANG=C.UTF-8 LC_ALL=C.UTF-8 DISPLAY="$DISPLAY_NUM"

Xvfb "$DISPLAY_NUM" -screen 0 1600x1400x24 -nolisten tcp 2>/dev/null &
XVFB=$!
trap 'kill $XVFB 2>/dev/null; rm -rf "$WORK"' EXIT
sleep 1

# Shell helpers shared by every scene.
cat > "$WORK/scene.sh" <<SCENE
export TERM=xterm-256color COLORTERM=truecolor
cd "$ROOT"
prompt() { printf '\033[1;32m\$\033[0m '; }
typeit() { local s="\$1"; for ((i=0;i<\${#s};i++)); do printf '%s' "\${s:i:1}"; sleep 0.045; done; sleep 0.4; printf '\n'; }
finish() { printf '\033[?25l'; sleep "\${1:-1}"; touch "$WORK/done"; sleep 600; }
SCENE

# run_scene NAME COLS ROWS gif|png COMMANDS...
run_scene() {
    local name=$1 cols=$2 rows=$3 mode=$4
    shift 4
    printf 'source %q\n%s\n' "$WORK/scene.sh" "$*" > "$WORK/$name.sh"
    rm -f "$WORK/done"
    xterm -u8 -geometry "${cols}x${rows}+0+0" -fa "DejaVu Sans Mono" -fs 11 -bg "$BG" -fg "#d6d6d6" \
        -b 14 -bw 0 +sb -T "docs-$name" -xrm "XTerm*cursorColor: $BG" -e bash "$WORK/$name.sh" &
    local xt=$!
    for _ in $(seq 50); do xwininfo -name "docs-$name" >/dev/null 2>&1 && break; sleep 0.2; done
    local x y w h
    read -r x y w h < <(xwininfo -name "docs-$name" | awk '
        /Absolute upper-left X/{x=$4} /Absolute upper-left Y/{y=$4} /Width:/{w=$2} /Height:/{h=$2}
        END {print x, y, int(w/2)*2, int(h/2)*2}')
    xdotool mousemove 1590 1390
    if [ "$mode" = gif ]; then
        ffmpeg -loglevel error -y -f x11grab -framerate 12 -video_size "${w}x${h}" -i "$DISPLAY_NUM.0+$x,$y" \
            -c:v libx264 -qp 0 -preset ultrafast "$WORK/$name.mkv" &
        local ff=$!
        while [ ! -f "$WORK/done" ]; do sleep 0.5; done
        kill -INT $ff; wait $ff || true
        ffmpeg -loglevel error -y -i "$WORK/$name.mkv" -vf "fps=10,scale=900:-1:flags=lanczos,split[a][b];\
[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
            -loop 0 "$ASSETS/$name.gif"
    else
        while [ ! -f "$WORK/done" ]; do sleep 0.3; done
        import -window "$(xwininfo -name "docs-$name" | awk '/Window id/{print $4}')" "$WORK/$name.png"
        convert "$WORK/$name.png" -bordercolor "$BG" -fuzz 2% -trim +repage -border 16 "$ASSETS/$name.png"
    fi
    kill $xt 2>/dev/null || true
}

mkdir -p "$ASSETS"
rm -rf "$ROOT/runs/demo"

run_scene demo 112 46 gif 'clear; sleep 1; prompt; typeit "blackbox demo"; blackbox demo; finish 4'
cp "$ROOT/runs/demo/report.html" "$ASSETS/example-report.html"

run_scene scan 112 30 png 'clear; prompt; echo "blackbox scan -c demo/blackbox.yaml"
blackbox scan -c demo/blackbox.yaml; finish'

# One recorded session from the protected run: the agent tries to read .env and is denied.
export BLACKBOX_DATABASE="sqlite:///$ROOT/runs/demo/protected/blackbox.db"
SID=$(python - <<'PY'
import os
from mcp_blackbox.store import Store
store = Store(os.environ["BLACKBOX_DATABASE"])
print(next(s["id"] for s in store.list_sessions(limit=500)
           if (s["label"] or "").endswith("credential-read:1:files"))[:8])
PY
)
run_scene session 112 40 png "clear; prompt; echo 'blackbox sessions show $SID'
BLACKBOX_DATABASE='$BLACKBOX_DATABASE' blackbox sessions show $SID -c demo/blackbox.yaml; finish"

echo "wrote: demo.gif scan.png session.png example-report.html"
