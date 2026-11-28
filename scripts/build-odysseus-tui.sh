#!/bin/bash
# Build odysseus-tui as a self-contained app folder: dist/odysseus-tui/
# (a one-folder build starts in ~0.2s; a one-file build unpacks itself on every run, ~4s)
#
#   scripts/build-odysseus-tui.sh                 # build
#   scripts/build-odysseus-tui.sh --install       # build, then link /usr/local/bin/odysseus-tui to it
#                                                 # (sudo only the first time; later rebuilds are live)
#
# Uses the repo's .venv (needs requirements-tui.txt + pyinstaller installed).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
PY="${PYTHON:-$REPO_DIR/.venv/bin/python}"
WORK="build/odysseus-tui"

"$PY" -c "import textual, httpx, PyInstaller" 2>/dev/null || {
    echo "Missing build deps. Run: $PY -m pip install -r requirements-tui.txt pyinstaller" >&2
    exit 1
}

mkdir -p "$WORK"
# PyInstaller needs a plain script entry point (odysseus_tui/__main__.py uses a relative import).
cat > "$WORK/entry.py" <<'PYEOF'
import sys
from odysseus_tui.app import main
sys.exit(main(sys.argv[1:]))
PYEOF

"$PY" -m PyInstaller \
    --noconfirm --clean --onedir \
    --name odysseus-tui \
    --workpath "$WORK" --specpath "$WORK" --distpath dist \
    --paths "$REPO_DIR" \
    --add-data "$REPO_DIR/odysseus_tui/app.tcss:odysseus_tui" \
    --collect-submodules odysseus_tui \
    --collect-data textual \
    "$WORK/entry.py"

echo
echo "Built dist/odysseus-tui/ ($(du -sh dist/odysseus-tui | cut -f1))"

TARGET="$REPO_DIR/dist/odysseus-tui/odysseus-tui"
LINK=/usr/local/bin/odysseus-tui
if [ "${1:-}" = "--install" ]; then
    if [ "$(readlink "$LINK" 2>/dev/null)" = "$TARGET" ]; then
        echo "$LINK already points here; the rebuild is live."
    else
        sudo ln -sf "$TARGET" "$LINK"
        echo "Linked $LINK -> $TARGET"
    fi
else
    echo "Link it onto PATH (once) with: scripts/build-odysseus-tui.sh --install"
fi
