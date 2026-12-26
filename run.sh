#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
elif [ -x "$SCRIPT_DIR/pyenv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/pyenv/bin/python"
else
    echo "Error: No Python virtual environment found (.venv or pyenv)."
    echo "Create one with: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

echo "========================================================"
echo "Starting RoomAlign AI - Spatial Layout Optimization..."
echo "========================================================"
exec "$PYTHON_BIN" -m streamlit run "$SCRIPT_DIR/app.py"
