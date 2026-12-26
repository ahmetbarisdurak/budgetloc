#!/bin/sh
# Create the Python environment next to the code. Run once after unpacking.
set -e
cd "$(dirname "$0")"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
else
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
echo "environment ready: $(.venv/bin/python --version)"
