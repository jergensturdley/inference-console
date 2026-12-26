#!/usr/bin/env bash
# Install what the panel needs (first run only) and start it.   ./start.sh
set -euo pipefail
cd "$(dirname "$0")"
py=""
for c in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then py=$c; break; fi
done
if [ -z "$py" ]; then
  echo "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ and run this again." >&2
  exit 1
fi
if [ ! -x venv/bin/python ]; then
  echo "First start: preparing..."
  "$py" -m venv venv || { echo "Could not create the Python environment. On Debian or Ubuntu: sudo apt install python3-venv" >&2; exit 1; }
fi
if ! cmp -s requirements.txt venv/.requirements; then
  venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
  cp requirements.txt venv/.requirements
fi
port="${INFER_CONSOLE_PORT:-8817}"
echo "Open http://127.0.0.1:$port and sign in with this computer's password. Press Ctrl+C here to stop."
exec venv/bin/python panel.py
