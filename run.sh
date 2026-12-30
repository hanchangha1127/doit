#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    echo "Set up the ROCm virtual environment first. See agent.md." >&2
    exit 1
fi
if [[ "${1:-}" == "--prepare" ]]; then
    shift
    "$python" -u -m doit_dt prepare
fi
exec "$python" -u server.py --open-browser "$@"
