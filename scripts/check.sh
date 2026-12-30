#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
if [[ $# -gt 1 || ( $# -gt 0 && $1 != --framework ) ]]; then
    echo 'Usage: scripts/check.sh [--framework]' >&2
    exit 2
fi
lake build
lake env leanchecker --verbose KVCache
python3 -S tests/offline.py
python3 -S tests/external.py
if [[ $# == 1 ]]; then
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    "${PYTHON:-.venv/bin/python}" scripts/capture.py "$work/fresh"
    for name in baseline good alternate bad drift stale; do
        cmp "examples/$name.json" "$work/fresh/$name.json"
    done
    echo 'Reproduced six Transformers CPU traces byte for byte'
    "${PYTHON:-.venv/bin/python}" tests/live.py
fi
