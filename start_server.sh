#!/bin/bash
# Launch the analysis dashboard. Calls the venv's Python directly so it works
# even if the venv was created elsewhere (activate/console-scripts hardcode the
# original path; the python symlink does not).
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR/2_analysis_engine"
exec "$DIR/venv/bin/python" -m uvicorn main:app --host 0.0.0.0 --port "${PORT:-8080}"
