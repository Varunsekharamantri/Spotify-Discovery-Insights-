#!/bin/bash
cd "$(dirname "$0")/phase3_analysis"
source ../venv/bin/activate
exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-8080}"
