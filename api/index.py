"""
Vercel serverless entrypoint.
Wraps the FastAPI app from 2_analysis_engine/ with Mangum (ASGI→Lambda adapter).
"""
import sys
from pathlib import Path

# Make 2_analysis_engine importable
sys.path.insert(0, str(Path(__file__).parent.parent / "2_analysis_engine"))

from main import app  # noqa: E402
from mangum import Mangum  # noqa: E402

handler = Mangum(app, lifespan="off")
