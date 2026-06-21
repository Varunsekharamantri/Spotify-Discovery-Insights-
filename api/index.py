"""
Vercel serverless entrypoint.
Wraps the FastAPI app from phase3_analysis/ with Mangum (ASGI→Lambda adapter).
"""
import sys
from pathlib import Path

# Make phase3_analysis importable
sys.path.insert(0, str(Path(__file__).parent.parent / "phase3_analysis"))

from main import app  # noqa: E402
from mangum import Mangum  # noqa: E402

handler = Mangum(app, lifespan="off")
