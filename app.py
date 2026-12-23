"""Hugging Face Gradio-SDK launcher for Soundbite.

The Space uses the Gradio runtime for dependency/build management, while the
actual Soundbite application remains the FastAPI backend plus custom HTML UI.
This keeps the existing voice-library experience intact without requiring a
Docker Space.
"""

import os


# Hugging Face Storage Buckets are conventionally mounted at /data. The local
# fallback keeps the same launcher usable outside Spaces.
if os.path.isdir("/data"):
    os.environ.setdefault("SOUNDBITE_DATA_DIR", "/data/soundbite")

from backend import app  # noqa: E402
import uvicorn  # noqa: E402


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "7860")),
        workers=1,
    )
