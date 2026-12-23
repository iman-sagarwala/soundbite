---
title: Soundbite
emoji: 🎙️
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: "5.49.1"
app_file: app.py
python_version: "3.12"
---

# soundbite

Soundbite is a local-first voice library and document reader. Create a named
voice from a short recording, reuse it for text-to-speech, and keep the voice
available across browser refreshes and server restarts.

## Persistent voice library

Each saved voice is stored beneath `SOUNDBITE_DATA_DIR` (or
`data/soundbite/` by default):

- `voices/<voice_id>.wav` — the combined reference recording used by Qwen3-TTS
- `voices/<voice_id>.json` — name, transcript, tags, personality notes, profile
  status, timestamps, and model metadata
- `hf-cache/` and `torch-cache/` — downloaded model assets

Set `SOUNDBITE_DATA_DIR` to a mounted volume in a hosted GPU deployment so the
voice library survives container restarts. The browser restores saved profiles
from `GET /api/voices`; the library also supports searching, sorting, editing
metadata, setting an active voice, adding recordings, downloading a reference
sample, and deleting a profile.

Voice recordings should only be created and used with the speaker's permission.

## Hugging Face Gradio Space

The repository includes `app.py`, a Gradio-SDK launcher that serves the
existing FastAPI backend and custom Soundbite interface on port `7860`. Select
the **Gradio** SDK for the Space; no Dockerfile is required. Choose GPU
hardware in the Space settings and attach a writable volume at `/data` if
cloned voices must survive Space restarts.
