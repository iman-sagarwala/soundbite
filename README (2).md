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
available across browser refreshes and server restarts. Accounts keep each
user's voice library isolated from other accounts on the same server.

## Accounts and private voice libraries

The app provides username/password accounts with server-side sessions. Passwords
are stored as salted PBKDF2 hashes, and each voice is written under its owner's
directory:

```text
SOUNDBITE_DATA_DIR/
├── auth.sqlite3
└── users/<user_id>/voices/
    ├── <voice_id>.wav
    └── <voice_id>.json
```

On a private first-run Space, the first account created through the app becomes
the owner account and claims any existing legacy voices automatically. That is
the easiest setup and does not require manually entering bootstrap secrets.

For a public/protected deployment, or if you want the owner account created
before anyone can reach the signup screen, add these two Hugging Face Space
**Secrets** instead:

- `SOUNDBITE_ADMIN_USERNAME` — your owner username
- `SOUNDBITE_ADMIN_PASSWORD` — a strong password of at least 10 characters

The configured owner account can administer all libraries. Ordinary accounts
can only list, synthesize, edit, download, append to, or delete their own
voices. Keep the Space private if the audio is sensitive; account isolation
does not change the fact that the server operator controls the mounted data.

## Persistent voice library

Each saved voice is stored beneath its account directory in `SOUNDBITE_DATA_DIR`
(or `data/soundbite/` by default):

- `voices/<voice_id>.wav` — the combined reference recording used by Qwen3-TTS
- `voices/<voice_id>.json` — name, transcript, tags, personality notes, profile
  status, timestamps, and model metadata
- `hf-cache/` and `torch-cache/` — downloaded model assets

Set `SOUNDBITE_DATA_DIR` to a mounted volume in a hosted GPU deployment so the
accounts, sessions, voice libraries, and model cache survive container
restarts. The browser restores only the logged-in user's profiles from
`GET /api/voices`; the library also supports searching, sorting, editing
metadata, setting an active voice, adding recordings, downloading a reference
sample, and deleting a profile.

Voice recordings should only be created and used with the speaker's permission.

## Hugging Face Gradio Space

The repository includes `app.py`, a Gradio-SDK launcher that serves the
existing FastAPI backend and custom Soundbite interface on port `7860`. Select
the **Gradio** SDK for the Space; no Dockerfile is required. Choose GPU
hardware in the Space settings and attach a writable volume at `/data` if
cloned voices must survive Space restarts.

## Personal browser extension

The `extension/` directory contains a Manifest V3 Chrome/Edge extension for
reading highlighted webpage text. After logging in, click **get extension** in
the Soundbite navigation bar to download the current extension as a ZIP. Unzip
it, open `chrome://extensions` (or `edge://extensions`), enable **Developer
mode**, choose **Load unpacked**, and select the unzipped folder containing
`manifest.json`. The direct download cannot install itself because Chrome and
Edge require users to approve unpacked extensions.

Enter the private Soundbite Space URL in the extension and keep the Soundbite
tab open. The extension asks that tab to use the signed-in user's saved voices
and GPU connection; it does not contain the Hugging Face token or call the
backend directly. OCR is not needed for selectable webpage text. It is only
needed later for images or scanned PDFs.
