# =============================================================================
# SOUNDBITE — persistent FastAPI backend for a GPU host.
# Run with: uvicorn backend:app --host 0.0.0.0 --port ${PORT:-7860}
# The GPU model is loaded at startup and kept resident for TTS requests.
# Set SOUNDBITE_DATA_DIR to a mounted persistent volume to retain voices/cache.
# =============================================================================

import asyncio, base64, hashlib, hmac, io, os, json, re, secrets, shutil, sqlite3, time, uuid, tempfile, threading, subprocess, zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional
from urllib import error as urllib_error, request as urllib_request

import numpy as np
import soundfile as sf
from PIL import Image, ImageOps

from fastapi import Cookie, Depends, FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware


# ---------------------------------------------------------------- 0. paths --
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.expanduser(os.environ.get(
    "SOUNDBITE_DATA_DIR", os.path.join(ROOT_DIR, "data", "soundbite")
)))
LEGACY_VOICE_DIR = os.path.join(BASE_DIR, "voices")
USER_ROOT = os.path.join(BASE_DIR, "users")
AUTH_DB = os.path.join(BASE_DIR, "auth.sqlite3")
os.makedirs(LEGACY_VOICE_DIR, exist_ok=True)
os.makedirs(USER_ROOT, exist_ok=True)

# Keep model downloads on the mounted volume across container restarts.
os.environ.setdefault("HF_HOME", os.path.join(BASE_DIR, "hf-cache"))
os.environ.setdefault("TORCH_HOME", os.path.join(BASE_DIR, "torch-cache"))

PORT = int(os.environ.get("PORT", os.environ.get("SOUNDBITE_PORT", "7860")))
VOICE_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
MISTRAL_OCR_URL = "https://api.mistral.ai/v1/ocr"
MISTRAL_OCR_MODEL = os.environ.get("MISTRAL_OCR_MODEL", "mistral-ocr-latest")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "").strip()


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


# -------------------------------------------------------------- 0a. auth --
# Accounts are intentionally kept in the same mounted data directory as the
# voices. Passwords are never stored directly; sessions are server-side and
# the browser receives only an HttpOnly session cookie.
SESSION_COOKIE = "soundbite_session"
SESSION_MAX_AGE = 60 * 60 * 24 * 30
PASSWORD_ITERATIONS = 310_000


def _db_connect():
    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row
    return conn


def _init_auth_db():
    with _db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id)")


_init_auth_db()


def _user_payload(row):
    return {
        "id": row["id"],
        "username": row["username"],
        "is_admin": bool(row["is_admin"]),
    }


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )
    return "pbkdf2_sha256${}${}${}".format(
        PASSWORD_ITERATIONS,
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_b64, digest_b64 = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(digest_b64.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations)
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _normal_username(value: str) -> str:
    return (value or "").strip().lower()


def _get_user_by_username(username: str):
    with _db_connect() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE username = ?", (_normal_username(username),)
        ).fetchone()


def _get_user_by_id(user_id: str):
    with _db_connect() as conn:
        return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def _user_count() -> int:
    with _db_connect() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])


def _create_user(username: str, password: str, is_admin: bool = False):
    user_id = "u_" + uuid.uuid4().hex
    username = _normal_username(username)
    with _db_connect() as conn:
        conn.execute(
            "INSERT INTO users(id, username, password_hash, is_admin, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, username, _hash_password(password), int(is_admin), _now_iso()),
        )
    return _get_user_by_id(user_id)


def _session_user(raw_token: Optional[str]):
    if not raw_token:
        return None
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now = int(time.time())
    with _db_connect() as conn:
        row = conn.execute(
            """
            SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > ?
            """, (token_hash, now)
        ).fetchone()
        if not row:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
    return _user_payload(row) if row else None


def require_user(
    soundbite_session: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE),
):
    user = _session_user(soundbite_session)
    if not user:
        raise HTTPException(401, "Log in to use Soundbite.")
    return user


def _start_session(response: Response, request: Request, user_id: str):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    expires_at = int(time.time()) + SESSION_MAX_AGE
    with _db_connect() as conn:
        conn.execute(
            "INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (token_hash, user_id, expires_at),
        )
    secure = request.url.scheme == "https" or os.environ.get(
        "SOUNDBITE_COOKIE_SECURE", "0"
    ).lower() in ("1", "true", "yes")
    response.set_cookie(
        SESSION_COOKIE, token, max_age=SESSION_MAX_AGE, httponly=True,
        secure=secure, samesite="lax", path="/",
    )


def _voice_dir_for_owner(owner_id: str) -> str:
    path = os.path.join(USER_ROOT, owner_id, "voices")
    os.makedirs(path, exist_ok=True)
    return path


# --------------------------------------------------------------- 1. models --
# One model cache per service process; the TTS model stays loaded between requests.
_M = {}
_GPU_INFERENCE_LOCK = threading.Lock()
_VOICE_PROMPT_LOCK = threading.Lock()
_PROFILE_REVISIONS = {}

# TTS and ASR load at service startup. Mistral OCR is a remote API and is
# called only when an image is uploaded.


def _require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Start this service on an NVIDIA GPU host "
            "with its GPU runtime enabled."
        )
    if not _M.get("gpu_logged"):
        print("GPU:", torch.cuda.get_device_name(0))
        _M["gpu_logged"] = True
    return torch


def _need_tts():
    if "tts" not in _M:
        torch = _require_gpu()
        from qwen_tts import Qwen3TTSModel
        print("loading Qwen3-TTS…")
        # Older GPUs such as the Tesla T4 do not support native bfloat16.
        # Pick a dtype supported by the host rather than assuming one GPU type.
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported()
                 else torch.float16)
        _M["tts"] = Qwen3TTSModel.from_pretrained(
            VOICE_MODEL,
            device_map="cuda:0",
            dtype=dtype,
        )
        print("  Qwen3-TTS ready")
    return _M["tts"]


def _need_asr():
    if "asr" not in _M:
        _require_gpu()
        import whisper
        print("loading Whisper…")
        _M["asr"] = whisper.load_model("small", device="cuda")
        print("  Whisper ready")
    return _M["asr"]


def _need_ocr():
    if "ocr" not in _M:
        from paddleocr import PaddleOCR      # ImportError propagates as a 503
        print("loading PaddleOCR…")
        # Keep OCR independent of the TTS CUDA runtime. The keyword names
        # changed between PaddleOCR 2.x and 3.x, so try the current API first
        # and retain the older fallback for an already-built Space.
        last = None
        for kw in (
            dict(lang="en", use_doc_orientation_classify=False,
                 use_doc_unwarping=False, use_textline_orientation=False,
                 text_det_limit_type="max", text_det_limit_side_len=1600),
            dict(lang="en", use_textline_orientation=False,
                 text_det_limit_type="max", text_det_limit_side_len=1600),
            dict(use_textline_orientation=True, lang="en",
                 text_det_limit_type="max", text_det_limit_side_len=1600),
            dict(use_angle_cls=True, lang="en",
                 det_limit_type="max", det_limit_side_len=1600),
            dict(use_angle_cls=True, lang="en"),
        ):
            try:
                _M["ocr"] = PaddleOCR(**kw)
                break
            except (TypeError, ValueError) as e:
                last = e
        else:
            raise last
        print("  PaddleOCR ready")
    return _M["ocr"]


# ------------------------------------------------------------- 2. chunking --
# Referenced by /api/chunks. Splits on paragraphs first, then sentences, so the
# layout-aware OCR's paragraph breaks actually buy something.

_SENT = re.compile(r'(?<=[.!?。！？])\s+')


def _split_chunks(text: str, max_chars: int = 640) -> List[str]:
    text = re.sub(r'[ \t]+', ' ', text or '').strip()
    if not text:
        return []

    chunks: List[str] = []
    for para in re.split(r'\n\s*\n', text):
        para = para.strip()
        if not para:
            continue
        cur = ''
        for s in _SENT.split(para):
            s = s.strip()
            if not s:
                continue
            while len(s) > max_chars:              # one runaway sentence
                cut = s.rfind(' ', 0, max_chars)
                if cut <= 0:
                    cut = max_chars
                if cur:
                    chunks.append(cur)
                    cur = ''
                chunks.append(s[:cut].strip())
                s = s[cut:].strip()
            if not cur:
                cur = s
            elif len(cur) + 1 + len(s) <= max_chars:
                cur += ' ' + s
            else:
                chunks.append(cur)
                cur = s
        if cur:
            chunks.append(cur)
    return [c for c in chunks if c.strip()]


# ---------------------------------------------------- 3. layout-aware OCR ---
# Recognition is stock PaddleOCR; only the ordering changed. Sorting lines by
# banded y then x interleaves a two-column page (colA-1, colB-1, colA-2, …).
# A recursive XY-cut over the polygons handles columns and block text in one
# code path — block text is simply the zero-gutter case, not a separate mode.

def _poly_bbox(poly):
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


def _ocr_lines(img):
    """-> [(text, score, (x0, y0, x1, y1))] in raw detection order."""
    engine = _need_ocr()
    res = None
    if hasattr(engine, "predict"):
        try:
            res = engine.predict(img)
        except Exception:
            res = None
    if res is None:
        try:
            res = engine.ocr(img, cls=True)
        except TypeError:
            res = engine.ocr(img)

    out = []
    pages = [] if res is None else res
    for page in pages:
        if page is None:
            continue

        # PaddleOCR 3.x returns an OCRResult that is usually dict-like, but
        # some minor releases expose the JSON mapping through `.json` instead.
        page_map = page
        if not hasattr(page_map, "get") and hasattr(page_map, "json"):
            try:
                page_map = page_map.json
                if callable(page_map):
                    page_map = page_map()
                if isinstance(page_map, str):
                    page_map = json.loads(page_map)
            except Exception:
                page_map = page

        if hasattr(page_map, "get") and page_map.get("rec_texts") is not None:   # 3.x
            texts = list(page_map.get("rec_texts"))
            scores = page_map.get("rec_scores")
            scores = [1.0] * len(texts) if scores is None else list(scores)
            polys = page_map.get("rec_polys")
            if polys is None or len(polys) == 0:
                polys = page_map.get("dt_polys")
            polys = [] if polys is None else list(polys)
            for t, s, p in zip(texts, scores, polys):
                if t and t.strip():
                    out.append((t.strip(), float(s), _poly_bbox(p)))
            continue

        for entry in page:                                                # 2.x
            try:
                box, txt, score = entry[0], entry[1][0], float(entry[1][1])
            except Exception:
                continue
            if txt and txt.strip():
                out.append((txt.strip(), score, _poly_bbox(box)))
    return out


# Every threshold below is a multiple of median line height, so nothing is tied
# to a pixel constant — a 600dpi scan and a phone photo behave the same.

def _median_h(lines):
    hs = [b[3] - b[1] for _, _, b in lines]
    return float(np.median(hs)) if hs else 1.0


def _sorted_y(lines):
    return sorted(lines, key=lambda l: (l[2][1], l[2][0]))


def _hsplit(lines, gap):
    ls = _sorted_y(lines)
    bands, cur, bottom = [], [ls[0]], ls[0][2][3]
    for ln in ls[1:]:
        if ln[2][1] - bottom >= gap:
            bands.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
        bottom = max(bottom, ln[2][3])
    bands.append(cur)
    return bands


def _vsplit(lines, min_gap_frac=0.035):
    """Columns from the union of every line's x-interval.

    In block text the lines all overlap horizontally, so the union collapses to
    a single span and this returns immediately. That's what lets one setting
    cover both layouts.
    """
    xs = [(b[0], b[2]) for _, _, b in lines]
    x0, x1 = min(a for a, _ in xs), max(b for _, b in xs)
    W = x1 - x0
    if W <= 0:
        return [lines]
    gap_min = max(min_gap_frac * W, 0.9 * _median_h(lines))

    iv = sorted(xs)
    merged = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if len(merged) == 1:
        return [lines]

    cuts = [(merged[i][1] + merged[i + 1][0]) / 2
            for i in range(len(merged) - 1)
            if merged[i + 1][0] - merged[i][1] >= gap_min]
    if not cuts:
        return [lines]

    bounds = [x0 - 1] + cuts + [x1 + 1]
    cols = []
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i], bounds[i + 1]
        grp = [l for l in lines if lo <= (l[2][0] + l[2][2]) / 2 < hi]
        if grp:
            cols.append(grp)
    return cols if len(cols) > 1 else [lines]


def _peel_wide(lines, thresh=0.70):
    """A full-width title bridges the gutter and hides it — peel it out."""
    x0 = min(b[0] for _, _, b in lines)
    x1 = max(b[2] for _, _, b in lines)
    W = max(x1 - x0, 1.0)
    wide_idx = {i for i, l in enumerate(lines)
                if (l[2][2] - l[2][0]) / W >= thresh}
    if not wide_idx or len(wide_idx) == len(lines):
        return [lines]

    wides = sorted((lines[i] for i in wide_idx), key=lambda l: l[2][1])
    remaining = [l for i, l in enumerate(lines) if i not in wide_idx]
    parts = []
    for w in wides:
        wy = w[2][1]
        above = [l for l in remaining if (l[2][1] + l[2][3]) / 2 < wy]
        remaining = [l for l in remaining if (l[2][1] + l[2][3]) / 2 >= wy]
        if above:
            parts.append(above)
        parts.append([w])
    if remaining:
        parts.append(remaining)
    return parts


def _leaf_blocks(lines, depth=0):
    if len(lines) <= 1 or depth >= 12:
        return [_sorted_y(lines)] if lines else []

    h = _median_h(lines)

    bands = _hsplit(lines, gap=1.8 * h)
    if len(bands) > 1:
        return [b for band in bands for b in _leaf_blocks(band, depth + 1)]

    cols = _vsplit(lines)
    if len(cols) > 1:
        return [b for c in cols for b in _leaf_blocks(c, depth + 1)]

    # Only accept the peel if it actually reveals a gutter — otherwise a
    # paragraph whose last line is short gets shredded into one block per line.
    parts = _peel_wide(lines)
    if len(parts) > 1 and any(len(_vsplit(p)) > 1 for p in parts):
        return [b for p in parts for b in _leaf_blocks(p, depth + 1)]

    return [_sorted_y(lines)]


_CJK = re.compile('[　-鿿＀-￯]')
_SENT_END = re.compile(r'[.!?。！？"\'\)\]]\s*$')


def _join(a, b):
    if not a:
        return b
    if a.endswith('-') and b[:1].islower():
        return a[:-1] + b                     # de-hyphenate across line breaks
    if _CJK.search(a[-1]) or _CJK.search(b[0]):
        return a + b
    return a + ' ' + b


def _paragraphs(block):
    if not block:
        return []
    h = _median_h(block)
    ls = _sorted_y(block)
    right = max(b[2] for _, _, b in ls)

    paras, cur, prev = [], '', None
    for ln in ls:
        txt, _, bb = ln
        brk = False
        if prev is not None:
            gap = bb[1] - prev[2][3]
            short = prev[2][2] < right - 2.0 * h
            brk = gap > 1.5 * h or (short and _SENT_END.search(prev[0]) is not None)
        if brk and cur:
            paras.append(cur)
            cur = txt
        else:
            cur = _join(cur, txt)
        prev = ln
    if cur:
        paras.append(cur)
    return paras


def ocr_image_to_text(pil_img):
    arr = np.array(pil_img.convert("RGB"))
    lines = _ocr_lines(arr)
    if not lines:
        return "", 0
    paras = []
    for block in _leaf_blocks(lines):
        paras.extend(_paragraphs(block))
    return "\n\n".join(p for p in paras if p.strip()), len(lines)


def _mistral_ocr_image(pil_img):
    """Run one image through Mistral OCR and return its Markdown text."""
    if not MISTRAL_API_KEY:
        raise RuntimeError("MISTRAL_API_KEY is not configured.")

    # JPEG is substantially smaller than a camera PNG while retaining enough
    # detail for document OCR. Cap very large photos to reduce upload latency.
    img = pil_img.convert("RGB")
    max_side = max(img.size)
    if max_side > 2400:
        scale = 2400 / max_side
        img = img.resize((max(1, int(img.width * scale)),
                          max(1, int(img.height * scale))), Image.LANCZOS)
    encoded_image = io.BytesIO()
    img.save(encoded_image, format="JPEG", quality=92, optimize=True)
    image_data = base64.b64encode(encoded_image.getvalue()).decode("ascii")

    payload = json.dumps({
        "model": MISTRAL_OCR_MODEL,
        "document": {
            "type": "image_url",
            "image_url": f"data:image/jpeg;base64,{image_data}",
        },
    }).encode("utf-8")
    req = urllib_request.Request(
        MISTRAL_OCR_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {MISTRAL_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib_error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Mistral OCR request failed ({e.code}): {detail[:500]}") from e
    except urllib_error.URLError as e:
        raise RuntimeError(f"Could not reach Mistral OCR: {e.reason}") from e

    pages = result.get("pages") or []
    markdown = "\n\n".join(
        str(page.get("markdown") or "").strip()
        for page in pages
        if isinstance(page, dict) and page.get("markdown")
    ).strip()
    return _ocr_markdown_to_plain(markdown)


def _ocr_markdown_to_plain(markdown):
    """Remove presentation-only Markdown before text goes to the speech UI."""
    lines = []
    for raw_line in (markdown or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            if line.startswith("```"):
                continue
            if lines and lines[-1] != "":
                lines.append("")
            continue
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = line.replace("**", "").replace("__", "").replace("`", "")
        if re.fullmatch(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?", line):
            continue
        # Mistral returns tables as Markdown. Pipes are layout markers, not
        # words that should be sent to the speech model.
        line = line.strip("|").replace("|", " ")
        lines.append(line)
    return _normalize_math_for_speech("\n".join(lines).strip())


_LATEX_SPEECH = {
    "alpha": "alpha",
    "beta": "beta",
    "chi": "chi",
    "eta": "eta",
    "iota": "iota",
    "kappa": "kappa",
    "varepsilon": "epsilon",
    "epsilon": "epsilon",
    "Delta": "delta",
    "delta": "delta",
    "Gamma": "gamma",
    "gamma": "gamma",
    "Lambda": "lambda",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "Omega": "omega",
    "omega": "omega",
    "rho": "rho",
    "Sigma": "sigma",
    "sigma": "sigma",
    "tau": "tau",
    "Theta": "theta",
    "theta": "theta",
    "upsilon": "upsilon",
    "Phi": "phi",
    "phi": "phi",
    "Pi": "pi",
    "pi": "pi",
    "xi": "xi",
    "zeta": "zeta",
    "varphi": "phi",
    "vartheta": "theta",
    "varsigma": "sigma",
    "le": "less than or equal to",
    "leq": "less than or equal to",
    "ge": "greater than or equal to",
    "geq": "greater than or equal to",
    "ne": "not equal to",
    "neq": "not equal to",
    "approx": "approximately",
    "times": "times",
    "cdot": "times",
    "pm": "plus or minus",
    "infty": "infinity",
    "rightarrow": "right arrow",
    "leftarrow": "left arrow",
    "to": "to",
    "mapsto": "maps to",
    "sum": "summation",
    "prod": "product",
}


_UNICODE_MATH_SPEECH = {
    "Δ": " delta ",
    "δ": " delta ",
    "ε": " epsilon ",
    "ϵ": " epsilon ",
    "λ": " lambda ",
    "Ω": " omega ",
    "ω": " omega ",
    "Σ": " sigma ",
    "∑": " summation ",
    "∞": " infinity ",
    "≤": " less than or equal to ",
    "≥": " greater than or equal to ",
    "≠": " not equal to ",
    "≈": " approximately ",
    "→": " right arrow ",
    "←": " left arrow ",
    "×": " times ",
    "±": " plus or minus ",
}


def _normalize_math_for_speech(text: str) -> str:
    """Turn common OCR LaTeX and math glyphs into pronounceable text."""
    value = str(text or "")

    # A hyphen at the end of a scanned line is usually a word-wrap artifact:
    # inter-\nnational -> international. A hyphen inside a word stays intact.
    value = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", value)

    def decimal_to_speech(match):
        whole = match.group(1)
        digits = " ".join(match.group(2))
        return f"{whole} point {digits}"

    def division_to_speech(match):
        left = match.group(1)
        right = match.group(2)
        return f"{left} divided by {right}"

    # Decimal point: 0.63636 -> 0 point 6 3 6 3 6.
    value = re.sub(
        r"(?<![\w.])(-?\d+)\.(\d+)(?![\w.])",
        decimal_to_speech,
        value,
    )

    # Numeric division: 7 / 11 -> 7 divided by 11. URLs and paths do not
    # match because they do not have numeric operands on both sides.
    value = re.sub(
        r"(?<![\w/])(-?\d+)\s*/\s*(-?\d+)(?![\w/])",
        division_to_speech,
        value,
    )

    # Remove delimiters first, then expand the structures most likely to come
    # from OCR of a textbook or worksheet.
    value = value.replace("$$", " ").replace("$", " ")
    value = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", value)
    value = re.sub(
        r"\\frac\s*\{1\}\s*\{2\}\s*([A-Za-z])",
        r"one half times \1",
        value,
    )
    value = re.sub(
        r"\\frac\s*\{1\}\s*\{2\}",
        "one half",
        value,
    )
    value = re.sub(
        r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}",
        r"\1 over \2",
        value,
    )
    value = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"square root of \1", value)
    value = re.sub(
        r"([A-Za-z])_\{?([A-Za-z0-9+\-]+)\}?",
        r"\1 subscript \2",
        value,
    )
    value = re.sub(r"([A-Za-z0-9])\^\{?2\}?", r"\1 squared", value)
    value = re.sub(
        r"([A-Za-z0-9])\^\{?([+\-]?[0-9]+)\}?",
        r"\1 to the power of \2",
        value,
    )

    # Only interpret hyphens as mathematical minus signs on lines that already
    # look mathematical. Plain prose such as "inter-national" is preserved.
    def format_math_line(line):
        if re.search(
            r"(?:=|subscript|squared|power of|less than|greater than|divided by)",
            line,
            re.I,
        ):
            return re.sub(r"(?<=\w)\s+-\s+(?=\w)", " minus ", line)
        return line

    def format_nonmath_line(line):
        # A year/page range is read as "to", not as a hyphen or minus sign.
        line = re.sub(
            r"\b((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2})\b",
            r"\1 to \2",
            line,
        )
        line = re.sub(
            r"\b(pages?|chapters?|sections?|pp?\.)\s+(\d+)\s*[-–]\s*(\d+)\b",
            r"\1 \2 to \3",
            line,
            flags=re.I,
        )

        # A spaced hyphen between clauses or parenthetical information is an
        # OCR version of a dash. Keep it as punctuation so TTS pauses naturally.
        line = re.sub(r"\s*--+\s*", " — ", line)
        line = re.sub(r"\s+-\s+", " — ", line)
        line = re.sub(r"\s*[—]\s*", " — ", line)
        return line

    formatted_lines = []
    for line in value.splitlines():
        if re.search(
            r"(?:=|subscript|squared|power of|less than|greater than|divided by)",
            line,
            re.I,
        ):
            formatted_lines.append(format_math_line(line))
        else:
            formatted_lines.append(format_nonmath_line(line))
    value = "\n".join(formatted_lines)

    for command, spoken in sorted(
        _LATEX_SPEECH.items(), key=lambda item: -len(item[0])
    ):
        value = re.sub(r"\\" + re.escape(command) + r"\b", spoken, value)

    # In ordinary prose, and/or is read as two words rather than as a symbol.
    value = re.sub(r"\band/or\b", "and or", value, flags=re.I)

    # Strip any remaining LaTeX command without allowing a raw backslash or a
    # command name such as "varepsilon" to reach the TTS model.
    value = re.sub(r"\\([A-Za-z]+)", r"\1", value)
    value = value.replace("{", " ").replace("}", " ")

    extra_symbols = {
        "½": " one half ",
        "⅜": " three eighths ",
        "§": " section ",
        "©": " copyright ",
        "™": " trademark ",
    }
    for symbol, spoken in {**_UNICODE_MATH_SPEECH, **extra_symbols}.items():
        value = value.replace(symbol, spoken)

    # Markdown/table remnants should never be spoken literally.
    value = value.replace("|", " ")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


# ------------------------------------------------------- 4. voice profiling --
# Two passes. First measure what a transcript cannot tell you — pace, pause
# structure, pitch movement — straight off the waveform. Then hand those numbers
# plus the transcript to Claude and get back a structured style card with worked
# examples, which every later rewrite uses as few-shot context.
#
# This runs once per voice, in a background thread, and is persisted to disk.

FILLERS = {"um", "uh", "er", "ah", "like", "yeah", "okay", "so", "right",
           "basically", "actually", "literally", "honestly", "anyway", "mean"}

DISCOURSE = ["so", "but", "and then", "you know", "i mean", "right", "okay",
             "well", "anyway", "basically", "actually", "the thing is",
             "here's the thing", "look", "now"]

CONTRACTIONS = re.compile(r"\b\w+'(s|re|ve|ll|d|t|m)\b", re.I)


def _transcribe(wav_path):
    """Word timestamps when we can get them, a plain transcript when we can't."""
    asr = _need_asr()
    try:
        with _GPU_INFERENCE_LOCK:
            return asr.transcribe(wav_path, word_timestamps=True)
    except Exception as e:
        print("word_timestamps unavailable, falling back:", e)
        with _GPU_INFERENCE_LOCK:
            return asr.transcribe(wav_path)


def _words_from_whisper(result):
    out = []
    for seg in result.get("segments") or []:
        for w in seg.get("words") or []:
            tok = (w.get("word") or "").strip()
            if tok:
                out.append((tok, float(w["start"]), float(w["end"])))
    return out


def _delivery_stats(wav_path, result):
    """Prosody. A fast talker who rarely pauses writes long run-on sentences;
    someone with big pitch swings and frequent short pauses writes in punchy
    fragments. These numbers are what turn a transcript into a style."""
    import librosa
    stats = {}

    words = _words_from_whisper(result)
    if words:
        span = max(words[-1][2] - words[0][1], 1e-6)
        stats["words_per_minute"] = round(len(words) / span * 60, 1)

        gaps = [words[i + 1][1] - words[i][2] for i in range(len(words) - 1)]
        gaps = [g for g in gaps if g > 0]
        pauses = [g for g in gaps if g >= 0.25]
        stats["pauses_per_100_words"] = round(len(pauses) / len(words) * 100, 1)
        stats["mean_pause_sec"] = round(float(np.mean(pauses)), 2) if pauses else 0.0
        stats["longest_pause_sec"] = round(max(pauses), 2) if pauses else 0.0

        runs, cur = [], 1                      # words between breaths
        for g in gaps:
            if g >= 0.30:
                runs.append(cur)
                cur = 1
            else:
                cur += 1
        runs.append(cur)
        stats["median_words_per_burst"] = int(np.median(runs))

        low = [w[0].lower().strip(".,!?;:") for w in words]
        stats["filler_rate_pct"] = round(
            sum(1 for w in low if w in FILLERS) / len(low) * 100, 1)

    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    try:
        # pyin is the slow step (tens of seconds on 30s of audio) — it's why
        # this whole pass runs in a background thread.
        f0, _, _ = librosa.pyin(y, fmin=65, fmax=400, sr=sr)
        voiced = f0[~np.isnan(f0)]
        if voiced.size:
            semis = 12 * np.log2(voiced / np.median(voiced))
            stats["pitch_median_hz"] = round(float(np.median(voiced)), 1)
            stats["pitch_range_semitones"] = round(
                float(np.percentile(semis, 95) - np.percentile(semis, 5)), 1)
    except Exception:
        pass

    rms = librosa.feature.rms(y=y)[0]
    if rms.size:
        stats["loudness_variation"] = round(
            float(np.std(rms) / (np.mean(rms) + 1e-9)), 2)
    return stats


def _repeated_ngrams(words, n_min=3, n_max=5, top=8):
    from collections import Counter
    c = Counter()
    for n in range(n_min, n_max + 1):
        for i in range(len(words) - n + 1):
            c[" ".join(words[i:i + n])] += 1
    hits = sorted(((p, k) for p, k in c.items() if k >= 2),
                  key=lambda x: (-x[1], -len(x[0])))
    return [{"phrase": p, "times": k} for p, k in hits[:top]]


def _text_stats(text):
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    words = re.findall(r"[a-z']+", text.lower())
    st = {}

    if sents:
        lens = [len(re.findall(r"[a-z']+", s.lower())) for s in sents]
        st["mean_sentence_words"] = round(float(np.mean(lens)), 1)
        st["sentence_length_sd"] = round(float(np.std(lens)), 1)
        st["question_rate_pct"] = round(
            sum(1 for s in sents if s.endswith('?')) / len(sents) * 100, 1)

    if words:
        st["vocabulary_ratio"] = round(len(set(words)) / len(words), 2)
        st["contractions_per_100_words"] = round(
            len(CONTRACTIONS.findall(text)) / len(words) * 100, 1)
        st["first_person_pct"] = round(
            sum(1 for w in words if w in ("i", "me", "my", "we", "our")) / len(words) * 100, 1)
        st["second_person_pct"] = round(
            sum(1 for w in words if w in ("you", "your")) / len(words) * 100, 1)

    low = " " + " ".join(words) + " "
    st["discourse_markers"] = {d: low.count(" " + d + " ")
                               for d in DISCOURSE if low.count(" " + d + " ") > 0}
    st["repeated_phrases"] = _repeated_ngrams(words)
    return st


# Structured-output schema. No minItems/maxItems/minLength — the API rejects
# those; counts are stated in the prompt instead.
PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "traits": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "trait": {"type": "string"},
                "shows_up_as": {"type": "string"},
                "evidence": {"type": "string"},
            },
            "required": ["trait", "shows_up_as", "evidence"],
            "additionalProperties": False}},
        "rhythm": {"type": "string"},
        "reaches_for": {"type": "array", "items": {"type": "string"}},
        "avoids": {"type": "array", "items": {"type": "string"}},
        "tics": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "phrase": {"type": "string"},
                "used_when": {"type": "string"},
                "frequency": {"type": "string",
                              "enum": ["often", "sometimes", "rarely"]},
            },
            "required": ["phrase", "used_when", "frequency"],
            "additionalProperties": False}},
        "situations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "situation": {"type": "string"},
                "approach": {"type": "string"},
            },
            "required": ["situation", "approach"],
            "additionalProperties": False}},
        "examples": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "situation": {"type": "string"},
                "neutral": {"type": "string"},
                "in_voice": {"type": "string"},
                "source": {"type": "string",
                           "enum": ["from recording", "extrapolated"]},
            },
            "required": ["situation", "neutral", "in_voice", "source"],
            "additionalProperties": False}},
    },
    "required": ["summary", "traits", "rhythm", "reaches_for", "avoids",
                 "tics", "situations", "examples"],
    "additionalProperties": False,
}


EXTRACT_SYSTEM = """You build a style guide for one person, from a recording of \
them speaking, so that later text can be rewritten to sound like them reading it \
aloud.

You are given measured delivery statistics and a verbatim transcript. Ground \
every claim in one or the other. Do not infer demographics, background, mood, or \
anything about them as a person beyond how they talk — you are describing a \
speaking style, not profiling a human being.

Read the numbers as style, not trivia. A high words-per-minute with few pauses \
means long unbroken sentences and comma splices. A short median burst with wide \
pitch range means short punchy sentences and fragments. High contraction and \
second-person rates mean they talk to the reader, not at them.

For `examples`, prefer real ones. Find sentences in the transcript that are \
characteristic of how this person talks. For each, write the flat, neutral, \
encyclopedic version of that same content — what a generic narrator would have \
said — and put that in `neutral`, with their actual words in `in_voice`, and \
"from recording" as the source. A real pair teaches the style far better than an \
invented one. Then add two or three "extrapolated" examples, but only to cover \
reading situations the recording does not show: stating a number or statistic, \
moving from one topic to the next, and flagging something as important. Aim for \
six to eight examples total.

Give four to six traits. Keep `evidence` to a short verbatim quote."""


def _extract_profile(vid):
    """Runs in a background thread. Clone returns long before this finishes."""
    generation = _PROFILE_REVISIONS.get(vid, 0)

    def is_current():
        return (vid in VOICES and
                _PROFILE_REVISIONS.get(vid, 0) == generation)

    v = VOICES.get(vid)
    if not v or not is_current():
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        if not is_current():
            return
        v["profile_status"] = "skipped: no ANTHROPIC_API_KEY"
        v["updated_at"] = _now_iso()
        _persist(vid)
        return

    if not is_current():
        return
    v["profile_status"] = "working"
    v["updated_at"] = _now_iso()
    _persist(vid)
    try:
        # Word timings aren't persisted (they're bulky and derivable), so a
        # rebuild after a restart has to re-transcribe — otherwise every pacing
        # statistic silently comes back empty.
        asr_result = v.get("_asr_result")
        if not asr_result:
            asr_result = _transcribe(v["ref_path"])
        delivery = _delivery_stats(v["ref_path"], asr_result)
        lexical = _text_stats(v["ref_text"])

        hint = ""
        if v.get("tags"):
            hint += "\nThe user tagged this voice: " + ", ".join(v["tags"])
        if v.get("prompt"):
            hint += "\nThe user described it as: " + v["prompt"]
        if v.get("intents"):
            hint += "\nWhat the recordings were meant to be about: " + \
                    "; ".join(v["intents"])

        from anthropic import Anthropic
        msg = Anthropic().messages.create(
            model="claude-opus-5",
            max_tokens=16000,
            output_config={"effort": "high",
                           "format": {"type": "json_schema",
                                      "schema": PROFILE_SCHEMA}},
            system=EXTRACT_SYSTEM,
            messages=[{"role": "user", "content":
                       f"SPEAKER: {v['name']}{hint}\n\n"
                       f"DELIVERY (measured from the audio):\n"
                       f"{json.dumps(delivery, indent=2)}\n\n"
                       f"LANGUAGE (measured from the transcript):\n"
                       f"{json.dumps(lexical, indent=2)}\n\n"
                       f"TRANSCRIPT:\n{v['ref_text'][:12000]}"}],
        )
        if msg.stop_reason == "refusal":
            raise RuntimeError("profile extraction declined")

        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        if not text:
            raise RuntimeError(f"empty response (stop_reason={msg.stop_reason})")
        if not is_current():
            return
        v["profile"] = json.loads(text)
        v["measured"] = {"delivery": delivery, "language": lexical}
        v["profile_status"] = "ready"
        v["updated_at"] = _now_iso()
    except Exception as e:
        if is_current():
            v["profile_status"] = "failed: " + str(e)[:200]
            v["updated_at"] = _now_iso()
        print("profile extraction failed for", vid, "-", e)
    finally:
        if is_current():
            v.pop("_asr_result", None)
            _persist(vid)


def _schedule_profile(vid):
    """Start a profile job and make any older in-flight result obsolete."""
    _PROFILE_REVISIONS[vid] = _PROFILE_REVISIONS.get(vid, 0) + 1
    threading.Thread(target=_extract_profile, args=(vid,), daemon=True).start()


def _render_profile(v) -> str:
    """The style card, as it goes into the rewrite system prompt."""
    p = v.get("profile")
    if not p:
        bits = [f"SPEAKER: {v['name']}"]
        if v.get("tags"):
            bits.append("Described as: " + ", ".join(v["tags"]))
        if v.get("prompt"):
            bits.append("How they should sound: " + v["prompt"])
        if v.get("ref_text"):
            bits.append("Transcript of them speaking:\n" + v["ref_text"][:4000])
        return "\n\n".join(bits)

    L = [f"SPEAKER: {v['name']}", "", p["summary"], "", "TRAITS"]
    for t in p["traits"]:
        L.append(f'- {t["trait"]}: {t["shows_up_as"]}  (heard as: "{t["evidence"]}")')

    L += ["", "RHYTHM: " + p["rhythm"]]
    if p.get("reaches_for"):
        L.append("REACHES FOR: " + ", ".join(p["reaches_for"]))
    if p.get("avoids"):
        L.append("AVOIDS: " + ", ".join(p["avoids"]))

    if p.get("tics"):
        L += ["", "VERBAL HABITS (reproduce at the stated frequency, no more)"]
        for t in p["tics"]:
            L.append(f'- "{t["phrase"]}" — {t["used_when"]} ({t["frequency"]})')

    if p.get("situations"):
        L += ["", "BY SITUATION"]
        for s in p["situations"]:
            L.append(f'- {s["situation"]}: {s["approach"]}')

    if p.get("examples"):
        L += ["", "WORKED EXAMPLES — flat prose on the left, how they say it on the right"]
        for e in p["examples"]:
            mark = "" if e["source"] == "from recording" else "  (extrapolated)"
            L += ["", f'[{e["situation"]}]{mark}',
                  f'  flat: {e["neutral"]}',
                  f'  them: {e["in_voice"]}']

    if v.get("prompt"):
        L += ["", "THE USER ALSO ASKED FOR: " + v["prompt"]]
    return "\n".join(L)


def _voice_clone_prompt(tts, voice_id: str, voice: dict):
    """Create and cache Qwen's reusable conditioning prompt for one voice."""
    create_prompt = getattr(tts, "create_voice_clone_prompt", None)
    if not callable(create_prompt):
        return None

    ref_path = voice["ref_path"]
    try:
        ref_mtime = os.path.getmtime(ref_path)
    except OSError:
        ref_mtime = None
    # Profile metadata changes must not invalidate the prompt; only the actual
    # reference audio or transcript should force Qwen to rebuild it.
    cache_key = (voice.get("ref_text", ""), ref_mtime)

    with _VOICE_PROMPT_LOCK:
        cache = _M.setdefault("voice_clone_prompts", {})
        cached = cache.get(voice_id)
        if cached and cached["key"] == cache_key:
            return cached["prompt"]
        prompt = create_prompt(
            ref_audio=ref_path,
            ref_text=voice.get("ref_text", "Reference audio."),
            x_vector_only_mode=False,
        )
        cache[voice_id] = {"key": cache_key, "prompt": prompt}
        return prompt


def _generate_wav_bytes(audio, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), sample_rate, format="WAV")
    return buf.getvalue()


def _generate_voice_clone(tts, voice_id: str, voice: dict, text):
    prompt = _voice_clone_prompt(tts, voice_id, voice)
    if prompt is not None:
        return tts.generate_voice_clone(text=text, voice_clone_prompt=prompt)
    # Compatibility fallback for an older qwen-tts package without the prompt
    # helper. New deployments use the cached-prompt path above.
    return tts.generate_voice_clone(
        text=text,
        ref_audio=voice["ref_path"],
        ref_text=voice.get("ref_text", "Reference audio."),
    )


# --- persistence: a voice outlives the process ------------------------------

def _persist(vid):
    v = VOICES.get(vid)
    if not v:
        return
    owner_id = v.get("owner_id")
    if not owner_id:
        print("could not persist", vid, "- voice has no owner_id")
        return
    try:
        safe = {k: val for k, val in v.items() if not k.startswith("_")}
        with open(os.path.join(_voice_dir_for_owner(owner_id), vid + ".json"),
                  "w", encoding="utf-8") as f:
            json.dump(safe, f, indent=2)
    except Exception as e:
        print("could not persist", vid, "-", e)


def _restore():
    # New layout: users/<user_id>/voices/<voice_id>.json
    for user_id in os.listdir(USER_ROOT):
        voice_dir = os.path.join(USER_ROOT, user_id, "voices")
        if not os.path.isdir(voice_dir):
            continue
        for fn in os.listdir(voice_dir):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(voice_dir, fn), encoding="utf-8") as f:
                    v = json.load(f)
                v.setdefault("owner_id", user_id)
                if os.path.exists(v.get("ref_path", "")):
                    VOICES[fn[:-5]] = v
            except Exception:
                pass

    # Keep an unclaimed legacy library invisible until the owner configures
    # SOUNDBITE_ADMIN_USERNAME/PASSWORD and the migration below runs.
    for fn in os.listdir(LEGACY_VOICE_DIR):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(LEGACY_VOICE_DIR, fn), encoding="utf-8") as f:
                v = json.load(f)
            v.setdefault("owner_id", "__legacy__")
            if os.path.exists(v.get("ref_path", "")):
                VOICES[fn[:-5]] = v
        except Exception:
            pass
    if VOICES:
        print(f"restored {len(VOICES)} voice(s) from Soundbite storage")


def _migrate_legacy_voices(owner_id: str):
    """Move the pre-account voice library into the configured owner account."""
    if not os.path.isdir(LEGACY_VOICE_DIR):
        return
    target_dir = _voice_dir_for_owner(owner_id)
    moved = 0
    for fn in list(os.listdir(LEGACY_VOICE_DIR)):
        if not fn.endswith(".json"):
            continue
        source_json = os.path.join(LEGACY_VOICE_DIR, fn)
        vid = fn[:-5]
        try:
            with open(source_json, encoding="utf-8") as f:
                v = json.load(f)
            target_json = os.path.join(target_dir, fn)
            if os.path.exists(target_json):
                continue
            source_wav = v.get("ref_path") or os.path.join(LEGACY_VOICE_DIR, vid + ".wav")
            target_wav = os.path.join(target_dir, vid + ".wav")
            if os.path.isfile(source_wav):
                shutil.move(source_wav, target_wav)
            v["owner_id"] = owner_id
            v["ref_path"] = target_wav
            with open(target_json, "w", encoding="utf-8") as f:
                json.dump(v, f, indent=2)
            os.remove(source_json)
            moved += 1
        except Exception as e:
            print("legacy voice migration failed for", fn, "-", e)
    if moved:
        print(f"migrated {moved} legacy voice(s) into owner account {owner_id}")


# ------------------------------------------------------------------ 5. app --

VOICES = {}


def _bootstrap_admin():
    username = os.environ.get("SOUNDBITE_ADMIN_USERNAME", "").strip()
    password = os.environ.get("SOUNDBITE_ADMIN_PASSWORD", "")
    if not username or not password:
        return
    row = _get_user_by_username(username)
    if row is None:
        row = _create_user(username, password, is_admin=True)
        print("created configured Soundbite admin account:", row["username"])
    elif not row["is_admin"]:
        with _db_connect() as conn:
            conn.execute("UPDATE users SET is_admin = 1 WHERE id = ?", (row["id"],))
    _migrate_legacy_voices(row["id"])

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models before accepting traffic so the first user does not pay the
    # download/initialization delay. Run one worker per GPU process.
    _need_tts()
    _need_asr()
    # A process may have stopped while a profile was queued or running. Resume
    # those jobs only after GPU models have finished loading.
    for voice_id, voice in list(VOICES.items()):
        if voice.get("profile_status") in ("queued", "working"):
            _schedule_profile(voice_id)
    yield


app = FastAPI(title="soundbite", lifespan=lifespan)
allowed_origins = [
    origin.strip() for origin in os.environ.get("SOUNDBITE_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins, allow_credentials=False,
        allow_methods=["*"], allow_headers=["*"],
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(ROOT_DIR, "index.html"))


@app.get("/extension/download", include_in_schema=False)
def download_extension(current_user: dict = Depends(require_user)):
    """Download the version of the browser extension shipped with this app."""
    extension_root = os.path.join(ROOT_DIR, "extension")
    if not os.path.isdir(extension_root):
        raise HTTPException(404, "The browser extension is not available yet.")

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for folder, directories, filenames in os.walk(extension_root):
            directories[:] = [name for name in directories if name != "__pycache__"]
            for filename in filenames:
                full_path = os.path.join(folder, filename)
                archive_name = os.path.relpath(full_path, extension_root)
                bundle.write(full_path, archive_name)

    return Response(
        content=archive.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition":
                'attachment; filename="soundbite-reader-extension.zip"'
        },
    )


@app.post("/api/auth/signup")
def signup(request: Request, response: Response,
           username: str = Form(...), password: str = Form(...)):
    username = _normal_username(username)
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", username):
        raise HTTPException(
            400, "Username must be 3–32 characters: letters, numbers, ., _, or -.")
    if len(password or "") < 10:
        raise HTTPException(400, "Password must be at least 10 characters.")
    if _get_user_by_username(username):
        raise HTTPException(409, "That username is already taken.")
    first_account = _user_count() == 0
    try:
        user = _create_user(username, password, is_admin=first_account)
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That username is already taken.")
    if first_account:
        # On a private first-run Space, the first account is the owner. This
        # lets the app claim the pre-account library without requiring the
        # owner to type bootstrap credentials into Space Secrets.
        _migrate_legacy_voices(user["id"])
        _restore()
    _start_session(response, request, user["id"])
    return {"user": _user_payload(user)}


@app.post("/api/auth/login")
def login(request: Request, response: Response,
          username: str = Form(...), password: str = Form(...)):
    user = _get_user_by_username(username)
    if not user or not _verify_password(password or "", user["password_hash"]):
        raise HTTPException(401, "Incorrect username or password.")
    _start_session(response, request, user["id"])
    return {"user": _user_payload(user)}


@app.get("/api/auth/me")
def auth_me(current_user: dict = Depends(require_user)):
    return {"user": current_user}


@app.post("/api/auth/logout")
def logout(response: Response,
           soundbite_session: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE)):
    if soundbite_session:
        token_hash = hashlib.sha256(soundbite_session.encode("utf-8")).hexdigest()
        with _db_connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


def _visible_voice(voice_id: str, current_user: dict):
    voice = VOICES.get(voice_id)
    if not voice:
        raise HTTPException(404, "Unknown voice_id.")
    if not current_user["is_admin"] and voice.get("owner_id") != current_user["id"]:
        raise HTTPException(404, "Unknown voice_id.")
    return voice


def _decode_audio(raw: bytes, filename: str):
    """Decode an uploaded audio file into mono float32 WAV data.

    soundfile/libsndfile does not reliably recognize container formats such as
    M4A/AAC. FFmpeg is installed in the Hugging Face runtime, so normalize every
    upload through it before handing the result to Whisper or Qwen3-TTS.
    """
    suffix = os.path.splitext(filename or "")[1].lower() or ".audio"
    input_path = None
    output_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw)
            input_path = tmp.name

        output_fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(output_fd)
        result = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-y", "-i", input_path, "-vn", "-map", "0:a:0",
                "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
                output_path,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or "unknown FFmpeg decoding error").strip()
            raise ValueError(detail.splitlines()[-1] if detail else "unknown FFmpeg decoding error")

        data, sample_rate = sf.read(output_path, dtype="float32", always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if data.size == 0:
            raise ValueError("decoded audio is empty")
        return data, int(sample_rate)
    except FileNotFoundError as e:
        raise RuntimeError("FFmpeg is not installed on this server.") from e
    finally:
        for path in (input_path, output_path):
            if path and os.path.exists(path):
                os.unlink(path)


@app.post("/api/clone")
async def clone(name: str = Form(...),
                consent: str = Form(...),
                files: List[UploadFile] = File(...),
                intents: str = Form("[]"),
                prompt: str = Form(""),
                tags: str = Form("[]"),
                source: str = Form("learned from recordings"),
                current_user: dict = Depends(require_user)):
    if consent != "true":
        raise HTTPException(403, "Consent required.")
    if not files:
        raise HTTPException(400, "No recording uploaded.")

    _need_asr()          # cloning needs the transcript, not the TTS model

    try:
        intent_list = json.loads(intents) or []
    except Exception:
        intent_list = []
    try:
        tag_list = json.loads(tags) or []
    except Exception:
        tag_list = []

    # Concatenate the uploads into one reference clip, capped at 30s. Cloning
    # quality peaks around 10-20s of clean speech; past that it just costs time.
    REF_SECONDS = 30.0
    segments, target_sr, used = [], None, 0
    for f in files:
        raw = await f.read()
        try:
            data, sr = _decode_audio(raw, f.filename or "reference.wav")
        except Exception as e:
            raise HTTPException(400, f"Could not decode {f.filename or 'uploaded audio'}: {e}")
        if target_sr is None:
            target_sr = sr
        elif sr != target_sr:
            import librosa
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        segments.append(data)
        used += 1
        if sum(len(s) for s in segments) / target_sr >= REF_SECONDS:
            break

    gap = np.zeros(int(0.25 * target_sr), dtype=np.float32)
    ref = np.concatenate(
        [x for s in segments for x in (s.astype(np.float32), gap)][:-1]
    )[: int(REF_SECONDS * target_sr)]

    if ref.size < target_sr * 0.5:
        raise HTTPException(400, "Recording is under half a second of audio — "
                                 "too short to clone from.")

    vid = "qv_" + uuid.uuid4().hex[:8]
    ref_path = os.path.join(_voice_dir_for_owner(current_user["id"]), vid + ".wav")
    sf.write(ref_path, ref, target_sr)

    # Whisper transcript doubles as the TTS reference text AND as the raw
    # material for the style profile. word_timestamps is what makes the pause
    # and pacing measurements possible — but it's the fragile option, so a
    # failure there falls back to a plain transcribe rather than costing us the
    # transcript altogether (clone quality depends on ref_text).
    asr_result, ref_text = {}, ""
    try:
        asr_result = await asyncio.to_thread(_transcribe, ref_path)
        ref_text = (asr_result.get("text") or "").strip()
    except Exception as e:
        print("transcription failed:", e)
    if not ref_text:
        ref_text = "Reference audio."

    VOICES[vid] = {
        "owner_id": current_user["id"],
        "name": name,
        "ref_path": ref_path,
        "ref_text": ref_text,
        "intents": [i for i in intent_list if i and i.strip()],
        "prompt": prompt.strip(),
        "tags": tag_list,
        "source": source,
        "files_used": used,
        "model": VOICE_MODEL,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "profile": None,
        "profile_status": "queued",
        "_asr_result": asr_result,
    }
    _persist(vid)

    # Profiling takes a while (pyin plus a high-effort model call) and nothing
    # needs it until the user hits play, so it runs behind the response.
    _schedule_profile(vid)

    return {"voice_id": vid, "files_used": used, "files_received": len(files),
            "profile_status": "queued"}


@app.post("/api/voices/{voice_id}/append")
async def append_voice_recordings(voice_id: str, files: List[UploadFile] = File(...),
                                 current_user: dict = Depends(require_user)):
    voice = _visible_voice(voice_id, current_user)
    ref_path = voice.get("ref_path", "")
    if not os.path.isfile(ref_path):
        raise HTTPException(410, "Reference audio is gone.")
    if not files:
        raise HTTPException(400, "No recording uploaded.")

    import librosa
    try:
        current, target_sr = librosa.load(ref_path, sr=None, mono=True)
    except Exception as e:
        raise HTTPException(500, f"Could not read the saved reference audio: {e}")

    max_samples = int(30.0 * target_sr)
    remaining = max_samples - len(current)
    if remaining <= 0:
        raise HTTPException(400, "This voice already has the maximum 30 seconds of reference audio.")

    pieces = [current.astype(np.float32)]
    used = 0
    for f in files:
        if remaining <= 0:
            break
        raw = await f.read()
        try:
            data, sr = _decode_audio(raw, f.filename or "reference.wav")
        except Exception as e:
            raise HTTPException(400, f"Could not decode {f.filename or 'uploaded audio'}: {e}")
        if sr != target_sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        data = np.asarray(data, dtype=np.float32)
        if not data.size:
            continue

        gap = np.zeros(min(int(0.25 * target_sr), remaining), dtype=np.float32)
        if gap.size:
            pieces.append(gap)
            remaining -= gap.size
        if remaining <= 0:
            break
        data = data[:remaining]
        if data.size:
            pieces.append(data)
            remaining -= data.size
            used += 1

    if not used:
        raise HTTPException(400, "No audio could be added; the saved reference may already be at its 30-second limit.")

    combined = np.concatenate(pieces)[:max_samples]
    owner_voice_dir = _voice_dir_for_owner(voice["owner_id"])
    fd, temp_path = tempfile.mkstemp(prefix=voice_id + ".", suffix=".wav",
                                     dir=owner_voice_dir)
    os.close(fd)
    try:
        # Do not replace a reference while a TTS request is reading it. The
        # same-directory rename makes readers see either complete WAV file.
        with _GPU_INFERENCE_LOCK:
            sf.write(temp_path, combined, target_sr)
            os.replace(temp_path, ref_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    asr_result, ref_text = {}, voice.get("ref_text", "Reference audio.")
    try:
        asr_result = await asyncio.to_thread(_transcribe, ref_path)
        ref_text = (asr_result.get("text") or "").strip() or ref_text
    except Exception as e:
        print("transcription after append failed:", e)

    voice["ref_text"] = ref_text
    voice["files_used"] = int(voice.get("files_used", 1)) + used
    voice["profile"] = None
    voice["measured"] = None
    voice["profile_status"] = "queued"
    voice["updated_at"] = _now_iso()
    voice["_asr_result"] = asr_result
    _persist(voice_id)
    _schedule_profile(voice_id)
    return {"ok": True, "files_added": used, "files_used": voice["files_used"],
            "reference_size": os.path.getsize(ref_path)}


@app.post("/api/ocr")
async def ocr(files: List[UploadFile] = File(...),
              current_user: dict = Depends(require_user)):
    if not files:
        raise HTTPException(400, "No image uploaded.")
    prepared = []
    for f in files:
        raw = await f.read()
        try:
            img = Image.open(io.BytesIO(raw))
        except Exception as e:
            raise HTTPException(400, f"Unreadable image {f.filename}: {e}")
        img = ImageOps.exif_transpose(img).convert("RGB")   # phone photos rotate
        if max(img.size) < 1000:                            # small crops lose type
            s = 1000 / max(img.size)
            img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
        prepared.append((f.filename or "image", img))

    if not MISTRAL_API_KEY:
        raise HTTPException(
            503,
            "Image OCR is not configured. Add MISTRAL_API_KEY as a Hugging Face Space Secret."
        )

    try:
        # Mistral processes one image per request, so parallelize a small
        # upload batch rather than making the user wait serially.
        results = await asyncio.gather(*(
            asyncio.to_thread(_mistral_ocr_image, img)
            for _, img in prepared
        ))
    except Exception as e:
        raise HTTPException(502, f"Mistral OCR failed: {e}")
    out = [str(text or "").strip() for text in results]
    n_lines = sum(text.count("\n") + (1 if text else 0) for text in out)
    return {"text": "\n\n".join(t for t in out if t), "texts": out, "lines": n_lines,
            "provider": "mistral"}


@app.post("/api/chunks")
async def chunks(text: str = Form(...),
                 current_user: dict = Depends(require_user)):
    # Normalize formulas and OCR notation at the final boundary before Qwen
    # sees the text. The textarea can still show the user's original wording.
    speech_text = _normalize_math_for_speech(text)
    out = _split_chunks(speech_text)
    if not out and speech_text.strip():
        out = [speech_text.strip()[:320]]      # never hand the player an empty queue
    return {"chunks": out}


# --- adlib: rewrite the text in the speaker's style before it gets read ------

REWRITE_SYSTEM = """You rewrite text so it sounds like one specific person \
reading it aloud in their own words.

You will be given samples of how that person actually speaks. Match their \
rhythm, sentence length, vocabulary, and habits of phrasing.

Hard rules:
- Preserve every fact, name, number, and claim. Add nothing that was not in \
the original. Remove nothing substantive.
- Output ONLY the rewritten text. No preamble, no notes, no quotes around it.
- The output is fed straight to a speech synthesizer, so write plain spoken \
prose: no markdown, no headings, no bullet characters, no emoji, no \
parentheticals, no stage directions.
- Keep the length within roughly 20% of the original."""

MAX_REWRITE_CHARS = 40_000
BATCH_CHARS = 6_000


def _batch(text: str, limit: int = BATCH_CHARS) -> List[str]:
    out, cur = [], ""
    for para in re.split(r'\n\s*\n', text):
        if cur and len(cur) + len(para) + 2 > limit:
            out.append(cur)
            cur = para
        else:
            cur = (cur + "\n\n" + para) if cur else para
    if cur:
        out.append(cur)
    return out


@app.post("/api/rewrite")
async def rewrite(text: str = Form(...), voice_id: str = Form(...),
                  current_user: dict = Depends(require_user)):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "ANTHROPIC_API_KEY not set — adlib is disabled.")
    v = _visible_voice(voice_id, current_user)
    text = (text or "").strip()
    if not text:
        raise HTTPException(400, "Empty text.")

    truncated = len(text) > MAX_REWRITE_CHARS
    if truncated:
        text = text[:MAX_REWRITE_CHARS]

    # If the profile is still extracting, wait briefly — a rewrite without the
    # style card is markedly worse. But the page shows no progress during this,
    # so a long stall just reads as a hang: give up after 45s and use the
    # raw-transcript fallback. The profile will be ready for the next play.
    import asyncio
    waited = 0
    while v.get("profile_status") in ("queued", "working") and waited < 45:
        await asyncio.sleep(1)
        waited += 1

    from anthropic import AsyncAnthropic
    client = AsyncAnthropic()

    # The style card is identical across every batch of one document, so it is
    # a cacheable prefix; only the chunk in the user turn varies.
    system = [
        {"type": "text", "text": REWRITE_SYSTEM},
        {"type": "text", "text": _render_profile(v),
         "cache_control": {"type": "ephemeral"}},
    ]

    pieces = []
    for part in _batch(text):
        # Thinking stays on at low effort. Disabling it on Opus 5 can leak
        # <thinking> tags into the visible response — which the TTS would
        # then read aloud. Low effort is fast and has no such failure mode.
        async with client.messages.stream(
            model="claude-opus-5",
            max_tokens=16000,
            output_config={"effort": "low"},
            system=system,
            messages=[{"role": "user", "content":
                       "Rewrite the following in that person's voice:\n\n" + part}],
        ) as stream:
            msg = await stream.get_final_message()

        if msg.stop_reason == "refusal":
            raise HTTPException(422, "Rewrite declined for this content.")
        pieces.append("".join(b.text for b in msg.content if b.type == "text").strip())

    return {"text": "\n\n".join(p for p in pieces if p),
            "truncated": truncated,
            "profile_used": v.get("profile_status") == "ready"}


@app.get("/api/profile/{voice_id}")
def get_profile(voice_id: str, current_user: dict = Depends(require_user)):
    v = _visible_voice(voice_id, current_user)
    return {"status": v.get("profile_status", "none"),
            "profile": v.get("profile"),
            "measured": v.get("measured"),
            "rendered": _render_profile(v)}


@app.post("/api/profile/{voice_id}")
async def put_profile(voice_id: str, profile: str = Form(...),
                      current_user: dict = Depends(require_user)):
    """Overwrite an extracted profile with a hand-edited one."""
    v = _visible_voice(voice_id, current_user)
    try:
        v["profile"] = json.loads(profile)
    except Exception as e:
        raise HTTPException(400, f"Not valid JSON: {e}")
    v["profile_status"] = "ready"
    _persist(voice_id)
    return {"ok": True}


@app.post("/api/profile/{voice_id}/rebuild")
def rebuild_profile(voice_id: str, current_user: dict = Depends(require_user)):
    _visible_voice(voice_id, current_user)
    _schedule_profile(voice_id)
    return {"ok": True, "status": "queued"}


@app.post("/api/synthesize")
async def synthesize(chunk: str = Form(...), voice_id: str = Form(...),
                     current_user: dict = Depends(require_user)):
    v = _visible_voice(voice_id, current_user)
    if not chunk.strip():
        raise HTTPException(400, "Empty chunk.")
    if not os.path.exists(v["ref_path"]):
        raise HTTPException(410, "Reference audio is gone — re-create this voice.")

    tts = _need_tts()
    def _generate():
        with _GPU_INFERENCE_LOCK:
            return _generate_voice_clone(tts, voice_id, v, chunk)

    wavs, out_sr = await asyncio.to_thread(_generate)
    audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    return Response(content=_generate_wav_bytes(audio, out_sr), media_type="audio/wav")


@app.post("/api/synthesize-batch")
async def synthesize_batch(chunks_json: str = Form(...), voice_id: str = Form(...),
                           current_user: dict = Depends(require_user)):
    """Generate up to four chunks in one Qwen batch for lower request overhead."""
    v = _visible_voice(voice_id, current_user)
    if not os.path.exists(v["ref_path"]):
        raise HTTPException(410, "Reference audio is gone — re-create this voice.")
    try:
        requested = json.loads(chunks_json)
    except Exception as e:
        raise HTTPException(400, f"Invalid chunks JSON: {e}")
    if not isinstance(requested, list):
        raise HTTPException(400, "chunks_json must be a JSON array.")
    chunks = [str(chunk).strip() for chunk in requested if str(chunk).strip()]
    if not chunks:
        raise HTTPException(400, "No non-empty chunks supplied.")
    if len(chunks) > 4:
        raise HTTPException(400, "A batch may contain at most four chunks.")

    tts = _need_tts()
    def _generate():
        with _GPU_INFERENCE_LOCK:
            return _generate_voice_clone(tts, voice_id, v, chunks)

    wavs, out_sr = await asyncio.to_thread(_generate)
    if not isinstance(wavs, (list, tuple)):
        wavs = [wavs]
    encoded = [
        base64.b64encode(_generate_wav_bytes(audio, out_sr)).decode("ascii")
        for audio in wavs
    ]
    return {"audios": encoded, "sample_rate": out_sr}


@app.get("/health")
def health(current_user: dict = Depends(require_user)):
    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    visible_count = sum(
        1 for voice in VOICES.values()
        if current_user["is_admin"] or voice.get("owner_id") == current_user["id"]
    )
    return {
        "ok": True,
        "gpu": gpu_name,
        "voices": visible_count,
        "loaded": {"tts": "tts" in _M, "asr": "asr" in _M,
                   "ocr": bool(MISTRAL_API_KEY) or "ocr" in _M},
        "ocr_provider": "mistral" if MISTRAL_API_KEY else None,
        "adlib": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "data_dir": BASE_DIR,
    }


@app.get("/api/voices")
def list_voices(current_user: dict = Depends(require_user)):
    """Return saved voice metadata so the browser can restore after reloads."""
    result = []
    for voice_id, voice in VOICES.items():
        if not current_user["is_admin"] and voice.get("owner_id") != current_user["id"]:
            continue
        ref_path = voice.get("ref_path")
        if not ref_path or not os.path.isfile(ref_path):
            continue
        result.append({
            "voice_id": voice_id,
            "name": voice.get("name", "Untitled voice"),
            "source": voice.get("source", ""),
            "prompt": voice.get("prompt", ""),
            "tags": voice.get("tags", []),
            "files_used": int(voice.get("files_used", 1)),
            "reference_size": os.path.getsize(ref_path),
            "profile_status": voice.get("profile_status", "none"),
            "model": voice.get("model", VOICE_MODEL),
            "created_at": voice.get("created_at", ""),
            "updated_at": voice.get("updated_at", ""),
            "has_profile": bool(voice.get("profile")),
        })
    result.sort(key=lambda item: item["voice_id"])
    return {"voices": result}


@app.patch("/api/voices/{voice_id}")
async def update_saved_voice(voice_id: str,
                             name: str = Form(None),
                             prompt: str = Form(None),
                             tags: str = Form(None),
                             source: str = Form(None),
                             current_user: dict = Depends(require_user)):
    """Update library metadata without replacing the stored voice reference."""
    voice = _visible_voice(voice_id, current_user)

    if name is not None:
        name = name.strip()
        if not name:
            raise HTTPException(400, "Voice name cannot be empty.")
        voice["name"] = name[:120]
    if prompt is not None:
        voice["prompt"] = prompt.strip()[:4000]
    if tags is not None:
        try:
            parsed = json.loads(tags)
            if not isinstance(parsed, list):
                raise ValueError("tags must be a JSON array")
            voice["tags"] = [str(tag).strip()[:40] for tag in parsed if str(tag).strip()][:12]
        except Exception as e:
            raise HTTPException(400, f"Invalid tags: {e}")
    if source is not None:
        voice["source"] = source.strip()[:120]

    voice["updated_at"] = _now_iso()
    _persist(voice_id)
    return {"ok": True, "voice_id": voice_id, "name": voice.get("name"),
            "prompt": voice.get("prompt", ""), "tags": voice.get("tags", [])}


@app.get("/api/voices/{voice_id}/reference")
def get_voice_reference(voice_id: str, current_user: dict = Depends(require_user)):
    voice = _visible_voice(voice_id, current_user)
    ref_path = voice.get("ref_path", "")
    if not os.path.isfile(ref_path):
        raise HTTPException(410, "Reference audio is gone.")
    return FileResponse(ref_path, media_type="audio/wav")


@app.delete("/api/voices/{voice_id}")
def delete_saved_voice(voice_id: str, current_user: dict = Depends(require_user)):
    voice = _visible_voice(voice_id, current_user)

    ref_path = os.path.abspath(voice.get("ref_path", ""))
    voice_dir = os.path.abspath(_voice_dir_for_owner(voice["owner_id"]))
    if os.path.dirname(ref_path) != voice_dir:
        raise HTTPException(500, "Voice data path is outside the voice storage directory.")

    VOICES.pop(voice_id, None)
    _PROFILE_REVISIONS.pop(voice_id, None)
    with _GPU_INFERENCE_LOCK:
        for path in (ref_path, os.path.join(voice_dir, voice_id + ".json")):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    return {"ok": True}


_bootstrap_admin()
_restore()


# Run directly for local development. Production hosts should use their
# standard process manager and provide PORT; keep a single worker per GPU.
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=PORT, workers=1)











