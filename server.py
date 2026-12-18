import os
import re
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import requests
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

for env_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    val = os.environ.get(env_key, "")
    try:
        val.encode("latin-1")
    except UnicodeEncodeError:
        os.environ.pop(env_key, None)

logger = logging.getLogger("voice-studio")
logging.basicConfig(level=logging.INFO)

MAX_TEXT_LEN = 5000
CHUNK_LEN = 180
CHUNK_TIMEOUT_S = 15
CHUNK_RETRIES = 2  # extra attempts after the first, for transient failures only
PARALLEL_CHUNKS = 3  # guess: low enough not to trip Google's rate limit
STARTED_AT = time.time()

app = FastAPI(title="Smart Voice & Text Studio API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_session = requests.Session()
_session.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "*/*"})


# Languages served by Google Translate TTS (same set as the gTTS library).
SUPPORTED_LANGS = {
    "ar": "العربية",
    "fr": "Français",
    "en": "English",
    "af": "Afrikaans",
    "sq": "Shqip",
    "de": "Deutsch",
    "am": "አማርኛ",
    "id": "Bahasa Indonesia",
    "uk": "Українська",
    "is": "Íslenska",
    "it": "Italiano",
    "pt": "Português (Brasil)",
    "pt-PT": "Português (Portugal)",
    "bs": "Bosanski",
    "bg": "Български",
    "bn": "বাংলা",
    "pa": "ਪੰਜਾਬੀ",
    "my": "မြန်မာ",
    "pl": "Polski",
    "ta": "தமிழ்",
    "th": "ไทย",
    "tr": "Türkçe",
    "cs": "Čeština",
    "te": "తెలుగు",
    "jw": "Basa Jawa",
    "gl": "Galego",
    "km": "ខ្មែរ",
    "da": "Dansk",
    "ru": "Русский",
    "ro": "Română",
    "zh-CN": "中文 (简体)",
    "zh-TW": "中文 (繁體)",
    "yue": "粵語",
    "si": "සිංහල",
    "sk": "Slovenčina",
    "su": "Basa Sunda",
    "sw": "Kiswahili",
    "sv": "Svenska",
    "sr": "Српски",
    "es": "Español",
    "fr-CA": "Français (Canada)",
    "tl": "Filipino",
    "fi": "Suomi",
    "vi": "Tiếng Việt",
    "ca": "Català",
    "hr": "Hrvatski",
    "ko": "한국어",
    "kn": "ಕನ್ನಡ",
    "la": "Latina",
    "lv": "Latviešu",
    "lt": "Lietuvių",
    "ml": "മലയാളം",
    "ms": "Bahasa Melayu",
    "mr": "मराठी",
    "ne": "नेपाली",
    "no": "Norsk",
    "hi": "हिन्दी",
    "hu": "Magyar",
    "ha": "Hausa",
    "nl": "Nederlands",
    "cy": "Cymraeg",
    "ja": "日本語",
    "el": "Ελληνικά",
    "iw": "עברית",
    "et": "Eesti",
    "eu": "Euskara",
    "gu": "ગુજરાતી",
    "ur": "اردو",
}
_LANG_LOOKUP = {code.lower(): code for code in SUPPORTED_LANGS}
_LANG_ALIASES = {"he": "iw", "jv": "jw", "fil": "tl", "zh": "zh-CN", "zh-hans": "zh-CN", "zh-hant": "zh-TW", "nb": "no"}


class TTSRequest(BaseModel):
    text: str
    lang: str = "ar"


class TTSError(Exception):
    """An error the page can show as-is.

    `detail` stays a plain Arabic string so the current page, which shows
    `errData.detail`, keeps working. `code` and `retryable` let a newer page
    react (retry button, wait message) without parsing text.
    """

    def __init__(self, status: int, code: str, detail: str, retryable: bool = False):
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.retryable = retryable


def _error_body(code: str, detail: str, retryable: bool) -> dict:
    return {"detail": detail, "code": code, "retryable": retryable}


@app.exception_handler(TTSError)
async def tts_error_handler(_: Request, exc: TTSError):
    return JSONResponse(
        status_code=exc.status,
        content=_error_body(exc.code, exc.detail, exc.retryable),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=_error_body(
            "bad_request",
            "الطلب غير صالح: يجب إرسال النص في الحقل text.",
            False,
        ),
    )


def normalize_lang(lang: str) -> str:
    """Map a code such as "fr", "fr-FR", "zh-cn" or "he" to a supported Google TTS code."""
    key = (lang or "ar").strip().lower().replace("_", "-") or "ar"
    base = key.split("-")[0]
    for candidate in (key, base):
        if candidate in _LANG_LOOKUP:
            return _LANG_LOOKUP[candidate]
        if candidate in _LANG_ALIASES:
            return _LANG_ALIASES[candidate]
    raise TTSError(
        400,
        "bad_lang",
        f"اللغة غير مدعومة: {lang}. راجع /api/languages للقائمة الكاملة.",
    )


def split_text_chunks(text: str, max_len: int = CHUNK_LEN) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if len(cleaned) <= max_len:
        return [cleaned]
    chunks: list[str] = []
    current = ""
    parts = re.split(r"(?<=[.!?؟،؛\n])\s+", cleaned)
    for part in parts:
        if len(part) > max_len:
            for word in part.split(" "):
                candidate = f"{current} {word}".strip() if current else word
                if len(candidate) <= max_len:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = word[:max_len]
        else:
            candidate = f"{current} {part}".strip() if current else part
            if len(candidate) <= max_len:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part
    if current:
        chunks.append(current)
    return chunks


def _classify_http_error(status: int) -> TTSError:
    if status == 429:
        return TTSError(
            503,
            "provider_rate_limited",
            "خدمة الصوت مشغولة حالياً بسبب كثرة الطلبات. انتظر دقيقة ثم أعد المحاولة.",
            retryable=True,
        )
    if status in (400, 404):
        return TTSError(
            400,
            "provider_rejected_text",
            "رفضت خدمة الصوت هذا النص أو هذه اللغة. جرّب نصاً أقصر أو لغة أخرى.",
        )
    if status == 403:
        return TTSError(
            502,
            "provider_blocked",
            "خدمة الصوت المجانية رفضت طلب الخادم مؤقتاً. جرّب زر «صوت المتصفح» أو أعد المحاولة لاحقاً.",
            retryable=True,
        )
    return TTSError(
        502,
        "provider_error",
        f"خدمة الصوت أعادت خطأ ({status}). أعد المحاولة بعد قليل.",
        retryable=True,
    )


def fetch_chunk_mp3(chunk: str, lang: str) -> bytes:
    url = (
        "https://translate.google.com/translate_tts"
        f"?ie=UTF-8&q={quote(chunk, safe='')}&tl={lang}&client=tw-ob"
    )
    last_error: TTSError | None = None
    for attempt in range(CHUNK_RETRIES + 1):
        if attempt:
            time.sleep(0.6 * attempt)
        try:
            resp = _session.get(url, timeout=CHUNK_TIMEOUT_S)
        except requests.Timeout:
            last_error = TTSError(
                504,
                "provider_timeout",
                "تأخرت خدمة الصوت في الرد. أعد المحاولة، أو قسّم النص إلى أجزاء أقصر.",
                retryable=True,
            )
            continue
        except requests.RequestException as exc:
            logger.warning("tts network error: %s", exc)
            last_error = TTSError(
                502,
                "provider_unreachable",
                "تعذر على الخادم الوصول إلى خدمة الصوت. أعد المحاولة بعد قليل.",
                retryable=True,
            )
            continue

        if resp.status_code != 200:
            logger.warning("tts provider status %s", resp.status_code)
            last_error = _classify_http_error(resp.status_code)
            if not last_error.retryable:
                raise last_error
            continue

        content_type = resp.headers.get("Content-Type", "")
        if not resp.content or "text/html" in content_type:
            # Google sometimes answers 200 with a captcha page instead of audio.
            last_error = TTSError(
                502,
                "provider_empty_audio",
                "لم تُرجع خدمة الصوت ملفاً صوتياً صالحاً. أعد المحاولة بعد قليل.",
                retryable=True,
            )
            continue
        return resp.content

    assert last_error is not None
    raise last_error


@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    """Cheap endpoint for the page's warm-up ping. Never calls Google."""
    return {
        "status": "ok",
        "engine": "google-tts-stream",
        "uptime_s": int(time.time() - STARTED_AT),
    }


@app.get("/api/languages")
def list_languages():
    return [{"code": code, "name": name} for code, name in SUPPORTED_LANGS.items()]


@app.post("/api/tts")
def generate_speech(payload: TTSRequest):
    clean_text = payload.text.strip()
    if not clean_text:
        raise TTSError(400, "empty_text", "النص فارغ، يرجى كتابة نص أولاً.")
    if len(clean_text) > MAX_TEXT_LEN:
        raise TTSError(
            400,
            "text_too_long",
            f"النص طويل جداً ({len(clean_text)} حرف). الحد الأقصى {MAX_TEXT_LEN} حرف.",
        )

    lang = normalize_lang(payload.lang)

    chunks = [c.strip() for c in split_text_chunks(clean_text) if c.strip()]
    started = time.time()
    try:
        with ThreadPoolExecutor(max_workers=PARALLEL_CHUNKS) as pool:
            parts = list(pool.map(lambda c: fetch_chunk_mp3(c, lang), chunks))
    except TTSError as exc:
        logger.info("tts failed code=%s chunks=%d", exc.code, len(chunks))
        raise
    except Exception:
        logger.exception("unexpected tts failure")
        raise TTSError(
            500,
            "internal_error",
            "حدث خطأ غير متوقع في الخادم أثناء توليد الصوت. أعد المحاولة.",
            retryable=True,
        )

    audio = b"".join(parts)
    if not audio:
        raise TTSError(502, "provider_empty_audio", "تعذر تكوين المقطع الصوتي.", retryable=True)
    logger.info(
        "tts ok chunks=%d chars=%d bytes=%d in %.1fs",
        len(chunks), len(clean_text), len(audio), time.time() - started,
    )
    return Response(content=audio, media_type="audio/mpeg")
