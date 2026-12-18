import os
import re
from urllib.parse import quote
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

for env_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    val = os.environ.get(env_key, "")
    try:
        val.encode("latin-1")
    except UnicodeEncodeError:
        os.environ.pop(env_key, None)

app = FastAPI(title="Smart Voice & Text Studio API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


SUPPORTED_LANGS = {"ar", "fr", "en"}


class TTSRequest(BaseModel):
    text: str
    lang: str = "ar"


def normalize_lang(lang: str) -> str:
    """Accept "ar", "fr", "en" (case-insensitive, region like "fr-FR" allowed)."""
    base = (lang or "ar").strip().lower().replace("_", "-").split("-")[0] or "ar"
    if base not in SUPPORTED_LANGS:
        raise HTTPException(
            status_code=400,
            detail=f"اللغة غير مدعومة: {lang}. اللغات المتاحة: ar, fr, en.",
        )
    return base


def split_text_chunks(text: str, max_len: int = 180) -> list[str]:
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


def fetch_chunk_mp3(chunk: str, lang: str) -> bytes:
    encoded_q = quote(chunk, safe="")
    url = (
        "https://translate.google.com/translate_tts"
        f"?ie=UTF-8&q={encoded_q}&tl={lang}&client=tw-ob"
    )
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "*/*",
    }
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    if not resp.content:
        raise RuntimeError("لم يتم استلام بيانات صوتية")
    return resp.content


@app.get("/health")
def health_check():
    return {"status": "ok", "engine": "google-tts-stream"}


@app.post("/api/tts")
def generate_speech(payload: TTSRequest):
    clean_text = payload.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="النص فارغ، يرجى كتابة نص أولاً.")
    if len(clean_text) > 5000:
        raise HTTPException(status_code=400, detail="النص طويل جداً (الحد الأقصى 5000 حرف).")

    safe_lang = normalize_lang(payload.lang)
    chunks = split_text_chunks(clean_text, max_len=180)
    audio_parts = bytearray()

    try:
        for chunk in chunks:
            if chunk.strip():
                audio_parts.extend(fetch_chunk_mp3(chunk.strip(), safe_lang))
        if not audio_parts:
            raise HTTPException(status_code=502, detail="تعذر تكوين المقطع الصوتي.")
        return Response(content=bytes(audio_parts), media_type="audio/mpeg")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"تعذر توليد الصوت: {exc}")