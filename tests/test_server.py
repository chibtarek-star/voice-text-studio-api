from unittest.mock import MagicMock, patch

import requests
from fastapi.testclient import TestClient

import server

client = TestClient(server.app)


def _resp(status=200, content=b"MP3", ctype="audio/mpeg"):
    r = MagicMock()
    r.status_code = status
    r.content = content
    r.headers = {"Content-Type": ctype}
    return r


import pytest


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(server.time, "sleep", lambda *_: None)


def test_health_get_and_head():
    assert client.get("/health").json()["status"] == "ok"
    assert client.head("/health").status_code == 200
    assert client.get("/").status_code == 200


def test_success_joins_chunks_in_order():
    text = ("كلمة " * 100).strip()  # > 180 chars, several chunks
    n = len(server.split_text_chunks(text))
    with patch.object(server._session, "get", side_effect=[_resp(content=bytes([i])) for i in range(n)]):
        r = client.post("/api/tts", json={"text": text, "voice_id": "ignored"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/mpeg"
    assert len(r.content) == n


def test_empty_and_too_long():
    r = client.post("/api/tts", json={"text": "  "})
    assert r.status_code == 400 and r.json()["code"] == "empty_text"
    r = client.post("/api/tts", json={"text": "a" * 5001})
    assert r.status_code == 400 and r.json()["code"] == "text_too_long"


def test_bad_lang_and_bad_body():
    r = client.post("/api/tts", json={"text": "hi", "lang": "x y"})
    assert r.json()["code"] == "bad_lang"
    r = client.post("/api/tts", json={"nope": 1})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_rate_limit_retries_then_explains():
    with patch.object(server._session, "get", return_value=_resp(429)) as g:
        r = client.post("/api/tts", json={"text": "مرحبا"})
    assert g.call_count == server.CHUNK_RETRIES + 1
    body = r.json()
    assert r.status_code == 503 and body["code"] == "provider_rate_limited" and body["retryable"]


def test_transient_error_recovers():
    with patch.object(server._session, "get", side_effect=[requests.Timeout(), _resp()]):
        r = client.post("/api/tts", json={"text": "مرحبا"})
    assert r.status_code == 200


def test_timeout_and_captcha_page():
    with patch.object(server._session, "get", side_effect=requests.Timeout()):
        r = client.post("/api/tts", json={"text": "مرحبا"})
    assert r.status_code == 504 and r.json()["code"] == "provider_timeout"
    with patch.object(server._session, "get", return_value=_resp(ctype="text/html; charset=UTF-8")):
        r = client.post("/api/tts", json={"text": "مرحبا"})
    assert r.json()["code"] == "provider_empty_audio"


def test_rejected_text_not_retried():
    with patch.object(server._session, "get", return_value=_resp(400)) as g:
        r = client.post("/api/tts", json={"text": "مرحبا"})
    assert g.call_count == 1 and r.json()["code"] == "provider_rejected_text"


def test_lang_normalized_and_listed():
    with patch.object(server._session, "get", return_value=_resp()) as g:
        r = client.post("/api/tts", json={"text": "bonjour", "lang": "fr-FR"})
    assert r.status_code == 200 and "tl=fr&" in g.call_args[0][0]
    assert any(l["code"] == "ar" for l in client.get("/api/languages").json())
