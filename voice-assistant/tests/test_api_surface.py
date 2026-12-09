"""Phase 3: public surface, log hygiene, strict audio input, cost and capacity limits.
Shares the app, client and fixtures of test_security.py."""
import base64
import inspect
import threading

import pytest

from test_security import EMAIL, WEBM_B64, _reset, api, auth, bearer, client  # noqa: F401  (sets sys.path)
import observability  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_limits():
    api.daily_turns._hits.clear()
    yield
    api.daily_turns._hits.clear()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


PAD = b"\0" * 28
SAMPLES = {
    "audio/webm": b"\x1a\x45\xdf\xa3" + PAD,
    "audio/ogg": b"OggS" + PAD,
    "audio/mp4": b"\0\0\0\x20ftypisom" + PAD,
    "audio/wav": b"RIFF\x24\0\0\0WAVEfmt " + PAD,
    "audio/mpeg": b"ID3\x04\0\0\0\0\0\0" + PAD,
    "audio/aac": b"\xff\xf1\x50\x80" + PAD,
}


# ── Public surface ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"])
def test_api_docs_are_off_by_default(path):
    assert client.get(path).status_code == 404


def test_api_docs_can_be_enabled_for_development():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    dev = TestClient(FastAPI(**api._docs_urls(True)))
    assert dev.get("/openapi.json").status_code == 200 and dev.get("/docs").status_code == 200
    assert api._docs_urls(False) == {"docs_url": None, "redoc_url": None, "openapi_url": None}


def test_root_reports_only_status_version_and_kb():
    assert set(client.get("/").json()) == {"status", "version", "kb"}


def test_health_endpoints_do_not_need_a_worker_thread():
    assert inspect.iscoroutinefunction(api.healthz) and inspect.iscoroutinefunction(api.health)


# ── Request IDs and log hygiene ─────────────────────────────────────────────
@pytest.mark.parametrize("method,path,kwargs", [
    ("get", "/healthz", {}), ("post", "/tts", {"json": {"text": "హలో"}}), ("get", "/nope", {})])
def test_every_response_has_a_fresh_request_id(method, path, kwargs):
    ids = {getattr(client, method)(path, headers={"X-Request-ID": "attacker-chosen"}, **kwargs).headers["x-request-id"]
           for _ in range(3)}
    assert len(ids) == 3 and "attacker-chosen" not in ids
    assert all(len(i) == 16 and int(i, 16) >= 0 for i in ids)


def test_errors_are_logged_scrubbed_with_the_request_id(monkeypatch, capsys):
    def boom(text):
        raise RuntimeError("upstream said: key=AIzaSyA1234567890abcdefghijklmnopqrstu for someone@corp.com\n"
                           "ERROR in /fake (forged line)")
    monkeypatch.setattr(api, "do_tts", boom)
    r = client.post("/tts", json={"text": "హలో"}, headers=bearer())
    assert r.status_code == 500 and r.json() == {"detail": "Internal server error"}
    out = capsys.readouterr().out
    assert f"request_id={r.headers['x-request-id']}" in out and "RuntimeError" in out
    for leaked in ("AIzaSy", "someone@corp.com", "\nERROR in /fake"):
        assert leaked not in out
    assert 'File "' in out          # stack frames are still there for debugging


def test_stream_failures_are_logged_scrubbed(monkeypatch, capsys):
    def boom(msgs):
        raise RuntimeError("Authorization: Bearer abc.def.ghi rejected")
    monkeypatch.setattr(api, "telugu_llm_stream", boom)
    client.post("/converse_text_stream", json={"text": "ఇంజిన్ ఆయిల్", "history": []}, headers=bearer())
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "abc.def.ghi" not in out


@pytest.mark.parametrize("raw,must_not_contain", [
    ("https://x.googleapis.com/v1?key=AIzaSyB0123456789abcdefghijklmnopqrstuv&alt=json", "AIzaSyB"),
    ("headers {'x-goog-api-key': 'sekrit-value'}", "sekrit-value"),
    ("Bearer eyJhbGciOi.payload.sig expired", "eyJhbGciOi"),
    ("password=hunter2&user=a", "hunter2"),
    ("user rishi.example+tag@mail.example.co.in failed", "rishi.example"),
])
def test_scrub_removes_secrets_and_identifiers(raw, must_not_contain):
    assert must_not_contain not in observability.scrub(raw)


def test_scrub_is_single_line_and_bounded():
    out = observability.scrub("a\nb\r\nc\td" + "x" * 1000)
    assert "\n" not in out and "\r" not in out and len(out) <= observability.MAX_ERROR_CHARS + 1


def test_feedback_log_has_account_reference_not_email(capsys):
    client.post("/feedback", json={"rating": 4}, headers=bearer())
    out = capsys.readouterr().out
    assert f'"user_ref": "{auth.email_ref(EMAIL)}"' in out and EMAIL not in out


def test_timing_log_carries_the_request_id(capsys):
    r = client.post("/converse_text_stream", json={"text": "హలో", "history": []}, headers=bearer())
    assert f'"request_id": "{r.headers["x-request-id"]}"' in capsys.readouterr().out


def test_validation_errors_do_not_echo_the_input():
    secret_ish = "Q" * 400
    r = client.post("/auth/login", json={"email": "a@b.c", "password": "x" * 300, "note": secret_ish})
    assert r.status_code == 422
    assert "x" * 300 not in r.text and secret_ish not in r.text
    assert r.json()["detail"][0]["loc"] == ["body", "password"]


# ── Strict audio input ──────────────────────────────────────────────────────
@pytest.mark.parametrize("kind,data", SAMPLES.items())
def test_each_supported_audio_container_is_recognised(kind, data):
    assert api.sniff_audio_type(data) == kind
    assert api.AudioReq(audio_base64=b64(data)).mime_type == kind


@pytest.mark.parametrize("payload", [
    "!!!!", "AAA", "QUJD\nREVG", "data:audio/webm;base64," + WEBM_B64,     # not strict base64
    WEBM_B64[:8] + "!*" + WEBM_B64[8:],     # valid audio only if stray characters are silently dropped
    b64(b"\x89PNG\r\n\x1a\n" + PAD), b64(b"<!doctype html><script>" + PAD),  # not audio
    b64(b"MZ\x90\x00" + PAD), b64(b"\0" * 64), b64(b"\x1a\x45\xdf"),         # exe, zeros, truncated
])
@pytest.mark.parametrize("path", ["/voice", "/converse", "/converse_stream"])
def test_non_audio_or_bad_base64_is_rejected_with_422(path, payload):
    r = client.post(path, json={"audio_base64": payload, "history": []}, headers=bearer())
    assert r.status_code == 422, r.text
    assert payload not in r.text


def test_audio_type_comes_from_the_bytes_not_the_label(monkeypatch):
    seen = {}
    monkeypatch.setattr(api, "gemini_stt", lambda data, mime: seen.update(data=data, mime=mime) or "హలో")
    r = client.post("/voice", json={"audio_base64": b64(SAMPLES["audio/mp4"]), "mime_type": "audio/webm"},
                    headers=bearer())
    assert r.status_code == 200 and seen == {"data": SAMPLES["audio/mp4"], "mime": "audio/mp4"}


def test_rejected_audio_does_not_use_quota():
    for _ in range(3):
        client.post("/voice", json={"audio_base64": "!!!!"}, headers=bearer())
    assert not api.daily_turns._hits


# ── Daily quota ─────────────────────────────────────────────────────────────
CONVERSATION = [
    ("/converse_text_stream", {"text": "హలో", "history": []}),
    ("/converse_stream", {"audio_base64": WEBM_B64, "history": []}),
    ("/converse", {"audio_base64": WEBM_B64, "history": []}),
    ("/voice", {"audio_base64": WEBM_B64}),
]


@pytest.mark.parametrize("path,body", CONVERSATION)
def test_daily_turn_quota_per_user(monkeypatch, path, body):
    monkeypatch.setattr(api, "daily_turns", auth.RateLimiter(max_calls=2, window_s=86_400))
    h = bearer()
    codes = [client.post(path, json=body, headers=h).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = client.post(path, json=body, headers=h)
    assert "Daily conversation limit" in r.json()["detail"] and int(r.headers["Retry-After"]) > 80_000
    assert client.post("/tts", json={"text": "హలో"}, headers=h).status_code == 200   # TTS is not a turn


def test_quota_is_shared_across_conversation_endpoints(monkeypatch):
    monkeypatch.setattr(api, "daily_turns", auth.RateLimiter(max_calls=len(CONVERSATION), window_s=86_400))
    h = bearer()
    assert [client.post(p, json=b, headers=h).status_code for p, b in CONVERSATION] == [200] * len(CONVERSATION)
    assert client.post("/voice", json={"audio_base64": WEBM_B64}, headers=h).status_code == 429


# ── Concurrency cap ─────────────────────────────────────────────────────────
@pytest.fixture
def full(monkeypatch):
    monkeypatch.setattr(api, "turn_slots", threading.BoundedSemaphore(1))
    api.turn_slots.acquire()
    yield
    api.turn_slots.release()


@pytest.mark.parametrize("path,body", [c for c in CONVERSATION if "stream" not in c[0]])
def test_blocking_turns_get_503_when_all_slots_busy(full, path, body):
    r = client.post(path, json=body, headers=bearer())
    assert r.status_code == 503 and r.headers["Retry-After"] == "5"


@pytest.mark.parametrize("path,body", [c for c in CONVERSATION if "stream" in c[0]])
def test_streamed_turns_report_busy_as_an_event(full, path, body):
    r = client.post(path, json=body, headers=bearer())
    assert r.status_code == 200 and '"code": "busy"' in r.text and '"type": "transcript"' not in r.text


def test_health_and_sign_in_still_work_when_all_turn_slots_busy(full):
    assert client.get("/healthz").status_code == 200
    assert client.post("/auth/login", json={"email": EMAIL, "password": "correct horse battery"}).status_code == 200


def _free_slots():
    n = 0
    while api.turn_slots.acquire(blocking=False):
        n += 1
    for _ in range(n):
        api.turn_slots.release()
    return n


@pytest.mark.parametrize("path,body", CONVERSATION)
def test_slots_are_returned_after_every_turn(path, body):
    before = _free_slots()
    client.post(path, json=body, headers=bearer())
    assert _free_slots() == before == api.MAX_CONCURRENT_TURNS


def test_slot_is_returned_when_the_turn_fails(monkeypatch):
    monkeypatch.setattr(api, "gemini_stt", lambda *a: (_ for _ in ()).throw(RuntimeError("stt down")))
    assert client.post("/voice", json={"audio_base64": WEBM_B64}, headers=bearer()).status_code == 500
    assert _free_slots() == api.MAX_CONCURRENT_TURNS


def test_slot_is_returned_when_the_client_leaves_mid_stream():
    gen = api._conversation_events(lambda: "ఇంజిన్ ఆయిల్ ఎంత?", [], "test", {"sub": "t@example.com", "sid": "s1"})
    next(gen)                                   # streaming started: slot held
    assert _free_slots() == api.MAX_CONCURRENT_TURNS - 1
    gen.close()                                 # what the server does when the client disconnects
    assert _free_slots() == api.MAX_CONCURRENT_TURNS


def test_a_stream_that_never_starts_holds_no_slot():
    api._conversation_events(lambda: "హలో", [], "test", {"sub": "t@example.com", "sid": "s1"})   # created, never iterated
    assert _free_slots() == api.MAX_CONCURRENT_TURNS
