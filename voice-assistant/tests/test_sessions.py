"""Phase 2 auth hardening: per-account lockout, login concurrency cap, sessions (refresh,
logout, absolute cap), emergency sign-out, signing-key rotation, strict token parsing.
Shares the app, client and fixtures of test_security.py."""
import json
import threading
import time

import pytest

from test_security import EMAIL, PASSWORD, SECRET, _reset, auth, bearer, client, login  # noqa: F401

OTHER_EMAIL, OTHER_PASSWORD = "other@example.com", "another long password"


@pytest.fixture
def two_users(monkeypatch):
    users = f"{EMAIL}:{auth.hash_password(PASSWORD, iterations=1_000)}," \
            f"{OTHER_EMAIL}:{auth.hash_password(OTHER_PASSWORD, iterations=1_000)}"
    monkeypatch.setenv("YODHA_USERS", users)
    monkeypatch.setattr(auth, "config", auth.AuthConfig())


def login_from(ip, email=EMAIL, password=PASSWORD):
    return client.post("/auth/login", json={"email": email, "password": password},
                       headers={"X-Forwarded-For": ip})


def call(token):
    return client.post("/tts", json={"text": "హలో"}, headers={"Authorization": f"Bearer {token}"})


def make_token(secret=SECRET, **overrides):
    now = int(time.time())
    claims = {"sub": EMAIL, "sid": "test-session", "auth": now, "iat": now, "exp": now + 600}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    payload = auth._b64e(json.dumps(claims).encode())
    return f"{payload}.{auth._sign(payload, secret)}"


# ── Login response and token claims ─────────────────────────────────────────
def test_login_returns_short_lived_token_with_session_claims():
    before = int(time.time())
    d = login().json()
    claims = auth.decode_token(d["token"], SECRET)
    assert claims["sub"] == EMAIL and len(claims["sid"]) >= 16
    assert before <= claims["auth"] == claims["iat"] <= int(time.time())
    assert d["expires_at"] == claims["exp"] and claims["exp"] - claims["iat"] == auth.config.ttl == 3600
    assert claims["iat"] < d["refresh_after"] < d["expires_at"]


def test_each_login_starts_a_new_session():
    a, b = (auth.decode_token(login().json()["token"], SECRET)["sid"] for _ in range(2))
    assert a != b


# ── Per-account lockout ─────────────────────────────────────────────────────
def test_account_locks_after_failures_from_many_ips():
    limit = auth.account_limiter.max_calls
    codes = [login_from(f"10.0.0.{i}", password="wrong").status_code for i in range(limit)]
    assert codes == [401] * limit                      # each IP is far below its own limit
    r = login_from("10.0.1.1")                         # even the right password is refused now
    assert r.status_code == 429 and "token" not in r.json()
    assert 0 < int(r.headers["Retry-After"]) <= auth.account_limiter.window_s + 1


def test_lockout_is_per_account(two_users):
    for i in range(auth.account_limiter.max_calls):
        login_from(f"10.0.0.{i}", password="wrong")
    assert login_from("10.0.2.1", email=OTHER_EMAIL, password=OTHER_PASSWORD).status_code == 200


def test_unknown_email_locks_exactly_like_a_real_one():
    limit = auth.account_limiter.max_calls
    real = [login_from(f"10.1.0.{i}", password="wrong").status_code for i in range(limit + 1)]
    ghost = [login_from(f"10.2.0.{i}", email="ghost@example.com").status_code for i in range(limit + 1)]
    assert real == ghost == [401] * limit + [429]


def test_successful_login_resets_failure_count():
    limit = auth.account_limiter.max_calls
    for i in range(limit - 1):
        login_from(f"10.0.0.{i}", password="wrong")
    assert login_from("10.0.3.1").status_code == 200
    codes = [login_from(f"10.0.4.{i}", password="wrong").status_code for i in range(limit - 1)]
    assert codes == [401] * (limit - 1)


def test_lockout_is_logged_without_the_email(capsys):
    for i in range(auth.account_limiter.max_calls):
        login_from(f"10.0.0.{i}", password="wrong")
    out = capsys.readouterr().out
    assert "account locked" in out and auth.email_ref(EMAIL) in out and EMAIL not in out


def test_failure_counter_unit():
    lim = auth.RateLimiter(max_calls=2, window_s=0.3)
    assert not lim.is_limited("k")
    lim.record("k"); lim.record("k")
    assert lim.is_limited("k") and lim.retry_after("k") >= 1
    time.sleep(0.35)
    assert not lim.is_limited("k") and lim.retry_after("k") == 0
    lim.record("k"); lim.record("k"); lim.reset("k")
    assert not lim.is_limited("k")


def test_rate_limiter_memory_is_hard_capped():
    lim = auth.RateLimiter(max_calls=5, window_s=60, max_keys=100)
    for i in range(1_000):            # all keys fresh: stale-key pruning alone cannot help
        lim.record(f"k{i}")
    assert len(lim._hits) <= 100
    assert "k999" in lim._hits         # the most recent keys are the ones kept


# ── Login concurrency cap ───────────────────────────────────────────────────
def test_login_refused_with_503_when_all_password_slots_busy(monkeypatch):
    monkeypatch.setattr(auth, "login_slots", threading.BoundedSemaphore(1))
    auth.login_slots.acquire()
    try:
        r = login()
        assert r.status_code == 503 and r.headers["Retry-After"] == "2"
    finally:
        auth.login_slots.release()
    assert login().status_code == 200   # and the slot is returned after a normal login
    assert login().status_code == 200


def test_busy_refusal_does_not_count_as_a_failure(monkeypatch):
    monkeypatch.setattr(auth, "login_slots", threading.BoundedSemaphore(1))
    auth.login_slots.acquire()
    try:
        for i in range(auth.account_limiter.max_calls + 2):
            login_from(f"10.3.0.{i}", password="wrong")
    finally:
        auth.login_slots.release()
    assert not auth.account_limiter.is_limited(EMAIL)


# ── Refresh ─────────────────────────────────────────────────────────────────
def test_refresh_keeps_session_and_issues_working_token():
    first = login().json()["token"]
    r = client.post("/auth/refresh", headers={"Authorization": f"Bearer {first}"})
    assert r.status_code == 200
    a, b = auth.decode_token(first, SECRET), auth.decode_token(r.json()["token"], SECRET)
    assert (a["sid"], a["auth"]) == (b["sid"], b["auth"])
    assert call(r.json()["token"]).status_code == 200


def test_refresh_never_extends_past_session_max():
    started = int(time.time()) - auth.config.session_max + 100
    tok = make_token(auth=started, iat=started + 10, exp=int(time.time()) + 60)
    r = client.post("/auth/refresh", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    assert r.json()["expires_at"] <= started + auth.config.session_max


def test_session_past_its_maximum_is_refused_even_with_unexpired_token():
    started = int(time.time()) - auth.config.session_max - 5
    tok = make_token(auth=started, iat=int(time.time()) - 10)
    assert call(tok).status_code == 401
    assert client.post("/auth/refresh", headers={"Authorization": f"Bearer {tok}"}).status_code == 401


# ── Logout ──────────────────────────────────────────────────────────────────
def test_logout_revokes_the_session_and_every_token_refreshed_from_it():
    first = login().json()["token"]
    refreshed = client.post("/auth/refresh", headers={"Authorization": f"Bearer {first}"}).json()["token"]
    other_session = login().json()["token"]
    assert client.post("/auth/logout", headers={"Authorization": f"Bearer {refreshed}"}).status_code == 200
    for tok in (first, refreshed):
        assert call(tok).status_code == 401
        assert client.post("/auth/refresh", headers={"Authorization": f"Bearer {tok}"}).status_code == 401
    assert call(other_session).status_code == 200    # the same user's other device stays signed in


def test_revoked_sessions_are_pruned_and_bounded():
    store = auth.RevokedSessions(max_entries=3)
    store.revoke("old", until=time.time() - 1)
    assert not store.is_revoked("old") and "old" not in store._until
    for i in range(10):
        store.revoke(f"s{i}", until=time.time() + 100 + i)
    assert len(store._until) <= 3 and store.is_revoked("s9")


# ── Emergency sign-out and key rotation ─────────────────────────────────────
def test_token_not_before_signs_everyone_out(monkeypatch):
    old = login().json()["token"]
    monkeypatch.setattr(auth.config, "not_before", int(time.time()) + 1)
    assert call(old).status_code == 401
    assert client.post("/auth/refresh", headers={"Authorization": f"Bearer {old}"}).status_code == 401


def test_previous_signing_key_still_accepted_but_never_used_to_sign(monkeypatch):
    old_token = login().json()["token"]
    new_secret = "n" * 40
    monkeypatch.setenv("YODHA_AUTH_SECRET", new_secret)
    monkeypatch.setenv("YODHA_AUTH_SECRET_PREVIOUS", SECRET)
    monkeypatch.setattr(auth, "config", auth.AuthConfig())
    assert call(old_token).status_code == 200
    new_token = login().json()["token"]
    assert auth.decode_token(new_token, new_secret) and not auth.decode_token(new_token, SECRET)
    refreshed = client.post("/auth/refresh", headers={"Authorization": f"Bearer {old_token}"}).json()["token"]
    assert auth.decode_token(refreshed, new_secret)   # a refresh moves the session to the new key
    assert call(make_token(secret="z" * 40)).status_code == 401


@pytest.mark.parametrize("previous", ["short", SECRET])
def test_weak_or_duplicate_previous_key_is_ignored(monkeypatch, previous):
    monkeypatch.setenv("YODHA_AUTH_SECRET_PREVIOUS", previous)
    assert auth.AuthConfig().verification_keys == [SECRET]


def test_without_a_current_key_no_key_verifies(monkeypatch):
    monkeypatch.setenv("YODHA_AUTH_SECRET", "")
    monkeypatch.setenv("YODHA_AUTH_SECRET_PREVIOUS", "p" * 40)
    assert auth.AuthConfig().verification_keys == []


# ── Strict token parsing ────────────────────────────────────────────────────
@pytest.mark.parametrize("token", [
    make_token(sid=None),                                  # missing session id
    make_token(exp="9999999999"),                          # string, not int
    make_token(auth=True),                                 # bool is not accepted as an int
    make_token(iat=int(time.time()) + 3600),               # issued in the future
    make_token(auth=int(time.time()) + 5, iat=int(time.time())),   # session started after issue
    make_token(sub=["tester@example.com"]),                # wrong type
    "x" * (auth.MAX_TOKEN_CHARS + 1),                      # oversized, refused unparsed
    "a.b.c", "",
])
def test_malformed_tokens_rejected(token):
    assert auth.decode_token(token, SECRET) is None
    assert call(token).status_code == 401


def test_legacy_tokens_without_session_claims_are_rejected():
    now = int(time.time())
    payload = auth._b64e(json.dumps({"sub": EMAIL, "exp": now + 600}).encode())
    assert call(f"{payload}.{auth._sign(payload, SECRET)}").status_code == 401


def test_bad_numeric_settings_fall_back_to_defaults(monkeypatch, capsys):
    monkeypatch.setenv("YODHA_TOKEN_TTL", "twelve hours")
    monkeypatch.setenv("YODHA_SESSION_MAX", "5")
    cfg = auth.AuthConfig()
    assert (cfg.ttl, cfg.session_max) == (3_600, 43_200)
    assert "YODHA_TOKEN_TTL" in capsys.readouterr().err


def test_deploy_placeholder_for_no_previous_key_is_ignored_silently(monkeypatch, capsys):
    monkeypatch.setenv("YODHA_AUTH_SECRET_PREVIOUS", "none")   # what deploy.yml stores when unset
    assert auth.AuthConfig().verification_keys == [SECRET]
    assert "PREVIOUS" not in capsys.readouterr().err
