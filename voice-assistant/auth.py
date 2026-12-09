"""Server-side authentication and rate limiting for the Yodha API.

Standard library only (no new dependencies):
  - Passwords: PBKDF2-SHA256, stored as  pbkdf2_sha256$<iterations>$<salt>$<hash>
  - Tokens:    HMAC-SHA256-signed  <payload>.<signature>. The payload names the user (sub),
               the login session (sid), when the session started (auth), when this token was
               issued (iat) and when it expires (exp).
  - Sessions:  a token lives YODHA_TOKEN_TTL (1 h) and is renewed by POST /auth/refresh while
               the user is active, up to YODHA_SESSION_MAX (12 h) after login. POST /auth/logout
               revokes the whole session, refreshed tokens included.
  - Limits:    in-memory sliding-window rate limiters, per process. The deploy pins the app
               to one replica (--max-replicas 1), so the limits hold exactly.

Configuration (environment variables, set as Container Apps secrets):
  YODHA_USERS                 comma-separated  email:hash  pairs
  YODHA_AUTH_SECRET           random string (32+ chars) used to sign tokens
  YODHA_AUTH_SECRET_PREVIOUS  optional: the previous signing key, still accepted (never used to
                              sign) so rotating the key does not sign everyone out at once
  YODHA_TOKEN_TTL             token lifetime in seconds (default 3600 = 1 h)
  YODHA_SESSION_MAX           longest session in seconds, refreshes included (default 43200 = 12 h)
  YODHA_TOKEN_NOT_BEFORE      optional Unix time: every token issued earlier is refused
                              (emergency "sign everyone out" without rotating the key)

If YODHA_USERS or YODHA_AUTH_SECRET is missing, every login is refused (fail closed).

Revoked sessions are held in memory, so a restart forgets them; their tokens then work again
until they expire (at most YODHA_TOKEN_TTL) and cannot be refreshed past YODHA_SESSION_MAX.
Use YODHA_TOKEN_NOT_BEFORE or remove the user when that matters.

Generate a user entry:
  python auth.py hash someone@example.com
"""
import base64
import collections
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
import time

from fastapi import Header, HTTPException, Request

PBKDF2_ITERATIONS = 600_000
MIN_SIGNING_KEY_CHARS = 32
MAX_TOKEN_CHARS = 2_048     # real tokens are ~250 chars; anything longer is refused unparsed
CLOCK_SKEW_S = 60


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        print(f"auth: {name}={raw!r} is not an integer, using {default}", file=sys.stderr)
        return default
    if value < minimum:
        print(f"auth: {name}={value} is below {minimum}, using {default}", file=sys.stderr)
        return default
    return value


def email_ref(email: str) -> str:
    """Short, stable reference to an account for logs, without writing the address itself."""
    return hashlib.sha256(email.encode()).hexdigest()[:12]


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


# ── Passwords ────────────────────────────────────────────────────────────────
def hash_password(password: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64e(salt)}${_b64e(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt, expected = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), _b64d(salt), int(iters))
        return hmac.compare_digest(dk, _b64d(expected))
    except (ValueError, TypeError):
        return False


# Verified against when the email is unknown, so response time doesn't reveal valid emails.
_DUMMY_HASH = hash_password(secrets.token_hex(16))


def parse_users(raw: str) -> dict:
    users = {}
    for entry in filter(None, (e.strip() for e in (raw or "").split(","))):
        email, sep, pw_hash = entry.partition(":")
        if sep and email.strip() and pw_hash.startswith("pbkdf2_sha256$"):
            users[email.strip().lower()] = pw_hash.strip()
        else:
            print("auth: ignoring malformed YODHA_USERS entry", file=sys.stderr)
    return users


# ── Tokens ───────────────────────────────────────────────────────────────────
def _sign(payload: str, secret: str) -> str:
    return _b64e(hmac.new(secret.encode(), payload.encode(), hashlib.sha256).digest())


def issue_token(email: str, secret: str, ttl: int, sid: str = None, auth_time: int = None,
                session_max: int = None) -> tuple:
    """Returns (token, exp). A new login gets a new session id; a refresh passes the session's
    sid and auth_time on. With session_max, exp never passes auth_time + session_max."""
    now = int(time.time())
    auth_time = now if auth_time is None else int(auth_time)
    exp = now + ttl
    if session_max is not None:
        exp = min(exp, auth_time + session_max)
    claims = {"sub": email, "sid": sid or secrets.token_urlsafe(16), "auth": auth_time, "iat": now, "exp": exp}
    payload = _b64e(json.dumps(claims, separators=(",", ":")).encode())
    return f"{payload}.{_sign(payload, secret)}", exp


def decode_token(token: str, keys) -> dict:
    """Claims of a well-formed, correctly signed, unexpired token, else None. `keys` is the
    signing key or a list of accepted keys (current first)."""
    if not token or len(token) > MAX_TOKEN_CHARS:
        return None
    keys = [keys] if isinstance(keys, str) else [k for k in keys if k]
    try:
        payload, sig = token.split(".")
        if not any(hmac.compare_digest(sig, _sign(payload, k)) for k in keys):
            return None
        claims = json.loads(_b64d(payload))
        if not (isinstance(claims, dict) and isinstance(claims.get("sub"), str) and isinstance(claims.get("sid"), str)
                and all(type(claims.get(k)) is int for k in ("auth", "iat", "exp"))):
            return None
        now = time.time()
        if claims["exp"] < now or claims["iat"] > now + CLOCK_SKEW_S or claims["auth"] > claims["iat"]:
            return None
        return claims
    except (ValueError, TypeError, UnicodeDecodeError):
        return None


def verify_token(token: str, secret: str):
    """Returns the email for a valid, unexpired token, else None."""
    claims = decode_token(token, secret)
    return claims["sub"] if claims else None


class RevokedSessions:
    """Session ids signed out before their natural end, kept until that end (then pruned)."""

    def __init__(self, max_entries: int = 100_000):
        self.max_entries = max_entries
        self._until = {}
        self._lock = threading.Lock()

    def revoke(self, sid: str, until: float):
        with self._lock:
            now = time.time()
            if len(self._until) >= self.max_entries:
                for k in [k for k, t in self._until.items() if t <= now]:
                    del self._until[k]
            if len(self._until) >= self.max_entries:   # still full: drop the soonest to expire
                del self._until[min(self._until, key=self._until.get)]
            self._until[sid] = until

    def is_revoked(self, sid: str) -> bool:
        with self._lock:
            until = self._until.get(sid)
            if until is None:
                return False
            if until <= time.time():
                del self._until[sid]
                return False
            return True

    def clear(self):
        with self._lock:
            self._until.clear()


# ── Conversation history signatures ─────────────────────────────────────────
# The client keeps the conversation and sends it back each turn. Signing what the server
# returns stops a client from forging the assistant's earlier replies (a prompt-injection
# lever) or replaying another session's history. Bound to the user and session; the key is
# derived from the token signing key with a separate label, so the two never collide.
_HISTORY_LABEL = b"yodha-history-v1"


def _history_payload(history, claims) -> bytes:
    turns = [[m["role"], m["content"]] if isinstance(m, dict) else [m.role, m.content] for m in history]
    return json.dumps({"sub": claims["sub"], "sid": claims["sid"], "h": turns},
                      ensure_ascii=False, separators=(",", ":")).encode()


def _history_mac(key: str, payload: bytes) -> str:
    derived = hmac.new(key.encode(), _HISTORY_LABEL, hashlib.sha256).digest()
    return _b64e(hmac.new(derived, payload, hashlib.sha256).digest())


def sign_history(history, claims) -> str:
    return _history_mac(config.secret, _history_payload(history, claims))


def verify_history(history, sig, claims) -> bool:
    if not sig or not isinstance(sig, str) or len(sig) > 128:
        return False
    payload = _history_payload(history, claims)
    return any(hmac.compare_digest(sig, _history_mac(k, payload)) for k in config.verification_keys)


# ── Rate limiting ────────────────────────────────────────────────────────────
class RateLimiter:
    """Sliding-window limiter. In-memory, so limits apply per replica.

    allow() checks and counts in one step (request limits). For failure-only counting
    (account lockout) use is_limited() before the attempt and record() after a failure."""

    def __init__(self, max_calls: int, window_s: float, max_keys: int = 10_000):
        self.max_calls, self.window_s, self.max_keys = max_calls, window_s, max_keys
        self._hits = collections.defaultdict(collections.deque)
        self._lock = threading.Lock()

    def _prune(self, key, now):
        q = self._hits.get(key)
        if q is None:
            return None
        while q and q[0] <= now - self.window_s:
            q.popleft()
        if not q:
            del self._hits[key]
            return None
        return q

    def _bound_memory(self, now):
        if len(self._hits) <= self.max_keys:
            return
        cutoff = now - self.window_s
        for k in [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]:
            del self._hits[k]
        if len(self._hits) > self.max_keys:   # still over: drop the least recently hit keys
            excess = len(self._hits) - int(self.max_keys * 0.9)
            for k in sorted(self._hits, key=lambda k: self._hits[k][-1])[:excess]:
                del self._hits[k]

    def is_limited(self, key: str) -> bool:
        with self._lock:
            q = self._prune(key, time.monotonic())
            return q is not None and len(q) >= self.max_calls

    def record(self, key: str):
        now = time.monotonic()
        with self._lock:
            self._prune(key, now)
            self._hits[key].append(now)
            self._bound_memory(now)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._prune(key, now)
            if q is not None and len(q) >= self.max_calls:
                return False
            self._hits[key].append(now)
            self._bound_memory(now)
            return True

    def retry_after(self, key: str) -> int:
        """Seconds until the key is under its limit again (0 if it is now)."""
        now = time.monotonic()
        with self._lock:
            q = self._prune(key, now)
            if q is None or len(q) < self.max_calls:
                return 0
            return max(1, int(q[len(q) - self.max_calls] + self.window_s - now) + 1)

    def reset(self, key: str):
        with self._lock:
            self._hits.pop(key, None)


class BodySizeLimitMiddleware:
    """Reject oversized request bodies before they are read into memory. Field-level limits
    only apply after the whole body has been parsed, and that happens before the login check,
    so without this anyone could exhaust the server's memory with a few huge requests."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            body = b'{"detail":"Request too large"}'
            await send({"type": "http.response.start", "status": 413,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length", str(len(body)).encode()),
                                    (b"connection", b"close")]})
            await send({"type": "http.response.body", "body": body})
            return
        received = 0

        async def limited_receive():   # covers bodies sent without a Content-Length
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(413, "Request too large")
            return message

        await self.app(scope, limited_receive, send)


# No inline code is allowed: the page's script and styles are files under /static, and its
# buttons are wired up by the script (data-action), not by inline handlers. So injected markup
# cannot run script. The policy also stops the page from loading scripts from, sending data
# to, or being framed by any other site.
CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data:",
    "media-src 'self' blob: data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])

SECURITY_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
}


class SecurityHeadersMiddleware:
    """Add browser security headers to every response. Plain ASGI (not BaseHTTPMiddleware)
    so streamed responses pass through without being buffered."""

    def __init__(self, app, headers: dict = None):
        self.app = app
        self._headers = [(k.lower().encode(), v.encode()) for k, v in (headers or SECURITY_HEADERS).items()]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                present = {name.lower() for name, _ in message.get("headers", [])}
                message["headers"] = list(message.get("headers", [])) + [
                    h for h in self._headers if h[0] not in present]
            await send(message)

        await self.app(scope, receive, send_with_headers)


def client_ip(request: Request) -> str:
    # Azure Container Apps ingress appends the real client IP as the LAST X-Forwarded-For
    # entry; earlier entries are client-supplied and can be spoofed.
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


# ── Configuration + FastAPI dependencies ─────────────────────────────────────
class AuthConfig:
    def __init__(self):
        self.users = parse_users(os.environ.get("YODHA_USERS", ""))
        self.secret = os.environ.get("YODHA_AUTH_SECRET", "")
        self.previous_secret = os.environ.get("YODHA_AUTH_SECRET_PREVIOUS", "")
        if self.previous_secret.strip().lower() in ("", "none"):   # the deploy stores "none" when unset
            self.previous_secret = ""
        self.ttl = _env_int("YODHA_TOKEN_TTL", 3_600, minimum=60)
        self.session_max = _env_int("YODHA_SESSION_MAX", 43_200, minimum=60)
        self.not_before = _env_int("YODHA_TOKEN_NOT_BEFORE", 0)
        if len(self.secret) < MIN_SIGNING_KEY_CHARS:
            print(f"auth: YODHA_AUTH_SECRET missing or shorter than {MIN_SIGNING_KEY_CHARS} chars — all logins refused", file=sys.stderr)
            self.secret = ""
        if self.previous_secret and (len(self.previous_secret) < MIN_SIGNING_KEY_CHARS or self.previous_secret == self.secret):
            print("auth: YODHA_AUTH_SECRET_PREVIOUS too short or same as the current key — ignored", file=sys.stderr)
            self.previous_secret = ""
        if not self.users:
            print("auth: YODHA_USERS empty — all logins refused", file=sys.stderr)

    @property
    def enabled(self) -> bool:
        return bool(self.users and self.secret)

    @property
    def verification_keys(self) -> list:
        """Keys a token may be signed with: the current one, then the previous one."""
        return [k for k in (self.secret, self.previous_secret) if k] if self.secret else []

    def issue(self, email: str, sid: str = None, auth_time: int = None) -> dict:
        """Login/refresh response body. refresh_after (half the token's life) tells the
        client when to renew it."""
        token, exp = issue_token(email, self.secret, self.ttl, sid=sid, auth_time=auth_time,
                                 session_max=self.session_max)
        now = int(time.time())
        return {"token": token, "expires_at": exp, "refresh_after": now + max(0, exp - now) // 2}

    def authenticate(self, email: str, password: str) -> bool:
        stored = self.users.get(email.strip().lower())
        ok = verify_password(password, stored or _DUMMY_HASH)
        return ok and stored is not None and self.enabled


config = AuthConfig()
login_limiter = RateLimiter(max_calls=5, window_s=60)    # per IP: brute-force protection
# Per account, failures only: stops a guesser spread over many IPs. Applied to unknown emails
# exactly as to real ones, so a lockout reveals nothing about which accounts exist.
account_limiter = RateLimiter(max_calls=_env_int("YODHA_LOGIN_LOCKOUT_FAILURES", 10, minimum=1),
                              window_s=_env_int("YODHA_LOGIN_LOCKOUT_WINDOW_S", 900, minimum=60),
                              max_keys=50_000)
# Each password check costs ~0.3 s of CPU (PBKDF2, 600k rounds). Bounding how many run at once
# keeps a distributed login flood from starving the rest of the service.
login_slots = threading.BoundedSemaphore(_env_int("YODHA_LOGIN_CONCURRENCY", 4, minimum=1))
# Per user: cost protection. One voice turn = 1 conversation call + 1 /tts call per sentence.
api_limiter = RateLimiter(max_calls=_env_int("YODHA_RATE_LIMIT_PER_MIN", 120, minimum=1), window_s=60)
revoked_sessions = RevokedSessions()

_UNAUTHENTICATED = HTTPException(401, "Not authenticated", headers={"WWW-Authenticate": "Bearer"})


def require_session(authorization: str = Header(default="")) -> dict:
    """FastAPI dependency: the claims of a valid session token, after the per-user rate limit.
    Refused: bad or expired tokens, removed users (so removing a user cuts off the tokens they
    hold), signed-out sessions, sessions past YODHA_SESSION_MAX, and tokens issued before
    YODHA_TOKEN_NOT_BEFORE."""
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not config.secret:
        raise _UNAUTHENTICATED
    claims = decode_token(token.strip(), config.verification_keys)
    if (not claims or claims["sub"] not in config.users or claims["iat"] < config.not_before
            or claims["auth"] + config.session_max < time.time() or revoked_sessions.is_revoked(claims["sid"])):
        raise _UNAUTHENTICATED
    if not api_limiter.allow(claims["sub"]):
        raise HTTPException(429, "Too many requests. Please wait a minute.")
    return claims


def require_user(authorization: str = Header(default="")) -> str:
    """FastAPI dependency: the signed-in user's email (see require_session)."""
    return require_session(authorization)["sub"]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "hash":
        pw = getpass.getpass("Password: ")
        if len(pw) < 10:
            sys.exit("Use a password of at least 10 characters.")
        if pw != getpass.getpass("Repeat:   "):
            sys.exit("Passwords do not match.")
        print(f"{sys.argv[2].strip().lower()}:{hash_password(pw)}")
    elif len(sys.argv) == 2 and sys.argv[1] == "secret":
        print(secrets.token_urlsafe(48))
    else:
        sys.exit("usage: python auth.py hash <email>   |   python auth.py secret")
