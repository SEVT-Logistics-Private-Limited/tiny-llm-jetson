"""Request IDs and log hygiene for the Yodha API.

- Every response carries an X-Request-ID (generated here; a client-sent one is ignored, so
  it cannot be used to forge log lines). Error log lines name it, so a user's report can be
  matched to the log.
- Exceptions are logged as type + scrubbed one-line message + stack frames. Exception
  messages from upstream libraries can echo request data, URLs with keys, or tokens; the
  scrubber removes API keys, bearer tokens and email addresses, and the message is cut
  to one line so it cannot fake further log entries.
"""
import contextvars
import re
import secrets
import traceback

_request_id = contextvars.ContextVar("request_id", default="-")

MAX_ERROR_CHARS = 300
_SCRUB = [
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "[api-key]"),                     # Google API keys
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=\-]+"), r"\1 [token]"),
    (re.compile(r"(?i)\b(key|api_key|apikey|token|access_token|password|secret)=[^&\s\"']+"), r"\1=[redacted]"),
    (re.compile(r"(?i)(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[^\s,'\"}]+"), r"\1[redacted]"),
    (re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+"), "[email]"),
]


def request_id() -> str:
    return _request_id.get()


def _redact(text: str) -> str:
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return text


def scrub(text: str) -> str:
    text = _redact(" ".join(str(text).split()))   # one line: no newlines, tabs or control whitespace
    return text[:MAX_ERROR_CHARS] + ("…" if len(text) > MAX_ERROR_CHARS else "")


def safe_error(exc: BaseException) -> str:
    """'TypeName: scrubbed message' for logs."""
    return f"{type(exc).__name__}: {scrub(exc)}"


def log_exception(where: str, exc: BaseException):
    """One scrubbed summary line plus the stack frames (file, line, code), which carry no
    request data, unlike traceback.format_exc() whose last line repeats the raw message."""
    frames = _redact("".join(traceback.format_tb(exc.__traceback__)).rstrip())
    print(f"ERROR in {where} (request_id={request_id()}, {safe_error(exc)})\n{frames}", flush=True)


class RequestIdMiddleware:
    """Plain ASGI middleware (streamed responses pass through unbuffered)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = secrets.token_hex(8)
        token = _request_id.set(rid)

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                message["headers"] = [h for h in message.get("headers", []) if h[0].lower() != b"x-request-id"]
                message["headers"].append((b"x-request-id", rid.encode()))
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            _request_id.reset(token)
