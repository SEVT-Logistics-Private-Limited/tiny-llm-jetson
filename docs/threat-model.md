# Threat model: Yodha voice assistant

Scope: the deployed service in `voice-assistant/` (Azure Container Apps), its CI/CD, and the
model code in `research/` and `compression/` as far as it loads third-party artifacts.
Reviewed at the end of the security hardening (Phases 1–7, see `SECURITY.md`); review again
when an item under "Triggers for review" happens.

## System

```
 Browser (invited user) ──HTTPS──▶ Container Apps ingress ──▶ uvicorn/FastAPI (uid 10001, 1 replica)
                                                               │  ├─ Gemini API (STT + answers)   [Google]
                                                               │  ├─ gTTS (speech)                 [Google]
                                                               │  └─ ChromaDB copy on local disk ◀─ Azure Files share (read-only mount)
 GitHub (main) ──OIDC──▶ Azure (ACR build, app update)       secrets: Container Apps secret store
```

## Assets

| Asset | Why it matters |
|---|---|
| `GEMINI_API_KEY` | Direct cost; quota exhaustion takes the service down |
| `YODHA_AUTH_SECRET` (+ previous) | Forges sessions for any user |
| `YODHA_USERS` password hashes | Offline cracking → account takeover |
| Users' voice and questions | Personal data; sent to Google for STT/answers |
| Vehicle-manual knowledge base | Integrity of safety-relevant answers |
| Deploy path (GitHub → ACR → app) | Whoever controls it runs code in production |

## Trust boundaries and threats

| # | Boundary / threat | Mitigations | Residual risk |
|---|---|---|---|
| T1 | **Internet → API: credential stuffing, brute force** | PBKDF2 hashes; per-IP and per-account limits with lockout; login concurrency cap; constant-time compare | A slow, distributed guess against one account is limited only by the per-account lockout |
| T2 | **Token theft or forgery** | HMAC tokens, 1 h TTL, 12 h session cap, refresh rotation, server-side revocation (`/auth/logout`), `YODHA_TOKEN_NOT_BEFORE` kill switch, key rotation with a previous key | Revocations are in memory: a restart forgets them (tokens still expire within 1 h). XSS would expose the token (strict CSP limits this) |
| T3 | **Cost abuse: an authenticated user burning Gemini quota** | Per-user API rate limit, rolling daily turn quota, concurrency slots, request size limits, audio type sniffing | A determined invited user can still spend their daily quota |
| T4 | **Prompt injection: forged conversation history** | History signed (HMAC, domain-separated key) and bound to user and session; unsigned/altered history dropped | None known for forged history |
| T5 | **Prompt injection: the user's own message** | System prompt rules; answers go only to the same user | Not preventable by design: a user can steer the model for themselves. No tools or data of other users are reachable, which caps the impact |
| T6 | **Prompt injection: manual text** | Manual passages fenced as data, marker sequences stripped | Fencing lowers, not removes, the risk; the manuals are repository-controlled, not user-supplied |
| T7 | **Information leaks via errors and logs** | Generic client errors; secrets and emails scrubbed from log lines and stack frames; request IDs for correlation; API docs off by default; 422 without input echo | Logs still hold hashed user references and request metadata |
| T8 | **Container compromise after an RCE in a dependency** | Runs as uid 10001, never root; only `/var/lib/yodha` and `/tmp` writable; share mounted read-only for that user; no runtime Hub access | Container Apps cannot drop capabilities or make the root filesystem read-only; the CI smoke test proves the image works that way for runtimes that can |
| T9 | **Supply chain: packages, base image, actions** | Hash-locked requirements, base image by digest, actions by SHA, pip-audit, Trivy, gitleaks, Dependabot, CodeQL | A malicious release that passes review and audits; Dependabot PRs still need a human look |
| T10 | **Supply chain: models and datasets** | Hub revisions pinned to full commits; `weights_only=True`; no `trust_remote_code`; enforced by a repository-wide test | A pinned commit that was already malicious when pinned |
| T11 | **CI/CD takeover** | OIDC (no Azure password in GitHub; tokens last under an hour and only for `main`), least-privilege roles, `persist-credentials: false`, deploy only from `main`, branch ruleset (below) | Repository admins can bypass review; the deploy principal's role scope (see SECURITY.md, least privilege) |
| T12 | **Data sent to third parties** | Only what a turn needs goes to Gemini/gTTS | Google's processing terms apply; users must be told (product/legal, not code) |

## Branch protection (`main`)

`.github/rulesets/main.json` defines it: no deletion or force-push; changes only through
pull requests with one approval (stale approvals dismissed, last push approved by someone
else, conversations resolved); required checks `test`, `Dependency audit (pip-audit)`,
`Static analysis (bandit)`, `Secret scan (gitleaks)` and `CodeQL`, on an up-to-date branch.
Repository admins may bypass, for pull requests only, so a sole maintainer is never locked
out; every bypass is recorded in the ruleset's insights. Apply or update it with the command in
`SECURITY.md`.

## Triggers for review

- A second replica, or any shared store (limits and revocations move out of memory)
- A new third-party API, tool use by the model, or the model reading user-supplied documents
- Any change to authentication, token format or session lifetime
- Making the repository's code or models available to new users or teams
