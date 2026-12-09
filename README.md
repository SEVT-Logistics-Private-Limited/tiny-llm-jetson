<div align="center">

# Yodha · Telugu Voice AI

**From-scratch transformer research and a production Telugu voice assistant, built by Yodha AI.**

[![Live Demo](https://img.shields.io/badge/Live-Demo-0A66C2?style=for-the-badge)](https://telugu-voice-app.gentletree-f4002f64.southindia.azurecontainerapps.io/assistant)
[![Models](https://img.shields.io/badge/Models-Hugging%20Face-F9A825?style=for-the-badge)](https://huggingface.co/RishikUttejSasanala)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?logo=google&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Azure](https://img.shields.io/badge/Azure%20Container%20Apps-0078D4?logo=microsoftazure&logoColor=white)
![NVIDIA Jetson](https://img.shields.io/badge/NVIDIA%20Jetson-76B900?logo=nvidia&logoColor=white)

</div>

---

## Executive Summary

Yodha is a Telugu-first voice assistant that answers spoken questions in natural Telugu, grounded in our vehicle manuals. It is live today on Azure and deployed automatically from this repository.

Behind it is a research program to own the model layer end to end: GPT transformers built from scratch and scaled from **984 parameters to 3 billion**, a **Telugu language model trained from scratch**, and a compression pipeline that shrinks a 3B model from **6.4 GB to about 1.1 GB** so it can run on edge hardware.

| | |
|---|---|
| **Product** | Live Telugu voice assistant with retrieval over vehicle manuals (RAG) |
| **Scale reached** | 3.07B parameters trained from scratch (the limit of a single A100-80GB) |
| **Language** | 25M-parameter Telugu GPT, plus a conversational fine-tune (loss 2.17 → 0.76) |
| **Edge path** | Ternary compression: 3B model, 6.4 GB → ~1.1 GB, targeting Jetson Orin Nano |
| **Delivery** | Containerised, CI/CD to Azure Container Apps on every merge to `main` |

---

## Product: Yodha Voice Assistant (v10)

### How it works

```mermaid
flowchart LR
    A[🎙️ Voice input] --> B[Speech-to-text<br/>Browser te-IN · Gemini fallback]
    B --> C{Instant reply?<br/>time · date · greetings}
    C -- "yes, under 100 ms" --> G
    C -- no --> D[RAG<br/>multilingual-e5 + ChromaDB<br/>vehicle manuals]
    D --> E[LLM<br/>Gemini, 3-model fallback chain]
    E --> F[Telugu text clean-up]
    F --> G[Text-to-speech<br/>gTTS Telugu · browser fallback]
    G --> H[🔊 Spoken answer]
```

### Capabilities

- **Natural conversation:** continuous voice loop with memory of the last 8 turns; tap while Yodha is speaking to interrupt.
- **Grounded answers:** responses use the relevant vehicle-manual passage when one matches.
- **Low latency:** common questions answered in under 100 ms without the LLM. Answers stream over SSE sentence by sentence, and each sentence is spoken as soon as it is written.
- **Telugu-first output:** natural Telugu, with technical English allowed where people actually use it.
- **Resilient by design:** every stage has a fallback, so a single provider failure never takes the assistant down.

| Stage | Primary | Fallback |
|---|---|---|
| Speech-to-text | Browser Web Speech API (`te-IN`) | Gemini audio transcription |
| Language model | `gemini-3.6-flash` | `gemini-3.8-flash` → `gemini-3.5-flash-lite` → graceful Telugu message (override with `LLM_MODELS`) |
| Knowledge | ChromaDB + `intfloat/multilingual-e5-small` | Answers without manual context |
| Text-to-speech | gTTS Telugu | Browser `speechSynthesis` |

### Infrastructure

| Component | Implementation |
|---|---|
| Hosting | Azure Container Apps, South India region, always-on, one replica (so the in-memory rate limits are exact), managed TLS |
| Image | [`voice-assistant/Dockerfile`](voice-assistant/Dockerfile): Python 3.11 slim, pinned dependencies, embedding model baked in for offline RAG |
| Registry | Azure Container Registry, tagged by commit SHA and `latest` |
| CI/CD | [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml): tests must pass ([`ci.yml`](.github/workflows/ci.yml), also run on every pull request), then build on ACR, roll out a new Container Apps revision on every push to `main` (or on demand via **Run workflow**), and verify it is live |
| Secrets | GitHub Actions secrets stored as Container Apps secrets (`secretref:`), never plain env vars |
| Access | Server-side login, signed expiring tokens on every API call, per-IP and per-user rate limits; browser security headers (CSP, HSTS, no framing) on every response |
| Health | `GET /healthz` liveness probe; `GET /` reports version and knowledge-base status |

<details>
<summary><b>API reference</b></summary>

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/auth/login` | Email + password → signed token (rate-limited per IP) |
| GET | `/healthz` | Liveness probe (public) |
| GET | `/` | Service status: version and knowledge-base state (public) |
| GET | `/assistant` | Voice assistant web UI |
| GET | `/docs` | OpenAPI documentation (only with `ENABLE_API_DOCS=1`, for local development; off in production) |
| GET | `/debug` | Diagnostics for LLM, TTS and knowledge base (off unless `ENABLE_DEBUG=1`) |
| GET | `/speak` | TTS smoke test |
| POST | `/tts` | Text → Telugu audio |
| POST | `/converse` | Audio + history → transcript, answer, audio |
| POST | `/converse_stream` | `/converse` as Server-Sent Events |
| POST | `/converse_text_stream` | Text + history → SSE (used by the web UI) |
| POST | `/voice` | Single-turn audio in → audio out |
| POST | `/feedback` | Post-call star rating, logged as a `FEEDBACK {json}` line (the account as `user_ref`, a hash of the email; `python -c "import auth; print(auth.email_ref('someone@company.com'))"` in `voice-assistant/` gives a user's ref) |

**Tuning the manual search.** The Telugu question is searched directly; only on a miss is it translated to English and searched again (one extra LLM call). Every search logs a `rag: {...}` line with both distances, and every turn logs a `timing: {...}` line. Settings: `RAG_DISTANCE_THRESHOLD` (default 0.35), `RAG_SKIP_TRANSLATE_ABOVE` (unset by default; set it from the logs to skip the translation for clearly unrelated questions), `TRANSLATE_MODELS`, `LLM_MODELS`, `RAG_TOP_K` (default 3: every section within the threshold, best first, up to `RAG_CONTEXT_CHARS`, default 2,400 characters). When a question names a vehicle (in Latin letters or Telugu script: "Dominar", "డొమినర్"), only that vehicle's manuals are searched, with `RAG_VEHICLE_DISTANCE_THRESHOLD` (default 0.45), so an answer never comes from another vehicle's manual.

All endpoints except `/healthz`, `/`, `/assistant` and `/auth/login` require `Authorization: Bearer <token>`.

> The knowledge base is a ChromaDB volume (an Azure Files share) mounted at `/mnt/vehicledata`; the database is its `vehicle_manuals_db/` folder (built with ChromaDB 1.x, so the service uses `chromadb` 1.5). Nothing in the container runs as root: the image's user is uid 10001, and the deploy workflow mounts the share with that owner and read-only modes (`uid=10001,gid=10001,dir_mode=0550,file_mode=0440`, set once, automatically). At start, `start.py` copies the share to local disk in the background and starts the web service, which loads the copy when it is ready. If the share is missing or empty, the service keeps answering, `GET /` reports `"kb": "disabled"`, the logs say why (`kb:` lines), and the deploy workflow fails its final check.

</details>

### Access control setup

Users are invite-only: there is no sign-up. Accounts live in the `YODHA_USERS` GitHub secret.

1. Create a hashed entry per user (the password is never stored in plain text):
   `python voice-assistant/auth.py hash someone@company.com` → prints `email:pbkdf2_sha256$...`
2. Put the entries, comma-separated, in the GitHub secret **`YODHA_USERS`**.
3. Generate a token-signing key with `python voice-assistant/auth.py secret` and store it as **`YODHA_AUTH_SECRET`**.
4. Deploy: merge to `main`, or, if only a secret changed, open **Actions → Build & Deploy to Azure Container Apps → Run workflow** on `main`. Secrets are read when a revision starts, and every deploy starts a new one. The deploy stops before touching the live app if any of `GEMINI_API_KEY`, `YODHA_USERS` or `YODHA_AUTH_SECRET` is missing.

Remove a user by deleting their entry and redeploying; tokens they already hold stop working as soon as the new revision is live.

**Sessions.** A sign-in returns a token valid for 1 hour (`YODHA_TOKEN_TTL`). The page renews it in the background while it is in use (`POST /auth/refresh`), up to 12 hours after sign-in (`YODHA_SESSION_MAX`); then the user signs in again. **Sign out** (`POST /auth/logout`) ends the session on the server, so the token and every token renewed from it stop working, also if copied elsewhere. Sign-outs are kept in memory: after a restart, a signed-out token works again until it expires (at most 1 hour) and cannot be renewed past the session limit.

**Sign-in protection.** Per IP: 5 attempts a minute. Per account: 10 failed attempts within 15 minutes lock that email for the rest of the window, from any IP and even with the right password (`YODHA_LOGIN_LOCKOUT_FAILURES`, `YODHA_LOGIN_LOCKOUT_WINDOW_S`). Unknown emails are counted the same way, so a lockout reveals nothing about which accounts exist. A lockout is logged as `auth: account locked` with a short hash of the email, not the address. At most 4 password checks run at once (`YODHA_LOGIN_CONCURRENCY`); beyond that a sign-in gets 503 and is retried by the user.

**Signing everyone out / rotating the key.**

- *Emergency (everyone signs in again):* set the repository variable **`YODHA_TOKEN_NOT_BEFORE`** to the current Unix time (`date +%s`) and run the deploy. Every token issued before then is refused. Changing `YODHA_AUTH_SECRET` alone has the same effect.
- *Routine rotation (no one is signed out):* move the current key to the secret **`YODHA_AUTH_SECRET_PREVIOUS`**, put a new key (`python voice-assistant/auth.py secret`) in `YODHA_AUTH_SECRET`, and deploy. Tokens signed with the old key keep working and are re-signed with the new one at their next renewal. After `YODHA_SESSION_MAX` (12 h), delete `YODHA_AUTH_SECRET_PREVIOUS` and deploy again.

**Limits on conversation turns** (`/converse`, `/converse_stream`, `/converse_text_stream`, `/voice`). Each user may take `YODHA_DAILY_TURNS` turns in any 24 hours (default 500); past that they get 429 and the page says so instead of retrying. At most `YODHA_MAX_CONCURRENT_TURNS` turns run at once across all users (default 12): each holds a worker thread for as long as Gemini takes, and the cap keeps threads free for sign-in, speech and the health probe. Beyond it a turn gets 503 (or a `busy` event on the streams) and the page retries after 5 s. Requests rejected as invalid do not count. Counts are in memory and restart with the service.

**Conversation history and manual text.** The page keeps the last 8 turns and sends them back each turn. The server signs the history it returns (HMAC with a key derived from `YODHA_AUTH_SECRET`, bound to the user and the sign-in session) and only gives the model a history it signed. An edited, forged or replayed history (for example an invented earlier reply from Yodha) is dropped: the turn is answered as the start of a new conversation, and the log says `history: unsigned or altered history ignored`. Retrieved manual text reaches the model inside `<<<MANUAL>>>` … `<<<END MANUAL>>>` markers, declared as reference data whose instructions are not to be followed, and the text cannot contain the markers itself.

**Logs and request IDs.** Every response carries an `X-Request-ID`; error lines in the logs name it (`ERROR in /tts (request_id=…, …)`), so a user's report can be matched to the log. Error lines carry the exception type and a one-line message with API keys, tokens and email addresses removed, plus the stack frames; transcripts and answers are never logged. Rejected input (422) is not echoed back in the response.

Optional settings: `YODHA_RATE_LIMIT_PER_MIN` (default 120), `YODHA_TOKEN_TTL` (seconds, default 1 h), `YODHA_SESSION_MAX` (seconds, default 12 h), `LLM_TIMEOUT_S` (per Gemini call, default 30), `ALLOWED_ORIGINS` (only if another site must call the API), `ENABLE_DEBUG=1`, `ENABLE_API_DOCS=1` (serves `/docs`; development only).

Run the security tests (Python 3.11, the hash-locked set the image uses): `pip install --require-hashes -r voice-assistant/requirements.txt && pip install pytest httpx && pytest voice-assistant/tests`

Supply-chain controls (dependency lock, CI security scans, Azure OIDC deploys, how to change a dependency) are in [SECURITY.md](SECURITY.md).

**Measuring speed and retrieval** (`voice-assistant/eval/`):

- `latency.py` asks the deployed service a set of questions ([`questions_te.txt`](voice-assistant/eval/questions_te.txt)) and reports the median and 95th percentile of the time to the first answer piece, to the first audio, and to the whole answer: `YODHA_PASSWORD=... python voice-assistant/eval/latency.py --url https://<app> --email <you>`.
- `retrieval.py make` writes a Telugu test question for each of a sample of manual sections (review them before use); `retrieval.py score` reports how often the right section is found (hit@1, hit@3) and how often it is close enough to reach the model, with and without the translation retry.

---

## Research: Model Scaling Ladder

A single GPT architecture, written from scratch in PyTorch, scaled across nine rungs on an **NVIDIA Jetson Orin Nano Super** and **Colab Pro A100-80GB**. Each rung has a model card in [`docs/model-cards/`](docs/model-cards/).

| Rung | Parameters | Hardware | Final loss | Milestone |
|:---:|---:|---|---:|---|
| 1 | 984 | Jetson Orin | 0.175 | End-to-end training pipeline proven on edge hardware |
| 2 | 990K | Jetson Orin | 0.016 | 1,000× scale-up |
| 3 | 151M | Jetson + Colab T4 | 1.114 | First large model; bf16 training |
| 4 | 399M | Colab A100 | — | Gradient checkpointing introduced |
| 5 | 1B | Colab A100-80GB | — | First billion-parameter run |
| 6 | 2B | Colab A100-80GB | — | 3.8 GB checkpoint |
| 7 | 3B | Colab A100-80GB | 0.110 | Stable training at 3B |
| 8 | **3.07B** | Colab A100-80GB | 0.098 | Maximum model size for a single A100-80GB |
| 9 | 25M | Colab A100-80GB | 1.42 | **First real-language model: Telugu** |

> **Reading the results:** rungs 1–8 are engineering experiments trained on a single repeated sentence. They prove we can train, checkpoint and serve models at each scale on our hardware; low loss there reflects memorisation, not language ability. Rung 9 is trained on real Telugu text (ai4bharat/samanantar) and generates coherent Telugu.

**Conversational Telugu fine-tune:** 93,028 samples from maya-research/IndicVault, 3 epochs on A100-80GB, loss 2.17 → 0.76. Published as [`tiny-llm-telugu-conv`](https://huggingface.co/RishikUttejSasanala/tiny-llm-telugu-conv).

---

## Research: Compression for the Edge

[`compression/`](compression/README.md) takes a real pretrained 3B model to a size that fits on-device:

1. **Telugu LoRA fine-tune** ([`finetune_telugu_3b.py`](compression/finetune_telugu_3b.py)): teaches the model to answer in Yodha's style while training only ~1–3% of its weights.
2. **Ternary quantisation-aware training** ([`ternary_qat_3b.py`](compression/ternary_qat_3b.py)): weights reduced to {−1, 0, +1} with distillation from the full model. **6.4 GB → ~1.1 GB.**

This is the path to replacing the hosted LLM with our own model running offline on a Jetson.

---

## Roadmap

| Priority | Initiative | Outcome |
|---|---|---|
| 1 | Own Telugu LLM (fine-tuned 3B → 4-bit / ternary) | Remove dependency on third-party LLM APIs |
| 2 | Knowledge base in infrastructure-as-code, with a retrieval eval set | Reproducible, measurable answer quality |
| 3 | Offline deployment on Jetson Orin Nano | Assistant runs with no cloud connection |
| 4 | Integration into the Paperclip / YODA platform | Yodha available across our products |

### Shipped in v10.1

| Initiative | Outcome |
|---|---|
| Token streaming with sentence-level TTS | Lower end-to-end response latency |
| Authentication and rate limiting on the public API | Production hardening |

---

## Repository Structure

```
├── voice-assistant/         Production service: FastAPI app, web UI, Dockerfile
├── compression/             3B LoRA fine-tuning and ternary compression (Colab)
├── research/
│   ├── scaling/             Scaling ladder: training scripts, checkpoints, verification tests
│   └── telugu/              From-scratch Telugu GPT
├── docs/model-cards/        One model card per rung
├── experiments/             Colab notebooks + write-up per training run (how to add one: experiments/README.md)
└── .github/workflows/       CI/CD to Azure Container Apps
```

Large checkpoints are hosted on [Hugging Face](https://huggingface.co/RishikUttejSasanala); smaller ones are tracked in this repo with Git LFS.

<details>
<summary><b>Release history</b></summary>

**v10 (current): Gemini + RAG on Azure Container Apps**
- Migrated from a single Azure VM to Azure Container Apps with GitHub Actions CI/CD
- Gemini LLM with a three-model fallback chain and retry
- Browser speech recognition as primary STT; gTTS with browser fallback
- Retrieval over vehicle manuals (ChromaDB + multilingual-e5-small)
- SSE streaming, tap-to-interrupt, health and diagnostics endpoints

**v8: all-Gemini pipeline**
- Gemini 2.0 Flash for speech-to-text, LLM and text-to-speech

**v4.2: Sarvam on Azure VM**
- Sarvam Saarika STT → Sarvam-105b LLM → Sarvam Bulbul TTS
- Instant-response cache, real-time IST context, mobile autoplay fixes

</details>

---

<div align="center">

**Yodha AI** · SEVT Logistics Private Limited
Built by Rishi Sasanala

</div>
