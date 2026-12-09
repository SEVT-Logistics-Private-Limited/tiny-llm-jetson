# Pinned by digest: the tag alone can be re-pointed to a different image. Dependabot (docker
# ecosystem) proposes digest updates, which also bring Debian security patches.
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

# Debian security updates published since the base image was built (official images are
# rebuilt only periodically; e.g. openssl and zstd fixes). The digest pins what we start
# from; this layer keeps OS packages patched, and image-scan.yml fails on anything fixable.
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*

# Unprivileged account the service runs as, and the path api.py expects for the HTML file.
# /var/lib/yodha is the only path it writes to (the local knowledge-base copy); everything
# else in the image stays root-owned and read-only to it.
RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin yodha \
 && mkdir -p /home/azureuser /var/lib/yodha \
 && chown 10001:10001 /var/lib/yodha \
 && chmod 0750 /var/lib/yodha

WORKDIR /app

# Model cache in a location the unprivileged user can read (the default is /root/.cache).
ENV HF_HOME=/opt/hf-cache \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY voice-assistant/requirements.txt .
# requirements.txt is a hash-locked set (generated from requirements.in): every package,
# transitive ones included, must match a pinned sha256 or the build fails. It installs the
# CPU-only PyTorch build (the default wheel pulls ~2 GB of CUDA libraries this service never
# uses); the PyTorch index URL comes from the file itself.
RUN pip install --no-cache-dir --require-hashes -r requirements.txt

# Pre-download the embedding model so it's baked into the image.
# TRANSFORMERS_OFFLINE=1 is set at runtime — without this the model
# can't be fetched and the RAG pipeline stays disabled.
# Pinned to a commit: a model repo can be changed under the same name. api.py loads the same one.
ENV EMBED_MODEL_REVISION=614241f622f53c4eeff9890bdc4f31cfecc418b3
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small', revision=os.environ['EMBED_MODEL_REVISION'])" \
 && chmod -R a+rX /opt/hf-cache

# The model is baked in: never contact the Hugging Face Hub at runtime.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# App code
COPY voice-assistant/api.py voice-assistant/auth.py voice-assistant/observability.py voice-assistant/start.py voice-assistant/vehicles.py ./

# HTML served at /assistant — path hardcoded in api.py
COPY voice-assistant/telugu_assistant.html /home/azureuser/telugu_assistant.html
# Its script and styles, served at /static (STATIC_DIR defaults to the folder next to api.py)
COPY voice-assistant/static ./static

# start.py copies the knowledge base from the Azure Files share (KB_SOURCE, mounted with
# uid/gid 10001 by deploy.yml) to local disk in the background, then runs the web service.
ENV KB_SOURCE=/mnt/vehicledata/vehicle_manuals_db \
    KB_PATH=/var/lib/yodha/kb \
    KB_READY_FILE=/var/lib/yodha/kb.ready \
    KB_FAILED_FILE=/var/lib/yodha/kb.failed

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
# No root at runtime: not for start-up, not for the service. start.py refuses to run as root.
# Numeric, so a runtime can verify it is non-root without resolving the name.
USER 10001:10001
CMD ["python", "start.py"]
