FROM python:3.11-slim

# Unprivileged account the service runs as, and the path api.py expects for the HTML file.
RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin yodha \
 && mkdir -p /home/azureuser

WORKDIR /app

# Model cache in a location the unprivileged user can read (the default is /root/.cache).
ENV HF_HOME=/opt/hf-cache \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY voice-assistant/requirements.txt .
# CPU-only PyTorch first: the default wheel pulls ~2 GB of CUDA libraries this service never
# uses (no GPU on Container Apps). Smaller image = faster builds, pulls and cold starts.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model so it's baked into the image.
# TRANSFORMERS_OFFLINE=1 is set at runtime — without this the model
# can't be fetched and the RAG pipeline stays disabled.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')" \
 && chmod -R a+rX /opt/hf-cache

# App code
COPY voice-assistant/api.py voice-assistant/auth.py voice-assistant/start.py voice-assistant/vehicles.py ./

# HTML served at /assistant — path hardcoded in api.py
COPY voice-assistant/telugu_assistant.html /home/azureuser/telugu_assistant.html
# Its script and styles, served at /static (STATIC_DIR defaults to the folder next to api.py)
COPY voice-assistant/static ./static

# start.py runs briefly as root only to copy the knowledge base from the Azure Files share
# (KB_SOURCE) to local disk, owned by yodha; the web service itself runs as yodha (uid 10001).
ENV KB_SOURCE=/mnt/vehicledata/vehicle_manuals_db \
    KB_PATH=/var/lib/yodha/kb \
    KB_READY_FILE=/var/lib/yodha/kb.ready \
    KB_FAILED_FILE=/var/lib/yodha/kb.failed

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
CMD ["python", "start.py"]
