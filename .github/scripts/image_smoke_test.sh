#!/usr/bin/env bash
# Runs the production image the strictest way it must work: as its own non-root user, with a
# read-only root filesystem, no Linux capabilities, no privilege escalation and no network.
# Checks that it serves, loads a real (tiny) knowledge base from a read-only share, runs as
# uid 10001, and refuses to start as root.
#
#   .github/scripts/image_smoke_test.sh <image>
set -euo pipefail
IMAGE="${1:?usage: image_smoke_test.sh <image>}"
WORK="$(mktemp -d)"
NAME="yodha-smoke-$$"
cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  # The fixture's contents belong to uid 10001 with read-only modes (the folder itself is
  # ours): reopen them from a container first. Cleanup never changes the test's result.
  if [ -d "$WORK/share" ]; then
    docker run --rm --network none -v "$WORK/share:/out" "$IMAGE" \
      find /out -mindepth 1 -exec chmod 0777 {} + >/dev/null 2>&1 || true
  fi
  rm -rf "$WORK" || echo "::warning::could not remove $WORK"
}
trap cleanup EXIT
fail() {
  echo "::error::$*"
  docker logs "$NAME" 2>&1 | grep -v '"GET /' | tail -40 || true   # not the health polls
  exit 1
}

# 1. The image's declared user.
user="$(docker inspect --format '{{.Config.User}}' "$IMAGE")"
[ "$user" = "10001:10001" ] || fail "image USER is '$user', expected 10001:10001"

# 2. A tiny knowledge base, written by the image's own chromadb, then served read-only with
# the modes production mounts the share with (deploy.yml: dir_mode=0550, file_mode=0440).
mkdir -m 0777 "$WORK/share"
docker run --rm --network none -v "$WORK/share:/out" "$IMAGE" python -c "
import chromadb, os
c = chromadb.PersistentClient(path='/out')
c.get_or_create_collection('vehicle_manuals').add(ids=['1'], documents=['engine oil'], embeddings=[[0.1] * 384])
del c
for root, dirs, files in os.walk('/out'):
    for name in dirs:
        os.chmod(os.path.join(root, name), 0o550)
    for name in files:
        os.chmod(os.path.join(root, name), 0o440)
"

# 3. Run it hardened. /tmp and /var/lib/yodha are the only writable paths.
docker run -d --name "$NAME" \
  --read-only --tmpfs /tmp --tmpfs /var/lib/yodha:uid=10001,gid=10001,mode=0750 \
  --cap-drop ALL --security-opt no-new-privileges \
  --network none \
  -e GEMINI_API_KEY=smoke-test -e YODHA_AUTH_SECRET="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')" \
  -v "$WORK/share:/mnt/vehicledata/vehicle_manuals_db:ro" \
  "$IMAGE" >/dev/null

status=""
for _ in $(seq 1 90); do
  status="$(docker exec "$NAME" python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/', timeout=3).read().decode())" 2>/dev/null || true)"
  case "$status" in *'"kb":"loaded"'*) break;; esac
  [ "$(docker inspect --format '{{.State.Running}}' "$NAME")" = "true" ] || fail "container exited"
  sleep 2
done
case "$status" in *'"kb":"loaded"'*) echo "serving, knowledge base loaded: $status";; *) fail "knowledge base not loaded: $status";; esac

# 4. Every process in the container is uid 10001.
uids="$(docker exec "$NAME" sh -c 'for p in /proc/[0-9]*; do stat -c %u "$p"; done' | sort -u | tr '\n' ' ')"
[ "$uids" = "10001 " ] || fail "processes running as uids: $uids"
echo "all processes run as uid 10001"

# 5. Forced to root, it refuses to start.
if out="$(docker run --rm --network none --user 0 "$IMAGE" 2>&1)"; then fail "started as root: $out"; fi
case "$out" in *"refusing to run as root"*) echo "refuses to run as root";; *) fail "unexpected output as root: $out";; esac
