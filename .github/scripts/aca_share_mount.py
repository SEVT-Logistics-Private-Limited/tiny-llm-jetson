"""Compute the Container Apps patch that lets the service user read the manuals share.

The image runs as uid/gid 10001 and never as root, so the Azure Files (SMB) volume must be
mounted with that owner. Reads `az containerapp show --output json` on stdin and prints a JSON
Merge Patch body for the app, or nothing when every Azure Files volume already has the options.

    az containerapp show ... --output json | python aca_share_mount.py <revision-suffix>

Only the options this service needs are set; any others on the volume (nobrl, ...) are kept.
The patch carries a fresh revision suffix: a template change makes a new revision, and the
suffix of the running one is already taken.
"""
import json
import sys

SERVICE_UID = SERVICE_GID = 10001
REQUIRED = {"uid": str(SERVICE_UID), "gid": str(SERVICE_GID), "dir_mode": "0550", "file_mode": "0440"}


def merged_options(current):
    """Return the mount option string with REQUIRED set, keeping every other option in order."""
    options = {}
    for part in (current or "").split(","):
        part = part.strip()
        if part:
            key, _, value = part.partition("=")
            options[key.strip()] = value.strip() if _ else None
    options.update(REQUIRED)
    return ",".join(k if v is None else f"{k}={v}" for k, v in options.items())


def patch_for(app, revision_suffix):
    """The merge-patch body, or None when nothing needs to change."""
    template = (app.get("properties") or {}).get("template") or {}
    volumes = template.get("volumes") or []
    changed = False
    patched = []
    for volume in volumes:
        volume = dict(volume)
        if volume.get("storageType") == "AzureFile":
            options = merged_options(volume.get("mountOptions"))
            if options != volume.get("mountOptions"):
                volume["mountOptions"] = options
                changed = True
        patched.append(volume)
    if not changed:
        return None
    # Merge patch: objects merge, arrays are replaced, so the full volume list is sent.
    return {"properties": {"template": {"revisionSuffix": revision_suffix, "volumes": patched}}}


def main(argv):
    if len(argv) != 2 or not argv[1]:
        sys.exit("usage: aca_share_mount.py <revision-suffix>  (app JSON on stdin)")
    app = json.load(sys.stdin)
    if not any(v.get("storageType") == "AzureFile"
               for v in ((app.get("properties") or {}).get("template") or {}).get("volumes") or []):
        print("aca_share_mount: the app has no Azure Files volume; nothing to change", file=sys.stderr)
        return
    body = patch_for(app, argv[1])
    if body:
        print(json.dumps(body))


if __name__ == "__main__":
    main(sys.argv)
