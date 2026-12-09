"""The deploy step that mounts the manuals share for uid 10001 (.github/scripts/aca_share_mount.py)."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, ".github", "scripts", "aca_share_mount.py")
_spec = importlib.util.spec_from_file_location("aca_share_mount", SCRIPT)
mount = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mount)


def app(*volumes):
    return {"id": "/subscriptions/x/resourceGroups/rg/providers/Microsoft.App/containerApps/a",
            "properties": {"template": {"revisionSuffix": "gh1-1", "containers": [{"name": "c"}],
                                        "volumes": list(volumes)}}}


SHARE = {"name": "vehicledata", "storageType": "AzureFile", "storageName": "manuals"}


def run(stdin, suffix="gh2-1-mnt"):
    return subprocess.run([sys.executable, SCRIPT, suffix], input=json.dumps(stdin), text=True,
                          capture_output=True, check=True).stdout


def test_sets_owner_and_read_only_modes_on_the_share():
    body = mount.patch_for(app(SHARE), "gh2-1-mnt")
    vol = body["properties"]["template"]["volumes"][0]
    assert vol["mountOptions"] == "uid=10001,gid=10001,dir_mode=0550,file_mode=0440"
    assert vol["storageName"] == "manuals" and vol["name"] == "vehicledata"


def test_patch_touches_only_volumes_and_uses_a_fresh_revision_suffix():
    body = mount.patch_for(app(SHARE), "gh2-1-mnt")
    assert set(body) == {"properties"} and set(body["properties"]) == {"template"}
    assert set(body["properties"]["template"]) == {"volumes", "revisionSuffix"}   # containers untouched
    assert body["properties"]["template"]["revisionSuffix"] == "gh2-1-mnt"        # not the live gh1-1


def test_keeps_other_mount_options_and_overrides_conflicting_ones():
    opts = mount.merged_options("nobrl, uid=0,cache=strict,file_mode=0777")
    assert opts == "nobrl,uid=10001,cache=strict,file_mode=0440,gid=10001,dir_mode=0550"


def test_no_patch_when_already_mounted_for_the_service_user():
    done = dict(SHARE, mountOptions="uid=10001,gid=10001,dir_mode=0550,file_mode=0440")
    assert mount.patch_for(app(done), "x") is None
    assert run(app(done)) == ""


@pytest.mark.parametrize("volume", [{"name": "tmp", "storageType": "EmptyDir"},
                                    {"name": "nfs", "storageType": "NfsAzureFile", "storageName": "n"}])
def test_other_volume_types_are_left_alone(volume):
    body = mount.patch_for(app(SHARE, volume), "s")
    assert body["properties"]["template"]["volumes"][1] == volume


def test_cli_prints_the_patch_and_is_silent_without_a_share():
    assert json.loads(run(app(SHARE)))["properties"]["template"]["volumes"][0]["mountOptions"].startswith("uid=10001")
    assert run(app({"name": "tmp", "storageType": "EmptyDir"})) == ""
    assert run({"properties": {}}) == ""


def test_cli_requires_a_revision_suffix():
    r = subprocess.run([sys.executable, SCRIPT], input="{}", text=True, capture_output=True)
    assert r.returncode != 0 and "usage" in r.stderr


def test_uid_matches_the_image_user():
    dockerfile = open(os.path.join(ROOT, "voice-assistant", "Dockerfile")).read()
    assert f"USER {mount.SERVICE_UID}:{mount.SERVICE_GID}" in dockerfile
    assert f"--uid {mount.SERVICE_UID}" in dockerfile
