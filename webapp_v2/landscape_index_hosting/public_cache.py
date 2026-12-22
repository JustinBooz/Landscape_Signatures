"""Provision and expire only a dedicated, disposable public upload cache.

Never run against the research corpus, the live Index cache or the development
candidate. Pruning is dry-run by default and requires the public service to be
stopped so its in-memory upload identities cannot outlive removed directories.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

PUBLIC_CACHE = Path("/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/public_upload_cache")
MARKER = "PUBLIC_UPLOAD_CACHE.json"
SERVICE = "gp-landscape-index-public.service"
TERMINAL = {"complete", "unsupported", "failed"}


def provision(root: Path):
    if root.is_symlink():
        raise ValueError("The public cache must not be a symlink")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = root / MARKER
    if marker.exists():
        if json.loads(marker.read_text()).get("cache") != str(root.resolve()):
            raise ValueError("Public-cache identity mismatch")
        return
    if list(root.iterdir()):
        raise ValueError("The dedicated public cache must be empty at provisioning")
    marker.write_text(json.dumps({"schema": "landscape-index-public-cache-v1", "cache": str(root.resolve()),
                                  "retention_hours": 72, "created_utc_s": time.time()}) + "\n")
    os.chmod(marker, 0o600)


def expired_uploads(root: Path, now: float | None = None):
    if root.is_symlink():
        raise ValueError("The public cache must not be a symlink")
    root = root.resolve(strict=True)
    marker = root / MARKER
    identity = json.loads(marker.read_text())
    if identity.get("schema") != "landscape-index-public-cache-v1" or identity.get("cache") != str(root):
        raise ValueError("Not an isolated public upload cache")
    now = time.time() if now is None else now
    uploads = root / "uploads"
    if not uploads.exists():
        return []
    if uploads.is_symlink() or not uploads.is_dir():
        raise ValueError("Invalid public uploads directory")
    selected = []
    for folder in uploads.iterdir():
        if folder.is_symlink() or not folder.is_dir() or not re.fullmatch(r"[0-9a-f]{32}", folder.name):
            continue
        status = folder / "status.json"
        request = folder / "request.json"
        if status.is_symlink() or request.is_symlink() or not status.is_file() or not request.is_file():
            continue
        s = json.loads(status.read_text())
        r = json.loads(request.read_text())
        if s.get("status") not in TERMINAL or s.get("id") != folder.name or r.get("id") != folder.name:
            continue
        if not isinstance(r.get("created"), (int, float)) or now - float(r["created"]) < 72 * 3600:
            continue
        native = folder / "native_status.json"
        if native.exists():
            if native.is_symlink() or json.loads(native.read_text()).get("status") in {"queued", "running"}:
                continue
        selected.append(folder)
    return selected


def service_active() -> bool:
    result = subprocess.run(["systemctl", "--user", "is-active", "--quiet", SERVICE], check=False)
    return result.returncode == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("provision", "prune"))
    p.add_argument("--apply", action="store_true", help="Remove expired upload directories; default is a dry run")
    args = p.parse_args()
    if not os.path.ismount("/media/jubooz/EXTERNAL_2"):
        p.error("EXTERNAL_2 is not mounted")
    if args.operation == "provision":
        provision(PUBLIC_CACHE)
        print("Dedicated public cache verified")
        return
    folders = expired_uploads(PUBLIC_CACHE)
    if args.apply:
        if service_active():
            p.error(f"Stop {SERVICE} before pruning, then restart it")
        for folder in folders:
            shutil.rmtree(folder)
    print(json.dumps({"expired_uploads": len(folders), "removed": len(folders) if args.apply else 0,
                      "retention_hours": 72, "service_active": service_active()}))


if __name__ == "__main__":
    main()
