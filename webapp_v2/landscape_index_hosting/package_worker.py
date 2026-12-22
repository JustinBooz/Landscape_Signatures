"""Explicitly add the reviewed Pages gateway to an already-built site package.

This never publishes anything. The public switch and shared secret must be set
in Cloudflare Pages only after the backend and release have passed review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_STAGE = HERE.parents[1] / "v2_data/cloudflare_main_v2_20261008"


def package(stage: Path) -> dict:
    stage = stage.resolve()
    if not (stage / "index.html").is_file() or not (stage / "site.js").is_file():
        raise ValueError("Build the public v2 site before adding its API gateway")
    source = HERE / "pages_worker.mjs"
    target = stage / "_worker.js"
    shutil.copyfile(source, target)
    return {
        "schema": "landscape-index-pages-gateway-package-v1",
        "stage": str(stage),
        "worker_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "index_sha256": hashlib.sha256((stage / "index.html").read_bytes()).hexdigest(),
        "site_js_sha256": hashlib.sha256((stage / "site.js").read_bytes()).hexdigest(),
        "public_enabled_by_default": False,
        "deployed": False,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    args = p.parse_args()
    print(json.dumps(package(args.stage), indent=2))


if __name__ == "__main__":
    main()
