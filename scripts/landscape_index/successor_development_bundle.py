#!/usr/bin/env python3
"""Create an immutable development-only national serving successor for a new upload profile contract.

This never exports models, reads sealed final data, changes a candidate service, or
updates the parent bundle. All predictive settings and source bindings are copied
exactly; only bundle identity, local copied-file paths, and the live-profile
contract differ. A currently encoded sample must pass the new contract.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from datetime import datetime, timezone


FILES = {"flow": "flow.pt", "fallback_raw": "fallback_raw.pt", "normalization": "NORMALIZATION.npz"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    p = Path(path)
    with p.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def make_successor(parent, destination, code_root, sample_dir):
    parent, destination, code_root, sample_dir = map(Path, (parent, destination, code_root, sample_dir))
    if not parent.is_dir() or destination.exists() or destination.parent.resolve() != parent.parent.resolve():
        raise ValueError("Expected a new sibling of an existing serving bundle")
    if not destination.name.startswith("national-development-profile-v3-"):
        raise ValueError("Successor name must identify a versioned development profile")
    original_path = parent / "NATIONAL_GENERATION.json"
    original = json.loads(original_path.read_text())
    if (original.get("kind") != "development" or original.get("calibration") is not None
            or original.get("final") is not None or original.get("promotion", "").startswith("live")):
        raise ValueError("Only an uncalibrated, unpromoted development bundle may be succeeded")
    if set(original.get("files", {})) != set(FILES):
        raise ValueError("Development bundle file set differs")
    for key, name in FILES.items():
        bound = original["files"][key]
        path = parent / name
        if Path(bound["path"]) != path or sha(path) != bound["sha256"]:
            raise ValueError(f"Parent {key} file differs from its manifest")

    sys.path.insert(0, str(code_root.resolve()))
    import profile_contract as PC
    if Path(PC.__file__).resolve() != (code_root / "profile_contract.py").resolve():
        raise ValueError("The profile-contract implementation differs from the requested source")
    new_contract = PC.current_contract()
    old_contract = original["profile_contract"]
    if (any(new_contract[k] != old_contract[k] for k in
            ("worker_sha256", "query_encoder_sha256", "model"))
            or old_contract["live_contract"] != "national-upload-cpu-rgb-v2"
            or new_contract["live_contract"] != "national-upload-cpu-rgb-v3-cell-directions"
            or new_contract["live_provenance_sha256"] == old_contract["live_provenance_sha256"]):
        raise ValueError("Change exceeds the expected v2-to-v3 upload profile contract")
    result_path = sample_dir / "result.json"
    sidecar_path = sample_dir / "profile_provenance.json"
    sample_hash, sidecar_hash = sha(result_path), sha(sidecar_path)
    result = json.loads(result_path.read_text())
    if (PC.mismatch(old_contract, sample_dir, result, True)
            != "cached profile was produced under a different live encoder, asset set or runtime"
            or PC.mismatch(new_contract, sample_dir, result, True) is not None):
        raise ValueError("Observed upload does not prove the old-to-new contract transition")
    if len(result.get("cell_directions") or []) != 8:
        raise ValueError("Observed upload lacks the v3 direction-cell payload")

    need = sum((parent / name).stat().st_size for name in FILES.values())
    if shutil.disk_usage(destination.parent).free - need < 100 * 2**30:
        raise ValueError("Successor would breach the EXTERNAL_2 free-space floor")
    successor = copy.deepcopy(original)
    successor["generation_id"] = destination.name
    successor["created_at"] = datetime.now(timezone.utc).isoformat()
    successor["profile_contract"] = new_contract
    for key, name in FILES.items():
        successor["files"][key]["path"] = str(destination / name)
    # The parent is a frozen development identity, not a scientific evaluation
    # generation. Explicitly retain its uncalibrated scope and promotion policy.
    successor["parent_development_bundle"] = dict(path=str(parent),
        manifest_sha256=sha(original_path), reason="v3 uploaded-photo cell directions")

    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        for key, name in FILES.items():
            dst = temp / name
            shutil.copy2(parent / name, dst)
            if sha(dst) != original["files"][key]["sha256"]:
                raise ValueError(f"Copied {key} differs from the parent")
            with dst.open("rb") as f:
                os.fsync(f.fileno())
        atomic_json(temp / "NATIONAL_GENERATION.json", successor)
        allowed = {"generation_id", "created_at", "profile_contract", "files", "parent_development_bundle"}
        if {k for k in successor if successor[k] != original.get(k)} != allowed:
            raise ValueError("Successor changed an unapproved prediction setting")
        for key in FILES:
            unchanged = {k: v for k, v in successor["files"][key].items() if k != "path"}
            prior = {k: v for k, v in original["files"][key].items() if k != "path"}
            if unchanged != prior:
                raise ValueError(f"Successor changed {key} provenance beyond its path")
        receipt = dict(schema="national-development-profile-successor-v1", parent=str(parent),
                       parent_manifest_sha256=sha(original_path), destination=str(destination),
                       successor_manifest_sha256=sha(temp / "NATIONAL_GENERATION.json"),
                       parent_profile_contract=old_contract, successor_profile_contract=new_contract,
                       sample_result_sha256=sample_hash, sample_sidecar_sha256=sidecar_hash,
                       changes=sorted(allowed), copied_files={key: original["files"][key]["sha256"] for key in FILES},
                       status="development only; no calibration, final test or live promotion")
        if (sha(original_path) != receipt["parent_manifest_sha256"]
                or sha(result_path) != sample_hash or sha(sidecar_path) != sidecar_hash
                or destination.exists()):
            raise ValueError("Parent, sample or destination changed during successor construction")
        atomic_json(temp / "BUNDLE_SUCCESSION.json", receipt)
        os.rename(temp, destination)
        return receipt
    except BaseException:
        shutil.rmtree(temp)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parent", type=Path, required=True)
    ap.add_argument("--destination", type=Path, required=True)
    ap.add_argument("--code-root", type=Path, required=True)
    ap.add_argument("--sample-dir", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(make_successor(a.parent, a.destination, a.code_root, a.sample_dir), indent=2))


if __name__ == "__main__":
    main()
