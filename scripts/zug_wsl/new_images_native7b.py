#!/usr/bin/env python3
"""Run the unchanged released native7B worker on a frozen Zug development cohort.

The worker owns CUDA admission and the shared card lock. This adapter serializes
views, verifies the existing worker's receipts, and resumes only valid outputs.
Launch through scripts/one_off/_gated_run.sh with 64 GiB admission.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from new_images import ROOT, WORK, sha, write

SOURCE = ROOT / "v2_data/geographic_predictor_improvement_20261021/tool_preview/modal_serving_source_20261022"
WORKER = SOURCE / "native7b_worker.py"
WEIGHTS = ROOT / "models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
CONTRACT = "dinov3-vit7b16-518-bf16-cls-l2-v1"


def weight_identity():
    stat = WEIGHTS.stat()
    return dict(path=str(WEIGHTS), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def validate(doc, view, binding):
    if (doc.get("schema") != "candidate-upload-native7b-v1" or doc.get("contract") != CONTRACT
            or doc.get("dim") != 4096 or doc.get("input_sha256") != view["input_sha256"]
            or doc.get("worker_sha256") != binding["source_sha256"]["native7b_worker.py"]
            or doc.get("query_code_sha256") != binding["source_sha256"]["native7b_query.py"]
            or doc.get("weights_identity") != binding["weights_identity"]
            or doc.get("device") != "cuda"):
        raise ValueError("Native worker receipt identity differs")
    admission = doc.get("admission") or {}
    if admission.get("uuid") != binding["card_uuid"]:
        raise ValueError("Native worker used another GPU admission")
    vector = np.asarray(doc.get("vector"), np.float32)
    if vector.shape != (4096,) or not np.isfinite(vector).all() or abs(np.linalg.norm(vector)-1) > 1e-4:
        raise ValueError("Native worker returned an invalid normalized descriptor")
    import hashlib
    if hashlib.sha256(vector.tobytes()).hexdigest() != doc.get("vector_sha256"):
        raise ValueError("Native vector checksum differs")
    return vector


def run(args):
    cohort = args.cohort
    prepared_path = cohort / "PREPARED.json"
    prepared = json.loads(prepared_path.read_text())
    if not prepared.get("complete") or prepared["contract"]["role"] != "development; not final blind test":
        raise ValueError("Expected the frozen development cohort")
    sys.path.insert(0, str(SOURCE))
    # Import only the registry; admission itself remains inside the unchanged worker.
    import gpu_admission
    binding = dict(adapter_sha256=sha(__file__), prepared_sha256=sha(prepared_path),
                   source_sha256={name: sha(SOURCE/name) for name in
                                  ("native7b_worker.py", "native7b_query.py", "gpu_admission.py")},
                   weights_identity=weight_identity(), card=args.card,
                   card_uuid=gpu_admission.CARDS[args.card]["uuid"], threads=args.threads,
                   python=sys.executable, contract=CONTRACT,
                   runtime={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "Pillow", "numpy")})
    folder = cohort / "native7b"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_file = folder / "BINDING.json"
        if contract_file.exists() and json.loads(contract_file.read_text()) != binding:
            raise ValueError("Native batch binding changed; use another development generation")
        if not contract_file.exists():
            write(contract_file, binding)
        records, vectors = [], []
        for view in prepared["views"]:
            source = Path(view["input_path"])
            if sha(source) != view["input_sha256"]:
                raise ValueError("Prepared image bytes changed")
            job = folder / view["view_key"]
            job.mkdir(exist_ok=True)
            target = job / "input.image"
            if target.exists() and sha(target) != view["input_sha256"]:
                raise ValueError("Native worker input differs from frozen cohort")
            if not target.exists():
                # Small immutable copy avoids changing provider assets or cohort crops.
                target.write_bytes(source.read_bytes())
            receipt = job / "native7b.json"
            started = time.monotonic()
            if not receipt.exists():
                env = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                           OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
                with (job / "execution.log").open("a") as log:
                    result = subprocess.run([sys.executable, str(WORKER), "--dir", str(job),
                                             "--device", "cuda", "--card", args.card,
                                             "--threads", str(args.threads)], env=env,
                                            stdout=log, stderr=subprocess.STDOUT, timeout=900)
                if result.returncode:
                    raise RuntimeError(f"Native worker failed; original input and execution log retained at {job}")
            doc = json.loads(receipt.read_text())
            vectors.append(validate(doc, view, binding))
            records.append(dict(view_key=view["view_key"], capture_key=view["capture_key"],
                                provider=view["provider"], provider_id=view["provider_id"], view=view["view"],
                                input_sha256=view["input_sha256"], role="development", e=view["e"], n=view["n"],
                                receipt_path=str(receipt.resolve()), receipt_sha256=sha(receipt),
                                forward_s=doc["forward_s"], peak_rss_gib=doc["peak_rss_gib"],
                                peak_vram_gib=doc["gpu"]["peak_vram_gib"]))
            print(json.dumps(dict(view=view["view_key"], status="complete", seconds=time.monotonic()-started)), flush=True)
        if weight_identity() != binding["weights_identity"]:
            raise ValueError("Native weights changed during the batch")
        for name, digest in binding["source_sha256"].items():
            if sha(SOURCE/name) != digest:
                raise ValueError("Native worker implementation changed during batch")
        pd.DataFrame(records).to_parquet(cohort / "native7b_views.parquet", index=False)
        np.save(cohort / "native7b_scores.npy", np.stack(vectors), allow_pickle=False)
        result = dict(complete=True, restricted=True, role="development", views=len(records),
                      captures=len({r["capture_key"] for r in records}), binding=binding,
                      outputs={name: sha(cohort/name) for name in ("native7b_views.parquet", "native7b_scores.npy")},
                      limitations=["The unchanged released BF16 GPU query worker is reused; bitwise identity to archived compiled/batched descriptors is not assumed.",
                                   "Weight identity follows the released worker's path/size/mtime contract; this batch does not rehash the full checkpoint.",
                                   "New captures remain a development cohort, not an independent final test."])
        write(cohort / "NATIVE7B_COMPLETE.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=WORK / "new_images/development001")
    parser.add_argument("--card", choices=("5090", "4090"), default="5090")
    parser.add_argument("--threads", type=int, choices=(2, 4), default=4)
    print(json.dumps(run(parser.parse_args()), indent=2))
