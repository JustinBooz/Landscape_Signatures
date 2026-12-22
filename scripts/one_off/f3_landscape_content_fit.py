#!/usr/bin/env python3
"""Caption-free scene eligibility for a new landscape-focused F3 primary fit."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from f3_landscape_anchor import GP, OUT as PRIOR, ROOT, identity, save_receipt, sha

sys.path.insert(0, str(GP))
import s32_axis_discovery as S

BASE = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924"
CONTEXT = PRIOR / "semantic_counterexamples/corpus_context"
SPEC = ROOT / "v2/f3_landscape_content_eligibility_20260924.md"
THRESHOLD = 0.08
NIGHT_THRESHOLD = 0.05
PRODUCTS = ["iso.npy", "aim_v2.npy", "vjepa2_v2.npy", "blocks.npy", "alignment.parquet"]


def prepare():
    old = json.loads((PRIOR / "prepared.json").read_text())
    assert old["complete"] and old["eligible"] > 0
    for name, expected in old["products"].items():
        assert sha(PRIOR / name) == expected, name
    for path, expected in old["inputs"].items():
        assert sha(path) == expected, path
    for path, expected in old["large_inputs"].items():
        assert identity(path) == expected, path
    context = json.loads((CONTEXT / "complete.json").read_text())
    assert context["complete"] and context["rows"] == 16_576_564
    assert sha(CONTEXT / "scores.npy") == context["scores_sha256"]
    BASE.mkdir(parents=True, exist_ok=True)
    for name in PRODUCTS:
        link = BASE / name
        source = PRIOR / name
        if link.is_symlink():
            assert link.resolve() == source.resolve()
        else:
            assert not link.exists(), link
            link.symlink_to(source)
    alignment = pd.read_parquet(BASE / "alignment.parquet", columns=["global_index_7b_v2"])
    rows = alignment.global_index_7b_v2.to_numpy(np.int64)
    original = np.load(PRIOR / "eligible.npy")
    context_scores = np.load(CONTEXT / "scores.npy", mmap_mode="r")[rows]
    mass, night = context_scores[:, 0], context_scores[:, 1]
    assert len(rows) == len(original) == old["aligned"]
    keep = original & np.isfinite(mass) & np.isfinite(night) & (mass < THRESHOLD) & (night < NIGHT_THRESHOLD)
    assert 0 < keep.sum() < original.sum()
    eligible_path = BASE / "eligible.npy"
    if eligible_path.exists():
        assert np.array_equal(np.load(eligible_path), keep)
    else:
        np.save(eligible_path, keep)
    receipt = dict(
        complete=True, aligned=len(rows), eligible=int(keep.sum()),
        excluded_original=int((~original).sum()),
        quarantined_from_original_eligible=int((original & ~keep).sum()),
        quarantined_tunnel=int((original & np.isfinite(mass) & (mass >= THRESHOLD)).sum()),
        quarantined_night_with_low_tunnel=int((original & np.isfinite(mass) & (mass < THRESHOLD) & np.isfinite(night) & (night >= NIGHT_THRESHOLD)).sum()),
        threshold=THRESHOLD, night_threshold=NIGHT_THRESHOLD,
        policy="F3 fitting uses only scenes with defined tunnel mass <0.08 and night mass <0.05; other images remain in the corpus for descriptive scoring and audit",
        products={name: old["products"][name] for name in PRODUCTS} | {"eligible.npy": sha(eligible_path)},
        large_inputs=old["large_inputs"],
        inputs={str(p): sha(p) for p in [PRIOR / "prepared.json", CONTEXT / "complete.json", SPEC, Path(__file__)]},
        peer_filtering="AIM and V-JEPA2 are unfiltered embeddings, but the identical scene-eligibility mask is applied to all three fit views",
        tunnel_filter="293 supported tunnel-evidence atoms excluded from primary ViT-L; high tunnel/night-exposure scenes quarantined from all fit views",
        prior_prepared_sha256=sha(PRIOR / "prepared.json"),
        context_scores_sha256=context["scores_sha256"],
    )
    target = BASE / "prepared.json"
    if target.exists():
        assert json.loads(target.read_text()) == receipt, "Stale content-fit preparation"
    else:
        save_receipt(target, receipt)
    print(json.dumps({k: receipt[k] for k in ["aligned", "eligible", "excluded_original", "quarantined_from_original_eligible", "quarantined_tunnel", "quarantined_night_with_low_tunnel", "threshold", "night_threshold"]}, indent=2), flush=True)


def verify():
    receipt = json.loads((BASE / "prepared.json").read_text())
    assert receipt["complete"] and receipt["threshold"] == THRESHOLD and receipt["night_threshold"] == NIGHT_THRESHOLD
    for name, expected in receipt["products"].items():
        assert sha(BASE / name) == expected, name
    for path, expected in receipt["large_inputs"].items():
        assert identity(path) == expected, path
    for path, expected in receipt["inputs"].items():
        assert sha(path) == expected, path
    return receipt


def derive():
    receipt = verify()
    assert S.marker_valid(), "s32 certificate stale"
    import s38_environment_axes as E
    cert = json.loads(Path(E.MARKER).read_text())
    assert cert.get("gpu_certified") and all(cert.get(k) == v for k, v in E.module_shas().items())
    E.S32_DEVICE = "cuda"
    E.use_gpu_null(True)
    dest = BASE / "iso"
    dest.mkdir(exist_ok=True)
    if (dest / "complete.json").exists():
        done = json.loads((dest / "complete.json").read_text())
        assert done["prepared_sha256"] == sha(BASE / "prepared.json")
        for name, expected in done["products"].items():
            assert sha(dest / name) == expected, name
        print("Verified completed content-eligible primary fit", flush=True)
        return
    keep = np.load(BASE / "eligible.npy")
    blocks = np.load(BASE / "blocks.npy")[keep]
    names = ["iso", "aim_v2", "vjepa2_v2"]
    views = [np.load(BASE / f"{name}.npy", mmap_mode="r")[keep] for name in names]
    assert all(len(view) == receipt["eligible"] for view in views)
    k, axes, report = S.discover(
        views, blocks, ranks=(128, 256, 512), n_perm=100,
        cos_bar=.8, pair_floor=.3, seed=20260824, max_k=128, progress=True)
    for name, view, axis in zip(names, views, axes):
        np.savez(dest / f"{name}_axes.npz", basis=axis, mean=view.mean(0, dtype=np.float64))
    report.update(frame="F3-L/content-eligible", anchor="iso", peers="unfiltered AIM/V-JEPA2 on the same eligible scenes",
                  eligible=int(keep.sum()), tunnel_threshold=THRESHOLD, night_threshold=NIGHT_THRESHOLD,
                  null_backend="existing s38 certified strict-fp32 GPU implementation")
    save_receipt(dest / "discovery_report.json", report)
    save_receipt(dest / "complete.json", dict(complete=True, prepared_sha256=sha(BASE / "prepared.json"),
                                              products={p.name: sha(p) for p in dest.iterdir() if p.suffix in [".npz", ".json"]}))
    print("Content-eligible F3 primary numerical fit complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "derive", "verify"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "derive":
        derive()
    else:
        print(json.dumps({k: v for k, v in verify().items() if k not in ["products", "inputs", "large_inputs"]}, indent=2))
