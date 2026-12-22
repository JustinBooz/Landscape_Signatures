#!/usr/bin/env python3
"""Same t05 F3 instrument, bounded at five directions for timely photo review."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
sys.path.insert(0, str(GP))
import s32_axis_discovery as S  # noqa: E402
import s38_environment_axes as E  # noqa: E402

SOURCE = GP / "outputs_v2_vitl_iso/f3_landscape_content_t05_n05_20260924"
BASE = GP / "outputs_v2_vitl_iso/f3_landscape_content_t05_prefix5_20260924"
SPEC = ROOT / "v2/f3_t05_prefix_fallback_20260924.md"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    prepared = json.loads((SOURCE / "prepared.json").read_text())
    assert prepared["complete"] and prepared["threshold"] == .05 and prepared["night_threshold"] == .05
    for name, digest in prepared["products"].items():
        assert sha(SOURCE / name) == digest
    assert S.marker_valid()
    cert = json.loads(Path(E.MARKER).read_text())
    assert cert.get("gpu_certified") and all(cert.get(k) == v for k, v in E.module_shas().items())
    E.S32_DEVICE = "cuda"
    E.use_gpu_null(True)
    BASE.mkdir(exist_ok=True)
    for name in ("prepared.json", *prepared["products"]):
        link = BASE / name
        origin = SOURCE / name
        if link.exists() or link.is_symlink():
            assert link.is_symlink() and link.resolve() == origin.resolve()
        else:
            link.symlink_to(origin)
    dest = BASE / "iso"
    dest.mkdir(exist_ok=True)
    complete = dest / "complete.json"
    if complete.exists():
        old = json.loads(complete.read_text())
        assert old["complete"] and old["prepared_sha256"] == sha(BASE / "prepared.json")
        for name, digest in old["products"].items():
            assert sha(dest / name) == digest
        print("verified bounded prefix", flush=True)
        return
    keep = np.load(BASE / "eligible.npy")
    blocks = np.load(BASE / "blocks.npy")[keep]
    names = ("iso", "aim_v2", "vjepa2_v2")
    views = [np.load(BASE / f"{name}.npy", mmap_mode="r")[keep] for name in names]
    assert len(blocks) == prepared["eligible"] and all(len(x) == len(blocks) for x in views)
    k, axes, report = S.discover(views, blocks, ranks=(128, 256, 512), n_perm=100,
        cos_bar=.8, pair_floor=.3, seed=20260824, max_k=5, progress=True)
    for name, view, axis in zip(names, views, axes):
        np.savez(dest / f"{name}_axes.npz", basis=axis, mean=view.mean(0, dtype=np.float64))
    report.update(frame="F3-L/content-t05-bounded-prefix", anchor="iso",
                  peers="unfiltered AIM/V-JEPA2 on the same eligible scenes",
                  eligible=int(keep.sum()), tunnel_threshold=.05, night_threshold=.05,
                  bounded_prefix=5, full_numerical_k_unknown=True,
                  null_backend="existing s38 certified strict-fp32 GPU implementation")
    save(dest / "discovery_report.json", report)
    save(complete, dict(complete=True, prepared_sha256=sha(BASE / "prepared.json"),
        bounded_prefix=5, full_numerical_k_unknown=True,
        specification_sha256=sha(SPEC), script_sha256=sha(__file__),
        products={path.name: sha(path) for path in dest.iterdir() if path.suffix in (".npz", ".json")}))
    print("bounded t05 prefix complete", k, flush=True)


if __name__ == "__main__":
    main()
