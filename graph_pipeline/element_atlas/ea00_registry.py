#!/usr/bin/env python
"""ea00 — resolve the registration against disk: which inputs / layers exist,
their vintages and row counts, the code sha. Writes <atlas>/registration.json.
Idempotent; re-run refreshes the resolution (cheap). Never fabricates a layer."""
from __future__ import annotations
import argparse
import json
import os

from ea_common import REPO, atlas_dir, code_sha1, load_registration, log

STEP = "ea00"


def _stat(p):
    return {"path": p, "exists": os.path.exists(p),
            "bytes": os.path.getsize(p) if os.path.exists(p) else None}


def resolve(variant, reg):
    from interrogation import io as iio
    out = iio.out_dir(variant)
    idir = os.path.join(out, "interrogation")
    d = reg["dictionary"]
    stem = f"sae_{d['tag']}_m{d['dict_size']}_k{d['k']}"
    res = {"variant": variant, "code_sha1": code_sha1(),
           "registration_status": reg["status"],
           "inputs": {
               "codes": _stat(os.path.join(idir, f"{stem}_codes.npz")),
               "atoms": _stat(os.path.join(idir, f"{stem}_atoms.npy")),
               "feature_stats": _stat(os.path.join(idir, f"{stem}_feature_stats.parquet")),
               "selector": _stat(os.path.join(idir, reg["corpus_selector"])),
               "manifest": _stat(iio.manifest_path(variant)),
               "alignment": _stat(os.path.join(out, "cross_variant_alignment.parquet")),
               "variety_sites": _stat(os.path.join(out, "variety_field", d["tag"],
                                                   "variety_field_sites.parquet")),
               "cluster_labels": _stat(os.path.join(out, "cluster_labels_leiden.parquet")),
               "cross_paradigm": _stat(os.path.join(out, "cross_paradigm_support.parquet")),
               "caption_terms": _stat(os.path.join(REPO, "v2_data", "caption_campaign",
                                                   "caption_terms_cache.parquet")),
               "caption_frames": _stat(os.path.join(REPO, "v2_data", "caption_campaign",
                                                    "frames.parquet")),
               "caption_images": _stat(os.path.join(REPO, "v2_data", "caption_campaign",
                                                    "images_manifest.parquet")),
               "ch_border": _stat(os.path.join(REPO, "geodata", "switzerland.geojson")),
           },
           "matches": {}, "layers": {}}
    for pv in reg["partner_variants"]:
        p = os.path.join(idir, f"sae_crossmodel_match_{variant}_{pv}.json")
        res["matches"][pv] = _stat(p)
    for name, L in reg["layers"].items():
        src = L["source"]
        if src.startswith("outputs/"):
            path = os.path.join(out, src[len("outputs/"):])
        elif "..." in src:
            path = os.path.join(REPO, "geodata/LABES/labes_all_social_indicators_23_24_25_"
                                "27_29_30_neu16_neu17_neu18_neu20_neu22_neu23/LABES_Rep_2020.csv")
        else:
            path = os.path.join(REPO, src)
        st = _stat(path)
        st.update({"field": L["field"], "vintage": L.get("vintage"),
                   "declared_status": L["status"],
                   "resolved_status": "on_disk" if st["exists"] else "ABSENT",
                   "note": L.get("note")})
        res["layers"][name] = st
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    a = ap.parse_args()
    reg = load_registration()
    variant = a.variant or reg["anchor_variant"]
    res = resolve(variant, reg)
    res["registration"] = reg
    out = os.path.join(atlas_dir(variant), "registration.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    absent = [k for k, v in res["layers"].items() if v["resolved_status"] == "ABSENT"]
    missing = [k for k, v in res["inputs"].items() if not v["exists"]]
    log(STEP, f"registration {reg['status']} v{reg['version']} -> {out}")
    log(STEP, f"inputs missing: {missing or 'none'}; layers ABSENT (reported, never "
              f"fabricated): {absent or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
