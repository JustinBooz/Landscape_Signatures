#!/usr/bin/env python3
"""Export existing exact temporal scores for approved construction panoramas.

No model inference, image decoding or national scan. All recipes are explicitly
separate sensitivities; the registered corpus-crop primary is not replaced.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from human_study_set_assets_20261014 import ROOT, BASE, bind, load, require, save_json, sha

OUT = ROOT / "outputs/human_study_20261001/set_design_10_20261013/temporal"
PD = Path("/media/jubooz/DISK_4/human_study_panel_design_20261009")
RECIPES = ("corpus_crop", "horizontal_cube", "full_sphere")


def run(out):
    start = time.time(); inputs = {}
    assets = load(BASE / "sets_10images/ASSETS.json", inputs)
    audit = load(out / "CONSTRUCTION_PHOTO_AUDIT.json", inputs)
    approved = audit["approved_pair_ids"]
    require(len(approved) == 3 and len(set(approved)) == 3, "Expected three exact approved construction pairs")
    pairs = {p["pair_id"]:p for p in assets["temporal_pairs"]}
    pairs = [pairs[p] for p in approved]
    endpoints = {e["profile_row"]:e for e in assets["temporal_endpoints"]}
    rows = sorted({p[k] for p in pairs for k in ("before_row","after_row")})
    require(len(rows) == 6,"Construction endpoints unexpectedly repeat")
    manifest = load(PD / "sphere_faces/temporal_manifest.json", inputs)
    by_scene = {r["scene_id"]:r for r in manifest["records"]}
    binding_path = PD / "sphere_scores/INPUTS.json"
    binding = load(binding_path, inputs)
    axes_path = next(Path(p) for p in assets["inputs"] if p.endswith("/axes.npz"))
    inputs[str(axes_path)] = bind(axes_path)
    require(inputs[str(axes_path)]["sha256"] == binding["axes_sha256"] == assets["inputs"][str(axes_path)]["sha256"],"Axes binding changed")
    require(not binding["coordinates_used"], "Image profiles unexpectedly use coordinates")
    with np.load(axes_path) as z:
        Vq = z["scene_V"][2048:,:].astype(np.float64)
        mq = z["scene_mean"][2048:].astype(np.float64)
    baseline_path = Path(assets["arrays"]["profiles.npy"]["path"])
    inputs[str(baseline_path)] = bind(baseline_path)
    require(inputs[str(baseline_path)]["sha256"] == assets["arrays"]["profiles.npy"]["sha256"], "Baseline profiles changed")
    baseline = np.load(baseline_path,mmap_mode="r")
    profiles = {r:[] for r in RECIPES}; metadata = []
    for array_row,row in enumerate(rows):
        e = endpoints[row]; m = by_scene[e["scene_id"]]
        require(m["binding"]["recipe_sha256"] == binding["sphere_recipe_sha256"], "Sphere recipe mismatch")
        require(m["binding"]["panorama_sha256"] == e["panorama"]["source_sha256"], "Panorama identity mismatch")
        score_path = PD / "sphere_scores" / (m["asset_key"]+".npz")
        meta_path = score_path.with_suffix(".json")
        receipt = load(meta_path,inputs); inputs[str(score_path)] = bind(score_path)
        require(receipt["scene_id"] == e["scene_id"],"Sphere endpoint identity mismatch")
        require(receipt["binding_sha256"] == inputs[str(binding_path)]["sha256"],"Sphere input binding mismatch")
        require(receipt["scores_sha256"] == inputs[str(score_path)]["sha256"],"Sphere scores hash mismatch")
        require(receipt["panorama_sha256"] == m["binding"]["panorama_sha256"],"Sphere panorama binding mismatch")
        with np.load(score_path) as z:
            scores = z["scores"].astype(np.float64); supported = z["supported"].astype(int)
        require(scores.shape == (6,2112) and len(np.unique(supported)) == len(supported),"Sphere dimensions/support mismatch")
        require(len(supported)>0 and np.all((supported>=0)&(supported<6)),"Invalid sphere support index")
        require(len(supported) == receipt["supported_views"],"Sphere support count mismatch")
        horizontal = [int(f["face"]) for f in m["faces"] if f["pitch"] == 0]
        use = [int(i) for i in supported if i in horizontal]
        require(len(use)>0,"No supported horizontal faces; no recipe substitution")
        values = {"corpus_crop":np.asarray(baseline[row]),"horizontal_cube":scores[use].mean(0),"full_sphere":scores[supported].mean(0)}
        for recipe,profile in values.items():
            require(profile.shape == (2112,) and np.isfinite(profile).all(),"Nonfinite or wrong profile")
            profiles[recipe].append(profile)
        metadata.append(dict(array_row=array_row,profile_row=row,scene_id=e["scene_id"],place_id=e["place_id"],
            date=e["date"],lv95=[e["e"],e["n"]],panorama=e["panorama"],supported_sphere_faces=supported.tolist(),
            supported_horizontal_faces=use,horizontal_rule="Face metadata pitch==0 intersected with exact supported indices",
            corpus_supported_views=e["score"]["supported_views"],sphere_score_receipt=receipt,source_score_path=str(score_path)))
    arrays = {"profile_rows":np.array(rows,np.int64)}
    for recipe in RECIPES:
        arrays["profiles_"+recipe] = np.array(profiles[recipe],np.float64)
        arrays["configuration_"+recipe] = arrays["profiles_"+recipe] @ Vq.T + mq
    array_path = out / "APPROVED_TEMPORAL_RECIPE_PROFILES.npz"
    np.savez(array_path,**arrays)
    row_index = {row:i for i,row in enumerate(rows)}
    distances = []
    for p in pairs:
        i,j = row_index[p["before_row"]],row_index[p["after_row"]]
        values={}
        for recipe in RECIPES:
            ds = arrays["profiles_"+recipe][i]-arrays["profiles_"+recipe][j]
            dq = arrays["configuration_"+recipe][i]-arrays["configuration_"+recipe][j]
            full2 = float(ds@ds); q2 = float(dq@dq)
            require(full2>=q2-1e-10,"Configuration squared distance exceeds full distance")
            original = p["observed_scores"]["distances"][recipe]
            require(abs(np.sqrt(full2)-original)<1e-6,"Stored observed recipe distance disagrees")
            values[recipe]=dict(full_profile_distance=float(np.sqrt(full2)),content_distance=float(np.sqrt(max(0,full2-q2))),
                configuration_distance=float(np.sqrt(q2)),previous_float32_reported_full_distance=original,
                difference_from_previous_float32=float(np.sqrt(full2)-original))
        distances.append(dict(pair_id=p["pair_id"],municipality=p["municipality"],before_profile_row=p["before_row"],
            after_profile_row=p["after_row"],distances=values,
            sensitivity_ratio_to_primary={r:values[r]["full_profile_distance"]/values["corpus_crop"]["full_profile_distance"] for r in RECIPES[1:]}))
    report = dict(schema="approved-temporal-recipe-sensitivity-v1",complete=True,approved_pair_ids=approved,
        endpoint_count=6,pair_count=3,records=metadata,pairs=distances,inputs=inputs,
        arrays=dict(path=str(array_path),**{k:v for k,v in bind(array_path).items() if k!="path"},
            fields={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()}),
        usage="Map each record.profile_row to the unchanged ASSETS row; use record.array_row to index profiles_RECIPE and configuration_RECIPE. Only six approved temporal endpoint rows are replaced for a recipe sensitivity; no change to singleton profiles, metadata, original candidate scales or panel memberships.",
        recipes={"corpus_crop":"Original ASSETS primary, float64 mean of supported camera crops.",
            "horizontal_cube":"Equal-weight float64 mean of supported existing sphere faces with pitch exactly0; usually four90-degree views.",
            "full_sphere":"Equal-weight float64 mean of all supported existing cube faces, including up/down; not area-weighted or a human-attention model."},
        configuration_definition="profile @ scene_V[2048:,:].T + scene_mean[2048:]; scene_V is the frozen exact2112-coordinate rotation; no arbitrary split of rotated score columns.",
        limitations=["Recipe comparisons are representational sensitivity, not independent captures, test-retest reliability or human perceptual validation.",
            "Full-sphere equal-face weighting can dilute a street-level change with sky and ground; score differences are not construction effect sizes.",
            "Alternative recipes are never missing-primary replacements and were not used to certify major construction.",
            "Previously reported float32 means differ negligibly from exported float64 aggregation; each full distance is checked within1e-6."],
        no_inference=True,no_gpu=True,no_image_decode=True,created_at=datetime.now(timezone.utc).isoformat(),
        code_sha256=sha(Path(__file__)),seconds=time.time()-start)
    save_json(out / "APPROVED_TEMPORAL_RECIPE_SENSITIVITY.json",report)
    print(json.dumps(dict(complete=True,endpoints=6,pairs=3,seconds=report["seconds"],distances=distances)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=OUT);a=p.parse_args()
    with threadpool_limits(2):run(a.out)
