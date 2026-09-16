#!/usr/bin/env python
"""lever_summary.py — collate the seven-site W1 lever re-test (arms A / B / AB vs baseline) from the FIELD_NOTES_* files
(§2 scene-read instruments per pooling radius + the header cost line) into LEVER_TEST_NOTES.md. Measurements only."""
import re, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
TILES = ["2559-1142", "2500-1117", "2611-1266", "2757-1260", "2817-1186", "2719-1081", "2623-1096"]
ARMS = {"base": "_lvbase", "A": "_lvA", "B": "_lvB", "AB": "_lvAB"}   # base re-encoded in the run env (2026-09-16)

def parse(p):
    t = p.read_text(); out = {}
    m = re.search(r"windows (\d+), cells (\d+), scene reads (\d+).*?voxel ([\d.]+) m, enc ([\d.]+) s/window, ([\d.]+) GB", t)
    if m: out["cost"] = dict(windows=int(m[1]), cells=int(m[2]), reads=int(m[3]), voxel=float(m[4]), enc_s=float(m[5]), gb=float(m[6]))
    for r, sc, pc1, n90, coh, cnull, img, inull in re.findall(r"\| (\d+) \| (\d+) \| ([\d.]+) \| (\d+) \| ([+-][\d.]+) \[([+-][\d.]+)\] \| ([+-][\d.]+) \[([+-][\d.]+)\] \|", t):
        out[int(r)] = dict(scenes=int(sc), pc1=float(pc1), n90=int(n90), coh=float(coh), img=float(img))
    return out

res = {}
for tile in TILES:
    sfx = "" if tile == "2559-1142" else "_" + tile
    for arm, tag in ARMS.items():
        p = ROOT / f"FIELD_NOTES_utonia{sfx}_c2024_W1_r100{tag}_amp.md"
        if p.exists(): res[(tile, arm)] = parse(p)
lines = ["# Seven-site quality-lever re-test — W1 (R = 100 m), Utonia, cycle 2024, bf16", "",
         "Arms: A = near-field voxel at the cloud spacing (budget 785k → 0.20 m; baseline 300k → 0.32 m); B = window stride R/2 (50 m; baseline R/√2 = 70.7 m); AB = both.",
         "Instruments = FIELD_NOTES §2 (scene reads): coherence ρ(feature distance, separation) and the image partial ρ (7B frame embeddings at the same scenes, given geography), per pooling radius. Measurements only.", ""]
for r in (25, 50, 100):
    lines += [f"## r = {r} m", "", "| site | arm | scenes | PCs@90% | coherence ρ | Δ vs base | image partial ρ | Δ vs base |", "|---|---|---|---|---|---|---|---|"]
    for tile in TILES:
        b = res.get((tile, "base"), {}).get(r)
        for arm in ARMS:
            v = res.get((tile, arm), {}).get(r)
            if not v: continue
            dc = f"{v['coh'] - b['coh']:+.3f}" if b and arm != "base" else ""; di = f"{v['img'] - b['img']:+.3f}" if b and arm != "base" else ""
            lines.append(f"| {tile} | {arm} | {v['scenes']} | {v['n90']} | {v['coh']:+.3f} | {dc} | {v['img']:+.3f} | {di} |")
    lines.append("")
lines += ["## Across sites (median Δ vs baseline)", "", "| arm | r | Δ coherence ρ | Δ image partial ρ | enc s/window × windows (median site) | GB |", "|---|---|---|---|---|---|"]
summary = {}
for arm in ("A", "B", "AB"):
    for r in (25, 50, 100):
        dc = [res[(t, arm)][r]["coh"] - res[(t, "base")][r]["coh"] for t in TILES if (t, arm) in res and (t, "base") in res and r in res[(t, arm)] and r in res[(t, "base")]]
        di = [res[(t, arm)][r]["img"] - res[(t, "base")][r]["img"] for t in TILES if (t, arm) in res and (t, "base") in res and r in res[(t, arm)] and r in res[(t, "base")]]
        cost = [res[(t, arm)].get("cost") for t in TILES if (t, arm) in res and res[(t, arm)].get("cost")]
        if not dc: continue
        c = f"{np.median([c['enc_s'] for c in cost]):.2f} × {int(np.median([c['windows'] for c in cost]))}" if cost else ""
        gb = f"{max(c['gb'] for c in cost):.1f}" if cost else ""
        summary[f"{arm}_r{r}"] = dict(n_sites=len(dc), d_coh_median=float(np.median(dc)), d_img_median=float(np.median(di)), d_coh_min=float(min(dc)), d_img_min=float(min(di)))
        lines.append(f"| {arm} | {r} | {np.median(dc):+.3f} (n={len(dc)}, min {min(dc):+.3f}) | {np.median(di):+.3f} (min {min(di):+.3f}) | {c} | {gb} |")
bc = [res[(t, "base")].get("cost") for t in TILES if (t, "base") in res and res[(t, "base")].get("cost")]
if bc: lines.append(f"| base | – | – | – | {np.median([c['enc_s'] for c in bc]):.2f} × {int(np.median([c['windows'] for c in bc]))} | {max(c['gb'] for c in bc):.1f} |")
(ROOT / "LEVER_TEST_NOTES.md").write_text("\n".join(lines) + "\n"); json.dump(summary, open(ROOT / "lever_test_summary.json", "w"), indent=1)
print("\n".join(lines[-8:])); print("wrote LEVER_TEST_NOTES.md")
