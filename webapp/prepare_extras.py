"""
Additive webapp data prep — photo galleries + evidence extras.

Everything here works ONLY from already-on-disk artifacts (the 10,039-image
archetype cache, label/mixture/embedding arrays, small JSONs). No tar drives
needed, no GPU, no 7.2M-row scans beyond cheap fancy-indexed reads.

Outputs (webapp/data/):
  community_thumbs/<gid>.jpg   up to 8 cached member photos per community,
                               ranked by cosine similarity to the medoid
  clusters_extra.json          {cid: {thumbs:[gid…], n_cached, medoid_cached}}
  arch_thumbs/<gid>.jpg        cached exemplars per manifold archetype (by
                               convex-mixture weight among cached images)
  archetypes_extra.json        {k: {thumbs:[[gid,weight]…]}}
  axes_extra.json              {axis: {pole+:[gid…], pole-:[gid…]}} (8/pole)
  axis_thumbs/<gid>.jpg        extended pole exemplar thumbs
  evidence_extra.json          threshold-sensitivity sweep + headline
                               cross-backbone table (transcribed from
                               FINAL_ANALYSIS.md §3, marked as such)
  hero_gradient.jpg / hero_loc.jpg / hero_edges.jpg / hero_mosaic.jpg
                               downscaled composites of the field rasters over
                               the dark plate color (story-page backdrops)
  strip/<gid>.jpg + strip.json a small filmstrip of diverse cached images

Run:  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python webapp/prepare_extras.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "graph_pipeline" / "outputs"
DATA = Path(__file__).resolve().parent / "data"
CACHE = OUT / "archetype_images"
LABELS = OUT / "leiden_native4096_k100_snn_jaccard_res100_seed0.npy"
N_TOTAL = 7_215_142
THUMB_PX = 440
JPEG_Q = 84


def log(m: str) -> None:
    print(f"[extras] {m}", flush=True)


def thumb(gid: int, dst_dir: Path) -> bool:
    """Cache-resize one archetype image into dst_dir; True if available."""
    op = dst_dir / f"{gid}.jpg"
    if op.exists():
        return True
    sp = CACHE / f"{gid}.jpg"
    if not sp.exists():
        return False
    try:
        im = Image.open(sp).convert("RGB")
        im.thumbnail((THUMB_PX, THUMB_PX))
        im.save(op, quality=JPEG_Q)
        return True
    except Exception:
        return False


def cached_gids() -> np.ndarray:
    g = np.array(sorted(int(p.stem) for p in CACHE.glob("*.jpg")
                        if p.stem.isdigit()), dtype=np.int64)
    log(f"cached archetype images: {len(g):,}")
    return g


# --------------------------------------------------------------------------- #
# 1. Community photo galleries — every community gets its best cached members
# --------------------------------------------------------------------------- #
def export_community_thumbs(gids: np.ndarray) -> None:
    log("community galleries: rank cached members by cosine-to-medoid …")
    lab = np.load(LABELS)
    clusters = json.load((DATA / "clusters.json").open())
    medoid_gi = {int(c["cluster_id"]): c.get("medoid_global_index")
                 for c in clusters}

    emb = np.memmap(OUT / "embeddings_normed.mmap", dtype=np.float16,
                    mode="r", shape=(N_TOTAL, 4096))
    E = np.asarray(emb[gids], np.float32)               # (n_cache, 4096), ~160 MB
    med_ids = np.array([g for g in medoid_gi.values() if g is not None
                        and 0 <= g < N_TOTAL], dtype=np.int64)
    med_ids_sorted = np.sort(med_ids)
    M = np.asarray(emb[med_ids_sorted], np.float32)
    med_row = {int(g): i for i, g in enumerate(med_ids_sorted)}

    glab = lab[gids]
    dst = DATA / "community_thumbs"
    dst.mkdir(exist_ok=True)
    extra: dict[str, dict] = {}
    n_img = n_cov = 0
    for c in clusters:
        cid = int(c["cluster_id"])
        members = np.nonzero(glab == cid)[0]
        rec = {"thumbs": [], "n_cached": int(len(members)),
               "medoid_cached": False}
        mgi = medoid_gi.get(cid)
        if mgi is not None and (CACHE / f"{mgi}.jpg").exists():
            rec["medoid_cached"] = bool(thumb(int(mgi), dst))
            if rec["medoid_cached"]:
                rec["thumbs"].append(int(mgi))
        if len(members) and mgi is not None and int(mgi) in med_row:
            sims = E[members] @ M[med_row[int(mgi)]]
            order = members[np.argsort(-sims)]
        else:
            order = members
        for i in order:
            g = int(gids[i])
            if g in rec["thumbs"]:
                continue
            if thumb(g, dst):
                rec["thumbs"].append(g)
            if len(rec["thumbs"]) >= 8:
                break
        n_img += len(rec["thumbs"])
        n_cov += bool(rec["thumbs"])
        extra[str(cid)] = rec
    json.dump(extra, (DATA / "clusters_extra.json").open("w"))
    log(f"community_thumbs: {n_cov}/116 communities covered, {n_img} thumbs")


# --------------------------------------------------------------------------- #
# 2. Manifold-archetype exemplars — best cached image per archetype by weight
# --------------------------------------------------------------------------- #
def export_arch_thumbs(gids: np.ndarray) -> None:
    ap = OUT / "archetypes" / "archetype_mixture_full.npy"
    if not ap.exists():
        log("mixture_full missing — skipping arch thumbs")
        return
    log("manifold archetypes: best cached exemplars by mixture weight …")
    Mx = np.load(ap, mmap_mode="r")
    W = np.asarray(Mx[gids], np.float32)                # (n_cache, 48)
    K = W.shape[1]
    dst = DATA / "arch_thumbs"
    dst.mkdir(exist_ok=True)
    out: dict[str, list] = {}
    for k in range(K):
        order = np.argsort(-W[:, k])[:24]
        picks = []
        for i in order:
            wgt = float(W[i, k])
            if wgt < 0.30 and len(picks) >= 2:
                break
            if thumb(int(gids[i]), dst):
                picks.append([int(gids[i]), round(wgt, 3)])
            if len(picks) >= 6:
                break
        out[str(k)] = picks
    json.dump({"note": "best-available exemplars among the 10,039 cached "
                       "archetype images, ranked by convex-mixture weight",
               "thumbs": out}, (DATA / "archetypes_extra.json").open("w"))
    log(f"arch_thumbs: {sum(len(v) for v in out.values())} thumbs for {K} archetypes")


# --------------------------------------------------------------------------- #
# 3. Extended axis-pole galleries (8 per pole from archetype_samples)
# --------------------------------------------------------------------------- #
def export_axis_pole_thumbs() -> None:
    log("axis poles: extended exemplar galleries …")
    s = pd.read_parquet(OUT / "archetype_samples.parquet")
    s = s[(s["kind"] == "axis_pole") & (s["backbone"] == "7b")]
    dst = DATA / "axis_thumbs"
    dst.mkdir(exist_ok=True)
    out: dict[str, dict] = {}
    for aid, g in s.groupby("archetype_id"):
        # archetype_id like "axis01+" / "axis01-"
        aid = str(aid)
        axis = aid.replace("axis", "").rstrip("+-")
        pole = "+" if aid.endswith("+") else "-"
        g = g.sort_values("rank")
        picks = []
        for _, r in g.iterrows():
            gid = int(r["global_index"])
            if thumb(gid, dst):
                picks.append(gid)
            if len(picks) >= 8:
                break
        out.setdefault(str(int(axis)), {})[pole] = picks
    json.dump(out, (DATA / "axes_extra.json").open("w"))
    n = sum(len(p) for ax in out.values() for p in ax.values())
    log(f"axis_thumbs: {n} pole exemplars across {len(out)} axes")


# --------------------------------------------------------------------------- #
# 4. Evidence extras — sensitivity sweep + headline cross-backbone table
# --------------------------------------------------------------------------- #
def export_evidence_extra() -> None:
    log("evidence extras …")
    payload: dict = {}
    sp = OUT / "cross_paradigm_support_sensitivity.json"
    if sp.exists():
        payload["sensitivity"] = json.load(sp.open())
    # Headline numbers transcribed from FINAL_ANALYSIS.md §3 (2026-06-10 + Appendix A).
    payload["headline"] = {
        "source": "FINAL_ANALYSIS.md §3 — headline numbers (transcribed)",
        "backbones": ["DINOv3 ViT-7B/16", "DINOv3 ViT-H/16+", "V-JEPA 2.1 ViT-G/16"],
        "tags": ["native4096", "native1280", "native1664"],
        "rows": [
            {"label": "Continuum verdict (4 instruments + s07k)",
             "values": ["continuum · 0/210 archipelago", "continuum · 0/210", "continuum · 0/168"]},
            {"label": "Density-mode persistence gap (V2, certified)",
             "values": ["−12.49 · 0 modes", "−14.31 · 0 modes", "−15.61 · 0 modes"]},
            {"label": "Intrinsic dimension (s07m, battery-certified)",
             "values": ["~25 (24–27)", "~20 (20–24)", "~12–13 (12–16)"]},
            {"label": "Leiden communities @ reference",
             "values": ["116 (modularity 0.937)", "103 (0.929)", "113 (0.952)"]},
            {"label": "Robustly-discrete signatures",
             "values": ["≈ 0 (curve 54→3)", "≈ 0 (curve 58→2)", "≈ 0 (flat at 1)"]},
            {"label": "Cluster ↔ STL AMI [95% CI]",
             "values": ["0.148 [0.145, 0.166]", "0.151 [0.147, 0.167]", "0.082 [0.083, 0.095]"]},
            {"label": "Cross-partition AMI vs 7B [CI]",
             "values": ["—", "0.684 [0.681, 0.692]", "0.529 [0.525, 0.541]"]},
            {"label": "Geometry vs 7B (CKA [CI])",
             "values": ["—", "[0.896, 0.902]", "[0.489, 0.503]"]},
            {"label": "PERMANOVA — geography vs capture nuisance",
             "values": ["landscape-driven 5/5", "landscape-driven 5/5", "NOT confirmed 0/5"]},
            {"label": "Localizability field vs coverage null",
             "values": ["88% of grid significant", "87%", "79%"]},
            {"label": "Perceptual edges vs STL boundaries",
             "values": ["2.44× chance", "2.38×", "2.66×"]},
        ],
    }
    payload["pyramid"] = {
        "source": "FINAL_ANALYSIS.md §2 — the evidence pyramid (transcribed)",
        "layers": [
            {"n": 1, "title": "Direct clusterability instruments",
             "sub": "full 7.2 M, no subsampling",
             "text": "Dip 0.0053 (≪ 0.01 ⇒ unimodal) · H0: one connected piece holds "
                     "99.993% of points, gap-ratio 0.032 · HDBSCAN finds no density "
                     "valleys (leaf noise 94–98%) · certified V2 gap: 0 persistent "
                     "modes on all three backbones."},
            {"n": 2, "title": "Co-equal clustering paradigms",
             "sub": "Leiden · HDBSCAN · soft-mixture · FINCH · k-means",
             "text": "They disagree exactly as paradigms disagree on a gradient: "
                     "seed-stable graph communities (ARI ≈ 0.8) but k-sensitive; "
                     "density extraction collapses; calibrated soft assignment puts "
                     "89–98% of images in transition zones. The strict gate passes "
                     "≈ 1 community, and that count moves 54→3 with one threshold."},
            {"n": 3, "title": "Cross-model robustness",
             "sub": "two DINOv3 scales + a different model family",
             "text": "7B↔ViT-H share the manifold (CKA 0.899, partition AMI 0.684 = "
                     "76% of the seed ceiling). Cross-family, the leading ~32-D "
                     "gradient still agrees (SVCCA ≈ 0.90) while fine cut lines "
                     "diverge — the gradient is a property of the landscape, the "
                     "cuts are model choices."},
            {"n": 4, "title": "Geographic & external structure",
             "sub": "distinctiveness, edges, official typology",
             "text": "The distinctiveness field beats a coverage-matched null on "
                     "88% of the grid; perceptual-edge fields align with official "
                     "STL boundaries at 2.4–2.7× chance; the STL signal lives in "
                     "the first few 'ruler' dimensions — the expert typology tracks "
                     "the dominant gradient."},
            {"n": 5, "title": "Statistical bounds",
             "sub": "pre-registered s21–s24 + s07m",
             "text": "Spatially-honest uncertainty everywhere (effective n ≈ 16–23 "
                     "independent blocks, never naive 7.2 M p-values); cross-model "
                     "gaps exclude zero; PERMANOVA: geography out-explains every "
                     "capture nuisance on both DINOv3 backbones; any hidden discrete "
                     "structure would have to be ≥ ~14× less separated than what the "
                     "instruments demonstrably detect."},
        ],
    }
    json.dump(payload, (DATA / "evidence_extra.json").open("w"))
    log("evidence_extra.json written")


# --------------------------------------------------------------------------- #
# 5. Hero backdrops — downscaled raster composites over the dark plate color
# --------------------------------------------------------------------------- #
def export_heroes() -> None:
    log("hero backdrops …")
    PLATE = (13, 16, 22)  # matches --plate in the new stylesheet
    (DATA / "hero_axis1.jpg").unlink(missing_ok=True)  # superseded by hero_gradient.jpg
    jobs = [(("hr_signature.png", "grad_axis_01.png"), "hero_gradient.jpg"),
            (("grad_loc.png",), "hero_loc.jpg"),
            (("grad_edges.png",), "hero_edges.jpg"),
            (("grad_community_distinct.png",), "hero_mosaic.jpg"),
            (("hr_localid.png", "ws1_localid.png"), "hero_localid.jpg")]
    for srcs, dstn in jobs:
        sp = next((DATA / s for s in srcs if (DATA / s).exists()), None)
        if sp is None:
            continue
        im = Image.open(sp).convert("RGBA")
        bg = Image.new("RGBA", im.size, PLATE + (255,))
        bg.alpha_composite(im)
        out = bg.convert("RGB")
        w = 1500
        out = out.resize((w, int(im.size[1] * w / im.size[0])), Image.LANCZOS)
        out.save(DATA / dstn, quality=86)
    log("hero_*.jpg written")


# --------------------------------------------------------------------------- #
# 6. Filmstrip — a diverse sample of cached photos for the story page
# --------------------------------------------------------------------------- #
def export_strip(gids: np.ndarray, n_pick: int = 16) -> None:
    log("filmstrip …")
    lab = np.load(LABELS)
    glab = lab[gids]
    rng = np.random.default_rng(7)
    seen, picks = set(), []
    for i in rng.permutation(len(gids)):
        c = int(glab[i])
        if c in seen:
            continue
        seen.add(c)
        picks.append(int(gids[i]))
        if len(picks) >= n_pick:
            break
    dst = DATA / "strip"
    dst.mkdir(exist_ok=True)
    kept = [g for g in picks if thumb(g, dst)]
    json.dump({"gids": kept}, (DATA / "strip.json").open("w"))
    log(f"strip: {len(kept)} images")


def main() -> None:
    gids = cached_gids()
    export_community_thumbs(gids)
    export_arch_thumbs(gids)
    export_axis_pole_thumbs()
    export_evidence_extra()
    export_heroes()
    export_strip(gids)
    log("done.")


if __name__ == "__main__":
    main()
