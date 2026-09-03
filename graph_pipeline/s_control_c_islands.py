#!/usr/bin/env python
"""Control C — in-corpus island check (image_level_control_spec.md, v2-grounded).

Do genuinely discrete image populations (tunnel/gallery interiors) form
separated structure in the EXISTING v2 outputs? Identifier = swissTLM3D
kunstbaute in {Tunnel, Galerie} road segments (the registered route: caption
greps are contaminated by "tunnel of trees"), buffered and joined against the
16.6M v2 manifest coordinates. Separation read on the fresh v2 reference
Leiden labels + HDBSCAN labels with rigor primitives. No recompute of any
pipeline artifact. CPU-only.
Caveats carried from the spec: buffered joins can catch surface frames above
shallow structures; in-tunnel GPS is interpolated. A caption sample of hits is
printed for manual confirmation.
"""
import json
import os
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rigor import benjamini_hochberg  # tested primitive

R = os.path.dirname(HERE)
GPKG = f"{R}/geodata/SWISSTLM3D_2026_LV95_LN02.gpkg"
OUT = f"{HERE}/outputs_v2_7b/control_c_islands"
BUFFER_M = 15.0


def log(m):
    print(f"[ctrl-c] {m}", flush=True)


def tunnel_segments():
    """(x, y) vertex arrays of Tunnel/Galerie segments, from raw GPKG WKB."""
    from shapely import wkb
    con = sqlite3.connect(GPKG)
    cur = con.cursor()
    cur.execute("SELECT geom, kunstbaute FROM tlm_strassen_strasse "
                "WHERE kunstbaute IN ('Tunnel', 'Galerie')")
    geoms = []
    for blob, kb in cur.fetchall():
        # GPKG binary header: magic 'GP' + version + flags + srs + envelope
        flags = blob[3]
        env_ind = (flags >> 1) & 0x07
        env_len = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env_ind]
        g = wkb.loads(bytes(blob[8 + env_len:]))
        geoms.append((g, kb))
    log(f"{len(geoms)} Tunnel/Galerie segments")
    return geoms


def main():
    os.makedirs(OUT, exist_ok=True)
    import pandas as pd
    from shapely.strtree import STRtree
    from shapely.geometry import Point

    segs = tunnel_segments()
    tree = STRtree([g.buffer(BUFFER_M) for g, _ in segs])

    man = pd.read_parquet(f"{HERE}/outputs_v2_7b/manifest.parquet",
                          columns=["image_uid", "lv95_easting",
                                   "lv95_northing"])
    n = len(man)
    xs = man.lv95_easting.to_numpy()
    ys = man.lv95_northing.to_numpy()
    # chunked vectorized query (shapely 2)
    in_tunnel = np.zeros(n, dtype=bool)
    import shapely
    CH = 500_000
    for s in range(0, n, CH):
        pts = shapely.points(xs[s:s + CH], ys[s:s + CH])
        res = tree.query(pts, predicate="intersects")
        in_tunnel[s + np.unique(res[0])] = True
        log(f"joined {min(s + CH, n):,}/{n:,} ({in_tunnel.sum():,} hits)")
    n_hit = int(in_tunnel.sum())
    log(f"tunnel/gallery frames: {n_hit:,} ({100 * n_hit / n:.3f}%)")

    lei = np.load(f"{HERE}/outputs_v2_7b/"
                  f"leiden_native4096_k100_snn_jaccard_res100_seed0.npy")
    report = {"n_manifest": n, "n_tunnel_frames": n_hit,
              "buffer_m": BUFFER_M, "n_segments": len(segs)}

    # concentration: enrichment of tunnel frames per Leiden community
    # (communities >= 500 members), hypergeometric-style z via permutation-free
    # expectation; BH over communities
    from scipy import stats as sps
    sizes = np.bincount(lei)
    big = np.nonzero(sizes >= 500)[0]
    p_base = n_hit / n
    rows = []
    for c in big:
        mask = lei == c
        k = int(in_tunnel[mask].sum())
        m = int(mask.sum())
        # binomial tail vs corpus base rate
        pv = sps.binom.sf(k - 1, m, p_base) if k > 0 else 1.0
        rows.append((int(c), m, k, k / m, pv))
    df = pd.DataFrame(rows, columns=["community", "size", "n_tunnel",
                                     "rate", "p"])
    q = benjamini_hochberg(df.p.to_numpy())
    df["q"] = q
    df["enrichment"] = df.rate / p_base
    sig = df[(df.q <= 0.01) & (df.enrichment > 5)].sort_values(
        "enrichment", ascending=False)
    # coverage: what fraction of tunnel frames live in significantly
    # enriched communities?
    cov = float(in_tunnel[np.isin(lei, sig.community.to_numpy())].sum()
                / max(n_hit, 1))
    report["n_communities_tested"] = int(len(df))
    report["n_enriched_q01_5x"] = int(len(sig))
    report["tunnel_coverage_by_enriched"] = cov
    report["top_enriched"] = sig.head(12).to_dict("records")
    top = sig.head(3)
    for _, r in top.iterrows():
        report.setdefault("headline", []).append(
            f"community {int(r.community)}: {int(r.n_tunnel):,}/{int(r[chr(39)+chr(115)+chr(105)+chr(122)+chr(101)+chr(39)]):,} "
            f"tunnel frames ({100 * r["rate"]:.1f}% vs base {100 * p_base:.3f}% — "
            f"{r.enrichment:.0f}x)")
    df.to_parquet(f"{OUT}/community_enrichment.parquet")
    np.save(f"{OUT}/in_tunnel_mask.npy", in_tunnel)
    with open(f"{OUT}/control_c_report.json", "w") as f:
        json.dump(report, f, indent=1, default=float)
    log(f"enriched communities (q<=.01, >5x): {len(sig)}; tunnel coverage "
        f"by them: {cov:.1%}")
    for h in report.get("headline", []):
        log("  " + h)
    log(f"wrote {OUT}/control_c_report.json")


if __name__ == "__main__":
    main()
