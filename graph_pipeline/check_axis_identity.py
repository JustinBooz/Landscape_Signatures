"""
Post-atlas identity gate (VLM-refresh stage 1, 2026-07-02).
===========================================================
The 16->32 axis expansion re-runs make_axis_atlas.py end to end. The MCCA
eigenproblem is deterministic (seeded subsample, ordered eigenvectors, sign
fixed by the strongest-correlate convention), so axes 1-16 of the 32-axis atlas
must reproduce the registered v1 axes EXACTLY — anything else means the basis
moved and every downstream consumer (pole samples, projectors, webapp) would
silently compare different axes.

Gate: signed Pearson corr(new axis_i, old axis_i) > MIN_CORR on N_SAMPLE rows
for i = 1..16 (a sign flip fails — signed on purpose). On pass, ports the
hand-edited interpretive names from the old axes.md into the new one (the
re-run resets every header to "_(to assign)_") and carries _labes_glossary.json
forward. Writes axis_identity_report.json; rc 0 pass / 1 fail.

CPU-only, ~1 min.  Usage:
    python check_axis_identity.py [--old outputs/axis_atlas_v16_bak]
                                  [--new outputs/axis_atlas]
"""
from __future__ import annotations

import os
import re
import sys
import json
import shutil
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import interp_common  # noqa: E402

OUT7 = os.path.join(BASE, "outputs")

N_OLD_AXES = 16
N_SAMPLE = 200_000
MIN_CORR = 0.999
SEED = 0

NAME_RE = re.compile(r"^## Axis (\d+) — name: (.+)$")


def log(m):
    print(f"[axis-identity] {m}", flush=True)


def load_scores(atlas_dir, n_axes):
    p = os.path.join(atlas_dir, "axis_scores.parquet")
    cols = ["global_index_7b"] + [f"axis_{a:02d}" for a in range(1, n_axes + 1)]
    return pd.read_parquet(p, columns=cols)


def compare_scores(old_dir, new_dir):
    old = load_scores(old_dir, N_OLD_AXES)
    new = load_scores(new_dir, N_OLD_AXES)
    if len(old) != len(new):
        log(f"FAIL: row count differs (old {len(old):,} vs new {len(new):,}) — "
            f"the aligned-row set changed")
        return None
    rng = np.random.default_rng(SEED)
    ix = np.sort(rng.choice(len(old), min(N_SAMPLE, len(old)), replace=False))
    go = old["global_index_7b"].to_numpy()[ix]
    gn = new["global_index_7b"].to_numpy()[ix]
    if not np.array_equal(go, gn):
        log("FAIL: global_index_7b mismatch on the sample — row order changed")
        return None
    corrs = {}
    for a in range(1, N_OLD_AXES + 1):
        c = f"axis_{a:02d}"
        x = old[c].to_numpy(np.float64)[ix]
        y = new[c].to_numpy(np.float64)[ix]
        corrs[c] = float(np.corrcoef(x, y)[0, 1])
    return corrs


def port_names(old_dir, new_dir):
    """Copy hand-edited '## Axis N — name: **...**' headers (axes 1-16) from the
    old axes.md into the new one; leave '_(to assign)_' entries alone."""
    op = os.path.join(old_dir, "axes.md")
    np_ = os.path.join(new_dir, "axes.md")
    if not (os.path.exists(op) and os.path.exists(np_)):
        log("axes.md missing on one side — no names ported")
        return {}
    old_names = {}
    for ln in open(op):
        m = NAME_RE.match(ln.rstrip("\n"))
        if m and m.group(2).strip() != "_(to assign)_":
            old_names[int(m.group(1))] = m.group(2).strip()
    if not old_names:
        return {}
    out, ported = [], {}
    for ln in open(np_):
        m = NAME_RE.match(ln.rstrip("\n"))
        if m and int(m.group(1)) in old_names and int(m.group(1)) <= N_OLD_AXES:
            a = int(m.group(1))
            out.append(f"## Axis {a} — name: {old_names[a]}\n")
            ported[a] = old_names[a]
        else:
            out.append(ln)
    with open(np_, "w") as f:
        f.writelines(out)
    log(f"ported {len(ported)} hand names into the new axes.md "
        f"(axes {sorted(ported)})")
    return ported


def carry_glossary(old_dir, new_dir):
    src = os.path.join(old_dir, "_labes_glossary.json")
    dst = os.path.join(new_dir, "_labes_glossary.json")
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy2(src, dst)
        log("carried _labes_glossary.json forward")


def main():
    # HARD v2 GUARD (WSF B25 + WP6 build 5): v2 axes are NEW axes — the MCCA
    # basis is fit on a different corpus/trio, so no v1 axis has an identity
    # counterpart, and porting v1 names/glossary onto v2 axes would silently
    # misdescribe them. This gate must FAIL LOUDLY, never false-green inside a
    # v2 log. (Comparing two V1 atlases stays possible under a v1 variant.)
    interp_common.refuse_v2(
        "check_axis_identity",
        "v2 axes are new axes — no identity to v1 exists and v1 names/"
        "pole_terms/ws3d verdicts must never be ported forward; name v2 "
        "axes fresh")
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=os.path.join(OUT7, "axis_atlas_v16_bak"))
    ap.add_argument("--new", default=os.path.join(OUT7, "axis_atlas"))
    ap.add_argument("--min-corr", type=float, default=MIN_CORR)
    a = ap.parse_args()

    for d in (a.old, a.new):
        if not os.path.exists(os.path.join(d, "axis_scores.parquet")):
            log(f"FAIL: {d}/axis_scores.parquet missing")
            sys.exit(1)

    # the new atlas must actually be the 32-axis one
    new_meta = json.load(open(os.path.join(a.new, "axes.json")))
    n_new = int(new_meta.get("n_axes", 0))
    log(f"new atlas n_axes = {n_new}")

    corrs = compare_scores(a.old, a.new)
    ok = corrs is not None and all(v > a.min_corr for v in corrs.values())
    if corrs:
        worst = min(corrs, key=corrs.get)
        log(f"axis identity corr (signed, n={N_SAMPLE:,}): "
            f"min {corrs[worst]:+.6f} @ {worst}, "
            f"max {max(corrs.values()):+.6f}")

    ported = {}
    if ok:
        ported = port_names(a.old, a.new)
        carry_glossary(a.old, a.new)

    report = {"n_new_axes": n_new, "n_old_axes": N_OLD_AXES,
              "n_sample": N_SAMPLE, "min_corr_required": a.min_corr,
              "per_axis_corr": corrs, "pass": bool(ok),
              "ported_names": {str(k): v for k, v in ported.items()}}
    rp = os.path.join(a.new, "axis_identity_report.json")
    json.dump(report, open(rp, "w"), indent=2)
    log(f"wrote {rp} — {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
