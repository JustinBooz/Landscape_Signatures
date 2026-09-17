#!/usr/bin/env python
"""s37d_name_precision — NAME PRECISION of element-atom names against the region-crop captions (user 2026-09-17
"measure the name precision"; prereg `v2/region_crop_captions_prereg.md` §5 gains this measurement).

For every atom in the crop store and every candidate name (source 2 validated terms, `atom_terms_channel_b_validation`;
source 3 validated terms when present, `terms/atom_terms_region_crops.parquet`):
  precision(a, t)  = share of the atom's captioned crops whose caption terms contain t (exact term, or a term that
                     contains t / is contained in t at WORD level — the containment rule of the two-witness rule)
  base(t)          = the same share over the CONTROL crops (what any random crop attracts)
  lift             = precision / base;  a name is `precise` when precision >= PREC_MIN and lift >= LIFT_MIN
Per atom: best precise name, number of precise names, whether the source-2 LEADING name is precise. Per store: the
share of atoms whose leading source-2 name is precise (the headline), by family. Battery (synthetic): planted names
reach precision 0.5 at base 0.02; abstract hub names at base 0.3 are not `precise` even when frequent.
Refuses without `TARGETED_CAPTIONS_DONE.marker` in the crop store. CPU.
Usage: python s37d_name_precision.py battery | run
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s37_region_terms as S37            # noqa: E402
import s37c_region_crop_select as SEL     # noqa: E402

STORE = SEL.STORE
OUT = os.path.join(STORE, "terms")
PREC_MIN, LIFT_MIN, MIN_CROPS = 0.30, 3.0, 30
BATTERY = os.path.join(OUT, "s37d_battery.json")


def log(m):
    print(f"[s37d {time.strftime('%H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12]


def contains(term_set, t):
    """Word-level containment: t matches u when t == u or the words of the shorter are a subset of the words of the
    longer (`wall` matches `concrete wall`; `road` does NOT match `railroad`)."""
    if t in term_set:
        return True
    tw = set(t.split())
    for u in term_set:
        uw = set(u.split())
        if tw <= uw or uw <= tw:
            return True
    return False


def precision_table(crop_terms, atom_crops, control_crops, names):
    """crop_terms: dict crop_id -> set(terms); atom_crops: dict atom -> [crop_ids]; names: dict atom -> [terms].
    Returns a DataFrame (atom, term, precision, base, lift, precise, n_crops)."""
    ctrl = [crop_terms[c] for c in control_crops if c in crop_terms]
    base_cache = {}

    def base(t):
        if t not in base_cache:
            base_cache[t] = (sum(contains(s, t) for s in ctrl) + 0.5) / (len(ctrl) + 1.0)
        return base_cache[t]
    rows = []
    for a, terms in names.items():
        sets = [crop_terms[c] for c in atom_crops.get(a, []) if c in crop_terms]
        n = len(sets)
        for t in terms:
            p = (sum(contains(s, t) for s in sets) / n) if n else np.nan
            b = base(t); lift = (p / b) if n else np.nan
            rows.append({"atom": int(a), "term": t, "n_crops": n, "precision": p, "base": b, "lift": lift,
                         "precise": bool(n >= MIN_CROPS and p >= PREC_MIN and lift >= LIFT_MIN)})
    return pd.DataFrame(rows)


def run_battery():
    rng = np.random.default_rng(20260917)
    V = [f"t{i}" for i in range(400)]; hub = "iconic"
    crop_terms, atom_crops, names = {}, {}, {}
    ctrl = [f"c{i}" for i in range(2000)]
    for c in ctrl:
        s = set(rng.choice(V, 6, replace=False).tolist())
        if rng.random() < 0.30: s.add(hub)
        crop_terms[c] = s
    ok_planted, ok_hub = [], []
    for a in range(60):
        true = f"t{a}"; ids = [f"a{a}_{j}" for j in range(100)]
        for c in ids:
            s = set(rng.choice(V, 6, replace=False).tolist())
            if rng.random() < 0.5: s.add(true)
            if rng.random() < 0.30: s.add(hub)
            crop_terms[c] = s
        atom_crops[a] = ids; names[a] = [true, hub, f"t{(a + 200) % 400}"]
    df = precision_table(crop_terms, atom_crops, ctrl, names)
    pl = df[df.term.str.match(r"t\d+$") & (df.term == df.atom.map(lambda a: f"t{a}"))]
    hb = df[df.term == hub]; rnd = df[(df.term != hub) & ~df.index.isin(pl.index)]
    res = {"planted_precise": float(pl.precise.mean()), "planted_precision_median": float(pl.precision.median()),
           "hub_precise": float(hb.precise.mean()), "hub_precision_median": float(hb.precision.median()),
           "random_name_precise": float(rnd.precise.mean())}
    gates = {"planted": res["planted_precise"] >= 0.95, "hub_rejected": res["hub_precise"] <= 0.05, "random_rejected": res["random_name_precise"] <= 0.05}
    ok = all(gates.values()); os.makedirs(OUT, exist_ok=True)
    json.dump({"pass": ok, "gates": gates, "results": res, "code_sha": code_sha(), "when": time.strftime("%F %H:%M")}, open(BATTERY, "w"), indent=2)
    log(f"battery {'PASS' if ok else 'FAIL'}: {json.dumps(res)}")
    return 0 if ok else 3


def battery_ok():
    return os.path.exists(BATTERY) and json.load(open(BATTERY)).get("pass") and json.load(open(BATTERY)).get("code_sha") == code_sha()


def cmd_run():
    if not battery_ok():
        raise SystemExit("[s37d] REFUSE: battery not passed for this code sha")
    if not os.path.exists(os.path.join(STORE, "TARGETED_CAPTIONS_DONE.marker")):
        raise SystemExit("[s37d] REFUSE: the crop caption pass is not DONE — nothing to measure yet")
    S = pd.read_parquet(os.path.join(STORE, "sample.parquet"))
    cache = pd.read_parquet(os.path.join(STORE, "caption_terms_cache.parquet"))
    fams = sorted(cache.model.unique())
    by_fam = {}
    for fam in fams + ["union"]:
        sub = cache if fam == "union" else cache[cache.model == fam]
        d = {}
        for u, t in zip(sub.image_uid, sub.terms):
            d.setdefault(u, set()).update(str(x) for x in t)
        by_fam[fam] = d
    ctrl = S.crop_id[S.is_control].tolist()
    atom_crops = {}
    for cid, ats in zip(S.crop_id, S.atoms):
        for a in ats:
            atom_crops.setdefault(int(a), []).append(cid)
    val = pd.read_parquet(os.path.join(S37.OUT, "atom_terms_channel_b_validation.parquet"))
    names2 = {int(r.atom): [str(t) for t in r.validated_terms][:10] for r in val.itertuples() if r.validated and int(r.atom) in atom_crops}
    lead2 = {a: t[0] for a, t in names2.items() if t}
    names3 = {}
    p3 = os.path.join(OUT, "atom_terms_region_crops.parquet")
    if os.path.exists(p3):
        d3 = pd.read_parquet(p3)
        names3 = {int(r.atom): [str(t) for t in r.union_validated_terms][:10] for r in d3.itertuples() if int(r.atom) in atom_crops}
    out, summary = [], {}
    for fam, ct in by_fam.items():
        for src, names in (("source2", names2), ("source3", names3)):
            if not names:
                continue
            df = precision_table(ct, atom_crops, ctrl, names); df["family"] = fam; df["source"] = src; out.append(df)
            per_atom = df.groupby("atom").agg(n_precise=("precise", "sum"), best=("precision", "max"))
            lead_ok = df[(df.source == "source2") & (df.term == df.atom.map(lead2))] if src == "source2" else None
            summary[f"{fam}/{src}"] = {"atoms": int(per_atom.shape[0]), "atoms_with_precise_name": int((per_atom.n_precise > 0).sum()),
                                       "share_atoms_with_precise_name": float((per_atom.n_precise > 0).mean()),
                                       "leading_source2_name_precise": (float(lead_ok.precise.mean()) if lead_ok is not None and len(lead_ok) else None),
                                       "precision_median_over_names": float(df.precision.median())}
            log(f"{fam}/{src}: {summary[f'{fam}/{src}']}")
    allp = pd.concat(out, ignore_index=True)
    allp.to_parquet(os.path.join(OUT, "name_precision.parquet"), index=False)
    lines = [f"# Element-name precision against the crop captions (run {time.strftime('%F %H:%M')})", "",
             f"precise = precision >= {PREC_MIN} and lift over control crops >= {LIFT_MIN}, on >= {MIN_CROPS} captioned crops; containment matching.", ""]
    for k, v in summary.items():
        lead = "n/a" if v["leading_source2_name_precise"] is None else f"{v['leading_source2_name_precise']:.1%}"
        lines.append(f"- **{k}**: atoms {v['atoms']:,} · with a precise name {v['atoms_with_precise_name']:,} ({v['share_atoms_with_precise_name']:.1%}) · "
                     f"leading source-2 name precise {lead} · median precision over names {v['precision_median_over_names']:.2f}")
    u2 = allp[(allp.family == "union") & (allp.source == "source2")]
    lines += ["", "## Least precise frequent source-2 names (union; names on >= 20 atoms, by mean precision)", ""]
    g = u2.groupby("term").agg(n=("atom", "size"), p=("precision", "mean"), b=("base", "mean")).query("n >= 20").sort_values("p").head(25)
    lines += [f"- {t}: {r.p:.2f} precision on {int(r.n)} atoms (control base {r.b:.2f})" for t, r in g.iterrows()]
    lines += ["", "## Most precise names (union, source 2; by precision, lift >= 3)", ""]
    g2 = u2[u2.lift >= LIFT_MIN].sort_values("precision", ascending=False).head(40)
    lines += [f"- a{int(r.atom)} · {r.term}: {r.precision:.2f} (base {r.base:.2f})" for r in g2.itertuples()]
    open(os.path.join(OUT, "name_precision_report.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"summary": summary, "code_sha": code_sha(), "when": time.strftime("%F %H:%M"), "params": {"PREC_MIN": PREC_MIN, "LIFT_MIN": LIFT_MIN, "MIN_CROPS": MIN_CROPS}},
              open(os.path.join(OUT, "name_precision_meta.json"), "w"), indent=2)
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(run_battery() if sys.argv[1] == "battery" else cmd_run())
