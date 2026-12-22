# Read-only preview: does the channel-B leader name of a core atom appear in the gemma4 Ø captions of the atom's OWN
# square crops more often than in the crops of a RANDOM OTHER core atom? (s37d-style precision with an atom-shuffle null)
# Word-level bag-of-words approximation of the term match (more liberal than the certified term cache).
import json, re, resource, numpy as np, pandas as pd
ST = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
RT = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms"
S = pd.read_parquet(f"{ST}/sample.parquet", columns=["crop_id", "is_control", "atoms"])
V = pd.read_parquet(f"{RT}/atom_terms_channel_b_validation.parquet", columns=["atom", "validated", "validated_terms", "top_full_terms"])
tok = lambda s: set(re.findall(r"[a-z][a-z'\-]*", s.lower()))
atom_crops = {}
for cid, ats, ctl in zip(S.crop_id, S.atoms, S.is_control):
    if not ctl:
        for a in ats: atom_crops.setdefault(int(a), []).append(cid)
core = sorted(atom_crops)
V = V.set_index("atom")
lead_rank = {a: str(V.top_full_terms[a][0]) for a in core if len(V.top_full_terms[a])}
lead_val = {a: str(V.validated_terms[a][0]) for a in core if V.validated[a] and len(V.validated_terms[a])}
need = set().union(*[tok(t) for t in list(lead_rank.values()) + list(lead_val.values())])
cap = {}
with open(f"{ST}/captions/arm-empty_gemma4.jsonl") as f:
    for line in f:
        if '"type": "caption"' not in line[:40]: continue
        d = json.loads(line); cap[d["image_uid"]] = frozenset(tok(d.get("text") or "") & need)
ctrl = [c for c, k in zip(S.crop_id, S.is_control) if k and c in cap]
def prec(a_crops, words):
    s = [cap[c] for c in a_crops if c in cap]
    return (sum(words <= x for x in s) / len(s)) if s else np.nan
def run(lead, tag, seed=0):
    atoms = [a for a in core if a in lead]
    base = {}
    rng = np.random.default_rng(seed); perm = rng.permutation(atoms)
    rows = []
    for a, b in zip(atoms, perm):
        for kind, t in (("same", lead[a]), ("shuffled", lead[b])):
            w = frozenset(tok(t))
            if not w: continue
            if t not in base: base[t] = (sum(w <= cap[c] for c in ctrl) + 0.5) / (len(ctrl) + 1)
            p = prec(atom_crops[a], w)
            rows.append((a, kind, t, p, base[t], p / base[t]))
    df = pd.DataFrame(rows, columns=["atom", "kind", "term", "prec", "base", "lift"])
    df["precise"] = (df.prec >= 0.30) & (df.lift >= 3.0)
    g = df.groupby("kind").agg(n=("atom", "size"), prec_median=("prec", "median"), prec_mean=("prec", "mean"), share_precise=("precise", "mean"), lift_median=("lift", "median"))
    print(f"== {tag}: {len(atoms)} core atoms with a leader; {len(ctrl)} control crops captioned"); print(g.to_string())
    return df
d1 = run(lead_rank, "Amendment-2 RANKING top-1 (all core atoms)")
d2 = run(lead_val, "2026-09-20 'validated' leader (withdrawn bar), validated core atoms")
# examples
m = d1.pivot_table(index="atom", columns="kind", values="prec")
print("same>shuffled share:", float((m["same"] > m["shuffled"]).mean()))
top = d1[(d1.kind == "same") & d1.precise].sort_values("prec", ascending=False).head(15)
print(top[["atom", "term", "prec", "base", "lift"]].to_string(index=False))
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
