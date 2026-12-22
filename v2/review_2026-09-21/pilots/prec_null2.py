import json, re, resource, numpy as np, pandas as pd
ST = "/media/jubooz/DISK_1/v2_caption_stores/region_crops"
RT = "/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms"
S = pd.read_parquet(f"{ST}/sample.parquet", columns=["crop_id", "is_control", "atoms", "seq_half"])
V = pd.read_parquet(f"{RT}/atom_terms_channel_b_validation.parquet", columns=["atom", "n_regions", "top_full_terms"]).set_index("atom")
tok = lambda s: set(re.findall(r"[a-z][a-z'\-]*", s.lower()))
atom_crops = {}; half = dict(zip(S.crop_id, S.seq_half))
for cid, ats, ctl in zip(S.crop_id, S.atoms, S.is_control):
    if not ctl:
        for a in ats: atom_crops.setdefault(int(a), []).append(cid)
core = sorted(atom_crops)
lead = {a: str(V.top_full_terms[a][0]) for a in core if len(V.top_full_terms[a])}
need = set().union(*[tok(t) for t in lead.values()])
res = {}
for fam in ("gemma4", "molmo2"):
    cap = {}
    with open(f"{ST}/captions/arm-empty_{fam}.jsonl") as f:
        for line in f:
            if '"type": "caption"' not in line[:40]: continue
            d = json.loads(line); cap[d["image_uid"]] = frozenset(tok(d.get("text") or "") & need)
    res[fam] = cap
ctrl_all = [c for c, k in zip(S.crop_id, S.is_control) if k]
rng = np.random.default_rng(1); atoms = [a for a in core if a in lead]; perm = rng.permutation(atoms)
rows = []
for fam, cap in res.items():
    ctrl = [c for c in ctrl_all if c in cap]; base = {}
    for a, b in zip(atoms, perm):
        for kind, t in (("same", lead[a]), ("shuffled", lead[b])):
            w = frozenset(tok(t))
            if t not in base: base[t] = (sum(w <= cap[c] for c in ctrl) + 0.5) / (len(ctrl) + 1)
            ph = []
            for h in (0, 1):
                s = [cap[c] for c in atom_crops[a] if c in cap and half[c] == h]
                ph.append((sum(w <= x for x in s) / len(s)) if len(s) >= 15 else np.nan)
            s = [cap[c] for c in atom_crops[a] if c in cap]
            p = sum(w <= x for x in s) / len(s) if s else np.nan
            rows.append((fam, a, kind, t, len(s), p, ph[0], ph[1], base[t]))
df = pd.DataFrame(rows, columns=["fam", "atom", "kind", "term", "n", "prec", "p0", "p1", "base"])
df["lift"] = df.prec / df.base
df["precise"] = (df.prec >= 0.3) & (df.lift >= 3)
df["precise_both_halves"] = (df.p0 >= 0.3) & (df.p1 >= 0.3) & (df.p0 / df.base >= 3) & (df.p1 / df.base >= 3)
df["shell"] = pd.cut(df.atom, [-1, 4095, 8191, 16383, 40000], labels=["0-4095", "4096-8191", "8192-16383", "16384+"])
df["nreg"] = V.n_regions.reindex(df.atom).to_numpy()
print(df.groupby(["fam", "kind"]).agg(n=("atom", "size"), share_precise=("precise", "mean"), both_halves=("precise_both_halves", "mean"), n_crops_med=("n", "median")).to_string())
same = df[df.kind == "same"]
print(same.groupby(["fam", "shell"], observed=True).agg(n=("atom", "size"), share_precise=("precise", "mean")).to_string())
same = same.assign(band=pd.cut(same.nreg, [0, 199, 399, 799, 1999, 2000]))
print(same.groupby(["fam", "band"], observed=True).agg(n=("atom", "size"), share_precise=("precise", "mean")).to_string())
pv = same.pivot_table(index="atom", columns="fam", values="precise", aggfunc="first")
print("precise in gemma4 AND molmo2:", int((pv.gemma4 & pv.molmo2).sum()), " either:", int((pv.gemma4 | pv.molmo2).sum()), " of", len(pv))
sh = df[df.kind == "shuffled"].pivot_table(index="atom", columns="fam", values="precise", aggfunc="first")
print("shuffled precise in both families:", int((sh.gemma4 & sh.molmo2).sum()))
# vocabulary pollution among leaders
print("leaders with markup chars (*, #, :) :", sum(bool(re.search(r"[*#:]", t)) for t in lead.values()), "of", len(lead))
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
