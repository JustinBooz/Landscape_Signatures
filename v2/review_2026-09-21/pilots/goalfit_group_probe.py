"""Re-implements s40b.group_seeds (union-find, different atoms, token Jaccard >= 0.5) on a few real frames (pilot mode = all seeds)."""
import os, sys, json
import numpy as np
FIT = "/media/jubooz/EXTERNAL_3/v2_native_seeds/fit"; G = 33
stem = sys.argv[1]; nf = int(sys.argv[2])
c = np.load(os.path.join(FIT, f"{stem}.contrib.npy"), allow_pickle=True)
by = {}
for fi, at, toks, vals in c:
    by.setdefault(int(fi), []).append((int(at), frozenset(np.asarray(toks, np.int64).tolist())))
del c
res = []
for fi in sorted(by)[:nf]:
    recs = by[fi]; n = len(recs); parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    # index by token to avoid n^2 over disjoint pairs
    tok_index = {}
    for i, (a, s) in enumerate(recs):
        for t in s: tok_index.setdefault(t, []).append(i)
    seen = set()
    for i, (a, s) in enumerate(recs):
        cand = set(j for t in s for j in tok_index[t] if j > i)
        for j in cand:
            if recs[j][0] == a: continue
            inter = len(s & recs[j][1])
            if inter / len(s | recs[j][1]) >= 0.5: parent[find(i)] = find(j)
    groups = {}
    for i in range(n): groups.setdefault(find(i), []).append(i)
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    boxes = []
    for v in groups.values():
        toks = set().union(*(recs[i][1] for i in v)); rr = np.array([t // G for t in toks]); cc = np.array([t % G for t in toks])
        boxes.append((rr.max() - rr.min() + 1) * (cc.max() - cc.min() + 1) / (G * G))
    boxes = np.array(boxes)
    res.append({"fit_idx": fi, "seeds": n, "groups": len(groups), "largest_groups": sizes[:3], "singleton_groups": int(sum(1 for s in sizes if s == 1)),
                "union_boxes_gt_0.5": int((boxes > 0.5).sum()), "union_boxes_gt_0.75": int((boxes > 0.75).sum())})
print(json.dumps(res, indent=0))
