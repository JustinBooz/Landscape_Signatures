#!/usr/bin/env python
"""Exact-candidate execution of s44's registered boundary refinement.

The registered move test is unchanged. Only distances to region means with at
least two queen neighbours are materialised; s44's dense implementation
computes every region distance before masking the ineligible ones.
"""

import numpy as np
from scipy import sparse


def refine_boundaries(F, lab, A1, n_iter=10, batch=8192):
    lab = lab.copy()
    K = int(lab.max()) + 1
    Ac = A1.tocoo()
    ei, ej = Ac.row, Ac.col
    for _ in range(n_iter):
        cnt = np.bincount(lab, minlength=K).astype(np.float64)
        mean = np.zeros((K, F.shape[1]))
        np.add.at(mean, lab, F)
        mean /= np.maximum(cnt, 1)[:, None]
        diff = lab[ei] != lab[ej]
        if not diff.any():
            break
        bi, bj = ei[diff], ej[diff]
        cand = sparse.coo_matrix((np.ones(len(bi)), (bi, lab[bj])), shape=(len(lab), K)).tocsr()
        cand.sum_duplicates()
        own = ((F - mean[lab]) ** 2).sum(1)
        moved = 0
        cells = np.unique(bi)
        candidates = cand[cells].tocoo()
        eligible = candidates.data >= 2
        row = candidates.row[eligible]
        col = candidates.col[eligible]
        distances = np.empty(len(row), np.float64)
        for start in range(0, len(row), batch):
            end = min(start + batch, len(row))
            delta = F[cells[row[start:end]]] - mean[col[start:end]]
            distances[start:end] = (delta ** 2).sum(1)
        bd = np.full(len(cells), np.inf)
        np.minimum.at(bd, row, distances)
        best = np.full(len(cells), K, np.int32)
        tie = distances == bd[row]
        np.minimum.at(best, row[tie], col[tie])
        best[best == K] = 0
        order = np.argsort(bd - own[cells])
        for c, r, d in zip(cells[order], best[order], bd[order]):
            if d < own[c] and cnt[lab[c]] > 3 and r != lab[c]:
                cnt[lab[c]] -= 1
                cnt[r] += 1
                lab[c] = r
                moved += 1
        if moved == 0:
            break
    return lab
