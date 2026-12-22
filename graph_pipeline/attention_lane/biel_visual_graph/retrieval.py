"""Arrangement-sensitive matching of retrieval graphs (recipe bvg-retrieval-v1, retrieval_recipe.json; registered before the panel).

A retrieval graph is (F (k, 1024) node features, a (k,) masses as fractions of the image's retained cells, x (k, 2) centroids in grid
fractions, A = sum a = indexed mass). Stage 2 solves exact optimal transport between two graphs (HiGHS linear programmes):

  c_ij = max(0, cos(F_i, G_j))     p_ij = exp(-|x_i - y_j|^2 / 2 s^2)     rho_ijkl = exp(-|(x_k - x_i) - (y_l - y_j)|^2 / 2 s^2),  s = 0.15
  whole scene: marginals a / A and b / B (balanced), kappa = sqrt(A B);  subgraph: rows a_i exactly, columns <= b_j, scores / sum a, kappa = 1
  T_c = argmin sum T (1 - c)      S_content  = kappa sum T_c c
  T_a = argmin sum T (1 - c p)    S_position = kappa sum T_a c p
  S_relations = kappa sum_{i != k} sum_{j, l} T_a_ij T_a_kl c_ij c_kl rho_ijkl / sum_{i != k} w_i w_k   (w the row marginals)
  S_arrangement = (S_position + S_relations) / 2       S_combined = (S_content + S_arrangement) / 2

Evidence lists every non-zero transport entry and the pair terms (largest first, remainder summed); the listed contributions reproduce each
score (tested). These are explicit graph similarities; they are not an explanation of the field model's learned latent."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

SIGMA, SEED, PAIR_LIST = 0.15, 20261022, 40
MODES = ('combined', 'content', 'arrangement', 'positions_shuffled', 'spatial_off')
TRANSFORMS = ('none', 'reflect_lr')


def quantize(F):
    """Stream quantisation of unit node features: int8 and float16 scale (scale = max|x| / 127)."""
    F = np.asarray(F, np.float32); s = np.maximum(np.abs(F).max(-1) / 127.0, 1e-8)
    return np.clip(np.round(F / s[..., None]), -127, 127).astype(np.int8), s.astype(np.float16)


def dequantize(q, s):
    F = np.asarray(q, np.float32) * np.asarray(s, np.float32)[..., None]; return F / np.maximum(np.linalg.norm(F, axis=-1, keepdims=True), 1e-12)


class Graph:
    """A retrieval graph: features (dequantised), masses, centroids, node ids (for evidence) and the indexed mass A."""
    def __init__(self, F, a, x, ids, A=None, retained_cells=None):
        self.F = np.asarray(F, np.float32); self.a = np.asarray(a, np.float64); self.x = np.asarray(x, np.float64); self.ids = list(ids)
        self.A = float(self.a.sum()) if A is None else float(A); self.retained_cells = retained_cells

    def transformed(self, transform):
        if transform == 'none': return self
        if transform == 'reflect_lr': x = self.x.copy(); x[:, 1] = 1.0 - x[:, 1]; return Graph(self.F, self.a, x, self.ids, self.A, self.retained_cells)
        raise ValueError(f'unknown transform {transform}')

    def shuffled(self, seed=SEED):
        """The positions-shuffled control: centroids permuted by a seeded derangement (node order); content and masses unchanged."""
        k = len(self.a)
        if k < 2: return Graph(self.F, self.a, self.x, self.ids, self.A, self.retained_cells), False
        g = np.random.default_rng(seed)
        while True:
            p = g.permutation(k)
            if not np.any(p == np.arange(k)): break
        return Graph(self.F, self.a, self.x[p], self.ids, self.A, self.retained_cells), True


_AEQ = {}


def _constraints(k, m, partial):
    key = (k, m, partial)
    if key not in _AEQ:
        rows = sparse.csr_matrix(sparse.kron(sparse.eye(k), np.ones((1, m)))); cols = sparse.csr_matrix(sparse.kron(np.ones((1, k)), sparse.eye(m)))
        _AEQ[key] = (sparse.csr_matrix(rows), sparse.csr_matrix(cols)) if partial else (sparse.csr_matrix(sparse.vstack([rows, cols[:-1]])), None)
    return _AEQ[key]


def transport(cost, w_rows, w_cols, partial=False):
    """Exact optimal transport plan (k, m) minimising sum T cost. Balanced: row sums w_rows, column sums w_cols (equal totals). Partial: row
    sums w_rows exactly, column sums <= w_cols."""
    k, m = cost.shape
    if partial:
        Aeq, Aub = _constraints(k, m, True); res = linprog(cost.ravel(), A_eq=Aeq, b_eq=w_rows, A_ub=Aub, b_ub=w_cols, bounds=(0, None), method='highs')
    else:
        Aeq, _ = _constraints(k, m, False); res = linprog(cost.ravel(), A_eq=Aeq, b_eq=np.concatenate([w_rows, w_cols[:-1]]), bounds=(0, None), method='highs')
    if res.status != 0: raise RuntimeError(f'transport LP failed: {res.message}')
    T = res.x.reshape(k, m); T[T < 1e-12] = 0.0; return T


def similarities(q, r):
    c = np.clip(q.F @ r.F.T, 0.0, None).astype(np.float64); d2 = ((q.x[:, None, :] - r.x[None, :, :]) ** 2).sum(-1); p = np.exp(-d2 / (2 * SIGMA ** 2)); return c, p


def relation_term(T, c, qx, rx, w):
    """sum_{i != k} sum_{j, l} T_ij T_kl c_ij c_kl rho_ijkl / sum_{i != k} w_i w_k over the plan's non-zero entries; returns (value, pair list)."""
    I, J = np.nonzero(T); t = T[I, J]; cc = c[I, J]; denom = float(w.sum() ** 2 - (w ** 2).sum())
    if len(I) < 2 or denom <= 0: return 0.0, np.zeros((0, 3)), denom
    dq = qx[I][None, :, :] - qx[I][:, None, :]; dr = rx[J][None, :, :] - rx[J][:, None, :]; rho = np.exp(-((dq - dr) ** 2).sum(-1) / (2 * SIGMA ** 2))
    Wt = (t * cc)[:, None] * (t * cc)[None, :] * rho; Wt[I[:, None] == I[None, :]] = 0.0
    return float(Wt.sum() / denom), Wt, denom


def match(q, r, scope='whole', want_evidence=False):
    """All scores of query graph q against reference graph r (both plans solved). Returns a dict of scores (and evidence when asked)."""
    if not len(q.a) or not len(r.a): return dict(content=0.0, position=0.0, relations=0.0, arrangement=0.0, combined=0.0, empty=True)
    c, p = similarities(q, r)
    if scope == 'whole':
        wq, wr = q.a / q.a.sum(), r.a / r.a.sum(); kappa = float(np.sqrt(q.A * r.A)); partial = False; norm = 1.0
    else:
        tot = float(q.a.sum()); scale = max(1.0, tot / max(float(r.a.sum()), 1e-12)); wq, wr = q.a.copy(), r.a * scale; kappa = 1.0; partial = True; norm = tot
    Tc = transport(1.0 - c, wq, wr, partial); Ta = transport(1.0 - c * p, wq, wr, partial)
    S_c = kappa * float((Tc * c).sum()) / norm; S_p = kappa * float((Ta * c * p).sum()) / norm
    rel, Wt, denom = relation_term(Ta, c, q.x, r.x, wq); S_r = kappa * rel
    out = dict(content=S_c, position=S_p, relations=S_r, arrangement=(S_p + S_r) / 2, combined=(S_c + (S_p + S_r) / 2) / 2, kappa=kappa, empty=False, single_node=len(q.a) < 2)
    if want_evidence: out['evidence'] = evidence(q, r, c, p, Tc, Ta, Wt, denom, kappa, norm, scope)
    return out


def evidence(q, r, c, p, Tc, Ta, Wt, denom, kappa, norm, scope):
    """Correspondences and pair terms whose listed contributions (+ remainder) reproduce every score."""
    def corr(T, kind):
        I, J = np.nonzero(T); items = []
        for i, j in zip(I, J):
            e = dict(query_node=q.ids[i], reference_node=r.ids[j], mass=float(T[i, j]), content_similarity=float(c[i, j]), position_agreement=float(p[i, j]))
            if kind == 'content': e['contribution_content'] = kappa * float(T[i, j] * c[i, j]) / norm
            else: e['contribution_position'] = kappa * float(T[i, j] * c[i, j] * p[i, j]) / norm
            items.append(e)
        return sorted(items, key=lambda e: -e.get('contribution_content', e.get('contribution_position', 0)))
    I, J = np.nonzero(Ta); pairs = []
    if len(I) >= 2 and denom > 0:
        vals = kappa * Wt / denom; iu = np.triu_indices(len(I), 1); v2 = vals[iu] + vals.T[iu]; order = np.argsort(-v2)
        for o in order[:PAIR_LIST]:
            e, f = iu[0][o], iu[1][o]
            if v2[o] <= 0: break
            pairs.append(dict(query_pair=[q.ids[I[e]], q.ids[I[f]]], reference_pair=[r.ids[J[e]], r.ids[J[f]]], contribution_relations=float(v2[o]),
                              query_displacement=(q.x[I[f]] - q.x[I[e]]).round(6).tolist(), reference_displacement=(r.x[J[f]] - r.x[J[e]]).round(6).tolist()))
        listed = float(sum(x['contribution_relations'] for x in pairs)); total = float(v2.sum())
    else: listed = total = 0.0
    cc, ca = corr(Tc, 'content'), corr(Ta, 'arrangement')
    unmatched_ref = [r.ids[j] for j in range(len(r.a)) if Ta[:, j].sum() <= 0]
    weak = float(Ta[c < 0.5].sum()) / (1.0 if scope == 'whole' else norm)
    return dict(content_plan=cc, arrangement_plan=ca, relation_pairs=pairs, relation_pairs_remainder=total - listed,
                reconstruction=dict(content=sum(e['contribution_content'] for e in cc), position=sum(e['contribution_position'] for e in ca), relations=listed + (total - listed),
                                    combined_formula='(content + (position + relations) / 2) / 2'),
                coverage=dict(query_indexed_mass=q.A, reference_indexed_mass=r.A, query_unindexed_mass=1 - q.A, reference_unindexed_mass=1 - r.A, kappa=kappa,
                              weakly_similar_transported_mass=weak, reference_nodes_without_mass=unmatched_ref, scope=scope),
                note='explicit graph similarity of measured teacher features and image-plane positions; not an explanation of the field model')


def score_of(m, mode):
    return dict(combined=m['combined'], content=m['content'], spatial_off=m['content'], arrangement=m['arrangement'], positions_shuffled=m['combined'])[mode]
