import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))
import rigor
from test_id_crosscheck import _spherical_dataset_with_duplicates

X = _spherical_dataset_with_duplicates()
n = X.shape[0]
D = X @ X.T; np.fill_diagonal(D, 1.0)
d = np.sqrt(np.maximum(0, 2 - 2*D))

tol = 0.05
dm = d.copy(); dm[dm <= tol] = np.inf
sm = np.sort(dm, axis=1)
r1, r2 = sm[:,0], sm[:,1]
mu = r2/r1
print("TwoNN prefix-masked:", rigor.twonn_from_neighbor_distances(r1, r2))

ordi = np.argsort(dm, axis=1)
nn1, nn2 = ordi[:,0], ordi[:,1]
twin_pair = d[nn1, nn2] <= tol
print(f"rows whose top-2 neighbors are twins of each other: {twin_pair.mean()*100:.1f}%")
print("median mu twin-pair rows:", np.median(mu[twin_pair]))
print("median mu clean rows:    ", np.median(mu[~twin_pair]))
print("TwoNN clean rows only:   ", rigor.twonn_from_neighbor_distances(r1[~twin_pair], r2[~twin_pair]))

keep = np.ones(n, bool)
for i in range(n):
    if not keep[i]: continue
    twins = np.where((d[i] <= tol) & (np.arange(n) != i) & keep)[0]
    keep[twins] = False
Xk = X[keep]
Dk = Xk @ Xk.T; np.fill_diagonal(Dk, 1.0)
dk = np.sqrt(np.maximum(0, 2 - 2*Dk)); np.fill_diagonal(dk, np.inf)
sk = np.sort(dk, axis=1)
print(f"kept {keep.sum()}/{n}")
print("TwoNN dedup-collapsed:", rigor.twonn_from_neighbor_distances(sk[:,0], sk[:,1]))
print("LB dedup-collapsed:   ", rigor.levina_bickel_id(sk[:, :10]))
print("LB prefix-masked:     ", rigor.levina_bickel_id(np.sort(dm,axis=1)[:, :10]))
