"""
Validation gate for the s19 GPU port (2026-06-08). Compares the GPU helpers in
s19_gpu against the CPU helpers in s19_unit_geometry on the EXACT operations s19
uses, with fp32 inputs (as in the real run). The GPU path is trusted ONLY if the
null statistics match: dim(R) counts EXACT, spectra/shared within tight tol,
TwoNN IDs within tol, Grassmann within tol. Prints PASS/FAIL.
"""
import numpy as np
import s19_unit_geometry as s19          # CPU helpers
import s19_gpu
import rigor

rng = np.random.default_rng(0)
dev = s19_gpu.device()
assert dev is not None, "no GPU device — set S19_DEVICE=cuda"
fails = []


def chk(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


# ---- Test 1: CHAINS null (cov + leading_subspace + shared_subspace_dim) -------
print("Test 1: chains_null_batched vs CPU loop")
r, m_sub, tau, B = 60, 8, 0.5, 64
sizes = [120, 90, 150, 80, 110]          # 5 children of varying size
n_pool = sum(sizes)
pool_Z = rng.standard_normal((n_pool, r)).astype(np.float32)
perms = np.stack([rng.permutation(n_pool) for _ in range(B)])
n_lead = m_sub
# CPU reference (exactly as s19's else-branch)
c_dimR = np.empty(B, np.int32); c_shared = np.empty(B); c_spec = np.empty((B, n_lead))
for b in range(B):
    fr = []; o = 0
    for sz in sizes:
        Zc = pool_Z[perms[b][o:o + sz]]; o += sz
        fr.append(s19.leading_subspace(s19.cov_of(Zc), m_sub))
    dR, _, sp = s19.shared_subspace_dim(fr, tau)
    c_dimR[b] = dR; c_shared[b] = float(sp[:max(dR, 1)].sum()); c_spec[b] = sp[:n_lead]
g_dimR, g_shared, g_spec = s19_gpu.chains_null_batched(
    pool_Z, sizes, perms, m_sub, tau, n_lead, dev=dev)
chk("dim_R exact match", np.array_equal(c_dimR, g_dimR),
    f"(CPU {c_dimR.min()}-{c_dimR.max()}, mismatches={int((c_dimR != g_dimR).sum())})")
chk("shared_var close", np.allclose(c_shared, g_shared, rtol=1e-4, atol=1e-5),
    f"(max abs diff {np.abs(c_shared - g_shared).max():.2e})")
chk("spectrum close", np.allclose(c_spec, g_spec, rtol=1e-4, atol=1e-5),
    f"(max abs diff {np.abs(c_spec - g_spec).max():.2e})")

# ---- Test 2: per-level TwoNN null ---------------------------------------------
print("Test 2: level_null_twonn vs CPU rigor.twonn")
N, d = 20000, 48
Zs = rng.standard_normal((N, d)).astype(np.float32)
rB_, rA, npr_t = 800, 200, 500
Mn = 40
samp = np.stack([rng.choice(N, rB_, replace=False) for _ in range(Mn)])
idd = s19_gpu.level_null_twonn(Zs, samp, [rB_, rA, npr_t], dev=dev)
c_idB = np.empty(Mn); c_idA = np.empty(Mn); c_ids = np.empty(Mn)
for i in range(Mn):
    Xb = Zs[samp[i]]
    c_idB[i] = rigor.twonn_intrinsic_dimension(Xb[:min(rB_, 1000)], seed=0)
    c_idA[i] = rigor.twonn_intrinsic_dimension(Xb[:rA][:min(rA, 1000)], seed=0)
    c_ids[i] = rigor.twonn_intrinsic_dimension(Xb[:npr_t][:min(npr_t, 1000)], seed=0)
chk("twonn idB close", np.allclose(c_idB, idd[rB_], rtol=1e-3, atol=1e-3),
    f"(max abs diff {np.abs(c_idB - idd[rB_]).max():.2e})")
chk("twonn idA close", np.allclose(c_idA, idd[rA], rtol=1e-3, atol=1e-3),
    f"(max abs diff {np.abs(c_idA - idd[rA]).max():.2e})")
chk("twonn ids close", np.allclose(c_ids, idd[npr_t], rtol=1e-3, atol=1e-3),
    f"(max abs diff {np.abs(c_ids - idd[npr_t]).max():.2e})")

# ---- Test 3: Grassmann matrix -------------------------------------------------
print("Test 3: grassmann_matrix vs CPU grassmann_dist")
CF = [np.linalg.qr(rng.standard_normal((r, m_sub)))[0].astype(np.float32) for _ in range(6)]
Dg_c = np.zeros((6, 6))
for a in range(6):
    for c in range(a + 1, 6):
        Dg_c[a, c] = Dg_c[c, a] = s19.grassmann_dist(CF[a], CF[c])
Dg_g = s19_gpu.grassmann_matrix(CF, dev=dev)
chk("grassmann close", np.allclose(Dg_c, Dg_g, rtol=1e-4, atol=1e-5),
    f"(max abs diff {np.abs(Dg_c - Dg_g).max():.2e})")

print("\n=== " + ("ALL PASS — GPU path is faithful" if not fails
                  else f"FAILURES: {fails}") + " ===")
