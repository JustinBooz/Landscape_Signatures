# SYNTHETIC ONLY (2026-09-21): prototype of the battery arms proposed for the corrected s37c statistic. No real crop read.
# Statistic under test: exact one-sided hypergeometric (Fisher) p per term + Westfall-Young single-step minP over terms,
#   (U) unstratified: labels permuted over all ON u OFF crops;
#   (S) capture-stratified: labels permuted WITHIN capture strata (source), per-term null law = convolution of the
#       per-stratum hypergeometrics (exact) -> enrichment explained by the atom's capture mix cannot validate a term.
# World: the measured gemma4 control-crop spectrum (s37c_stat_ctrl_rates_gemma4.npy) for content terms, identical in
# every source; 8 sources at the measured control shares; one NUISANCE term that is a pure function of source
# (30 % of google crops, 0.3 % elsewhere); one COMMON term at 80 % everywhere (never lifted).
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"
import json, time, resource
import numpy as np
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, B, N_ON, N_OFF, ALPHA = 20260922, 200, 100, 5000, 0.05
rng = np.random.default_rng(SEED)
rates = np.load(os.path.join(HERE, "s37c_stat_ctrl_rates_gemma4.npy")).astype(np.float64).copy()
V = len(rates); COMMON, NUIS = 0, V - 1                       # last (rarest) slot becomes the nuisance term
rates[COMMON] = 0.80
SRC_SHARE = np.array([0.404, 0.22, 0.171, 0.116, 0.055, 0.014, 0.01, 0.009])   # measured control shares; index 2 = google
GOOGLE = 2
n_off_s = np.round(SRC_SHARE / SRC_SHARE.sum() * N_OFF).astype(int); n_off_s[0] += N_OFF - n_off_s.sum()
t0 = time.time()
def log(m): print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


def rates_for(src):
    p = rates.copy(); p[NUIS] = 0.30 if src == GOOGLE else 0.003
    return p


def draw_mix(counts, lift=None):
    rows, lab = [], []
    for s, c in enumerate(counts):
        if c == 0:
            continue
        p = rates_for(s)
        if lift is not None:
            p[lift[0]] = lift[1]
        rows.append((rng.random((c, V)) < p[None, :]).astype(np.uint8)); lab += [s] * c
    return np.vstack(rows), np.array(lab)


def _lnC(a, b):
    ok = (b >= 0) & (b <= a)
    out = gammaln(a + 1.0) - gammaln(np.where(ok, b, 0) + 1.0) - gammaln(np.where(ok, a - b, 0) + 1.0)
    return np.where(ok, out, -np.inf)


def hyper_pmf(K, N, n):                                    # (V, n+1) exact pmf of the ON count
    y = np.arange(n + 1, dtype=np.float64)[None, :]; K = K.astype(np.float64)[:, None]
    return np.exp(_lnC(K, y) + _lnC(N - K, n - y) - _lnC(np.float64(N), np.float64(n)))


def log_sf_from_pmf(pmf):                                  # log P(Y >= y), floor at the smallest double
    sf = np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1]
    return np.log(np.clip(sf, 1e-300, 1.0))


def strat_log_sf(P, on_mask, strata):
    """Exact per-term null law of the total ON count when labels are permuted within strata: convolution of the
    per-stratum hypergeometric pmfs. Returns (V, n_on+1) log upper-tail table."""
    out = None
    for s in np.unique(strata):
        m = strata == s; n_s = int(on_mask[m].sum())
        if n_s == 0:
            continue
        q = hyper_pmf(P[m].sum(0), int(m.sum()), n_s)
        if out is None:
            out = q; continue
        new = np.zeros((V, out.shape[1] + q.shape[1] - 1))
        for k in range(q.shape[1]):
            new[:, k:k + out.shape[1]] += out * q[:, k:k + 1]
        out = new
    return log_sf_from_pmf(out)


def perm_matrix(on_mask, strata=None):
    N = len(on_mask); O = np.zeros((B, N), np.float32)
    groups = [np.arange(N)] if strata is None else [np.flatnonzero(strata == s) for s in np.unique(strata)]
    for b in range(B):
        for g in groups:
            k = int(on_mask[g].sum())
            if k:
                O[b, rng.choice(g, k, replace=False)] = 1.0
    return O


def minP_test(P, on_mask, strata=None):
    Pf = P.astype(np.float32); y1 = P[on_mask].sum(0).astype(int)
    T = strat_log_sf(P, on_mask, strata) if strata is not None else log_sf_from_pmf(hyper_pmf(P.sum(0), len(on_mask), int(on_mask.sum())))
    O = perm_matrix(on_mask, strata); Y = (O @ Pf).astype(int)
    idx = np.arange(V); s_obs = -T[idx, y1]; s_null = -T[idx[None, :], Y]
    mx = np.sort(s_null.max(1))
    p = (1.0 + B - np.searchsorted(mx, s_obs, side="left")) / (B + 1.0)
    return p <= ALPHA, s_null.argmax(1)


X_off, lab_off = draw_mix(n_off_s)
MIX_CTRL = np.round(SRC_SHARE / SRC_SHARE.sum() * N_ON).astype(int); MIX_CTRL[0] += N_ON - MIX_CTRL.sum()
MIX_GOOG = np.zeros(8, int); MIX_GOOG[GOOGLE] = 80; MIX_GOOG[0] = 20            # an atom whose crops are 80 % google
pool2 = np.flatnonzero((rates >= 0.015) & (rates <= 0.025))
ARMS = [("null_ctrl_mix", MIX_CTRL, None, 200), ("null_google_mix", MIX_GOOG, None, 100),
        ("planted_ctrl_mix", MIX_CTRL, "2to30", 30), ("planted_google_mix", MIX_GOOG, "2to30", 30)]
res = {}
for arm, mix, kind, n_atoms in ARMS:
    rec = {"U": {"any_false": [], "nuis": [], "rec": [], "common_argmax": []}, "S": {"any_false": [], "nuis": [], "rec": [], "common_argmax": []}}
    for i in range(n_atoms):
        pl = rng.choice(pool2, 3, replace=False) if kind else np.array([], int)
        # planted terms lifted to 30 % in every source of the atom's crops
        rows, lab = [], []
        for s, c in enumerate(mix):
            if c == 0:
                continue
            p = rates_for(s); p[pl] = 0.30
            rows.append((rng.random((c, V)) < p[None, :]).astype(np.uint8)); lab += [s] * c
        X_on = np.vstack(rows); lab_on = np.array(lab)
        P = np.vstack([X_on, X_off]); on_mask = np.zeros(len(P), bool); on_mask[: len(X_on)] = True
        strata = np.concatenate([lab_on, lab_off])
        for key, st in (("U", None), ("S", strata)):
            sig, am = minP_test(P, on_mask, st)
            false = sig.copy(); false[pl] = False; false[NUIS] = False
            rec[key]["any_false"].append(bool(false.any())); rec[key]["nuis"].append(bool(sig[NUIS]))
            rec[key]["common_argmax"].append(float((am == COMMON).mean()))
            if kind:
                rec[key]["rec"].append(float(sig[pl].mean()))
    res[arm] = {k: {"fwer_content_terms": float(np.mean(v["any_false"])), "nuisance_term_validated": float(np.mean(v["nuis"])),
                    "common_word_share_of_perm_maxima": float(np.mean(v["common_argmax"])),
                    "planted_recovery": (float(np.mean(v["rec"])) if v["rec"] else None)} for k, v in rec.items()}
    log(f"{arm}: {json.dumps(res[arm])}")
res["_meta"] = {"V": V, "B": B, "n_on": N_ON, "n_off": N_OFF, "n_off_by_source": n_off_s.tolist(), "common_rate": 0.80,
                "nuisance": "30 % in google crops, 0.3 % elsewhere", "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
json.dump(res, open(os.path.join(HERE, "s37c_stat_battery_proto.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
