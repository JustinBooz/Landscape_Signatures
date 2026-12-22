# SYNTHETIC ONLY (2026-09-21, statistic spec for s37c source 3). No real atom crop is read.
# Question: which per-term statistic for "term presence in ON crops (n=100) vs OFF crops (n=5000)" gives a label-
# permutation maxT null that no single term dominates, across presence rates 0.02 % .. 85 %?
# The control spectrum is the MEASURED gemma4 control-crop spectrum (s37c_stat_ctrl_rates.py; control crops only),
# terms independent Bernoulli. Compared, all on the same permutations:
#   A  current s37c: pole_terms.fw_z verbatim (Monroe variance, prior a_w = n_ON * p_w/sum p, a0 = n_ON), |z| maxT
#   B  Haldane-Anscombe log-odds (+0.5 per cell) with the Monroe variance 1/(y1+c)+1/(y0+c), signed maxT
#   C  Haldane-Anscombe log-odds with the FULL binomial (Woolf) variance, signed maxT
#   C2 as C but two-sided |z| maxT (to isolate the sign issue)
#   D  exact one-sided hypergeometric (Fisher) upper-tail p per term, Westfall-Young single-step minP (= maxT on -log p)
# Memory < 1 GB; threads capped.
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"
import json, sys, time, resource
import numpy as np
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, B, N_ON, N_OFF, ALPHA, C = 20260921, 200, 100, 5000, 0.05, 0.5
rng = np.random.default_rng(SEED)
rates = np.load(os.path.join(HERE, "s37c_stat_ctrl_rates_gemma4.npy")).astype(np.float64)   # sorted descending; [0] = "image" 0.846
rates = rates.copy(); rates[1] = 0.60                          # one term at 60 % of control crops (the assessment's case)
V = len(rates); COMMON = 0
t0 = time.time()
def log(m): print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


# ------------------------------------------------------------------ statistics (drop-in forms)
def fw_z_current(y_a, n_a, y_b, n_b, prior_p, a0):                       # pole_terms.py:185-192, verbatim algebra
    a_w = a0 * prior_p
    la = np.log((y_a + a_w) / (n_a + a0 - y_a - a_w)); lb = np.log((y_b + a_w) / (n_b + a0 - y_b - a_w))
    return (la - lb) / np.sqrt(1.0 / (y_a + a_w) + 1.0 / (y_b + a_w))


def z_monroe_haldane(y1, n1, y0, n0, c=C):
    d = np.log((y1 + c) / (n1 - y1 + c)) - np.log((y0 + c) / (n0 - y0 + c))
    return d / np.sqrt(1.0 / (y1 + c) + 1.0 / (y0 + c))


def logodds_z(y1, n1, y0, n0, c=C):
    """Haldane-Anscombe (= Jeffreys Beta(1/2,1/2) pseudo-count) log-odds ratio of presence, ON vs OFF, divided by its
    full binomial (Woolf / delta-method) standard error. Vectorised over any broadcastable shape."""
    a, b, d, e = y1 + c, n1 - y1 + c, y0 + c, n0 - y0 + c
    return (np.log(a) - np.log(b) - np.log(d) + np.log(e)) / np.sqrt(1.0 / a + 1.0 / b + 1.0 / d + 1.0 / e)


def _lnC(a, b):
    ok = (b >= 0) & (b <= a)
    out = gammaln(a + 1.0) - gammaln(np.where(ok, b, 0) + 1.0) - gammaln(np.where(ok, a - b, 0) + 1.0)
    return np.where(ok, out, -np.inf)


def hyper_log_sf_table(K, N, n):
    """(V, n+1) table T[w, y] = log P(Y_w >= y), Y_w ~ Hypergeometric(N crops, K_w present, n ON draws): the EXACT
    null law of the ON count of term w under label permutation (margins fixed)."""
    y = np.arange(n + 1, dtype=np.float64)[None, :]
    K = K.astype(np.float64)[:, None]
    lp = _lnC(K, y) + _lnC(N - K, n - y) - _lnC(np.float64(N), np.float64(n))
    with np.errstate(invalid="ignore"):
        T = np.logaddexp.accumulate(lp[:, ::-1], axis=1)[:, ::-1]
    return np.minimum(T, 0.0)


# ------------------------------------------------------------------ one atom, all statistics on the same permutations
def rate_bin(r):
    return np.digitize(r, [0.001, 0.01, 0.1, 0.5])                              # 0:<0.1% 1:0.1-1% 2:1-10% 3:10-50% 4:>50%


def one_atom(X_on, X_off):
    Pr = np.vstack([X_on, X_off]).astype(np.float32); N = Pr.shape[0]
    K = Pr.sum(0).astype(np.float64); y1 = X_on.sum(0).astype(np.float64)
    O = np.zeros((B, N), np.float32)
    for b in range(B):
        O[b, rng.choice(N, N_ON, replace=False)] = 1.0
    Y = (O @ Pr).astype(np.float64)                                               # (B, V) ON counts under permutation
    out = {}
    prior = np.maximum(Pr.mean(0), 1e-5).astype(np.float64); prior /= prior.sum()
    zA = fw_z_current(y1, N_ON, K - y1, N_OFF, prior, float(N_ON)); nA = fw_z_current(Y, N_ON, K - Y, N_OFF, prior[None], float(N_ON))
    out["A_current_abs"] = (zA, np.abs(nA), np.abs(zA), zA > 0)
    out["A2_current_signed"] = (zA, nA, zA, zA > 0)
    zB = z_monroe_haldane(y1, N_ON, K - y1, N_OFF); nB = z_monroe_haldane(Y, N_ON, K - Y, N_OFF)
    out["B_monroe_haldane_signed"] = (zB, nB, zB, zB > 0)
    zC = logodds_z(y1, N_ON, K - y1, N_OFF); nC = logodds_z(Y, N_ON, K - Y, N_OFF)
    out["C_full_signed"] = (zC, nC, zC, zC > 0)
    out["C2_full_abs"] = (zC, np.abs(nC), np.abs(zC), zC > 0)
    T = hyper_log_sf_table(K, N, N_ON); idx = np.arange(V)
    sD = -T[idx, y1.astype(int)]; nD = -T[idx[None, :], Y.astype(int)]
    out["D_exact_minP"] = (sD, nD, sD, np.ones(V, bool))
    res = {}
    for k, (stat, nullmat, obs, pos) in out.items():
        mx = nullmat.max(1); am = nullmat.argmax(1)
        p = (1.0 + (mx[None, :] >= obs[:, None]).sum(1)) / (B + 1.0)
        res[k] = {"sig": (p <= ALPHA) & pos, "argmax": am, "bar95": float(np.quantile(mx, 0.95)),
                  "null_sd_common": float(nullmat[:, COMMON].std()) if k != "D_exact_minP" else None,
                  "stat": stat}
    return res


def draw(p, n):
    return (rng.random((n, V)) < p[None, :]).astype(np.uint8)


X_off = draw(rates, N_OFF)
KEYS = ["A_current_abs", "A2_current_signed", "B_monroe_haldane_signed", "C_full_signed", "C2_full_abs", "D_exact_minP"]
pool2 = np.flatnonzero((rates >= 0.015) & (rates <= 0.025)); pool_rare = np.flatnonzero((rates >= 0.002) & (rates <= 0.005))
ARMS = [("null", int(os.environ.get("N_NULL", "200"))), ("planted_2to30", 30), ("weak_2to10", 30), ("rare_03to10", 30), ("common60_to95", 30)]
AMCOUNT = {k: np.zeros(V, np.int64) for k in KEYS}
summary = {k: {"argmax_common_share": [], "argmax_bin": [], "bar95": [], "null_any": [], "null_sd_common": []} for k in KEYS}
power = {k: {} for k in KEYS}
for arm, n_atoms in ARMS:
    hits = {k: [] for k in KEYS}
    for i in range(n_atoms):
        p = rates.copy()
        if arm == "planted_2to30":
            pl = rng.choice(pool2, 3, replace=False); p[pl] = 0.30
        elif arm == "weak_2to10":
            pl = rng.choice(pool2, 3, replace=False); p[pl] = 0.10
        elif arm == "rare_03to10":
            pl = rng.choice(pool_rare, 3, replace=False); p[pl] = 0.10
        elif arm == "common60_to95":
            pl = np.array([1]); p[1] = 0.95
        else:
            pl = np.array([], int)
        r = one_atom(draw(p, N_ON), X_off)
        for k in KEYS:
            s = r[k]["sig"]
            if arm == "null":
                summary[k]["argmax_common_share"].append(float((r[k]["argmax"] == COMMON).mean()))
                AMCOUNT[k] += np.bincount(r[k]["argmax"], minlength=V)
                summary[k]["argmax_bin"].append(np.bincount(rate_bin(rates[r[k]["argmax"]]), minlength=5).tolist())
                summary[k]["bar95"].append(r[k]["bar95"]); summary[k]["null_any"].append(bool(s.any()))
                summary[k]["null_sd_common"].append(r[k]["null_sd_common"])
            else:
                hits[k].append(float(s[pl].mean()))
    if arm != "null":
        for k in KEYS:
            power[k][arm] = {"planted_term_recovery": float(np.mean(hits[k])), "atoms_any_planted": float(np.mean([h > 0 for h in hits[k]]))}
    log(f"arm {arm} done ({n_atoms} atoms)")

out = {"term_share_per_rate_bin(<0.1%,0.1-1%,1-10%,10-50%,>50%)": (np.bincount(rate_bin(rates), minlength=5) / V).round(4).tolist(), "spectrum": {"V": V, "n_on": N_ON, "n_off": N_OFF, "B": B, "common_rate": float(rates[COMMON]), "rate_60_term": 0.60},
       "null": {}, "power": power}
for k in KEYS:
    s = summary[k]; bins = np.array(s["argmax_bin"]).sum(0)
    out["null"][k] = {"fwer_any_term": float(np.mean(s["null_any"])), "argmax_is_common_word_share": float(np.mean(s["argmax_common_share"])),
                      "argmax_rate_bin_share(<0.1%,0.1-1%,1-10%,10-50%,>50%)": (bins / bins.sum()).round(3).tolist(),
                      "bar95_median": float(np.median(s["bar95"])),
                      "top_single_term_share_of_maxima": float(AMCOUNT[k].max() / AMCOUNT[k].sum()), "top_term_rate": float(rates[AMCOUNT[k].argmax()]),
                      "distinct_argmax_terms": int((AMCOUNT[k] > 0).sum()),
                      "null_sd_of_common_word_stat": (float(np.nanmean([x for x in s["null_sd_common"] if x is not None])) if k != "D_exact_minP" else None)}
# closed-form checks the spec quotes
chk = {}
prior60 = 0.60 / (rates.sum())
chk["current_z_60pct_ctrl_all_100_on"] = float(fw_z_current(100.0, 100, 3000.0, 5000, prior60, 100.0))
chk["current_z_60pct_ctrl_95_on"] = float(fw_z_current(95.0, 100, 3000.0, 5000, prior60, 100.0))
chk["full_z_60pct_ctrl_95_on"] = float(logodds_z(95.0, 100, 3000.0, 5000))
chk["full_z_60pct_ctrl_100_on"] = float(logodds_z(100.0, 100, 3000.0, 5000))
T = hyper_log_sf_table(np.array([3095.0, 3100.0]), 5100, 100)
chk["exact_log10p_60pct_ctrl_95_on"] = float(T[0, 95] / np.log(10)); chk["exact_log10p_60pct_ctrl_100_on"] = float(T[1, 100] / np.log(10))
for y1, K in ((2, 20), (3, 20), (4, 20), (3, 5), (1, 1), (2, 2)):
    Tt = hyper_log_sf_table(np.array([float(K)]), 5100, 100)
    chk[f"rare_K{K}_y{y1}"] = {"full_z": round(float(logodds_z(float(y1), 100, float(K - y1), 5000)), 3),
                               "exact_p": float(np.exp(Tt[0, y1])), "gauss_p_of_z": float(0.5 * __import__('math').erfc(float(logodds_z(float(y1), 100, float(K - y1), 5000)) / 2 ** 0.5))}
# variance-inflation ratio of the Monroe approximation at the observed common-word rate (null expectation)
for r_ in (0.02, 0.2, 0.5, 0.846):
    y1, y0 = r_ * 100, r_ * 5000
    full = 1 / (y1 + C) + 1 / (100 - y1 + C) + 1 / (y0 + C) + 1 / (5000 - y0 + C); mon = 1 / (y1 + C) + 1 / (y0 + C)
    chk[f"sd_inflation_monroe_at_{r_}"] = round(float(np.sqrt(full / mon)), 3)
out["checks"] = chk
out["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
json.dump(out, open(os.path.join(HERE, "s37c_stat_synthetic.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
