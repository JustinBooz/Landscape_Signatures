# Synthetic demonstration (no real data): how the AS-CODED s37c.one_atom behaves when the control vocabulary contains
# common terms, vs a prototype corrected statistic (one-sided hypergeometric tail + Westfall-Young minP, and a
# Haldane/Woolf signed-maxT variant). Battery-style generator (s37c.run_battery) plus K common terms.
import sys, time, json, resource
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
import numpy as np
import s37c_region_crop_terms as T
import pole_terms as PT
from scipy.special import gammaln
_TAB = {}
def hyper_logsf_ge(y, N, K, n):
    """log P(Y >= y), Y ~ Hypergeom(N, K, n); exact, from a cached (K, y) table (N, n fixed)."""
    key = (N, n)
    if key not in _TAB:
        Ks = np.arange(N + 1)[:, None].astype(float); ys = np.arange(n + 1)[None, :].astype(float)
        lc = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)
        with np.errstate(invalid="ignore"):
            lp = lc(Ks, ys) + lc(N - Ks, n - ys) - lc(float(N), float(n))
        lp[(ys > Ks) | ((n - ys) > (N - Ks))] = -np.inf
        _TAB[key] = np.logaddexp.accumulate(lp[:, ::-1], axis=1)[:, ::-1]
    t = _TAB[key]; y = np.asarray(y).astype(int); K = np.broadcast_to(np.asarray(K).astype(int), y.shape)
    out = np.zeros(y.shape); m = y <= n; out[m] = t[K[m], np.clip(y[m], 0, n)]; out[~m] = -np.inf
    return out

def woolf_z(ya, na, yb, nb):
    la = np.log((ya + .5) / (na - ya + .5)); lb = np.log((yb + .5) / (nb - yb + .5))
    return (la - lb) / np.sqrt(1/(ya+.5) + 1/(na-ya+.5) + 1/(yb+.5) + 1/(nb-yb+.5))

def corrected(P, on, off, n_perm, rng):
    rows = np.concatenate([on, off]); Pr = P[rows].astype(np.float32); N = len(rows); na = len(on); nb = N - na
    K = Pr.sum(0); ya = Pr[:na].sum(0)
    O = np.zeros((n_perm, N), np.float32)
    for p in range(n_perm):
        O[p, rng.choice(N, na, replace=False)] = 1
    yn = O @ Pr
    # (a) one-sided hypergeometric tail p per term, Westfall-Young minP over terms
    lp = hyper_logsf_ge(ya, N, K, na); lpn = hyper_logsf_ge(yn, N, K[None], na)
    minp = lpn.min(1); fw_minp = (1 + (minp[None, :] <= lp[:, None]).sum(1)) / (n_perm + 1)
    # (b) Haldane/Woolf z, signed maxT
    z = woolf_z(ya, na, K - ya, nb); zn = woolf_z(yn, na, K[None] - yn, nb)
    mx = zn.max(1); fw_w = (1 + (mx[None, :] >= z[:, None]).sum(1)) / (n_perm + 1)
    return (fw_minp <= .05), (fw_w <= .05) & (z > 0), float(np.quantile(mx, .95)), np.bincount(zn.argmax(1), minlength=Pr.shape[1])

def arm(commons, n_perm=100, seed=T.SEED, n_each=30):
    rng = np.random.default_rng(seed)
    V0, n_ctrl, n_crop = 2000, 5000, 100
    base = np.clip(rng.gamma(0.5, 0.04, V0), 1e-4, 0.5)
    base = np.concatenate([base, np.asarray(commons, float)]); V = len(base)
    ctrl = (rng.random((n_ctrl, V)) < base[None]).astype(np.uint8)
    rows = [ctrl]; atoms = []; nxt = n_ctrl
    for i in range(3 * n_each):
        kind = ["planted", "null", "weak"][i // n_each]
        pl = rng.choice(V0, 3, replace=False) if kind != "null" else np.array([], int)
        p = base.copy(); p[pl] = .30 if kind == "planted" else .10
        rows.append((rng.random((n_crop, V)) < p[None]).astype(np.uint8)); atoms.append((kind, pl, np.arange(nxt, nxt + n_crop))); nxt += n_crop
    P = np.concatenate(rows); off = np.arange(n_ctrl)
    out = {k: {"cur": [], "minp": [], "woolf": []} for k in ("planted", "null", "weak")}
    bars_cur, arg_cur, bars_w = [], np.zeros(V), []
    for kind, pl, idx in atoms:
        # current statistic, reproduced exactly (s37c.one_atom) + the bar and which term sets it
        z, pv, sig, _ = T.one_atom(P, idx, off, n_perm, rng)
        Pr = P[np.concatenate([idx, off])].astype(np.float32); prior = np.maximum(Pr.mean(0), 1e-5); prior /= prior.sum()
        tot = Pr.sum(0); O = np.zeros((n_perm, len(Pr)), np.float32)
        for q in range(n_perm):
            O[q, rng.choice(len(Pr), len(idx), replace=False)] = 1
        yn = O @ Pr; zn = PT.fw_z(yn, 100., tot[None] - yn, 5000., prior[None], a0=100.)
        bars_cur.append(float(np.quantile(np.abs(zn).max(1), .95))); arg_cur += np.bincount(np.abs(zn).argmax(1), minlength=V)
        s_m, s_w, bw, _ = corrected(P, idx, off, n_perm, rng); bars_w.append(bw)
        for key, s in (("cur", sig), ("minp", s_m), ("woolf", s_w)):
            found = set(np.flatnonzero(s).tolist()); pls = set(pl.tolist())
            out[kind][key].append(len(found & pls) >= 1 if kind != "null" else len(found) > 0)
    res = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in out.items()}
    res["bar95_current_median"] = float(np.median(bars_cur)); res["bar95_woolf_median"] = float(np.median(bars_w))
    res["share_null_max_set_by_common_terms_current"] = float(arg_cur[V0:].sum() / arg_cur.sum()) if len(commons) else 0.0
    res["terms_per_crop"] = float(base.sum())
    return res

def planted_common(q_ctrl, q_on, n_perm=100, seed=1):
    """one ON set where a COMMON term is lifted (q_ctrl -> q_on); does the current z even turn positive?"""
    rng = np.random.default_rng(seed)
    base = np.concatenate([np.clip(rng.gamma(0.5, 0.04, 2000), 1e-4, 0.5), [q_ctrl]])
    ctrl = (rng.random((5000, len(base))) < base[None]).astype(np.uint8)
    p = base.copy(); p[-1] = q_on
    X = (rng.random((100, len(base))) < p[None]).astype(np.uint8)
    P = np.concatenate([ctrl, X]); on = np.arange(5000, 5100); off = np.arange(5000)
    z, pv, sig, _ = T.one_atom(P, on, off, n_perm, rng)
    s_m, s_w, _, _ = corrected(P, on, off, n_perm, rng)
    return {"q_ctrl": q_ctrl, "q_on": q_on, "z_current": round(float(z[-1]), 2), "validated_current": bool(sig[-1]),
            "validated_minp": bool(s_m[-1]), "validated_woolf": bool(s_w[-1])}

t0 = time.time(); R = {}
# the 27 A5 terms with control prevalence >= 0.10 in the gemma4 CONTROL crops (ctrl_prevalence.json; control-only)
G4 = [.261, .258, .258, .215, .204, .203, .19, .188, .184, .182, .179, .174, .167, .157, .145, .141, .137, .134, .131, .121, .109, .108, .107, .105, .104, .104, .104]
R["battery_generator_no_common"] = arm([])
R["gemma4_control_profile_27_common"] = arm(G4)
R["hypothetical_one_term_at_0.8"] = arm([0.8])
R["planted_common"] = [planted_common(a, b) for a, b in ((0.10, 0.40), (0.20, 0.50), (0.26, 0.60), (0.26, 0.90))]
R["secs"] = round(time.time() - t0, 1); R["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(json.dumps(R, indent=1))
json.dump(R, open("/tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad/s37c_fwz_demo.json", "w"), indent=1)
