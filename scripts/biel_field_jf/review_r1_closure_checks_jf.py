#!/usr/bin/env python
"""Closure checks for design review r1 (R1-1 resampling identity and dependence design, R1-2 ratio eligibility): the reviewer's three probes
replayed against the corrected estimator, the declared ratio semantics on positive / negative / zero / tiny / sign-crossing / insufficient
cases, orientation invariance of physical identities, and COVERAGE simulations of every dependence design on known-answer worlds with the
registered certification rule (>= 100 intervals, coverage >= 0.925 and the upper Wilson 95 % bound >= 0.95). CPU only.
Writes design/review_r1_closure_checks.json. Usage: review_r1_closure_checks_jf.py [--reps 200] [--boot 300]"""
import argparse, json, math, sys, time
import numpy as np, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_jf import common as C, contrast as K


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d


def certify(hits, n_int):
    if n_int == 0: return dict(intervals=0, covered=0, coverage=None, wilson95=None, certified=False, rule='>= 100 intervals, coverage >= 0.925 and upper Wilson 95 % bound >= 0.95', reason='no interval was produced')
    lo, hi = wilson(hits, n_int); cov = hits / n_int
    return dict(intervals=int(n_int), covered=int(hits), coverage=cov, wilson95=[lo, hi], certified=bool(n_int >= 100 and cov >= 0.925 and hi >= 0.95), rule='>= 100 intervals, coverage >= 0.925 and upper Wilson 95 % bound >= 0.95')


def probes():
    out = {}
    r = K.multiway_bootstrap([1.0, 2.0, 4.0], {'node': [[0, 1, 2], [1, 2, 0]]}, n=200, seed=0, min_units=1)
    out['shared_endpoint_ids'] = dict(physical_units=r['units'], expected=3, passed=r['units'] == {'node': 3}, returned=r)
    rn = K.multiway_bootstrap([-1.0, -1.0], {'u': [[0, 1]]}, stat='ratio', denominators=[-2.0, -2.0], n=200, seed=0, min_units=1)
    out['negative_denominator'] = dict(passed=rn['estimate'] is None and rn['status'] == 'withheld' and abs(rn['numerator_mean'] + 1) < 1e-12 and abs(rn['denominator_mean'] + 2) < 1e-12, returned=rn)
    rz = K.multiway_bootstrap([1.0, 2.0], {'u': [[0, 1]]}, stat='ratio', denominators=[0.0, 0.0], n=200, seed=0, min_units=1)
    out['zero_denominator'] = dict(passed=rz['estimate'] is None and rz['status'] == 'withheld', returned=rz)
    return out


def ratio_semantics():
    g = np.random.default_rng(1); out = {}
    n = 400; u = np.arange(n); num = g.normal(1.0, 0.1, n); den = g.normal(2.0, 0.1, n)
    r = K.multiway_bootstrap(num, {'u': [u]}, stat='ratio', denominators=den, n=300, seed=1)
    out['positive'] = dict(passed=r['status'] == 'ok' and abs(r['estimate'] - num.sum() / den.sum()) < 1e-12 and r['lo'] < r['estimate'] < r['hi'], returned={k: r[k] for k in ('estimate', 'lo', 'hi', 'status')})
    dt = g.normal(0.0, 1.0, n); dt = dt - dt.mean() + 0.02   # tiny POSITIVE point denominator whose replicates cross zero
    rt = K.multiway_bootstrap(num, {'u': [u]}, stat='ratio', denominators=dt, n=300, seed=1)
    out['tiny_sign_crossing'] = dict(passed=rt['estimate'] is None and rt['status'] == 'withheld' and 'unstable' in rt['reason'] and rt['denominator_mean'] > 0, returned={k: rt.get(k) for k in ('estimate', 'status', 'reason', 'denominator_mean')})
    dn = dt - 0.04   # a negative point denominator: withheld before any resampling
    rn = K.multiway_bootstrap(num, {'u': [u]}, stat='ratio', denominators=dn, n=300, seed=1)
    out['negative_point_denominator'] = dict(passed=rn['estimate'] is None and rn['status'] == 'withheld' and 'not positive' in rn['reason'] and rn['denominator_mean'] < 0, returned={k: rn.get(k) for k in ('estimate', 'status', 'reason', 'denominator_mean')})
    rf = K.multiway_bootstrap(num[:6], {'u': [u[:6]]}, stat='ratio', denominators=den[:6], n=300, seed=1)
    out['insufficient_units'] = dict(passed=rf['status'] == 'interval withheld' and rf['lo'] is None and rf['estimate'] is not None, returned={k: rf.get(k) for k in ('estimate', 'status', 'reason')})
    # replicate-level ratio helper: denominators that turn nonpositive in more than the declared share of replicates
    rr = K.ratio_from_replicates(1.0, 0.5, np.full(400, 1.0), np.r_[np.full(390, 0.5), np.full(10, -0.1)], dict(u=50))
    out['replicate_sign_changes'] = dict(passed=rr['status'] in ('interval withheld', 'withheld'), returned={k: rr.get(k) for k in ('estimate', 'status', 'reason')})
    rr2 = K.ratio_from_replicates(1.0, 0.5, np.full(400, 1.0), np.full(400, 0.5), dict(u=50))
    out['replicate_stable'] = dict(passed=rr2['status'] == 'ok' and abs(rr2['estimate'] - 2.0) < 1e-12, returned={k: rr2.get(k) for k in ('estimate', 'lo', 'hi', 'status')})
    return out


def orientation():
    """A physical unit keeps one identity whichever endpoint it occupies: flipping the orientation of any subset of pairs leaves every
    replicate weight, hence the interval, unchanged."""
    g = np.random.default_rng(2); a = g.integers(0, 40, 300); b = (a + 1 + g.integers(0, 39, 300)) % 40; v = g.normal(size=300); flip = g.random(300) < 0.5
    a2, b2 = np.where(flip, b, a), np.where(flip, a, b)
    r1 = K.multiway_bootstrap(v, {'node': [a, b]}, n=200, seed=3); r2 = K.multiway_bootstrap(v, {'node': [a2, b2]}, n=200, seed=3)
    return dict(passed=r1['lo'] == r2['lo'] and r1['hi'] == r2['hi'] and r1['units'] == r2['units'], intervals=[[r1['lo'], r1['hi']], [r2['lo'], r2['hi']]], units=r1['units'])


def coverage_dyadic(reps, boot, seed):
    """Shared-node dyadic mean: v_ab = u_a + u_b + e_ab, 60 nodes, 600 random pairs, random orientation; target 0 (new nodes)."""
    g = np.random.default_rng(seed); hit_new = hit_old = n_new = n_old = 0
    for r in range(reps):
        N = 60; u = g.normal(size=N); a = g.integers(0, N, 600); b = (a + 1 + g.integers(0, N - 1, 600)) % N; v = u[a] + u[b] + g.normal(size=600)
        x = K.multiway_bootstrap(v, {'node': [a, b]}, n=boot, seed=r)
        if x['lo'] is not None: n_new += 1; hit_new += x['lo'] <= 0 <= x['hi']
        y = K.multiway_bootstrap(v, {'node_a': [a], 'node_b': [b]}, n=boot, seed=r)   # the defective split-namespace design, for contrast
        if y['lo'] is not None: n_old += 1; hit_old += y['lo'] <= 0 <= y['hi']
    return dict(design='node factor shared by both endpoints', corrected=certify(hit_new, n_new), split_namespace_contrast=certify(hit_old, n_old))


def campaign_world(g, B=80, Kc=40, n=3000, sb=1.0, sk=1.0, se=1.0):
    alpha = g.normal(0, sb, B); beta = g.normal(0, sk, Kc); start = g.integers(0, B - 6, Kc); blocks = g.integers(0, B, n); camp = np.empty(n, np.int64)
    for i, bl in enumerate(blocks):
        cover = np.flatnonzero((start <= bl) & (bl < start + 6)); camp[i] = cover[g.integers(len(cover))] if len(cover) else g.integers(Kc)
    return alpha, beta, blocks, camp


def coverage_crossed_rows(reps, boot, seed):
    """Row mean under crossed block and campaign effects (campaigns span ~6 blocks): target 0. Block-only resampling is shown for contrast."""
    g = np.random.default_rng(seed); hits = n_i = hb = nb = 0
    for r in range(reps):
        al, be, bl, k = campaign_world(g); v = al[bl] + be[k] + g.normal(size=len(bl))
        x = K.multiway_bootstrap(v, {'block': [bl], 'unit': [k]}, n=boot, seed=r)
        if x['lo'] is not None: n_i += 1; hits += x['lo'] <= 0 <= x['hi']
        y = K.multiway_bootstrap(v, {'block': [bl]}, n=boot, seed=r)
        if y['lo'] is not None: nb += 1; hb += y['lo'] <= 0 <= y['hi']
    return dict(design='block x campaign unit product weights', crossed=certify(hits, n_i), block_only_contrast=certify(hb, nb))


def coverage_crossed_pairs(reps, boot, seed):
    """Photograph-pair mean v_ij = a_bi + a_bj + b_ki + b_kj + e (pairs share photographs, blocks and campaigns): target 0."""
    g = np.random.default_rng(seed); hits = n_i = 0
    for r in range(reps):
        al, be, bl, k = campaign_world(g); n = len(bl); i = g.integers(0, n, 2000); j = g.integers(0, n, 2000); v = al[bl[i]] + al[bl[j]] + be[k[i]] + be[k[j]] + g.normal(size=2000)
        x = K.multiway_bootstrap(v, {'block': [bl[i], bl[j]], 'unit': [k[i], k[j]]}, n=boot, seed=r)
        if x['lo'] is not None: n_i += 1; hits += x['lo'] <= 0 <= x['hi']
    return dict(design='dyadic block x unit product weights (shared namespaces per factor)', crossed=certify(hits, n_i))


def overlap_world(g, D=4, sk=0.6, se=0.5, L=80.0, n_ph=1200, Kc=40, span=12.0, h=2.0, frac=0.08):
    """Photographs along a transect with a smooth mean field; campaigns spanning stretches of length `span` (effects shared by many nodes);
    nodes = windows of half-width h every h (each photograph in two nodes: overlapping nodes SHARE photographs, as lattice nodes do); a node
    pair keeps the first node's photographs out of the second (the pipeline's rule). Returns node-pair records (a, b, block_a, block_b,
    dominant unit a, b, observed ED_rec, true ED, a fixed smoothed model's ED)."""
    s = math.sqrt(sk ** 2 + se ** 2); Z = g.normal(size=(60000, D)) * s; Z2 = g.normal(size=(60000, D)) * s; base = np.linalg.norm(Z - Z2, axis=1).mean(); edf = lambda dlt: 2 * np.linalg.norm(Z - Z2 + dlt, axis=1).mean() - 2 * base
    ph = g.uniform(0, 2 * np.pi, D); field = lambda t: np.stack([np.sin(t / 7 + c) for c in ph], -1) * 0.8
    x = np.sort(g.uniform(0, L, n_ph)); beta = g.normal(0, sk, (Kc, D)); cs = g.uniform(0, L - span, Kc); k = np.empty(n_ph, np.int64)
    for i, xi in enumerate(x):
        cover = np.flatnonzero((cs <= xi) & (xi < cs + span)); k[i] = cover[g.integers(len(cover))] if len(cover) else g.integers(Kc)
    Y = field(x) + beta[k] + g.normal(0, se, (n_ph, D)); centres = np.arange(h, L - h, h); members = [np.flatnonzero(np.abs(x - c) <= h) for c in centres]; mu_node = field(centres); recs = []
    for a in range(len(centres)):
        for b in range(a + 1, len(centres)):
            if g.random() > frac: continue
            ia = members[a]; ib = np.setdiff1d(members[b], ia)
            if len(ia) < 3 or len(ib) < 3: continue
            wa, wb = np.full(len(ia), 1 / len(ia)), np.full(len(ib), 1 / len(ib)); t = lambda v: torch.as_tensor(v); o = K.recurring_ed(t(Y[ia]), t(wa), t(k[ia]), t(Y[ib]), t(wb), t(k[ib]))
            if not o['supported']: continue
            dom = lambda ii: int(np.bincount(k[ii]).argmax()); recs.append((a, b, int(centres[a] // 8), int(centres[b] // 8), dom(ia), dom(ib), o['ed'], edf(mu_node[a] - mu_node[b]), edf(0.6 * (mu_node[a] - mu_node[b]))))
    return np.array(recs, np.float64), (x, k, Y, members)


NODE_DESIGNS = dict(node=['node'], node_unit=['node', 'unit'], node_block=['node', 'block'], node_block_unit=['node', 'block', 'unit'])
NODE_DESIGN = 'node_unit'


def coverage_node_pairs(reps, boot, seed):
    """Node-pair records on overlapping-node worlds: every candidate factor design; the REGISTERED design is node + dominant campaign unit
    (both one namespace across endpoints). Statistics: mean observed ED_rec (target: mean true ED) and mean (pred - obs) of a fixed smoothed
    model (target: mean(pred - true ED)). Also records how often the rejected photograph-level recomputation is undefined."""
    g = np.random.default_rng(seed); res = {k: dict(ho=0, no=0, hd=0, nd=0, wo=[], wd=[]) for k in NODE_DESIGNS}; undefined_share = []
    for r in range(reps):
        R, (x, k, Y, members) = overlap_world(g)
        if len(R) < 20: continue
        cols = {'node': [R[:, 0], R[:, 1]], 'block': [R[:, 2], R[:, 3]], 'unit': [R[:, 4], R[:, 5]]}
        for name, fs in NODE_DESIGNS.items():
            fac = {f: cols[f] for f in fs}; xo = K.multiway_bootstrap(R[:, 6], fac, n=boot, seed=r, min_units=5); xd = K.multiway_bootstrap(R[:, 8] - R[:, 6], fac, n=boot, seed=r, min_units=5); q = res[name]
            if xo['lo'] is not None: q['no'] += 1; q['ho'] += xo['lo'] <= R[:, 7].mean() <= xo['hi']; q['wo'].append(xo['hi'] - xo['lo'])
            if xd['lo'] is not None: q['nd'] += 1; q['hd'] += xd['lo'] <= (R[:, 8] - R[:, 7]).mean() <= xd['hi']; q['wd'].append(xd['hi'] - xd['lo'])
        if r < 5:   # the rejected design: photograph-level unit / block multiplicities make within-node terms undefined
            blk = (x // 8).astype(np.int64); Wr, _ = K.photo_multiplicities(100, blk, k, seed=r); und = []
            for a, b in R[:20, :2].astype(int):
                ia = members[a]; ib = np.setdiff1d(members[b], ia); bl = (np.linalg.norm(Y[ia][:, None] - Y[ib][None], axis=-1), np.linalg.norm(Y[ia][:, None] - Y[ia][None], axis=-1), np.linalg.norm(Y[ib][:, None] - Y[ib][None], axis=-1))
                v = K.recurring_replicates(bl, Wr[:, ia], Wr[:, ib], np.full(len(ia), 1 / len(ia)), np.full(len(ib), 1 / len(ib)), k[ia], k[ib]); und.append(float((~np.isfinite(v)).mean()))
            undefined_share.append(float(np.mean(und)))
    out = dict(design=f'node-pair records, registered: {NODE_DESIGN} (node and dominant campaign unit, each one namespace across both endpoints); overlapping nodes share photographs',
               designs={name: dict(observed_mean=dict(certify(q['ho'], q['no']), mean_width=float(np.mean(q['wo'])) if q['wo'] else None), prediction_minus_observed=dict(certify(q['hd'], q['nd']), mean_width=float(np.mean(q['wd'])) if q['wd'] else None)) for name, q in res.items()},
               rejected_photograph_level_design=dict(mean_share_of_undefined_replicates_per_node_pair=float(np.mean(undefined_share)) if undefined_share else None,
                                                     reason='the recurring within-node term needs two weighted campaign units; Poisson(1) unit multiplicities zero a unit with probability 0.37, so small nodes are undefined in most replicates'))
    out['registered'] = out['designs'][NODE_DESIGN]; return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=200); ap.add_argument('--boot', type=int, default=300); ap.add_argument('--seed', type=int, default=20261021); a = ap.parse_args()
    t0 = time.time(); res = dict(review='r1', review_sha256='e3ff0ddf97da023a628ad566d5afc5d1460190a6c74f276515a7058977005711', probes=probes(), ratio=ratio_semantics(), orientation=orientation())
    res['coverage'] = dict(dyadic_shared_nodes=coverage_dyadic(a.reps, a.boot, a.seed), crossed_rows=coverage_crossed_rows(a.reps, a.boot, a.seed + 1), crossed_pairs=coverage_crossed_pairs(a.reps, a.boot, a.seed + 2),
                           node_pair_recurring=coverage_node_pairs(a.reps, a.boot, a.seed + 3))
    res['passed'] = dict(probes=all(v['passed'] for v in res['probes'].values()), ratio=all(v['passed'] for v in res['ratio'].values()), orientation=res['orientation']['passed'],
                         coverage=dict(dyadic_shared_nodes=res['coverage']['dyadic_shared_nodes']['corrected']['certified'], crossed_rows=res['coverage']['crossed_rows']['crossed']['certified'], crossed_pairs=res['coverage']['crossed_pairs']['crossed']['certified'],
                                       node_pairs_registered={k: v['certified'] for k, v in res['coverage']['node_pair_recurring']['registered'].items()}))
    res.update(seconds=round(time.time() - t0, 1), code=C.code_hashes(), written=C.now(), args=vars(a))
    C.save_json(C.WF / 'design' / 'review_r1_closure_checks.json', res); print(json.dumps(res['passed']))


if __name__ == '__main__':
    main()
