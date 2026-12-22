"""Local Nyström window features (geo_local.py; amendment §2.1-2.3): length schedule and ridge range, window weights,
localization probe, landmark hierarchies, whitening / PSD / omitted-variance identities, overlapping-window continuity,
operator products, centring, admission with landmark and pool doubling, shards. CPU always; CUDA when visible.

Run: cd graph_pipeline && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 python -m pytest -x -q explanatory_axes/multilevel/tests/test_geo_local.py
"""
import json
import math
import warnings

import numpy as np
import pytest
import torch

from explanatory_axes.multilevel import config as C
from explanatory_axes.multilevel import geo as G
from explanatory_axes.multilevel import geo_local as GL

torch.set_num_threads(3)
warnings.filterwarnings('ignore', message='Sparse CSR tensor support is in beta state')
F64 = torch.float64
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='no visible CUDA device'))]
ORIGIN = np.array([2_600_000.0, 1_200_000.0])


def _coords(n, seed, extent=3000.0, clusters=None):
    rng = np.random.default_rng(seed)
    if clusters:
        centres = ORIGIN + rng.uniform(0, extent, size=(clusters, 2))
        return centres[rng.integers(0, clusters, size=n)] + rng.normal(0, extent / 60.0, size=(n, 2))
    return ORIGIN + rng.uniform(0, extent, size=(n, 2))


def test_length_schedule_and_ridge_range():
    """Octaves between the powers of two bracketing the two percentiles (amendment §2.1); an endpoint without a positive
    distance is unavailable; half octaves around a selected length; the ridge decades reach 10^(floor(log10(1/P)) - 1)."""
    s = GL.length_schedule(0.6, 170_000.0)                      # the planning-session percentiles
    assert s['lower'] == 0.5 and s['upper'] == 262144.0 and s['lengths'] == [2.0 ** k for k in range(-1, 19)]
    assert all(b == 2 * a for a, b in zip(s['lengths'], s['lengths'][1:]))
    assert GL.length_schedule(106.18, 248_637.7)['lengths'] == [2.0 ** k for k in range(6, 19)]        # the smoke
    assert GL.length_schedule(64.0, 128.0)['lengths'] == [64.0, 128.0]                                    # exact powers
    for a, b in ((None, 100.0), (0.0, 100.0), (float('nan'), 100.0), (3.0, None)):
        r = GL.length_schedule(a, b)
        assert r['lengths'] == [] and not (r['lower_available'] and r['upper_available'])
    ho = GL.half_octaves([64.0], fitted=[32.0, 64.0, 128.0])
    assert np.allclose(ho, [64.0 / math.sqrt(2), 64.0 * math.sqrt(2)])
    assert GL.half_octaves([64.0], fitted=ho) == [] and GL.extend_octave([2.0, 4.0], 'lower') == 1.0
    assert GL.extend_octave([2.0, 4.0], 'upper') == 8.0
    assert GL.lambda_f_grid(6_700_000) == [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    assert GL.lambda_f_grid(1000) == [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]          # floor(log10(1e-3)) - 1 = -4
    assert GL.lambda_f_grid(1001)[0] == 1e-5 and GL.lambda_f_grid(100) == [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    assert GL.lambda_f_grid(1) == [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    assert (GL.FACTOR, GL.LANDMARKS, GL.POOL, GL.AUDIT) == (16, 32, 8192, 65536)
    assert GL.OMITTED == dict(mean_max=0.01, mass_share=0.99, d_max=0.05)


@pytest.mark.parametrize('device', DEVICES)
def test_window_weights(device):
    """At most four nonzero windows, sum_b v_b^2 = 1, h_b = prod_j max(1 - |s_j/L - b_j|, 0) at the four corners and 0 at
    every other lattice point; a coordinate on a lattice line has inactive corners; the localized kernel has unit
    diagonal and is positive semidefinite."""
    L = 160.0
    c = torch.as_tensor(_coords(200, 1), device=device)
    c[0] = torch.tensor([2_600_000.0 + 5 * L, 1_200_000.0 + 3.25 * L], dtype=F64) - torch.tensor(
        [2_600_000.0 % L, 1_200_000.0 % L], dtype=F64)                       # exactly on a lattice line in x
    b, h, v = GL.window_weights(c, L)
    assert float(((v * v).sum(1) - 1).abs().max()) < 1e-14 and bool((h >= 0).all()) and bool((h <= 1).all())
    ref = torch.clamp(1 - (c[:, None, :] / L - b.to(F64)).abs(), min=0).prod(-1)
    assert float((ref - h).abs().max()) < 1e-9
    far = b[:, 0, :].to(F64) + torch.tensor([2.0, -1.0], dtype=F64, device=device)
    assert float(torch.clamp(1 - (c / L - far).abs(), min=0).prod(-1).abs().max()) == 0.0
    assert int((h[0] > 0).sum()) == 2 and int((h[1:] > 0).sum(1).max()) <= 4
    k = GL.decode_keys(GL.encode_keys(b))
    assert torch.equal(k, b)
    s = c[:40]
    Kl = torch.stack([GL.localized_kernel(s, s[j].expand_as(s), 10.0) for j in range(len(s))], 1)
    assert float((torch.diagonal(Kl) - 1).abs().max()) < 1e-14 and float((Kl - Kl.T).abs().max()) < 1e-14
    assert float(torch.linalg.eigvalsh(Kl).min()) > -1e-12


def test_localization_probe():
    """4,096 hashed phases, 7 displacements, 16 directions (amendment §2.3): at L = 16 l the maximum error of the exact
    localized kernel against k_l is below .01 and equals the value of Codex's design check; a smaller lattice fails, so
    the check can fail, and the factor then doubles until it passes; a half-cell origin shift changes nothing."""
    p = GL.localization_probe()
    assert p['ok'] and p['max_abs'] <= 0.01 and p['phases'] == 4096 and len(p['per_displacement']) == 7
    receipt = C.LOGS / 'multilevel_amendment_algebra_20261002.json'
    if receipt.exists():
        ref = json.loads(receipt.read_text())['errors']['localization_unit_kernel_max_error_L16']
        assert abs(p['max_abs'] - ref) < 1e-6
    ph = GL.probe_phases()
    assert ph.shape == (4096, 2) and 0 <= ph.min() and ph.max() < 1 and np.array_equal(ph, GL.probe_phases())
    assert not GL.localization_probe(4)['ok'] and not GL.localization_probe(8)['ok']
    f, recs = GL.lattice_factor(start=4)
    assert f == 16 and [r['ok'] for r in recs] == [False, False, True]
    assert abs(GL.localization_probe(16, half_cell_shift=True)['max_abs'] - p['max_abs']) < 1e-6
    assert GL.lattice_factor()[0] == C.CONTRACT['local_lattice_factor']['value']


@pytest.mark.parametrize('device', DEVICES)
def test_landmark_hierarchy(device):
    """Per window: candidates are its unique fit coordinates in coordinate-hash order; the traversal starts at the smallest
    hash; each pick is the pool point farthest from the earlier picks, ties to the lexicographically smallest coordinate;
    32 landmarks or all if fewer; growing doubles the landmarks (nested prefixes) and, once exhausted, the pool."""
    xy = _coords(400, 2, extent=2000.0)
    xy = np.concatenate([xy, xy[:50]])                                   # duplicate captures add no candidate
    b = GL.LocalBuilder(xy, 50.0, landmarks=8, pool=16, device=device)
    assert len(b.cu) == 400 and b.n_windows == len(np.unique(b.keys)) and int(b.n_coords.sum()) <= 4 * 400
    cu, hh = b.cu, b.hh
    for w in range(b.n_windows):
        cand = b.cand[b.ptr[w]:b.ptr[w + 1]]
        assert np.all(np.diff(hh[cand].astype(np.float64)) >= 0) and len(cand) == b.n_coords[w]
        bb, h, _ = GL.window_weights(torch.as_tensor(cu[cand]), b.L)
        key = GL.encode_keys(bb).numpy()
        assert all((h.numpy()[i][key[i] == b.keys[w]] > 0).all() and (key[i] == b.keys[w]).sum() == 1 for i in range(len(cand)))
        pos = b.pos[b.off[w]:b.off[w + 1]]
        p = int(b.pool[w])
        assert len(pos) == min(8, p) and pos[0] == 0 and len(set(pos.tolist())) == len(pos) and pos.max() < p
        pts = cu[cand[:p]]
        for k in range(1, len(pos)):
            dk = np.sqrt(((pts[:, None, :] - pts[pos[:k]][None]) ** 2).sum(-1)).min(1)
            best = np.flatnonzero(dk >= dk.max())
            assert pos[k] == best[np.argmin(cand[:p][best])]             # cu is lexicographically sorted: id = lex rank
    before = (b.k.copy(), b.pool.copy(), [b.pos[b.off[w]:b.off[w + 1]].copy() for w in range(b.n_windows)])
    grown = b.grow(np.arange(b.n_windows))
    assert set(grown.tolist()) == set(np.flatnonzero(before[0] < b.n_coords).tolist())
    for w in range(b.n_windows):
        assert b.k[w] == min(2 * before[0][w], b.n_coords[w]) and b.pool[w] >= b.k[w] and b.pool[w] <= b.n_coords[w]
        assert np.array_equal(b.pos[b.off[w]:b.off[w] + before[0][w]], before[2][w])
    for _ in range(8):
        b.grow(np.arange(b.n_windows))
    assert bool(b.exhausted().all()) and len(b.grow(np.arange(b.n_windows))) == 0
    h = b.head()
    assert h.m == int(b.n_coords.sum()) and torch.equal(h.ksize.cpu(), torch.as_tensor(b.n_coords))
    # a symmetric tie: unit square, the two remaining corners tie after the diagonal pick -> lexicographically smaller
    sq = ORIGIN + np.array([[10.0, 10.0], [10.0, 20.0], [20.0, 10.0], [20.0, 20.0]])
    bs = GL.LocalBuilder(sq, 100.0, landmarks=3, device=device)
    assert bs.n_windows >= 1
    w0 = int(np.argmax(bs.n_coords))
    cand = bs.cand[bs.ptr[w0]:bs.ptr[w0 + 1]]
    picks = cand[bs.pos[bs.off[w0]:bs.off[w0 + 1]]]
    first = picks[0]
    assert picks[1] == 3 - first                                         # the opposite corner
    assert picks[2] == min(set(range(4)) - {first, 3 - first})


@pytest.mark.parametrize('device', DEVICES)
def test_whitening_psd_and_omitted_variance(device):
    """R_b R_b^T = k_l(Z_b, Z_b) + 1e-6 I; phi_raw phi_raw^T is positive semidefinite and bounded by the exact localized
    kernel (Nyström); d_l = 1 - sum_b ||phi_b,raw||^2 equals the dense formula, lies in [-roundoff, 1], is at jitter level at
    landmarks and where every coordinate is a landmark; with every coordinate a landmark the features reproduce the exact
    localized kernel to jitter accuracy (unit diagonal)."""
    dev = torch.device(device)
    xy = _coords(300, 3, extent=1500.0)
    b = GL.LocalBuilder(xy, 40.0, landmarks=6, device=device)
    h = b.head()
    for k, (wid, R) in h.buckets.items():
        for j in (0, len(wid) - 1):
            Zb = h.Z[h.off[wid[j]]:h.off[wid[j] + 1]]
            Kb = G.matern32(G.dist(Zb, Zb), 40.0)
            assert float((R[j] @ R[j].T - Kb - 1e-6 * torch.eye(k, dtype=F64, device=dev)).abs().max()) < 1e-12
    c = torch.as_tensor(xy, device=dev)
    phi = h.phi_dense(c, centred=False)
    d = h.omitted_variance(c)
    assert float((1 - (phi * phi).sum(1) - d).abs().max()) < 1e-12
    assert float(d.min()) > -1e-9 and float(d.max()) <= 1 + 1e-12
    Kl = torch.stack([GL.localized_kernel(c, c[j].expand_as(c), 40.0) for j in range(len(c))], 1)
    gap = Kl - phi @ phi.T
    assert float(torch.linalg.eigvalsh(phi @ phi.T).min()) > -1e-10 and float(torch.linalg.eigvalsh(gap).min()) > -1e-8
    assert float(h.omitted_variance(h.Z).max()) < 1.0                    # a landmark is represented in its own window
    for _ in range(10):
        b.grow(np.arange(b.n_windows))
    full = b.head()
    cu = torch.as_tensor(b.cu, device=dev)
    dfull = full.omitted_variance(cu)
    assert float(dfull.abs().max()) < 5e-6                               # jitter-limited
    pf = full.phi_dense(cu, centred=False)
    Kf = torch.stack([GL.localized_kernel(cu, cu[j].expand_as(cu), 40.0) for j in range(len(cu))], 1)
    assert float((pf @ pf.T - Kf).abs().max()) < 5e-6 and float(((pf * pf).sum(1) - 1).abs().max()) < 5e-6
    # nested hierarchies never increase the omitted variance
    b2 = GL.LocalBuilder(xy, 40.0, landmarks=3, device=device)
    prev = b2.head().omitted_variance(c)
    for _ in range(4):
        b2.grow(np.arange(b2.n_windows))
        cur = b2.head().omitted_variance(c)
        assert bool((cur <= prev + 1e-9).all())
        prev = cur


@pytest.mark.parametrize('device', DEVICES)
def test_operator_products_centring_and_missing(device):
    """Phi U = rows.mm(to_beta(U)) and Phi^T Y = from_rows(rows.tmm(Y)) equal the dense whitened features; the centred
    features have zero training mean under the capture/view masses; rows of missing coordinates are zero after centring; a
    centred head is immutable (fit_centring returns a copy); an uncentred head is refused where centred rows are needed."""
    dev = torch.device(device)
    xy = _coords(250, 4, extent=2500.0)
    g = torch.Generator().manual_seed(1)
    w = torch.rand(250, generator=g, dtype=F64).to(dev)
    c = torch.as_tensor(xy, device=dev).clone()
    c[[3, 77]] = float('nan')
    raw = GL.LocalBuilder(xy, 60.0, landmarks=5, device=device).head()
    with pytest.raises(ValueError, match='centred'):
        raw.rows(c)
    h = raw.fit_centring(c, w, chunk=64)
    assert h is not raw and not raw.centred and h.centred and h.Z is raw.Z
    known = torch.isfinite(c).all(1)
    U = torch.randn(h.m, 4, generator=g, dtype=F64).to(dev)
    Y = torch.randn(250, 4, generator=g, dtype=F64).to(dev)
    phi = h.phi_dense(c)
    praw = raw.phi_dense(c, centred=False)
    mean = (w[known][:, None] * praw[known]).sum(0) / w[known].sum()
    assert float((phi[known] - (praw[known] - mean)).abs().max()) < 1e-12 and float(phi[~known].abs().max()) == 0.0
    r = h.rows(c)
    assert float((r.mm(h.to_beta(U)) - phi @ U).abs().max()) < 1e-11
    assert float((h.from_rows(r.tmm(Y)) - phi.T @ Y).abs().max()) < 1e-11
    f = h.f(c, U)
    assert float(((w * known)[:, None] * f).sum(0).abs().max()) < 1e-13 and float(f[~known].abs().max()) == 0.0
    assert int((r.csr.crow_indices()[1:] - r.csr.crow_indices()[:-1]).max()) <= 4 * int(h.ksize.max())
    rec = h.centring_record()
    assert rec['centred'] and abs(rec['weight_sum'] - float(w[known].sum())) < 1e-12 and len(rec['center_sha256']) == 64


@pytest.mark.parametrize('device', DEVICES)
def test_overlapping_window_continuity(device):
    """The fitted function phi(s) U is continuous across window boundaries (v_b falls to zero as a window ends), although
    every overlap has its own coefficients: along a path crossing lattice lines the jump between neighbouring samples
    shrinks with the step, with no discontinuity at the lines."""
    dev = torch.device(device)
    xy = _coords(400, 5, extent=2000.0)
    L = 16 * 30.0
    h = GL.LocalBuilder(xy, 30.0, landmarks=6, device=device).head()
    c = torch.as_tensor(xy, device=dev)
    h = h.fit_centring(c, torch.full((400,), 1 / 400, dtype=F64, device=dev))
    U = torch.randn(h.m, 2, generator=torch.Generator().manual_seed(2), dtype=F64).to(dev)
    x_line = (math.floor(ORIGIN[0] / L) + 2) * L                         # a lattice line inside the data
    y0 = ORIGIN[1] + 700.0
    jumps = []
    for eps in (1e-1, 1e-3, 1e-5):
        pts = torch.tensor([[x_line - eps, y0], [x_line + eps, y0]], dtype=F64, device=dev)
        f = h.f(pts, U)
        jumps.append(float((f[0] - f[1]).abs().max()))
    assert jumps[0] > jumps[1] > jumps[2] and jumps[2] < 1e-5 and jumps[1] < 1e-2
    worst = []
    for n in (2001, 20001):                                              # a path crossing lattice lines in x and y
        t = torch.linspace(0, 1, n, dtype=F64, device=dev)
        path = torch.stack([x_line - 300 + 600 * t, torch.full_like(t, y0) + 400 * t], 1)
        fp = h.f(path, U)
        worst.append(float((fp[1:] - fp[:-1]).abs().max()))
    assert 5.0 < worst[0] / worst[1] < 20.0                              # the largest step shrinks with the spacing


@pytest.mark.parametrize('device', DEVICES)
def test_admission_refinement_and_support(device):
    """Admission on the fit audit panel (weighted mean d <= .01 and 99 % of the mass with d <= .05): a hierarchy that is
    too small fails, deficient windows double their landmarks and then their pools, and the loop ends admitted or with
    every deficient window holding all its coordinates; selection coordinates outside the training windows have d = 1
    and are flagged (support < 1), never dropped."""
    dev = torch.device(device)
    xy = _coords(600, 6, extent=4000.0, clusters=12)
    w = np.full(600, 1 / 600)
    b = GL.LocalBuilder(xy, 25.0, landmarks=2, pool=4, device=device)
    d0, det = b.head().omitted_variance(torch.as_tensor(xy), detail=True)
    a0 = GL.admission(d0, w)
    assert not a0['ok'] and a0['mean'] > 0.01 and a0['n'] == 600 and not a0['materially_negative']
    bad, mean_b, share_b = GL.deficient_windows(det, w, b.n_windows)
    assert len(bad) > 0 and bool((mean_b[bad] > 0.01).any())
    seen = []
    head, rec = GL.refine(b, xy, w, log=seen.append)
    assert rec['status'].startswith(('admitted', 'not admitted: every deficient window')) and len(seen) == len(rec['rounds'])
    feats = [r['features'] for r in rec['rounds']]
    assert feats == sorted(feats) and feats[-1] > feats[0] and int(b.pool.max()) > 4
    means = [r['admission']['mean'] for r in rec['rounds']]
    assert all(b_ <= a_ + 1e-12 for a_, b_ in zip(means, means[1:]))
    if rec['admitted']:
        assert rec['final']['mean'] <= 0.01 and rec['final']['share_within'] >= 0.99
    # resource boundary: labelled incomplete, never silently admitted
    b2 = GL.LocalBuilder(xy, 25.0, landmarks=2, pool=4, device=device)
    _, rec2 = GL.refine(b2, xy, w, max_rounds=1)
    assert not rec2['admitted'] and 'approximation incomplete' in rec2['status']
    # selection coordinates: near training ones are covered; far ones are outside every training window
    sel = np.concatenate([xy[:5] + 0.5, ORIGIN[None] + np.array([[50_123.4, 50_077.7]]), [[np.nan, np.nan]]])
    ds, dets = head.omitted_variance(torch.as_tensor(sel, device=dev), detail=True)
    assert float(ds[5]) == 1.0 and float(dets['support'][5]) == 0.0 and int(dets['missing_windows'][5]) == 4
    assert bool(torch.isnan(ds[6])) and float(ds[:5].max()) < 1.0 and float(dets['support'][:5].min()) > 0.99
    adm = GL.admission(ds, np.full(7, 1 / 7))
    assert adm['n'] == 6 and adm['max'] == 1.0
    rows = GL.omitted_table(ds, np.full(7, 1 / 7), dict(source=np.array([0, 0, 0, 1, 1, 2, 2]), tile=GL.tile10(sel)))
    assert {r['stratum'] for r in rows} == {'source', 'tile'} and sum(r['n'] for r in rows if r['stratum'] == 'source') == 6
    assert GL.tile10(sel)[6] == -1 and any(r['n'] == 1 for r in rows)                 # sparse strata stay visible
    with pytest.raises(ValueError):
        GL.LocalBuilder(np.full((3, 2), np.nan), 10.0)
    assert GL.admission(np.array([-1e-3, 0.0]), np.ones(2))['materially_negative']
    tiny = GL.admission(np.array([-1e-9, 0.0]), np.ones(2))
    assert tiny['ok'] and tiny['negative_count'] == 1 and not tiny['materially_negative']


def test_audit_panel_is_hash_drawn():
    keys = [f'cap:{i}' for i in range(500)]
    a = GL.audit_panel(keys, 'geo-audit-fit', n=64)
    assert len(a) == 64 and np.array_equal(a, GL.audit_panel(keys, 'geo-audit-fit', n=64)) and np.all(np.diff(a) > 0)
    assert len(GL.audit_panel(keys, 'geo-audit-fit')) == 500
    assert not np.array_equal(a, GL.audit_panel(keys, 'geo-audit-selection', n=64))
    assert set(a) <= set(GL.audit_panel(keys, 'geo-audit-fit', n=128))             # nested by hash order


@pytest.mark.parametrize('device', DEVICES)
def test_shards_roundtrip(device, tmp_path):
    """A head saved as window shards and loaded back gives identical features, factors and centring; a changed shard is
    refused."""
    dev = torch.device(device)
    xy = _coords(300, 7, extent=2500.0)
    c = torch.as_tensor(xy, device=dev)
    b = GL.LocalBuilder(xy, 35.0, landmarks=4, device=device)
    b.grow(np.arange(0, b.n_windows, 2))                                # mixed window sizes
    h = b.head().fit_centring(c, torch.full((300,), 1 / 300, dtype=F64, device=dev))
    man = h.save(tmp_path / 'head', shard_windows=7)
    assert len(man['shards']) == math.ceil(h.n_windows / 7) and man['features'] == h.m and man['centred']
    back = GL.LocalHead.load(tmp_path / 'head', device)
    U = torch.randn(h.m, 3, generator=torch.Generator().manual_seed(3), dtype=F64).to(dev)
    assert torch.equal(back.keys, h.keys) and torch.equal(back.Z, h.Z) and torch.equal(back.lm, h.lm)
    assert float((back.f(c, U) - h.f(c, U)).abs().max()) == 0.0
    assert float((back.omitted_variance(c) - h.omitted_variance(c)).abs().max()) == 0.0
    assert back.centring_record()['center_sha256'] == h.centring_record()['center_sha256']
    p = tmp_path / 'head' / man['shards'][0]['file']
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    with pytest.raises(ValueError, match='manifest'):
        GL.LocalHead.load(tmp_path / 'head', device)


def test_build_heads_through_the_rule():
    """geo.build_bank builds the registered representation only (rule kind local_nystrom_windows): one centred head per
    length with its admission record and the localization record; production refuses the rule until certified."""
    with pytest.raises(C.AmendmentPending):
        G.representation_rule(C.generation(C.GEN_PRODUCTION))
    rule = G.representation_rule(C.generation(C.GEN_SMOKE, placeholder_amendments=True))
    xy = _coords(300, 8, extent=3000.0, clusters=6)
    w = np.full(300, 1 / 300)
    heads, rec = G.build_bank(rule, xy, [50.0, 400.0], coords=xy, weight=w, audit_coords=xy, audit_weight=w)
    assert len(heads) == 2 and all(h.centred and h.kind == 'local_nystrom_windows' for h in heads)
    assert rec['factor'] == 16 and rec['placeholder'] and not rec['certified'] and rec['localization'][-1]['ok']
    assert [r['length'] for r in rec['heads']] == [50.0, 400.0] and all('status' in r and r['rounds'] for r in rec['heads'])
    with pytest.raises(ValueError):
        G.build_bank(rule, xy, [50.0])
    with pytest.raises(NotImplementedError):
        GL.build_heads(dict(kind='global'), xy, [50.0], coords=xy, weight=w)
    shifted, _ = GL.build_heads(rule, xy, [50.0], coords=xy, weight=w, origin=lambda L: (L / 2, L / 2))
    assert shifted[0].origin == (400.0, 400.0) and not torch.equal(shifted[0].keys, heads[0].keys)
