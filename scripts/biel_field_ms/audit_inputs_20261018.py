#!/usr/bin/env python
"""Bounded input audit for the multiscale-field recipe (CPU, read-only on all inputs): identity of the reproduced protocol partitions against
campaign 2, target identity across caches, scale-ladder support, atom quantisation for a few atom counts, and stage timings.
Writes v2_data/biel_field_multiscale_20261018/audit/input_audit.json. Bounded samples are engineering cohorts, not the evaluation."""
import json, sys, time, os
import numpy as np, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_ms import data as DA, spatial as SP, prototypes as PR
from biel_field_ms.common import OUT, CAMPAIGN2, FOOTPRINT, load_json, save_json, now, sha_array, mem, logger
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4'))); log = logger('ms-audit'); t0 = time.time(); A = dict(written=None, scope='CPU bounded audit; inputs read only')
T = DA.Table('prod_geo_detached', log=log); A['table'] = T.identity; A['load_s'] = round(time.time() - t0, 1); A['mem_after_load'] = mem()
folds, fsha = DA.load_folds(); A['folds_sha256'] = fsha
# 1. the reproduced partitions equal campaign 2's
A['protocol_identity'] = {}
for prot, run in (('capture_fold:0', 'prod_geo_detached__capture_fold_0'), ('region_fold:3', 'prod_geo_detached__region_fold_3'), ('territory_fold:0', 'prod_geo_detached__territory_fold_0'), ('readout_only', 'prod_geo_detached__readout_only')):
    pr = DA.resolve_protocol(T, prot, folds); cp = load_json(CAMPAIGN2 / 'readout' / run / 'protocol.json')
    A['protocol_identity'][prot] = dict(sizes=pr['sizes'], fit_equal=pr['fit_rows_sha256'] == cp['fit_rows_sha256'], stop_equal=pr['stop_rows_sha256'] == cp['stop_rows_sha256'], scored_equal=pr['scored_rows_sha256'] == cp['scored_rows_sha256'])
log(f"protocol identity: {A['protocol_identity']}")
# 2. teacher targets identical across the two production caches (the field's measurement space does not depend on the adapter)
import biel_field.codes as CD
c2 = CD.Cache(CAMPAIGN2 / 'cache/prod_frozen_v3_heads'); ch = [0, 50, 107]; same = {}
for i in ch:
    a = np.load(CAMPAIGN2 / f'cache/prod_geo_detached/chunks/{i:05d}.npz'); b = np.load(CAMPAIGN2 / f'cache/prod_frozen_v3_heads/chunks/{i:05d}.npz')
    same[str(i)] = {k: bool(np.array_equal(a[k], b[k])) for k in ('rows', 'y_img', 'y_bands', 'presence', 'coords', 'capture', 'relations')} | dict(z_equal=bool(np.array_equal(a['z'], b['z'])))
A['targets_identical_across_caches'] = same; log(f'targets identical across caches (chunks {ch}): {same}')
# 3. support ladder at scored rows (capture fold 0) and at fit rows (leave own capture out)
pr = DA.resolve_protocol(T, 'capture_fold:0', folds); I = SP.CaptureIndex(T.coords, T.capture, pr['fit'], T.campaign, T.provider); t1 = time.time()
A['ladder'] = dict(fit_captures=int(I.n_captures), scored_queries=SP.ladder_support(I, T.coords[pr['scored']], T.capture[pr['scored']], T.campaign[pr['scored']], sample=4000, seed=1),
                   fit_queries_leave_own_capture_out=SP.ladder_support(I, T.coords[pr['fit']], T.capture[pr['fit']], T.campaign[pr['fit']], sample=4000, seed=2), seconds=round(time.time() - t1, 1))
log('ladder done'); fp = load_json(FOOTPRINT); A['lattice'] = {}
for r in SP.METRIC_RADII_M:
    t1 = time.time(); _, members, rep = SP.lattice_nodes(I, r, fp); rep['seconds'] = round(time.time() - t1, 2); A['lattice'][str(r)] = rep
log('lattice done')
# 4. atom quantisation: k-means++ on the fit rows (bands space) for M in a few sizes; nearest-atom vs nearest other-capture fit row for scored rows
g = np.random.default_rng(3); q = np.sort(g.choice(pr['scored'], 3000, replace=False)); Yq = T.bands(q); fit = pr['fit']; w = DA.capture_weights(T.capture, fit)
t1 = time.time(); Yf = T.y_bands[fit]; nn = np.full(len(q), np.inf, np.float32); Yq_t = torch.from_numpy(Yq)
for s in range(0, len(fit), 16384): nn = np.minimum(nn, torch.cdist(Yq_t, torch.from_numpy(np.asarray(Yf[s:s + 16384], np.float32))).min(1).values.numpy())
A['nearest_fit_row'] = dict(rows=int(len(q)), bands_distance=dict(mean=float(nn.mean()), median=float(np.median(nn)), p90=float(np.quantile(nn, .9))), seconds=round(time.time() - t1, 1))
log(f"nearest fit row (bands): mean {nn.mean():.4f} ({A['nearest_fit_row']['seconds']} s)"); A['quantisation'] = {}
for M in (1024, 4096):
    t1 = time.time(); idx, msd = PR.kmeanspp(Yf, w, M, seed=20261018, log=log); ts = time.time() - t1
    da = PR.distances(Yq, np.asarray(Yf[idx], np.float32)).astype(np.float32).min(1)
    A['quantisation'][str(M)] = dict(seed_seconds=round(ts, 1), seconds_per_atom=round(ts / M, 4), fit_mean_sq_distance_to_nearest_atom=msd, scored_nearest_atom_distance=dict(mean=float(da.mean()), median=float(np.median(da)), p90=float(np.quantile(da, .9))),
                                     ratio_to_nearest_fit_row=float(da.mean() / nn.mean()), distinct_captures=int(len(np.unique(T.capture[fit[idx]]))))
    log(f"M={M}: seed {ts:.0f} s; nearest atom mean {da.mean():.4f} vs nearest fit row {nn.mean():.4f} (ratio {da.mean() / nn.mean():.3f})"); save_json(OUT / 'audit/input_audit.json', A)
A['written'] = now(); A['seconds_total'] = round(time.time() - t0, 1); A['mem_end'] = mem(); save_json(OUT / 'audit/input_audit.json', A); log(f"audit written ({A['seconds_total']} s)")
