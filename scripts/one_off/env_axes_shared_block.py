# Diagnostic (env-axes, 2026-09-03): how large is the shared cross-backbone block that the
# stability rule cannot ORDER? Full MCCA at rank 512 with n_comp = 512 on the F3 anchor rows:
# per-component in-sample and held-out (20 % of 5 km blocks) min pairwise |corr| profile, and
# containment of the 329 s34 within-zone axes in the top-K MCCA spans. Run from graph_pipeline/.
import sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'interrogation')
import s38_environment_axes as S
import s32_axis_discovery as S32
from interrogation import io as iio
d = 'outputs_v2_7b/env_axes/F3'; V = S.FRAMES['F3']
rows = np.load(f'{d}/rows_7b.npy'); part = S.partners(V)
t0 = time.time(); views = [S.load_view(v, part[v][rows]) for v in V]; print('views', f'{time.time()-t0:.0f}s', flush=True)
xy = iio.lv95('7b_v2')[rows]; blocks = S.blocks5(xy)
rng = np.random.default_rng(20260824); uniq = np.unique(blocks)
ho = np.isin(blocks, rng.choice(uniq, size=int(round(len(uniq) * 0.2)), replace=False)); fit = ~ho
t0 = time.time(); axes_f, proj_f, lam_f, _ = S32.mcca([v[fit] for v in views], 512, n_comp=512); print('mcca fit', f'{time.time()-t0:.0f}s', flush=True)
m = len(V); prof = []
for k in range(512):
    ins = [abs(np.corrcoef(proj_f[i][:, k], proj_f[j][:, k])[0, 1]) for i in range(m) for j in range(i + 1, m)]
    th = [views[v][ho] @ axes_f[v][:, k] for v in range(m)]
    hos = [abs(np.corrcoef(th[i], th[j])[0, 1]) for i in range(m) for j in range(i + 1, m)]
    prof.append({'k': k, 'lambda': float(lam_f[k]), 'min_pair_fit': float(min(ins)), 'min_pair_holdout': float(min(hos)), 'mean_pair_holdout': float(np.mean(hos))})
P = pd.DataFrame(prof); P.to_parquet(f'{d}/shared_block_profile.parquet', index=False)
for thr in (0.3, 0.5, 0.7, 0.8):
    print(f'components with held-out min-pair >= {thr}: {int((P.min_pair_holdout >= thr).sum())} (of 512)', flush=True)
print('held-out min-pair at k=35/64/128/256/511:', [round(float(P.min_pair_holdout[k]), 3) for k in (35, 64, 128, 256, 511)], flush=True)
sm = pd.read_parquet('outputs_v2_7b/local_axes/local_axes_summary.parquet'); sm = sm[sm.shipped]
out = []
for vi, v in enumerate(V):
    for K in (35, 64, 128, 256, 512):
        Q = np.linalg.qr(axes_f[vi][:, :K].astype(np.float64))[0]
        for r in sm.itertuples():
            Al = np.load(f'outputs_v2_7b/local_axes/zone_{int(r.zone):02d}/rung_{r.rung}/axes_{v}.npy')[:, :int(r.K)]
            c = np.linalg.norm(Q.T @ Al, axis=0) / np.maximum(np.linalg.norm(Al, axis=0), 1e-12)
            out += [{'view': v, 'zone': r.zone, 'rung': r.rung, 'k': k, 'mcca_K': K, 'cos': float(ck)} for k, ck in enumerate(c)]
    R = rng.standard_normal((axes_f[vi].shape[0], 100)); R /= np.linalg.norm(R, axis=0)
    print(v, 'random baseline', {K: round(float(np.median(np.linalg.norm(np.linalg.qr(axes_f[vi][:, :K].astype(np.float64))[0].T @ R, axis=0))), 3) for K in (35, 128, 512)}, flush=True)
D = pd.DataFrame(out); D.to_parquet(f'{d}/s34_mcca_span_containment.parquet', index=False)
print(D.groupby(['view', 'mcca_K']).cos.median().unstack().round(3).to_string(), flush=True)
print('frac>=0.8', D.groupby(['view', 'mcca_K']).cos.apply(lambda c: (c >= 0.8).mean()).unstack().round(3).to_string(), flush=True)
json.dump({'n_comp': 512, 'rank': 512, 'holdout_frac': 0.2, 'n_fit': int(fit.sum()), 'n_holdout': int(ho.sum()),
           'n_components_holdout_minpair_ge': {str(t): int((P.min_pair_holdout >= t).sum()) for t in (0.3, 0.5, 0.7, 0.8)}},
          open(f'{d}/shared_block_report.json', 'w'), indent=1)
print('DONE shared block', flush=True)
