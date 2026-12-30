#!/usr/bin/env python3
"""Independent block-matrix replay of the frozen development calibration.

No producer calculation functions imported. No all-observation Gram matrix is
formed. Only the 96 named dense moment members of the old development NPZs are read.
"""
import hashlib
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
from pathlib import Path
import time
import numpy as np

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/conditional_development')


def target(a, b):
    return sum(abs(a[:, :, :, m].reshape(len(a), -1).conj() @
                   b[:, :, :, m].reshape(len(b), -1).T)**2 for m in (1, 2))


def whitening(a):
    vals, vecs = np.linalg.eigh((a+a.T)/2)
    keep = vals > max(1e-14, 1e-10*max(0, vals[-1]))
    return vecs[:, keep]/np.sqrt(vals[keep])


def main():
    started = time.monotonic()
    raw = (ROOT/'development.json').read_bytes()
    info = json.loads(raw)
    paths = [Path(q['path']) for q in info['arrays']]
    total = sum(p.stat().st_size for p in paths) + len(raw)
    if total > 256*2**20:
        raise RuntimeError('Named input size exceeds 256 MiB review forecast')
    moments = []
    for index, record in enumerate(info['arrays']):
        with np.load(record['path'], allow_pickle=False) as z:
            a = z['primary_unmasked_geometry_dense'].astype(np.complex128)
        assert hashlib.sha256(a.tobytes()).hexdigest() == record['array_sha256']
        moments.append(a)
    x = np.stack([(moments[i]+moments[i+1])/2 for i in range(0,96,2)])
    z = x[:, :, :, 0].reshape(48,-1)
    keys = list(info['sources']['groups']['capture_to_dependency_group'])
    # JSON sorted dictionary order is NOT the source array order: use the exact
    # saved fit capture order, then verify correspondence through receipt IDs.
    with np.load(ROOT/'fit.npz', allow_pickle=False) as fit:
        keys = fit['capture_keys'].tolist()
        saved_beta_basis = fit['x_inv_sqrt'] @ fit['weights'] @ fit['y_inv_sqrt'].T
        final_land = fit['landmarks']
        saved_scale = float(fit['scale'])
    for i, key in enumerate(keys):
        receipt = json.loads(Path(info['arrays'][2*i]['receipt_path']).read_text())
        assert receipt['capture_key'] == key
    groups = [info['sources']['groups']['capture_to_dependency_group'][key] for key in keys]
    errors = []
    checked = []
    def check(label, actual, saved):
        delta = abs(float(actual)-float(saved))
        checked.append(delta)
        if delta > 1e-9*max(1.0,abs(float(saved))):
            errors.append({'label':label,'actual':float(actual),'saved':float(saved)})
    all_candidates = {str(p): [] for p in info['penalties']}
    baselines = []
    for fold in info['folds']:
        held = fold['heldout_group']
        train = np.array([i for i,g in enumerate(groups) if g != held])
        test = np.array([i for i,g in enumerate(groups) if g == held])
        ordered = np.array(sorted(train, key=lambda i:keys[i]))
        land = np.random.default_rng(20261230).permutation(ordered)[:24]
        scale = np.mean(np.sum(abs(z[train])**2,axis=1))
        def control(i,j):
            return (1+(z[i].conj() @ z[j].T).real/scale)**2
        gx, gy = control(land,land), target(x[land],x[land])
        ux, uy = whitening(gx), whitening(gy)
        design = control(train,land) @ ux
        response = target(x[train],x[land]) @ uy
        test_design = control(test,land) @ ux
        cross = target(x[test],x[land])
        selfnorm = np.array([target(x[i:i+1],x[i:i+1])[0,0] for i in test])
        # Stream exact mean-target terms as scalars / one-row blocks.
        mean_norm = sum(target(x[i:i+1],x[train]).sum() for i in train)/len(train)**2
        mean_cross = np.array([target(x[i:i+1],x[train]).mean() for i in test])
        baseline = np.mean(selfnorm - 2*mean_cross + mean_norm)
        check(held+':mean', baseline, fold['mean_predictor_error'])
        baselines.append(baseline)
        for penalty in info['penalties']:
            weights = np.linalg.solve(design.T@design/len(train)+penalty*np.eye(design.shape[1]),
                                      design.T@response/len(train))
            beta = test_design @ weights @ uy.T
            error = np.mean(selfnorm-2*np.sum(cross*beta,axis=1)+np.einsum('ij,jk,ik->i',beta,gy,beta))
            check(held+':'+str(penalty),error,fold['candidates'][str(penalty)]['error'])
            all_candidates[str(penalty)].append(error)
    for p, values in all_candidates.items():
        check('aggregate:'+p,np.mean(values),info['candidate_equal_group_errors'][p])
    check('aggregate:mean', np.mean(baselines), info['mean_predictor_equal_group_error'])
    # Reconstruct the final prediction operator in its invariant landmark basis.
    scale = np.mean(np.sum(abs(z)**2,axis=1))
    check('final:scale',scale,saved_scale)
    gx = (1+(z[final_land].conj()@z[final_land].T).real/scale)**2
    gy = target(x[final_land],x[final_land])
    ux,uy=whitening(gx),whitening(gy)
    design=(1+(z.conj()@z[final_land].T).real/scale)**2 @ ux
    response=target(x,x[final_land]) @ uy
    w=np.linalg.solve(design.T@design/48+info['chosen_penalty']*np.eye(design.shape[1]),design.T@response/48)
    delta=np.max(abs(ux@w@uy.T-saved_beta_basis))
    if delta > 1e-8:
        errors.append({'label':'final landmark prediction operator','max_absolute_error':float(delta)})
    result={'schema':'step9_conditional_independent_check_v1','passed':not errors,
            'scope':'All 30 development fold/penalty errors, ten full-mean baselines, aggregates, final prediction operator; no new evaluation outcomes.',
            'checks':len(checked)+1,'maximum_scalar_absolute_error':max(checked),
            'final_operator_max_absolute_error':float(delta),'errors':errors,
            'named_container_bytes':total,'wall_seconds':time.monotonic()-started,
            'development_sha256':hashlib.sha256(raw).hexdigest(),
            'fit_sha256':hashlib.sha256((ROOT/'fit.npz').read_bytes()).hexdigest(),
            'limitations':'Independent numerical replay does not establish prediction adequacy or content independence.'}
    (ROOT/'independent_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
