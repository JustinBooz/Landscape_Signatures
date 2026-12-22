#!/usr/bin/env python
"""Whole-dictionary caption context, preserving the corrected pilot estimands.

Production is explicitly invoked with --run, after --certify. Blocks preserve
float64 sufficient statistics losslessly; table_from_block supplies every signed
derived statistic. Full-dictionary LOCO is NOT calculated. --drilldown calls the
original pilot for exact creator omissions on requested atoms/terms only.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import io
import json
from pathlib import Path
import resource
import shutil
import tempfile
import time
import zipfile
import numpy as np
import pandas as pd
from scipy import sparse
import contrast_atom_caption_context as pilot

REPO = Path(__file__).resolve().parents[2]
ROOT = pilot.ROOT
SPEC = REPO / 'v2/atom_evidence_extension_prereg.md'
DEFAULT_CACHE = ROOT / 'all_atom_responses'
DEFAULT_OUT = ROOT / 'all_atom_context'
N_ATOMS = 32768
FORMULAS = {
    'on_off_difference': 'on_prevalence - off_prevalence',
    'term_off_images': 'shared.term_images - term_on_images',
    'continuous_r': 'covariance / sqrt(response_variance * shared.term_variance), only C>=2 and both variances>0; else NaN',
    'continuous_slope': 'covariance / response_variance, only C>=2 and response_variance>0; else NaN',
    'undefined': 'NaN is unsupported, never imputed to zero. A supported zero covariance/r is retained.',
    'LOCO': 'Not computed in these blocks. Use --drilldown for the original exact creator-omission statistic.'}


def save_npz(path, values):
    """Lossless low-cost compression, deterministic member order and timestamps."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, value in sorted(values.items()):
            a = np.asarray(value)
            assert a.dtype != object
            stream = io.BytesIO()
            np.lib.format.write_array(stream, a, allow_pickle=False)
            info = zipfile.ZipInfo(name + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, stream.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    tmp.replace(path)


def prepare(T, ctx):
    """Creator-constant terms have exactly zero within-creator covariance."""
    T = T.tocsr().astype(np.float64)
    assert np.all(T.data == 1)
    tm = pilot.term_means(T, ctx)
    vt = np.maximum(tm * (1 - tm), 0)
    rr = np.repeat(np.arange(T.shape[0]), np.diff(T.indptr))
    take = tm[ctx['c'][rr], T.indices] < 1
    # Dropping within-creator constant-one entries BEFORE multiplication avoids
    # cancellation artifacts from constants, including rare route-specific terms.
    tv = sparse.csr_matrix((T.data[take], (rr[take], T.indices[take])), shape=T.shape)
    tm[vt == 0] = 0
    q = ctx['q']; c = ctx['c']; n = len(c)
    S = sparse.csr_matrix((np.ones(n), (q, np.arange(n))), shape=(ctx['Q'], n))
    U = sparse.csr_matrix((np.ones(ctx['Q']), (ctx['qc'], np.arange(ctx['Q']))), shape=(ctx['C'], ctx['Q']))
    order = np.argsort(c, kind='stable')
    starts = np.r_[0, np.cumsum(ctx['n_images'])[:-1]]
    return dict(T=T, Tvar=tv, tmvar=sparse.csr_matrix(tm), term_variance=vt.mean(0),
                term_images=np.asarray(T.sum(0)).ravel().astype(np.int64),
                term_creators=np.asarray((ctx['A'] @ T).getnnz(axis=0), np.int64),
                S=S, U=U, w=np.asarray(ctx['A'].sum(0)).ravel(), order=order, starts=starts, ctx=ctx)


def on_off_block(Y, p):
    ctx = p['ctx']; c = ctx['c']; q = ctx['q']; C = ctx['C']; B = Y.shape[1]
    on = Y > 0
    nq = p['S'] @ on.astype(np.float64)
    total_nq = np.bincount(q, minlength=ctx['Q'])[:, None]
    noff = total_nq - nq
    kon = p['U'] @ (nq > 0).astype(np.float64)
    koff = p['U'] @ (noff > 0).astype(np.float64)
    eligible = (kon > 0) & (koff > 0)
    K = eligible.sum(0).astype(np.int64)
    denominator = nq[q] * kon[c]
    won = np.divide(on, denominator, out=np.zeros_like(Y), where=denominator > 0)
    denominator = noff[q] * koff[c]
    woff = np.divide(~on, denominator, out=np.zeros_like(Y), where=denominator > 0)
    won *= eligible[c]; woff *= eligible[c]
    pon = (p['T'].T @ won).T
    poff = (p['T'].T @ woff).T
    np.divide(pon, K[:, None], out=pon, where=K[:, None] > 0)
    np.divide(poff, K[:, None], out=poff, where=K[:, None] > 0)
    pon[K == 0] = np.nan; poff[K == 0] = np.nan
    counts = (p['T'].T @ on.astype(np.float64)).T
    assert np.array_equal(counts, np.rint(counts)) and counts.max(initial=0) <= len(Y)
    count_type = np.uint16 if len(Y) <= 65535 else np.uint32
    return dict(on_prevalence=pon, off_prevalence=poff, term_on_images=counts.astype(count_type),
                on_off_eligible_creators=K, on_off_creators_without_both_arms=C-K,
                on_images=on.sum(0), off_images=(~on).sum(0),
                on_sequences=kon.sum(0).astype(np.int64), off_sequences=koff.sum(0).astype(np.int64),
                on_creators=(kon > 0).sum(0), off_creators=(koff > 0).sum(0))


def continuous_block(Y, p):
    ctx = p['ctx']; A = ctx['A']; c = ctx['c']; C = ctx['C']
    ym = A @ Y
    ordered = Y[p['order']]
    ymin = np.minimum.reduceat(ordered, p['starts'], axis=0)
    ymax = np.maximum.reduceat(ordered, p['starts'], axis=0)
    constant = ymin == ymax
    dy = Y - ym[c]
    dy[constant[c]] = 0
    centered_mean = A @ dy
    vy = np.maximum(A @ (dy * dy) - centered_mean * centered_mean, 0)
    vy[constant] = 0
    cov = ((p['Tvar'].T @ (p['w'][:, None] * dy)).T -
           (p['tmvar'].T @ centered_mean).T) / C
    cov[:, p['term_variance'] == 0] = 0
    avgy = vy.mean(0)
    cov[avgy == 0] = 0
    return dict(covariance=cov, response_variance=avgy,
                response_varying_creators=(~constant).sum(0),
                constant_response_creators=constant.sum(0), active_creators=(ymax > 0).sum(0))


def block_statistics(maximum, mean, p):
    maximum = np.asarray(maximum, np.float64); mean = np.asarray(mean, np.float64)
    assert maximum.shape == mean.shape and maximum.ndim == 2
    assert np.isfinite(maximum).all() and np.isfinite(mean).all(), 'Missing response cannot be zero-filled'
    assert (maximum >= 0).all() and (mean >= 0).all()
    assert np.array_equal(maximum > 0, mean > 0), 'MAX/MEAN positivity mismatch'
    out = on_off_block(maximum, p)
    for name, y in [('max', maximum), ('mean', mean)]:
        out.update({name + '_' + k: v for k, v in continuous_block(y, p).items()})
    return out


def table_from_block(block, row, shared, response='mean'):
    """Materialize ALL terms for one atom; no eligibility, ranking or naming gate."""
    assert response in ('max', 'mean')
    cov = np.asarray(block[response+'_covariance'][row], np.float64)
    vy = float(block[response+'_response_variance'][row]); vt = np.asarray(shared['term_variance'])
    C = int(shared['creators'])
    r = pilot.correlation(cov, vy, vt, C)
    slope = cov/vy if C >= 2 and vy > 0 else np.full_like(cov, np.nan)
    return pd.DataFrame(dict(term=np.asarray(shared['vocab']), term_images=np.asarray(shared['term_images']),
        term_creators=np.asarray(shared['term_creators']), term_on_images=block['term_on_images'][row],
        term_off_images=np.asarray(shared['term_images'])-block['term_on_images'][row].astype(np.int64),
        on_prevalence=block['on_prevalence'][row], off_prevalence=block['off_prevalence'][row],
        on_off_difference=block['on_prevalence'][row]-block['off_prevalence'][row],
        continuous_covariance=cov, continuous_response_variance=vy, continuous_term_variance=vt,
        continuous_r=r, continuous_slope=slope,
        on_off_eligible_creators=int(block['on_off_eligible_creators'][row]),
        continuous_response_varying_creators=int(block[response+'_response_varying_creators'][row])))


def shared_arrays(vocab, p):
    return dict(vocab=vocab, term_images=p['term_images'], term_creators=p['term_creators'],
                term_variance=p['term_variance'], creators=np.asarray(p['ctx']['C']),
                sequences=np.asarray(p['ctx']['Q']), images=np.asarray(p['T'].shape[0]))


def read_atom_table(out, family, route, atom, response='mean'):
    """Read one completed block, deriving the full vocabulary table without gates.

    Works during a production run once that block's receipt exists. Returns all
    terms, including supported zeros and explicitly undefined standardized values.
    """
    out=Path(out); manifest=json.loads((out/'manifest.json').read_text())
    assert 0<=atom<N_ATOMS and response in ('max','mean')
    size=int(manifest['block_size']); first=(atom//size)*size; last=min(first+size,N_ATOMS)
    folder=out/f'{family}__{route}'; path=folder/f'atoms_{first:05d}_{last:05d}.npz'
    receipt=json.loads(path.with_suffix('.json').read_text())
    assert receipt['key']==manifest['key'] and pilot.identity(path)==receipt['product']
    sr=json.loads((folder/'shared.json').read_text())
    assert sr['key']==manifest['key'] and pilot.identity(folder/'shared.npz')==sr['product']
    with np.load(path,allow_pickle=False) as block, np.load(folder/'shared.npz',allow_pickle=False) as shared:
        row=atom-first; assert int(block['atoms'][row])==atom
        table=table_from_block(block,row,shared,response)
    table['atom']=atom; table['family']=family; table['route']=route; table['response']=response
    table.attrs['full_dictionary_loco']='NOT COMPUTED'
    return table


def assert_same(actual, expected, name, checks=None):
    actual = np.asarray(actual); expected = np.asarray(expected)
    assert actual.shape == expected.shape, name
    assert np.array_equal(np.isnan(actual), np.isnan(expected)), name + ': undefined mismatch'
    np.testing.assert_allclose(actual, expected, rtol=5e-11, atol=5e-13, equal_nan=True, err_msg=name)
    if checks is not None:
        finite = np.isfinite(expected)
        error = np.abs(actual[finite]-expected[finite])
        checks.append(dict(statistic=name, elements=actual.size,
                           maximum_absolute_error=float(error.max(initial=0))))


def compare_scalar(Y, p, result, response, checks, name):
    T = p['T']; ctx = p['ctx']; shared = shared_arrays(np.arange(T.shape[1]).astype(str), p)
    for j in range(Y.shape[1]):
        a = pilot.on_off(T, Y[:, j], ctx); b = pilot.continuous(T, Y[:, j], ctx)
        table = table_from_block(result, j, shared, response)
        for col, expected in [('on_off_difference', a['effect']), ('on_prevalence', a['on_prevalence']),
                ('off_prevalence', a['off_prevalence']), ('continuous_covariance', b['covariance']),
                ('continuous_r', b['r']), ('continuous_slope', b['slope']),
                ('continuous_term_variance', b['term_variance'])]:
            assert_same(table[col], expected, f'{name}/{response}/{j}/{col}', checks)
        assert_same(result[response+'_response_variance'][j], b['response_variance'], name, checks)
        for k in ('eligible_creators','creators_without_both_arms'):
            assert result['on_off_'+k][j] == a['support'][k]
        for k in ('on_images','off_images','on_sequences','off_sequences','on_creators','off_creators'):
            assert result[k][j] == a['support'][k]
        for k in ('response_varying_creators','constant_response_creators','active_creators'):
            assert result[response+'_'+k][j] == b['support'][k]


def battery():
    inherited = pilot.battery(); checks = []
    rng = np.random.default_rng(20260923)
    creator = np.repeat(['a','b','c','d'], [7,11,13,9])
    seq = np.asarray([str(i//3) for i in range(40)])
    T = rng.integers(0, 2, (40, 9)).astype(float)
    T[:, 0] = 0; T[:, 1] = 1; T[:, 2] = creator == 'a'
    T[:, 3] = 0; T[0, 3] = 1; T[:, 4] = 1-T[:, 5]
    Y = rng.random((40, 10)); Y[Y < .45] = 0
    Y[:, 0] = 0; Y[:, 1] = 3; Y[:, 2] = np.repeat([1e12,2e12,3e12,4e12],[7,11,13,9])
    Y[:, 3] = Y[:, 4]*1e-8; Y[:, 5] = Y[:, 4]*1e8
    M = Y*rng.uniform(.01, 1, Y.shape); M[:, :3] = Y[:, :3]
    ctx = pilot.context(creator, seq); p = prepare(sparse.csr_matrix(T), ctx)
    out = block_statistics(Y, M, p)
    compare_scalar(Y, p, out, 'max', checks, 'heterogeneous-known-answers')
    compare_scalar(M, p, out, 'mean', checks, 'heterogeneous-known-answers')
    for start in range(0, Y.shape[1], 3):
        small = block_statistics(Y[:,start:start+3], M[:,start:start+3], p)
        for k in out:
            assert_same(small[k], out[k][start:start+3], 'block-invariance/'+k, checks)
    for arr, message in [(Y.copy(), 'missing response'), (M.copy(), 'support mismatch')]:
        arr[0,0] = np.nan if message == 'missing response' else 1
        try: block_statistics(Y, arr, p)
        except AssertionError: checks.append(dict(statistic='refuse '+message, elements=1, maximum_absolute_error=0))
        else: raise AssertionError('Did not refuse '+message)
    # Small-creator, arm-deficient, exact-constant nonbinary sequence-size cases.
    for C in (1,2,3):
        c = np.repeat(np.arange(C).astype(str),21); s = np.tile(['q']*7+['r']*14,C)
        y = np.c_[np.tile(np.arange(21),C), np.ones(C*21), np.zeros(C*21)].astype(float)
        t = sparse.csr_matrix(np.c_[np.ones(C*21),np.zeros(C*21),np.tile(np.arange(21)%2,C)])
        pp = prepare(t,pilot.context(c,s)); oo = block_statistics(y,y,pp)
        compare_scalar(y,pp,oo,'max',checks,f'{C}-creators')
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'block.npz'; save_npz(path,out)
        first=path.read_bytes(); save_npz(path,out)
        assert path.read_bytes()==first, 'Non-deterministic compression'
        with np.load(path,allow_pickle=False) as stored:
            for k in out:
                assert np.array_equal(stored[k],out[k],equal_nan=True), 'Lossy block storage'
        checks.append(dict(statistic='deterministic lossless float64/count serialization',elements=len(out),maximum_absolute_error=0))
    return dict(status='PASS', inherited=inherited, comparisons=len(checks), checks=checks)


def load_inputs(cache):
    cache = Path(cache); protocol = json.loads(pilot.PROTOCOL.read_text())
    assert (cache/'complete.json').exists(), 'Response cache must be completed and pinned first'
    for item in protocol['inputs']:
        assert pilot.identity(item['path']) == item, 'Frozen pilot input drift'
    # Verify the receipts' stored hashes, not merely the currently present files.
    # Otherwise a changed cache/table could acquire a new generation key silently.
    for receipt in (cache/'complete.json',pilot.OUT/'complete.json'):
        complete = json.loads(receipt.read_text())
        items = complete['products']
        if isinstance(items,dict): items = list(items.values())
        assert items
        for item in items:
            assert {'path','sha256','mtime_ns','bytes'} <= item.keys()
            assert pilot.identity(item['path']) == item, 'Completed input product drift'
    files = [SPEC, Path(__file__), Path(pilot.__file__), pilot.PROTOCOL,
             pilot.OUT/'complete.json', cache/'complete.json', cache/'metadata.parquet',
             cache/'max.npz', cache/'mean.npz'] + [Path(x['path']) for x in protocol['inputs']]
    pins = [pilot.identity(x) for x in files]
    old = pd.read_parquet(protocol['inputs'][1]['path']); old = pilot.physical_dedup(old)
    old = old.loc[old.patch_decode_valid & old.physical_id_valid & old.sequence_valid & old.creator_valid]
    old = old.sort_values('global_index').reset_index(drop=True)
    d = pd.read_parquet(cache/'metadata.parquet')
    assert len(d) == 13374 and len(d) == len(old), 'Registered cohort changed'
    for col in ['global_index','image_uid','source','physical_image_id','sequence_id','creator_id']:
        assert np.array_equal(d[col].to_numpy(), old[col].to_numpy()), 'Response row identity mismatch: '+col
    assert np.array_equal(d.row_index,np.arange(len(d)))
    assert d.response_observed.all() and (d.valid_regions>0).all(), 'Missing response cannot be zero-filled'
    assert d.image_uid.is_unique and d.physical_image_id.is_unique
    assert (d.groupby('sequence_id').creator_id.nunique()==1).all()
    matrices = {}
    for name in ('max','mean'):
        a = sparse.load_npz(cache/f'{name}.npz').astype(np.float64).tocsc()
        assert a.shape == (len(d),N_ATOMS) and np.isfinite(a.data).all() and (a.data>=0).all()
        a.sum_duplicates(); a.eliminate_zeros(); a.sort_indices(); matrices[name]=a
    maximum = matrices['max']; mean = matrices['mean']
    assert np.array_equal(maximum.indptr,mean.indptr) and np.array_equal(maximum.indices,mean.indices)
    assert np.all(mean.data <= maximum.data + 1e-6*np.maximum(maximum.data,1e-12))
    for atom in protocol['atoms']:
        assert np.array_equal(maximum[:,atom].toarray().ravel(), old[f'atom_{atom}'].to_numpy(np.float64)), f'Pilot MAX mismatch: {atom}'
    terms = pd.read_parquet(protocol['inputs'][2]['path'],filters=[('model','in',protocol['families'])])
    assert not terms.duplicated(['image_uid','model']).any()
    key = hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest()
    return dict(protocol=protocol, data=d, old=old, matrices=matrices, terms=terms, pins=pins, key=key)


def populations(inputs):
    d=inputs['data']; cache=inputs['terms']; protocol=inputs['protocol']
    for family in protocol['families']:
        fam=cache[cache.model==family].set_index('image_uid')
        present=d.image_uid.isin(fam.index).to_numpy()
        dd=d.loc[present].reset_index(drop=True); indices=np.flatnonzero(present)
        ordered=fam.reindex(dd.image_uid); assert not ordered.terms.isna().any()
        T,vocab=pilot.term_matrix(ordered.terms)
        for route in protocol['routes']:
            choose=(dd.source==route).to_numpy(); sub=dd.loc[choose].reset_index(drop=True)
            p=prepare(T[choose],pilot.context(sub.creator_id.to_numpy(),sub.sequence_id.to_numpy()))
            yield family,route,indices[choose],p,shared_arrays(vocab,p)


def verify_pilot(inputs, out):
    if (out/'certificate.json').exists():
        previous=json.loads((out/'certificate.json').read_text())
        assert previous['key']==inputs['key'] and previous['status']=='PASS', 'Certification generation drift'
        for item in previous['pilot_measurements']:
            assert pilot.identity(item['file']['path'])==item['file']
        return previous
    start=time.perf_counter(); cert=battery(); comparisons=[]; measurements=[]
    atoms=np.asarray(inputs['protocol']['atoms'],np.int64)
    for family,route,rows,p,shared in populations(inputs):
        begin=time.perf_counter()
        maximum=inputs['matrices']['max'][:,atoms][rows].toarray()
        mean=inputs['matrices']['mean'][:,atoms][rows].toarray()
        block=block_statistics(maximum,mean,p); block['atoms']=atoms
        # Paired MEAN is independently compared with the original scalar oracle.
        compare_scalar(mean,p,block,'mean',comparisons,f'{family}/{route}')
        for j,atom in enumerate(atoms):
            reference=pilot.OUT/f'{family}__{route}__atom_{atom}.parquet'
            original=pd.read_parquet(reference)
            actual=table_from_block(block,j,shared,'max')
            assert original.term.tolist()==actual.term.tolist()
            for col in actual.columns:
                if col!='term': assert_same(actual[col],original[col],f'{family}/{route}/{atom}/{col}',comparisons)
        path=out/f'pilot_{family}__{route}.npz'
        save_npz(path,block)
        measurements.append(dict(family=family,route=route,atoms=len(atoms),terms=len(shared['vocab']),
            seconds=time.perf_counter()-begin,compressed_bytes=path.stat().st_size,
            uncompressed_array_bytes=sum(v.nbytes for v in block.values()),file=pilot.identity(path)))
    cert.update(key=inputs['key'],inputs=inputs['pins'],pilot_shared_stat_comparisons=comparisons,
                pilot_measurements=measurements,seconds=time.perf_counter()-start,
                peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                full_dictionary_loco='NOT COMPUTED',storage='lossless float64 sufficient statistics; counts exact unsigned integers',
                formulas=FORMULAS)
    pilot.write_json(out/'certificate.json',cert)
    return cert


def run(inputs,out,block_size,reserve_gib):
    cert_path=out/'certificate.json'; assert cert_path.exists(), 'Run --certify first'
    cert=json.loads(cert_path.read_text()); assert cert['key']==inputs['key'] and cert['status']=='PASS'
    receipt=out/'complete.json'
    if receipt.exists():
        done=json.loads(receipt.read_text()); assert done['key']==inputs['key']
        for item in done['products']: assert pilot.identity(item['path'])==item
        print('Already complete',out); return
    manifest=dict(key=inputs['key'],inputs=inputs['pins'],atoms=N_ATOMS,block_size=block_size,
        formulas=FORMULAS,storage='NPZ deflate level1; all numerical moments/prevalences float64, lossless',
        max_mean_positive_invariant='verified full cache',full_dictionary_loco='NOT COMPUTED',
        population_scope='Corrected pilot 13374 caption-selected physical-deduplicated Mapillary images; not national sampling',
        certificate=pilot.identity(cert_path),populations=[])
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text()); assert old['key']==inputs['key'] and old['block_size']==block_size
    else: pilot.write_json(manifest_path,manifest)
    products=[cert_path]; start=time.perf_counter()
    for family,route,rows,p,shared in populations(inputs):
        folder=out/f'{family}__{route}'; folder.mkdir(exist_ok=True)
        sp=folder/'shared.npz'
        if not sp.exists(): save_npz(sp,shared)
        with np.load(sp,allow_pickle=False) as stored:
            for k,v in shared.items(): assert np.array_equal(stored[k],v,equal_nan=True) if np.asarray(v).dtype.kind!='U' else np.array_equal(stored[k],v)
        sr=folder/'shared.json'
        if sr.exists():
            rr=json.loads(sr.read_text()); assert rr['key']==inputs['key'] and pilot.identity(sp)==rr['product']
        else: pilot.write_json(sr,dict(key=inputs['key'],product=pilot.identity(sp)))
        products.extend([sp,sr])
        population=dict(family=family,route=route,images=len(rows),creators=p['ctx']['C'],sequences=p['ctx']['Q'],
                        terms=len(shared['vocab']),missing_family_captions=int(((inputs['data'].source==route).sum())-len(rows)),
                        shared=str(sp),blocks=[])
        for first in range(0,N_ATOMS,block_size):
            last=min(first+block_size,N_ATOMS); bp=folder/f'atoms_{first:05d}_{last:05d}.npz'; rp=bp.with_suffix('.json')
            if rp.exists():
                rr=json.loads(rp.read_text()); assert rr['key']==inputs['key'] and rr['first']==first and rr['last']==last
                assert pilot.identity(bp)==rr['product'], 'Checkpoint drift'
            else:
                free=shutil.disk_usage(out).free
                assert free>reserve_gib*2**30, f'Disk reserve reached; safely checkpointed, free={free/2**30:.1f}GiB'
                begin=time.perf_counter()
                # CSC is column-major: select the atom block before route rows,
                # avoiding a whole-response-cache row copy for every block.
                maximum=inputs['matrices']['max'][:,first:last][rows].toarray()
                mean=inputs['matrices']['mean'][:,first:last][rows].toarray()
                values=block_statistics(maximum,mean,p); values['atoms']=np.arange(first,last,dtype=np.int32)
                save_npz(bp,values)
                rr=dict(key=inputs['key'],first=first,last=last,product=pilot.identity(bp),seconds=time.perf_counter()-begin,
                        uncompressed_array_bytes=sum(v.nbytes for v in values.values()),
                        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
                pilot.write_json(rp,rr)
                del values,maximum,mean
                print(json.dumps(dict(family=family,route=route,first=first,last=last,seconds=rr['seconds'],bytes=rr['product']['bytes'])),flush=True)
            products.extend([bp,rp]); population['blocks'].append(str(rp))
        manifest['populations'].append(population)
        pilot.write_json(manifest_path,manifest)
    manifest.update(seconds=time.perf_counter()-start,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    pilot.write_json(manifest_path,manifest); products.append(manifest_path)
    pilot.write_json(receipt,dict(key=inputs['key'],products=[pilot.identity(x) for x in products]))


def drilldown(inputs,out,atoms,terms,family_filter,route_filter):
    """Whole-creator omissions from the unchanged pilot, with every requested term."""
    atoms=np.asarray(sorted(set(atoms)),np.int64); assert ((atoms>=0)&(atoms<N_ATOMS)).all()
    assert len(atoms)>0 and len(atoms)<=64, 'Use <=64 requested atoms per bounded drilldown'
    selection=dict(atoms=atoms.tolist(),terms=terms,family=family_filter,route=route_filter)
    request=hashlib.sha256(json.dumps(selection,sort_keys=True).encode()).hexdigest()[:16]
    target=out/'drilldowns'/request; target.mkdir(parents=True,exist_ok=True); products=[]; coverage=[]
    for family,route,rows,p,shared in populations(inputs):
        if family_filter and family!=family_filter: continue
        if route_filter and route!=route_filter: continue
        take=np.ones(len(shared['vocab']),bool) if terms is None else np.isin(shared['vocab'],terms)
        vocabulary=shared['vocab'][take]; tt=p['T'][:,take]
        coverage.append(dict(family=family,route=route,terms_calculated=len(vocabulary),
            requested_terms_absent_from_family_vocabulary=[] if terms is None else sorted(set(terms)-set(vocabulary))))
        for response in ('max','mean'):
            yy=inputs['matrices'][response][:,atoms][rows].toarray()
            for j,atom in enumerate(atoms):
                a=pilot.on_off(tt,yy[:,j],p['ctx']); b=pilot.continuous(tt,yy[:,j],p['ctx'])
                df=pd.DataFrame(dict(term=vocabulary,on_off_difference=a['effect'],continuous_r=b['r'],
                    on_off_leave_one_creator_out_min=a['loo_min'],on_off_leave_one_creator_out_max=a['loo_max'],
                    on_off_leave_one_creator_out_defined=a['loo_supported'],
                    on_off_leave_one_creator_out_undefined=p['ctx']['C']-a['loo_supported'],
                    continuous_leave_one_creator_out_min=b['loo_min'],continuous_leave_one_creator_out_max=b['loo_max'],
                    continuous_leave_one_creator_out_defined=b['loo_supported'],
                    continuous_leave_one_creator_out_undefined=p['ctx']['C']-b['loo_supported']))
                path=target/f'{family}__{route}__{response}__atom_{atom}.parquet'
                tmp=path.with_suffix('.parquet.tmp');df.to_parquet(tmp,index=False);tmp.replace(path);products.append(path)
    pilot.write_json(target/'complete.json',dict(key=inputs['key'],selection=selection,coverage=coverage,inputs=inputs['pins'],
        products=[pilot.identity(x) for x in products],qualification='Exact original creator-omission extrema; not confidence intervals; requested subset only'))
    print(target)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    mode=a.add_mutually_exclusive_group(required=True)
    mode.add_argument('--test',action='store_true');mode.add_argument('--certify',action='store_true')
    mode.add_argument('--run',action='store_true');mode.add_argument('--drilldown',action='store_true')
    a.add_argument('--cache',type=Path,default=DEFAULT_CACHE);a.add_argument('--out',type=Path,default=DEFAULT_OUT)
    a.add_argument('--block-size',type=int,default=64);a.add_argument('--reserve-gib',type=float,default=200)
    a.add_argument('--atoms',type=int,nargs='+');a.add_argument('--terms',nargs='+')
    a.add_argument('--family',choices=['gemma4','molmo2']);a.add_argument('--route',choices=['mapillary_expansion','mapillary_sequence'])
    args=a.parse_args()
    if args.test:
        result=battery();print(json.dumps(dict(status=result['status'],inherited_checks=result['inherited']['checks'],comparisons=result['comparisons']),indent=2));return
    assert 1<=args.block_size<=256 and args.reserve_gib>=200
    args.out.mkdir(parents=True,exist_ok=True);inputs=load_inputs(args.cache)
    if args.certify:
        cert=verify_pilot(inputs,args.out)
        print(json.dumps(dict(status=cert['status'],seconds=cert['seconds'],peak_rss_gib=cert['peak_rss_gib'],measurements=cert['pilot_measurements']),indent=2))
    elif args.drilldown:
        assert args.atoms,'--drilldown requires --atoms'
        drilldown(inputs,args.out,args.atoms,args.terms,args.family,args.route)
    else: run(inputs,args.out,args.block_size,args.reserve_gib)


if __name__=='__main__': main()
