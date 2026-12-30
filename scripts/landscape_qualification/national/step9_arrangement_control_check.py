#!/usr/bin/env python3
"""Independent explicit-permutation checker for the finite Step 9 control.

This implementation does not import the producer's numerical functions.
"""
from __future__ import annotations

import argparse
import itertools
import hashlib
import io
import time
import resource
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import sparse

PERMUTATIONS = np.array(list(itertools.permutations(range(4))))


def exhaustive_kernels(grams):
    """All 24 x 24 assignment kernels from two ring/sector cross-Grams.

    grams[m-1] has row/column index (ring, source sector), flattened ring-major.
    Permutations assign each source sector to one target sector.
    """
    out = {k: np.zeros((24, 24), dtype=np.float64)
           for k in ('within', 'field', 'cross')}
    for m, gram in enumerate(grams, 1):
        w = np.exp(-1j * m * np.pi / 2 * PERMUTATIONS)
        g = np.empty((24, 24, 2, 2), np.complex128)
        gram = np.asarray(gram).reshape(2, 4, 2, 4)
        for r in range(2):
            for t in range(2):
                g[:, :, r, t] = w.conj() @ gram[r, :, t, :] @ w.T
        out['within'] += .25 * np.sum(abs(g)**2, axis=(2, 3))
        out['field'] += abs(np.sum(g, axis=(2, 3)))**2 / 16
        out['cross'] += np.real(g[:, :, 1, 0] * g[:, :, 0, 1].conj()
                               + g[:, :, 1, 1] * g[:, :, 0, 0].conj()) / 8
    return out


def terms(k):
    original = float(k[0, 0])
    original_mean = float(k[0, :].mean())
    mean_original = float(k[:, 0].mean())
    mean_mean = float(k.mean())
    centered = k - k.mean(0)[None, :] - k.mean(1)[:, None] + k.mean()
    return dict(original=original, original_mean=original_mean,
                mean_original=mean_original, mean_mean=mean_mean,
                residual=float(centered[0, 0]),
                mixed=original_mean + mean_original - 2 * mean_mean,
                zero_operator_max_abs=float(max(abs(centered.mean(0)).max(),
                                                abs(centered.mean(1)).max())))


def explicit_features(blocks):
    """Tiny fixtures only: actually form the full outer-product feature."""
    result = {k: [] for k in ('within', 'field', 'cross')}
    for perm in PERMUTATIONS:
        values = {k: [] for k in result}
        for m, b in enumerate(blocks, 1):
            w = np.exp(-1j * m * np.pi / 2 * perm)
            v = np.einsum('s,rsc->rc', w, b)
            within = sum(np.outer(a, a.conj()) for a in v) / 2
            mean = v.mean(0)
            field = np.outer(mean, mean.conj())
            values['within'].append(within.ravel())
            values['field'].append(field.ravel())
            values['cross'].append((field - within / 2).ravel())
        for key in result:
            result[key].append(np.concatenate(values[key]))
    return {key: np.asarray(rows) for key, rows in result.items()}


def selftest():
    rng = np.random.default_rng(931)
    x = [rng.normal(size=(2, 4, 5)) + 1j*rng.normal(size=(2, 4, 5))
         for _ in (1, 2)]
    y = [rng.normal(size=(2, 4, 5)) + 1j*rng.normal(size=(2, 4, 5))
         for _ in (1, 2)]
    grams = [a.reshape(8, 5).conj() @ b.reshape(8, 5).T for a, b in zip(x, y)]
    kernels = exhaustive_kernels(grams)
    xf, yf = explicit_features(x), explicit_features(y)
    checks = {}
    for key, k in kernels.items():
        explicit = np.real(xf[key].conj() @ yf[key].T)
        np.testing.assert_allclose(k, explicit, rtol=1e-12, atol=1e-10)
        centered_explicit = np.real((xf[key]-xf[key].mean(0)).conj()
                                   @ (yf[key]-yf[key].mean(0)).T)
        centered = k-k.mean(0)[None, :]-k.mean(1)[:, None]+k.mean()
        np.testing.assert_allclose(centered, centered_explicit, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(centered.mean(0), 0, atol=1e-10)
        np.testing.assert_allclose(centered.mean(1), 0, atol=1e-10)
        cyclic = [np.flatnonzero(np.all(PERMUTATIONS == ((np.arange(4)+s) % 4), axis=1))[0]
                  for s in range(4)]
        np.testing.assert_allclose(xf[key][cyclic], np.repeat(xf[key][0:1], 4, axis=0),
                                   rtol=1e-12, atol=1e-10)
        checks[key] = {'all_assignment_kernels': int(k.size),
                       'max_abs_explicit_disagreement': float(abs(k-explicit).max()),
                       'zero_operator_max_abs': terms(k)['zero_operator_max_abs']}
    return {'status': 'pass', 'seed': 931, 'fixtures': checks,
            'scope': 'Independent explicit tiny feature maps and every 24x24 permutation pairing; not empirical validation'}


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_arrangement_control_20261230')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def independent_basis(phase):
    # Direct perspective-cell ray and solid-angle integration, no producer import.
    n = 8
    u, v = np.meshgrid((np.arange(n)+.5)/4-1, 1-(np.arange(n)+.5)/4)
    lat = np.arctan2(v.ravel(), np.sqrt(1+u.ravel()**2))
    lon = np.arctan(u.ravel()) + np.deg2rad(phase)
    node, weight = np.polynomial.legendre.leggauss(24)
    area = []
    for r in range(n):
        for c in range(n):
            lo_u, hi_u = -1+c/4, -1+(c+1)/4
            us = (lo_u+hi_u)/2 + node/8
            cap = np.sqrt((1+us**2)/2)
            low, high = np.maximum(1-(r+1)/4, -cap), np.minimum(1-r/4, cap)
            primitive = lambda z: z/((1+us**2)*np.sqrt(1+us**2+z*z))
            area.append(np.sum(weight*np.where(high>low, primitive(high)-primitive(low), 0))/8)
    area = np.asarray(area)
    z = np.sin(lat)
    vertical = np.stack([np.ones(64), z, (3*z*z-1)/2], axis=1)
    return np.stack([area[:,None]*vertical*(np.cos(lat)*np.exp(-1j*lon))[:,None]**m
                     /(4*area.sum()) for m in range(3)])


def close(a, b, name, counts, *, atol=1e-12, rtol=1e-9):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, err_msg=name)
    counts['scalar_values'] += int(np.size(a))


def empirical():
    start = time.monotonic(); counts = defaultdict(int)
    def read_json(path):
        raw = Path(path).read_bytes(); counts['file_bytes_read'] += len(raw)
        return json.loads(raw), sha(raw)
    pre, pre_sha = read_json(ROOT/'preflight.json')
    build, build_sha = read_json(ROOT/'build_receipt.json')
    results, result_sha = read_json(ROOT/'results.json')
    protocol, protocol_sha = read_json(ROOT/'protocol.json')
    receipt, _ = read_json(ROOT/'result_receipt.json')
    assert build['preflight_sha256'] == pre_sha
    assert results['build_receipt_sha256'] == build_sha
    assert receipt['results_sha256'] == result_sha
    assert all(x['protocol_sha256'] == protocol_sha for x in (build, results, receipt))
    records = {r['id']: r for r in build['records']}
    units = {u['id']: u for u in pre['units']}
    loaded = {}
    # Independently reconstruct every block from original visual fields.
    for uid, unit in units.items():
        rec = records[uid]
        raw = Path(rec['block_path']).read_bytes(); counts['file_bytes_read'] += len(raw)
        assert sha(raw) == rec['block_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            saved = {k: f[k] for k in f.files}
        for m in (1,2):
            saved[f'sparse_m{m}'] = sparse.csr_matrix((saved[f'sparse_m{m}_data'],
                saved[f'sparse_m{m}_indices'], saved[f'sparse_m{m}_indptr']), shape=(8,98304))
        for r, entry in enumerate(unit['paths']):
            source = next(s for s in rec['sources'] if s['path'] == entry['visual'])
            raw = Path(entry['visual']).read_bytes(); counts['file_bytes_read'] += len(raw)
            assert len(raw) == source['bytes'] and sha(raw) == source['sha256']
            if entry['expected_sha256'] is not None:
                assert sha(raw) == entry['expected_sha256']
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                dense = np.asarray(f['regional_dense'], dtype=np.float64)
                ids = f['national_ids'].reshape(256,-1)
                vals = np.asarray(f['national_values'], dtype=np.float64).reshape(256,-1)
            basis = independent_basis(entry['phase'])
            field = sparse.coo_matrix((vals.ravel(),
                 (np.repeat(np.arange(256), ids.shape[1]), np.maximum(ids,0).ravel())),
                 shape=(256,32768)).tocsr()
            for m in (0,1,2):
                dense_faces = np.einsum('cl,sck->skl',basis[m],dense)
                sp_faces = [np.asarray(field[s*64:(s+1)*64].T @ basis[m]) for s in range(4)]
                if m == 0:
                    close(dense_faces.sum(0).T.real, saved['m0_dense'][r], uid+' m0 dense',counts)
                    close(sum(sp_faces).T.real, saved['m0_sparse'][r], uid+' m0 sparse',counts)
                else:
                    close(dense_faces.reshape(4,-1),saved[f'dense_m{m}'][4*r:4*r+4],uid+' dense',counts)
                    # Sparse producer orders elevation first; dictionary channels stay complete.
                    expect = np.stack([x.T.ravel() for x in sp_faces])
                    close(expect,saved[f'sparse_m{m}'][4*r:4*r+4].toarray(),uid+' sparse',counts)
            counts['source_containers_checked'] += 1
        if uid == pre['units'][0]['id'] or (unit['scope']=='development' and unit['quartet']==0 and unit['role']==0):
            for r,entry in enumerate(unit['paths']):
                oldpath=Path(entry['visual']).with_name('moments.npz')
                if unit['scope']=='development' and entry['phase']==67.5:
                    assert not oldpath.exists()
                    counts['old_moment_parity_unavailable_new_phase']+=1
                    continue
                raw=oldpath.read_bytes();counts['file_bytes_read']+=len(raw)
                with np.load(io.BytesIO(raw),allow_pickle=False) as old:
                    for family in ('dense','national_sparse'):
                        value=old['primary_unmasked_geometry_'+family]
                        close(value[:,:,0],saved['m0_dense' if family=='dense' else 'm0_sparse'][r].T,'saved m0 identity',counts)
                        for m in (1,2):
                            w=np.exp(-1j*m*np.pi/2*np.arange(4))
                            if family=='dense':v=(w@saved[f'dense_m{m}'][4*r:4*r+4]).reshape(1024,3)
                            else:v=np.asarray(w@saved[f'sparse_m{m}'][4*r:4*r+4]).reshape(3,32768).T
                            close(v,value[:,:,m],'saved moment identity',counts)
                counts['previous_moment_containers_checked']+=1
        loaded[uid] = saved
    edge_raw = (ROOT/'edge_kernels.jsonl').read_bytes();counts['file_bytes_read'] += len(edge_raw)
    assert sha(edge_raw) == receipt['edge_sha256']
    edges = {}; zero = 0.0
    for line in edge_raw.splitlines():
        row = json.loads(line); a,b=loaded[row['unit_a']],loaded[row['unit_b']]
        gs=[]
        for m in (1,2):
            if row['family'] == 'dense':
                g = a[f'dense_m{m}'].conj() @ b[f'dense_m{m}'].T
            else:
                g = (a[f'sparse_m{m}'].conjugate() @ b[f'sparse_m{m}'].T).toarray()
            gs.append(g)
        for variant,k in exhaustive_kernels(gs).items():
            ref=terms(k); got=row[variant]
            for old,new in [('raw','original'),('a_permuted','mean_original'),
                            ('b_permuted','original_mean'),('both_permuted','mean_mean'),('centered','residual')]:
                close(got[old],ref[new],f'edge {variant} {old}',counts)
            close(got['permutation_mean'],ref['mean_mean'],'permutation mean alias',counts)
            close(got['mixed'],ref['mixed'],'mixed feature term',counts)
            zero=max(zero,ref['zero_operator_max_abs'])
        edges[(row['family'],row['unit_a'],row['unit_b'])] = row
        counts['comparison_edges_checked'] += 1
    def kernel(a,b,fam,var,field):
        return edges[(fam,*sorted((a,b)))][var][field]
    def quartet(ids, fam, var, field):
        a,b,c,d=ids
        k=lambda x,y:kernel(x,y,fam,var,field)
        dist=lambda x,y:k(x,x)+k(y,y)-2*k(x,y)
        if field=='mixed':
            return {'C':k(a,c)-k(a,d)-k(b,c)+k(b,d),
                    'same_place_cross_visit_distance':None,'same_visit_between_place_distance':None,
                    'cross_visit_between_place_distance':None}
        return {'C':k(a,c)-k(a,d)-k(b,c)+k(b,d),
                'same_place_cross_visit_distance':(dist(a,c)+dist(b,d))/2,
                'same_visit_between_place_distance':(dist(a,b)+dist(c,d))/2,
                'cross_visit_between_place_distance':(dist(a,d)+dist(b,c))/2}
    plan,_=read_json(pre['repeat_analysis_plan']['path'])
    strata={s['stratum_id']:s for s in plan['strata']}
    repeat_ids={(u['capture_key'],u['width']):u['id'] for u in pre['units'] if u['scope']=='repeat'}
    row_raw=(ROOT/'quartet_rows.jsonl').read_bytes();counts['file_bytes_read']+=len(row_raw)
    assert sha(row_raw)==receipt['row_sha256']
    groups=defaultdict(list)
    for line in row_raw.splitlines():
        row=json.loads(line);s=strata[row['stratum_id']]; pairs={p['pair_id']:p for p in s['repeat_pairs']}
        p,q=pairs[row['pair_a']],pairs[row['pair_b']]
        ids=[repeat_ids[key,s['width']] for key in [p['early_key'],q['early_key'],p['late_key'],q['late_key']]]
        ref=quartet(ids,row['family'],row['variant'],row['field'])
        for f,v in ref.items():
            if v is None: assert row[f] is None
            else: close(row[f],v,'quartet '+f,counts)
        if 'C_mean' in row:
            cm=quartet(ids,row['family'],row['variant'],'both_permuted')['C']
            cr=quartet(ids,row['family'],row['variant'],'raw')['C']
            cc=quartet(ids,row['family'],row['variant'],'centered')['C']
            close(row['C_mean'],cm,'C mean',counts);close(row['C_mixed'],cr-cm-cc,'C mixed',counts)
        groups[(row['stratum_id'],row['family'],row['variant'],row['field'],row['collection'])].append(row)
        counts['quartet_rows_checked']+=1
    fieldnames=('C','same_place_cross_visit_distance','same_visit_between_place_distance','cross_visit_between_place_distance')
    for s in results['stratum_summaries']:
        rows=groups[s['stratum_id'],s['family'],s['variant'],s['field'],s['collection']]
        assert len(rows)==s['quartet_count']
        expected=strata[s['stratum_id']][s['collection']+'_quartets']
        assert len(rows)==len(expected) and {(r['pair_a'],r['pair_b']) for r in rows}=={(q['pair_a'],q['pair_b']) for q in expected}
        for f in fieldnames:
            if s[f] is None:
                assert all(r[f] is None for r in rows); continue
            if s['collection']=='all':ref=np.mean([r[f] for r in rows])
            else:
                places=defaultdict(list)
                for r in rows:
                    for p in (r['place_a'],r['place_b']):places[p].append(r[f])
                ref=np.mean([np.mean(v) for v in places.values()])
            close(s[f],ref,'stratum '+f,counts)
        counts['strata_checked']+=1
    for agg in results['area_aggregates']:
        ss=[s for s in results['stratum_summaries'] if all(s[k]==agg[k] for k in ['arm','family','variant','field','collection'])]
        area={}
        for name in agg['area_values']:
            dates=defaultdict(list)
            for s in ss:
                if s['area_id']==name:dates[s['ordered_datepair']].append(s)
            area[name]={f:(np.mean([np.mean([r[f] for r in rs]) for rs in dates.values()]) if agg['area_values'][name][f] is not None else None) for f in fieldnames}
            for f,v in area[name].items():
                if v is not None: close(agg['area_values'][name][f],v,'area '+f,counts)
        for f in fieldnames:
            if agg['equal_datepair_then_equal_area'][f] is not None:close(agg['equal_datepair_then_equal_area'][f],np.mean([v[f] for v in area.values()]),'overall '+f,counts)
        counts['aggregates_checked']+=1
    dev_ids={(u['quartet'],u['width'],tuple(u['layout']),u['role']):u['id'] for u in pre['units'] if u['scope']=='development'}
    for row in results['development_quartet_rows']:
        aa=[dev_ids[row['quartet'],row['width'],(0,45),c] for c in range(4)]
        bb=[dev_ids[row['quartet'],row['width'],(22.5,67.5),c] for c in range(4)]
        k=lambda a,b:kernel(a,b,row['family'],row['variant'],row['field'])
        dist=lambda a,b:k(a,a)+k(b,b)-2*k(a,b)
        crop=np.mean([dist(a,b) for a,b in zip(aa,bb)])
        denom=np.mean([dist(v[0],v[2]) for v in (aa,bb)]+[dist(v[1],v[3]) for v in (aa,bb)])
        close(row['crop_distance_mean'],crop,'dev crop',counts)
        close(row['same_visit_between_place_reference'],denom,'dev denominator',counts)
        close(row['crop_reference_ratio'],crop/denom,'dev ratio',counts)
        cs=[quartet([x[0],x[2],y[1],y[3]],row['family'],row['variant'],row['field'])['C'] for x in (aa,bb) for y in (aa,bb)]
        for f,v in [('C_layout_a',cs[0]),('C_layout_b',cs[3]),('C_four_layout_assignments_mean',np.mean(cs))]:close(row[f],v,'dev '+f,counts)
        for f,idx in [('C_layout_a_early_b_late',1),('C_layout_b_early_a_late',2)]:
            if f in row:close(row[f],cs[idx],'dev crosslayout',counts)
        counts['development_rows_checked']+=1
    for agg in results['development_aggregate']:
        rows=[r for r in results['development_quartet_rows'] if all(r[f]==agg[f] for f in ['width','family','variant','field'])]
        n=np.mean([r['crop_distance_mean'] for r in rows]);d=np.mean([r['same_visit_between_place_reference'] for r in rows])
        close(agg['ratio_of_equal_quartet_means'],n/d,'dev aggregate',counts)
    for e in results['capture_energies']:
        for target,source in [('raw_energy','raw'),('centered_energy','centered')]:
            close(e[target],kernel(e['unit_id'],e['unit_id'],e['family'],e['variant'],source),'capture energy',counts)
    for a in results['energy_summary']:
        vs=sorted([max(0,e['centered_energy']) for e in results['capture_energies'] if e['family']==a['family'] and e['variant']==a['variant']],reverse=True)
        for f,v in [('minimum',min(vs)),('median',np.median(vs)),('maximum',max(vs)),('top_one_share',vs[0]/sum(vs)),('top_five_share',sum(vs[:5])/sum(vs)),('top_ten_percent_share',sum(vs[:int(np.ceil(len(vs)*.1))])/sum(vs))]:close(a[f],v,'energy summary',counts)
    return {'status':'pass','source_reconstruction':'every saved source packet and block',
            'kernel_method':'explicit24x24assignmenttables, independent of producer coefficient contractions',
            'counts':dict(counts),'max_zero_operator_absolute':zero,
            'results_sha256':result_sha,'script_sha256':sha(Path(__file__).read_bytes()),
            'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'claim':'Numerical/source consistency only, not national or semantic validation'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--selftest',action='store_true')
    parser.add_argument('--empirical',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output and args.output.exists():raise FileExistsError(args.output)
    result=empirical() if args.empirical else selftest()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
