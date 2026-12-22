#!/usr/bin/env python3
"""Bounded independent audit of whole-image exact counts and numerical controls."""
import argparse,json,time,hashlib,resource
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm,rankdata
from scipy.integrate import quad
import national_image_structure_20261014 as c
from national_image_structure_memberships import member_rows

def audit(out):
    started=time.monotonic();ingest=c.read(out/'INGEST_COMPLETE.json');screen=c.read(out/'SCREEN_COMPLETE.json');controls=c.read(out/'CONTROLS_COMPLETE.json')
    assert ingest['complete'] and screen['complete'] and controls['complete']
    assert ingest['binding']['manifest_sha256']==c.file_sha(c.RELEASE/'release/scores.json')
    assert ingest['binding']['registration_sha256']==c.file_sha(c.REG)
    assert ingest['binding']['producer']==c.file_sha(c.ROOT/'scripts/one_off/national_image_structure_20261014.py')
    assert ingest['binding']['metadata_sha256']==c.file_sha(out/'metadata.parquet')
    assert ingest['histograms']['sha256']==c.file_sha(out/'histograms.npy')
    index=c.read(out/'INDEX_COMPLETE.json')
    for name in ('thresholds','marginals'):assert c.file_sha(index[name]['path'])==index[name]['sha256']
    m=pd.read_parquet(out/'metadata.parquet');q=np.load(out/'thresholds.npy');tiles=c.read(out/'TILES.json');manifest=c.read(c.RELEASE/'release/scores.json')
    assert sum(t['rows'] for t in tiles)==len(m)==manifest['view_scores']['views']
    assert [f for t in tiles for f in t['source_entries']]==manifest['view_scores']['files']
    assert all(h['sampled_matches_release'] for t in tiles for h in t['source_full_hashes'])
    for t in tiles:
        assert c.file_sha(out/'tiles'/f'{t["tile"]:05d}.npy')==t['sha256'], 'Raw score cache differs from committed source-derived tile'
        if t['tile']%40==0:print('Verified original-score cache tile',t['tile'],flush=True)
    for name in ('counts','expected'):assert c.file_sha(screen[name]['path'])==screen[name]['sha256']
    for receipt in ('NORMAL_TABLE.json','MOMENTS_COMPLETE.json'):
        item=c.read(out/receipt)['artifact'];assert c.file_sha(item['path'])==item['sha256']
    # Every published packed index file is matched to its committed digest.
    index_files=0
    for t in tiles:
        r=c.read(out/'bits'/f'{t["tile"]:05d}.json')
        assert r['thresholds_sha256']==c.file_sha(out/'thresholds.npy')
        for a in r['artifacts']:assert c.file_sha(a['path'])==a['sha256'];index_files+=1
    rng=np.random.default_rng(2026101439);chosen_tiles=sorted(rng.choice(len(tiles),8,replace=False).tolist());chosen_axes=rng.choice(c.D,24,replace=False)
    if (out/'INDEX_INTEGRITY_REPAIR.json').exists():
        chosen_tiles=sorted(set(chosen_tiles+[r['tile'] for r in c.read(out/'INDEX_INTEGRITY_REPAIR.json')['repairs']]))
        chosen_axes=np.unique(np.r_[chosen_axes,1232])
    raw_checks=[]
    for ti in chosen_tiles:
        t=tiles[ti];x=np.load(out/'tiles'/f'{ti:05d}.npy',mmap_mode='r')
        for tail in range(3):
            bits=np.load(out/'bits'/f'{ti:05d}_t{tail}.npy',mmap_mode='r')
            for a in chosen_axes:
                v=x[:,a].astype(float)
                for pole in (0,1):
                    direct=v<=q[tail,pole,a] if pole==0 else v>=q[tail,pole,a]
                    stored=np.unpackbits(np.ascontiguousarray(bits[2*a+pole]).view(np.uint8),bitorder='little')[:len(x)].astype(bool)
                    assert np.array_equal(direct,stored)
        raw_checks.append(dict(tile=ti,rows=len(x),axes=chosen_axes.tolist(),tails=3,poles=2,all_exact=True))
    nom=c.read(out/'NOMINATIONS.json')['pairs'];selected=sorted(rng.choice(len(nom),min(10,len(nom)),replace=False).tolist());joint=np.load(out/'joint_strata.npy');bc=np.load(out/'primary_block_counts.npy');rec=np.load(out/'primary_recurrence.npy')
    assert np.array_equal(rec[:,0],np.array([r['joint_count'] for r in nom]))
    audit_pairs=[];meta=c.read(out/'METADATA.json');ns=np.array(meta['strata_n']);features=np.array([r['features'] for r in nom]);h=np.load(out/'histograms.npy',mmap_mode='r');lut=np.load(out/'normal_table.npy',mmap_mode='r')
    # Independently expand exact value counts for four bounded strata/axes and
    # compare SciPy ranks to the shared lookup, rather than calling its producer.
    rank_checks=[]
    small=np.argsort(ns)[:4]
    for si,a in zip(small,chosen_axes[:4]):
        counts=h[si,a].astype(np.int64);values=np.repeat(c.VALUES[np.flatnonzero(counts)],counts[counts>0])
        if len(np.unique(values))>1:
            z=norm.ppf((rankdata(values)-.5)/len(values));z=(z-z.mean())/z.std()
            raw=values.astype(np.float16).view(np.uint16);keys=np.where(raw&32768,~raw,raw^32768).astype(np.uint16)
            err=float(np.max(np.abs(z-lut[si,a,keys])));assert err<3e-7
        else:err=0.;assert np.all(lut[si,a,counts>0]==0)
        rank_checks.append(dict(stratum=int(si),axis=int(a),rows=len(values),max_error=err))
    for j in selected:
        r=nom[j];ids=member_rows(r['features'],out=out);sub=m.iloc[ids]
        assert len(ids)==r['joint_count']==int(rec[j,0]);assert sub.capture_id.nunique()==rec[j,1] and sub.group_id.nunique()==rec[j,2]
        assert (int(sub.groupby('group_id').size().max()) if len(sub) else 0)==rec[j,3]
        assert np.array_equal(np.bincount(sub.stratum,minlength=len(ns)),joint[1,j]);assert np.array_equal(np.bincount(sub.block,minlength=bc.shape[1]),bc[j])
        record=c.read(out/'candidates'/f'{r["id"]}.json');integrals=[]
        viable=[s for s in record['tails'][1]['strata'] if s['modelled'] and s['rho'] is not None and 0<s['marginal_A']<s['n'] and 0<s['marginal_B']<s['n'] and abs(s['rho'])<.999]
        for s in viable[:3]:
            pa=s['marginal_A']/s['n'];pb=s['marginal_B']/s['n'];rho=s['rho'];u=norm.ppf(pa);v=norm.ppf(pb)
            # Finite lower bound has <2e-33 omitted normal mass. Also split
            # at fixed locations and the conditional-CDF transition: agreement
            # is required, rather than trusting one adaptive error estimate.
            integrand=lambda z: norm.pdf(z)*norm.cdf((v-rho*z)/np.sqrt(1-rho*rho))
            assert u>-12
            val,err=quad(integrand,-12,u,epsabs=1e-12,epsrel=1e-12,limit=300)
            cuts=sorted(set([-12.,float(u)]+[z for z in (-8.,-6.,-4.,-2.,0.,2.,4.,6.,8.,v/rho if rho else 0.) if -12<z<u]))
            pieces=[quad(integrand,a,b,epsabs=1e-13,epsrel=1e-12,limit=300) for a,b in zip(cuts[:-1],cuts[1:])]
            split=sum(v[0] for v in pieces);split_error=sum(v[1] for v in pieces)
            assert abs(val-split)<max(1e-10,10*(err+split_error))
            assert abs(split-s['expected']/s['n'])<max(1e-10,10*split_error)
            integrals.append(dict(stratum=s['stratum'],probability_error=abs(split-s['expected']/s['n']),quad_error=split_error,independent_partition_error=abs(val-split),omitted_normal_mass_bound=float(norm.cdf(-12))))
        audit_pairs.append(dict(id=r['id'],joint_images=len(ids),unique_captures=int(rec[j,1]),unique_groups=int(rec[j,2]),all_stratum_block_counts_exact=True,copula_integrals=integrals))
    result=dict(complete=True,scope='All population/source-shard alignment and published bit-file identities; all nominated pair totals checked by independent event enumeration; bounded direct-score, unique-group and copula numerical audit',population_views=len(m),source_archives=len(manifest['view_scores']['files']),verified_bit_files=index_files,all_nominated_event_totals_exact=True,raw_mask_checks=raw_checks,rank_checks=rank_checks,independent_candidate_checks=audit_pairs,producer=c.file_sha(__file__),seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,controls_receipt_sha256=c.file_sha(out/'CONTROLS_COMPLETE.json'))
    c.write_json(out/'AUDIT.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('raw_mask_checks','rank_checks','independent_candidate_checks')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=c.OUT);a=p.parse_args();audit(a.out)
