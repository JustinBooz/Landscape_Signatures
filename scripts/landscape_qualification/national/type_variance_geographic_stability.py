#!/usr/bin/env python3
"""Frozen descriptive geographic stability check for released mapped cell means."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_20261229')
FIELDS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions/fields'
MEMBERSHIPS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence'
IMPL = ROOT / 'scripts/landscape_qualification/national/type_variance_complete.py'
STL = ROOT / 'v2/qualification_stl_variance_checkpoint_20261228.json'
NATIONAL = ROOT / 'v2/qualification_national_mapped_variance_checkpoint_20261228.json'
PRODUCER = ROOT / 'scripts/one_off/spatial_field_regions.py'

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    t0 = time.monotonic()
    protocol_path = OUT / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    layers = protocol['layers']
    assert layers == ['stl_types','agroscope_agri','opal_sub','opal_main','stl_naturraum','biogeo_12','biogeo_6']
    assert protocol['geographic_rule']['block_width_km'] == [20,40]
    assert protocol['weights'] == ['area','image_count']
    assert protocol['resource_caps']['attempts'] == 1
    # Source verification was completed before outcome calculation: producer
    # cell_index returns ix,iy, and bin_sums uses flat=iy*W+ix.
    producer_text = PRODUCER.read_text()
    assert 'flat=iy*W+ix' in producer_text and 'ix=np.floor(xy[:,0]/CELL)' in producer_text
    spec = importlib.util.spec_from_file_location('type_variance_complete', IMPL)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert (m.GRID_H,m.GRID_W,m.GRID_E0_KM,m.GRID_N0_KM,m.R,m.MIN_IMAGES)==(228,351,2483,1072,256,20)
    files = [protocol_path, IMPL, STL, NATIONAL, PRODUCER, FIELDS/'count.npy', FIELDS/'sums.npy', FIELDS/'lattice.npz']
    files += [MEMBERSHIPS/l/'membership.npz' for l in layers]
    size = {str(p):p.stat().st_size for p in files}
    if os.statvfs(OUT).f_bavail*os.statvfs(OUT).f_frsize < protocol['resource_caps']['disk_free_floor_bytes']:
        raise RuntimeError('disk free below protocol floor')
    # A conservative logical-read ledger counts every complete source hash,
    # the mapped feature array, and the specific small NPZ members consumed.
    hashes = {str(p):sha256(p) for p in files}
    logical_read = sum(size.values())
    count = np.load(FIELDS/'count.npy',mmap_mode='r')
    sums = np.load(FIELDS/'sums.npy',mmap_mode='r')
    with np.load(FIELDS/'lattice.npz',allow_pickle=False) as lattice:
        assert (int(lattice['H']),int(lattice['W']),int(lattice['E0']),int(lattice['N0'])) == (228,351,2483,1072)
        lam = np.asarray(lattice['eigenvalues'],dtype=np.float64)
    assert count.shape==(228*351,) and sums.shape==(228*351,256) and lam.shape==(256,)
    assert np.isfinite(lam).all() and np.isfinite(np.asarray(count)).all()
    assert np.all(count>=0) and np.all(count==np.floor(count))
    scale = np.sqrt(np.maximum(lam,0.0))
    n = len(count)
    row = np.arange(n,dtype=np.int32)//351
    col = np.arange(n,dtype=np.int32)%351
    e = 2483.5+col
    north = 1072.5+row
    subset_index = {width: (np.floor(e/width).astype(np.int8)%2 + 2*(np.floor(north/width).astype(np.int8)%2)) for width in (20,40)}
    block_id = {width: np.stack((np.floor(e/width).astype(np.int16),np.floor(north/width).astype(np.int16)),axis=1) for width in (20,40)}
    accepted_stl = json.loads(STL.read_text())
    accepted_nat = {v['layer']:v for v in json.loads(NATIONAL.read_text())['layers']}
    all_results=[]; rows=[]
    for layer in layers:
        with np.load(MEMBERSHIPS/layer/'membership.npz',allow_pickle=True) as z:
            cats=[str(x) for x in z['categories'].tolist()]
            bits=np.asarray(z['cell_bits'])
            assert (int(z['H']),int(z['W']))==(228,351)
        C=len(cats)
        assert bits.dtype==np.uint64 and bits.shape==(n,) and 1<=C<=63 and len(set(cats))==C
        supported=np.asarray(count)>=20
        covered=(bits>>np.uint64(63))&np.uint64(1)==1
        catbits=bits & np.uint64((1<<C)-1)
        one=np.fromiter((int(v).bit_count()==1 for v in catbits),dtype=bool,count=n)
        finite=np.isfinite(np.asarray(sums)).all(axis=1)
        eligible=supported & covered & one & finite
        ix=np.flatnonzero(eligible)
        labels=np.fromiter((int(catbits[i]).bit_length()-1 for i in ix),dtype=np.int64,count=len(ix))
        X=(np.asarray(sums[ix],dtype=np.float64)/np.asarray(count[ix],dtype=np.float64)[:,None])*scale
        assert len(ix)>0 and np.isfinite(X).all()
        full_counts=np.bincount(labels,minlength=C)
        layer_result={'layer':layer,'categories':cats,'eligible_cells':len(ix),'category_cells':full_counts.tolist(),
                      'excluded':{'under_20_images':int((~supported).sum()),'unknown_or_uncovered':int((supported & (~covered | (catbits==0))).sum()),
                                  'overlap':int((supported & covered & (~one) & (catbits!=0)).sum()),
                                  'nonfinite':int((supported & covered & one & ~finite).sum())},'weights':{}}
        for mode in ('area','image_count'):
            weights=np.ones(len(ix),dtype=np.float64) if mode=='area' else np.asarray(count[ix],dtype=np.float64)
            national=m._weighted_sums(X,labels,weights,C)
            target=(accepted_stl['equal_cell_within_share'] if mode=='area' else accepted_stl['image_count_weighted_cell_within_share']) if layer=='stl_types' else accepted_nat[layer]['equal_cell_within_share' if mode=='area' else 'image_count_within_share']
            target_cells=accepted_stl['eligible_cells'] if layer=='stl_types' else accepted_nat[layer]['cells']
            assert national['n_cells']==target_cells and abs(national['within_share']-target)<=5e-11, (layer,mode,national['within_share'],target)
            mode_result={'national':national,'accepted_within_share':target,'baseline_abs_difference':abs(national['within_share']-target),'scales':{}}
            for width in (20,40):
                assignment=subset_index[width][ix]
                assert np.bincount(assignment,minlength=4).sum()==len(ix)
                scale_result=[]
                for s in range(4):
                    take=assignment==s
                    stat=m._weighted_sums(X[take],labels[take],weights[take],C)
                    blocks=int(len(np.unique(block_id[width][ix[take]],axis=0)))
                    stat.update({'subset':s,'block_width_km':width,'block_count':blocks,
                                 'category_count':int(np.count_nonzero(stat['category_cells'])),
                                 'absent_categories':[cats[j] for j,v in enumerate(stat['category_cells']) if v==0],
                                 'within_delta_pp':100*(stat['within_share']-national['within_share']),
                                 'between_delta_pp':100*(stat['between_share']-national['between_share'])})
                    scale_result.append(stat)
                    rows.append({'layer':layer,'weight':mode,'block_km':width,'subset':s,'national_within_pct':100*national['within_share'],
                                 'subset_within_pct':100*stat['within_share'],'within_delta_pp':stat['within_delta_pp'],
                                 'subset_between_pct':100*stat['between_share'],'cells':stat['n_cells'],'blocks':blocks,
                                 'categories_present':stat['category_count'],'categories_absent':C-stat['category_count'],'weight_total':stat['weight_sum']})
                assert sum(v['n_cells'] for v in scale_result)==len(ix)
                assert sum(v['weight_sum'] for v in scale_result)==national['weight_sum']
                mode_result['scales'][str(width)]=scale_result
            layer_result['weights'][mode]=mode_result
        all_results.append(layer_result)
    result={'schema':'manual_task1_geographic_stability_v1','protocol_sha256':hashes[str(protocol_path)],
            'grid_verification':{'producer':str(PRODUCER),'producer_sha256':hashes[str(PRODUCER)],'flat_index':'row*351+column',
                                 'centre_km':'(2483+column+0.5, 1072+row+0.5)'},'layers':all_results,
            'limits':protocol['interpretation_limits']}
    (OUT/'subset_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Geographic stability of mapped-type cell-mean variance','',
           'Frozen 20 km primary and 40 km sensitivity: four geographically disjoint interleaved block subsets per scale. Within share is the fraction of released 256-direction cell-mean variance remaining within mapped categories. National references reproduce the accepted checkpoints.','',
           '| Layer | Weight | National within | 20 km range (pp) | 40 km range (pp) | 20 km min–max within | 40 km min–max within |',
           '|---|---|---:|---:|---:|---:|---:|']
    for v in all_results:
        for mode,mr in v['weights'].items():
            a=[x['within_share']*100 for x in mr['scales']['20']];b=[x['within_share']*100 for x in mr['scales']['40']]
            lines.append(f"| {v['layer']} | {mode} | {100*mr['national']['within_share']:.2f}% | {max(a)-min(a):.2f} | {max(b)-min(b):.2f} | {min(a):.2f}–{max(a):.2f}% | {min(b):.2f}–{max(b):.2f}% |")
    lines += ['', 'Each subset’s cell count, block count, category support and total weight are in `summary.csv`; category counts and absent names are in `subset_results.json`. These are deterministic descriptive subsets, with no confidence interval or independence claim. Differences may include category and capture composition. The seven layers have different eligible masks and are not competing classifier rankings. The released globally fitted cell means do not establish native image-level or type-specific internal structure.','']
    (OUT/'summary.md').write_text('\n'.join(lines))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    colors=plt.cm.tab10(np.arange(7))
    for ri,mode in enumerate(('area','image_count')):
        for ci,width in enumerate((20,40)):
            ax=axes[ri,ci]
            for j,v in enumerate(all_results):
                mr=v['weights'][mode]
                base=100*mr['national']['within_share']
                vals=[100*x['within_share'] for x in mr['scales'][str(width)]]
                yy=6-j
                ax.plot([min(vals),max(vals)],[yy,yy],color=colors[j],lw=3,alpha=.65)
                ax.scatter(vals,[yy]*4,color=colors[j],s=18,zorder=3)
                ax.scatter([base],[yy],marker='|',color='black',s=140,zorder=4)
            ax.set_title(f"{mode.replace('_',' ')} · {width} km blocks")
            ax.set_yticks(range(7),[v['layer'] for v in reversed(all_results)])
            ax.grid(axis='x',alpha=.2)
            ax.set_xlabel('Within-category share (%)')
    fig.suptitle('National reference (black tick) and four geographic subsets (dots)',fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT/'geographic_stability.png',dpi=180)
    fig.savefig(OUT/'geographic_stability.pdf')
    plt.close(fig)
    output_files=[OUT/x for x in ('summary.md','summary.csv','subset_results.json','geographic_stability.png','geographic_stability.pdf')]
    output_size=sum(p.stat().st_size for p in output_files)
    assert output_size<=protocol['resource_caps']['output_bytes']
    elapsed=time.monotonic()-t0
    usage=resource.getrusage(resource.RUSAGE_SELF)
    # np.load's mapped feature values may be served by cache. This ledger is a
    # conservative logical-read estimate, not measured physical disk I/O.
    logical_read += (FIELDS/'count.npy').stat().st_size+(FIELDS/'sums.npy').stat().st_size+(FIELDS/'lattice.npz').stat().st_size
    logical_read += 7*(640352+1024) + STL.stat().st_size+NATIONAL.stat().st_size+PRODUCER.stat().st_size
    assert logical_read<=protocol['resource_caps']['input_logical_read_bytes'],logical_read
    assert elapsed<=protocol['resource_caps']['wall_seconds'],elapsed
    assert usage.ru_maxrss*1024<=protocol['resource_caps']['rss_bytes'],usage.ru_maxrss
    receipt={'schema':'manual_task1_geographic_stability_receipt_v1','status':'author_checks_passed',
             'launch_history':[{'attempt':1,'result':'SyntaxError before any numerical input read or output','line':176,
                                'cost':'startup wall about 1 second; exact CPU/RSS unavailable; shared-gate wait about 90 seconds'},
                               {'attempt':2,'result':'corrected launch','authority_file':str(OUT/'startup_repair.json')}],
             'one_launch_allowance_deviation':True,
             'protocol':str(protocol_path),'input_sha256':hashes,'input_file_sizes':size,
             'output_sha256':{str(p):sha256(p) for p in output_files},'output_bytes':output_size,
             'wall_seconds':elapsed,'cpu_user_seconds':usage.ru_utime,'cpu_system_seconds':usage.ru_stime,
             'peak_rss_bytes':usage.ru_maxrss*1024,'logical_read_estimate_bytes':logical_read,
             'physical_read_bytes':'unavailable','cpu_threads':1,'gpu':False,
             'baseline_max_abs_difference':max(mr['baseline_abs_difference'] for v in all_results for mr in v['weights'].values()),
             'identity_max_relative_error':max(s['identity_rel_error'] for v in all_results for mr in v['weights'].values() for ss in mr['scales'].values() for s in ss)}
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'ok','wall_seconds':elapsed,'max_rss_bytes':usage.ru_maxrss*1024,'logical_read_estimate_bytes':logical_read,'output_bytes':output_size}))

if __name__=='__main__':main()
