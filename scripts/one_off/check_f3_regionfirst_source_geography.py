#!/usr/bin/env python3
"""Source-aware geographic repeatability of intact-image F3 axes."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
from summarize_full_corpus_region_evidence import source

BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925'
OUT = BASE / 'source_geography'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
SPEC = ROOT / 'v2/f3_regionfirst_source_geography_20260925.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def battery():
    a = pd.DataFrame(dict(block=[1,1,1,2], source=['a','a','b','b'],
                          score=[1.,3.,4.,8.]))
    g = a.groupby(['block','source']).agg(n=('score','size'),mean=('score','mean'))
    assert g.loc[(1,'a'),'mean'] == 2 and g.loc[(1,'a'),'n'] == 2
    assert g.loc[(1,'b'),'mean'] == 4
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True, checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}),indent=2)+'\n')
    print('F3 source/geography battery PASS 3')


def main():
    b = json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs'] == {str(p):sha(p) for p in (SPEC,Path(__file__))}
    receipt = json.loads((BASE/'iso/complete.json').read_text())
    assert receipt['complete'] and receipt['prepared_sha256'] == sha(BASE/'prepared.json')
    if (OUT/'complete.json').exists():
        done = json.loads((OUT/'complete.json').read_text())
        assert done['complete'] and all(sha(OUT/n)==h for n,h in done['products'].items())
        print('source/geography checkpoint verified');return
    with np.load(BASE/'iso/iso_axes.npz') as z:
        basis=z['basis'][:,:16]
        mean=z['mean']
    assert basis.shape[1]==16
    mask=np.load(BASE/'eligible.npy')
    pos=np.flatnonzero(mask)
    assert len(pos)==627521
    align=pd.read_parquet(BASE/'alignment.parquet',columns=['global_index_7b_v2','image_uid'])
    assert len(align)==len(mask) and align.image_uid.is_unique
    global_rows=align.global_index_7b_v2.to_numpy(np.int64)[pos]
    blocks=np.load(BASE/'blocks.npy',mmap_mode='r')[pos]
    shard=np.load(INDEX/'native_shard.npy',mmap_mode='r')
    inv=json.loads((INDEX/'inventory.json').read_text())
    by_shard={int(x['shard']):source(x['stem']) for x in inv}
    src=np.array([by_shard[int(s)] for s in shard[global_rows]])
    x=np.load(BASE/'iso.npy',mmap_mode='r')
    scores=np.lib.format.open_memmap(OUT/'scores.npy',mode='w+',dtype=np.float32,
                                     shape=(len(pos),16))
    for start in range(0,len(pos),8192):
        end=min(start+8192,len(pos))
        scores[start:end]=(np.asarray(x[pos[start:end]],np.float32)-mean)@basis
        if start//8192%20==0:print('scored',end,'/',len(pos),flush=True)
    scores.flush()
    assert np.isfinite(scores).all()
    df=pd.DataFrame(scores,columns=[f'axis_{i}' for i in range(1,17)])
    df.insert(0,'block_5km',blocks)
    df.insert(1,'source',src)
    grouped=df.groupby(['block_5km','source'],sort=True)
    means=grouped.mean().reset_index()
    means['n']=grouped.size().to_numpy()
    means.to_parquet(OUT/'block_source_means.parquet',index=False)
    support=means[means.n>=5]
    rows=[]
    for sa,sb in itertools.combinations(sorted(np.unique(src)),2):
        aa=support[support.source==sa].set_index('block_5km')
        bb=support[support.source==sb].set_index('block_5km')
        matched=aa.join(bb,how='inner',lsuffix='_a',rsuffix='_b')
        if len(matched)<30:continue
        for axis in range(1,17):
            key=f'axis_{axis}'
            a=matched[key+'_a'].to_numpy(np.float64)
            b=matched[key+'_b'].to_numpy(np.float64)
            pearson=float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else None
            spearman=float(spearmanr(a,b).statistic) if a.std()>0 and b.std()>0 else None
            rows.append(dict(source_a=sa,source_b=sb,axis=axis,
                common_blocks=len(matched),photos_a=int(matched.n_a.sum()),
                photos_b=int(matched.n_b.sum()),pearson=pearson,
                spearman=spearman,
                mean_difference=float(np.mean(a-b)),
                source_a_sd=float(a.std()),source_b_sd=float(b.std())))
    pairs=pd.DataFrame(rows)
    pairs.to_parquet(OUT/'pair_correlations.parquet',index=False)
    source_rows=pd.Series(src).value_counts().rename_axis('source').reset_index(name='rows')
    source_blocks=support.groupby('source').size().rename('supported_blocks').reset_index()
    coverage=source_rows.merge(source_blocks,on='source',how='left').fillna(0)
    coverage.to_parquet(OUT/'source_coverage.parquet',index=False)
    products={name:sha(OUT/name) for name in ('scores.npy','block_source_means.parquet',
              'pair_correlations.parquet','source_coverage.parquet')}
    result=dict(complete=True,photos=len(pos),axes=16,
        source_pairs=int(pairs[['source_a','source_b']].drop_duplicates().shape[0]),
        block_source_rows=len(means),supported_block_source_rows=len(support),
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),BASE/'iso/complete.json',
            BASE/'prepared.json',INDEX/'inventory.json')},products=products,
        scope='Descriptive same-block cross-source score repeatability; not image matching or semantic certification')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('photos','axes','source_pairs',
        'block_source_rows','supported_block_source_rows')},indent=2),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':main}[sys.argv[1]]()
