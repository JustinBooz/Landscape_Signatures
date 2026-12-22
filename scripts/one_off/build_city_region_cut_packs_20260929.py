#!/usr/bin/env python3
"""Compact exact city K-cut atlas, using stored Ward labels and K=500 profiles."""
from pathlib import Path
import gzip,json,re,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import recolour_region_hierarchy_20260929 as C

SUPPORT=(10,20,30,50,100,300,1000)
K_CACHE=(5,10,20,50,100,200,500)

def make_pack(source,out,n,mu,sd,lam,mean,basis,scale):
    with np.load(source/f'n{n:05d}_labels.npz') as z:
        cells=z['cells'];mask=z['K']<=500;ks=z['K'][mask];labels=z['labels'][mask]
    assert np.array_equal(ks[:199],np.arange(2,201)) and ks[-1]==500
    leaf=labels[-1];assert len(np.unique(leaf))==500
    _,first=np.unique(leaf,return_index=True)
    sizes=np.bincount(leaf,minlength=500)
    z500=np.load(source/f'n{n:05d}_K500_z.npy')[:,:256]
    leaf_pc=((mu+z500*sd)*lam-mean)@basis.T
    palettes=[]
    for row,k in zip(labels,ks):
        group=row[first]
        area=np.bincount(group,weights=sizes,minlength=int(k))
        assert np.all(area>0)
        pc=np.column_stack([np.bincount(group,weights=leaf_pc[:,d]*sizes,minlength=int(k))/area for d in range(3)])
        palettes.append(C.colour_coordinates(pc*scale).reshape(-1).tolist())
    # The saved profiles at the seven diagnostic cuts provide an independent
    # check on the nesting-based weighted reconstruction.
    for k in K_CACHE:
        idx=np.flatnonzero(ks==k)[0]
        row=labels[idx];group=row[first];area=np.bincount(group,weights=sizes,minlength=k)
        pc=np.column_stack([np.bincount(group,weights=leaf_pc[:,d]*sizes,minlength=k)/area for d in range(3)])
        z=np.load(source/f'n{n:05d}_K{k:03d}_z.npy')[:,:256]
        reference=((mu+z*sd)*lam-mean)@basis.T
        if np.max(np.abs(pc-reference))>2e-5:raise AssertionError((source,n,k,np.max(np.abs(pc-reference))))
    cutdir=out/'cuts';cutdir.mkdir(exist_ok=True)
    raw=np.asarray([len(cells)],dtype='<u4').tobytes()+np.asarray(cells,dtype='<u4').tobytes()+np.asarray(labels,dtype='<u2').tobytes()
    with gzip.open(cutdir/f'n{n:05d}.bin.gz','wb',compresslevel=6) as f:f.write(raw)
    (cutdir/f'n{n:05d}.json').write_text(json.dumps(dict(K=ks.tolist(),palette=palettes),separators=(',',':')))
    assert (cutdir/f'n{n:05d}.bin.gz').stat().st_size<25*1024*1024
    return len(ks)

def upgrade_page(page,k_values):
    html=page.read_text()
    html=re.sub(r'<label>Hierarchy cut K <select id="k">.*?</select></label>',
        '<label>Hierarchy cut K <select id="k" style="display:none"><option>5</option><option>10</option><option>20</option><option>50</option><option>100</option><option>200</option><option>500</option></select><input id="k-slider" type="range" min="0" max="'+str(len(k_values)-1)+'" step="1" value="3"><output id="k-display">K 5</output></label>',html,count=1,flags=re.S)
    html=html.replace('img.onload=()=>{if(ticket!==generation)return;let c=',
        'img.onload=()=>{if(ticket!==generation)return;if(i===0 && window.exactCityK && window.exactCityK!==+k)return;let c=')
    html=html.replace('</body></html>','<script src="cuts/exact.js"></script></body></html>')
    html=html.replace('Gray marks unsupported cells. Smaller squares may contain fewer than K labels.',
        'Gray marks unsupported cells. Smaller squares may contain fewer than K labels. The region map uses every saved K cut; the other diagnostic panels and their summary statistics are available only at the seven marked cuts.')
    html=html.replace('.overlay-control{display:flex;', '#k-slider{width:210px;accent-color:#84cfc0}#k-display{margin-left:7px}.overlay-control{display:flex;')
    page.write_text(html)

def run():
    frame=np.load(C.PUBLIC/'profile_colour_frame.npz')
    mean,basis,scale=frame['mean'],frame['basis'],float(frame['scale'])
    status=json.loads((C.PUBLIC/'publication_status.json').read_text())
    ready=[x for x in status['cities'] if x['ready']]
    script=(ROOT/'scripts/one_off/city_region_exact_cuts_20260929.js').read_text()
    for pos,item in enumerate(ready,1):
        slug=Path(item['url']).parent.name
        out=C.PUBLIC/'cities'/slug
        viewport=json.loads((out/'viewport_results.json').read_text())
        fit=viewport[0]['original_window'].split('/')[0]
        source=C.CITY/'production/50m'/fit/'window_00'
        with np.load(source.parent/'lattice_national.npz') as z:
            mu=z['corpus_mu'][:256];sd=z['corpus_sd'][:256];lam=np.sqrt(z['eigenvalues'][:256])
        all_k=None
        for n in SUPPORT:
            count=make_pack(source,out,n,mu,sd,lam,mean,basis,scale)
            if all_k is None:
                with np.load(source/f'n{n:05d}_labels.npz') as z:all_k=z['K'][z['K']<=500].tolist()
            assert count==len(all_k)
        (out/'cuts/exact.js').write_text(script)
        (out/'cuts/cuts.json').write_text(json.dumps(dict(K=all_k,grid_m=50,status='stored Ward cuts; region colours from measured profiles'),separators=(',',':')))
        upgrade_page(out/'index.html',all_k)
        if pos%5==0:print('exact city cuts',pos,'/',len(ready),flush=True)
    print('city pages',len(ready),'support levels',len(SUPPORT),'K cuts',len(all_k),flush=True)

if __name__=='__main__':run()
