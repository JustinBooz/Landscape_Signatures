#!/usr/bin/env python3
"""Give national and city Ward regions a fixed, profile-derived colour frame.

Only map presentation is altered. The fitted fields, hierarchy, diagnostics,
and original source layers remain intact and reproducible.
"""
from pathlib import Path
import argparse, json
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
CITY=BASE/'spatial_regions_city_core_v2_20260928'
PUBLIC=CITY/'atlas_public_50m'
NATIONAL=BASE/'spatial_regions_r1024'
SUPPORT=(10,20,30,50,100,300,1000)
K=(5,10,20,50,100,200,500)
SIDE=580

def fit_frame():
    out=PUBLIC/'profile_colour_frame.npz'
    if out.exists():
        z=np.load(out);mean=z['mean'];basis=z['basis'];scale=float(z['scale']);lam=z['lambda_first256']
        method=json.loads((PUBLIC/'profile_colour_method.json').read_text())
        if method.get('palette_revision',1)<2:
            scale*=1.4
            np.savez(out,mean=mean,basis=basis,scale=scale,lambda_first256=lam)
            method['palette_revision']=2
            method['color']='Three fixed PCA coordinates mapped by an orthogonal rotation to Oklab chroma, chroma, lightness; 1.4× the original fixed scale for clearer contrast; out-of-gamut chroma compressed toward neutral.'
            (PUBLIC/'profile_colour_method.json').write_text(json.dumps(method,indent=2)+'\n')
        return mean,basis,scale,method
    with np.load(BASE/'direction_atlas_r1024/cell_means.npz') as z:
        x=np.asarray(z['cell_means'][:256].T,np.float64)
    with np.load(NATIONAL/'fields/lattice.npz',allow_pickle=True) as z:
        lam=np.asarray(z['eigenvalues'][:256],np.float64)
    assert x.shape==(40570,256) and np.isfinite(x).all() and np.all(lam>0)
    x*=np.sqrt(lam)
    pca=PCA(n_components=3,svd_solver='randomized',random_state=20260929,n_oversamples=20,iterated_power=6).fit(x)
    projection=pca.transform(x)
    scale=.168/float(np.quantile(np.max(np.abs(projection),axis=1),.99))
    rng=np.random.default_rng(20260929);a=rng.integers(len(x),size=12000);b=rng.integers(len(x),size=12000)
    d=np.linalg.norm(x[a]-x[b],axis=1);dp=np.linalg.norm(projection[a]-projection[b],axis=1)
    rho=float(spearmanr(d,dp).statistic)
    method=dict(status='visualization only',source='40,570 measured place profiles, first 256 region directions',
        metric='Euclidean distance after multiplying each direction by square root of its regionalization eigenvalue',
        fit='Single national PCA, frozen across all cities, support levels and hierarchy cuts',
        color='Three PCA coordinates mapped by an orthogonal rotation to Oklab chroma, chroma, lightness; fixed .99 quantile scale; individual out-of-gamut chroma compressed toward neutral',palette_revision=2,
        explained_weighted_profile_variance=float(pca.explained_variance_ratio_.sum()),
        profile_to_three_coordinate_distance_spearman=rho,
        fidelity_pairs=len(d),
        caveat='Different region profiles can have similar colours; exact boundaries and the saved Ward tree remain authoritative.')
    PUBLIC.mkdir(parents=True,exist_ok=True)
    np.savez(out,mean=pca.mean_,basis=pca.components_,scale=scale,lambda_first256=lam)
    (PUBLIC/'profile_colour_method.json').write_text(json.dumps(method,indent=2)+'\n')
    return pca.mean_,pca.components_,scale,method

def colour(profiles,mean,basis,scale):
    p=(profiles-mean)@basis.T*scale
    return colour_coordinates(p)

def colour_coordinates(p):
    p=np.asarray(p,np.float64)
    def linear(v):
        # Rotation preserves distances in the displayed three-dimensional
        # profile projection, while assigning the strongest variations to hue.
        L=.69+v[:,2];a=v[:,0];b=v[:,1]
        l=(L+.3963377774*a+.2158037573*b)**3
        m=(L-.1055613458*a-.0638541728*b)**3
        s=(L-.0894841775*a-1.291485548*b)**3
        return np.column_stack((4.0767416621*l-3.3077115913*m+.2309699292*s,
            -1.2684380046*l+2.6097574011*m-.3413193965*s,
            -.0041960863*l-.7034186147*m+1.707614701*s))
    raw=linear(p);bad=np.any((raw<0)|(raw>1),axis=1)
    if bad.any():
        lo=np.zeros(bad.sum());hi=np.ones(bad.sum());pp=p[bad]
        for _ in range(16):
            mid=(lo+hi)/2;c=linear(pp*mid[:,None]);ok=np.all((c>=0)&(c<=1),axis=1)
            lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
        # Keep the neutral lightness intact while reducing only chroma.
        neutral=pp.copy();neutral[:,:2]=0
        raw[bad]=linear(neutral+(pp-neutral)*lo[:,None])
    srgb=np.where(raw<=.0031308,12.92*raw,1.055*np.maximum(raw,0)**(1/2.4)-.055)
    return np.round(np.clip(srgb,0,1)*255).astype(np.uint8)

def region_grid(labels,cells,H,W):
    grid=np.full(H*W,-1,np.int32);grid[cells]=labels;return grid.reshape(H,W)

def paint(grid,rgb):
    H,W=grid.shape;out=np.empty((H,W,3),np.uint8);out[:]=[46,52,56]
    good=grid>=0;out[good]=rgb[grid[good]]
    return np.flipud(out)

def city_pages(mean,basis,scale):
    status=json.loads((PUBLIC/'publication_status.json').read_text())
    ready=[x for x in status['cities'] if x['ready']]
    source= CITY/'production/50m'
    modified=0
    for pos,item in enumerate(ready,1):
        slug=Path(item['url']).parent.name
        viewport=json.loads((PUBLIC/'cities'/slug/'viewport_results.json').read_text())
        fit=viewport[0]['original_window'].split('/')[0]
        parent=source/fit;field=parent/'window_00'
        with np.load(parent/'lattice_national.npz',allow_pickle=True) as z:
            mu=np.asarray(z['corpus_mu'],np.float64);sd=np.asarray(z['corpus_sd'],np.float64);lam=np.asarray(z['eigenvalues'],np.float64)
        with np.load(field/'lattice.npz',allow_pickle=True) as z:
            H=int(z['H']);W=int(z['W'])
        assert (H,W)==(SIDE,SIDE) and len(mu)==256
        sprite=Image.new('RGB',(SIDE*len(K),SIDE*len(SUPPORT)))
        for sy,support in enumerate(SUPPORT):
            with np.load(field/f'n{support:05d}_labels.npz') as z:
                cells=z['cells'];cuts=z['K'];labels=z['labels']
                for kx,k in enumerate(K):
                    ix=np.flatnonzero(cuts==k);assert len(ix)==1
                    zz=np.load(field/f'n{support:05d}_K{k:03d}_z.npy')
                    assert zz.shape==(k,256) and np.isfinite(zz).all()
                    profiles=(mu+zz*sd)*np.sqrt(lam)
                    rgb=colour(profiles,mean,basis,scale)
                    grid=region_grid(labels[ix[0]],cells,H,W)
                    tile=Image.fromarray(paint(grid,rgb),'RGB')
                    sprite.paste(tile,(kx*SIDE,sy*SIDE))
        target=PUBLIC/'cities'/slug/'sprites/regions.png'
        sprite.save(target,compress_level=1);sprite.close()
        assert target.stat().st_size<25*1024*1024,target
        page=PUBLIC/'cities'/slug/'index.html'
        html=page.read_text().replace('Region colours retain their assignment across all three views.',
            'Region colours are derived from the measured visual profile in one fixed national colour frame. They remain identical across the nested 15, 10 and 5 km views; a shift across image-support levels or hierarchy cuts reflects a changed region profile, not a changed label number. <a href="../../profile_colour_method.json">Colour method and fidelity</a>.')
        html=html.replace('Categorical labels, same colours across widths','Profile colours, same frame across widths and cuts')
        html=html.replace('Images per estimate <select id="support">','Minimum images for each local estimate <select id="support">')
        html=html.replace('The lattice spacing is 50 m; effective resolution follows observed support.', 'The lattice spacing is always 50 m. Raising the minimum image count makes the local averaging window wider where needed, so the effective detail becomes coarser.')
        page.write_text(html)
        modified+=1
        if pos%5==0:print(f'profile-colour city {pos}/{len(ready)}',flush=True)
    return modified

def national_maps(mean,basis,scale):
    out=NATIONAL/'profile_colours';maps=out/'maps';maps.mkdir(parents=True,exist_ok=True)
    with np.load(NATIONAL/'fields/lattice.npz',allow_pickle=True) as z:
        H=int(z['H']);W=int(z['W']);mu=z['corpus_mu'];sd=z['corpus_sd'];lam=z['eigenvalues']
    assert len(mu)==1024
    hlevels=(1,2,3,5,7,10,15,20,30,50);cuts=(5,10,20,50,100)
    for h in hlevels:
        with np.load(NATIONAL/f'regions/h{h:02d}_labels.npz') as z:
            cells=z['cells'];ks=z['K'];labels=z['labels']
            for k in cuts:
                ix=np.flatnonzero(ks==k);assert len(ix)==1
                zz=np.load(NATIONAL/f'regions/h{h:02d}_K{k:03d}_z.npy')[:,:256]
                assert zz.shape==(k,256) and np.isfinite(zz).all()
                profiles=(mu[:256]+zz*sd[:256])*np.sqrt(lam[:256])
                rgb=colour(profiles,mean,basis,scale)
                grid=region_grid(labels[ix[0]],cells,H,W)
                Image.fromarray(paint(grid,rgb),'RGB').resize((W*4,H*4),Image.Resampling.NEAREST).save(maps/f'h{h:02d}_K{k:03d}.png')
    options_h=''.join(f'<option value="{h}">{h}</option>' for h in hlevels)
    options_k=''.join(f'<option value="{k}">{k}</option>' for k in cuts)
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>National regions · measured profile colours</title><style>body{{background:#101715;color:#e9f0eb;font:15px/1.5 Arial;margin:24px}}a{{color:#9bdfb9}}img{{width:100%;max-width:1500px;image-rendering:pixelated}}select{{background:#26372b;color:#e9f0eb;padding:7px;margin:6px}}</style><a href="../index.html">National regionalization</a> · <a href="../../campaign_findings_20260927/index.html">Research synthesis</a><h1>National regions · visual-profile colours</h1><p>Each region is coloured from its measured visual profile in a fixed national frame. The same frame is used at every support level, hierarchy cut and city. Similar colours suggest similar profiles in the three displayed coordinates; the full 256-direction distance and saved Ward tree remain authoritative. Gray has insufficient support. <a href="../../spatial_regions_city_core_v2_20260928/atlas_public_50m/profile_colour_method.json">Method and fidelity</a>.</p><label>Images per estimate <select id="h">{options_h}</select></label><label>Hierarchy cut K <select id="k">{options_k}</select></label><p id="choice"></p><img id="map" alt="Profile-coloured national regionalization"><script>const h=document.getElementById('h'),k=document.getElementById('k'),im=document.getElementById('map');function draw(){{let name='h'+h.value.padStart(2,'0')+'_K'+k.value.padStart(3,'0');im.src='maps/'+name+'.png';document.getElementById('choice').textContent='Images per estimate '+h.value+' · cut K '+k.value+'; these are display choices, not natural region counts.'}}h.onchange=k.onchange=draw;h.value='10';k.value='20';draw();</script></html>'''
    if not (out/'explorer.js').exists():
        (out/'index.html').write_text(page)
    index=NATIONAL/'index.html'
    html=index.read_text();link='<p><a href="profile_colours/index.html">Explore the fixed visual-profile colour maps across image support and hierarchy cuts →</a></p>'
    if link not in html:
        html=html.replace('</h1>','</h1>'+link,1);index.write_text(html)
    return len(hlevels)*len(cuts)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=('all','city','national'),default='all');args=parser.parse_args()
    mean,basis,scale,method=fit_frame()
    if args.scope in ('all','city'):print('city recoloured',city_pages(mean,basis,scale),flush=True)
    if args.scope in ('all','national'):print('national maps',national_maps(mean,basis,scale),flush=True)
    print(json.dumps(method,indent=2),flush=True)
