#!/usr/bin/env python3
"""LABES 2020 respondent-level landscape-character elements against the visual instrument, at the municipal level only
(v2/external_evidence_registration_20260927.md). Respondents are aggregated per BFS municipality with the national
weight (gewicht1): weighted share of each element, respondent count, effective count and a binomial standard error.
Municipal visual profiles: capture unit = mean of the per-image 256-direction scores of the municipality's images;
area unit = mean of its observed 1-km cell means. Held-out tests use 10-km blocks of municipality centroids (5 folds),
ridge regression, and a spatial baseline (inverse-distance mean of 8 neighbouring training municipalities).
Modes: battery | build | tests | render
"""
import argparse,json,os,sys,time,warnings
from pathlib import Path
import numpy as np,pandas as pd
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import sparse_atom_full_gram as G
import spatial_field_regions as S
OUT=G.OUT/'external_evidence/labes_2020';GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
CSV=ROOT/'geodata/LABES/labes_all_social_indicators_23_24_25_27_29_30_neu16_neu17_neu18_neu20_neu22_neu23/LABES_Rep_2020.csv'
GDB=ROOT/'geodata/LABES/labes_36_zersiedlung/LABES_36_GIS/LABES_36_Zersiedlung_2018.gdb';MUNI_LAYER='Zersiedlung_2018_Gemeinde'
MUNI_KEY=ROOT/'graph_pipeline/outputs_v2_7b/labes/muni_key.parquet'
SCORES=Path('/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925')
R=256;ELEMENTS=[f'f300{i:02d}' for i in range(1,21)];WEIGHT='gewicht1';SEED=20260927;FOLDS=5;BLOCK_KM=10;NBOOT=200
E0,E1,N0,N1=S.E0,S.E1,S.N0,S.N1

def read_survey():
    df=pd.read_csv(CSV,sep=';',encoding='utf-8-sig',low_memory=False,decimal=',')   # German decimal comma in the weights (',99667621')
    keep=['Gemnr','Gemeindename',WEIGHT,'Sprachgebiete']+ELEMENTS+['f30021'];df=df[keep].copy()
    for c in ELEMENTS+['f30021']:df[c]=pd.to_numeric(df[c],errors='coerce')
    df[WEIGHT]=pd.to_numeric(df[WEIGHT],errors='coerce');df['Gemnr']=pd.to_numeric(df['Gemnr'],errors='coerce').astype('Int64')
    assert df[WEIGHT].notna().all() and 0.5<df[WEIGHT].mean()<2,('survey weights not parsed',df[WEIGHT].describe().to_dict())
    return df

def municipal_summary(df):
    """Per municipality: n, weighted n_eff, weighted share per element and binomial SE; respondents without any element answer
    (f30021 = keine Angabe) are kept in n but excluded from the shares."""
    rows=[]
    for g,d in df.groupby('Gemnr'):
        w=d[WEIGHT].fillna(0).to_numpy(float);ans=(d['f30021'].fillna(0)==0).to_numpy()&d[ELEMENTS].notna().all(1).to_numpy();wa=w*ans
        rec=dict(bfs=int(g),name=d.Gemeindename.iloc[0],n=int(len(d)),n_answering=int(ans.sum()),n_eff=float(wa.sum()**2/max((wa**2).sum(),1e-12)) if wa.sum()>0 else 0.)
        for e in ELEMENTS:
            x=d[e].fillna(0).to_numpy(float);p=(wa*x).sum()/wa.sum() if wa.sum()>0 else np.nan;rec[e]=p;rec[e+'_se']=float(np.sqrt(max(p*(1-p),0)/max(rec['n_eff'],1))) if np.isfinite(p) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)

def battery():
    df=pd.DataFrame(dict(Gemnr=[1,1,1,2],Gemeindename=['a','a','a','b'],gewicht1=[1,1,2,1],f30021=[0,0,1,0],**{e:[1,0,1,0] if e=='f30001' else [0,0,0,0] for e in ELEMENTS}))
    m=municipal_summary(df);r=m.set_index('bfs')
    assert r.loc[1,'n']==3 and r.loc[1,'n_answering']==2 and abs(r.loc[1,'f30001']-0.5)<1e-12 and abs(r.loc[1,'n_eff']-2)<1e-12 and r.loc[2,'f30001']==0
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=1,script_sha256=M.sha(__file__)));print('labes battery PASS 1',flush=True)

def build():
    """Municipal survey summaries + municipal visual profiles (capture and area units) + centroids; join report."""
    import geopandas as gpd,pyarrow.parquet as pq
    from rasterio import features
    import rasterio
    t0=time.time();df=read_survey();ms=municipal_summary(df);print('respondents',len(df),'municipalities',len(ms),flush=True)
    muni=gpd.read_file(GDB,layer=MUNI_LAYER)[['bfs_nummer','name','geometry']].to_crs(2056);muni['bfs_nummer']=muni.bfs_nummer.astype(int)
    matched=ms.bfs.isin(muni.bfs_nummer);print('survey municipalities matched to 2018 polygons',int(matched.sum()),'of',len(ms),flush=True)
    # images -> municipality (original row -> bfs via muni_key), compact rows via original_row
    mk=pq.read_table(MUNI_KEY,columns=['global_index','bfs_nummer']).to_pandas();bfs_by_orig=np.full(int(mk.global_index.max())+1,-1,np.int32);bfs_by_orig[mk.global_index.to_numpy()]=mk.bfs_nummer.fillna(-1).astype(int).to_numpy()
    original=np.load(GEO/'original_row.npy');bfs_img=bfs_by_orig[original]
    mean=np.load(SCORES/'mean.npy',mmap_mode='r');N=len(original)
    # capture-unit profile: per-municipality sum of image scores (chunked)
    ub,inv=np.unique(bfs_img,return_inverse=True);sums=np.zeros((len(ub),R));cnt=np.zeros(len(ub))
    for a in range(0,N,1_000_000):
        blk=np.asarray(mean[a:a+1_000_000],np.float32);ok=np.isfinite(blk[:,0]);ii=inv[a:a+1_000_000][ok]
        np.add.at(cnt,ii,1);sums+=np.stack([np.bincount(ii,weights=blk[ok,d],minlength=len(ub)) for d in range(R)],1)
    cap=pd.DataFrame(sums/np.maximum(cnt,1)[:,None],columns=[f'd{d+1}' for d in range(R)]);cap['bfs']=ub;cap['images']=cnt;cap=cap[cap.bfs>=0]
    # area-unit profile: municipality id per 1-km cell centre (rasterize municipalities at 100 m), mean of observed cell means
    H,W=int((N1-N0)*10),int((E1-E0)*10);tr=rasterio.transform.from_origin(E0*1000,N1*1000,100,100)
    r=features.rasterize([(geom,int(b)) for geom,b in zip(muni.geometry,muni.bfs_nummer) if geom is not None],out_shape=(H,W),transform=tr,fill=-1,dtype='int32')[::-1]
    cell_bfs=r[5::10,5::10].ravel();F=G.OUT/'spatial_regions/fields';count=np.load(F/'count.npy');cs=np.load(F/'sums.npy',mmap_mode='r')
    cid=np.flatnonzero(count>=20);cm=np.asarray(cs[cid],np.float64)/count[cid][:,None];cb=cell_bfs[cid];ua,ia=np.unique(cb,return_inverse=True)
    asum=np.zeros((len(ua),R));acnt=np.bincount(ia,minlength=len(ua))
    for d in range(R):asum[:,d]=np.bincount(ia,weights=cm[:,d],minlength=len(ua))
    area=pd.DataFrame(asum/np.maximum(acnt,1)[:,None],columns=[f'd{d+1}' for d in range(R)]);area['bfs']=ua;area['cells']=acnt;area=area[area.bfs>=0]
    cen=muni.copy();cen['x']=cen.geometry.centroid.x;cen['y']=cen.geometry.centroid.y;cen=cen[['bfs_nummer','x','y']].rename(columns={'bfs_nummer':'bfs'})
    out=ms.merge(cen,on='bfs',how='left').merge(cap.add_prefix('cap_').rename(columns={'cap_bfs':'bfs'}),on='bfs',how='left').merge(area.add_prefix('area_').rename(columns={'area_bfs':'bfs'}),on='bfs',how='left')
    out.to_parquet(OUT/'municipal.parquet',index=False)
    lam=np.load(F/'lattice.npz',allow_pickle=True)['eigenvalues'][:R];np.save(OUT/'weights_sqrt_lambda.npy',np.sqrt(np.maximum(lam,0)))
    rep=dict(complete=True,respondents=int(len(df)),municipalities_survey=int(len(ms)),matched_2018_polygons=int(matched.sum()),with_images=int(out.cap_images.fillna(0).gt(0).sum()),with_cells=int(out.area_cells.fillna(0).gt(0).sum()),
             respondents_per_municipality=dict(median=float(ms.n.median()),q75=float(ms.n.quantile(.75)),max=int(ms.n.max()),n_ge3=int((ms.n>=3).sum()),n_ge5=int((ms.n>=5).sum()),n_ge10=int((ms.n>=10).sum())),
             element_share_weighted_overall={e:float((df[e].fillna(0)*df[WEIGHT].fillna(0)).sum()/df[WEIGHT].fillna(0).sum()) for e in ELEMENTS},seconds=time.time()-t0,script_sha256=M.sha(__file__))
    M.save(OUT/'build.json',rep);print('build complete',rep['matched_2018_polygons'],'matched;',rep['with_images'],'with images',f'{time.time()-t0:.0f}s',flush=True)

def tests():
    from sklearn.linear_model import Ridge
    from scipy.spatial import cKDTree
    rng=np.random.default_rng(SEED);m=pd.read_parquet(OUT/'municipal.parquet');wgt=np.load(OUT/'weights_sqrt_lambda.npy')
    m=m[m.x.notna()&m.cap_images.fillna(0).ge(20)].reset_index(drop=True);print('municipalities in tests',len(m),flush=True)
    b10=(np.floor(m.x/(BLOCK_KM*1000)).astype(int)*100000+np.floor(m.y/(BLOCK_KM*1000)).astype(int)).to_numpy();ub=np.unique(b10);perm=rng.permutation(len(ub));fold=np.empty(len(ub),int);fold[perm]=np.arange(len(ub))%FOLDS;fold=fold[np.searchsorted(ub,b10)]
    b5=(np.floor(m.x/5000).astype(int)*100000+np.floor(m.y/5000).astype(int)).to_numpy()
    Vc=m[[f'cap_d{d+1}' for d in range(R)]].to_numpy()*wgt;Va=m[[f'area_d{d+1}' for d in range(R)]].to_numpy()*wgt;Va=np.where(np.isfinite(Va),Va,np.nan);n=m.n.to_numpy(float);xy=np.c_[m.x,m.y]
    def spatial_base(vals,tr,te):
        t=cKDTree(xy[tr]);d,i=t.query(xy[te],k=8);wv=1/np.maximum(d,500.);return (wv*vals[tr][i]).sum(1)/wv.sum(1)
    ALPHAS=(10.,100.,1e3,1e4,1e5)
    def inner_folds(tr):
        """Inner block folds (10-km blocks) inside the training set for the ridge strength."""
        ub_=np.unique(b10[tr]);pr_=np.random.default_rng(SEED+1).permutation(len(ub_));f_=np.empty(len(ub_),int);f_[pr_]=np.arange(len(ub_))%FOLDS;return f_[np.searchsorted(ub_,b10[tr])]
    def fit_predict(Xtr,ytr,wtr,Xte,alpha):
        mu=np.average(Xtr,axis=0,weights=wtr);sd=np.sqrt(np.average((Xtr-mu)**2,axis=0,weights=wtr))+1e-12
        mdl=Ridge(alpha=alpha).fit((Xtr-mu)/sd,ytr,sample_weight=wtr);return mdl.predict((Xte-mu)/sd)
    def choose_alpha(X,yv,tr):
        """Strength with the best inner held-out weighted R² (standardized features; weights = respondent counts)."""
        inf=inner_folds(tr);Xt=X[tr];yt=yv[tr];wt=n[tr];best=(None,-np.inf)
        for alpha in ALPHAS:
            P=np.full(len(yt),np.nan)
            for g in range(FOLDS):
                te_=inf==g;tr_=~te_
                if tr_.sum()<30 or te_.sum()==0:continue
                P[te_]=fit_predict(Xt[tr_],yt[tr_],wt[tr_],Xt[te_],alpha)
            r=wr2(yt,P,wt)
            if r>best[1]:best=(alpha,r)
        return best[0]
    def cv_predict(X,yv):
        """Outer 10-km block folds; features standardized on the training fold; ridge strength chosen by inner block CV
        (computational choice: the raw √λ-weighted scores have a spread near 1e-4, so a fixed strength is meaningless)."""
        P=np.full(len(yv),np.nan);Ps=np.full(len(yv),np.nan);Pb=np.full(len(yv),np.nan);alphas=[]
        for f in range(FOLDS):
            te=fold==f;tr=~te;ok=tr&np.isfinite(yv)&np.isfinite(X).all(1);tt=te&np.isfinite(X).all(1)
            if ok.sum()<30:continue
            alpha=choose_alpha(X,yv,ok);alphas.append(alpha);P[tt]=fit_predict(X[ok],yv[ok],n[ok],X[tt],alpha);sb=spatial_base(yv,ok,te);Ps[te]=sb
            X2=np.c_[X,np.zeros(len(yv))];X2[te,-1]=sb;X2[ok,-1]=spatial_base(yv,ok,ok);Pb[tt]=fit_predict(X2[ok],yv[ok],n[ok],X2[tt],alpha)
        return P,Ps,Pb,alphas
    def wr2(y,p,w):
        ok=np.isfinite(y)&np.isfinite(p)&(w>0);w=w[ok]/w[ok].sum();mu=(w*y[ok]).sum();return float(1-(w*(y[ok]-p[ok])**2).sum()/max((w*(y[ok]-mu)**2).sum(),1e-12))
    results=[]
    for e in ELEMENTS:
        y=m[e].to_numpy(float);rec=dict(element=e,municipalities=int(np.isfinite(y).sum()),mean_share=float(np.nansum(y*n)/np.nansum(n*np.isfinite(y))))
        for unit,X in (('capture',Vc),('area',Va)):
            P,Ps,Pb,alphas=cv_predict(X,y);rec[f'alpha_{unit}']=' '.join(f'{a:g}' for a in alphas)
            for stratum,mask in (('n_ge1',n>=1),('n_ge3',n>=3),('n_ge5',n>=5)):
                w=np.where(mask,n,0.)
                rec[f'r2_visual_{unit}_{stratum}']=wr2(y,P,w);rec[f'r2_spatial_{unit}_{stratum}']=wr2(y,Ps,w);rec[f'r2_both_{unit}_{stratum}']=wr2(y,Pb,w)
            # block-bootstrap interval of the capture-unit visual R² (n >= 3)
            ubb,inv=np.unique(b5,return_inverse=True);vals=[]
            for _ in range(100):
                wb=np.bincount(rng.integers(0,len(ubb),len(ubb)),minlength=len(ubb)).astype(float)[inv];vals.append(wr2(y,P,np.where(n>=3,n,0.)*wb))
            rec[f'r2_visual_{unit}_n_ge3_ci']=[float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))]
        # leading directions: weighted Spearman between the element share and each direction (capture unit)
        from scipy.stats import rankdata
        ok=np.isfinite(y)&(n>=3);ry=rankdata(y[ok]);cors=[]
        for d in range(R):
            rx=rankdata(Vc[ok,d]);cors.append(np.corrcoef(rx,ry)[0,1])
        cors=np.array(cors);top=np.argsort(-np.abs(cors))[:6];rec['top_directions_spearman_n_ge3']=' '.join(f'd{d+1}:{cors[d]:+.2f}' for d in top)
        results.append(rec)
    res=pd.DataFrame(results);res.to_parquet(OUT/'element_tests.parquet',index=False)
    # reverse: element shares (20) -> municipal visual profile (capture), held-out R² vs spatial baseline of the profile itself
    Y=Vc;E=m[ELEMENTS].to_numpy(float);P=np.full_like(Y,np.nan);Ps=np.full_like(Y,np.nan)
    for f in range(FOLDS):
        te=fold==f;tr=~te;ok=tr&np.isfinite(E).all(1);tt=te&np.isfinite(E).all(1)
        P[tt]=fit_predict(E[ok],Y[ok],n[ok],E[tt],10.);t=cKDTree(xy[tr]);d,i=t.query(xy[te],k=8);wv=1/np.maximum(d,500.);Ps[te]=(wv[:,:,None]*Y[tr][i]).sum(1)/wv.sum(1)[:,None]
    def mr2(Y,P,w):
        ok=np.isfinite(P).all(1)&(w>0);w=w[ok]/w[ok].sum();mu=(w[:,None]*Y[ok]).sum(0);return float(1-(w[:,None]*(Y[ok]-P[ok])**2).sum()/max((w[:,None]*(Y[ok]-mu)**2).sum(),1e-12))
    rev={s_:dict(r2_elements=mr2(Y,P,np.where(n>=k,n,0.)),r2_spatial=mr2(Y,Ps,np.where(n>=k,n,0.))) for s_,k in (('n_ge1',1),('n_ge3',3),('n_ge5',5))}
    M.save(OUT/'tests.json',dict(complete=True,municipalities=int(len(m)),strata={k:int((n>=v).sum()) for k,v in (('n_ge1',1),('n_ge3',3),('n_ge5',5))},reverse=rev,
        element_summary=res[['element','municipalities','mean_share','r2_visual_capture_n_ge1','r2_visual_capture_n_ge3','r2_spatial_capture_n_ge3','r2_both_capture_n_ge3','r2_visual_area_n_ge3','r2_visual_capture_n_ge5','alpha_capture','top_directions_spearman_n_ge3']].to_dict('records'),alphas=list(ALPHAS),features='standardized on the training fold; strength by inner 10-km block CV',script_sha256=M.sha(__file__)))
    print(res[['element','municipalities','mean_share','r2_visual_capture_n_ge1','r2_spatial_capture_n_ge1','r2_visual_capture_n_ge3','r2_spatial_capture_n_ge3','r2_both_capture_n_ge3','r2_visual_area_n_ge3','r2_visual_capture_n_ge5','alpha_capture']].round(3).to_string(index=False),flush=True);print('reverse',rev,flush=True)

def item_labels():
    """Verbatim variable labels of f30001–f30021 from the SPSS file's metadata (never hand-typed; 2026-09-27 F40)."""
    f=OUT/'item_labels.json'
    if f.exists():return json.loads(f.read_text())['items']
    import pyreadstat;_,meta=pyreadstat.read_sav(str(CSV).replace('.csv','.sav'),metadataonly=True);lab={v:meta.column_names_to_labels.get(v) for v in ELEMENTS+['f30021']}
    OUT.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(dict(source=str(CSV).replace('.csv','.sav'),read='pyreadstat metadata',items=lab),ensure_ascii=False,indent=1));return lab

def language_screen(df):
    """Weighted share of each element by language region (Sprachgebiete 1 de / 2 fr / 3 it) with ratios to de."""
    w=df[WEIGHT].to_numpy(float);lang=df.Sprachgebiete.map({1:'de',2:'fr',3:'it',4:'rm'});rows=[]
    for e in ELEMENTS:
        x=df[e].fillna(0).to_numpy(float);rec=dict(element=e,overall=round(float(np.average(x,weights=w)),3))
        for l in ('de','fr','it'):m=(lang==l).to_numpy();rec[l]=round(float(np.average(x[m],weights=w[m])),3);rec[f'n_{l}']=int(m.sum())
        rec['ratio_fr_de']=round(rec['fr']/max(rec['de'],1e-9),2);rec['ratio_it_de']=round(rec['it']/max(rec['de'],1e-9),2);rows.append(rec)
    json.dump(rows,open(OUT/'language_region_screen.json','w'),ensure_ascii=False,indent=1);return rows

def render():
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt,geopandas as gpd
    m=pd.read_parquet(OUT/'municipal.parquet');res=pd.read_parquet(OUT/'element_tests.parquet');tj=json.loads((OUT/'tests.json').read_text());b=json.loads((OUT/'build.json').read_text())
    names=item_labels()
    muni=gpd.read_file(GDB,layer=MUNI_LAYER)[['bfs_nummer','geometry']].to_crs(2056);muni['bfs_nummer']=muni.bfs_nummer.astype(int);(OUT/'maps').mkdir(exist_ok=True)
    top=res.sort_values('r2_visual_capture_n_ge3',ascending=False).head(4).element.tolist()
    fig,axs=plt.subplots(1,4,figsize=(26,5.5))
    for ax,e in zip(axs,top):
        g=muni.merge(m[['bfs',e,'n']],left_on='bfs_nummer',right_on='bfs',how='left');g.plot(column=e,ax=ax,cmap='viridis',vmin=0,vmax=1,legend=False,missing_kwds=dict(color='#eee'),linewidth=0);ax.set_title(f'{e} {names.get(e,"")}: weighted share (grey = no respondents)',fontsize=9);ax.set_axis_off()
    fig.tight_layout();fig.savefig(OUT/'maps'/'top_elements.png',dpi=90);plt.close(fig)
    html=['<html><head><meta charset="utf-8"><title>LABES 2020</title><style>body{font-family:sans-serif;background:#111;color:#ddd;max-width:1600px;margin:auto} td,th{padding:3px 8px;font-size:12px;border:1px solid #333} table{border-collapse:collapse}</style></head><body>',
          f"<h1>LABES 2020 respondent-level landscape-character elements, municipal level</h1><p>{b['respondents']:,} respondents in {b['municipalities_survey']} municipalities ({b['matched_2018_polygons']} matched to the 2018 municipality polygons; respondents per municipality median {b['respondents_per_municipality']['median']:.0f}, 75th percentile {b['respondents_per_municipality']['q75']:.0f}, maximum {b['respondents_per_municipality']['max']}; {b['respondents_per_municipality']['n_ge3']} municipalities with ≥ 3 respondents, {b['respondents_per_municipality']['n_ge5']} with ≥ 5). Shares are weighted with the national survey weight; each municipality carries its respondent count and a binomial standard error. These are municipal summaries of perception; nothing here describes fine-scale perception.</p>",
          '<img src="maps/top_elements.png" width="1500">',
          '<h2>Held-out prediction of each element\'s municipal share from the visual profile (5-fold 10-km block CV; ridge on the 256 √λ-weighted directions; R² weighted by respondent counts, municipalities with ≥ 3 respondents; spatial baseline = inverse-distance mean of 8 neighbouring training municipalities)</h2>',
          '<table><tr><th>element</th><th>municipalities</th><th>mean share</th><th>R² visual (capture) [95 %]</th><th>R² spatial</th><th>R² both</th><th>R² visual (area)</th><th>R² visual n ≥ 5</th><th>leading directions (Spearman)</th></tr>']
    for r in res.itertuples():
        ci=r.r2_visual_capture_n_ge3_ci;html.append(f'<tr><td>{r.element} {names.get(r.element,"")}</td><td>{r.municipalities}</td><td>{r.mean_share:.2f}</td><td>{r.r2_visual_capture_n_ge3:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]</td><td>{r.r2_spatial_capture_n_ge3:.3f}</td><td>{r.r2_both_capture_n_ge3:.3f}</td><td>{r.r2_visual_area_n_ge3:.3f}</td><td>{r.r2_visual_capture_n_ge5:.3f}</td><td>{r.top_directions_spearman_n_ge3}</td></tr>')
    rv=tj['reverse'];html.append('</table>'+f"<p>Reverse: the 20 element shares predict the municipal visual profile with held-out R² {rv['n_ge3']['r2_elements']:.3f} (≥ 3 respondents; spatial baseline of the profile {rv['n_ge3']['r2_spatial']:.3f}); {rv['n_ge5']['r2_elements']:.3f} at ≥ 5 respondents.</p>")
    scr=language_screen(read_survey());html.append('<h2>Language-region screen (questionnaire effects)</h2><p>Weighted share of each element by the respondent\'s language region (de n = '+f"{scr[0]['n_de']:,}"+', fr '+str(scr[0]['n_fr'])+', it '+str(scr[0]['n_it'])+'). Ratios far from 1 would suggest translation or administration effects rather than perception. Item labels are the questionnaire\'s own variable labels (item_labels.json).</p><table><tr><th>element</th><th>overall</th><th>de</th><th>fr</th><th>it</th><th>fr / de</th><th>it / de</th></tr>')
    for x in scr:html.append(f'<tr><td>{x["element"]} {names.get(x["element"],"")}</td><td>{x["overall"]:.2f}</td><td>{x["de"]:.2f}</td><td>{x["fr"]:.2f}</td><td>{x["it"]:.2f}</td><td>{x["ratio_fr_de"]:.2f}</td><td>{x["ratio_it_de"]:.2f}</td></tr>')
    html.append('</table></body></html>')
    (OUT/'index.html').write_text('\n'.join(html));M.save(OUT/'render_complete.json',dict(complete=True));print('rendered labes',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','build','tests','render']);a=ap.parse_args()
    dict(battery=battery,build=build,tests=tests,render=render)[a.mode]()
