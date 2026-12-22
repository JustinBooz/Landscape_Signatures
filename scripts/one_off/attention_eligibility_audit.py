#!/usr/bin/env python3
"""Attention scene-graph campaign, stage 1: measured image eligibility (Goal 8, DECISIONS 2026-09-27 23:21).
Audits the frozen exterior mask v1 over every corpus row (E exterior, C confound, U uncertain, invalid), sweeps every
integer U cutoff crossed with retained-E thresholds, and measures geographic coverage on the registered adaptive places,
on 1-km / 5-km / 25-km cells of an explicit Swiss domain, across STL landscape types, with independent captures (source ×
capture month × camera) and source diversity; measures the support needed for repeatable place-level scene descriptions
by independent-capture split halves of the per-image 256-direction scores (a proxy from the same measured atoms, stated
as such); renders maps and coverage-versus-cutoff curves. Nothing here selects images for discovery; it measures.
Modes: battery | rows | sweep | support | maps | report
"""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
MASK=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925';META=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
PART=ROOT/'v2/partition';OUT=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/eligibility_20260927'
EE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence';DA=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/direction_atlas_r1024'
SCORES=Path('/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925');R=256
E0,E1,N0,N1=2483,2834,1072,1300;W1=E1-E0;H1=N1-N0   # 1-km analysis lattice (EPSG:2056, km), as in the release
E_THRESH=[8,16,24,32,48,64];K_SUPPORT=[0,2,3,4,5,6,8,12,64];LAKE='39';SEED=20260927
def receipt(stage):return OUT/f'{stage}_complete.json'
def done(stage):return receipt(stage).exists() and json.loads(receipt(stage).read_text()).get('complete')

def unpack_count(bits):
    """Number of set bits among the 64 cells per row (little-endian bit j = cell j)."""
    return np.unpackbits(np.asarray(bits,dtype='<u8').view(np.uint8).reshape(-1,8),axis=1,bitorder='little').sum(1).astype(np.uint8)

# ------------------------------------------------------------------------------------------------------ rows
def rows():
    """Per original row: E/C/U/invalid counts, place, source, capture, camera, STL type, lattice cells, domain flags, compact index."""
    if done('rows'):print('rows done');return
    import pyarrow.parquet as pq,glob
    t0=time.time();OUT.mkdir(parents=True,exist_ok=True)
    E=np.load(MASK/'retained_regions.npy').astype(np.uint8);U=unpack_count(np.load(MASK/'uncertain_bits.npy'));C=unpack_count(np.load(MASK/'confound_bits.npy'));I=unpack_count(np.load(MASK/'invalid_bits.npy'))
    n=len(E);assert (E.astype(int)+U+C+I==64).all(),'cell classes do not partition the 64 cells';print('mask classes read',n,f'{time.time()-t0:.0f}s',flush=True)
    fs=sorted(glob.glob(str(META/'*.parquet')));cols=['global_index','source','capture_date','camera_make','camera_model','lv95_easting','lv95_northing','stl_type']
    parts=[pq.read_table(f,columns=cols).to_pandas() for f in fs];m=pd.concat(parts,ignore_index=True);assert (m.global_index.to_numpy()==np.arange(n)).all(),'metadata rows are not the native order'
    src_codes,src_names=pd.factorize(m.source.fillna('unknown'));cap_key=m.source.fillna('unknown')+'|'+m.capture_date.fillna('?').astype(str)+'|'+m.camera_make.fillna('?').astype(str)+'|'+m.camera_model.fillna('?').astype(str)
    cap_codes,cap_names=pd.factorize(cap_key);stl_codes,stl_names=pd.factorize(m.stl_type.fillna(-1).astype(int).astype(str))
    x=m.lv95_easting.to_numpy(np.float64);y=m.lv95_northing.to_numpy(np.float64);ix=np.floor(x/1000-E0).astype(np.int64);iy=np.floor(y/1000-N0).astype(np.int64);ok=(ix>=0)&(ix<W1)&(iy>=0)&(iy<H1)
    cell1=np.where(ok,iy*W1+ix,-1).astype(np.int32);cell5=np.where(ok,(iy//5)*(W1//5+1)+ix//5,-1).astype(np.int32);cell25=np.where(ok,(iy//25)*(W1//25+1)+ix//25,-1).astype(np.int32)
    fc=np.load(PART/'frame_cell.npy');cells=pd.read_parquet(PART/'cells.parquet');cid=cells.cell_id.to_numpy();order=np.argsort(cid);pos=np.searchsorted(cid[order],fc);okp=(pos<len(cid))&(cid[order][np.minimum(pos,len(cid)-1)]==fc);place=np.where(okp,order[np.minimum(pos,len(cid)-1)],-1).astype(np.int32)
    # Swiss domain: 1-km cells covered by the STL typology (coverage bit) and their land share (1 - lake-type share)
    mb=np.load(EE/'stl_types/membership.npz',allow_pickle=True);cats=list(mb['categories']);cov=((mb['cell_bits']>>np.uint64(63))&np.uint64(1)).astype(bool);lake=mb['cell_share'][:,cats.index(LAKE)] if LAKE in cats else np.zeros(len(cov))
    land=cov&(lake<0.5);in_domain=np.where(cell1>=0,cov[np.maximum(cell1,0)],False)   # domain = STL-covered cells (lakes included); land cells carry the area shares
    elig=np.load(MASK/'eligible.npy');compact=np.full(n,-1,np.int32);compact[elig]=np.arange(int(elig.sum()),dtype=np.int32)
    np.savez(OUT/'rows.npz',E=E,U=U,C=C,I=I,place=place,source=src_codes.astype(np.int16),capture=cap_codes.astype(np.int32),stl=stl_codes.astype(np.int16),cell1=cell1,cell5=cell5,cell25=cell25,in_domain=in_domain,compact=compact,
             source_names=np.array(list(src_names),dtype=object),stl_names=np.array(list(stl_names),dtype=object),n_captures=len(cap_names),domain_land_cells=int(land.sum()),domain_cov_cells=int(cov.sum()))
    np.save(OUT/'domain_land_1km.npy',land)
    M.save(receipt('rows'),dict(complete=True,rows=int(n),eligible_E8=int(elig.sum()),places=int(len(cells)),rows_with_place=int((place>=0).sum()),captures=int(len(cap_names)),sources=list(src_names),stl_types=int(len(stl_names)),
        domain=dict(definition='1-km cells (EPSG:2056 lattice E 2483–2834 km, N 1072–1300 km) covered by the STL typology polygons (lakes included); land cells = covered cells with lake-type share < 0.5 carry the area shares',rows_outside_domain=int((~in_domain).sum()),land_cells=int(land.sum()),covered_cells=int(cov.sum()),rows_in_domain=int(in_domain.sum())),
        class_totals=dict(E=int(E.sum()),U=int(U.sum()),C=int(C.sum()),invalid=int(I.sum())),U_hist=np.bincount(U,minlength=65).tolist(),E_hist=np.bincount(E,minlength=65).tolist(),seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('rows written',n,'in domain',int(in_domain.sum()),'captures',len(cap_names),f'{time.time()-t0:.0f}s',flush=True)

# ------------------------------------------------------------------------------------------------------ sweep
def group_counts_by_U(gid,U,ngroups):
    """counts[g, k] = rows of group g with U <= k (k = 0..64)."""
    h=np.zeros((ngroups,65),np.int64);np.add.at(h,(gid,U),1);return np.cumsum(h,1)

def group_minU(keys,U):
    """min U per distinct key (keys int64 array) -> (unique keys, minU)."""
    order=np.lexsort((U,keys));k=keys[order];u=U[order];first=np.r_[True,k[1:]!=k[:-1]];return k[first],u[first]

def sweep():
    """Every integer U cutoff × retained-E threshold: images, places, captures, sources, land cells at three scales, STL types."""
    if done('sweep'):print('sweep done');return
    t0=time.time();z=np.load(OUT/'rows.npz',allow_pickle=True);E=z['E'];U=z['U'].astype(np.int64);place=z['place'].astype(np.int64);src=z['source'].astype(np.int64);cap=z['capture'].astype(np.int64);stl=z['stl'].astype(np.int64)
    cell1=z['cell1'].astype(np.int64);cell5=z['cell5'].astype(np.int64);cell25=z['cell25'].astype(np.int64);dom=z['in_domain'];land=np.load(OUT/'domain_land_1km.npy');nland=int(land.sum());nplace=int(place.max())+1;nstl=int(stl.max())+1
    land5=np.zeros(((H1//5+1)*(W1//5+1)),bool);land25=np.zeros(((H1//25+1)*(W1//25+1)),bool)
    ii=np.flatnonzero(land);iy,ix=np.divmod(ii,W1);land5[(iy//5)*(W1//5+1)+ix//5]=True;land25[(iy//25)*(W1//25+1)+ix//25]=True
    stl_names=list(z['stl_names']);rows_out=[];type_rows=[]
    for eth in E_THRESH:
        base=(E>=eth)&dom&(place>=0);print('E >=',eth,'rows',int(base.sum()),flush=True)
        allb=(E>=eth)&(place>=0);cp_all=group_counts_by_U(place[allb],U[allb],nplace);n_all=np.cumsum(np.bincount(U[allb],minlength=65))
        Ub=U[base];pl=place[base];c1=cell1[base];c5=cell5[base];c25=cell25[base];sb=src[base];cb=cap[base];tb=stl[base]
        cp=group_counts_by_U(pl,Ub,nplace)                      # place × k
        # captures and sources per place at each k via min-U per (place, capture) / (place, source)
        kc,uc=group_minU(pl*np.int64(10**8)+cb,Ub);pc=kc//10**8;ks,us=group_minU(pl*64+sb,Ub);ps=ks//64
        capt=np.zeros((nplace,65),np.int64);np.add.at(capt,(pc,uc),1);capt=np.cumsum(capt,1);srcs=np.zeros((nplace,65),np.int64);np.add.at(srcs,(ps,us),1);srcs=np.cumsum(srcs,1)
        # land cells at three scales: min U per cell, and images per 1-km cell
        k1,u1=group_minU(c1,Ub);k5,u5=group_minU(c5,Ub);k25,u25=group_minU(c25,Ub);c1cnt=group_counts_by_U(c1,Ub,H1*W1)
        kt,ut=group_minU(tb*np.int64(10**7)+c1,Ub);tt=kt//10**7;tc=kt%10**7   # STL type × 1-km cell
        # land cells per STL type (all domain land cells with that type as the row's type: approximate by rows' cells)
        type_cells=pd.Series(c1).groupby(tb).nunique().to_dict()
        for k in range(65):
            img=int((Ub<=k).sum());rep=cp[:,k]>=1;ten=cp[:,k]>=10
            captk=capt[:,k];srck=srcs[:,k]
            r=dict(E_min=eth,U_max=k,images=img,images_share_of_E8=None,images_all_rows=int(n_all[k]),places_represented_all_rows=int((cp_all[:,k]>=1).sum()),places_ge10_all_rows=int((cp_all[:,k]>=10).sum()),places_represented=int(rep.sum()),places_ge10=int(ten.sum()),places_ge60_captures=int((captk>=60).sum()),places_ge100_images=int((cp[:,k]>=100).sum()),land1km_ge100_images=int((c1cnt[:,k]>=100).sum()),places_ge2_captures=int((captk>=2).sum()),places_ge5_captures=int((captk>=5).sum()),places_ge10_captures=int((captk>=10).sum()),
                   captures_per_place_median=float(np.median(captk[rep])) if rep.any() else 0.,sources_per_place_median=float(np.median(srck[rep])) if rep.any() else 0.,places_ge2_sources=int((srck>=2).sum()),
                   land1km_occupied=int((u1<=k).sum()),land1km_share=float((u1<=k).sum()/nland),land1km_ge10=int((c1cnt[:,k]>=10).sum()),land1km_ge10_share=float((c1cnt[:,k]>=10).sum()/nland),
                   land5km_share=float((u5<=k).sum()/land5.sum()),land25km_share=float((u25<=k).sum()/land25.sum()))
            # STL type coverage: share of each type's 1-km cells occupied; min and median over types with >= 20 cells
            occ=np.bincount(tt[ut<=k],minlength=nstl);tot=np.array([type_cells.get(t,0) for t in range(nstl)]);sh=np.where(tot>0,occ/np.maximum(tot,1),np.nan);big=tot>=20
            r['stl_type_cover_min']=float(np.nanmin(sh[big])) if big.any() else None;r['stl_type_cover_median']=float(np.nanmedian(sh[big])) if big.any() else None;r['stl_types_below_half']=int((sh[big]<0.5).sum())
            rows_out.append(r)
            if k in (0,2,3,4,5,6,8,12,64):
                for t in range(nstl):
                    if tot[t]>=20:type_rows.append(dict(E_min=eth,U_max=k,stl_type=stl_names[t],cells=int(tot[t]),occupied=int(occ[t]),share=float(occ[t]/tot[t])))
        if eth==8:np.save(OUT/'place_counts_E8.npy',cp.astype(np.int32));np.save(OUT/'place_captures_E8.npy',capt.astype(np.int32));np.save(OUT/'place_sources_E8.npy',srcs.astype(np.int16));np.save(OUT/'cell1_counts_E8.npy',c1cnt.astype(np.int32));np.save(OUT/'cell1_minU_E8.npy',np.c_[k1,u1])
    df=pd.DataFrame(rows_out);e8=int(((E>=8)&dom&(place>=0)).sum());df['images_share_of_E8']=df.images/e8;df.to_parquet(OUT/'sweep.parquet',index=False);pd.DataFrame(type_rows).to_parquet(OUT/'sweep_by_stl_type.parquet',index=False)
    M.save(receipt('sweep'),dict(complete=True,rows=int(len(df)),E_thresholds=E_THRESH,domain_land_cells=nland,places=nplace,seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('sweep written',len(df),f'{time.time()-t0:.0f}s',flush=True)

# ------------------------------------------------------------------------------------------------------ support
def support():
    """Repeatability of the place-level description (mean z-scored 256-direction vector) across independent-capture split halves,
    by cutoff and by captures per half: the measured support requirement. Proxy: direction scores of the same atoms, not scene graphs."""
    if done('support'):print('support done');return
    import scipy.sparse as sp
    t0=time.time();z=np.load(OUT/'rows.npz',allow_pickle=True);E=z['E'];U=z['U'].astype(np.int64);place=z['place'].astype(np.int64);cap=z['capture'].astype(np.int64);dom=z['in_domain'];compact=z['compact']
    base=(E>=8)&dom&(place>=0)&(compact>=0);nplace=int(place.max())+1;rng=np.random.default_rng(SEED)
    # independent-capture halves: a deterministic hash of the capture id (captures, not images, are split)
    ncap=int(z['n_captures']);half_of_cap=(rng.permutation(ncap)%2).astype(np.int8);half=half_of_cap[cap]
    kb=np.searchsorted(np.array(K_SUPPORT),U)                              # bin index of the first cutoff >= U
    kb=np.where(U<=max(K_SUPPORT),kb,len(K_SUPPORT)).astype(np.int64)
    dirs=pd.read_parquet(DA/'directions.parquet').set_index('direction');mu=dirs.loc[1:R,'mean'].to_numpy(np.float32);sd=dirs.loc[1:R,'std'].to_numpy(np.float32)+1e-9;wl=np.sqrt(np.maximum(dirs.loc[1:R,'eigenvalue'].to_numpy(np.float32),0));wl=wl/wl.max()
    nb=len(K_SUPPORT);G=nplace*2*(nb+1);sums=np.zeros((G,R),np.float64);cnt=np.zeros(G,np.int64)
    gid=np.where(base,(place*2+half)*(nb+1)+kb,-1);mean=np.load(SCORES/'mean.npy',mmap_mode='r')
    sel=np.flatnonzero(base);ci=compact[sel];g=gid[sel];order=np.argsort(ci);ci=ci[order];g=g[order];CH=2_000_000
    for a in range(0,len(ci),CH):
        idx=ci[a:a+CH];X=(np.asarray(mean[idx[0]:idx[-1]+1,:R],np.float32)[idx-idx[0]]-mu)/sd;gg=g[a:a+CH]
        ind=sp.csr_matrix((np.ones(len(gg)),(gg,np.arange(len(gg)))),shape=(G,len(gg)));sums+=ind@X.astype(np.float64);cnt+=np.bincount(gg,minlength=G)
        print('support pass',a,'/',len(ci),f'{time.time()-t0:.0f}s',flush=True)
    sums=sums.reshape(nplace,2,nb+1,R);cnt=cnt.reshape(nplace,2,nb+1)
    # captures per (place, half, bin) via min-U per (place, capture)
    kk,uu=group_minU(place[base]*np.int64(10**8)+cap[base],U[base]);pc=kk//10**8;hc=half_of_cap[kk%10**8];ub=np.searchsorted(np.array(K_SUPPORT),uu);ub=np.where(uu<=max(K_SUPPORT),ub,nb)
    capc=np.zeros((nplace,2,nb+1),np.int64);np.add.at(capc,(pc,hc,ub),1)
    rows_=[]
    for j,k in enumerate(K_SUPPORT):
        S=sums[:,:,:j+1,:].sum(2);N=cnt[:,:,:j+1].sum(2);Cc=capc[:,:,:j+1].sum(2);ok=(N[:,0]>0)&(N[:,1]>0)
        A=S[:,0]/np.maximum(N[:,0],1)[:,None];B=S[:,1]/np.maximum(N[:,1],1)[:,None];cos=(A*B).sum(1)/np.maximum(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1),1e-9)
        Aw=A*sd*wl;Bw=B*sd*wl;cosw=(Aw*Bw).sum(1)/np.maximum(np.linalg.norm(Aw,axis=1)*np.linalg.norm(Bw,axis=1),1e-9)   # sensitivity: variance-weighted (sqrt-eigenvalue) raw scores
        nmin=np.minimum(N[:,0],N[:,1]);cmin=np.minimum(Cc[:,0],Cc[:,1])
        for lo,hi in ((1,1),(2,2),(3,4),(5,7),(8,11),(12,19),(20,29),(30,10**9)):
            m=ok&(cmin>=lo)&(cmin<=hi)
            if m.sum()>=20:rows_.append(dict(U_max=k,captures_per_half_min=lo,captures_per_half_max=hi,places=int(m.sum()),agreement_median=float(np.median(cos[m])),agreement_p10=float(np.percentile(cos[m],10)),agreement_p25=float(np.percentile(cos[m],25)),weighted_median=float(np.median(cosw[m])),weighted_p10=float(np.percentile(cosw[m],10)),images_per_half_median=float(np.median(nmin[m]))))
        for lo,hi in ((1,2),(3,5),(6,10),(11,20),(21,50),(51,100),(101,10**9)):
            m=ok&(nmin>=lo)&(nmin<=hi)
            if m.sum()>=20:rows_.append(dict(U_max=k,images_per_half_min=lo,images_per_half_max=hi,places=int(m.sum()),agreement_median=float(np.median(cos[m])),agreement_p10=float(np.percentile(cos[m],10)),agreement_p25=float(np.percentile(cos[m],25)),weighted_median=float(np.median(cosw[m])),weighted_p10=float(np.percentile(cosw[m],10)),captures_per_half_median=float(np.median(cmin[m]))))
        np.save(OUT/f'place_agreement_U{k}.npy',np.c_[cos,N[:,0],N[:,1],Cc[:,0],Cc[:,1],cosw])
    df=pd.DataFrame(rows_);df.to_parquet(OUT/'support.parquet',index=False)
    # registered reading rule: the smallest captures-per-half bin whose median agreement >= 0.90 and p10 >= 0.75, per cutoff
    req={}
    for k in K_SUPPORT:
        d=df[(df.U_max==k)&df.captures_per_half_min.notna()].sort_values('captures_per_half_min');hit=d[(d.agreement_median>=0.90)&(d.agreement_p10>=0.75)]
        req[str(k)]=(int(hit.captures_per_half_min.iloc[0]) if len(hit) else None)
    M.save(receipt('support'),dict(complete=True,rule='smallest captures-per-half bin with median split-half cosine >= 0.90 and 10th percentile >= 0.75 (z-scored 256-direction place means; halves by capture id)',support_captures_per_half=req,proxy='per-image mean direction scores of the exact atom space, not scene graphs',seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('support written',req,f'{time.time()-t0:.0f}s',flush=True)

# ------------------------------------------------------------------------------------------------------ maps + report
def maps():
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    t0=time.time();(OUT/'maps').mkdir(exist_ok=True);sw=pd.read_parquet(OUT/'sweep.parquet');cells=pd.read_parquet(PART/'cells.parquet');cp=np.load(OUT/'place_counts_E8.npy');capt=np.load(OUT/'place_captures_E8.npy');land=np.load(OUT/'domain_land_1km.npy');c1=np.load(OUT/'cell1_counts_E8.npy')
    sup=json.loads(receipt('support').read_text())['support_captures_per_half'] if receipt('support').exists() else {}
    fig,axs=plt.subplots(2,3,figsize=(21,10))
    for ax,(col,lab) in zip(axs.ravel(),[('images','images'),('places_represented','places represented (of 40,594)'),('places_ge5_captures','places with ≥ 5 independent captures'),('land1km_share','share of Swiss land 1-km cells occupied'),('land1km_ge10_share','share of land 1-km cells with ≥ 10 images'),('stl_type_cover_min','minimum STL-type 1-km coverage')]):
        for eth,g in sw.groupby('E_min'):ax.plot(g.U_max,g[col],lw=1.2 if eth==8 else 0.8,label=f'E ≥ {eth}')
        ax.axvline(4,color='k',ls='--',lw=0.8);ax.set_title(lab,fontsize=10);ax.set_xlabel('U cutoff (uncertain cells ≤)');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'maps'/'coverage_vs_cutoff.png',dpi=85);plt.close(fig)
    def place_map(vals,title,fn,vmax=None,log=False):
        fig,ax=plt.subplots(figsize=(11,7.5));v=np.log10(vals+1) if log else vals;sc=ax.scatter(cells.cx,cells.cy,c=v,s=1.2,cmap='viridis',vmin=0,vmax=(np.log10(vmax+1) if (log and vmax) else vmax),linewidths=0);ax.set_aspect('equal');ax.set_title(title,fontsize=10);ax.set_axis_off();plt.colorbar(sc,ax=ax,shrink=0.6);fig.tight_layout();fig.savefig(OUT/'maps'/fn,dpi=90);plt.close(fig)
    for k in (3,4,5,64):
        place_map(cp[:,k].astype(float),f'images per adaptive place, U ≤ {k} & E ≥ 8 (log10)','places_images_U%d.png'%k,vmax=5000,log=True)
        place_map(np.minimum(capt[:,k],20).astype(float),f'independent captures (source × month × camera) per place, U ≤ {k} & E ≥ 8 (capped 20)','places_captures_U%d.png'%k,vmax=20)
        if str(k) in sup and sup[str(k)]:place_map((capt[:,k]>=2*sup[str(k)]).astype(float),f'places reaching the measured support (≥ {2*sup[str(k)]} captures = 2 × {sup[str(k)]} per half), U ≤ {k}','places_support_U%d.png'%k,vmax=1)
    # 1-km land coverage map at U <= 4 vs the E >= 8 population
    fig,axs=plt.subplots(1,2,figsize=(18,6.5))
    for ax,k in zip(axs,(4,64)):
        img=np.full(H1*W1,np.nan);img[land]=0;occ=c1[:,k]>0;img[land&occ]=np.log10(c1[land&occ,k]+1);ax.imshow(img.reshape(H1,W1),origin='lower',cmap='viridis',interpolation='nearest');ax.set_title(f'1-km land cells: images (log10), U ≤ {k} & E ≥ 8; dark = empty land',fontsize=9);ax.set_axis_off()
    fig.tight_layout();fig.savefig(OUT/'maps'/'land1km_U4_vs_E8.png',dpi=90);plt.close(fig)
    M.save(receipt('maps'),dict(complete=True,seconds=time.time()-t0,script_sha256=M.sha(__file__)));print('maps written',f'{time.time()-t0:.0f}s',flush=True)

def report():
    sw=pd.read_parquet(OUT/'sweep.parquet');st=pd.read_parquet(OUT/'sweep_by_stl_type.parquet');rj=json.loads(receipt('rows').read_text());sj=json.loads(receipt('support').read_text()) if receipt('support').exists() else {};sp_=pd.read_parquet(OUT/'support.parquet') if (OUT/'support.parquet').exists() else pd.DataFrame()
    e8=sw[sw.E_min==8].set_index('U_max');chk=e8.loc[4];prelim=dict(images=5760258,places_represented=40050,places_ge10=36970)
    html=['<html><head><meta charset="utf-8"><title>eligibility audit</title><style>body{font-family:sans-serif;background:#111;color:#ddd;max-width:1700px;margin:auto;padding:8px} td,th{padding:2px 6px;font-size:11px;border:1px solid #333} table{border-collapse:collapse} img{max-width:100%}</style></head><body>',
          '<h1>Attention campaign, stage 1: measured image eligibility over every corpus row</h1>',
          f"<p>Frozen exterior mask v1 over {rj['rows']:,} rows: E {rj['class_totals']['E']:,} cells, U {rj['class_totals']['U']:,}, C {rj['class_totals']['C']:,}, invalid {rj['class_totals']['invalid']:,}. Swiss domain: {rj['domain']['definition']} ({rj['domain']['land_cells']:,} land cells; {rj['domain']['rows_in_domain']:,} rows inside). Places: the registered adaptive quadtree ({rj['places']:,} cells). Independent capture = source × capture month × camera ({rj['captures']:,} distinct). Ten frames per place is a descriptive count only.</p>",
          f"<p><b>Reproduction of the preliminary check (U ≤ 4 & E ≥ 8, all rows):</b> images {int(chk.images_all_rows):,} (preliminary {prelim['images']:,}), places represented {int(chk.places_represented_all_rows):,} (preliminary {prelim['places_represented']:,}), places with ≥ 10 frames {int(chk.places_ge10_all_rows):,} (preliminary {prelim['places_ge10']:,}). Inside the Swiss domain: images {int(chk.images):,}, places {int(chk.places_represented):,}. Current E ≥ 8 population (U ≤ 64): images {int(e8.loc[64].images_all_rows):,} all rows / {int(e8.loc[64].images):,} in domain, places {int(e8.loc[64].places_represented):,} in domain.</p>",
          '<img src="maps/coverage_vs_cutoff.png">','<h2>Sweep, E ≥ 8 (every U cutoff; domain rows)</h2>'+e8.reset_index()[['U_max','images','images_share_of_E8','images_all_rows','places_represented','places_ge10','places_ge2_captures','places_ge5_captures','places_ge10_captures','places_ge60_captures','places_ge100_images','captures_per_place_median','sources_per_place_median','land1km_share','land1km_ge10_share','land1km_ge100_images','land5km_share','land25km_share','stl_type_cover_min','stl_type_cover_median','stl_types_below_half']].round(3).to_html(index=False,border=0)]
    if len(sp_):
        html.append(f"<h2>Support for repeatable place descriptions (split halves by independent capture; proxy = z-scored 256-direction place means)</h2><p>Rule: {sj.get('rule')}. Measured requirement (captures per half) by cutoff: {sj.get('support_captures_per_half')}. Proxy caveat: {sj.get('proxy')}.</p>")
        html.append(sp_[sp_.captures_per_half_min.notna()][['U_max','captures_per_half_min','captures_per_half_max','places','agreement_median','agreement_p25','agreement_p10','weighted_median','weighted_p10','images_per_half_median']].round(3).to_html(index=False,border=0))
        piv=sp_[sp_.captures_per_half_min.notna()].pivot_table(index='captures_per_half_min',columns='U_max',values='agreement_median');html.append('<h3>Agreement at matched captures per half, by cutoff (median z-scored cosine): stricter cutoffs are more repeatable at the same support</h3>'+piv.round(3).to_html(border=0))
        html.append('<h3>by images per half</h3>'+sp_[sp_.images_per_half_min.notna()][['U_max','images_per_half_min','images_per_half_max','places','agreement_median','agreement_p25','agreement_p10','captures_per_half_median']].round(3).to_html(index=False,border=0))
    for fn in sorted((OUT/'maps').glob('*.png')):
        if fn.name!='coverage_vs_cutoff.png':html.append(f'<h3>{fn.name}</h3><img src="maps/{fn.name}">')
    html.append('<h2>STL type coverage at U ≤ 4 & E ≥ 8 (share of the type\'s 1-km cells occupied)</h2>'+st[(st.E_min==8)&(st.U_max==4)].sort_values('share')[['stl_type','cells','occupied','share']].round(3).to_html(index=False,border=0))
    html.append('<h2>Neighbouring cutoffs and E thresholds (E ≥ 8/16/24/32/48/64 at U ≤ 3/4/5/6/8)</h2>'+sw[sw.U_max.isin([3,4,5,6,8])][['E_min','U_max','images','places_represented','places_ge5_captures','land1km_share','land1km_ge10_share','stl_type_cover_min']].round(3).to_html(index=False,border=0))
    html.append('</body></html>');(OUT/'index.html').write_text('\n'.join(html));M.save(receipt('report'),dict(complete=True,reproduction=dict(images=int(chk.images),places_represented=int(chk.places_represented),places_ge10=int(chk.places_ge10),preliminary=prelim),script_sha256=M.sha(__file__)));print('report written; reproduction',int(chk.images),int(chk.places_represented),int(chk.places_ge10),flush=True)

def battery():
    b=np.array([0b101,0b11,0],dtype='<u8');assert unpack_count(b).tolist()==[2,2,0]
    g=np.array([0,0,1,1,1]);u=np.array([3,1,0,5,2]);c=group_counts_by_U(g,u,2);assert c[0,0]==0 and c[0,1]==1 and c[0,3]==2 and c[1,0]==1 and c[1,2]==2 and c[1,5]==3
    k,mu=group_minU(np.array([7,7,3,3,9]),np.array([4,2,5,5,0]));assert k.tolist()==[3,7,9] and mu.tolist()==[5,2,0]
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=3,script_sha256=M.sha(__file__)));print('eligibility battery PASS 3',flush=True)


# ------------------------------------------------------------------------------------------------------ select
def select():
    """Apply the registered selection rule under the registered statistic (z-scored cosine) and the variance-weighted
    sensitivity statistic: per cutoff, the measured support (captures per half), the places reaching twice that support,
    and whether reliability and coverage conditions hold; writes selection.json and appends the reading to index.html."""
    s=pd.read_parquet(OUT/'support.parquet');c=s[s.captures_per_half_min.notna()];sw=pd.read_parquet(OUT/'sweep.parquet');e8=sw[sw.E_min==8].set_index('U_max')
    capt=np.load(OUT/'place_captures_E8.npy');nplace=capt.shape[0];rows_=[]
    def req(k,stat):
        d=c[c.U_max==k].sort_values('captures_per_half_min');hit=d[(d[f'{stat}_median']>=0.90)&(d[f'{stat}_p10' if stat!='agreement' else 'agreement_p10']>=0.75)]
        return (int(hit.captures_per_half_min.iloc[0]),float(hit[f'{stat}_median'].iloc[0])) if len(hit) else (None,None)
    for k in K_SUPPORT:
        r=dict(U_max=k,images=int(e8.loc[k].images),places_represented=int(e8.loc[k].places_represented),land1km_share=float(e8.loc[k].land1km_share))
        for stat,name in (('agreement','zscored'),('weighted','weighted')):
            rq,med=req(k,stat);r[f'support_{name}']=rq;r[f'agreement_at_support_{name}']=med
            if rq:
                ok=capt[:,k]>=2*rq;r[f'places_adequate_{name}']=int(ok.sum());r[f'places_adequate_share_{name}']=float(ok.sum()/max(int(e8.loc[64].places_represented),1))
            else:r[f'places_adequate_{name}']=None;r[f'places_adequate_share_{name}']=None
        rows_.append(r)
    df=pd.DataFrame(rows_);ref=df[df.U_max==64].iloc[0]
    reading={}
    for name in ('zscored','weighted'):
        sh=df.set_index('U_max')[f'places_adequate_share_{name}'];ag=df.set_index('U_max')[f'agreement_at_support_{name}']
        ok=[int(k) for k in K_SUPPORT if k<64 and sh.get(k) is not None and ref[f'places_adequate_share_{name}'] is not None and sh[k]>=ref[f'places_adequate_share_{name}']-0.02 and ag[k] is not None and ag[k]>=(ag.get(64) or 0)-1e-9]
        reading[name]=dict(cutoffs_satisfying_both_conditions=ok,strictest=(min(ok) if ok else None))
    df.to_parquet(OUT/'selection.parquet',index=False);M.save(OUT/'selection.json',dict(complete=True,rule='strictest U with agreement at its measured support >= the E>=8 population\'s and places reaching twice the support within 2 points of the E>=8 share',reading=reading,table=df.to_dict('records'),script_sha256=M.sha(__file__)))
    html=(OUT/'index.html').read_text().replace('</body></html>','<h2>Selection rule applied</h2><p>'+json.dumps(reading)+'</p>'+df.round(3).to_html(index=False,border=0)+'</body></html>');(OUT/'index.html').write_text(html)
    print(df.round(3).to_string(index=False));print('reading',reading,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','rows','sweep','support','maps','report','select']);a=ap.parse_args()
    dict(battery=battery,rows=rows,sweep=sweep,support=support,maps=maps,report=report,select=select)[a.mode]()
