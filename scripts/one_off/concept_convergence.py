#!/usr/bin/env python3
"""Concept convergence (Goal 7; v2/concept_convergence_registration_20260927.md): a traceable, photograph-grounded vocabulary
for the 256 leading direction poles, the two release region maps and the atoms with window terms, synthesized from every
available language evidence store WITHOUT reopening any instrument. Evidence types stay distinct: V visual description
(captions), M model-based language (DINO.txt), P resident perception (LABES 2020 items), E expert classification (typology
legends), Y indicator language (LABES indicators), G geographic covariates (named quantities, not language).
Modes: battery | views | index | converge | photos | render   (each stage writes a receipt; stages skip when complete)
"""
import argparse,json,os,re,sys,time,shutil
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import sparse_atom_full_gram as G
import spatial_field_regions as S
OUT=G.OUT/'concept_atlas';GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry';CC=ROOT/'v2_data/caption_campaign'
SCORES=Path('/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925');R=256;SEED=20260927;NBOOT=200;MIN_N=20
STORES={'p1':CC/'targeted/release_20260927_p1','p2':CC/'targeted/release_20260927_p2','existing':CC/'targeted/exterior_v1_existing'}
REGION_MAPS={'h5_K10':(5,10),'h2_K20':(2,20)}
EE=G.OUT/'external_evidence';RT=G.OUT/'release_terms';DA=G.OUT/'direction_atlas_r1024'
LAYER_RESTRICTED={'zug_poly','zug_map'}
E0,E1,N0,N1=S.E0,S.E1,S.N0,S.N1;W_=E1-E0

def receipt(stage):return OUT/f'{stage}_complete.json'
def done(stage):return receipt(stage).exists() and json.loads(receipt(stage).read_text()).get('complete')

# ----------------------------------------------------------------------------------------------------- helpers
def norm_phrase(p,lang='en'):
    """Documented normalization: lower-case; hyphen → space; collapse spaces; for English and French only, a final 's' is dropped
    when the word is ≥ 5 letters and does not end in 'ss' (German and Italian plurals are not regular, so those phrases stay
    verbatim). Phrases are never translated here; translation equivalence is measured separately (translate stage)."""
    q=re.sub(r'\s+',' ',p.lower().replace('-',' ').strip())
    toks=q.split(' ')
    if lang in ('en','fr') and toks and len(toks[-1])>=5 and toks[-1].endswith('s') and not toks[-1].endswith('ss'):toks[-1]=toks[-1][:-1]
    return ' '.join(toks)

def head(p,lang='en'):return norm_phrase(p,lang).split(' ')[-1]

def block_lift(has,inside,outside,blocks,rng,boot=NBOOT):
    """Lift of term presence inside vs outside with a block bootstrap over 5-km blocks (shares with +1e-3 smoothing).
    `has` may be a dense bool matrix or a scipy CSR matrix (views × terms); block sums use a sparse indicator product."""
    import scipy.sparse as sp
    ub,inv=np.unique(blocks,return_inverse=True);nb=len(ub);H=has if sp.issparse(has) else sp.csr_matrix(has)
    def sums(mask):
        ii=np.flatnonzero(mask);ind=sp.csr_matrix((np.ones(len(ii)),(inv[ii],np.arange(len(ii)))),shape=(nb,len(ii)));c=np.asarray((ind@H[ii]).todense(),dtype=np.float64);n=np.bincount(inv[ii],minlength=nb).astype(float);return c,n
    ci_,ni=sums(inside);co,no=sums(outside)
    def lift_of(w):
        pi=(w@ci_)/max((w*ni).sum(),1);po=(w@co)/max((w*no).sum(),1);return (pi+1e-3)/(po+1e-3)
    l0=lift_of(np.ones(nb));ls=np.stack([lift_of(np.bincount(rng.integers(0,nb,nb),minlength=nb).astype(float)) for _ in range(boot)])
    return l0,np.percentile(ls,2.5,0),np.percentile(ls,97.5,0),ci_.sum(0).astype(int),co.sum(0).astype(int)

def uf_groups(n,pairs):
    par=list(range(n))
    def f(x):
        while par[x]!=x:par[x]=par[par[x]];x=par[x]
        return x
    for a,b in pairs:
        ra,rb=f(a),f(b)
        if ra!=rb:par[rb]=ra
    g=defaultdict(list)
    for i in range(n):g[f(i)].append(i)
    return list(g.values())

# ----------------------------------------------------------------------------------------------------- views
def load_store_terms(name,model='gemma4'):
    store=STORES[name];cache=store/'caption_terms_cache.parquet'
    if not cache.exists():return None
    tc=pd.read_parquet(cache);tc=tc[tc.model==model].drop_duplicates('image_uid',keep='last')[['image_uid','terms']]
    if name=='existing':
        v=pd.read_parquet(store/'views.parquet')[['image_uid','global_index','kind','source_path']].rename(columns={'global_index':'original_global_index','source_path':'image_path'});v=v[v.kind=='whole'].drop(columns='kind');v['view_kind']='retained_rectangle'
    elif name=='p1':
        v=pd.read_parquet(store/'sample.parquet')[['image_uid','global_index','image_path']].rename(columns={'global_index':'original_global_index'});v['view_kind']='retained_rectangle'
    else:
        v=pd.read_parquet(store/'sample.parquet')[['image_uid','original_global_index','view_kind','image_path','direction','decile','cell']].rename(columns={'cell':'win_cell'})   # the window's lattice cell (0–63); 'cell' below is the 1-km cell
    v=v.merge(tc,on='image_uid',how='inner');v['store']=name;return v

def views():
    """The release view table (one captioned retained-rectangle / whole view per image; gemma4) with scores, blocks, sources and
    region labels; the parent-level gemma4 / molmo2 term sets (exterior_v1 combined) as the model replicate."""
    if done('views'):print('views done');return
    import pyarrow.parquet as pq
    t0=time.time();OUT.mkdir(parents=True,exist_ok=True)
    parts=[x for x in (load_store_terms(n) for n in ('p1','p2','existing')) if x is not None];v=pd.concat(parts)
    win=v[v.view_kind=='linked_window'].copy();v=v[v.view_kind=='retained_rectangle'].drop_duplicates('original_global_index')
    man=pq.read_table(GEO/'manifest.parquet',columns=['global_index','original_global_index','lv95_easting','lv95_northing','source']).to_pandas().set_index('original_global_index')
    def place(df):
        df=df[df.original_global_index.isin(man.index)].copy();m=man.loc[df.original_global_index]
        df['compact']=m.global_index.to_numpy();df['source']=m.source.to_numpy();x=m.lv95_easting.to_numpy();y=m.lv95_northing.to_numpy()
        df['block']=np.floor(x/5000).astype(np.int64)*100000+np.floor(y/5000).astype(np.int64);ix=np.floor(x/1000-E0).astype(np.int64);iy=np.floor(y/1000-N0).astype(np.int64)
        ok=(ix>=0)&(ix<W_)&(iy>=0)&(iy<(N1-N0));df['cell']=np.where(ok,iy*W_+ix,-1)
        for name,(h,K) in REGION_MAPS.items():
            z=np.load(G.OUT/'spatial_regions/regions'/f'h{h:02d}_labels.npz');cells=z['cells'];lab=z['labels'][list(z['K']).index(K)];pos=np.searchsorted(cells,df.cell.to_numpy());okc=(pos<len(cells))&(cells[np.minimum(pos,len(cells)-1)]==df.cell.to_numpy())
            df[f'region_{name}']=np.where(okc,lab[np.minimum(pos,len(cells)-1)],-1)
        return df.reset_index(drop=True)
    v=place(v);win=place(win)
    mean=np.load(SCORES/'mean.npy',mmap_mode='r')
    def scores_for(df):
        order=np.argsort(df.compact.to_numpy());sc=np.asarray(mean[df.compact.to_numpy()[order]][:,:R],np.float16);out=np.empty_like(sc);out[order]=sc;return out
    np.save(OUT/'views_scores.npy',scores_for(v));v.to_parquet(OUT/'views.parquet',index=False)
    np.save(OUT/'windows_scores.npy',scores_for(win));win.to_parquet(OUT/'windows.parquet',index=False)
    cp=pd.read_parquet(CC/'targeted/exterior_v1/combined_parent_terms/caption_terms_cache.parquet');cp=cp[cp.model.isin(['gemma4','molmo2'])].rename(columns={'global_index':'original_global_index'})[['image_uid','model','original_global_index','terms']]
    cp=cp[cp.original_global_index.isin(man.index)].copy();m=man.loc[cp.original_global_index];cp['compact']=m.global_index.to_numpy();cp['source']=m.source.to_numpy()
    x=m.lv95_easting.to_numpy();y=m.lv95_northing.to_numpy();cp['block']=np.floor(x/5000).astype(np.int64)*100000+np.floor(y/5000).astype(np.int64);cp=cp.reset_index(drop=True)
    np.save(OUT/'parents_scores.npy',scores_for(cp));cp.to_parquet(OUT/'parents_terms.parquet',index=False)
    M.save(receipt('views'),dict(complete=True,views=int(len(v)),windows=int(len(win)),parents_rows=int(len(cp)),parents_by_model=cp.model.value_counts().to_dict(),stores=v.store.value_counts().to_dict(),seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('views',len(v),'windows',len(win),'parent rows',len(cp),f'{time.time()-t0:.0f}s',flush=True)

def view_langs():
    """image_uid → caption language (spaCy detection recorded by the certified extractor) over the three release stores."""
    out={}
    for name,store in STORES.items():
        c=store/'caption_terms_cache.parquet'
        if c.exists():
            t=pd.read_parquet(c,columns=['image_uid','model','lang']);t=t[t.model=='gemma4'].drop_duplicates('image_uid',keep='last');out.update(dict(zip(t.image_uid,t.lang)))
    return out

def term_lang(v):
    """Per term: the majority caption language among the views carrying it, and the language mix (counts)."""
    cnt=defaultdict(lambda:defaultdict(int))
    for ts,l in zip(v.terms,v.lang):
        for t in set(ts):cnt[t][l]+=1
    return {t:(max(d.items(),key=lambda x:x[1])[0],json.dumps(dict(d))) for t,d in cnt.items()}

def has_matrix(term_lists,vocab):
    tix={t:i for i,t in enumerate(vocab)};has=np.zeros((len(term_lists),len(vocab)),bool)
    for i,ts in enumerate(term_lists):
        for t in set(ts):
            j=tix.get(t)
            if j is not None:has[i,j]=True
    return has

# ----------------------------------------------------------------------------------------------------- atom windows
def atom_windows():
    """window_atoms.npz: sparse membership (windows × 32,768 atoms) of the atoms firing in each captioned linked window's retained
    cells, read from the code archive with the same footprint rule as the release window terms (a targeted check needed for
    atom replication across spatial halves and capture sources)."""
    if done('atom_windows'):print('atom_windows done');return
    import scipy.sparse as sp,sparse_atom_full_gram as GG
    from prepare_exterior_v1_existing_captions import window as window_bits
    t0=time.time();w=pd.read_parquet(OUT/'windows.parquet');layout,ptr,ix,val,norms,bits,_=GG.open_archive();rows=[];cols=[]
    for i,r in enumerate(w.itertuples()):
        foot=window_bits(int(r.win_cell));at=set()
        for c in range(64):
            if (foot>>c)&1:
                t=int(r.original_global_index)*64+c;lo,hi=int(ptr[t]),int(ptr[t+1]);at.update(int(x) for x in np.asarray(ix[lo:hi]))
        rows.extend([i]*len(at));cols.extend(sorted(at))
        if i%2000==0:print('atom windows',i,'/',len(w),f'{time.time()-t0:.0f}s',flush=True)
    Mx=sp.csr_matrix((np.ones(len(rows),np.int8),(rows,cols)),shape=(len(w),32768));sp.save_npz(OUT/'window_atoms.npz',Mx)
    assert Mx.nnz>0,'no atoms read for any window'
    M.save(receipt('atom_windows'),dict(complete=True,windows=int(len(w)),nnz=int(Mx.nnz),atoms_firing=int((Mx.sum(0)>0).sum()),seconds=time.time()-t0,script_sha256=M.sha(__file__)));print('atom windows',len(w),'nnz',Mx.nnz,f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------------- index
def index():
    """phrases.parquet: every phrase occurrence class with its type, source record, object, association and links."""
    if done('index'):print('index done');return
    t0=time.time();rng=np.random.default_rng(SEED);rows=[]
    def add(**k):rows.append(k)
    v=pd.read_parquet(OUT/'views.parquet');vl=view_langs();v['lang']=v.image_uid.map(vl).fillna('en');tl=term_lang(v)
    def L(t):return tl.get(t,('en','{}'))
    # V — directions (release image-level tables, gemma4 whole views)
    for d in range(1,R+1):
        f=RT/'image_level'/f'd{d:03d}.json'
        if not f.exists():continue
        r=json.loads(f.read_text())
        for t in r['terms']:
            pos=t['lift']>1;lift=t['lift'] if pos else 1/max(t['lift'],1e-9);lo=t['ci_lo'] if pos else 1/max(t['ci_hi'],1e-9);hi=t['ci_hi'] if pos else 1/max(t['ci_lo'],1e-9)
            per_src=t['per_source_lift'] if pos else {k_:(None if v_ is None else round(1/max(v_,1e-9),2)) for k_,v_ in t['per_source_lift'].items()}   # oriented to the pole
            add(type='V',source='release_image_level_gemma4',source_record=f'release_terms/image_level/d{d:03d}.json',unit='image',object=f"d{d}{'+' if pos else '-'}",object_kind='direction_pole',phrase=t['term'],norm=norm_phrase(t['term'],L(t['term'])[0]),lang=L(t['term'])[0],lang_mix=L(t['term'])[1],
                lift=lift,ci_lo=lo,ci_hi=hi,n_in=t['n_top'] if pos else t['n_bottom'],n_out=t['n_bottom'] if pos else t['n_top'],split_half_agree=bool(t['split_half_agree']),per_source=json.dumps(per_src),support=int(t['n_top']+t['n_bottom']),restricted=False,note='')
    # V — atoms (window-level atom terms, p2 gemma4) and channel A frame terms (main campaign, 4-model consensus) where present
    at=json.loads((RT/'atom_terms.json').read_text())['records']
    for rec in at:
        for t in rec['terms']:
            add(type='V',source='release_window_atom_terms_gemma4',source_record='release_terms/atom_terms.json',unit='window',object=f"a{rec['atom']}",object_kind='atom',phrase=t['term'],norm=norm_phrase(t['term'],L(t['term'])[0]),lang=L(t['term'])[0],lang_mix=L(t['term'])[1],lift=t['lift'],ci_lo=t['ci_lo'],ci_hi=t['ci_hi'],n_in=t['n_fire'],n_out=None,split_half_agree=None,per_source='{}',support=int(rec['windows_firing']),restricted=False,note='')
    atoms_with=set(int(x['atom']) for x in at)
    chb=ROOT/'graph_pipeline/outputs_v2_vitl/region_terms/atom_terms_channel_b.parquet'
    if chb.exists():   # M — DINO.txt region-token terms per atom (same ViT-L region dictionary; ranks / z only, validation withdrawn F20)
        b=pd.read_parquet(chb)
        for r in b.itertuples():
            if int(r.atom) not in atoms_with:continue
            for t,z in list(zip(r.ranked_terms,r.z_top))[:8]:
                add(type='M',source='dinotxt_channel_b_region_tokens',source_record='outputs_v2_vitl/region_terms/atom_terms_channel_b.parquet',unit='region_token',object=f'a{int(r.atom)}',object_kind='atom',phrase=str(t),norm=norm_phrase(str(t),'en'),lang='en',lang_mix='{"en": 1}',lift=None,ci_lo=None,ci_hi=None,n_in=int(r.n_regions),n_out=None,split_half_agree=None,per_source='{}',support=int(r.n_regions),restricted=False,note=f'DINO.txt z {float(z):.1f} over the atom\'s top region tokens; model-based language, not photographic confirmation')
    # V — regions (computed here on the release views: inside vs outside, block bootstrap, split-half, per-source)
    import scipy.sparse as sp
    vocab=pd.Series([t for ts in v.terms for t in set(ts)]).value_counts();vocab=list(vocab[vocab>=MIN_N].index);has=has_matrix(v.terms,vocab);hasS=sp.csr_matrix(has)
    blocks=v.block.to_numpy();half=(blocks%2==0);src=v.source.to_numpy()
    for name in REGION_MAPS:
        lab=v[f'region_{name}'].to_numpy()
        for k in np.unique(lab[lab>=0]):
            inside=lab==k;outside=(lab>=0)&(lab!=k)
            if inside.sum()<50:continue
            l0,lo,hi,ci_,co=block_lift(hasS,inside,outside,blocks,rng)
            lA=block_lift(hasS,inside&half,outside&half,blocks,rng,boot=50)[0];lB=block_lift(hasS,inside&~half,outside&~half,blocks,rng,boot=50)[0]
            order=np.argsort(-np.abs(np.log(l0)));n=0
            for j in order:
                if ci_[j]+co[j]<MIN_N:continue
                per={}
                for s_ in np.unique(src):
                    m=src==s_
                    if (inside&m).sum()>=50 and (outside&m).sum()>=50:
                        pi=has[inside&m,j].mean();po=has[outside&m,j].mean();per[str(s_)]=None if pi==0 and po==0 else round(float((pi+1e-3)/(po+1e-3)),2)
                add(type='V',source='release_views_region_lift_gemma4',source_record=f'concept_atlas/views.parquet (region_{name}={int(k)})',unit='image',object=f'r_{name}_{int(k)}',object_kind='region',phrase=vocab[j],norm=norm_phrase(vocab[j],L(vocab[j])[0]),lang=L(vocab[j])[0],lang_mix=L(vocab[j])[1],lift=float(l0[j]),ci_lo=float(lo[j]),ci_hi=float(hi[j]),n_in=int(ci_[j]),n_out=int(co[j]),
                    split_half_agree=bool((np.sign(np.log(lA[j]))==np.sign(np.log(lB[j])))&(abs(np.log(lA[j]))>np.log(1.5))&(abs(np.log(lB[j]))>np.log(1.5))),per_source=json.dumps(per),support=int(inside.sum()),restricted=False,note='')
                n+=1
                if n>=60:break
    # P — LABES 2020 element responses: municipal shares vs directions (existing Spearman table) and vs regions (computed on municipal centroids)
    names=json.loads((EE/'labes_2020/item_labels.json').read_text())['items']   # questionnaire variable labels, never hand-typed (F40)
    et=EE/'labes_2020/element_tests.parquet';mu=EE/'labes_2020/municipal.parquet'
    if et.exists():
        e=pd.read_parquet(et)
        for r in e.itertuples():
            for tok in str(r.top_directions_spearman_n_ge3).split():
                dd,val=tok.split(':');val=float(val)
                add(type='P',source='labes_2020_elements',source_record='external_evidence/labes_2020/element_tests.parquet',unit='municipality',object=f"{dd}{'+' if val>0 else '-'}",object_kind='direction_pole',phrase=names.get(r.element,r.element),norm=norm_phrase(names.get(r.element,r.element),'de'),lang='de',lang_mix='{"de": 1}',lift=None,ci_lo=None,ci_hi=None,n_in=int(r.municipalities),n_out=None,split_half_agree=None,per_source='{}',support=220,restricted=False,
                    note=f'Spearman {val:+.2f} between the municipal weighted share ({r.element}) and the municipal mean score, municipalities with ≥ 3 respondents; held-out R² from the visual profile {getattr(r,"r2_visual_capture_n_ge3",float("nan")):.2f}')
    if mu.exists():
        m=pd.read_parquet(mu);m=m[m.x.notna()].copy();ix=np.floor(m.x/1000-E0).astype(int);iy=np.floor(m.y/1000-N0).astype(int);m['cell']=iy*W_+ix;n=m.n.to_numpy(float)
        for name,(h,K) in REGION_MAPS.items():
            z=np.load(G.OUT/'spatial_regions/regions'/f'h{h:02d}_labels.npz');cells=z['cells'];lab=z['labels'][list(z['K']).index(K)];pos=np.searchsorted(cells,m.cell.to_numpy());okc=(pos<len(cells))&(cells[np.minimum(pos,len(cells)-1)]==m.cell.to_numpy());reg=np.where(okc,lab[np.minimum(pos,len(cells)-1)],-1)
            for k in np.unique(reg[reg>=0]):
                inside=reg==k
                if n[inside].sum()<30:continue
                for e_,nm in names.items():
                    if e_ not in m.columns:continue   # f30021 'keine Angabe' is not an element
                    pin=np.average(m[e_].to_numpy()[inside],weights=n[inside]);pout=np.average(m[e_].to_numpy()[~inside&(reg>=0)],weights=n[~inside&(reg>=0)]);lift=(pin+1e-3)/(pout+1e-3)
                    add(type='P',source='labes_2020_elements',source_record='external_evidence/labes_2020/municipal.parquet',unit='municipality',object=f'r_{name}_{int(k)}',object_kind='region',phrase=nm,norm=norm_phrase(nm,'de'),lang='de',lang_mix='{"de": 1}',lift=float(lift),ci_lo=None,ci_hi=None,n_in=int(n[inside].sum()),n_out=int(n[~inside&(reg>=0)].sum()),split_half_agree=None,per_source='{}',support=int(inside.sum()),restricted=False,note='weighted share of respondents naming the element inside the region vs outside (respondents, not municipalities)')
    # Y / G — direction atlas covariates (LABES indicators = indicator language; other covariates = named geographic quantities)
    indn=json.loads((OUT/'indicator_names.json').read_text()) if (OUT/'indicator_names.json').exists() else {}
    for d in range(1,R+1):
        f=DA/'per_direction'/f'd{d:03d}.json'
        if not f.exists():continue
        cov=json.loads(f.read_text())['covariates']
        for key,val in cov.items():
            rho=val.get('spearman');nn=val.get('n')
            if rho is None or not np.isfinite(rho) or abs(rho)<0.1:continue
            nm=(indn.get(key,{}) or {}).get('german_name') if key.startswith('labes_') else None
            add(type='Y' if key.startswith('labes_') else 'G',source='direction_atlas_covariates',source_record=f'direction_atlas_r1024/per_direction/d{d:03d}.json',unit='image',object=f"d{d}{'+' if rho>0 else '-'}",object_kind='direction_pole',phrase=(f'{nm} [{key}]' if nm else key),norm=(norm_phrase(nm,'de') if nm else key),lang=('de' if nm else 'id'),lang_mix=('{"de": 1}' if nm else '{"identifier": 1}'),lift=None,ci_lo=None,ci_hi=None,n_in=int(nn),n_out=None,split_half_agree=None,per_source='{}',support=int(nn),restricted=False,note=f'Spearman {rho:+.3f} with the per-image score over {nn:,} images (municipal indicator joined to images)')
    # E — typology categories: direction z-profiles (external evidence) and region overlaps (membership shares)
    legends={}
    lf=OUT/'legend_names.json'
    if lf.exists():legends=json.loads(lf.read_text())
    layers=json.loads((EE/'layers.json').read_text())['layers']
    for layer,sp in layers.items():
        tf=EE/layer/'tests.json'
        if not tf.exists():continue
        r=json.loads(tf.read_text());restricted=layer in LAYER_RESTRICTED or not sp.get('public',True);lin=sp.get('prior_role','')
        for prof in r['q1_axis_profiles']:
            cat=str(prof['category']);nm=legends.get(layer,{}).get('names',{}).get(cat,cat);alt=legends.get(layer,{}).get('alt_forms',{}).get(cat,{})
            for tok in str(prof.get('top_directions_area','')).split():   # stub profiles (too few cells) carry no directions
                dd,val=tok.split(':');val=float(val)
                if abs(val)<0.3:continue
                ci=prof.get('ci_top4',{}).get(dd)
                add(type='E',source=f'typology_{layer}',source_record=f'external_evidence/{layer}/tests.json',unit='cell',object=f"{dd}{'+' if val>0 else '-'}",object_kind='direction_pole',phrase=f'{nm}' if nm==cat else f'{nm} [{cat}]',norm=norm_phrase(str(nm),'de'),lang='de',lang_mix=json.dumps({'de':1,**{k_:1 for k_ in alt}}),alt_forms=json.dumps(alt,ensure_ascii=False),lift=None,ci_lo=(ci[0] if ci else None),ci_hi=(ci[1] if ci else None),n_in=int(prof.get('cells',0)),n_out=None,split_half_agree=None,per_source='{}',support=int(prof.get('images',0)),restricted=restricted,
                    note=f'category mean z-score {val:+.2f} of the direction over the category\'s 1-km cells (area); layer prior role: {lin[:80]}')
        mb=np.load(EE/layer/'membership.npz',allow_pickle=True);cats=list(mb['categories']);share=mb['cell_share'];cell_bits=mb['cell_bits'];cov=((cell_bits>>np.uint64(63))&np.uint64(1)).astype(bool)
        for name,(h,K) in REGION_MAPS.items():
            z=np.load(G.OUT/'spatial_regions/regions'/f'h{h:02d}_labels.npz');cells=z['cells'];lab=z['labels'][list(z['K']).index(K)];full=np.full(len(cell_bits),-1,np.int32);full[cells]=lab
            nat=share[cov].mean(0)
            for k in np.unique(lab[lab>=0]):
                inside=(full==k)&cov
                if inside.sum()<20:continue
                sh=share[inside].mean(0)
                for ci_,cat in enumerate(cats):
                    if sh[ci_]<0.05:continue
                    nm=legends.get(layer,{}).get('names',{}).get(str(cat),str(cat));alt=legends.get(layer,{}).get('alt_forms',{}).get(str(cat),{})
                    add(type='E',source=f'typology_{layer}',source_record=f'external_evidence/{layer}/membership.npz',unit='cell',object=f'r_{name}_{int(k)}',object_kind='region',phrase=f'{nm}' if nm==str(cat) else f'{nm} [{cat}]',norm=norm_phrase(str(nm),'de'),lang='de',lang_mix=json.dumps({'de':1,**{k_:1 for k_ in alt}}),alt_forms=json.dumps(alt,ensure_ascii=False),lift=float((sh[ci_]+1e-3)/(nat[ci_]+1e-3)),ci_lo=None,ci_hi=None,n_in=int(inside.sum()),n_out=None,split_half_agree=None,per_source='{}',support=int(inside.sum()),restricted=restricted,
                        note=f'share of the region\'s covered 1-km cells in the category {sh[ci_]:.2f} (national {nat[ci_]:.2f})')
    # M — DINO.txt channel B z-profiles for direction poles (loading-weighted over atoms) and regions (atoms over-represented in the region's windows)
    prof_f=ROOT/'graph_pipeline/outputs_v2_vitl/region_terms/atom_term_profile_channel_b.npy';vocab_f=ROOT/'graph_pipeline/outputs_v2_vitl/region_terms/vocabulary.parquet'
    if prof_f.exists() and vocab_f.exists() and (OUT/'window_atoms.npz').exists():
        import scipy.sparse as sp
        P_=np.load(prof_f,mmap_mode='r');terms_b=pd.read_parquet(vocab_f).term.tolist();hub=pd.read_parquet(ROOT/'graph_pipeline/outputs_v2_vitl/region_terms/channel_b_term_hub_rate.parquet').set_index('term').hub_rate_top_k.to_dict() if (ROOT/'graph_pipeline/outputs_v2_vitl/region_terms/channel_b_term_hub_rate.parquet').exists() else {}
        Lz=np.load(G.OUT/'full_exact/rayleigh.npz')['atom_loadings'][:,:R].astype(np.float32);Wm=np.concatenate([np.clip(Lz,0,None),np.clip(-Lz,0,None)],1)   # 512 columns: d1+..d256+, d1-..d256-
        Wa=sp.load_npz(OUT/'window_atoms.npz').tocsr().astype(np.float32);wdf=pd.read_parquet(OUT/'windows.parquet');fall=np.asarray(Wa.mean(0)).ravel();rcols=[];rnames=[]
        for name in REGION_MAPS:
            lab=wdf[f'region_{name}'].to_numpy()
            for k in np.unique(lab[lab>=0]):
                m=lab==k
                if m.sum()<30:continue
                f=np.asarray(Wa[np.flatnonzero(m)].mean(0)).ravel();rcols.append(np.clip(f-fall,0,None));rnames.append(f'r_{name}_{int(k)}')
        Wm=np.concatenate([Wm,np.stack(rcols,1)],1) if rcols else Wm;names_m=[f'd{d}+' for d in range(1,R+1)]+[f'd{d}-' for d in range(1,R+1)]+rnames
        CH=4096;n_at=P_.shape[0];mu=np.zeros(P_.shape[1]);sq=np.zeros(P_.shape[1])
        for a in range(0,n_at,CH):blk=np.asarray(P_[a:a+CH],np.float32);mu+=blk.sum(0);sq+=(blk**2).sum(0)
        mu/=n_at;sd=np.sqrt(np.maximum(sq/n_at-mu**2,1e-12));Sm=np.zeros((Wm.shape[1],P_.shape[1]),np.float64)
        for a in range(0,n_at,CH):blk=(np.asarray(P_[a:a+CH],np.float32)-mu)/sd;Sm+=Wm[a:a+CH].T.astype(np.float64)@blk.astype(np.float64)
        wsum=Wm.sum(0);Zm=Sm/np.maximum(np.sqrt((Wm**2).sum(0)),1e-9)[:,None]   # weighted z-profile with unit-norm weights
        for i,obj in enumerate(names_m):
            if wsum[i]<=0:continue
            top=np.argsort(-Zm[i])[:8]
            for j in top:
                add(type='M',source='dinotxt_channel_b_profile',source_record='outputs_v2_vitl/region_terms/atom_term_profile_channel_b.npy × exact loadings (directions) / window-atom over-representation (regions)',unit='atom_profile',object=obj,object_kind=('direction_pole' if obj.startswith('d') else 'region'),phrase=terms_b[j],norm=norm_phrase(terms_b[j],'en'),lang='en',lang_mix='{"en": 1}',lift=None,ci_lo=None,ci_hi=None,n_in=None,n_out=None,split_half_agree=None,per_source='{}',support=0,restricted=False,
                    note=f'DINO.txt channel-B z-profile {float(Zm[i,j]):+.1f} (atom-standardized, loading- or over-representation-weighted); term hub rate {hub.get(terms_b[j],float("nan")):.2f}; model-based language, not photographic confirmation')
    ph=pd.DataFrame(rows);ph.insert(0,'phrase_id',np.arange(len(ph)))
    if 'alt_forms' not in ph:ph['alt_forms']='{}'
    ph['alt_forms']=ph.alt_forms.fillna('{}');ph.to_parquet(OUT/'phrases.parquet',index=False)
    groups=ph.groupby(['lang','norm']).phrase.unique();ng={f'{l}: {k}':sorted(set(vv)) for (l,k),vv in groups.items() if len(set(vv))>1};(OUT/'norm_groups.json').write_text(json.dumps(dict(rule=norm_phrase.__doc__.strip(),groups=ng),ensure_ascii=False,indent=0))
    M.save(receipt('index'),dict(complete=True,rows=int(len(ph)),by_type=ph.type.value_counts().to_dict(),by_source=ph.source.value_counts().to_dict(),by_lang=ph.groupby(['type','lang']).size().reset_index().values.tolist(),views_by_caption_language=v.lang.value_counts().to_dict(),objects=int(ph.object.nunique()),norm_groups=len(ng),seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('index',len(ph),ph.type.value_counts().to_dict(),f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------------- translate
def embed_phrases(phrases,batch=256):
    """multilingual-e5-large embeddings ("query:" prefix, mean pooling, L2-normalized); GPU 1 when free, else CPU."""
    import torch
    from transformers import AutoTokenizer,AutoModel
    name='intfloat/multilingual-e5-large';tok=AutoTokenizer.from_pretrained(name);mdl=AutoModel.from_pretrained(name).eval()
    dev='cuda:1' if torch.cuda.is_available() and torch.cuda.device_count()>1 else ('cuda:0' if torch.cuda.is_available() else 'cpu');mdl.to(dev);out=[]
    with torch.no_grad():
        for i in range(0,len(phrases),batch):
            b=tok(['query: '+p for p in phrases[i:i+batch]],padding=True,truncation=True,max_length=32,return_tensors='pt').to(dev);h=mdl(**b).last_hidden_state;m=b['attention_mask'].unsqueeze(-1).float();e=(h*m).sum(1)/m.sum(1);e=torch.nn.functional.normalize(e,dim=-1);out.append(e.float().cpu().numpy())
    return np.concatenate(out),dict(model=name,device=dev,pooling='mean',prefix='query: ',max_length=32)

def translate():
    """translation_equivalence.parquet: measured cross-language phrase pairs — A attested in the source files; B image-mediated
    (a non-English caption term and an English term of a second caption model on the same photographs) confirmed by the
    embedding channel; B- image-mediated only (co-use, listed, never merged); C multilingual-embedding mutual nearest
    neighbours above a threshold calibrated on the attested pairs. A term's language is its majority caption language over
    every store (the caption-level tag alone marks English words in German-tagged captions as German)."""
    if done('translate'):print('translate done');return
    t0=time.time();ph=pd.read_parquet(OUT/'phrases.parquet');rows=[];bare=lambda p:p.split(' [')[0]
    # A — attested
    leg=json.loads((OUT/'legend_names.json').read_text())
    for layer,d in leg.items():
        for cat,nm in d['names'].items():
            for l,alt in d.get('alt_forms',{}).get(cat,{}).items():
                if alt and alt!=nm:rows.append(dict(phrase_a=nm,lang_a='de',phrase_b=alt,lang_b=l,channel='A_attested',stat=1.0,n=1,tier='A',source=f'legend_names.json {layer} {cat}',restricted=d.get('restricted',False)))
    # term language over every gemma4 caption store (majority of caption tags per term)
    cnt=defaultdict(lambda:defaultdict(int))
    for cache in [CC/'caption_terms_cache.parquet']+[st/'caption_terms_cache.parquet' for st in STORES.values()]:
        if not cache.exists():continue
        t=pd.read_parquet(cache,columns=['model','lang','terms']);t=t[t.model=='gemma4']
        for ts,l in zip(t.terms,t.lang):
            for u in set(ts):cnt[u][l]+=1
    tlang={u:max(d.items(),key=lambda x:x[1])[0] for u,d in cnt.items()}
    # B — image-mediated: gemma4 non-English-tagged captions vs English captions of molmo2 / qwen3.5 on the same image or parent
    pairs=[]
    def collect(g,others,key):
        o=others.groupby(key).terms.apply(lambda ts:set().union(*[set(x) for x in ts]))
        for k,ts in zip(g[key],g.terms):
            if k in o.index:pairs.append((set(ts),o.loc[k]))
    main=CC/'caption_terms_cache.parquet'
    if main.exists():
        df=pd.read_parquet(main);g=df[(df.model=='gemma4')&(df.lang!='en')];o=df[df.model.isin(['molmo2','qwen35'])&(df.lang=='en')];collect(g,o,'image_uid')
    comb=CC/'targeted/exterior_v1/combined_parent_terms/caption_terms_cache.parquet'
    if comb.exists():
        c=pd.read_parquet(comb).rename(columns={'global_index':'original_global_index'})
        ex=pd.read_parquet(STORES['existing']/'caption_terms_cache.parquet',columns=['image_uid','model','lang']);ex=ex[ex.model=='gemma4'];vw=pd.read_parquet(STORES['existing']/'views.parquet',columns=['image_uid','global_index']);ex=ex.merge(vw,on='image_uid');ne=ex[ex.lang!='en'].drop_duplicates('global_index').set_index('global_index').lang
        g=c[(c.model=='gemma4')&c.original_global_index.isin(ne.index)];o=c[c.model=='molmo2'];collect(g,o,'original_global_index')
    tot=len(pairs);nonen=defaultdict(lambda:defaultdict(int));cu=defaultdict(int);base=defaultdict(int)
    en_vocab=set()
    for ts,en in pairs:en_vocab|=en
    en_words=set(w for t in en_vocab for w in t.split())
    def artefact(u):
        """English word, or a truncated stem of an English word (spaCy de/fr pipelines on mis-tagged English captions)."""
        stems={u,u[:-1] if u.endswith('s') else u,u[:-2] if u.endswith(('es','ed')) else u,u[:-3] if u.endswith('ing') else u}
        return bool(stems&en_vocab) or bool(stems&en_words) or any(w.startswith(u) and len(w)-len(u)<=3 for w in en_words if len(u)>=3)
    artefacts=set()
    for ts,en in pairs:
        for e in en:base[e]+=1
        for u in ts:
            if tlang.get(u,'en')=='en':continue   # only terms whose majority language is not English
            if artefact(u):artefacts.add(u);continue
            cu[u]+=1
            for e in en:nonen[u][e]+=1
    brows=[]
    for u,d in nonen.items():
        if cu[u]<5:continue
        for e,k in d.items():
            if k<3:continue
            p_given=k/cu[u];p_else=(base[e]-k)/max(tot-cu[u],1);lift=(p_given+1e-3)/(p_else+1e-3)
            if lift>=3:brows.append(dict(phrase_a=u,lang_a=tlang[u],phrase_b=e,lang_b='en',channel='B_image_mediated',stat=float(lift),n=int(k),tier='B-',source=f'same photographs: gemma4 {tlang[u]} caption vs molmo2/qwen3.5 English caption ({cu[u]} captions with the term)',restricted=False))
    # C — multilingual embedding on bare phrases; threshold = 5th percentile of the attested pairs, floored at the random 99th percentile
    P=ph[['phrase','lang','type']].copy();P['phrase']=P.phrase.map(bare);P=P[(P.lang=='en')|((P.lang.isin(['de','fr','it']))&(P.type!='V'))][['phrase','lang']].drop_duplicates()   # caption terms tagged non-English are mostly extractor artefacts; the German / French / Italian side is the legends, items and indicators
    extra=pd.DataFrame([(r['phrase_b'],r['lang_b']) for r in rows]+[(r['phrase_a'],r['lang_a']) for r in brows]+[(r['phrase_b'],'en') for r in brows],columns=['phrase','lang']);P=pd.concat([P,extra]).drop_duplicates().reset_index(drop=True)
    E,meta=embed_phrases(P.phrase.tolist());idx={(p,l):i for i,(p,l) in enumerate(zip(P.phrase,P.lang))}
    att=[(idx[(r['phrase_a'],'de')],idx[(r['phrase_b'],r['lang_b'])]) for r in rows if (r['phrase_a'],'de') in idx and (r['phrase_b'],r['lang_b']) in idx]
    cos_att=np.array([float(E[a]@E[b]) for a,b in att]);rng=np.random.default_rng(SEED);cos_rand=np.array([float(E[a]@E[b]) for a,b in zip(rng.integers(0,len(P),5000),rng.integers(0,len(P),5000))])
    thr=max(float(np.percentile(cos_att,5)) if len(cos_att)>=10 else 0.9,float(np.percentile(cos_rand,99)))
    for r in brows:
        a_,b_=idx.get((r['phrase_a'],r['lang_a'])),idx.get((r['phrase_b'],'en'));c_=float(E[a_]@E[b_]) if a_ is not None and b_ is not None else np.nan
        r['embedding_cos']=c_
        if np.isfinite(c_) and c_>=thr:r['tier']='B'
    rows+=brows
    en_ix=np.flatnonzero((P.lang=='en').to_numpy());ne_ix=np.flatnonzero((P.lang!='en').to_numpy());sims=E[ne_ix]@E[en_ix].T
    top_ne=np.argsort(-sims,axis=1)[:,:3];top_en=np.argsort(-sims,axis=0)[:3,:]
    for a_ in range(len(ne_ix)):
        for b_ in top_ne[a_]:
            c_=float(sims[a_,b_])
            if c_>=thr and a_ in top_en[:,b_]:rows.append(dict(phrase_a=P.phrase.iloc[ne_ix[a_]],lang_a=P.lang.iloc[ne_ix[a_]],phrase_b=P.phrase.iloc[en_ix[b_]],lang_b='en',channel='C_embedding',stat=c_,n=0,tier='C',source=meta['model']+' (mutual top-3)',restricted=False))
    te=pd.DataFrame(rows);te.to_parquet(OUT/'translation_equivalence.parquet',index=False)
    keys={};pairs_=[]
    def kid(p,l):
        k=(p,l)
        if k not in keys:keys[k]=len(keys)
        return keys[k]
    for r in te[te.tier.isin(['A','B'])].itertuples():pairs_.append((kid(r.phrase_a,r.lang_a),kid(r.phrase_b,r.lang_b)))
    inv={v:k for k,v in keys.items()};sets=[[f'{inv[i][1]}: {inv[i][0]}' for i in g] for g in uf_groups(len(keys),pairs_) if len(g)>1]
    (OUT/'translation_sets.json').write_text(json.dumps(dict(sets=sets,n_sets=len(sets)),ensure_ascii=False,indent=0))
    M.save(receipt('translate'),dict(complete=True,rows=int(len(te)),by_tier=te.tier.value_counts().to_dict(),by_channel=te.channel.value_counts().to_dict(),image_pairs_captions=tot,nonenglish_terms_with_5_captions=int(sum(1 for k,c_ in cu.items() if c_>=5)),caption_terms_tagged_nonenglish_but_english_artefacts=sorted(artefacts)[:200],n_artefacts=len(artefacts),embedding=meta,calibration=dict(attested_pairs=len(cos_att),threshold=thr,cos_attested_p5=(float(np.percentile(cos_att,5)) if len(cos_att) else None),cos_attested_median=(float(np.median(cos_att)) if len(cos_att) else None),cos_random_median=float(np.median(cos_rand)),cos_random_p99=float(np.percentile(cos_rand,99))),sets=len(sets),seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('translate',len(te),te.tier.value_counts().to_dict(),'threshold',round(thr,3),'sets',len(sets),f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------------- converge
def converge():
    """Group the V phrases of every object into candidate concepts (normalization; head-token match; caption co-occurrence lift ≥ 2
    with ≥ 10 joint views), attach replication (split-half, sources, molmo2 model replicate on parents), channel agreement (M/E/P/Y/G
    phrases on the same object) and the naming status column."""
    if done('converge'):print('converge done');return
    t0=time.time();ph=pd.read_parquet(OUT/'phrases.parquet');v=pd.read_parquet(OUT/'views.parquet');sc=np.load(OUT/'views_scores.npy').astype(np.float32);vl=view_langs();vlang=v.image_uid.map(vl).fillna('en').to_numpy()
    te=pd.read_parquet(OUT/'translation_equivalence.parquet') if (OUT/'translation_equivalence.parquet').exists() else pd.DataFrame(columns=['phrase_a','lang_a','phrase_b','lang_b','tier','stat'])
    eqAB=set();eqC=set()
    for r in te.itertuples():
        if r.tier not in ('A','B','C'):continue   # B- (image co-use only) is listed, never merged
        (eqAB if r.tier in ('A','B') else eqC).add((r.phrase_a,r.phrase_b));(eqAB if r.tier in ('A','B') else eqC).add((r.phrase_b,r.phrase_a))
    def equivalents(p,lang,cands):
        """English caption phrases among cands equivalent to p (tier A/B, or C on the same object)."""
        out=[]
        for q in cands:
            if (p,q) in eqAB:out.append(f'{q} [A/B]')
            elif (p,q) in eqC:out.append(f'{q} [C+object]')
        return out
    dirs=pd.read_parquet(DA/'directions.parquet').set_index('direction');vocab_all=sorted(set(ph[ph.type=='V'].phrase));has=has_matrix(v.terms,vocab_all);tix={t:i for i,t in enumerate(vocab_all)}
    if not (OUT/'phrase_embeddings.npz').exists():
        Ev,meta_=embed_phrases(vocab_all);np.savez(OUT/'phrase_embeddings.npz',phrases=np.array(vocab_all,dtype=object),E=Ev.astype(np.float32),meta=json.dumps(meta_))
    z_=np.load(OUT/'phrase_embeddings.npz',allow_pickle=True);emb={p_:e_ for p_,e_ in zip(z_['phrases'],z_['E'])};thr=json.loads(receipt('translate').read_text())['calibration']['threshold'] if receipt('translate').exists() else 0.87
    W=None
    if (OUT/'window_atoms.npz').exists():
        import scipy.sparse as sp
        W=sp.load_npz(OUT/'window_atoms.npz').tocsc();wdf=pd.read_parquet(OUT/'windows.parquet');whas=has_matrix(wdf.terms,vocab_all);wblock=wdf.block.to_numpy();whalf=(wblock%2==0);wsrc=wdf.source.to_numpy()
    def atom_replication(atom,phr):
        """Split-half agreement and per-source lifts of the phrases' presence in windows firing the atom vs not."""
        if W is None:return None,None,None
        fire=np.asarray(W[:,atom].todense()).ravel()>0;js=[tix[p] for p in phr if p in tix]
        if not js or fire.sum()<20:return None,None,None
        anyp=whas[:,js].any(1)
        def lift(m):
            a=anyp[fire&m].mean() if (fire&m).sum()>=10 else np.nan;b=anyp[~fire&m].mean() if (~fire&m).sum()>=10 else np.nan;return (a+1e-3)/(b+1e-3) if np.isfinite(a) and np.isfinite(b) else np.nan
        lA,lB=lift(whalf),lift(~whalf);sh=bool(np.isfinite(lA) and np.isfinite(lB) and lA>1.5 and lB>1.5)
        per={};agree=0;with_data=0
        for s_ in np.unique(wsrc):
            l_=lift(wsrc==s_)
            if np.isfinite(l_):per[str(s_)]=round(float(l_),2);with_data+=1;agree+=int(l_>1)
        return sh,agree,with_data
    cp=pd.read_parquet(OUT/'parents_terms.parquet');ps=np.load(OUT/'parents_scores.npy').astype(np.float32);cpm=cp[cp.model=='molmo2'].reset_index();hm=has_matrix(cpm.terms,vocab_all);psm=ps[cpm['index'].to_numpy()]
    cpg=cp[cp.model=='gemma4'].reset_index();hg=has_matrix(cpg.terms,vocab_all);psg=ps[cpg['index'].to_numpy()]
    concepts=[];cphr=[];atom_wording={};da_atoms={}
    for d_ in range(1,R+1):
        f_=DA/'per_direction'/f'd{d_:03d}.json'
        if f_.exists():da_atoms[d_]=[(int(x['atom']),float(x['loading'])) for x in json.loads(f_.read_text())['atoms']]
    reg5=v['region_h5_K10'].to_numpy();wreg5=wdf['region_h5_K10'].to_numpy() if W is not None else None
    def geography(sel,base,labels):
        """Top-3 regions (5-km / K = 10 map) among the selected views vs the base: share and lift."""
        if sel.sum()<10:return ''
        u=np.unique(labels[labels>=0]);out=[]
        for k in u:
            a=(labels[sel]==k).mean();b=(labels[base]==k).mean() if base.sum() else 0
            out.append((a,k,(a+1e-3)/(b+1e-3)))
        return ' · '.join(f'r_h5_K10_{int(k)} {a:.2f} (×{l:.1f})' for a,k,l in sorted(out,reverse=True)[:3])
    def object_mask(obj):
        if obj.startswith('d'):
            d=int(obj[1:-1]);s=sc[:,d-1];return (s>=dirs.loc[d,'q90']) if obj.endswith('+') else (s<=dirs.loc[d,'q10'])
        if obj.startswith('r_'):
            name,k=obj[2:].rsplit('_',1);return v[f'region_{name}'].to_numpy()==int(k)
        return None
    def replicate(obj,phr,H,PS):
        """Lift of the phrases' presence in the object's top vs bottom decile (directions) on a parent-level caption store."""
        if not obj.startswith('d'):return None,None
        d=int(obj[1:-1]);s=PS[:,d-1];top=(s>=dirs.loc[d,'q90']) if obj.endswith('+') else (s<=dirs.loc[d,'q10']);bot=(s<=dirs.loc[d,'q10']) if obj.endswith('+') else (s>=dirs.loc[d,'q90'])
        js=[tix[p] for p in phr if p in tix]
        if not js or top.sum()<MIN_N or bot.sum()<MIN_N:return None,None
        any_=H[:,js].any(1);pt=any_[top].mean();pb=any_[bot].mean();return float((pt+1e-3)/(pb+1e-3)),int(any_[top].sum())
    for obj,g in ph.groupby('object'):
        V=g[(g.type=='V')&(g.lift.notna())&(g.ci_lo>1)].sort_values('lift',ascending=False)
        others=g[g.type!='V']
        if len(V)==0:
            concepts.append(dict(object=obj,object_kind=g.object_kind.iloc[0],concept_id=f'{obj}#0',wording='',lang='',per_language='{}',equivalents_E='',equivalents_P='',equivalents_Y='',phrases='',n_phrases=0,max_lift=None,support=int(g.support.max()) if len(g) else 0,split_half=None,sources_agree=None,sources_with_data=None,model_replicate_lift=None,model_replicate_n=None,gemma_parent_lift=None,dinotxt_agrees=None,geography='',contributing_atoms='',counterexample_share=None,missing_share=None,
                                 E=' · '.join(others[others.type=='E'].phrase.head(6)),P=' · '.join(f'{r.phrase} ({r.note.split(";")[0][:22]})' for r in others[others.type=='P'].head(6).itertuples()),Y=' · '.join(others[others.type=='Y'].phrase.head(6)),G=' · '.join(others[others.type=='G'].phrase.head(6)),M='',restricted=bool(others.restricted.any()),naming='unresolved',reason='no reproducible visual phrase'));continue
        phr=list(V.phrase);idx={p:i for i,p in enumerate(phr)};pairs=[]
        Em=np.stack([emb[p] for p in phr]) if all(p in emb for p in phr) else None;S_=Em@Em.T if Em is not None else None
        if S_ is not None:np.fill_diagonal(S_,-1)
        top3=np.argsort(-S_,axis=1)[:,:3] if S_ is not None else None
        for i,p in enumerate(phr):
            for j in range(i+1,len(phr)):
                q=phr[j]
                if V.lang.iloc[i]!=V.lang.iloc[j]:
                    if (p,q) in eqAB or (p,q) in eqC:pairs.append((i,j))   # measured translation equivalence (A/B anywhere; C only on the same object, which this is)
                    continue
                if V.norm.iloc[i]==V.norm.iloc[j] or (head(p,V.lang.iloc[i])==head(q,V.lang.iloc[j]) and (p.endswith(q) or q.endswith(p))):pairs.append((i,j));continue
                if S_ is not None and S_[i,j]>=thr and (j in top3[i]) and (i in top3[j]):pairs.append((i,j))   # same visible content: calibrated multilingual-embedding mutual neighbours (scene co-occurrence over-merges)
        mask=object_mask(obj)
        groups=uf_groups(len(phr),pairs)
        for gi,grp in enumerate(sorted(groups,key=lambda x:-V.lift.iloc[x].max())):
            rows=V.iloc[grp];wording=rows.sort_values('n_in',ascending=False).phrase.iloc[0];phrases=list(rows.phrase)
            sh=bool(rows.split_half_agree.fillna(False).any());per=[json.loads(x) for x in rows.per_source];nsrc=defaultdict(list)
            for pdict in per:
                for s_,val in pdict.items():
                    if val is not None:nsrc[s_].append(val)
            with_data=len(nsrc);agree=sum(1 for s_,vals in nsrc.items() if max(vals)>1)
            mr,mn=replicate(obj,phrases,hm,psm);gr,_=replicate(obj,phrases,hg,psg)
            per_lang={}   # association within each caption language (≥ 20 views on both sides), else "no data"
            if mask is not None:
                js_=[tix[p] for p in phrases if p in tix];anyl=has[:,js_].any(1) if js_ else np.zeros(len(v),bool)
                if obj.startswith('d'):
                    d_=int(obj[1:-1]);s_=sc[:,d_-1];outm=(s_<=dirs.loc[d_,'q10']) if obj.endswith('+') else (s_>=dirs.loc[d_,'q90'])
                else:outm=~mask&(v[f'region_{obj[2:].rsplit("_",1)[0]}'].to_numpy()>=0)
                for l_ in ('en','de','fr','it'):
                    ml=vlang==l_
                    if (mask&ml).sum()>=MIN_N and (outm&ml).sum()>=MIN_N:
                        pi=anyl[mask&ml].mean();po=anyl[outm&ml].mean();per_lang[l_]=None if pi==0 and po==0 else round(float((pi+1e-3)/(po+1e-3)),2)
                    else:per_lang[l_]='no data'
            langs=sorted(set(rows.lang))
            en_phr=[p for p in phrases if p in tix]
            other_eq={t_:' · '.join(f"{r_.phrase} ≡ {', '.join(equivalents(r_.phrase.split(' [')[0],r_.lang,en_phr))}" for r_ in others[others.type==t_].itertuples() if equivalents(r_.phrase.split(' [')[0],r_.lang,en_phr)) for t_ in ('E','P','Y')}
            cx=None;miss=None
            if mask is not None and mask.sum()>=MIN_N and obj.startswith('d'):
                js=[tix[p] for p in phrases if p in tix];any_=has[:,js].any(1);d=int(obj[1:-1]);s=sc[:,d-1];opp=(s<=dirs.loc[d,'q10']) if obj.endswith('+') else (s>=dirs.loc[d,'q90'])
                cx=float(any_[opp].mean()/max(any_[mask].mean(),1e-9));miss=float(1-any_[mask].mean())
            elif mask is not None and mask.sum()>=MIN_N:
                js=[tix[p] for p in phrases if p in tix];any_=has[:,js].any(1);cx=float(any_[~mask].mean()/max(any_[mask].mean(),1e-9));miss=float(1-any_[mask].mean())
            generic=all(len(p.split())==1 and p in ('sky','tree','white','line','grey','gray','green','blue','area','road','building','light','background','image','photo','scene','view') for p in phrases)
            total_n=int(rows.n_in.sum())
            mB=g[g.type=='M'];mn_={x for x in mB.norm};rep_=(any((r_.norm in mn_) or any((r_.phrase in emb and q_ in emb and float(emb[r_.phrase]@emb[q_])>=thr) for q_ in mB.phrase) for r_ in rows.itertuples()) if len(mB) else None)
            geo='';contrib=''
            if obj.startswith('a') and W is not None:
                fire=np.asarray(W[:,int(obj[1:])].todense()).ravel()>0;js_=[tix[p] for p in phrases if p in tix];anyw=whas[:,js_].any(1) if js_ else np.zeros(len(wdf),bool);geo=geography(fire&anyw,fire,wreg5)
            elif mask is not None:
                js_=[tix[p] for p in phrases if p in tix];anyv=has[:,js_].any(1) if js_ else np.zeros(len(v),bool);geo=geography(mask&anyv,mask,reg5)
            if obj.startswith('d'):
                d_=int(obj[1:-1]);sgn=1 if obj.endswith('+') else -1;cands=[(a_,l_) for a_,l_ in da_atoms.get(d_,[]) if l_*sgn>0][:5]
                contrib=' · '.join(f'a{a_} ({l_:+.2f}) {atom_wording.get(f"a{a_}","")}'.strip() for a_,l_ in cands)
            if obj.startswith('a'):
                # atoms: window-term interval; replication across spatial halves and capture sources of the windows; DINO.txt agreement as a column
                sh,agree,with_data=atom_replication(int(obj[1:]),phrases)
                strong=float(rows.ci_lo.max())>2 and int(rows.n_in.max())>=20
                if strong and sh and (agree or 0)>=2 and not generic:naming='named'
                elif strong or sh:naming='qualified'
                else:naming='unresolved'
                reason=('generic phrases' if generic else '')+('' if strong else '; interval near 1 or < 20 windows')+('' if sh else '; no split-half agreement')+(f'; sources agreeing {agree}/{with_data}' if (agree or 0)<2 else '')+('; DINO.txt agrees' if rep_ else '; DINO.txt differs')
                mr=None;frame_rep=rep_
                if gi==0 and naming in ('named','qualified'):atom_wording[obj]=wording
            else:
                frame_rep=rep_
                if (len(phrases)>=2 or total_n>=100) and sh and agree>=2 and (cx is None or cx<1/3) and not generic and (mr is None or mr>1):naming='named'
                elif sh or (mr is not None and mr>1):naming='qualified'
                else:naming='unresolved'
                reason=('generic phrases' if generic else '')+('; no split-half agreement' if not sh else '')+(f'; counterexample share {cx:.2f}' if cx is not None and cx>=1/3 else '')+(f'; molmo2 replicate {mr:.2f}' if mr is not None and mr<=1 else '')+(f'; sources agreeing {agree}/{with_data}' if agree<2 else '')
            cid=f'{obj}#{gi}';concepts.append(dict(object=obj,object_kind=rows.object_kind.iloc[0],concept_id=cid,wording=wording,lang='/'.join(langs),per_language=json.dumps(per_lang),equivalents_E=other_eq['E'],equivalents_P=other_eq['P'],equivalents_Y=other_eq['Y'],phrases=' | '.join(phrases),n_phrases=len(phrases),max_lift=float(rows.lift.max()),support=int(rows.support.max()),split_half=sh,sources_agree=agree,sources_with_data=with_data,model_replicate_lift=mr,model_replicate_n=mn,gemma_parent_lift=gr,dinotxt_agrees=frame_rep,geography=geo,contributing_atoms=contrib,counterexample_share=cx,missing_share=miss,
                E=' · '.join(others[others.type=='E'].phrase.head(6)),P=' · '.join(f'{r.phrase} ({r.note.split(";")[0][:22]})' for r in others[others.type=='P'].head(6).itertuples()),Y=' · '.join(others[others.type=='Y'].phrase.head(6)),G=' · '.join(others[others.type=='G'].phrase.head(6)),M=' · '.join(others[others.type=='M'].phrase.head(8)),restricted=bool(others.restricted.any()),naming=naming,reason=reason.strip('; ')))
            for r in rows.itertuples():cphr.append(dict(concept_id=cid,phrase_id=int(r.phrase_id),phrase=r.phrase,lift=r.lift,ci_lo=r.ci_lo,ci_hi=r.ci_hi,n_in=r.n_in,split_half_agree=r.split_half_agree,source=r.source))
    c=pd.DataFrame(concepts);c.to_parquet(OUT/'concepts.parquet',index=False);pd.DataFrame(cphr).to_parquet(OUT/'concept_phrases.parquet',index=False)
    M.save(receipt('converge'),dict(complete=True,concepts=int(len(c)),by_naming=c.naming.value_counts().to_dict(),by_kind_naming=c.groupby(['object_kind','naming']).size().reset_index().values.tolist(),objects=int(c.object.nunique()),seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('converge',len(c),c.naming.value_counts().to_dict(),f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------------- photos
def photos():
    """Supporting and counterexample photographs per concept (direction poles and regions: release views; atoms: p2 windows)."""
    if done('photos'):print('photos done');return
    from PIL import Image
    t0=time.time();c=pd.read_parquet(OUT/'concepts.parquet');v=pd.read_parquet(OUT/'views.parquet');sc=np.load(OUT/'views_scores.npy').astype(np.float32);dirs=pd.read_parquet(DA/'directions.parquet').set_index('direction')
    (OUT/'photos').mkdir(exist_ok=True);rows=[];termsets=[set(t) for t in v.terms]
    def thumb(src,dst):
        if dst.exists():return True
        try:
            im=Image.open(src);im.thumbnail((360,360));im.convert('RGB').save(dst,quality=80);return True
        except Exception:return False
    if (OUT/'window_atoms.npz').exists():
        import scipy.sparse as sp
        W=sp.load_npz(OUT/'window_atoms.npz').tocsc();wdf=pd.read_parquet(OUT/'windows.parquet');wsets=[set(t) for t in wdf.terms]
        for r in c[(c.n_phrases>0)&(c.object_kind=='atom')].itertuples():
            phr=set(r.phrases.split(' | '));fire=np.asarray(W[:,int(r.object[1:])].todense()).ravel()>0;hasp=np.array([bool(ts&phr) for ts in wsets])
            sup=np.flatnonzero(fire&hasp)[:4];cx=np.flatnonzero(~fire&hasp)[:2];miss=np.flatnonzero(fire&~hasp)[:2]
            for kind,ids in (('support',sup),('counterexample',cx),('missing_mention',miss)):
                for i in ids:
                    uid=wdf.image_uid.iloc[i];dst=OUT/'photos'/f'{uid}.jpg';ok=thumb(Path(wdf.image_path.iloc[i]),dst)
                    rows.append(dict(concept_id=r.concept_id,kind=kind,image_uid=uid,original_global_index=int(wdf.original_global_index.iloc[i]),source=wdf.source.iloc[i],score=None,file=(f'photos/{uid}.jpg' if ok else None),terms_hit=' | '.join(sorted(wsets[i]&phr))))
    for r in c[(c.n_phrases>0)&(c.object_kind!='atom')].itertuples():
        phr=set(r.phrases.split(' | '));hasp=np.array([bool(ts&phr) for ts in termsets])
        if r.object.startswith('d'):
            d=int(r.object[1:-1]);s=sc[:,d-1];pos=r.object.endswith('+');mask=(s>=dirs.loc[d,'q90']) if pos else (s<=dirs.loc[d,'q10']);opp=(s<=dirs.loc[d,'q10']) if pos else (s>=dirs.loc[d,'q90']);order=np.argsort(-s if pos else s)
        else:
            name,k=r.object[2:].rsplit('_',1);mask=v[f'region_{name}'].to_numpy()==int(k);opp=~mask&(v[f'region_{name}'].to_numpy()>=0);order=np.arange(len(v))
        sup=[i for i in order if mask[i] and hasp[i]][:4];cx=[i for i in order[::-1] if opp[i] and hasp[i]][:2];miss=[i for i in order if mask[i] and not hasp[i]][:2]
        for kind,ids in (('support',sup),('counterexample',cx),('missing_mention',miss)):
            for i in ids:
                uid=v.image_uid.iloc[i];dst=OUT/'photos'/f'{uid}.jpg';ok=thumb(Path(v.image_path.iloc[i]),dst)
                rows.append(dict(concept_id=r.concept_id,kind=kind,image_uid=uid,original_global_index=int(v.original_global_index.iloc[i]),source=v.source.iloc[i],score=float(sc[i,int(r.object[1:-1])-1]) if r.object.startswith('d') else None,file=(f'photos/{uid}.jpg' if ok else None),terms_hit=' | '.join(sorted(termsets[i]&phr))))
    pd.DataFrame(rows).to_parquet(OUT/'concept_photos.parquet',index=False)
    M.save(receipt('photos'),dict(complete=True,rows=len(rows),files=len(list((OUT/'photos').glob('*.jpg'))),seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('photos',len(rows),f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------------- render
CSS='body{font-family:sans-serif;background:#111;color:#ddd;max-width:1700px;margin:auto;padding:8px} td,th{padding:2px 6px;font-size:11px;border:1px solid #333;vertical-align:top} table{border-collapse:collapse} a{color:#9cf} .named{color:#9f9} .qualified{color:#fd9} .unresolved{color:#f99} .restricted{color:#f6c;font-weight:bold} img{margin:2px} .card{display:inline-block;width:190px;font-size:10px;vertical-align:top}'
def esc(s):return str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
def render():
    t0=time.time();c=pd.read_parquet(OUT/'concepts.parquet');ph=pd.read_parquet(OUT/'phrases.parquet');cp=pd.read_parquet(OUT/'concept_phrases.parquet');pp=pd.read_parquet(OUT/'concept_photos.parquet') if (OUT/'concept_photos.parquet').exists() else pd.DataFrame(columns=['concept_id'])
    inv=json.loads((OUT/'evidence_sources.json').read_text()) if (OUT/'evidence_sources.json').exists() else {}
    (OUT/'objects').mkdir(exist_ok=True);summ=c.groupby(['object_kind','naming']).size().unstack(fill_value=0)
    html=[f'<html><head><meta charset="utf-8"><title>concept atlas</title><style>{CSS}</style></head><body><h1>Concept atlas: measured phrases per direction pole, region and atom, by evidence type</h1>',
          '<p>Evidence types are never interchangeable votes: <b>V</b> visual description (image captions, arm Ø, verbatim extractor terms), <b>M</b> model-based language (DINO.txt), <b>P</b> resident perception (LABES 2020 items, municipal shares), <b>E</b> expert classification (typology legends), <b>Y</b> indicator language (LABES indicators), <b>G</b> named geographic covariates. <b>Languages:</b> every phrase carries the language its source recorded (caption language from the extractor\'s detection, about 98 % English, the rest German / French / Italian; legends and survey items German with the files\' official French / Italian forms as alternative forms). Translation equivalence is measured, never asserted: tier A = attested in a source file, tier B = image-mediated (a non-English caption term and an English term of a second caption model on the same photographs), tier B- = image co-use without embedding agreement (listed, never merged), tier C = multilingual text-embedding mutual nearest neighbours above a threshold calibrated on the attested pairs; concepts merge across languages on A / B, and on C only on the same object; the German legend, item and indicator phrases list their English caption equivalents on the same object (columns E ≡, P ≡, Y ≡). A phrase absent from a caption is missing evidence, not absence. Naming status is a column, not a filter: <span class="named">named</span> = ≥ 2 verbatim visual phrases (or one with ≥ 100 occurrences) agreeing in both spatial halves and ≥ 2 capture sources, counterexample share below one third, molmo2 replicate above 1; <span class="qualified">qualified</span> = replicates but generic or single-channel; <span class="unresolved">unresolved</span> otherwise (reason given). <span class="restricted">Zug material is preliminary and non-public (internal).</span></p>',
          '<h2>Summary</h2>'+summ.to_html(border=0)]
    if inv:html.append('<h2>Evidence sources</h2><table><tr><th>source</th><th>type</th><th>coverage</th><th>relation to images / geography</th><th>independence</th><th>restrictions</th></tr>'+''.join(f'<tr><td>{esc(k)}</td><td>{esc(x.get("type"))}</td><td>{esc(x.get("coverage"))}</td><td>{esc(x.get("relation"))}</td><td>{esc(x.get("independence"))}</td><td>{esc(x.get("restrictions",""))}</td></tr>' for k,x in inv.items())+'</table>')
    for kind,title in (('direction_pole','Direction poles (256 leading exact directions, both poles)'),('region','Regions (1-km ladder maps 5 km / K = 10 and 2 km / K = 20)'),('atom','Atoms with window terms')):
        sub=c[c.object_kind==kind];html.append(f'<h2>{title}: {len(sub)} concepts on {sub.object.nunique()} objects</h2><table><tr><th>object</th><th>concept</th><th>wording</th><th>lang</th><th>status</th><th>verbatim phrases</th><th>per language</th><th>E ≡ / P ≡ / Y ≡ (translation-equivalent on this object)</th><th>max lift</th><th>split-half</th><th>sources agree</th><th>molmo2 replicate / DINO.txt agrees</th><th>counterex. share</th><th>missing share</th><th>geography (5-km map: share, ×lift)</th><th>contributing atoms (signed loading, atom wording)</th><th>M (DINO.txt)</th><th>E</th><th>P</th><th>Y</th></tr>')
        for r in sub.sort_values(['object','concept_id']).itertuples():
            html.append(f'<tr><td><a href="objects/{esc(r.object)}.html">{esc(r.object)}</a></td><td>{esc(r.concept_id)}</td><td><b>{esc(r.wording)}</b></td><td>{esc(r.lang)}</td><td class="{r.naming}">{r.naming}{(" — "+esc(r.reason)) if r.reason else ""}</td><td>{esc(r.phrases)[:160]}</td><td>{esc(r.per_language)[:90]}</td><td>{esc(" ; ".join(x for x in (r.equivalents_E,r.equivalents_P,r.equivalents_Y) if x))[:200]}</td><td>{"" if r.max_lift is None or pd.isna(r.max_lift) else f"{r.max_lift:.1f}"}</td><td>{r.split_half}</td><td>{r.sources_agree}/{r.sources_with_data}</td><td>{"" if r.model_replicate_lift is None or pd.isna(r.model_replicate_lift) else f"{r.model_replicate_lift:.2f} (n {int(r.model_replicate_n)})"}{"" if getattr(r,"dinotxt_agrees",None) is None or pd.isna(r.dinotxt_agrees) else (" DINO.txt agrees" if r.dinotxt_agrees else " DINO.txt differs")}</td><td>{"" if r.counterexample_share is None or pd.isna(r.counterexample_share) else f"{r.counterexample_share:.2f}"}</td><td>{"" if r.missing_share is None or pd.isna(r.missing_share) else f"{r.missing_share:.2f}"}</td><td>{esc(getattr(r,"geography",""))[:90]}</td><td>{esc(getattr(r,"contributing_atoms",""))[:140]}</td><td>{esc(getattr(r,"M",""))[:120]}</td><td>{esc(r.E)[:120]}{" <span class=restricted>[incl. restricted]</span>" if r.restricted else ""}</td><td>{esc(r.P)[:120]}</td><td>{esc(r.Y)[:120]}</td></tr>')
        html.append('</table>')
    if (OUT/'translation_equivalence.parquet').exists():
        te=pd.read_parquet(OUT/'translation_equivalence.parquet');tr=json.loads(receipt('translate').read_text())
        html.append(f'<h2>Translation equivalence (measured): {len(te)} pairs — {te.channel.value_counts().to_dict()}; embedding threshold {tr["calibration"]["threshold"]:.3f} (5th percentile of {tr["calibration"]["attested_pairs"]} attested pairs, floored at the random-pair 99th percentile {tr["calibration"]["cos_random_p99"]:.3f}; random median {tr["calibration"]["cos_random_median"]:.3f}); tiers {tr["by_tier"]}; {tr["sets"]} sets over tiers A/B</h2><table><tr><th>phrase a</th><th>lang</th><th>phrase b</th><th>lang</th><th>channel</th><th>statistic</th><th>n</th><th>tier</th><th>source</th></tr>')
        for r in te.sort_values(['tier','stat'],ascending=[True,False]).head(400).itertuples():html.append(f'<tr><td>{esc(r.phrase_a)}</td><td>{r.lang_a}</td><td>{esc(r.phrase_b)}</td><td>{r.lang_b}</td><td>{r.channel}</td><td>{r.stat:.2f}</td><td>{r.n}</td><td>{r.tier}</td><td>{esc(r.source)[:90]}{" <span class=restricted>RESTRICTED</span>" if r.restricted else ""}</td></tr>')
        html.append('</table><p>The full table is <code>translation_equivalence.parquet</code>.</p>')
    html.append('</body></html>');(OUT/'index.html').write_text('\n'.join(html))
    # object pages
    teq=defaultdict(list)
    if (OUT/'translation_equivalence.parquet').exists():
        for r in pd.read_parquet(OUT/'translation_equivalence.parquet').itertuples():
            if r.tier in ('A','B','C'):teq[r.phrase_a].append(f'{r.phrase_b} [{r.tier} {r.stat:.2f}]');teq[r.phrase_b].append(f'{r.phrase_a} [{r.tier} {r.stat:.2f}]')
    for obj,g in ph.groupby('object'):
        cc=c[c.object==obj];page=[f'<html><head><meta charset="utf-8"><title>{esc(obj)}</title><style>{CSS}</style></head><body><h1>{esc(obj)}</h1><p><a href="../index.html">atlas</a></p>']
        for r in cc.itertuples():
            page.append(f'<h2>{esc(r.concept_id)}: <b>{esc(r.wording)}</b> <span class="{r.naming}">{r.naming}</span> {esc(r.reason)}</h2><p>phrases: {esc(r.phrases)}<br>max lift {"" if pd.isna(r.max_lift) else f"{r.max_lift:.1f}"}; split-half {r.split_half}; sources agreeing {r.sources_agree}/{r.sources_with_data}; molmo2 replicate {"" if pd.isna(r.model_replicate_lift) else f"{r.model_replicate_lift:.2f}"}; gemma4 parent-store lift {"" if pd.isna(r.gemma_parent_lift) else f"{r.gemma_parent_lift:.2f}"}; DINO.txt channel agrees {getattr(r,"dinotxt_agrees",None)}; geography {esc(getattr(r,"geography",""))}; contributing atoms {esc(getattr(r,"contributing_atoms",""))}; counterexample share {"" if pd.isna(r.counterexample_share) else f"{r.counterexample_share:.2f}"}; share of object views without any phrase (missing evidence) {"" if pd.isna(r.missing_share) else f"{r.missing_share:.2f}"}</p>')
            pk=pp[pp.concept_id==r.concept_id] if len(pp) else pp
            for kind in ('support','counterexample','missing_mention'):
                q=pk[pk.kind==kind] if len(pk) else pk
                if len(q):page.append(f'<div><b>{kind}</b><br>'+''.join(f'<div class="card"><img src="../{x.file}" width="180"><br>{esc(x.image_uid)[:24]} · {esc(x.source)} · {"" if x.score is None or pd.isna(x.score) else f"{x.score:+.3f}"}<br>{esc(x.terms_hit)[:80]}</div>' for x in q.itertuples() if x.file)+'</div>')
        page.append('<h2>All phrases on this object, by evidence type</h2><table><tr><th>type</th><th>source</th><th>phrase</th><th>lang (mix)</th><th>official alt. forms</th><th>measured equivalents (any object)</th><th>norm</th><th>lift [CI]</th><th>n in / out</th><th>split-half</th><th>per source</th><th>note</th></tr>')
        for r in g.sort_values(['type','lift'],ascending=[True,False]).itertuples():
            page.append(f'<tr><td>{r.type}</td><td>{esc(r.source)}{" <span class=restricted>RESTRICTED</span>" if r.restricted else ""}</td><td>{esc(r.phrase)}</td><td>{esc(r.lang)} {esc(r.lang_mix)[:60]}</td><td>{esc(r.alt_forms)[:120] if r.alt_forms not in (None,"{}") else ""}</td><td>{esc(" · ".join(teq.get(r.phrase.split(" [")[0],[])[:6]))}</td><td>{esc(r.norm)}</td><td>{"" if pd.isna(r.lift) else f"{r.lift:.2f}"}{"" if pd.isna(r.ci_lo) else f" [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"}</td><td>{r.n_in} / {"" if r.n_out is None or pd.isna(r.n_out) else int(r.n_out)}</td><td>{r.split_half_agree}</td><td>{esc(r.per_source)[:120]}</td><td>{esc(r.note)[:160]}</td></tr>')
        page.append('</table></body></html>');(OUT/'objects'/f'{obj}.html').write_text('\n'.join(page))
    M.save(receipt('render'),dict(complete=True,objects=int(ph.object.nunique()),seconds=time.time()-t0,script_sha256=M.sha(__file__)));print('rendered',ph.object.nunique(),'objects',f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------------- battery
def battery():
    assert norm_phrase('Metal Guardrails')=='metal guardrail' and norm_phrase('grass')=='grass' and norm_phrase('high-voltage lines')=='high voltage line' and norm_phrase('moss')=='moss' and norm_phrase('Häuser','de')=='häuser' and norm_phrase('maisons','fr')=='maison'
    assert head('lush green field')=='field'
    rng=np.random.default_rng(0);has=np.zeros((400,2),bool);inside=np.zeros(400,bool);inside[:200]=True;has[:200,0]=rng.random(200)<0.5;has[200:,0]=rng.random(200)<0.1;has[:,1]=rng.random(400)<0.3
    blocks=np.arange(400)//10;l0,lo,hi,ci_,co=block_lift(has,inside,~inside,blocks,rng,boot=100);assert lo[0]>1 and l0[0]>3 and lo[1]<1<hi[1],(l0,lo,hi)
    assert sorted(map(sorted,uf_groups(5,[(0,1),(1,2),(3,4)])))==[[0,1,2],[3,4]]
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=4,script_sha256=M.sha(__file__)));print('concept battery PASS 4',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','views','atom_windows','index','translate','converge','photos','render']);a=ap.parse_args()
    dict(battery=battery,views=views,atom_windows=atom_windows,index=index,translate=translate,converge=converge,photos=photos,render=render)[a.mode]()
