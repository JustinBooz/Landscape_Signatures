#!/usr/bin/env python3
"""User-selected mapped-gallery analysis; retain every selected/excluded identity.

Uses the certified measurement functions unchanged, with an explicit gallery scope.
No redraw of the atlas sample and no national/corpus-completion claim.
"""
import argparse,gc,html,json,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline/attention_lane'),str(ROOT/'scripts/one_off')]
import scene_graph_pass as SP
from scene_graph_contract import sha_file,code_hashes,SCHEMA
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/campaign_findings_20260927/global_axis_pairs/examples'
OUT=SP.CAMP/'mapped_directional_galleries_U4E8_20260928'
RULE='U4E8'

def prepare(out):
    source=BASE/'examples.json';data=json.loads(source.read_text());records=[]
    for direction in data:
        for side in direction['sides']:
            im=side['image']
            records.append(dict(global_index=int(im['original_global_index']),image_uid=im['image_uid'],
                direction=int(direction['direction']),label=side['label'],rank=int(side['rank']),
                target_percentile=int(side['target_percentile']),actual_score=float(side['actual_score']),
                atlas_embedding_file=im['embedding_file'],atlas_sample_key=im['sample_key'],atlas_image_type=im['image_type']))
    records=pd.DataFrame(records);assert len(records)==320 and records.global_index.nunique()==320
    ledger=pd.read_parquet(SP.CAMP/f'ledger_{RULE}.parquet',filters=[('global_index','in',records.global_index.tolist())])
    candidates=records.merge(ledger,on=['global_index','image_uid'],how='left',validate='one_to_one')
    assert candidates.eligible.notna().all() and int(candidates.eligible.sum())==106
    for key in ('embedding_file','sample_key','image_type'):assert (candidates['atlas_'+key]==candidates[key]).all()
    reason_names={0:'eligible',1:'fewer than eight E cells',2:'more than four uncertain cells',3:'outside existing Swiss/STL-covered domain',4:'invalid codes'}
    candidates['eligibility_reason']=candidates.exclusion_reason.map(reason_names)
    selected=sorted(candidates.loc[candidates.eligible,'global_index'].astype(int))
    scope=dict(kind='gallery',rule=RULE,global_indices=selected,source=str(source),source_sha256=sha_file(source),
        selection='all eligible images in the frozen 320-image recently mapped directional galleries',
        candidate_count=len(candidates),excluded_count=int((~candidates.eligible).sum()),
        scientific_scope='directional-gallery conditional description; not full-corpus discovery or a production sample cap')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'scope.json').exists() and json.loads((out/'scope.json').read_text())!=scope:raise ValueError('gallery selection changed; use a new output generation')
    SP.save_json(out/'scope.json',scope)
    candidates.to_parquet(out/'candidates.parquet',index=False)
    SP.save_json(out/'selection_receipt.json',dict(complete=True,source_sha256=sha_file(source),candidates_sha256=sha_file(out/'candidates.parquet'),
        selected=len(selected),excluded=int((~candidates.eligible).sum()),reasons=candidates.eligibility_reason.value_counts().to_dict(),
        directions=sorted(candidates.direction.unique().tolist()),sources=candidates.loc[candidates.eligible,'source'].value_counts().to_dict()))
    print(json.dumps(json.loads((out/'selection_receipt.json').read_text())),flush=True)
    return candidates

def state(out,stage,**kw):SP.save_json(out/'run_status.json',dict(stage=stage,at=time.strftime('%Y-%m-%dT%H:%M:%S'),**kw))

def analyze(out):
    candidates=prepare(out);state(out,'extracting',complete=False)
    import torch
    assert os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and torch.cuda.is_available()
    CP,X,tower,moge,DR=SP.load_models(torch);W,A=SP.overlap_matrix();archive=SP.AtomArchive()
    stems=sorted({s.removesuffix('.pt') for s in candidates.loc[candidates.eligible,'embedding_file']})
    for i,stem in enumerate(stems):
        result=SP.extract_shard(stem,RULE,out,tower,CP,X,W,A,archive,torch,moge,DR)
        print(f'extract {i+1}/{len(stems)} {stem}: {result}',flush=True)
        state(out,'extracting',complete=False,shards_done=i+1,shards_expected=len(stems))
    del tower,moge,archive;gc.collect();torch.cuda.empty_cache()
    import scene_graph_words as SW
    state(out,'reference',complete=False);SW.reference(out)
    state(out,'words',complete=False);SW.words(out,'0:1000000')
    import scene_graph_assemble as SA
    state(out,'assembling',complete=False);SA.assemble(out,RULE,'0:1000000')
    from scene_graph_verify import verify
    state(out,'verifying',complete=False)
    if not verify(out,RULE,scope='gallery'):raise RuntimeError('gallery schema/coverage verification failed')
    state(out,'rendering',complete=False);render(out)

def render(out):
    import scene_graph_outline_example as R
    v=json.loads((out/'verify_complete.json').read_text())
    assert v['complete'] and v['scope']=='gallery' and not v['production_complete'] and v['code']==code_hashes()
    candidates=pd.read_parquet(out/'candidates.parquet')
    rendered=[]
    for i,r in enumerate(candidates[candidates.eligible].sort_values(['direction','label']).itertuples()):
        receipt=out/'example/outlines'/f'scene_{r.global_index}_render.json'
        if not receipt.exists():R.render(argparse.Namespace(root=str(out),scene=int(r.global_index),layers=[6,12,18,24],output=None))
        rec=json.loads(receipt.read_text());assert rec['image_uid']==r.image_uid
        for layer in (6,12,18,24):
            for ext in ('png','html'):assert (out/f'example/outlines/scene_{r.global_index}_L{layer}_outlines.{ext}').exists()
        rendered.append(int(r.global_index));state(out,'rendering',complete=False,images_done=i+1,images_expected=106)
    sections=[]
    for direction,group in candidates.groupby('direction',sort=True):
        cards=[]
        for r in group.sort_values('label').itertuples():
            title=f'{r.label} · scene {r.global_index} · {r.source}'
            if r.eligible:
                path=f'example/outlines/scene_{r.global_index}'
                links=' · '.join(f'<a href="{path}_L{L}_outlines.html">L{L}: terms, depth and relations</a>' for L in (6,12,18,24))
                body=f'<a href="{path}_L12_outlines.html"><img loading="lazy" src="{path}_L12_outlines.png"></a><p>{links}</p>'
            else:body=f'<p class="excluded">Excluded: {html.escape(r.eligibility_reason)}. E={r.E}, U={r.U}. No replacement image selected.</p>'
            cards.append(f'<article><h3>{html.escape(title)}</h3>{body}</article>')
        sections.append(f'<section id="direction-{direction}"><h2>Direction {direction} — {int(group.eligible.sum())}/20 eligible</h2>'+''.join(cards)+'</section>')
    page='''<!doctype html><meta charset="utf-8"><title>Mapped directional galleries: scene graphs</title>
<style>body{background:#161616;color:#eee;font:15px/1.5 system-ui;margin:32px auto;max-width:1800px;padding:0 24px}a{color:#ddd}article{border-top:1px solid #555;margin:24px 0;padding:8px}img{width:100%}.excluded{color:#bbb}nav a{margin-right:16px}h2{margin-top:70px}</style>
<h1>Scene graphs for the mapped directional galleries</h1>
<p>All 320 original gallery observations retained in this index: 106 analyzed, 214 excluded by the existing U≤4 / E≥8 / Swiss-domain rule. No re-selection and no full-corpus launch.</p>
<p>Original photographs · ViT-L layers 6/12/18/24 · MoGe-3 refine 1 · both DINO.txt vocabularies. Complete atom associations, 28 pairs per layer, qualified front/behind/occlusion and separate depth-between evidence. Words are measured associations, not validated object names. The semantic reference contains every successfully extracted gallery node; it is not a national reference.</p>
<p><a href="verify_complete.json">Schema/coverage verification</a> · <a href="selection_receipt.json">Selection and exclusions</a> · <a href="candidates.parquet">All candidate identities</a></p><nav>'''
    page+=' '.join(f'<a href="#direction-{d}">Direction {d}</a>' for d in sorted(candidates.direction.unique()))+'</nav>'+''.join(sections)
    (out/'index.html').write_text(page)
    state(out,'complete',complete=True,images_analyzed=len(rendered),images_excluded=214,layers=4,verification_sha256=sha_file(out/'verify_complete.json'),index_sha256=sha_file(out/'index.html'))
    print('GALLERY COMPLETE',out/'index.html',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','render']);p.add_argument('--root',type=Path,default=OUT);a=p.parse_args()
    try: {'prepare':prepare,'run':analyze,'render':render}[a.mode](a.root)
    except Exception as e:
        if a.root.exists():state(a.root,'failed',complete=False,error=f'{type(e).__name__}: {e}')
        raise
