#!/usr/bin/env python
"""Join existing STL associations, DINO.txt rankings, scene links and localization.

Rendering/identity join only. Computes no new significance, admission or scientific metric.
Current region and scene atom namespaces are retained in every exported record.
"""
import html
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'graph_pipeline'))
from explanatory_axes import cli as A
ROOT=REPO/'graph_pipeline/outputs_v2_7b/stl_visual_features_20260923'
VITL=REPO/'graph_pipeline/outputs_v2_vitl'
TERMS=VITL/'region_terms/atom_terms_channel_b.parquet'
SCENE=REPO/'graph_pipeline/outputs_v2_7b/interrogation/dinotxt_atom_pass/atom_terms.parquet'


def main():
    out=ROOT/'signal_index';out.mkdir(exist_ok=True)
    for receipt in [ROOT/'analyze.done.json',ROOT/'region_scene_link/done.json',ROOT/'localization_review/done.json']:
        d=json.loads(receipt.read_text())
        for p,i in d['products'].items():assert A.identity(p)==i
    meta=json.loads((VITL/'region_terms/channel_b_meta.json').read_text())
    assert meta['config']=='lattice8_vitl_m32768_k64_s0_conv' and not meta['partial']
    e=pd.read_parquet(ROOT/'evidence.parquet');e=e[e.family=='region_atom'].copy()
    terms=pd.read_parquet(TERMS,columns=['atom','ranked_terms']);assert terms.atom.is_unique
    terms=terms.rename(columns={'atom':'axis_or_atom_index','ranked_terms':'dinotxt_ranked_terms'})
    joined=e.merge(terms,on='axis_or_atom_index',validate='many_to_one',how='left');assert len(joined)==len(e) and joined.dinotxt_ranked_terms.notna().all()
    links=pd.read_parquet(ROOT/'region_scene_link/links.parquet');assert (links.region_epoch==149).all() and (links.scene_epoch==145).all()
    scene=pd.read_parquet(SCENE).sort_values(['atom','rank']);scene_words=scene.groupby('atom').term.agg(list).to_dict()
    local=json.loads((ROOT/'localization_review/examples.json').read_text())['examples']
    local_by={}
    for r in local:local_by.setdefault(r['atom'],[]).append(r)
    photos=pd.read_parquet(ROOT/'photo_selections.parquet');illustrated=set(zip(photos.card_type,photos.feature))
    reviews={2985:('Mixed open-landscape / sky context','Displayed scenes include fields, lanes and settlement edges. In the inspected localized example, activation is broad and strongest in upper sky, so agricultural-area words do not establish a ground-element detector. Dutch and Netherlands are unverified location words.'),3077:('Glacial landscape candidate','DINO.txt ranks glacial and glacier. Inspected localized activation follows snow/ice-covered mountain slopes more than the sky. Typical whole-image views still mix glaciation and seasonal snow; no claim of a glacier segmentation mask.'),2615:('Mixed candidate; localization changes the reading','Whole-image examples include vehicle interiors, tunnel darkness, blur and a drawing. In the inspected car-interior example, stronger activation is largely through the windshield rather than on the dashboard; a street example activates facades and adjacent areas. Do not reject it solely because the frame contains a car interior. Other failure examples still need localization.'),1314:('Vineyard cultivation candidate','DINO.txt ranks wine, viticulture and vineyards. Vineyard rows recur inside and outside the nominated STL type; the inspected activation concentrates on vines and adjacent terrain rather than upper clouds or near road. This supports a candidate reading, not an admitted name or exact vine mask.')}
    rows=[];cards=[];esc=lambda v:html.escape(str(v));fmt=lambda v:'unsupported' if pd.isna(v) else f'{v:+.3f}'
    for r in joined.to_dict('records'):
        atom=int(r['axis_or_atom_index']);ll=links[links.region_atom==atom].sort_values('rank');words=list(r['dinotxt_ranked_terms'])[:8]
        record={'region_config':'lattice8_vitl_m32768_k64_s0_conv','region_epoch':149,'region_atom':atom,'stl_type':int(r['stl_type']),'stl_name':r['stl_name'],'dinotxt_words':words,'dinotxt_status':'current measured word ranking, not a validated name','stl_evidence':{k:v for k,v in r.items() if k!='dinotxt_ranked_terms'},'scene_links':[],'localizations':local_by.get(atom,[]),'visual_review':reviews.get(atom,('Unreviewed','Photographic review pending.'))}
        for link in ll.to_dict('records'):
            link['dinotxt_words']=scene_words.get(link['scene_atom'],[])[:5];record['scene_links'].append(link)
        rows.append(record)
        if (r['stl_type'],r['feature']) not in illustrated:continue
        photo_link=f'../index.html#t{r["stl_type"]}-{r["feature_id"]}'
        linktext=''.join(f'<li>7B scene atom {q["scene_atom"]}: {esc(" / ".join(q["dinotxt_words"][:3]))}; r discovery {fmt(q["spatial_discovery_r"])}, replication {fmt(q["spatial_test_r"])}, strict sensitivity {fmt(q["strict_test_r"])}</li>' for q in record['scene_links'])
        note=record['visual_review'];loc=('<a href="../localization_review/index.html">Inspect current 8×8 activations</a>' if record['localizations'] else 'Localized examples not yet rendered for this candidate.')
        cards.append(f'<article><p class="id">STL {r["stl_type"]} · {esc(r["stl_name"])} · ViT-L region atom {atom}</p><h2>{esc(" / ".join(words[:4]))}</h2><p>DINO.txt word ranking: {esc(" · ".join(words))}</p><p class="review"><b>{esc(note[0])}</b>: {esc(note[1])}</p><p>STL effects: discovery {fmt(r["spatial_discovery_effect"])}, validation {fmt(r["spatial_validation_effect"])}, replication {fmt(r["spatial_test_effect"])}, strict sensitivity {fmt(r["strict_test_effect"])}.</p><p>Within-source sign agreement {r["spatial_source_same_sign"]}/{r["spatial_source_comparable"]}; nuisance flag {r["region_nuisance_suspect"]}; transitive seed correspondence {r["region_consensus_transitive"]} (descriptive).</p><h3>Associated scene contexts</h3><ul>{linktext}</ul><p><a href="{photo_link}">Inspect typical and extreme photographs</a> · {loc}</p></article>')
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    A.atomic_json(out/'index.json',clean({'rationale':'region words + image location + scene contexts + STL association distinguish candidate landscape content from capture and appearance','records':rows}))
    page='''<!doctype html><html><head><meta charset="utf-8"><title>Landscape signal index</title><style>body{font:16px/1.55 system-ui;color:#17392b;background:#f3f1e8;max-width:1050px;margin:40px auto;padding:0 24px}h1{font-size:42px;line-height:1.1}article{background:white;padding:24px;margin:24px 0;border:1px solid #ccc}.id{font-size:13px;text-transform:uppercase}.review{background:#f6efdc;padding:12px}a{color:#205d49}input{padding:12px;width:96%;font-size:16px}</style></head><body><h1>Landscape signal index</h1><p><b>Region atoms × scene atoms × STL types</b></p><p>Region atoms bring measured DINO.txt word associations and locations within images. The joint index helps distinguish landscape content from localized capture effects such as dashboards, helmets and image framing, and from appearance such as cloud cover. Words and image position guide interpretation; neither automatically establishes a name or an exclusion.</p><p class="review">First retrospective evidence table, not a certified landscape vocabulary. Current weights may have seen these places. Partners/candidates were selected on spatial discovery data; strict capture/place-disjoint contrasts are sensitivities of those selections, not an independently capture-disjoint selection procedure. The defective seed_stable flag is excluded. Scene links are measured co-activation, not proof of identical meaning. Native reconstruction coverage remains pending.</p><p><a href="../index.html">All 631 nominated associations and 72 illustrated cards</a> · <a href="../localization_review/index.html">12 localized examples</a> · <a href="../region_scene_link/report.md">Current region-to-scene links</a></p><input placeholder="Filter by STL type, atom or word" oninput="document.querySelectorAll('article').forEach(x=>x.hidden=!x.textContent.toLowerCase().includes(this.value.toLowerCase()))">'''
    page+='<p>The scored caption pool reaches 11,584 of 40,594 adaptive places (28.54%); only 2,937 have at least three selected images. It is a sparse review sample, not a national feature map. <a href="../../stl_visual_geography_20260923/summary.json">Geographic support audit</a>.</p>'
    page+=''.join(cards)+'</body></html>';(out/'index.html').write_text(page)
    inputs=[Path(__file__),ROOT/'analyze.done.json',ROOT/'region_scene_link/done.json',ROOT/'localization_review/done.json',TERMS,SCENE,VITL/'region_terms/channel_b_meta.json',REPO/'graph_pipeline/outputs_v2_7b/stl_visual_geography_20260923/summary.json']
    A.atomic_json(out/'receipt.json',{'inputs':{str(p):A.identity(p) for p in inputs},'rows':len(rows),'illustrated_cards':len(cards),'products':{str(p):A.identity(p) for p in [out/'index.html',out/'index.json']}})
    print(json.dumps({'indexed_region_type_pairs':len(rows),'cards':len(cards),'out':str(out)}))


if __name__=='__main__':main()
