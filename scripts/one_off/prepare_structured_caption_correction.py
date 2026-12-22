#!/usr/bin/env python3
"""Separate, provenance-pinned cache correcting schema tokens in structured captions."""
import hashlib
import json
from pathlib import Path
import re
import sys
from collections import Counter, defaultdict

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'graph_pipeline'))
import legc_caption_concept as CC


def payload(text):
    s=text.strip()
    if not (s.startswith(('[','{','```')) or '```json' in s):
        return 'prose', None
    if s.startswith('```'):
        m=re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```',s)
        if not m:return 'unsupported',None
        s=m.group(1)
    try: x=json.loads(s)
    except (ValueError,TypeError):return 'unsupported',None
    if not isinstance(x,list):return 'unsupported',None
    if not all(isinstance(v,dict) and set(v)<= {'label','point','box_2d'} and isinstance(v.get('label'),str) for v in x):
        return 'unsupported',None
    return 'labels',[v['label'] for v in x]


def main():
    import pandas as pd
    assert payload('ordinary point in the landscape')==('prose',None)
    assert payload('```json\n[{"point":[1,2],"label":"point"}]\n```')==('labels',['point'])
    assert payload('[{"box_2d":[1,2,3,4],"label":"road"}]')==('labels',['road'])
    assert payload('[]')==('labels',[])
    assert payload('{"label":"road"}')[0]=='unsupported'
    assert payload('```json broken')[0]=='unsupported'
    assert payload('[{"label":"road","unknown":"forest"}]')[0]=='unsupported'
    assert payload('[{"label":"first"},{"label":"second"}]')==('labels',['first','second'])
    assert CC.marker_valid(), 'Existing linguistic extractor certification invalid'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    store=ROOT/'v2_data/caption_campaign';cache=store/'caption_terms_cache.parquet'
    out=ROOT/'graph_pipeline/outputs_v2_vitl_iso/caption_payload_correction_20260924';out.mkdir(exist_ok=True)
    assert not (out/'complete.json').exists(), 'Frozen generation already exists'
    sources={str(cache):sha(cache),str(Path(__file__)):sha(Path(__file__)),str(Path(CC.__file__)):sha(Path(CC.__file__))}
    df=pd.read_parquet(cache); df['terms']=df.terms.map(list); audit=[]; work=defaultdict(list); totals=Counter()
    for fam,group in df.groupby('model'):
        path=store/'captions'/f'arm-empty_{fam}.jsonl';sources[str(path)]=sha(path);last={}
        for line in path.open():
            x=json.loads(line)
            if x.get('type')=='caption':last[x['image_uid']]=x.get('text','')
        for idx,row in group.iterrows():
            text=last[row.image_uid];kind,labels=payload(text);totals[f'{fam}:{kind}']+=1
            if kind=='prose':continue
            df.at[idx,'terms']=[]
            audit.append({'image_uid':row.image_uid,'model':fam,'kind':kind,'raw_text':text,'labels':labels})
            for label in labels or []:
                if label.strip():work[CC.route_lang(label[:400])].append((idx,label[:2000]))
    terms=defaultdict(set)
    for lang,items in work.items():
        print(f'extract {lang}: {len(items)} labels',flush=True)
        for (idx,_),doc in zip(items,CC._nlp(lang).pipe([x[1] for x in items],batch_size=64,n_process=1)):
            terms[idx].update(CC.terms_from_doc(doc))
    for idx,ts in terms.items():df.at[idx,'terms']=sorted(ts)
    for p,h in sources.items():assert sha(Path(p))==h,f'Input changed: {p}'
    dest=out/'caption_terms_cache.parquet';df.to_parquet(dest,index=False)
    with (out/'structured_responses.jsonl').open('w') as f:
        for x in audit:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    report={'complete':True,'adapter_checks':8,'sources':sources,'rows':len(df),'counts':dict(totals),'product_sha256':sha(dest),
            'policy':'Exact prose terms retained; parsed label strings individually extracted; unsupported structured responses excluded and archived. No semantic blacklist.'}
    (out/'complete.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
