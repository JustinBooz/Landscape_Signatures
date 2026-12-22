#!/usr/bin/env python3
"""Recover exact photographs of all-population exchange winners, not nominees."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, json
import numpy as np
from PIL import Image, ImageDraw
from human_study_database_prepare_20261014 import DATA, OUT
from human_study_full_population_20261014 import NAT, save, sha
from human_study_reselection_photos_20261013 import metadata, recover, validate_photo, error_record

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pass-no',type=int,default=0)
    ap.add_argument('--review-top',type=int,default=0,help='Review this many leading already-scored exchanges per requested trajectory; never changes search eligibility')
    ap.add_argument('--starts',type=int,nargs='+',default=[0,1,2]);args=ap.parse_args()
    source=OUT/f'pass_{args.pass_no:02d}/COMPLETE.json';result=json.loads(source.read_text());assert result['complete']
    suffix=f'alternatives_top{args.review_top}_starts'+''.join(map(str,args.starts)) if args.review_top else 'photos'
    directory=DATA/f'pass_{args.pass_no:02d}'/suffix;directory.mkdir(parents=True,exist_ok=True)
    report=source.parent/(suffix.upper()+'.json' if args.review_top else 'PHOTOS.json')
    if report.exists() and json.loads(report.read_text()).get('complete'):
        print('Exact photographs already recovered',flush=True);return
    proposals=[]
    if args.review_top:
        for start in args.starts:
            ordered=sorted([r for r in result['proposals'] if r['start']==start and r['balanced']>result['base_scores'][start]+1e-8],key=lambda r:(-r['balanced'],r['slot'],r['single_capture_ids'][r['slot']]))
            proposals.extend(ordered[:args.review_top])
        ids=sorted({r['single_capture_ids'][r['slot']] for r in proposals})
    else:ids=sorted({cid for s in result['next_states'] for cid in s})
    exact=metadata(ids);photos,errors=recover(ids,directory,False)
    lookup=np.load(DATA/'capture_to_national_row.npy',mmap_mode='r');east=np.load(NAT/'e.npy',mmap_mode='r');north=np.load(NAT/'n.npy',mmap_mode='r')
    records=[]
    for cid in ids:
        row=int(lookup[cid]);assert row>=0;rows=exact.get(cid,[]);photo=photos[cid]
        nominee=dict(capture_id=cid,e=float(east[row]),n=float(north[row]),source=rows[0]['source'] if rows else 'unknown')
        try:validation=validate_photo(photo,rows,directory,nominee)
        except Exception as exc:validation=dict(status='failed',error=error_record('identity',exc));photo={'views':[]}
        records.append(dict(capture_id=cid,nominee=nominee,photo=photo,validation=validation,exact_metadata=rows))
    sheets=[]
    for start in range(0,len(records),3):
        image=Image.new('RGB',(1600,1050),'white');draw=ImageDraw.Draw(image)
        for j,record in enumerate(records[start:start+3]):
            y=j*350;draw.text((10,y+5),str(record['nominee']),fill='black')
            for k,view in enumerate(record['photo'].get('views',[])):
                path=directory/'images'/f'{view["global_index"]}.jpg';im=Image.open(path).convert('RGB');im.thumbnail((390,290));image.paste(im,(k*400,y+30))
                draw.text((k*400+5,y+325),f'{view["global_index"]} | support {view["n_usable"]}/64',fill='black')
        path=directory/f'page_{start//3:02d}.jpg';image.save(path,quality=90);sheets.append(str(path))
    save(report,dict(complete=True,population_pass_sha256=sha(source),records=records,contact_sheets=sheets,photo_root=str(directory),proposals=proposals,scope='Photographic review of outputs from a completed full-population scan; no candidate-universe restriction',visual_review_complete=False,ready_for_recommendation=False))
    print('Recovered exact photographs of',len(ids),'full-population exchange-winner captures',flush=True)

if __name__=='__main__':main()
