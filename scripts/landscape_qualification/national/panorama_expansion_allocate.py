#!/usr/bin/env python3
"""Apply the registered primary cell cap across immutable acquisition batches.

No observations are dropped and no images or embeddings are read. Inputs are
in acquisition freeze order: Google batch1, Apple, Google batch2, then any saved
metadata supplement. Original within-cell supplement labels remain unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def binding(path):
    p=Path(path)
    return {'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selection',type=Path,action='append',required=True)
    p.add_argument('--review',type=Path,action='append',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise SystemExit('Frozen global allocation exists')
    counts=Counter();rows=[];captures={};used=set();centres=[];changes=[];qids=set()
    for path in a.selection:
        selection=json.loads(path.read_text())
        for q in selection['quartets']:
            if q['quartet_id'] in qids:raise ValueError('Duplicate quartet ID')
            qids.add(q['quartet_id'])
            if len(q['keys'])!=4 or len(set(q['keys']))!=4 or used.intersection(q['keys']):raise ValueError('Capture reuse')
            if max(q['repeat_offsets_m'])>10 or min(q['gap_days'])<365:raise ValueError('Repeat identity')
            cells={tuple(x) for x in q['cells_5km']}
            if cells!={(math.floor(e/5000),math.floor(n/5000)) for e,n in q['place_centers_EN']}:raise ValueError('Cell geometry')
            if any(math.dist(x,y)<20 for x in q['place_centers_EN'] for y in centres):raise ValueError('Across-quartet place reuse')
            row=dict(q)
            if row['allocation']=='primary_allocation':
                if any(counts[x]>=3 for x in cells):
                    row['allocation']='within_cell_supplement'
                    changes.append({'quartet_id':q['quartet_id'],'from':q['allocation'],'to':row['allocation'],'reason':'global_three_primary_per_5km_cell'})
                else:counts.update(cells)
            elif row['allocation']!='within_cell_supplement':raise ValueError('Unknown allocation')
            rows.append(row);used.update(q['keys']);centres.extend(q['place_centers_EN'])
            for k in q['keys']:captures[k]=selection['captures'][k]
    out={'schema':'panorama_expansion_global_allocation_v1','quartets':rows,'captures':captures,
         'source':binding(__file__),'ordered_inputs':[binding(x) for x in a.selection],
         'metadata_reviews':[binding(x) for x in a.review],'allocation_changes':changes,
         'primary_counts_by_cell':{str(k):v for k,v in sorted(counts.items())},
         'no_observations_dropped':True,'new_effects_read':False}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'quartets':len(rows),'captures':len(captures),'allocation_changes':len(changes),'max_primary_per_cell':max(counts.values(),default=0)}))


if __name__=='__main__':main()
