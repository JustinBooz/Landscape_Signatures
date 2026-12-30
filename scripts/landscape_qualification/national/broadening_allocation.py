"""Freeze metadata discovery priorities; no provider calls or image selection."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ROOT = BASE/'broadening_A_20261230'


def main():
    source = BASE/'panorama_repeat_expansion_20261229/fresh_geographic_seeds.json'
    seeds = json.loads(source.read_text())
    caps = json.loads((ROOT/'panorama_matrix/matrix.json').read_text())['captures']
    covered5 = {(int(c['E']//5000),int(c['N']//5000)) for c in caps}
    covered20 = {(int(c['E']//20000),int(c['N']//20000)) for c in caps}
    types = Counter(t for c in caps for t in c['mapped_stl_types'])
    areas = defaultdict(list)
    for s in seeds['seeds']:
        areas[s['area_id']].append(s)
    ranked = []
    for aid, group in areas.items():
        e = sum(s['E'] for s in group)/len(group)
        n = sum(s['N'] for s in group)/len(group)
        c5, c20 = (int(e//5000),int(n//5000)), (int(e//20000),int(n//20000))
        ty = group[0]['stl_type']
        if c5 in covered5:
            continue
        h = hashlib.sha256(('20261230:'+aid).encode()).hexdigest()
        row = {'area_id':aid,'type':ty,'seed_ids':[s['seed_id'] for s in group],
               'points_EN':[[s['E'],s['N']] for s in group], 'cell_5km':list(c5),'cell_20km':list(c20),
               'outside_selected_catalog_20km_cells':c20 not in covered20,
               'selected_catalog_captures_of_type':types[ty],'rank_hash':h}
        ranked.append((c20 in covered20,types[ty],h,row))
    ranked.sort(key=lambda x:x[:3])
    take, used20, usedtypes = [], set(), Counter()
    for _,_,_,a in ranked:
        if tuple(a['cell_20km']) not in used20 and usedtypes[a['type']]<2:
            take.append(a);used20.add(tuple(a['cell_20km']));usedtypes[a['type']]+=1
        if len(take)==24:
            break
    chosen = {a['area_id'] for a in take}
    for _,_,_,a in ranked:
        if len(take)==24:
            break
        if a['area_id'] not in chosen and usedtypes[a['type']]<2:
            take.append(a);chosen.add(a['area_id']);usedtypes[a['type']]+=1
    other_cells20 = set()
    with (ROOT/'other_source_matrix/retained.jsonl').open() as handle:
        for line in handle:
            capture = json.loads(line)
            other_cells20.add((int(capture['E']//20000), int(capture['N']//20000)))
    for area in take:
        area['has_other_source_metadata_in_20km_cell'] = tuple(area['cell_20km']) in other_cells20
    out = {'status':'proposed_finite_metadata_discovery_batch_not_launched','rank_seed':20261230,
           'rule':'Existing geography-screened seed frame; prefer new5km/20km cells and underrepresented types, diversify20km cells first, max2areas per type,24areas total. Outcome-blind priority; not national random sampling or independence certification.',
           'areas':take,'area_count':len(take),'seed_count':sum(len(a['seed_ids']) for a in take),
           'distinct_20km_cells':len({tuple(a['cell_20km']) for a in take}),
           'outside_selected_catalog_20km_area_count':sum(a['outside_selected_catalog_20km_cells'] for a in take),
           'types':dict(usedtypes),'type_count':len(usedtypes),
           'areas_with_other_source_metadata_in_20km_cell':sum(a['has_other_source_metadata_in_20km_cell'] for a in take),
           'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
           'caching':'Reuse saved source responses first. No unchanged failed endpoint retries. Query missing provider/area coverage only.',
           'request_scope':'72anchors x up to5 established providers =360 initial lookup tasks, NOT360 HTTPrequests. Pagination/history/detail/subdivision require measured accounting.',
           'confirmation':'No current holdout claim. Verify actual-point protection, campaigns and exposure before grouped reservation; unknown backbone exposure remains unknown.',
           'image_downloads_selected':0}
    (ROOT/'metadata_acquisition_allocation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['area_count','seed_count','distinct_20km_cells','types']}))


if __name__=='__main__':
    main()
