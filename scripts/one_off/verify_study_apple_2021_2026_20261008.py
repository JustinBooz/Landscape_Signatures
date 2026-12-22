#!/usr/bin/env python3
"""Independent denominator, geometry, identity and selected-source checks."""
import gzip,json,math
from pathlib import Path
import pandas as pd
import study_apple_2021_2026_20261008 as M

out=M.OUT;summary=json.loads((out/'SUMMARY.json').read_text());inventory=summary['inventory'];coverage=summary['coverage'];matching=summary['matching']
b=pd.read_parquet(out/'inventory/buildings.parquet');assert M.sha(out/'inventory/buildings.parquet')==inventory['buildings_sha256'];assert b.EGID.is_unique and b.GBAUJ.between(2022,2025).all()
assert len(b)==inventory['construction_year_rows'] and int(b.query_eligible.sum())==inventory['query_eligible_buildings'];assert (b.query_eligible==M.eligible(b)).all()
plan=pd.read_parquet(out/'inventory/tiles.parquet');assert M.sha(out/'inventory/tiles.parquet')==inventory['tiles_sha256'];expected=set(plan.itertuples(index=False,name=None));receipts={}
for line in (out/'coverage/receipts.jsonl').read_text().splitlines():
 r=json.loads(line);receipts[tuple(r['tile'])]=r
assert set(receipts)==expected and all(r['status']=='ok' for r in receipts.values())
assert M.sha(out/'coverage/receipts.jsonl')==coverage['ledger_sha256'];assert coverage['complete'] and coverage['complete_tiles']==len(expected)
assert sum(r['pairs'] for r in [json.loads(p.read_text()) for p in (out/'matching/parts').glob('*.json')])==matching['pair_rows']
assert matching['query_buildings']==inventory['query_eligible_buildings'];bc=pd.read_parquet(out/'matching/building_coverage.parquet');assert len(bc)==matching['query_buildings']
for col,key in [('apple_2021_within100m','buildings_with_2021'),('apple_2026_within100m','buildings_with_2026'),('matched_pair_within10m','buildings_with_matched_pair')]:assert int(bc[col].sum())==matching[key]
assert int((bc.apple_2021_within100m&bc.apple_2026_within100m).sum())==matching['buildings_with_both_years']
byid=b.set_index('EGID');checked=[];pixel_files=set()
examples=json.loads((out/'reviewed_examples.json').read_text())
def verify_pair(q,receipt_path):
 rows={};checks=[]
 for prefix,year in [('before',2021),('after',2026)]:
  tile=(q[prefix+'_tile_x'],q[prefix+'_tile_y']);r=receipts[tile]
  raw_path=out/'coverage/raw'/r['raw_name'];assert M.sha(raw_path)==r['raw_sha256']
  raw=gzip.decompress(raw_path.read_bytes());assert M.hashlib.sha256(raw).hexdigest()==r['raw_payload_sha256']
  panos=M.decode(raw);p=next(p for p in panos if str(p.id)==q[prefix+'_pano_id'] and str(p.build_id)==q[prefix+'_build_id'])
  assert p.date.year==year and p.date.isoformat()==q[prefix+'_date'];assert p.lat==q[prefix+'_lat'] and p.lon==q[prefix+'_lon']
  e,n=M.TR.transform(p.lon,p.lat);assert abs(e-q[prefix+'_e'])<1e-8 and abs(n-q[prefix+'_n'])<1e-8
  rows[prefix]=(e,n);checks.append(dict(prefix=prefix,pano_id=str(p.id),build_id=str(p.build_id),date=p.date.isoformat(),raw_tile_sha256=r['raw_sha256']))
 distance=math.hypot(rows['before'][0]-rows['after'][0],rows['before'][1]-rows['after'][1]);assert distance<=10 and abs(distance-q['separation_m'])<1e-7
 for egid in q['egids']:
  g=byid.loc[egid];assert g.query_eligible and 2022<=g.GBAUJ<=2025
  for e,n in rows.values():assert math.hypot(g.GKODE-e,g.GKODN-n)<=100+1e-7
 receipt=json.loads(receipt_path.read_text());assert receipt['pair']['before_pano_id']==q['before_pano_id'] and receipt['pair']['after_pano_id']==q['after_pano_id']
 # Scout receipts are rooted in their own directory; national receipts in the main output root.
 base=receipt_path.parent.parent.parent
 for im in receipt['source_images']:
  prefix=im['prefix'];assert im['pano_id']==q[prefix+'_pano_id'] and im['build_id']==q[prefix+'_build_id']
  for kind in ('raw','preview'):
   p=base/im[kind+'_path'];assert M.sha(p)==im[kind+'_sha256'];pixel_files.add(str(p))
 assert len(receipt['source_images'])==8
 p=base/receipt['contact_sheet'];assert M.sha(p)==receipt['contact_sheet_sha256'];pixel_files.add(str(p))
 return dict(before=q['before_pano_id'],after=q['after_pano_id'],separation_m=distance,building_ids=q['egids'],sources=checks)

for example in examples['examples']:checked.append(verify_pair(example['pair'],out/example['source_receipt']))
earlier=json.loads((out/'scout_reviewed_examples.json').read_text())
for example in earlier['examples']:checked.append(verify_pair(example['pair'],out/example['source_receipt']))
for q in summary['panels']:checked.append(verify_pair(q,out/'review'/f'{q["rank"]:02d}'/'receipt.json'))
for name in ['review.html','map.html','building_coverage.csv','matched_buildings.csv','best_pair_per_building.parquet','map_data.json']:assert (out/name).is_file()
map_data=json.loads((out/'map_data.json').read_text());assert len(map_data['buildings'])==len(bc);assert len(map_data['best_pairs'])==matching['buildings_with_matched_pair']
report=dict(passed=True,query_tiles=len(expected),interval_year_buildings=len(b),query_buildings=len(bc),matched_buildings=matching['buildings_with_matched_pair'],pairs=matching['pair_rows'],checked_photo_pairs=checked,verified_pixel_files=len(pixel_files),summary_sha256=M.sha(out/'SUMMARY.json'),examples_sha256=M.sha(out/'reviewed_examples.json'),artifact_sha256={name:M.sha(out/name) for name in ['review.html','map.html','building_coverage.csv','matched_buildings.csv','best_pair_per_building.parquet']},script_sha256=M.sha(__file__),scope='Every query tile successful; full matcher/collector hash checks and scalar checks retained in SUMMARY; selected raw metadata and actual source photos independently rehashed. Full raw national coverage is hashed at acquisition, not rehashed by this packet verifier.',verified_at=M.stamp())
M.dump(out/'PACKET_VERIFIED.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['checked_photo_pairs','artifact_sha256']},indent=2))
