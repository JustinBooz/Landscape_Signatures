"""Carry only previously inspected exact views into a new search receipt; unknown views stay pending."""
import json,hashlib,datetime,argparse
from pathlib import Path
ROOT=Path('/home/jubooz/landscape_signatures');BASE=ROOT/'outputs/human_study_20261001/full_database_sets_20261014'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('run');a=ap.parse_args();run=BASE/a.run
photo_path=sorted(run.glob('pass_*/PHOTOS.json'))[-1];p=json.loads(photo_path.read_text());known={}
for report in sorted(BASE.glob('run_*/pass_*/VISUAL_REVIEW.json')):
 d=json.loads(report.read_text());source=Path(d.get('source',''))
 if not source.is_file() or d.get('source_sha256')!=sha(source):continue
 old={x['capture_id']:x for x in json.loads(source.read_text())['records']}
 for r in d.get('records',[]):
  c=r['capture_id']
  if c not in old or r.get('decision')=='pending':continue
  indices=sorted(v['global_index'] for v in old[c]['photo']['views'] if v.get('status')=='available')
  known[c]=(r,indices,report)
rows=[]
for row in p['records']:
 c=row['capture_id'];ids=sorted(v['global_index'] for v in row['photo']['views'] if v.get('status')=='available');assert row['validation']['status']=='matched'
 if c in known and ids==known[c][1]:
  r=dict(known[c][0]);r.update(carried_from=str(known[c][2]),carried_from_sha256=sha(known[c][2]),exact_views_match=True);rows.append(r)
 else:rows.append({'capture_id':c,'decision':'pending','observation':'Not yet visually reviewed for delivery.','visible_urban':False,'visible_periurban':False})
out={'complete':all(r['decision']!='pending' for r in rows),'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source':str(photo_path),'source_sha256':sha(photo_path),'method':'Reused direct photographic observations only where exact capture identity and every available original global view index match a prior bound review. Unreviewed alternatives remain pending and are not presented.','records':rows}
target=photo_path.parent/'VISUAL_REVIEW.json'
if target.exists():raise SystemExit('Refusing to overwrite prior visual review')
target.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'run':a.run,'reviewed':sum(r['decision']!='pending' for r in rows),'pending':[r['capture_id'] for r in rows if r['decision']=='pending']}))
