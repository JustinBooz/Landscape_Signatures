#!/usr/bin/env python3
"""Package existing exact image scores and independently recorded enclosure reviews.
Exploratory workbench only; no population selection or GPU inference.
"""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--library',type=Path,default=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009'));p.add_argument('--review-record',type=Path,default=Path('/media/jubooz/DISK_4/human_study_panel_design_20261009/exterior_review.json'));p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 a=np.load(args.library/'option_view_coordinates.npz',allow_pickle=False);review=json.loads(args.review_record.read_text());data=json.loads((args.library/'review/data.json').read_text());views={v['id']:v for r in data['single'] for v in r['views']}
 for image,r in review.items():
  assert image in views
  if 'sha256' in r:assert hashlib.sha256((args.library/'review'/views[image]['image']).read_bytes()).hexdigest()==r['sha256'],image
 th=json.loads((args.library/'metadata_option_receipt.json').read_text())['thresholds'];keys=['built','pre1946_known','mean_footprint','land_entropy','ndvi','forest','water','roads','elevation','population'];assert a['scores'].shape==(904,2112);assert np.isfinite(a['scores']).all()
 coverage=pd.read_parquet(args.library/'option_canonical_metadata.parquet',columns=['capture_id','municipality_polygon_match_count'])
 payload={'coverage':{str(r.capture_id):{'municipality_matches':int(r.municipality_polygon_match_count)} for r in coverage.itertuples()},'version':1,'ids':[str(x) for x in a['global_index']],'dimensions':2112,'float32_le_base64':base64.b64encode(a['scores'].astype('<f4').tobytes()).decode(),'fields':[dict(key=k,label=t['measurement'],scale=t['upper_quartile']-t['lower_quartile'],reference_captures=t['reference_captures']) for k,t in zip(keys,th)],'review':review,'reference':'Fixed national 1024 m IQRs; period and footprint references conditional on high building cover. Same units at all radii.','source_sha256':hashlib.sha256((args.library/'option_view_coordinates.npz').read_bytes()).hexdigest()}
 assert all(f['scale']>0 for f in payload['fields']);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text('window.STUDY_PANEL_DATA='+json.dumps(payload,separators=(',',':'))+';\n');print(json.dumps({'images':len(payload['ids']),'sha256':hashlib.sha256(args.output.read_bytes()).hexdigest()}))
if __name__=='__main__':main()
