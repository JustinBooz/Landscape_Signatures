"""Incremental receipt-only progress reader; does not reread large NPZ files."""
import argparse,json,time
from pathlib import Path
from common import save_json

def main(root):
    state_path=root/'progress_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(seen=[],observations=0,measured=0,excluded=0,bytes=0)
    seen=set(state['seen']);new=0
    for p in (root/'results').glob('worker-*/round-0/*.json'):
        rel=str(p.relative_to(root))
        if rel in seen:continue
        r=json.loads(p.read_text())
        if r.get('status')!='teacher_batch_measured':continue
        state['observations']+=len(r['rows']);state['measured']+=sum(x['status']=='measured' for x in r['rows'])
        state['excluded']+=sum(x['status']=='mask_excluded' for x in r['rows']);state['bytes']+=r['bytes'];seen.add(rel);new+=1
    if new:state['last_progress_unix']=time.time()
    state['seen']=sorted(seen);save_json(state_path,state)
    out={k:v for k,v in state.items() if k!='seen'};out['checkpoints']=len(seen);out['new_checkpoints']=new
    started=root/'production_started.json';finished=root/'production_exit.json'
    if started.exists():
        start=json.loads(started.read_text());elapsed=time.time()-start['started_unix'];out['elapsed_seconds']=elapsed
        out['expected_observations']=start['selected_renditions'];out['images_per_second_including_startup']=state['observations']/elapsed
        if state['observations']:
            out['projected_total_output_bytes']=state['bytes']/state['observations']*start['selected_renditions']
            out['estimated_remaining_seconds']=(start['selected_renditions']-state['observations'])/(state['observations']/elapsed)
    if finished.exists():out['exit']=json.loads(finished.read_text())
    save_json(root/'progress.json',out);print(json.dumps(out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
