"""Reduce qualified paired timing receipts only; no scientific validation claim."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

from common import save_json, sha


def summarize(root):
    path=root/'complete.json'
    rec=json.loads(path.read_text())
    if rec.get('status')!='complete' or not rec.get('raw_parity',{}).get('exact'):
        raise ValueError('benchmark incomplete or input parity absent')
    control=rec.get('deterministic_backend_repeatability',{})
    if not control.get('threads_repeat_bitwise') or not control.get('process_matches_bitwise'):
        raise ValueError('strict GPU control did not pass')
    for name,digest in rec['source'].items():
        if sha(root/'source_snapshot'/name)!=digest:
            raise ValueError('source snapshot mismatch: '+name)
    good={x['round'] for x in rec.get('optimizer_parity',[]) if x['bitwise_exact']}
    by_round={}
    for run in rec['runs']:
        if (run['round'] in good and all(run['phases'].get(p,{}).get('complete_panel') for p in ['train','val'])):
            by_round.setdefault(run['round'],{})[run['mode']]=run
    pairs=[]
    for number,runs in sorted(by_round.items()):
        if set(runs)!={'threads','processes'}: continue
        if runs['threads']['state_sha256']!=runs['processes']['state_sha256']:
            raise ValueError('paired final model/optimizer differs')
        epoch={mode:sum(rec[p+'_rows']/r['phases'][p]['rows_per_second'] for p in ['train','val'])
               for mode,r in runs.items()}
        pairs.append(dict(round=number,full_epoch_seconds=epoch,
            epoch_speed_ratio=epoch['threads']/epoch['processes'],
            train_speed_ratio=runs['processes']['phases']['train']['rows_per_second']/runs['threads']['phases']['train']['rows_per_second']))
    if not pairs: raise ValueError('no qualified complete paired block')
    data=[]
    with (root/'gpu_telemetry.csv').open() as stream:
        for row in csv.DictReader(stream,skipinitialspace=True):
            try:
                data.append((datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').timestamp(),
                             float(row['utilization.gpu [%]']),float(row['power.draw [W]'])))
            except (ValueError,KeyError):
                continue
    modes={}
    for mode in ['threads','processes']:
        runs=[by_round[x['round']][mode] for x in pairs]
        m={}
        for phase in ['train','val']:
            v=[r['phases'][phase] for r in runs]
            m[phase]=dict(rows_per_second_median=statistics.median(x['rows_per_second'] for x in v),
                rows_per_second_range=[min(x['rows_per_second'] for x in v),max(x['rows_per_second'] for x in v)],
                reader_wait_fraction=sum(x['reader_wait_seconds'] for x in v)/sum(x['seconds'] for x in v),
                transfer_mask_fraction=sum(x['transfer_and_mask_seconds'] for x in v)/sum(x['seconds'] for x in v),
                compute_sync_fraction=sum(x['compute_sync_seconds'] for x in v)/sum(x['seconds'] for x in v))
        points=[x for r in runs for x in data if r['start_unix']<=x[0]<=r['end_unix']]
        m['telemetry']=dict(samples=len(points),gpu_utilization_percent_mean=statistics.mean(x[1] for x in points) if points else None,
                           power_watts_mean=statistics.mean(x[2] for x in points) if points else None)
        m['full_epoch_minutes_median']=statistics.median(x['full_epoch_seconds'][mode]/60 for x in pairs)
        modes[mode]=m
    result=dict(status='qualified_reader_timing',input_sha256=sha(path),pairs=pairs,modes=modes,
                timing_backend=rec['timing_backend'],default_backend_repeatability={k:v for k,v in rec['default_backend_repeatability'].items() if k!='checks'},
                scope='reader engineering; same native33/all64 batches and fixed recipe; outer test untouched',
                limits=['warm repeated panel and concurrent 5090/shared storage',
                        'deterministic GPU backend sensitivity, distinct from current certification backend',
                        'epoch projection excludes setup/checkpoints and does not measure convergence',
                        'CUDA event duration includes host-launch gaps; not a pure GPU compute ceiling',
                        'H100 speed ratio remains unmeasured'],
                adoption='reader eligible for production integration and exact resume checks; development quality gate still pending')
    save_json(root/'summary.json',result)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args()
    print(json.dumps(summarize(a.root),indent=2))
