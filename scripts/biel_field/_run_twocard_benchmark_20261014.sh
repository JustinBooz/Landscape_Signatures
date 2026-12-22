#!/usr/bin/env bash
# Biel field: two-card reader/throughput benchmark (user 2026-10-14 20:58: "run the two-card benchmark after the current scene selection
# work in the other chat finishes"). Waits until no human-study-* unit is active, then runs the benchmark stage on BOTH cards at once (6
# readers each, 600 batches), samples card utilisation every 5 s, and writes twocard/summary.json. Bounded engineering measurement: training
# rows only, no fit, no outer-test read. The 5090 is touched for about two minutes; an inspector request in that window waits.
R=/home/jubooz/landscape_signatures; OUT=$R/v2_data/biel_field_engineering_20261014_r3/${TWOCARD_DIR:-twocard}; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python; mkdir -p "$OUT"; LOG=$OUT/twocard.log
say(){ echo "[twocard $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
active(){ systemctl --user list-units --type=service --state=active,activating --no-legend | awk '{print $1}' | /usr/bin/grep -E '^human-study-' | tr '\n' ' '; }
last=''; while :; do a=$(active); [ "$a" != "$last" ] && say "waiting for scene selection work to finish: ${a:-none}"; last=$a; [ -z "$a" ] && break; sleep 60; done
say "scene selection units finished; starting the two-card benchmark"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
exec 8>"$R/v2_data/.biel_field_gpu_GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310.lock"; flock -w 3600 8 || { say "4090 lock not obtained"; exit 2; }
exec 9>"$R/v2_data/.biel_field_gpu_GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef.lock"; flock -w 3600 9 || { say "5090 lock not obtained"; exit 2; }
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 5 > "$OUT/utilisation.csv" 2>&1 & SAMP=$!
cd $R
SETTLE_S=20 CUDA_VISIBLE_DEVICES=GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310 bash scripts/one_off/_gated_run.sh 12 biel-field-twocard-4090 $PY -u scripts/biel_field/biel_field.py benchmark --out "$OUT/card4090" --device cuda --workers 6 --depth 8 --batches 600 --benchmark-seed ${SEED4090:-0} > "$OUT/card4090.log" 2>&1 & P1=$!
SETTLE_S=20 CUDA_VISIBLE_DEVICES=GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef ${BUNDLE5090:+BIEL_FIELD_BUNDLE=$BUNDLE5090} bash scripts/one_off/_gated_run.sh 12 biel-field-twocard-5090 $PY -u scripts/biel_field/biel_field.py benchmark --out "$OUT/card5090" --device cuda --workers 6 --depth 8 --batches 600 --benchmark-seed ${SEED5090:-0} > "$OUT/card5090.log" 2>&1 & P2=$!
wait $P1; rc1=$?; wait $P2; rc2=$?; kill $SAMP 2>/dev/null; say "benchmarks finished rc 4090=$rc1 5090=$rc2"
$PY - "$OUT" <<'PYEOF'
import json, sys, re, datetime as dt
from pathlib import Path
out = Path(sys.argv[1]); res = {}
for card in ('card4090', 'card5090'):
    try:
        b = json.loads((out / card / 'benchmark.json').read_text()); log = (out / f'{card}.log').read_text()
        m = re.search(r'\[field (\d\d)-(\d\d) (\d\d:\d\d:\d\d)\] benchmark:', log); end = dt.datetime(2026, int(m.group(1)), int(m.group(2)), *map(int, m.group(3).split(':'))) if m else None
        res[card] = dict(rows_per_s=b['rows_per_s'], rows=b['rows'], seconds=b['seconds'], peak_card_gb=b['peak_card_gb'], device=b['device'], worker_read_mb_per_row=b['worker_read_mb_per_row'], timed_window=[(end - dt.timedelta(seconds=b['seconds'])).isoformat() if end else None, end.isoformat() if end else None])
    except Exception as exc: res[card] = dict(error=repr(exc))
ok = all('rows_per_s' in v for v in res.values())
if ok:
    a, b_ = res['card4090'], res['card5090']; s = max(a['timed_window'][0], b_['timed_window'][0]); e = min(a['timed_window'][1], b_['timed_window'][1])
    overlap = (dt.datetime.fromisoformat(e) - dt.datetime.fromisoformat(s)).total_seconds(); res['overlap_seconds'] = overlap; res['combined_rows_per_s_if_concurrent'] = a['rows_per_s'] + b_['rows_per_s']
    res['note'] = 'combined rate is meaningful only if the timed windows overlap for most of their length (see overlap_seconds against each seconds)'
# utilisation samples per card inside the overlap
try:
    rows = [l.strip().split(', ') for l in (out / 'utilisation.csv').read_text().splitlines()[1:] if l.count(',') == 3]
    util = {}
    for ts, uuid, u, mem in rows:
        if ok and not (s[11:19] <= ts[11:19] <= e[11:19]): continue
        util.setdefault(uuid[:12], []).append(int(u.split()[0]))
    res['utilisation_mean_in_overlap'] = {k: sum(v) / len(v) for k, v in util.items() if v}
except Exception as exc: res['utilisation_error'] = repr(exc)
res['single_card_reference_rows_per_s'] = dict(r3_4090=359.1, r2_4090=306.4, r1_4090=301.9)
(out / 'summary.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)[:1500])
PYEOF
say "TWOCARD DONE"
