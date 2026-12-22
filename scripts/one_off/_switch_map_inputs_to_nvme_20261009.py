from pathlib import Path
import time,subprocess,json,numpy as np
out=Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009');cp=out/'checkpoint.npz';ready=Path('/media/jubooz/DISK_4/multilevel_map_input_cache_20261009/READY.json')
initial=cp.stat().st_mtime_ns
while cp.stat().st_mtime_ns==initial and not (out/'aggregate.done.json').exists():
 state=subprocess.run(['systemctl','--user','is-active','--quiet','multilevel-maps-500m-20261009'])
 if state.returncode:raise RuntimeError('Map job stopped before checkpoint switch')
 time.sleep(.1)
subprocess.run(['systemctl','--user','stop','multilevel-maps-500m-20261009'],check=True)
with np.load(cp) as z:next_shard=int(z['next'])
print('Map job held at durable checkpoint',next_shard,flush=True)
while not ready.exists():time.sleep(10)
r=json.loads(ready.read_text());assert len(r['files'])==514
identity=json.loads((out/'identity.json').read_text());assert r['model']==identity['model']
subprocess.run(['systemctl','--user','start','multilevel-maps-500m-20261009'],check=True)
(out/'nvme_switch.json').write_text(json.dumps({'next_shard':next_shard,'cache_ready':str(ready),'switched':time.time()},indent=2))
print('Map job restarted from checkpoint with verified NVMe inputs',flush=True)
# Resume own paused photo job after aggregation, including failure exit.
while not (out/'aggregate.done.json').exists():
 if subprocess.run(['systemctl','--user','is-active','--quiet','multilevel-maps-500m-20261009']).returncode:break
 time.sleep(30)
subprocess.run(['systemctl','--user','kill','--signal=SIGCONT','multilevel-atlas-examples-20261009'])
