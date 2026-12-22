from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pytest
from parallel_teacher import allocations, shards, THREAD_ENV
from common import asset_snapshot, sha
from teacher_batches import checkpoint_batch


def test_all_cpus_and_disjoint_whole_batch_shards():
    groups=allocations(list(range(56)),4)
    assert list(map(len,groups))==[14]*4
    assert sorted(sum(groups,[]))==list(range(56))
    ids=list(range(768));parts=shards(ids,4)
    assert sorted(sum(parts,[]))==ids
    assert list(map(len,parts))==[192]*4
    assert all(v=='1' for v in THREAD_ENV.values())
    with pytest.raises(ValueError):shards(['x','x'],2)
    with pytest.raises(ValueError):allocations([0],2)


def test_asset_snapshot_refuses_changed_teacher(tmp_path):
    f=tmp_path/'weights';f.write_bytes(b'original')
    (tmp_path/'assets.json').write_text(json.dumps({'files':{'weights':{'sha256':sha(f)}}}))
    receipt=tmp_path/'verified.json'
    asset_snapshot(tmp_path,receipt,full=True)
    asset_snapshot(tmp_path,receipt)
    f.write_bytes(b'modified')
    with pytest.raises(ValueError):asset_snapshot(tmp_path,receipt)
    with pytest.raises(ValueError):asset_snapshot(tmp_path,receipt,full=True)


def test_async_writer_exact_values_and_resume(tmp_path):
    class Engine:
        def batch(self,images,rows,check_hooks):
            return [dict(observation_id='x',status='measured',depth=np.array([np.nan,2.],np.float32))]
    rows=[{'observation_id':'x'}]
    with ThreadPoolExecutor(max_workers=1) as writer:
        rec=checkpoint_batch(Engine(),tmp_path,rows,tmp_path,{'v':1},decoded_images=np.zeros((1,3,2,2)),writer=writer).result()
    with np.load(next(tmp_path.glob('*.npz'))) as z:
        np.testing.assert_equal(z['0/depth'],np.array([np.nan,2.],np.float32))
    assert checkpoint_batch(Engine(),tmp_path,rows,tmp_path,{'v':1})==rec

@pytest.mark.parametrize('workers_per_gpu',[2,4,6,8])
def test_sweep_shards_and_cpu_budget(workers_per_gpu):
    n=2*workers_per_gpu
    parts=shards(list(range(768)),n)
    assert sorted(sum(parts,[]))==list(range(768))
    assert all(len(p)%16==0 for p in parts)
    assert sum(map(len,allocations(list(range(54)),n)))==54
    assert all(0<=i//workers_per_gpu<2 for i in range(n))


def test_stability_rejects_warmup_drift_and_short_windows():
    from parallel_teacher import stable_rates,stable_tail
    def rr(values):return [dict(seconds=24.,images_per_second=v) for v in values]
    assert stable_rates(rr([40,40.4,39.8,40.2,40]))
    assert not stable_rates(rr([27,32,36,40,42]))
    assert not stable_rates(rr([40]*4))
    assert not stable_rates(rr([30,45,30,45,40]))
    assert stable_tail(rr([27,32,40,40.4,39.8,40.2,40]),120)
    assert not stable_tail(rr([40]*4),120)


def test_sustained_coordinator_stops_only_after_measurement_window(tmp_path,monkeypatch):
    import parallel_teacher as p
    import pandas as pd
    from types import SimpleNamespace
    from common import save_json
    panel=tmp_path/'panel.parquet';pd.DataFrame({'observation_id':list(map(str,range(768)))}).to_parquet(panel)
    assets=tmp_path/'assets';assets.mkdir();(assets/'assets.json').write_text('{}')
    out=tmp_path/'out'
    a=SimpleNamespace(worker=None,mode='benchmark',panel=panel,assets=assets,images=tmp_path,out=out,reference=tmp_path,gpu='H100',cards=2,workers_per_gpu=2,warmup_batches=4,repeats=45,max_seconds=900,sustained=True)
    class Process:
        def __init__(self,cmd,**kw):
            self.i=int(cmd[cmd.index('--worker')+1]);self.root=out/f'worker-{self.i}';self.root.mkdir();self.ri=0;self.returncode=None;self.rounds=[]
            save_json(self.root/'ready-0.json',{'ready':True})
        def poll(self):
            if self.returncode is not None:return self.returncode
            go=out/f'go-{self.ri}.json'
            if go.exists():
                if json.loads(go.read_text()).get('stop'):
                    self.returncode=0
                    save_json(self.root/'parity.json',{'pass_':True})
                    save_json(self.root/'worker.json',dict(rounds=self.rounds,observations=p.shards(list(map(str,range(768))),4)[self.i]))
                    return 0
                row=dict(round=self.ri,start_unix=self.ri*30.,end_unix=self.ri*30.+24.,seconds=24.)
                self.rounds.append(row);save_json(self.root/f'done-{self.ri}.json',row);self.ri+=1
                save_json(self.root/f'ready-{self.ri}.json',{'ready':True})
            return None
        def wait(self,timeout=None):return self.poll()
        def terminate(self):self.returncode=-15
    monkeypatch.setenv('RUNPOD_POD_ID','test-only')
    monkeypatch.setattr(p,'asset_snapshot',lambda *a,**k:None)
    monkeypatch.setattr(p,'code_binding',lambda:{})
    monkeypatch.setattr(p,'allocated_cpus',lambda:list(range(54)))
    monkeypatch.setattr(p.subprocess,'Popen',Process)
    monkeypatch.setattr(p.time,'sleep',lambda _:None)
    p.main(a)
    result=json.loads((out/'summary.json').read_text())
    assert result['stable'] and result['parity_pass']
    assert result['warmup_end']==5 and len(result['timed_rounds'])==10
    assert sum(r['seconds'] for r in result['steady_rounds'])==120
