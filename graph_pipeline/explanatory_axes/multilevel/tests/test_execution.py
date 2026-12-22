"""Memory backoff must change neither the trial nor its capture/token population."""
from types import SimpleNamespace
import json
import torch
from explanatory_axes.multilevel import execution as E, fit as F
from .test_evaluate import make_store


def test_oom_retries_same_trial_with_smaller_batches(tmp_path,monkeypatch):
    store=make_store(tmp_path)
    provider=F.StoreProvider(store,fit_batch=8,eval_batch=8)
    cfg=F.TrialConfig(stream='dev',H=4).canonical()
    attempts=[]
    def trial(st,c,device,provider,**kw):
        attempts.append((c.hash(),provider.fit_batch,provider.eval_batch))
        if len(attempts)<3:
            raise torch.cuda.OutOfMemoryError('synthetic allocation failure')
        return {'status':'converged','hash':c.hash()}
    monkeypatch.setattr(F,'run_trial',trial)
    result=E.run_resilient_trial(store,cfg,'cpu',provider=provider)
    assert result['hash']==cfg.hash()
    assert attempts==[(cfg.hash(),8,8),(cfg.hash(),4,4),(cfg.hash(),2,2)]
    saved=json.loads((F.trial_dir(store,cfg)/'memory_retries.json').read_text())
    assert len(saved)==2 and all(r['model_and_population_unchanged'] for r in saved)
