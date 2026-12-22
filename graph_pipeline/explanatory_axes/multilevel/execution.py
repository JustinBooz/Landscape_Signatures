"""Engineering memory backoff: unchanged trial, population, support, rank and weights."""
import gc
import json
import time
from . import fit as F
from .store import atomic_json, log


def run_resilient_trial(store, cfg, device='cpu', provider=None, **kwargs):
    import torch
    provider = provider or F.StoreProvider(store)
    # Bound view/token temporary work using the successful H<=1024 benchmark.
    # This is batch sizing, not a capacity ceiling. Persist the actual choices.
    if isinstance(provider, F.StoreProvider) and str(device).startswith('cuda'):
        bound = max(1, int(4096 * min(1., 512. / max(1,cfg.H))))
        provider.fit_batch = min(provider.fit_batch, bound)
        provider.eval_batch = min(provider.eval_batch, bound)
    path = F.trial_dir(store,cfg) / 'memory_retries.json'
    tries = json.loads(path.read_text()) if path.exists() else []
    while True:
        try:
            return F.run_trial(store,cfg,device=device,provider=provider,**kwargs)
        except torch.cuda.OutOfMemoryError as error:
            if not isinstance(provider,F.StoreProvider):
                raise
            old = (provider.fit_batch,provider.eval_batch)
            if old == (1,1):
                raise
            message = str(error)[:1000]
        # Outside the exception handler: release the failed stack before retry.
        provider._src.clear()
        gc.collect()
        torch.cuda.empty_cache()
        provider.fit_batch = max(1,old[0]//2)
        provider.eval_batch = max(1,old[1]//2)
        tries.append(dict(time=time.time(),trial=cfg.hash(),reason=message,
                          old_fit_batch=old[0],old_eval_batch=old[1],
                          fit_batch=provider.fit_batch,eval_batch=provider.eval_batch,
                          model_and_population_unchanged=True))
        atomic_json(path,tries)
        log('fit',f'CUDA OOM: resume {cfg.hash()[:12]} with batches {provider.fit_batch}/{provider.eval_batch}; same H/Q/data')
