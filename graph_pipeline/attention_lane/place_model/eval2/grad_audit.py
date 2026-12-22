"""Gradient contribution of each objective on the shared encoder (review 2026-10-02 item 2; registration Addendum 4). For the
model at its selected checkpoint and for a freshly initialised model of the same shape: over n training batches drawn and masked
as in training, the norm of each head loss's gradient with respect to the shared parameters (embeddings, fusion, transformer,
pooling: every parameter that is not a read-out head). Reported as mean norms, shares of the summed norms, and mean loss values.
No rule; the shares inform the content-preservation modification."""
import time
import numpy as np, torch
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1])); import model as M, train as TR
from . import train2 as T2

HEAD_PREFIXES = ('h_', 'pair')


def shares(model, T, tr, vocab, cfg, device, mode, n_batches=40, seed=0):
    rng = np.random.default_rng(seed); probs = np.array(T2.scheme_probs_for(mode)); probs = probs / probs.sum()
    shared = [p for n_, p in model.named_parameters() if not n_.startswith(HEAD_PREFIXES)]; model.eval(); norms = {}; vals = {}; nb = 0
    order = rng.permutation(tr)
    for s in range(0, min(len(order), n_batches * cfg['batch']), cfg['batch']):
        ii = np.sort(order[s:s + cfg['batch']]); b = TR.batch_tensors(T, ii, vocab, device); b['use_attention'] = cfg['use_attention']
        mc, mp, mg, _ = TR.sample_masks(b, cfg['mask_rate'], probs, rng)
        out = model(b, mc, mp, mg); L = M.losses(model, out, b, mc, mp, mg, vocab.size - 1)
        for k, v in L.items():
            if not v.requires_grad: continue
            g = torch.autograd.grad(v, shared, retain_graph=True, allow_unused=True); nrm = float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))
            norms.setdefault(k, []).append(nrm); vals.setdefault(k, []).append(float(v))
        nb += 1; del out, L
    mean = {k: float(np.mean(v)) for k, v in norms.items()}; tot = sum(mean.values()) or 1.0
    return dict(batches=nb, mean_gradient_norm=mean, share_of_summed_norms={k: v / tot for k, v in mean.items()}, mean_loss={k: float(np.mean(v)) for k, v in vals.items()})


def run(model, fresh, T, sets, vocab, cfg, device, mode, seed=0, n_batches=40, log=print):
    t0 = time.time(); out = dict(n_cells=int(M.N_CELLS), shared_parameters=int(sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith(HEAD_PREFIXES))))
    for name, m_ in (('initialisation', fresh), ('selected_checkpoint', model)):
        out[name] = shares(m_, T, sets['train'], vocab, cfg, device, mode, n_batches=n_batches, seed=seed); sh = out[name]['share_of_summed_norms']
        log(f"  gradient shares at {name}: " + ' '.join(f"{k} {v:.3f}" for k, v in sorted(sh.items(), key=lambda kv: -kv[1])))
    out['seconds'] = time.time() - t0; return out
