"""Matched-exposure head refit (registration §2 'matched budget'): the encoder of every condition is frozen and its position
and geometry heads are re-fitted on every E cell of the inner-train rows for a fixed number of epochs under the condition's
own input mode, so that head comparisons between conditions reflect information, not how often a head was trained.
Reported beside, never instead of, the original heads and the image-code probes."""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parents[1]))
import train as TR
from model import losses


def refit_heads(model, T, tr, va, vocab, device, epochs=3, batch=64, lr=1e-3, rate=0.3, seed=0, log=print):
    """Matched exposure in the EVALUATION regime (F44, 2026-09-30 21:05): the first version withheld position and geometry from
    the encoder on every cell during the refit, while the withheld-cell evaluation withholds only the masked cells, so the full
    model's heads were fitted on a representation they were never evaluated on (refit full 0.51 vs prior 0.91). Now every batch
    draws a withholding mask u (rate = the evaluation rate) within E; the position heads are refitted on a pass with
    m_position = u and the geometry heads on a pass with m_geometry = u (exactly predict_withheld's regime), and BOTH are
    supervised only on u. The prior modes ignore the masks in the encoder (position and geometry withheld everywhere by
    construction) and are supervised on the same u, so every condition's heads see the same number of supervised cells,
    epochs and learning rate."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); params = list(model.h_position.parameters()) + list(model.h_geometry.parameters())
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr); model.eval(); best = (float('inf'), None); t0 = time.time(); n_sup = 0
    def run(idx, train):
        nonlocal n_sup
        tot = 0.0; n = 0; order = rng.permutation(idx) if train else idx
        for s in range(0, len(order), batch):
            ii = np.sort(order[s:s + batch]); b = TR.batch_tensors(T, ii, vocab, device); e = b['e_cell']; z = torch.zeros_like(e)
            u = torch.from_numpy(rng.random(tuple(e.shape))).to(e.device) < rate; u &= e
            with torch.set_grad_enabled(train):
                outB = model(b, m_position=u); LB = losses(model, outB, b, z, u, z, vocab.size - 1)
                outC = model(b, m_geometry=u); LC = losses(model, outC, b, z, z, u, vocab.size - 1)
                total = LB.get('position', 0.0) + LC.get('geometry_logd', 0.0) + LC.get('geometry_unknown', 0.0)
                if train: opt.zero_grad(); total.backward(); opt.step(); n_sup += int(u.sum())
            tot += float(total) * len(ii); n += len(ii)
        return tot / max(n, 1)
    for ep in range(epochs):
        trl = run(tr, True); val = run(va, False); log(f'refit epoch {ep} train {trl:.4f} inner-val {val:.4f}')
        if val < best[0]: best = (val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1]); model.eval()
    for p in model.parameters(): p.requires_grad_(True)
    return dict(epochs=epochs, best_inner_val=best[0], seconds=time.time() - t0, rate=rate, supervised_cells=n_sup, regime='evaluation regime: m_position=u / m_geometry=u passes, loss on u only (F44)')
