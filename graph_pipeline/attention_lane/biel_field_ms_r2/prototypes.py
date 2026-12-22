"""Atoms of the learned field: M REAL observed configurations (rows of the fit set), chosen by capture-weighted k-means++ seeding (D^2
sampling: the next atom is drawn with probability proportional to its capture weight times its squared distance to the nearest chosen atom),
which favours coverage of rare, distant configurations. The atom set is learned preprocessing: it is drawn from the FIT rows of a protocol
only (never from stop or scored rows), with its seed, size and row identities bound. Each atom keeps its full fixed-target panel and its
photograph identity, so a location's distribution is a mixture over actual configurations. The quantisation loss (distance of an observation
to its nearest atom, against its nearest other-capture fit row) is measured and reported; it is not hidden by the choice of M."""
import numpy as np, torch


@torch.no_grad()
def kmeanspp(Y, w, M, seed, device='cpu', chunk=32768, log=print):
    """Y (n, D) float16/32 fit-row configurations (numpy), w (n,) capture weights -> ((M,) indices into Y, final weighted mean squared distance
    to the nearest atom). Squared distances via ||y||^2 + ||c||^2 - 2 y.c on a float32 copy (one GEMV per new atom); deterministic for a seed
    and device."""
    dev = torch.device(device); n = len(Y); g = np.random.default_rng(seed); Yt = torch.empty((n, Y.shape[1]), dtype=torch.float32, device=dev)
    for s in range(0, n, chunk): Yt[s:s + chunk] = torch.from_numpy(np.asarray(Y[s:s + chunk], np.float32)).to(dev)
    sq = (Yt * Yt).sum(1); wt = torch.from_numpy(np.asarray(w, np.float64)); best = torch.full((n,), float('inf'), dtype=torch.float64)
    first = int(g.choice(n, p=(wt / wt.sum()).numpy())); chosen = [first]
    def upd(c):
        y = Yt[c]; dd = (sq + sq[c] - 2 * (Yt @ y)).clamp(min=0).double().cpu(); dd[c] = 0.0; torch.minimum(best, dd, out=best)
    upd(first)
    for m in range(1, M):
        p = (wt * best).clamp(min=0); tot = float(p.sum())
        if tot <= 0: raise ValueError('k-means++: every row coincides with a chosen atom')
        c = int(g.choice(n, p=(p / tot).numpy())); chosen.append(c); upd(c)
        if m % 1024 == 0: log(f'  atoms {m}/{M}: mean squared distance to the nearest atom {float((wt * best).sum() / wt.sum()):.4f}')
    return np.asarray(chosen, np.int64), float((wt * best).sum() / wt.sum())


@torch.no_grad()
def distances(Yq, Ya, device='cpu', chunk=8192, out_dtype=np.float16):
    """Distances (nq, M) from query configurations Yq to atoms Ya (numpy in, numpy out), chunked; float32 arithmetic, stored as out_dtype."""
    dev = torch.device(device); A = torch.from_numpy(np.asarray(Ya, np.float32)).to(dev); out = np.empty((len(Yq), len(Ya)), out_dtype)
    for s in range(0, len(Yq), chunk): out[s:s + chunk] = torch.cdist(torch.from_numpy(np.asarray(Yq[s:s + chunk], np.float32)).to(dev), A).cpu().numpy().astype(out_dtype)
    return out
