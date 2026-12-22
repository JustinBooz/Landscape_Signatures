"""Content accessibility by encoder stage and spatial-transition probes (review 2026-10-02 items 1 and 4; registration Addendum 4).

Stages, per cell: the aligned input vector (1,024); a dimension-matched projection of it that the model never trained (PCA to d,
fitted on inner train); the model's content projection (atom bag + aligned linear map); the fused token before the transformer
(content, position, geometry fused, camera added); the token after the transformer. Targets: the cell's most active atom (the
256 most frequent on inner train + other) read by a balanced logistic probe AND by a small MLP (one hidden layer of 256, the same class balancing); and
three transition targets on cells whose four neighbours are all exterior, read by a balanced logistic probe:
  surface-class transition  a neighbour carries a different valid normal class
  depth step                a neighbour's log-depth differs by more than DEPTH_STEP
  part transition           a neighbour carries a different part label
plus the earlier target under its true name, the exterior-mask edge (an exterior cell with a non-exterior or out-of-image
neighbour). The transition targets are measured geometry and the part partition; none is a semantic boundary.
Fitted on inner train cells, scored on outer test cells; nothing here selects anything.
"""
import time
import numpy as np, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1])); import model as M, train as TR

DEPTH_STEP = 0.35; UNKNOWN_NORMAL = 4; STAGES = ('aligned_input', 'pca_d_of_input', 'content_projection', 'fused_token', 'post_transformer')


def transition_targets(e, normal, logd, parts):
    """Per image arrays (n, N) -> dict name -> (eligible, label), on the G x G grid (slot = grid position)."""
    G = M.GRID; n = e.shape[0]; e = e.reshape(n, G, G); normal = normal.reshape(n, G, G); logd = logd.reshape(n, G, G); parts = parts.reshape(n, G, G)
    def nb(a, fill):   # the four neighbours of every cell, out-of-image filled
        p = np.pad(a, ((0, 0), (1, 1), (1, 1)), constant_values=fill); return [p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]]
    ne = nb(e, False); interior = e & ne[0] & ne[1] & ne[2] & ne[3]
    nv = normal != UNKNOWN_NORMAL; surf = np.zeros_like(e)
    for q, qe in zip(nb(normal, UNKNOWN_NORMAL), ne): surf |= (q != UNKNOWN_NORMAL) & (q != normal)
    fin = np.isfinite(logd); step = np.zeros_like(e)
    for q in nb(np.where(fin, logd, np.nan), np.nan): step |= np.isfinite(q) & (np.abs(q - np.where(fin, logd, 0.0)) > DEPTH_STEP)
    pv = parts >= 0; ptr = np.zeros_like(e)
    for q in nb(parts, -1): ptr |= (q >= 0) & (q != parts)
    edge = e & ~(ne[0] & ne[1] & ne[2] & ne[3])
    f = lambda a: a.reshape(n, G * G)
    return dict(surface_class_transition=(f(interior & nv), f(surf)), depth_step=(f(interior & fin), f(step)), part_transition=(f(interior & pv), f(ptr)), exterior_mask_edge=(f(e), f(edge)))


def collect(model, T, idx, vocab, device, rng, n_images, cells_per_image, batch=16):
    """Stage representations of sampled exterior cells of sampled images, with their targets."""
    idx = np.sort(rng.choice(idx, min(n_images, len(idx)), replace=False)); reps = {k: [] for k in STAGES if k != 'pca_d_of_input'}; tgt = dict(top_atom=[], image=[]); trans = {}
    tt = transition_targets(np.asarray(T['e_cell'][idx]), np.asarray(T['normal'][idx]), np.asarray(T['logd'][idx]), np.asarray(T['part_labels'][idx]))
    for k in tt: trans[k] = ([], [])
    model.eval()
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            ii = idx[s:s + batch]; b = TR.batch_tensors(T, ii, vocab, device); B, N = b['e_cell'].shape; z = torch.zeros(B, N, dtype=torch.bool, device=device)
            ids = b['atom_ids'].reshape(B * N, -1); w = b['atom_act'].reshape(B * N, -1)
            content = model.atom_proj(model.atom_bag(ids, per_sample_weights=w.float())).reshape(B, N, -1) + model.aligned(b['aligned'].float())   # the memory-mapped native dataset delivers float16 activations; the model's own embed promotes them the same way
            x = model.embed(b, z, z, z); h = model(b)['cells']; e = b['e_cell'].cpu().numpy(); top = np.asarray(T['atom_ids_raw'][ii])[:, :, 0]
            for j in range(B):
                cand = np.flatnonzero(e[j])
                if len(cand) == 0: continue
                cc = rng.choice(cand, min(cells_per_image, len(cand)), replace=False)
                reps['aligned_input'].append(b['aligned'][j, cc].cpu().numpy()); reps['content_projection'].append(content[j, cc].cpu().numpy()); reps['fused_token'].append(x[j, cc].cpu().numpy()); reps['post_transformer'].append(h[j, cc].cpu().numpy())
                tgt['top_atom'].append(top[j, cc]); tgt['image'].append(np.full(len(cc), ii[j]))
                for k, (el, lab) in tt.items(): trans[k][0].append(el[s + j, cc]); trans[k][1].append(lab[s + j, cc])
    reps = {k: np.concatenate(v).astype(np.float32) for k, v in reps.items()}; tgt = {k: np.concatenate(v) for k, v in tgt.items()}; trans = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in trans.items()}
    return reps, tgt, trans


def mlp_balanced(A, y, B, seed, hidden=256, epochs=40, lr=1e-3, batch=512):
    """Small nonlinear decoder with the SAME class balancing as the logistic probe (inverse-frequency cross-entropy weights), so
    the two are comparable on balanced accuracy; one hidden layer, the epoch chosen on a 10 % split of the training cells."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); n = len(A); perm = rng.permutation(n); va = perm[: n // 10]; tr = perm[n // 10:]
    C = int(max(y.max(), 256)) + 1; cnt = np.bincount(y[tr], minlength=C).astype(np.float32); w = np.where(cnt > 0, cnt.sum() / (np.maximum(cnt, 1) * (cnt > 0).sum()), 0.0)
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, C)); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4); lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    At = torch.tensor(A, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.long); Bt = torch.tensor(B, dtype=torch.float32); best = (-1.0, None)
    for ep in range(epochs):
        net.train(); o = torch.tensor(rng.permutation(tr))
        for s_ in range(0, len(o), batch): ii = o[s_:s_ + batch]; opt.zero_grad(); lossf(net(At[ii]), yt[ii]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): sc = balanced_accuracy_score(y[va], net(At[va]).argmax(1).numpy())
        if sc > best[0]: best = (sc, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad(): return net(Bt).argmax(1).numpy()


def _std(A, B):
    mu = A.mean(0); sd = A.std(0) + 1e-6; return (A - mu) / sd, (B - mu) / sd


def run(model, T, sets, vocab, device, seed=0, n_images=(1600, 800), cells_per_image=20, log=print):
    t0 = time.time(); rng = np.random.default_rng(seed); d = model.d
    Rtr, Ytr, Ttr = collect(model, T, sets['train'], vocab, device, rng, n_images[0], cells_per_image); Rte, Yte, Tte = collect(model, T, sets['test'], vocab, device, rng, n_images[1], cells_per_image)
    pca = PCA(n_components=d, random_state=seed).fit(Rtr['aligned_input']); Rtr['pca_d_of_input'] = pca.transform(Rtr['aligned_input']).astype(np.float32); Rte['pca_d_of_input'] = pca.transform(Rte['aligned_input']).astype(np.float32)
    top_tr, top_te = Ytr['top_atom'], Yte['top_atom']; freq = np.bincount(top_tr[top_tr >= 0], minlength=32768); keep = np.argsort(-freq)[:256]; remap = np.full(32769, 256); remap[keep] = np.arange(256)
    ytr = remap[np.where(top_tr >= 0, top_tr, 32768)]; yte = remap[np.where(top_te >= 0, top_te, 32768)]
    out = dict(n_cells=dict(train=int(len(ytr)), test=int(len(yte))), d=int(d), pca_explained_variance=float(pca.explained_variance_ratio_.sum()), content_top_atom={}, transitions={}, transition_base_rates={k: dict(eligible=int(Tte[k][0].sum()), positive_rate=float(Tte[k][1][Tte[k][0]].mean()) if Tte[k][0].any() else None) for k in Tte})
    for st in STAGES:
        A, B = _std(Rtr[st], Rte[st])
        lg = LogisticRegression(C=1.0, max_iter=200, class_weight='balanced').fit(A, ytr); pl = lg.predict(B)
        pm = mlp_balanced(A, ytr, B, seed)
        out['content_top_atom'][st] = dict(dim=int(A.shape[1]), logistic=dict(balanced_accuracy=float(balanced_accuracy_score(yte, pl)), accuracy=float((pl == yte).mean())), mlp=dict(balanced_accuracy=float(balanced_accuracy_score(yte, pm)), accuracy=float((pm == yte).mean())))
        tr_ = {}
        for k in Ttr:
            ea, la = Ttr[k]; eb, lb = Tte[k]
            if ea.sum() < 200 or eb.sum() < 100 or len(np.unique(la[ea])) < 2 or len(np.unique(lb[eb])) < 2: tr_[k] = dict(supported=False); continue
            m_ = LogisticRegression(C=1.0, max_iter=200, class_weight='balanced').fit(A[ea], la[ea].astype(int)); pr = m_.predict(B[eb]); tr_[k] = dict(balanced_accuracy=float(balanced_accuracy_score(lb[eb].astype(int), pr)), accuracy=float((pr == lb[eb]).mean()))
        out['transitions'][st] = tr_
        log(f"  stage {st} (dim {A.shape[1]}): top atom logistic {out['content_top_atom'][st]['logistic']['balanced_accuracy']:.3f} mlp {out['content_top_atom'][st]['mlp']['balanced_accuracy']:.3f} | " + ' '.join(f"{k} {v.get('balanced_accuracy', float('nan')):.3f}" for k, v in tr_.items()))
    out['seconds'] = time.time() - t0; return out
