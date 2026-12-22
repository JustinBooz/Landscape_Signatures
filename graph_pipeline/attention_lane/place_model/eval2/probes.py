"""Probes fitted on inner train, selected on inner validation, scored on the outer test: withheld relationship prediction
(registration §3 Q3), the positional audit of the visual features (Q5) and generic ridge / logistic probes."""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import model as M


def _fit_logistic(Xtr, ytr, Xva, yva, Cs=(0.1, 1.0, 10.0), max_iter=300, seed=0):
    best = None
    for C in Cs:
        m = LogisticRegression(C=C, max_iter=max_iter, class_weight='balanced'); m.fit(Xtr, ytr); s = balanced_accuracy_score(yva, m.predict(Xva))
        if best is None or s > best[0]: best = (s, C, m)
    return best[2], dict(C=best[1], inner_val_balanced_accuracy=float(best[0]))


def standardise(Xtr, *others):
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6; return [(X - mu) / sd for X in (Xtr,) + others]


def relation_probe(X, labels, both, split_rows, images, relation, max_train=200000, seed=0):
    """X: (n_img, 56, d) pair features; labels: (n_img, 56) codes (-1 = ineligible); both: (n_img, 56) existence.
    split_rows: dict train/val/test -> image indices into the first axis. Returns per-relation scores on the test pairs and
    per-image mean correctness (for the paired bootstrap), plus support counts and a confusion matrix."""
    rng = np.random.default_rng(seed)
    def rows(sel):
        m = (labels[sel] >= 0) & both[sel]; ii, kk = np.nonzero(m); return X[sel][ii, kk], labels[sel][ii, kk], sel[ii], kk
    Xtr, ytr, _, _ = rows(split_rows['train']); Xva, yva, _, _ = rows(split_rows['val']); Xte, yte, img_te, pair_te = rows(split_rows['test'])
    if len(np.unique(ytr)) < 2 or len(yte) == 0: return dict(relation=relation, supported=False, reason='fewer than two classes in training or no eligible test pairs', n_train=int(len(ytr)), n_test=int(len(yte)))
    if len(ytr) > max_train: keep = rng.choice(len(ytr), max_train, replace=False); Xtr, ytr = Xtr[keep], ytr[keep]
    Xtr_s, Xva_s, Xte_s = standardise(Xtr, Xva, Xte); m, sel = _fit_logistic(Xtr_s, ytr, Xva_s, yva, seed=seed); pred = m.predict(Xte_s)
    classes = np.unique(np.concatenate([ytr, yte])); cm = confusion_matrix(yte, pred, labels=classes)
    correct = (pred == yte).astype(float); per_image = np.full(len(images), np.nan)
    for i in np.unique(img_te): per_image[i] = correct[img_te == i].mean()
    majority = classes[np.argmax(np.bincount(ytr, minlength=classes.max() + 1)[classes])]
    return dict(relation=relation, supported=True, balanced_accuracy=float(balanced_accuracy_score(yte, pred)), accuracy=float(correct.mean()), majority_class=int(majority), majority_accuracy=float((yte == majority).mean()),
                per_class_recall={int(c): float((pred[yte == c] == c).mean()) for c in classes if (yte == c).any()}, confusion=cm.tolist(), classes=classes.tolist(), support_test={int(c): int((yte == c).sum()) for c in classes}, n_train=int(len(ytr)), n_test=int(len(yte)), selection=sel, per_image_correct=per_image,
                pairs=dict(image=img_te, pair=pair_te, label=yte, pred=pred), ordinary_accuracy=float(correct.mean()))   # pair = index into the 56 ordered part pairs (a, b): the record identity (image, a, b) travels with the prediction (directive 2026-10-01 item 4)


def positional_audit(T, split_rows, n_cells_per_split=(60000, 15000, 30000), seed=0):
    """How much cell position the visual features carry (Q5): linear probes from the aligned vector and from an atom bag, and a
    nonlinear probe after projecting out the linear positional subspace. Chance = 1/64. Fitted on inner train, C chosen on
    inner validation, scored on outer test cells."""
    rng = np.random.default_rng(seed); out = {}
    def cells(sel, n):
        ii = np.repeat(sel, M.N_CELLS); cc = np.tile(np.arange(M.N_CELLS), len(sel)); e = T['e_cell'][ii, cc]; ii, cc = ii[e], cc[e]
        if len(ii) > n: k = rng.choice(len(ii), n, replace=False); ii, cc = ii[k], cc[k]
        al = T['al_q'][ii, cc].astype(np.float32) * T['al_s'][ii, cc][:, None]; ids = T['atom_ids_raw'][ii, cc]; act = T['atom_act'][ii, cc]
        return al, ids, act, cc
    (Atr, Itr, Wtr, ytr), (Ava, Iva, Wva, yva), (Ate, Ite, Wte, yte) = [cells(split_rows[k], n) for k, n in zip(('train', 'val', 'test'), n_cells_per_split)]
    Atr_s, Ava_s, Ate_s = standardise(Atr, Ava, Ate)
    lin, sel = _fit_logistic(Atr_s, ytr, Ava_s, yva, Cs=(0.01, 0.1, 1.0), seed=seed); out['aligned_linear'] = dict(accuracy=float((lin.predict(Ate_s) == yte).mean()), selection=sel)
    # atom bag (hashed to 4096 columns over the pinned raw ids, fitted on train only)
    def bag(ids, act, V=4096):
        X = np.zeros((len(ids), V), np.float32); r = np.repeat(np.arange(len(ids)), ids.shape[1]); c = ids.ravel(); w = act.ravel(); ok = c >= 0; np.add.at(X, (r[ok], c[ok] % V), w[ok]); return X
    Btr, Bva, Bte = bag(Itr, Wtr), bag(Iva, Wva), bag(Ite, Wte)
    lb, selb = _fit_logistic(Btr, ytr, Bva, yva, Cs=(0.1, 1.0), seed=seed); out['atoms_linear'] = dict(accuracy=float((lb.predict(Bte) == yte).mean()), selection=selb)
    # project out the linear positional subspace of the aligned vector (row space of the fitted linear probe), then a nonlinear probe
    Wp = lin.coef_; Q, _ = np.linalg.qr(Wp.T); P = np.eye(Atr_s.shape[1]) - Q @ Q.T
    Rtr, Rva, Rte = Atr_s @ P, Ava_s @ P, Ate_s @ P
    lin2, sel2 = _fit_logistic(Rtr, ytr, Rva, yva, Cs=(0.1, 1.0), seed=seed); out['aligned_after_linear_removal_linear'] = dict(accuracy=float((lin2.predict(Rte) == yte).mean()), selection=sel2)
    mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=60, random_state=seed).fit(Rtr, ytr); out['aligned_after_linear_removal_mlp'] = dict(accuracy=float((mlp.predict(Rte) == yte).mean()))
    mlp0 = MLPClassifier(hidden_layer_sizes=(128,), max_iter=60, random_state=seed).fit(Atr_s, ytr); out['aligned_mlp'] = dict(accuracy=float((mlp0.predict(Ate_s) == yte).mean()))
    out['chance'] = 1 / M.N_CELLS; out['n_cells'] = dict(train=int(len(ytr)), val=int(len(yva)), test=int(len(yte))); return out


def reduce_content(vec_tr, vec_others, d=64, seed=0):
    """PCA of part content vectors fitted on inner-train parts only; applied to every set."""
    ok = np.abs(vec_tr).sum(-1) > 0; p = PCA(n_components=d, random_state=seed).fit(vec_tr[ok]); return [p.transform(v.reshape(-1, v.shape[-1])).reshape(v.shape[0], v.shape[1], d) for v in (vec_tr,) + tuple(vec_others)]
