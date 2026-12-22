"""Design read-outs of a recipe-v3 fit (registration Addendum 12, fit (a)), on the inner validation split only (the outer test is
never read). (1) Atom identity: the cell's most active atom (256 most frequent in training + other), balanced logistic probe as in the
experiment-2 stage probes (1,600 training images x 20 cells fit, 800 validation images x 20 cells scored), from the aligned input, c_i,
a_i, [c_i, a_i] and the scene decoder's state at that cell. (2) Scene-level retention with nothing withheld: the scene decoder's aligned
cosine, log-depth R² (metric and rough cells), orientation and horizon balanced accuracy at every exterior cell of the validation images.
(3) Scene-code change when content is reassigned among a scene's own cells, against the distance between different scenes."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import model as M
import train as TR
import data3 as D3
import train3 as T3
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def log(m): print(f'[v3-eval {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


@torch.no_grad()
def collect(model, T, rows, vocab, device, rng, cells_per_image=20, batch=16):
    R = {k: [] for k in ('aligned_input', 'content', 'arrangement', 'content_and_arrangement', 'scene_decoder')}; top = []
    for s in range(0, len(rows), batch):
        ii = np.sort(rows[s:s + batch]); b = D3.to_device(D3.batch_numpy(T, ii, vocab), device); out = model(b)
        e = b['e_cell'].cpu().numpy()
        for j in range(len(ii)):
            cells = np.flatnonzero(e[j]); cells = rng.choice(cells, min(cells_per_image, len(cells)), replace=False) if len(cells) else cells
            if not len(cells): continue
            c = torch.from_numpy(cells).to(device); hid = model.decode_scene(out['scene'][j:j + 1], b['cell_index'][j:j + 1, c], b['pos'][j:j + 1, c])[0]
            R['aligned_input'].append(b['aligned'][j, c].cpu().numpy()); R['content'].append(out['content'][j, c].cpu().numpy()); R['arrangement'].append(out['cells'][j, c].cpu().numpy())
            R['content_and_arrangement'].append(np.c_[R['content'][-1], R['arrangement'][-1]]); R['scene_decoder'].append(hid.cpu().numpy())
            raw = np.asarray(T['atom_ids_raw'][ii[j]])[cells]; act = np.asarray(T['atom_act'][ii[j]])[cells].astype(np.float32); act = np.where(raw >= 0, act, -1)
            top.append(np.where(act.max(1) > 0, raw[np.arange(len(cells)), act.argmax(1)], -1))
    return {k: np.concatenate(v).astype(np.float32) for k, v in R.items()}, np.concatenate(top)


@torch.no_grad()
def retention(model, T, rows, vocab, device, batch=16):
    cos, ld_p, ld_t, nb_p, nb_t, hz_p, hz_t = [], [], [], [], [], [], []
    for s in range(0, len(rows), batch):
        ii = np.sort(rows[s:s + batch]); b = D3.to_device(D3.batch_numpy(T, ii, vocab), device); out = model(b); hid = model.decode_scene(out['scene'], b['cell_index'], b['pos']); e = b['e_cell']
        cos.append(torch.nn.functional.cosine_similarity(model.sd_aligned(hid[e]), b['aligned'][e], dim=-1).cpu().numpy())
        g = model.sd_geometry(hid[e])[:, 0]; ld = b['logd'][e]; ok = torch.isfinite(ld) & (b['tier'][e] <= 1); ld_p.append(g[ok].cpu().numpy()); ld_t.append(ld[ok].cpu().numpy())
        nk = b['normal'][e] < 4; nb_p.append(model.sd_normal(hid[e])[nk].argmax(-1).cpu().numpy()); nb_t.append(b['normal'][e][nk].cpu().numpy())
        hk = b['horizon'][e] < 3; hz_p.append(model.sd_horizon(hid[e])[hk].argmax(-1).cpu().numpy()); hz_t.append(b['horizon'][e][hk].cpu().numpy())
    lp, lt = np.concatenate(ld_p), np.concatenate(ld_t)
    return dict(aligned_cosine_mean=float(np.concatenate(cos).mean()), log_depth_r2=float(1 - ((lp - lt) ** 2).sum() / ((lt - lt.mean()) ** 2).sum()), log_depth_cells=int(len(lt)),
                orientation_balanced_accuracy=float(balanced_accuracy_score(np.concatenate(nb_t), np.concatenate(nb_p))), horizon_balanced_accuracy=float(balanced_accuracy_score(np.concatenate(hz_t), np.concatenate(hz_p))))


@torch.no_grad()
def reassignment(model, T, rows, vocab, device, batch=16, seed=0):
    z, zs = [], []
    for s in range(0, len(rows), batch):
        ii = np.sort(rows[s:s + batch]); b = D3.to_device(D3.batch_numpy(T, ii, vocab), device); bs = TR.batch_tensors(T, ii, vocab, device, scramble='content')
        z.append(model(b)['scene'].cpu().numpy()); zs.append(model(dict(b, atom_ids=bs['atom_ids'], atom_act=bs['atom_act'].float(), aligned=bs['aligned']))['scene'].cpu().numpy())
    z, zs = np.concatenate(z), np.concatenate(zs); rng = np.random.default_rng(seed); p = rng.permutation(len(z))
    within = np.linalg.norm(z - zs, axis=1).mean(); between = np.linalg.norm(z - z[p], axis=1).mean()
    return dict(images=int(len(z)), mean_change_under_reassignment=float(within), mean_distance_between_scenes=float(between), ratio=float(within / between))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('data', choices=['dev', 'full']); ap.add_argument('--run', required=True); ap.add_argument('--device', default='cuda'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--untrained', action='store_true', help='the same architecture at its seeded random initialisation (control: what the read-outs give without training)')
    a = ap.parse_args(); t0 = time.time(); device = torch.device(a.device); run = Path(a.run)
    T, tr, va, ident, _ = (D3.load_dev if a.data == 'dev' else D3.load_full)(log); ck = torch.load(run / 'full_model.pt', map_location=device, weights_only=False)
    assert ck['identity'] == ident, 'data identity differs from the fit'
    vocab = TR.VocabMap(np.asarray(ck['vocab_atoms'])[None, :], np.ones(1, bool)); torch.manual_seed(ck['cfg']['seed']); model = T3.build_model(vocab.size - 1, ck['cfg'], device)
    if not a.untrained: model.load_state_dict(ck['state'])
    model.eval()
    rng = np.random.default_rng(a.seed); ptr = rng.choice(tr, min(1600, len(tr)), replace=False); pva = rng.choice(va, min(800, len(va)), replace=False)
    Rtr, ytr_raw = collect(model, T, ptr, vocab, device, rng); Rva, yva_raw = collect(model, T, pva, vocab, device, rng)
    freq = np.bincount(ytr_raw[ytr_raw >= 0], minlength=32768); keep = np.argsort(-freq)[:256]; remap = np.full(32769, 256); remap[keep] = np.arange(256)
    ytr = remap[np.where(ytr_raw >= 0, ytr_raw, 32768)]; yva = remap[np.where(yva_raw >= 0, yva_raw, 32768)]; probes = {}
    for st in Rtr:
        mu, sd = Rtr[st].mean(0), Rtr[st].std(0) + 1e-6; A, B = (Rtr[st] - mu) / sd, (Rva[st] - mu) / sd
        lg = LogisticRegression(C=1.0, max_iter=200, class_weight='balanced').fit(A, ytr); probes[st] = dict(dim=int(A.shape[1]), balanced_accuracy=float(balanced_accuracy_score(yva, lg.predict(B))))
        log(f'atom identity from {st} (dim {A.shape[1]}): {probes[st]["balanced_accuracy"]:.3f}')
    ret = retention(model, T, pva, vocab, device); log(f'scene retention: {json.dumps(ret)}')
    rea = reassignment(model, T, pva, vocab, device, seed=a.seed); log(f'reassignment: {json.dumps(rea)}')
    rec = dict(recipe=ck['recipe'], registration='Addendum 12, fit (a) read-outs', split='inner validation (outer test not read)', binding=ck['binding'], probe_cells=dict(train=int(len(ytr)), validation=int(len(yva))),
               atom_identity=probes, scene_retention=ret, content_reassignment=rea, untrained_control=bool(a.untrained), seconds=time.time() - t0)
    dst = run / ('design_readouts_untrained.json' if a.untrained else 'design_readouts.json'); dst.write_text(json.dumps(rec, indent=1)); log('written ' + str(dst))


if __name__ == '__main__':
    main()
