"""Training for the compared conditions (registration §2) with inner-validation checkpoint selection: the outer test never
enters any choice. Reuses the experiment-1 collation, masks and losses unchanged; the encoder is model2.PlaceEncoder2."""
import sys, time, resource
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parents[1]))
import train as TR
import model as M
from model import losses
from .model2 import PlaceEncoder2, scheme_probs_for

DEFAULT_CFG = dict(TR.DEFAULT_CFG)


def scramble_rows(T, rows, kind, seed):
    sys.path.insert(0, str(Path(__file__).parents[1])); import run_experiment1 as R1
    return R1.scramble_training_rows(T, rows, kind, seed)


def train_condition(T, tr, va, cfg, device, mode='full', scramble=None, untrained=False, log=print, prefix=''):
    """mode: registration §2; scramble: None | 'within_image' | 'relations' | 'attention' (training rows only);
    untrained: random initialisation, no optimisation (the architectural baseline)."""
    torch.manual_seed(cfg['seed']); rng = np.random.default_rng(cfg['seed'])
    vocab = TR.VocabMap(T['atom_ids_raw'][tr], T['e_cell'][tr])
    model = PlaceEncoder2(vocab.size - 1, mode=mode, d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device)
    model.loss_opts = dict(cfg.get('loss_opts') or {})   # opt-in objective changes (S2); empty = the registered losses
    rec = dict(mode=mode, scramble=scramble, untrained=untrained, vocab_size=vocab.size - 1, params=int(sum(p.numel() for p in model.parameters())), curves=[], best_val=None, best_epoch=None, epochs_run=0, seconds=0.0)
    if untrained: model.eval(); return model, vocab, rec
    Tt = scramble_rows(T, tr, scramble, cfg['seed']) if scramble else T
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay']); probs = np.array(scheme_probs_for(mode)); probs = probs / probs.sum()
    best = (float('inf'), None, -1); t0 = time.time(); bad = 0
    # stop rule v2 (F51, 2026-10-02): the validation loss was computed under freshly sampled masks every epoch, so its ±0.01 noise ended runs
    # at patience 4 while the loss was still declining (arm C stopped at epoch 15 where its earlier run reached a lower loss at 24). v2 scores
    # validation under the SAME masks every epoch, keeps the lowest-loss checkpoint, and stops when no epoch improved the reference by min_delta
    # for `patience` epochs. Legacy configurations (no 'stop_rule') keep the earlier behaviour exactly.
    v2 = cfg.get('stop_rule') == 'v2'; md = cfg.get('min_delta', 1e-4); ref = float('inf'); stopped_by = 'cap'
    def run_epoch(idx, train):
        erng = rng if (train or not v2) else np.random.default_rng(cfg['seed'] + 7919)
        model.train(train); tot = {}; n = 0; order = rng.permutation(idx) if train else idx
        for s in range(0, len(order), cfg['batch']):
            ii = np.sort(order[s:s + cfg['batch']]); b = TR.batch_tensors(Tt if train else T, ii, vocab, device); b['use_attention'] = cfg['use_attention']
            mc, mp, mg, _ = TR.sample_masks(b, cfg['mask_rate'], probs, erng)
            if mode in ('content_nuisance', 'content_only', 'nuisance_only'): mp, mg = b['e_cell'].clone(), b['e_cell'].clone()   # the prior modes withhold position and geometry everywhere, so their heads train on every cell (the fair prior of registration §2)
            if mode == 'geometry_only': mc = b['e_cell'].clone()                                                              # content withheld everywhere: content heads train on every cell
            with torch.set_grad_enabled(train):
                out = model(b, mc, mp, mg); L = losses(model, out, b, mc, mp, mg, vocab.size - 1); total = sum(cfg['loss_weights'].get(k, 1.0) * v for k, v in L.items())
                if train: opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            for k, v in L.items(): tot[k] = tot.get(k, 0.0) + float(v) * len(ii)
            tot['total'] = tot.get('total', 0.0) + float(total) * len(ii); n += len(ii)
        return {k: v / max(n, 1) for k, v in tot.items()}
    for epoch in range(cfg['epochs']):
        trl = run_epoch(tr, True); val = run_epoch(va, False); rec['curves'].append(dict(epoch=epoch, train=trl, val=val, seconds=time.time() - t0))
        log(f"{prefix}epoch {epoch} train {trl['total']:.4f} inner-val {val['total']:.4f}")
        if v2:
            if val['total'] < best[0]: best = (val['total'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch)
            if val['total'] < ref - md: ref = val['total']; bad = 0
            else: bad += 1
        elif val['total'] < best[0] - 1e-4: best = (val['total'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch); bad = 0
        else: bad += 1
        if bad >= cfg['patience']: stopped_by = 'patience'; break
    model.load_state_dict(best[1]); model.eval()
    rec.update(stopped_by=stopped_by, stop_rule=cfg.get('stop_rule', 'legacy'), best_val=best[0], best_epoch=best[2], epochs_run=len(rec['curves']), seconds=time.time() - t0, peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    return model, vocab, rec


def fixed_masks(T, idx, rate=0.3, seed=0):
    """One fixed masking schedule shared by every compared model: (len(idx), 64) bool of withheld E cells."""
    rng = np.random.default_rng(seed); return (rng.random((len(idx), M.N_CELLS)) < rate) & T['e_cell'][idx]


@torch.no_grad()
def predict_withheld(model, T, idx, vocab, device, masks, batch=64):
    """Predictions of the cell + context heads for the withheld cells under the fixed schedule, per image: position accuracy,
    grid distance, log-depth prediction (all cells, for scoring elsewhere) and unknown score. Position and geometry are
    withheld on the masked cells for the full / geometry models; the content-bearing prior modes withhold them everywhere."""
    model.eval(); pos_acc = np.full(len(idx), np.nan); pos_dist = np.full(len(idx), np.nan); logd_pred = np.full((len(idx), M.N_CELLS), np.nan); unk = np.full((len(idx), M.N_CELLS), np.nan)
    for s in range(0, len(idx), batch):
        ii = idx[s:s + batch]; b = TR.batch_tensors(T, ii, vocab, device); u = torch.from_numpy(masks[s:s + batch]).to(device)
        outB = model(b, m_position=u); outC = model(b, m_geometry=u)
        pp = model.h_position(outB['cells_ctx']).argmax(-1); tgt = b['cell_index']; hit = (pp == tgt).float(); dist = (torch.abs(pp // M.GRID - tgt // M.GRID) + torch.abs(pp % M.GRID - tgt % M.GRID)).float()
        um = u.float(); cnt = um.sum(1)
        pos_acc[s:s + batch] = np.where(cnt.cpu().numpy() > 0, ((hit * um).sum(1) / cnt.clamp(min=1)).cpu().numpy(), np.nan)
        pos_dist[s:s + batch] = np.where(cnt.cpu().numpy() > 0, ((dist * um).sum(1) / cnt.clamp(min=1)).cpu().numpy(), np.nan)
        g = model.h_geometry(outC['cells_ctx']); logd_pred[s:s + batch] = g[..., 0].cpu().numpy(); unk[s:s + batch] = g[..., 1].cpu().numpy()
    return dict(pos_acc=pos_acc, pos_dist=pos_dist, logd_pred=logd_pred, unknown_score=unk)


@torch.no_grad()
def encode_all(model, T, idx, vocab, device, batch=64, scramble=None, replace=None):
    """Image codes, part latents and existence for idx. replace: dict(kind='content'|'geometry', partner=idx-aligned array of
    partner rows) for the replacement tests (§3 Q4): tokens of the partner scene substitute the named group at the same
    cell indices; the E mask stays the scene's own."""
    model.eval(); image = []; parts = []; exists = []
    for s in range(0, len(idx), batch):
        ii = idx[s:s + batch]; b = TR.batch_tensors(T, ii, vocab, device, scramble=scramble)
        if replace is not None:
            bp = TR.batch_tensors(T, replace['partner'][s:s + batch], vocab, device)
            keys = ('atom_ids', 'atom_act', 'aligned') if replace['kind'] == 'content' else ('logd', 'disp', 'valid_share', 'tier', 'normal', 'horizon', 'cell_index', 'pos')
            for k in keys: b[k] = torch.where(b['e_cell'][..., None] if b[k].dim() == 3 else b['e_cell'], bp[k], b[k]) if k not in ('cell_index', 'pos') else b[k]
        out = model(b); p, ex = model.parts(out['cells'], b['part_labels'])
        image.append(out['image'].cpu().numpy()); parts.append(p.cpu().numpy()); exists.append(ex.cpu().numpy())
    return dict(image=np.concatenate(image), parts=np.concatenate(parts), exists=np.concatenate(exists))
