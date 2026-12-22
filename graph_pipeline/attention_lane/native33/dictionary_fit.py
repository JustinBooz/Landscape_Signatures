"""The one justified Biel native-token dictionary (Goal 12; contract §4 amended: one configuration, no sweep).
Justification: the SAME recipe and capacity as the certified 8 x 8 region dictionary (`lattice8_vitl_m32768_k64`: BatchTopK
Matryoshka, m 32,768, k 64, batch 8,192, lr 1e-3, 12 M L2-normalised training tokens, 5-km-block-style spatial hold-out,
fit to convergence under `v2/sae_fit_to_convergence_prereg.md` Amendment 1) applied to native 33 x 33 aligned tokens of the
matched Biel rows, so the arm C - B contrast isolates the dictionary's training tokens (native Biel patches vs national 8 x 8
cells), not its capacity or trainer. Trained through the certified trainer verbatim (`s36_region_sae.fit_rows`).
  sample : fit sample = E patches (support >= SUPPORT_MIN) of the matched rows OUTSIDE the experiment-2 outer-test blocks,
           balanced (no source above 40 %, no 500 m block above 2 %), 12 M tokens, dequantised int8 -> float16 memmap +
           token index (global_index, patch) + sha; 10 % of the 500 m blocks held out for the FVU curve (200 k eval tokens).
  fit    : one increment of the convergence chain (epochs E at lr L; resumes from ckpt.pt); summary.json as the region fit.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(REPO / 'graph_pipeline')); sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane')); sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane/native33')); sys.path.insert(0, str(REPO / 'scripts/archive_ingestion'))
from crop_cache import ROOT, OUT, matched_rows
TOK = OUT / 'tokens'; DICT = OUT / 'dictionary'; EXP2 = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_U8E8_20260930/main/partition.parquet'
M, K, BATCH, N_TOKENS, N_EVAL, BLOCK_M, SUPPORT_MIN_U8 = 32768, 64, 8192, 12_000_000, 200_000, 500.0, None
def log(m): print(f'[native33-dict {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def cmd_sample(a):
    from scene_graph_pass import SUPPORT_MIN
    smin = int(round(SUPPORT_MIN * 255)); DICT.mkdir(parents=True, exist_ok=True)
    rows = matched_rows('biel').set_index('global_index'); part = pd.read_parquet(EXP2)[['global_index', 'split', 'block']].set_index('global_index')
    shards = sorted([q for q in TOK.glob('biel_crops*.npz') if not q.name.endswith('.tmp.npz')]); rng = np.random.default_rng(a.seed)
    # pass 1: eligible (row, patch) counts per row with the block / source / test flags
    per_row = []
    for p in shards:
        with np.load(p) as zf: gi = zf['global_index']; sup = zf['support33']; done = zf['done']   # materialised once per shard
        for i in range(len(gi)):
            g = int(gi[i]); pr = part.loc[g] if g in part.index else None
            if not done[i] or pr is None or pr.split == 'test': continue
            per_row.append((str(p), i, g, str(rows.loc[g, 'source']), int(pr.block), int((sup[i] >= smin).sum())))
    df = pd.DataFrame(per_row, columns=['shard', 'i', 'global_index', 'source', 'block', 'n_e']); log(f'{len(df)} rows outside the outer-test blocks; {int(df.n_e.sum()):,} E patches')
    # hold-out: 10 % of blocks for the FVU curve
    blocks = df.block.unique(); rng.shuffle(blocks); ev_blocks = set(blocks[: max(1, len(blocks) // 10)]); df['is_eval'] = df.block.isin(ev_blocks)   # not 'eval': DataFrame.eval is a method
    # balance: sample rows with weights so that no source exceeds 40 % and no block 2 % of the tokens (weights = min of caps)
    def draw(sub, n):
        w = np.ones(len(sub)); src_share = sub.groupby('source').n_e.sum() / sub.n_e.sum(); blk_share = sub.groupby('block').n_e.sum() / sub.n_e.sum()
        w *= sub.source.map(lambda s: min(1.0, 0.40 / max(src_share[s], 1e-9))).to_numpy(); w *= sub.block.map(lambda b: min(1.0, 0.02 / max(blk_share[b], 1e-9))).to_numpy(); w *= sub.n_e.to_numpy(); w /= w.sum()
        per_row_tokens = a.tokens_per_row; n_rows = int(np.ceil(n / per_row_tokens)); pick = rng.choice(len(sub), size=min(n_rows, len(sub)), replace=n_rows > len(sub), p=w); return sub.iloc[pick]
    tr = draw(df[~df.is_eval], N_TOKENS); ev = draw(df[df.is_eval], N_EVAL)
    X = np.lib.format.open_memmap(DICT / 'fit_sample_fp16.npy', mode='w+', dtype=np.float16, shape=(N_TOKENS + N_EVAL, 1024)); idx = np.zeros((N_TOKENS + N_EVAL, 2), np.int64); n = 0; h = hashlib.sha256()
    written = {}
    for split, sel, target in (('train', tr, N_TOKENS), ('eval', ev, N_EVAL)):
        got = 0; sel = sel.sort_values('shard')
        for shard, grp in sel.groupby('shard', sort=False):            # one materialisation per shard: npz access is lazy and re-reads the whole array per index (2026-09-30 lesson)
            if got >= target: break
            with np.load(shard) as zf: al_q = zf['al_q']; al_s = zf['al_s']; sup = zf['support33']
            for r in grp.itertuples():
                if got >= target: break
                e = np.flatnonzero(sup[r.i] >= smin); take = rng.choice(e, size=min(a.tokens_per_row, len(e)), replace=False)
                t = al_q[r.i][take].astype(np.float32) * al_s[r.i][take].astype(np.float32)[:, None]; m = min(len(take), target - got)
                X[n:n + m] = t[:m].astype(np.float16); idx[n:n + m, 0] = r.global_index; idx[n:n + m, 1] = take[:m]; h.update(idx[n:n + m].tobytes()); n += m; got += m
            del al_q, al_s, sup
        written[split] = got; log(f'{split}: {got:,} tokens from {len(sel)} rows')
    X.flush(); del X; np.save(DICT / 'fit_sample_index.npy', idx[:n])
    rec = dict(n_train=N_TOKENS, n_eval=N_EVAL, n_written=int(n), n_train_written=int(written.get('train', 0)), n_eval_written=int(written.get('eval', 0)), shortfall_note='the draw stops when the drawn rows are exhausted; the fit uses n_train_written / n_eval_written', tokens_per_row=a.tokens_per_row, rows_outside_test=int(len(df)), eval_blocks=int(len(ev_blocks)), blocks=int(len(blocks)), sources_train=tr.source.value_counts().to_dict(), support_min_u8=smin, index_sha256=h.hexdigest(), seed=a.seed, m=M, k=K, batch=BATCH, lr=1e-3, recipe='lattice8_vitl_m32768_k64 recipe on native aligned tokens (L2-normalised by the trainer)', written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (DICT / 'fit_sample_receipt.json').write_text(json.dumps(rec, indent=1)); log(json.dumps({k: v for k, v in rec.items() if k != 'sources_train'})); return 0 if (written.get('train', 0) >= 0.5 * N_TOKENS and written.get('eval', 0) >= 0.5 * N_EVAL) else 2


def cmd_fit(a):
    import torch, s36_region_sae as S36
    rec = json.loads((DICT / 'fit_sample_receipt.json').read_text()); X = np.load(DICT / 'fit_sample_fp16.npy'); ntr = int(rec.get('n_train_written', rec['n_train'])); nev = int(rec.get('n_eval_written', rec['n_eval'])); tr = np.arange(ntr); ev = np.arange(ntr, ntr + nev)   # sample in RAM (18 GB fp16): random batch gathers from the exFAT memmap cost 7.4 s per batch (measured 2026-10-01 01:08) and left the card idle nev = int(rec.get('n_eval_written', rec['n_eval'])); tr = np.arange(ntr); ev = np.arange(ntr, ntr + nev)
    od = DICT / a.name; od.mkdir(parents=True, exist_ok=True); t0 = time.time()
    p, rep = S36.fit_rows(X, M, K, a.seed, tr, ev, a.device, epochs=a.epochs, batch=BATCH, ckpt_path=str(od / 'ckpt.pt'), verbose=True, lr=a.lr)
    np.save(od / 'atoms.npy', p['W_dec'].detach().cpu().numpy().astype(np.float16)); torch.save({kk: (v.detach().cpu() if hasattr(v, 'detach') else v) for kk, v in p.items()}, od / 'params.pt')
    rep.update(dict(config=a.name, dict=M, k=K, seed=a.seed, epochs_done=a.epochs, lr=a.lr, fit_sample_sha256=rec['index_sha256'], n_train=ntr, n_eval=nev, seconds=time.time() - t0, module_sha1=S36.module_sha(), at=time.strftime('%Y-%m-%dT%H:%M:%S')))
    (od / 'summary.json').write_text(json.dumps(rep, indent=1, default=float)); log(f"fit {a.name}: epochs {a.epochs} fvu {rep.get('eval_fvu_spatial_holdout'):.4f} dead {rep.get('dead_frac_eval'):.3f} {(time.time() - t0) / 60:.1f} min"); return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('sample'); s.add_argument('--seed', type=int, default=0); s.add_argument('--tokens-per-row', type=int, default=400)
    f = sp.add_parser('fit'); f.add_argument('--name', default='biel_native33_m32768_k64_s0_conv'); f.add_argument('--epochs', type=int, required=True); f.add_argument('--lr', type=float, default=1e-3); f.add_argument('--seed', type=int, default=0); f.add_argument('--device', default='cuda')
    a = ap.parse_args(); sys.exit(cmd_sample(a) if a.cmd == 'sample' else cmd_fit(a))
