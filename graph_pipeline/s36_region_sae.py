#!/usr/bin/env python
"""s36_region_sae — the region-level atom inventory (prereg `v2/region_sae_prereg.md`,
REGISTERED 2026-09-02 19:20, Amendment 1 19:40).

TopK SAEs over ViT-L aligned 8x8 region tokens (L2-normalized rows; Amendment 1), the
registered CLS-SAE recipe run through the CERTIFIED trainer verbatim (`sae_fitpath.fit_streaming`
— the region memmap is served through the `iio.load_rows` interface for the duration of the
call; interrogation/* is never edited). Grid: dict {16384, 32768} x k {32, 64} x seeds {0,1,2},
primary 32768/64; 4x4 check arm on four views (ViT-L pooled + Layer-A 7B/AIM/V-JEPA2), dict
16384 / k 32 / 3 seeds. Fit rows = the registration-1 gather memmaps (fit sample, 5 km-block
held-out split); scoring = ALL 16.58M x 64 regions (per-shard CSR, full top-k codes).
Links (reg. 2 §5): region<->CLS atoms by image co-firing and the 4x4 three-backbone check
through the certified `sae_match.match_backbones`; seed stability; position / nuisance /
geography panels. Battery FIRST: (a) nested planted features + position atom -> layout badge,
(b) co-firing link recovery (children linked at T1, unrelated not), (c) 2x2 max-pool link.
Marker `outputs_synthetic/region_sae_battery/REGION_SAE_BATTERY_CERTIFIED.marker` (module-sha
pinned; also requires the certified `sae_match` battery marker). Real stages refuse without it
and without PATCH_STREAM_CERTIFIED.marker. Standalone, NOT in run_pipeline.STEPS.
"""
import argparse
import contextlib
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(R, "scripts/archive_ingestion"))
from interrogation import sae as SAE            # noqa: E402  (certified fit primitives)
from interrogation import sae_match as SM       # noqa: E402  (certified matcher + battery)
from interrogation import sae_fitpath as FP     # noqa: E402  (certified streaming trainer)
from interrogation import io as iio             # noqa: E402

BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "region_sae_battery")
MARKER = os.path.join(BATTERY_DIR, "REGION_SAE_BATTERY_CERTIFIED.marker")
OUT_META = os.path.join(HERE, "outputs_v2_vitl")
STREAM_MARKER = os.path.join(OUT_META, "PATCH_STREAM_CERTIFIED.marker")
PARTIAL = os.environ.get("S36_ALLOW_PARTIAL") == "1"
AXES_OUT = os.path.join(OUT_META, "region_axes" + ("_PARTIAL_DRYRUN" if PARTIAL else ""))
GATHER = os.path.join(AXES_OUT, "gather")
OUT = os.path.join(OUT_META, "region_sae" + ("_PARTIAL_DRYRUN" if PARTIAL else ""))
MANIFEST = os.path.join(HERE, "outputs_v2_7b/manifest.parquet")
LAYER_A = {"7b": os.path.join(R, "training_data_v2_7b"), "aim": os.path.join(R, "training_data_v2_aim"),
           "vjepa2": os.path.join(R, "training_data_v2_vjepa2")}
GRID8 = [(32768, 64), (32768, 32), (16384, 64), (16384, 32)]
GRID4 = [(16384, 32)]
SEEDS = (0, 1, 2)
PRIMARY = (32768, 64)
LAYOUT_R2 = 0.5
SEED = 20260902


def log(m):
    print(f"[s36 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def module_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


def l2(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)


# =============================================================================
# Serving a region memmap through the certified trainer's row interface
# =============================================================================
@contextlib.contextmanager
def serve_rows(name, X):
    """For the duration of the block, `iio.load_rows(name, idx)` / `iio.embeddings_shape(name)`
    read L2-normalized float32 rows of the memmap X (the certified trainer is otherwise bound
    to a variant's CLS mmap). Other variants are untouched."""
    o_load, o_shape = iio.load_rows, iio.embeddings_shape

    def load_rows(variant, idx, dtype=np.float32):
        if variant == name:
            return l2(X[np.asarray(idx)]).astype(dtype)
        return o_load(variant, idx, dtype)

    def embeddings_shape(variant="7b"):
        return tuple(X.shape) if variant == name else o_shape(variant)
    iio.load_rows, iio.embeddings_shape = load_rows, embeddings_shape
    FP.iio.load_rows, FP.iio.embeddings_shape = load_rows, embeddings_shape
    try:
        yield
    finally:
        iio.load_rows, iio.embeddings_shape = o_load, o_shape
        FP.iio.load_rows, FP.iio.embeddings_shape = o_load, o_shape


def fit_rows(X, dict_size, k, seed, train_idx, eval_idx, device, epochs=2, batch=8192,
             ckpt_path=None, max_steps=None, verbose=True, lr=1e-3):
    """The certified streaming fit on memmap rows (Matryoshka on, checkpoints/resume). `lr` is the trainer's
    constant post-warm-up rate (default unchanged); the convergence amendment lowers it for the cooldown phases."""
    with serve_rows("__region__", X):
        return FP.fit_streaming("__region__", train_idx, eval_idx, dict_size, k, epochs=epochs,
                                batch=batch, seed=seed, device=device, matryoshka=True,
                                ckpt_path=ckpt_path, max_steps=max_steps, verbose=verbose, lr=lr)


def encode_rows(p, X, batch=8192):
    def it():
        for s in range(0, len(X), batch):
            yield l2(X[s:s + batch])
    return SAE.encode_csr(p, it(), len(X), batch=batch)


# =============================================================================
# Panels
# =============================================================================
def position_r2_sparse(A, cell, n_cells):
    """One-way R^2 of each atom's activation on cell index; A CSR (n, M), cell (n,)."""
    from scipy import sparse
    A = A.tocsr()
    n, M = A.shape
    cell = np.asarray(cell)
    cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
    G = sparse.csr_matrix((np.ones(n), (cell, np.arange(n))), shape=(n_cells, n))
    S = np.asarray((G @ A).todense())                     # (n_cells, M) sums per cell
    mean_all = np.asarray(A.sum(0)).ravel() / n
    cell_mean = S / np.maximum(cnt, 1)[:, None]
    between = (cnt[:, None] * (cell_mean - mean_all) ** 2).sum(0)
    sq = np.asarray(A.multiply(A).sum(0)).ravel()
    tot = sq - n * mean_all ** 2
    return between / np.maximum(tot, 1e-12)


def frame_max(A, F, cells):
    """(F*cells, M) CSR -> (F, M) CSR of per-frame max activation."""
    from scipy import sparse
    A = A.tocsr()
    parts = []
    step = 4096
    for f0 in range(0, F, step):
        f1 = min(F, f0 + step)
        blk = A[f0 * cells:f1 * cells]
        d = blk.toarray().reshape(f1 - f0, cells, -1).max(1)
        parts.append(sparse.csr_matrix(d))
    return sparse.vstack(parts).tocsr()


def maxpool_8_to_4(A, F):
    """(F*64, M) CSR -> (F*16, M) CSR, max over each 2x2 sub-block."""
    from scipy import sparse
    A = A.tocsr()
    parts = []
    step = 2048
    for f0 in range(0, F, step):
        f1 = min(F, f0 + step)
        d = A[f0 * 64:f1 * 64].toarray().reshape(f1 - f0, 4, 2, 4, 2, -1).max((2, 4))
        parts.append(sparse.csr_matrix(d.reshape((f1 - f0) * 16, -1)))
    return sparse.vstack(parts).tocsr()


@contextlib.contextmanager
def no_ot_arm():
    """The matcher's OT arm is REPORTED, NOT GATED (design_sae_crossmodel §8c Amendment 4); on
    the 32k x 32k live blocks of the region links its float64 couplings are ~8.6 GB per
    temporary. It is skipped for region links (reg. 2 Amendment 2); T1/T2 tiers, the null and
    the significance routes are untouched."""
    orig = SM.ot_partners
    SM.ot_partners = lambda C, reg=0.05, mass_frac=0.5: (np.full(C.shape[0], -1, np.int64),
                                                         np.zeros(C.shape[0], np.float32),
                                                         np.zeros(C.shape[0], bool))
    try:
        yield
    finally:
        SM.ot_partners = orig


def match(Aa, Ab, blocks, n_perm, seed=0):
    with no_ot_arm():
        return SM.match_backbones(Aa, Ab, blocks, q=0.01, n_perm=n_perm, top=64, seed=seed)


def save_codes(path, A):
    """Compact per-shard CSR: indices int16 (dict <= 32768), data fp16, indptr int64 — 4 B per entry
    (~270 GB corpus-wide) instead of scipy's int32+fp32 (8 B, 531 GiB measured 2026-09-05)."""
    A = A.tocsr()
    assert A.shape[1] <= 32768, "int16 indices need dict <= 32768"
    np.savez(path, shape=np.array(A.shape, np.int64), indptr=A.indptr.astype(np.int64),
             indices=A.indices.astype(np.int16), data=A.data.astype(np.float16))


def load_codes(path):
    from scipy import sparse
    z = np.load(path)
    return sparse.csr_matrix((z["data"].astype(np.float32), z["indices"].astype(np.int32), z["indptr"]),
                             shape=tuple(int(x) for x in z["shape"]))


def t1_pairs(m):
    """T1 = mutual-best AND significant under the block-shuffle null (A-side BH family)."""
    sig = np.asarray(m["significant"])
    return {(int(i), int(j)) for i, j in m["mutual_best"] if sig[i]}


# =============================================================================
# Battery
# =============================================================================
def gen_nested_frames(n_frames=600, cells=16, d=96, n_frame_atoms=24, n_cell_atoms=24,
                      k_frame=2, k_cell=2, noise=0.03, seed=0):
    """Rows = frame x cell. Frame atoms: codes shared by all cells of a frame. Cell atoms:
    per-row codes. One POSITION atom: fires on a fixed cell subset (top row) in every frame.
    Returns X, dictionaries, planted codes (row-level), frame-level scene codes."""
    rng = np.random.default_rng(seed)
    n = n_frames * cells
    D = rng.standard_normal((n_frame_atoms + n_cell_atoms + 1, d))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    fr_codes = np.zeros((n_frames, n_frame_atoms), np.float32)
    for f in range(n_frames):
        on = rng.choice(n_frame_atoms, size=k_frame, replace=False)
        fr_codes[f, on] = rng.uniform(0.8, 2.0, size=k_frame)
    cell_codes = np.zeros((n, n_cell_atoms), np.float32)
    for i in range(n):
        on = rng.choice(n_cell_atoms, size=k_cell, replace=False)
        cell_codes[i, on] = rng.uniform(0.8, 2.0, size=k_cell)
    cell = np.tile(np.arange(cells), n_frames)
    pos_codes = ((cell < cells // 4) * rng.uniform(0.8, 2.0, size=n)).astype(np.float32)[:, None]
    codes = np.concatenate([np.repeat(fr_codes, cells, 0), cell_codes, pos_codes], 1)
    X = codes @ D + noise * rng.standard_normal((n, d))
    return X.astype(np.float32), D, codes, fr_codes, cell


def fit_small(X, dict_size, k, device):
    """The certified battery's PRODUCTION fit config (sae.run_battery: epochs 120, batch 256,
    Matryoshka on) — recipe fidelity for the synthetic arms."""
    return SAE.fit_sae(X, dict_size=dict_size, k=k, epochs=120, batch=256, seed=0, device=device,
                       matryoshka=True, verbose=False)


def resume_lr_arm(tmp):
    """F18 arm (2026-09-17): a fit checkpointed past warm-up and resumed with a NEW learning rate must train at that
    rate (optimizer param_groups) and must keep its BatchTopK threshold EMA across the resume. Synthetic rows, CPU."""
    import torch
    rng = np.random.default_rng(7)
    X = rng.standard_normal((6000, 64)).astype(np.float32)
    tr, ev = np.arange(5000), np.arange(5000, 6000)
    ck = os.path.join(tmp, "resume_arm.ckpt.pt")
    with serve_rows("__resume_arm__", X):
        p1, r1 = FP.fit_streaming("__resume_arm__", tr, ev, 256, 8, epochs=1, batch=8, lr=1e-3, seed=0, device="cpu",
                                  matryoshka=True, ckpt_path=ck, ckpt_every=100, verbose=False)      # 625 steps > 400 warm-up
        c1 = torch.load(ck, map_location="cpu", weights_only=False)
        p2, r2 = FP.fit_streaming("__resume_arm__", tr, ev, 256, 8, epochs=2, batch=8, lr=1e-4, seed=0, device="cpu",
                                  matryoshka=True, ckpt_path=ck, ckpt_every=100, verbose=False)      # resume at lr/10
    c2 = torch.load(ck, map_location="cpu", weights_only=False)
    lr_after = float(c2["opt"]["param_groups"][0]["lr"])
    out = {"steps_before": int(c1["step"]), "lr_in_ckpt_before": float(c1["opt"]["param_groups"][0]["lr"]),
           "lr_effective_after_resume": lr_after, "lr_reported": float(r2.get("lr_effective", -1)),
           "thresh_before": None if c1.get("thresh_ema") is None else float(c1["thresh_ema"]),
           "thresh_after": None if c2.get("thresh_ema") is None else float(c2["thresh_ema"])}
    out["pass"] = bool(c1["step"] > 400 and abs(lr_after - 1e-4) < 1e-9 and abs(out["lr_reported"] - 1e-4) < 1e-9
                       and out["thresh_before"] is not None and out["thresh_after"] is not None)
    return out


def run_battery(device="cpu"):
    os.makedirs(BATTERY_DIR, exist_ok=True)
    if not SM.marker_valid():
        raise SystemExit("REFUSED: the certified sae_match battery marker is missing/stale — "
                         "run `interrogation/sae.py battery` first")
    res, gates = {}, {}
    # (a) nested planted features + position atom
    X, D, codes, fr_codes, cell = gen_nested_frames(seed=0)
    n_frames, cells = fr_codes.shape[0], 16
    p, rep = fit_small(l2(X), 96, 5, device)
    A = encode_rows(p, X)
    W = p["W_dec"].detach().cpu().numpy()
    rec = SM.recovery_stats(W, D / np.linalg.norm(D, axis=1, keepdims=True), codes, A)
    r2 = position_r2_sparse(A, cell, cells)
    live = np.asarray((A > 0).sum(0)).ravel() >= 10
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    pos_atom = int(np.argmax(np.abs(Wn @ D[-1])))
    badged = np.flatnonzero((r2 >= LAYOUT_R2) & live)
    res["a_nested"] = {"recovery": rec, "n_live": int(live.sum()), "position_atom": pos_atom,
                       "position_atom_r2": float(r2[pos_atom]), "n_layout_badged": int(badged.size),
                       "badged": badged.tolist(), "max_r2_non_position": float(np.max(np.delete(r2, pos_atom)[live[np.arange(96) != pos_atom]]))}
    gates["a_atoms_recovered"] = rec["recovered_frac_cos80"] >= 0.9 and rec["median_cos"] >= 0.9
    gates["a_layout_badge_on_position_only"] = bool(badged.size == 1 and badged[0] == pos_atom)
    log(f"(a) nested: recovery {json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()})}, "
        f"position atom {pos_atom} r2 {r2[pos_atom]:.3f}, badged {badged.tolist()}")
    # (b) co-firing link: region atoms (frame-max) vs planted scene codes; children = frame atoms
    Fm = frame_max(A, n_frames, cells)                      # (n_frames, 96)
    scene = np.concatenate([fr_codes, np.random.default_rng(3).random((n_frames, 8)) *
                            (np.random.default_rng(4).random((n_frames, 8)) < 0.15)], 1).astype(np.float32)
    blocks = SM.battery_blocks(n_frames, block=40, seed=0)
    m = SM.match_backbones(Fm.toarray(), scene, blocks, q=0.01, n_perm=50, top=64, seed=0)
    # which recovered atoms are the planted frame atoms (by decoder cosine)
    S = np.abs(Wn @ D[:24].T)
    fr_atom_of = S.argmax(1); is_frame_atom = S.max(1) >= 0.9
    pairs = t1_pairs(m)
    hits = sum(1 for a in np.flatnonzero(is_frame_atom) if (int(a), int(fr_atom_of[a])) in pairs)
    false = sum(1 for (a, b) in pairs if b >= 24)            # links into the 8 unrelated scene atoms
    planted_b = set(int(fr_atom_of[a]) for a in np.flatnonzero(is_frame_atom))
    covered_b = set(b for (a, b) in pairs if is_frame_atom[a] and fr_atom_of[a] == b)
    res["b_cofiring"] = {"n_frame_atoms_recovered": int(is_frame_atom.sum()), "t1_hits": int(hits),
                         "n_planted_recovered": len(planted_b), "n_planted_covered_t1": len(covered_b),
                         "n_pairs_t1": len(pairs), "false_links_to_unrelated": int(false),
                         "n_mutual_best": len(m["mutual_best"]), "n_significant_a": int(np.asarray(m["significant"]).sum())}
    gates["b_children_linked_t1"] = bool(planted_b and len(covered_b) >= 0.9 * len(planted_b))
    gates["b_no_false_links"] = false == 0
    log(f"(b) co-firing: {hits}/{int(is_frame_atom.sum())} planted children linked at T1, false {false}")
    # (c) 2x2 max-pool link: a 4x4 view whose codes = pooled 8x8 codes + private atoms
    X8, D8, codes8, fr8, cell8 = gen_nested_frames(n_frames=300, cells=64, seed=5)
    p8, _ = fit_small(l2(X8), 96, 5, device)
    A8 = encode_rows(p8, X8)
    A8p = maxpool_8_to_4(A8, 300)                             # (300*16, 96)
    codes4 = codes8.reshape(300, 4, 2, 4, 2, -1).max((2, 4)).reshape(300 * 16, -1)
    rng = np.random.default_rng(11)
    priv = (rng.random((300 * 16, 6)) < 0.1) * rng.uniform(0.8, 2.0, size=(300 * 16, 6))
    view4 = np.concatenate([codes4, priv], 1).astype(np.float32)
    blocks4 = np.repeat(SM.battery_blocks(300, block=25, seed=1), 16)
    m4 = SM.match_backbones(A8p.toarray(), view4, blocks4, q=0.01, n_perm=50, top=64, seed=0)
    pairs4 = t1_pairs(m4)
    W8 = p8["W_dec"].detach().cpu().numpy(); W8 /= np.maximum(np.linalg.norm(W8, axis=1, keepdims=True), 1e-12)
    S8 = np.abs(W8 @ D8.T); atom_of8 = S8.argmax(1); good8 = S8.max(1) >= 0.9
    hits4 = sum(1 for a in np.flatnonzero(good8) if (int(a), int(atom_of8[a])) in pairs4)
    false4 = sum(1 for (a, b) in pairs4 if b >= codes8.shape[1])
    # planted-atom COVERAGE: a planted atom split across two SAE atoms can only be mutual-best
    # for one of them (the matcher's 1-1 semantics) — the gate is per PLANTED atom
    planted_rec = set(int(atom_of8[a]) for a in np.flatnonzero(good8))
    covered = set(b for (a, b) in pairs4 if good8[a] and atom_of8[a] == b)
    res["c_maxpool_link"] = {"n_sae_atoms_recovered": int(good8.sum()), "t1_hits_per_sae_atom": int(hits4),
                             "n_planted_recovered": len(planted_rec), "n_planted_covered_t1": len(covered),
                             "false": int(false4)}
    gates["c_pooled_atoms_linked_t1"] = bool(planted_rec and len(covered) >= 0.9 * len(planted_rec))
    gates["c_no_false_links"] = false4 == 0
    log(f"(c) max-pool link: planted covered at T1 {len(covered)}/{len(planted_rec)} "
        f"(per SAE atom {hits4}/{int(good8.sum())}), false {false4}")
    res["gates"] = gates
    res["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    for g, v in gates.items():
        log(f"gate {g}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {res['verdict']}")
    json.dump(res, open(os.path.join(BATTERY_DIR, "battery_report.json"), "w"), indent=1, default=float)
    if res["verdict"] == "PASS":
        import tempfile
        _arm = resume_lr_arm(tempfile.mkdtemp(prefix="s36_resume_arm_"))
        log(f"battery F18 resume-lr arm: {_arm}")
        if not _arm["pass"]:
            raise SystemExit("[s36] battery FAIL: resume does not apply the new learning rate / keep thresh_ema (F18)")
        json.dump({"verdict": "PASS", "module_sha1": module_sha(), "sae_match_marker": json.load(open(SM.MARKER)),
                   "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(MARKER, "w"))
        log(f"marker written: {MARKER}")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if res["verdict"] == "PASS" else 1


def marker_valid():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("module_sha1") == module_sha()


# =============================================================================
# Real data
# =============================================================================
VIEWS4 = ["vitl", "7b", "aim", "vjepa2"]
CLS_CODES = os.path.join(HERE, "outputs_v2_7b/interrogation/sae_native4096_m32768_k64_codes.npz")
CLS_ATOMS = os.path.join(HERE, "outputs_v2_7b/interrogation/sae_native4096_m32768_k64_atoms.npy")


def _refuse():
    if not marker_valid():
        raise SystemExit("REFUSED: region-SAE battery marker missing/stale — run `battery`")
    if not PARTIAL and not os.path.exists(STREAM_MARKER):
        raise SystemExit("REFUSED: PATCH_STREAM_CERTIFIED.marker missing (S36_ALLOW_PARTIAL=1 for a dry-run)")
    if not os.path.exists(os.path.join(GATHER, "gather_meta.json")):
        raise SystemExit(f"REFUSED: registration-1 gather not found at {GATHER} (run s35 gather first)")


def frames():
    import pandas as pd
    return pd.read_parquet(os.path.join(GATHER, "frames.parquet")), json.load(open(os.path.join(GATHER, "gather_meta.json")))


def split_rows(fr, cells, frac=0.05, seed=SEED):
    """Held-out 5 km-block split at FRAME level, expanded to rows (frame-major)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(fr.block5km.values)
    ev = set(rng.choice(uniq, size=max(1, int(len(uniq) * frac)), replace=False).tolist())
    is_ev = np.isin(fr.block5km.values, list(ev))
    fi = np.arange(len(fr))
    rows = lambda m: (np.repeat(fi[m], cells) * cells + np.tile(np.arange(cells), int(m.sum())))
    return rows(~is_ev), rows(is_ev)


TAG = os.environ.get("S36_TAG", "")        # Amendment 3 (2026-09-06): "e20" = 20-epoch refit of the 8x8 configs


def cfg_name(lat, view, m, k, seed):
    """Config directory name; the fit-budget tag applies to the 8x8 ViT-L configs only (the 4x4
    Layer-A check arm keeps its registered 2-epoch fits)."""
    return f"lattice{lat}_{view}_m{m}_k{k}_s{seed}" + (f"_{TAG}" if TAG and lat == 8 else "")


def view_path(lat, view):
    return os.path.join(GATHER, "fit8_aligned.npy" if lat == 8 else f"fit4_{view}.npy")


def load_params(path, device):
    import torch
    d = torch.load(path, map_location=device, weights_only=False)
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in d.items()}


def cmd_fit(a):
    """The registered grid through the certified streaming trainer; per config: atoms npy,
    params pt, summary json, fit-sample codes npz. Resumable per config."""
    import torch
    from scipy import sparse
    _refuse()
    fr, meta = frames()
    F = len(fr)
    jobs = [(8, "vitl", m, k, sd) for (m, k) in GRID8 for sd in SEEDS]
    jobs += [(4, v, m, k, sd) for v in VIEWS4 for (m, k) in GRID4 for sd in SEEDS]
    if a.only:
        jobs = [j for j in jobs if cfg_name(*j) in a.only]
    if a.primary_only:
        jobs = [j for j in jobs if (j[0] == 8 and (j[2], j[3]) == PRIMARY) or j[0] == 4]
    log(f"fit: {len(jobs)} configs on {F:,} fit frames (device {a.device})")
    for lat, view, m, k, sd in jobs:
        name = cfg_name(lat, view, m, k, sd)
        od = os.path.join(OUT, name); os.makedirs(od, exist_ok=True)
        if os.path.exists(os.path.join(od, "summary.json")):
            continue
        cells = 64 if lat == 8 else 16
        X = np.load(view_path(lat, view), mmap_mode="r")
        tr, ev = split_rows(fr, cells)
        t0 = time.time()
        p, rep = fit_rows(X, m, k, sd, tr, ev, a.device, epochs=a.epochs, batch=a.batch,
                          ckpt_path=os.path.join(od, "ckpt.pt"), max_steps=a.max_steps, verbose=True, lr=a.lr)
        W = p["W_dec"].detach().cpu().numpy()
        np.save(os.path.join(od, "atoms.npy"), W.astype(np.float16))
        torch.save({kk: (v.detach().cpu() if hasattr(v, "detach") else v) for kk, v in p.items()},
                   os.path.join(od, "params.pt"))
        codes = encode_rows(p, X, batch=a.batch)
        sparse.save_npz(os.path.join(od, "fit_codes.npz"), codes)
        rep.update({"config": name, "lattice": lat, "view": view, "dict": m, "k": k, "seed": sd,
                    "n_rows": int(len(X)), "cells": cells, "fit_codes_nnz": int(codes.nnz),
                    "mean_l0": float(codes.nnz / len(X)), "seconds": time.time() - t0, "lr": a.lr,
                    "partial": PARTIAL, "module_sha1": module_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        json.dump(rep, open(os.path.join(od, "summary.json"), "w"), indent=1, default=float)
        log(f"fit {name}: fvu {rep.get('eval_fvu_spatial_holdout'):.4f}, dead {rep.get('dead_frac_eval'):.3f}, "
            f"L0 {rep['mean_l0']:.1f}, {(time.time() - t0) / 60:.1f} min")
    return 0


def _acc_init(M, n_cells, n_src, n_type, n_month, n_blk):
    z = lambda *sh: np.zeros(sh, np.float64)
    return {"count": z(M), "sum": z(M), "sq": z(M), "max": z(M), "cell_sum": z(n_cells, M),
            "cell_cnt": z(n_cells), "src_sum": z(n_src, M), "src_cnt": z(n_src), "type_sum": z(n_type, M),
            "type_cnt": z(n_type), "ugc_sum": z(2, M), "ugc_cnt": z(2), "month_sum": z(n_month, M),
            "month_cnt": z(n_month), "blk_sum": np.zeros((n_blk, M), np.float32), "blk_cnt": z(n_blk),
            "frame_fire_cells": z(M), "frame_present": z(M), "n_rows": 0, "n_frames": 0}


def _acc_add(acc, A, cell, src, typ, ugc, month, blk, cells):
    """A: CSR (n_rows, M) of one shard; row-level categorical vectors; frame-level roll-ups."""
    from scipy import sparse
    n = A.shape[0]
    acc["count"] += np.asarray((A > 0).sum(0)).ravel()
    acc["sum"] += np.asarray(A.sum(0)).ravel()
    acc["sq"] += np.asarray(A.multiply(A).sum(0)).ravel()
    acc["max"] = np.maximum(acc["max"], A.max(0).toarray().ravel())

    def grp(vec, n_g, key_sum, key_cnt):
        G = sparse.csr_matrix((np.ones(n), (vec, np.arange(n))), shape=(n_g, n))
        acc[key_sum] += np.asarray((G @ A).todense()) if key_sum != "blk_sum" else 0
        if key_sum == "blk_sum":
            acc["blk_sum"] += np.asarray((G @ A).todense()).astype(np.float32)
        acc[key_cnt] += np.bincount(vec, minlength=n_g)
    grp(cell, acc["cell_sum"].shape[0], "cell_sum", "cell_cnt")
    grp(src, acc["src_sum"].shape[0], "src_sum", "src_cnt")
    grp(typ, acc["type_sum"].shape[0], "type_sum", "type_cnt")
    grp(ugc, 2, "ugc_sum", "ugc_cnt")
    grp(month, acc["month_sum"].shape[0], "month_sum", "month_cnt")
    grp(blk, acc["blk_sum"].shape[0], "blk_sum", "blk_cnt")
    Fn = n // cells
    fired = (A > 0).astype(np.float32)
    Gf = sparse.csr_matrix((np.ones(n), (np.repeat(np.arange(Fn), cells), np.arange(n))), shape=(Fn, n))
    per_frame = np.asarray((Gf @ fired).todense())              # cells firing per frame per atom
    acc["frame_fire_cells"] += per_frame.sum(0)
    acc["frame_present"] += (per_frame > 0).sum(0)
    acc["n_rows"] += n; acc["n_frames"] += Fn


def _cats(man_sub):
    src = man_sub.source.fillna("?").astype(str).values
    typ = man_sub.image_type.fillna("?").astype(str).values
    ugc = man_sub.is_ugc.fillna(False).astype(bool).values.astype(int)
    month = np.nan_to_num(man_sub.capture_date.dt.month.values.astype(float), nan=0).astype(int)
    return src, typ, ugc, month


def cmd_score(a):
    """Corpus-wide codes for the PRIMARY 8x8 config (seed 0): per-shard CSR npz + token norms,
    resumable index, plus the per-atom panel accumulators (single pass)."""
    import torch
    import pandas as pd
    from scipy import sparse
    import extract_vitl_patch_stream as X
    _refuse()
    name = cfg_name(8, "vitl", *PRIMARY, 0)
    od = os.path.join(OUT, name)
    p = load_params(os.path.join(od, "params.pt"), a.device)
    M = p["_meta"]["dict_size"]
    man = pd.read_parquet(MANIFEST, columns=["global_index", "embedding_file", "row_index_in_file", "source",
                                             "image_type", "is_ugc", "capture_date", "lv95_easting", "lv95_northing"])
    man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True)
    man["capture_date"] = pd.to_datetime(man.capture_date, errors="coerce")
    src_cats = sorted(man.source.fillna("?").astype(str).unique()); type_cats = sorted(man.image_type.fillna("?").astype(str).unique())
    blk = (np.floor(man.lv95_easting.values / 5000).astype(np.int64) * 100000 + np.floor(man.lv95_northing.values / 5000).astype(np.int64))
    blk_cats, blk_idx = np.unique(blk, return_inverse=True)
    man["blk"] = blk_idx
    # root with enough space for the full codes (~ N*64 rows x (64 idx int32 + 64 val fp32) ~ 270 GB at k=64):
    # per-shard CSR npz; pick the root with the most free space above its floor (DISK_1 NTFS-FUSE is
    # acceptable here: sequential per-shard writes), refuse if none fits
    need_gb = 16_576_564 * 64 * p["_meta"]["k"] * 4 / 2**30 * 1.05      # int16 idx + fp16 val
    if getattr(a, "root", None):                       # user ruling 2026-09-05 ("Just use disk 1"): explicit root, no fallback
        root = a.root
        os.makedirs(root, exist_ok=True)
        free_best = X.free_gb(root) - X.FLOOR_GB
    else:
        cands = [(X.free_gb(r) - X.FLOOR_GB, r) for r in X.ROOTS if os.path.isdir(os.path.dirname(r)) or os.path.ismount(os.path.dirname(r))]
        cands = [(f, r) for f, r in cands if f > 0]
        free_best, root = max(cands) if cands else (0, X.pick_root())
    log(f"score: need ~{need_gb:.0f} GiB for full codes; root {root} has {free_best:.0f} GiB above its 40 G floor")
    if free_best < need_gb and not PARTIAL:
        raise SystemExit(f"REFUSED: {root} has only {free_best:.0f} GiB above the floor for ~{need_gb:.0f} GiB of codes — ask the user (no fallback)")
    os.makedirs(root, exist_ok=True)
    sd = os.path.join(root, "region_sae_codes" + ("_PARTIAL_DRYRUN" if PARTIAL else ""), name)
    os.makedirs(sd, exist_ok=True)
    link = os.path.join(od, "codes")
    if not os.path.islink(link):
        os.symlink(sd, link)
    prog_p = os.path.join(sd, "score_progress.json")
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {}
    acc_p = os.path.join(sd, "panel_acc.npz")
    acc = None
    if prog and os.path.exists(acc_p):
        z = np.load(acc_p)
        acc = {k: z[k] for k in z.files}; acc["n_rows"] = int(acc["n_rows"]); acc["n_frames"] = int(acc["n_frames"])
    vidx = X.load_index()
    stems = sorted(vidx) if not a.max_stems else sorted(vidx)[:a.max_stems]
    grp = man.groupby("stem")
    t0 = time.time()
    for i, st in enumerate(stems):
        if st in prog:
            continue
        sh = torch.load(os.path.join(vidx[st], st + X.PATCH_SUFFIX), map_location="cpu", weights_only=False)
        q, sc = sh["q"].numpy(), sh["scale"].numpy()
        n = len(q)
        g = grp.get_group(st).sort_values("row_index_in_file")
        assert len(g) == n and (g.row_index_in_file.values == np.arange(n)).all(), f"{st}: manifest rows != shard rows"
        T = X.dequantize_np(q, sc).reshape(n * 64, 1024)
        norms = np.linalg.norm(T, axis=1).astype(np.float16)
        A = SAE.encode_csr(p, (l2(T[s0:s0 + a.batch]) for s0 in range(0, len(T), a.batch)), len(T), batch=a.batch)
        save_codes(os.path.join(sd, st + ".codes.npz"), A)                        # compact int16/fp16 CSR
        np.save(os.path.join(sd, st + ".norms.npy"), norms)
        np.save(os.path.join(sd, st + ".global_index.npy"), g.global_index.values.astype(np.int64))
        src, typ, ugc, month = _cats(g)
        if acc is None:
            acc = _acc_init(M, 64, len(src_cats), len(type_cats), 13, len(blk_cats))
        cell = np.tile(np.arange(64), n)
        rep = lambda v: np.repeat(v, 64)
        _acc_add(acc, A, cell, rep(pd.Index(src_cats).get_indexer(src)), rep(pd.Index(type_cats).get_indexer(typ)),
                 rep(ugc), rep(month), rep(g.blk.values), 64)
        prog[st] = n
        if (i + 1) % 10 == 0 or i + 1 == len(stems):
            np.savez(acc_p + ".tmp.npz", **acc); os.replace(acc_p + ".tmp.npz", acc_p)
            json.dump(prog, open(prog_p, "w"))
            log(f"  score {i + 1}/{len(stems)} shards, {sum(prog.values()):,} frames, {(time.time() - t0) / 60:.1f} min")
    if acc is not None:
        np.savez(acc_p + ".tmp.npz", **acc); os.replace(acc_p + ".tmp.npz", acc_p)
    json.dump(prog, open(prog_p, "w"))
    json.dump({"config": name, "dir": sd, "root": root, "root_ruling": "user 2026-09-05: DISK_1 (NTFS via ntfs-3g), no fallback",
               "n_shards": len(prog), "n_frames": sum(prog.values()),
               "src_cats": src_cats, "type_cats": type_cats, "n_blocks": int(len(blk_cats)),
               "complete": (not PARTIAL) and len(prog) == len(vidx), "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(od, "score_meta.json"), "w"), indent=1)
    np.save(os.path.join(od, "block_ids.npy"), blk_cats)
    log(f"score DONE: {len(prog)} shards, {sum(prog.values()):,} frames -> {sd}")
    return 0


def gini(x):
    x = np.sort(np.asarray(x, np.float64)); n = len(x)
    if n == 0 or x.sum() <= 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def cmd_panel(a):
    """Per-atom panel + badges from the score accumulators -> atoms.parquet."""
    import pandas as pd
    _refuse()
    name = cfg_name(8, "vitl", *PRIMARY, 0)
    od = os.path.join(OUT, name)
    meta = json.load(open(os.path.join(od, "score_meta.json")))
    z = np.load(os.path.join(meta["dir"], "panel_acc.npz"))
    acc = {k: z[k] for k in z.files}
    n = int(acc["n_rows"]); nf = int(acc["n_frames"]); M = acc["count"].shape[0]
    freq = acc["count"] / max(n, 1)
    mean_act = acc["sum"] / np.maximum(acc["count"], 1)
    mean_all = acc["sum"] / max(n, 1)
    tot = acc["sq"] - n * mean_all ** 2
    cell_mean = acc["cell_sum"] / np.maximum(acc["cell_cnt"], 1)[:, None]
    pos_r2 = (acc["cell_cnt"][:, None] * (cell_mean - mean_all) ** 2).sum(0) / np.maximum(tot, 1e-12)

    def share_panel(sum_key, cnt_key, cats):
        S = acc[sum_key]; base = acc[cnt_key] / max(acc[cnt_key].sum(), 1)
        share = S / np.maximum(S.sum(0), 1e-12)                    # share of the atom's mass per category
        top = share.argmax(0)
        return top, share.max(0), base[top], [cats[t] for t in top]
    src_top, src_share, src_base, src_name = share_panel("src_sum", "src_cnt", meta["src_cats"])
    typ_top, typ_share, typ_base, typ_name = share_panel("type_sum", "type_cnt", meta["type_cats"])
    ugc_share = acc["ugc_sum"][1] / np.maximum(acc["ugc_sum"].sum(0), 1e-12); ugc_base = acc["ugc_cnt"][1] / max(acc["ugc_cnt"].sum(), 1)
    m_top, m_share, m_base, _ = share_panel("month_sum", "month_cnt", list(range(13)))
    # nuisance_suspect: near-exclusive to one capture category whose base share is < 0.5
    nuis = np.zeros(M, bool); nuis_var = np.array([""] * M, dtype=object)
    for lab, sh, ba in (("source", src_share, src_base), ("image_type", typ_share, typ_base),
                        ("ugc", np.maximum(ugc_share, 1 - ugc_share), np.maximum(ugc_base, 1 - ugc_base)),
                        ("month", m_share, m_base)):
        hit = (sh >= 0.9) & (ba < 0.5) & (acc["count"] > 0)
        nuis_var[hit & ~nuis] = lab; nuis |= hit
    blk = acc["blk_sum"]
    geo_gini = np.array([gini(blk[:, j]) for j in range(M)]) if a.geo else np.full(M, np.nan)
    df = pd.DataFrame({
        "atom": np.arange(M), "freq": freq, "n_fire": acc["count"].astype(np.int64), "mean_act": mean_act,
        "max_act": acc["max"], "dead": acc["count"] / max(n, 1) < 1e-6, "position_r2": pos_r2,
        "layout": pos_r2 >= LAYOUT_R2, "top_source": src_name, "top_source_share": src_share, "top_source_base": src_base,
        "top_type": typ_name, "top_type_share": typ_share, "ugc_share": ugc_share, "ugc_base": ugc_base,
        "top_month": m_top, "top_month_share": m_share, "nuisance_suspect": nuis, "nuisance_var": nuis_var,
        "geo_gini_5km": geo_gini, "frames_present": acc["frame_present"].astype(np.int64),
        "frames_present_frac": acc["frame_present"] / max(nf, 1),
        "mean_cells_when_present": acc["frame_fire_cells"] / np.maximum(acc["frame_present"], 1)})
    df.to_parquet(os.path.join(od, "atoms.parquet"), index=False)
    summ = {"n_atoms": M, "n_rows": n, "n_frames": nf, "n_dead": int(df.dead.sum()), "n_layout": int(df.layout.sum()),
            "n_nuisance_suspect": int(df.nuisance_suspect.sum()), "n_live": int((~df.dead).sum()),
            "complete": meta["complete"], "partial": PARTIAL, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(summ, open(os.path.join(od, "panel_summary.json"), "w"), indent=1)
    log(f"panel: {summ}")
    return 0


def cmd_link(a):
    """Seed stability, region<->CLS atom links (image co-firing), 4x4 three-backbone tiers,
    axes<->atoms; merged into atoms.parquet; REGION_SAE_DONE.marker when complete."""
    import pandas as pd
    from scipy import sparse
    _refuse()
    fr, meta = frames()
    F = len(fr)
    blocks_f = fr.block5km.values
    prim = [cfg_name(8, "vitl", *PRIMARY, sd) for sd in SEEDS]
    od = os.path.join(OUT, prim[0])
    df = pd.read_parquet(os.path.join(od, "atoms.parquet")) if os.path.exists(os.path.join(od, "atoms.parquet")) else None
    rep = {"partial": PARTIAL, "module_sha1": module_sha()}
    codes = {nm: sparse.load_npz(os.path.join(OUT, nm, "fit_codes.npz")).tocsr() for nm in prim
             if os.path.exists(os.path.join(OUT, nm, "fit_codes.npz"))}
    fm = {nm: frame_max(c, F, 64) for nm, c in codes.items()}
    M = codes[prim[0]].shape[1]
    # (i) seed stability: mutual-best + significant across all seed pairs
    stable = np.ones(M, bool) if len(fm) == 3 else np.zeros(M, bool)
    for i in range(len(prim)):
        for j in range(i + 1, len(prim)):
            if prim[i] in fm and prim[j] in fm:
                m = match(fm[prim[i]], fm[prim[j]], blocks_f, a.n_perm)
                ok = np.zeros(M, bool)
                for (x, y) in t1_pairs(m):
                    ok[x] = True
                stable &= ok
                rep[f"seed_{i}_{j}_t1"] = int(ok.sum())
    rep["n_stable"] = int(stable.sum())
    # (ii) region <-> CLS atoms by image co-firing (fit frames; CLS codes by global index)
    cls_link = np.full(M, -1); cls_tier = np.array(["none"] * M, dtype=object); cls_corr = np.zeros(M, np.float32)
    if os.path.exists(CLS_CODES) and prim[0] in fm:
        man = pd.read_parquet(MANIFEST, columns=["global_index", "embedding_file", "row_index_in_file"])
        man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True)
        gi = man.set_index(["stem", "row_index_in_file"]).global_index.loc[list(zip(fr.stem, fr.row))].values
        C = sparse.load_npz(CLS_CODES).tocsr()[gi]
        m = match(fm[prim[0]], C, blocks_f, a.n_perm)
        for (x, y) in t1_pairs(m):
            cls_link[x] = y; cls_tier[x] = "T1"; cls_corr[x] = m["corr"][x, y]
        for (x, y) in m["matched"]:
            if cls_tier[x] == "none":
                cls_link[x] = y; cls_tier[x] = "T2"; cls_corr[x] = m["corr"][x, y]
        rep["cls_link"] = {"n_t1": int((cls_tier == "T1").sum()), "n_t2": int((cls_tier == "T2").sum()),
                           "coverage": m["coverage"]}
    # (iii) 4x4 three-backbone tiers: ViT-L 8x8 codes max-pooled vs the Layer-A 4x4 SAEs
    tiers = {}
    if prim[0] in codes:
        P4 = maxpool_8_to_4(codes[prim[0]], F)
        blocks_r4 = np.repeat(blocks_f, 16)
        for v in ("7b", "aim", "vjepa2"):
            nm = cfg_name(4, v, *GRID4[0], 0)
            fp = os.path.join(OUT, nm, "fit_codes.npz")
            if not os.path.exists(fp):
                continue
            B = sparse.load_npz(fp).tocsr()
            m = match(P4, B, blocks_r4, a.n_perm)
            t = np.array(["none"] * M, dtype=object)
            for (x, y) in m["matched"]:
                t[x] = "T2"
            for (x, y) in t1_pairs(m):
                t[x] = "T1"
            tiers[v] = t
            rep[f"tier_{v}"] = {"T1": int((t == "T1").sum()), "T2": int((t == "T2").sum())}
    # (iv) axes <-> atoms: decoder direction cosine profile over the reg-1 8x8 axes
    ax_p = os.path.join(AXES_OUT, "lattice8/raw/projector_vitl8.npz")
    top_axis = np.full(M, -1); top_axis_cos = np.zeros(M, np.float32)
    if os.path.exists(ax_p):
        z = np.load(ax_p); V = z["V"][:, :max(int(z["K"]), 1)]
        W = np.load(os.path.join(od, "atoms.npy")).astype(np.float32)
        Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        Cax = Wn @ (V / np.linalg.norm(V, axis=0, keepdims=True))
        top_axis = np.abs(Cax).argmax(1); top_axis_cos = np.abs(Cax).max(1)
    if df is None:
        df = pd.DataFrame({"atom": np.arange(M)})
    df["seed_stable"] = stable
    df["cls_atom"] = cls_link; df["cls_tier"] = cls_tier; df["cls_corr"] = cls_corr
    for v, t in tiers.items():
        df[f"tier4_{v}"] = t
    if tiers:
        df["cross_family_4x4"] = np.array([(tiers.get("7b", np.array(["none"] * M))[i] != "none") and
                                            (tiers.get("vjepa2", np.array(["none"] * M))[i] != "none") for i in range(M)])
    df["top_axis"] = top_axis; df["top_axis_cos"] = top_axis_cos
    df.to_parquet(os.path.join(od, "atoms.parquet"), index=False)
    json.dump(rep, open(os.path.join(od, "link_report.json"), "w"), indent=1, default=float)
    log(f"link: {json.dumps({k: v for k, v in rep.items() if not isinstance(v, dict)})}")
    sm = os.path.join(od, "score_meta.json")
    if not PARTIAL and os.path.exists(sm) and json.load(open(sm)).get("complete"):
        json.dump({"module_sha1": module_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": prim[0]},
                  open(os.path.join(OUT, "REGION_SAE_DONE.marker"), "w"), indent=1)
        log("REGION_SAE_DONE.marker written")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("battery"); p.add_argument("--device", default="cpu")
    p = sub.add_parser("fit")
    p.add_argument("--device", default="cuda"); p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=8192); p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-3, help="post-warm-up learning rate (cooldown phases pass a lower one)")
    p.add_argument("--only", nargs="*", default=None); p.add_argument("--primary-only", action="store_true")
    p = sub.add_parser("score")
    p.add_argument("--device", default="cuda"); p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--max-stems", type=int, default=0)
    p.add_argument("--root", default=None, help="explicit root for the codes (user 2026-09-05: DISK_1)")
    p = sub.add_parser("panel"); p.add_argument("--geo", action="store_true", default=True)
    p = sub.add_parser("link"); p.add_argument("--n-perm", type=int, default=50)
    a = ap.parse_args()
    return {"battery": lambda a: run_battery(a.device), "fit": cmd_fit, "score": cmd_score,
            "panel": cmd_panel, "link": cmd_link}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
