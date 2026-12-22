#!/usr/bin/env python
"""Single-read data path, CPU side, part 2: per-photo cost of building the attention graph for 4 layers (CPU only).

A TIMING bench, not an instrument: the layer set, the affinity, the split depth and the solvers below are placeholders
for timing; nothing here is registered or chosen. Parts are defined PER LAYER from that layer's own tokens (not
last-layer parts reused), and every split records its normalized-cut cost (no fixed number of parts is imposed beyond
the depth cap that bounds the timing).

Two phases, two processes (so the forward can use 8 threads while graph work is timed on ONE thread per worker, which
is how a CPU pool would run it):

  forward  (dinotxt env, 8 threads)  N photos from ONE shard (the first N wanted members of the tar, the stream's
           _decode + preprocessing as in quicklook.py:227-230), the plain frozen backbone (quicklook.load_backbone,
           quicklook.py:105-115), 4 hooked blocks (0-indexed 5/11/17/23 = layers 6/12/18/24). The hook recomputes
           softmax(q k^T) after RoPE from the block's own qkv exactly as quicklook.hook (quicklook.py:121-137) and checks
           it against the SDPA output (rel err), but keeps the FULL (16, 1094, 1094) matrix, not only the CLS row.
           Saves per photo: normed tokens of each hooked layer (fp32) and the attention (fp16) to a scratch dir on
           DISK_2 (deleted by `clean`), plus the forward time.
  graph    (dinotxt env, 1 thread, pinned)  per photo and layer, timed separately:
             affinity   W = max(cos, 0) of the layer's 1089 patch tokens: fp64 (quicklook.graph_maps:170-171) / fp32
             cuts       nested bipartitions at the mean of each group's Fiedler vector (quicklook.graph_maps:173-196),
                        depth 3 (<= 8 leaves, 7 solves) and depth 5 (<= 32 leaves, 31 solves), min group 8; solvers:
                        'eigh' = scipy.linalg.eigh subset [0, 1] fp64 (quicklook's), 'eigsh' = ARPACK Lanczos, k=2
                        largest of D^-1/2 W D^-1/2 (fp64, tol 1e-8, v0 fixed). Each split's normalized-cut cost is
                        recorded. Agreement of eigsh with eigh: share of patches with the same leaf label.
             pooling    registers excluded and rows renormalised (quicklook finding: registers take ~45 % of CLS
                        attention at the last layer); part-to-part attention = mean over the source part's patches of
                        the attention mass on the target part, per head (16, K, K) and head-mean, for the leaves;
                        CLS -> part mass per head; node vectors = mean of the layer's tokens over each hierarchy node.
           Extra (node attributes from depth, same process): the reliability test's own per-photo operators on its
           SAVED MoGe-3 outputs at the adopted setting (depth_reliability_t1369_r0/ours/*.npz): pool33 + pool33_normal
           (depth_reliability.py:256-282, Python loops) and parts_attrs (:547-638) with the saved 8-part groups, plus a
           vectorised pool33 (same cell edges, same medians) to show what a rewrite would cost.
  clean    removes the scratch dir.

Outputs: io_bench/graph_bench_forward.json, io_bench/graph_bench_graph.json (+ .log from the driver).
"""
import argparse
import glob
import json
import os
import resource
import shutil
import sys
import time

import numpy as np

R = "/home/jubooz/landscape_signatures"
HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.dirname(HERE)
sys.path.insert(0, LANE)
sys.path.insert(0, os.path.join(R, "scripts", "archive_ingestion"))
SCRATCH = "/media/jubooz/DISK_2/tmp/io_bench_attention"          # ext4, deleted by `clean`
LAYERS4 = [5, 11, 17, 23]                                            # 0-indexed blocks = layers 6 / 12 / 18 / 24
NREG, G, NP = 4, 33, 33 * 33
DR_OURS = os.path.join(R, "graph_pipeline", "outputs_v2_vitl", "attention_lane", "depth_reliability_t1369_r0", "ours")


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def q(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}


# ================================================================================================ forward (8 threads)
CAP = {}


def hook_full(attn, li, torch):
    """quicklook.hook (quicklook.py:121-137) keeping the whole attention matrix instead of the CLS row."""
    orig = attn.compute_attention

    def ca(qkv, attn_bias=None, rope=None):
        B, N, _ = qkv.shape
        C, H = attn.qkv.in_features, attn.num_heads
        t = qkv.reshape(B, N, 3, H, C // H)
        qq, k, v = [z.transpose(1, 2) for z in torch.unbind(t, 2)]
        if rope is not None:
            qq, k = attn.apply_rope(qq, k, rope)
        A = torch.softmax((qq.float() @ k.float().transpose(-1, -2)) * attn.scale, dim=-1)
        out = orig(qkv, attn_bias=attn_bias, rope=rope)
        o2 = (A @ v.float()).transpose(1, 2).reshape(B, N, C)
        err = (o2 - out.float()).abs().max().item() / (out.float().abs().max().item() + 1e-9)
        CAP[li] = {"A": A[0].clone(), "rel_err": err}                    # (H, N, N)
        return out
    attn.compute_attention = ca


def cmd_forward(a):
    import tarfile
    import torch
    import torch.nn.functional as F
    import quicklook as QL
    import extract_vitl_patch_stream as X
    torch.set_num_threads(a.threads)
    os.makedirs(SCRATCH, exist_ok=True)
    keys, types = X.load_cls_shard(a.stem)
    wanted = {X.member_name(k, t) for k, t in zip(keys, types)}
    tp = X.resolve_tar(a.stem)
    photos = []
    with tarfile.open(tp, "r|") as tf:
        for m in tf:
            if m.name in wanted and m.isfile():
                photos.append((m.name, tf.extractfile(m).read()))
                if len(photos) == a.n:
                    break
    t0 = time.perf_counter()
    model, wname = QL.load_backbone(torch)
    t_load = time.perf_counter() - t0
    for li in LAYERS4:
        hook_full(model.blocks[li].attn, li, torch)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rec = {"stem": a.stem, "tar_path": tp, "weights": wname, "threads": a.threads, "layers_0idx": LAYERS4,
           "model_load_s": round(t_load, 1), "loadavg_start": loadavg(), "photos": []}
    for n, (name, b) in enumerate(photos):
        _, chw = X._decode((0, b))
        x = torch.from_numpy(np.ascontiguousarray(chw))[None].float().div(255.0)
        x = F.interpolate((x - mean) / std, size=(528, 528), mode="bicubic", align_corners=False)
        CAP.clear()
        t0 = time.perf_counter()
        with torch.no_grad():
            outs = model._get_intermediate_layers_not_chunked(x, n=LAYERS4)
            normed = [model.norm(o)[0] for o in outs]
        dt = time.perf_counter() - t0
        arr = {}
        for li, tok in zip(LAYERS4, normed):
            arr[f"tok_L{li+1}"] = tok.numpy().astype(np.float32)                 # (1094, 1024)
            arr[f"attn_L{li+1}"] = CAP[li]["A"].numpy().astype(np.float16)        # (16, 1094, 1094)
        np.savez(os.path.join(SCRATCH, f"{n:02d}.npz"), **arr)
        rec["photos"].append({"n": n, "member": name, "forward_s": round(dt, 3),
                              "attn_rel_err": {f"L{li+1}": float(CAP[li]["rel_err"]) for li in LAYERS4}})
        print(json.dumps(rec["photos"][-1]), flush=True)
        assert max(CAP[li]["rel_err"] for li in LAYERS4) < 1e-4
    rec["forward_s"] = q([p["forward_s"] for p in rec["photos"][1:]] or [rec["photos"][0]["forward_s"]])
    rec["max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    rec["bytes_per_layer"] = {"attention_fp32_full": 16 * 1094 * 1094 * 4, "attention_fp16_full": 16 * 1094 * 1094 * 2,
                              "attention_fp16_headmean_patch_block": NP * NP * 2, "tokens_fp16": 1094 * 1024 * 2}
    rec["loadavg_end"] = loadavg()
    json.dump(rec, open(os.path.join(HERE, "graph_bench_forward.json"), "w"), indent=1)
    return 0


# ================================================================================================ graph (1 thread)
def affinity(pt, dtype):
    Fn = pt.astype(dtype)
    Fn = Fn / np.linalg.norm(Fn, axis=1, keepdims=True)
    return np.clip(Fn @ Fn.T, 0, None)


def fiedler_eigh(Ws):
    """quicklook.graph_maps.fiedler (quicklook.py:173-182), unchanged."""
    from scipy import linalg
    d = Ws.sum(1)
    Dh = 1.0 / np.sqrt(d)
    L = np.eye(len(d)) - Dh[:, None] * Ws * Dh[None, :]
    _, vecs = linalg.eigh(L, subset_by_index=[0, 1])
    u = vecs[:, 1] * Dh
    if u[np.argmax(np.abs(u))] < 0:
        u = -u
    return u


def fiedler_eigsh(Ws):
    """Same vector by Lanczos: the 2nd LARGEST eigenvector of S = D^-1/2 W D^-1/2 (= 2nd smallest of I - S)."""
    from scipy.sparse.linalg import eigsh
    d = Ws.sum(1)
    Dh = 1.0 / np.sqrt(d)
    S = Dh[:, None] * Ws * Dh[None, :]
    v0 = np.sqrt(d) / np.linalg.norm(np.sqrt(d)) + 1e-3 * np.cos(np.arange(len(d)))
    vals, vecs = eigsh(S, k=2, which="LA", tol=1e-8, v0=v0)
    u = vecs[:, np.argsort(vals)[0]] * Dh                              # of the two largest, the smaller = Fiedler
    if u[np.argmax(np.abs(u))] < 0:
        u = -u
    return u


def nested_cuts(W, depth, solver):
    """quicklook.graph_maps' recursion (quicklook.py:184-196) with the depth as a parameter and each split's
    normalized-cut cost recorded: ncut = cut(A,B)/assoc(A,V) + cut(A,B)/assoc(B,V) inside the group being split."""
    fied = fiedler_eigh if solver == "eigh" else fiedler_eigsh
    leaves = np.zeros(len(W), np.int32)
    splits = []
    stack = [(np.arange(len(W)), 0, 0)]
    n_solves = 0
    while stack:
        idx, dep, gid = stack.pop()
        if dep == depth or len(idx) < 8:
            leaves[idx] = gid
            continue
        Ws = W[np.ix_(idx, idx)]
        u = fied(Ws)
        n_solves += 1
        side = u > u.mean()
        a, b = np.nonzero(~side)[0], np.nonzero(side)[0]
        cut = Ws[np.ix_(a, b)].sum()
        deg = Ws.sum(1)
        ncut = float(cut / max(deg[a].sum(), 1e-12) + cut / max(deg[b].sum(), 1e-12))
        splits.append({"depth": dep, "gid": gid, "n": int(len(idx)), "ncut": round(ncut, 5)})
        stack.append((idx[~side], dep + 1, gid * 2))
        stack.append((idx[side], dep + 1, gid * 2 + 1))
    return leaves, splits, n_solves


def pool_parts(A, leaves, tok):
    """A (16, 1094, 1094) fp32 incl. CLS + registers; leaves (1089,) leaf ids. Registers excluded, rows renormalised."""
    Ap = A[:, 1 + NREG:, 1 + NREG:]
    Ap = Ap / Ap.sum(-1, keepdims=True)
    ids, inv = np.unique(leaves, return_inverse=True)
    K = len(ids)
    M = np.zeros((NP, K), np.float32)
    M[np.arange(NP), inv] = 1.0
    cnt = M.sum(0)
    P = np.einsum("pk,hpq,ql->hkl", M, Ap, M, optimize=True) / cnt[None, :, None]   # (16, K, K)
    Pm = P.mean(0)
    cls = A[:, 0, 1 + NREG:]
    cls = cls / cls.sum(-1, keepdims=True)
    cls_part = cls @ M                                                             # (16, K)
    nodevec = (M.T @ tok[1 + NREG:]) / cnt[:, None]                                # (K, 1024) leaf means
    return P, Pm, cls_part, nodevec


def pool33_vec(d, valid, invalid_value, EDGES):
    """Vectorised pool33: the same cell edges and the same rule (median of the valid pixels when >= 50 % of the cell
    is valid, else invalid_value). Pixels are sorted by cell once and padded into a (1089, max cell px) block."""
    ri = np.searchsorted(EDGES, np.arange(d.shape[0]), side="right") - 1
    cell = (ri[:, None] * G + ri[None, :]).ravel()
    dv = np.where(valid, d, np.nan).ravel()
    srt = np.argsort(cell, kind="stable")
    cs = cell[srt]
    starts = np.searchsorted(cs, np.arange(G * G))
    counts = np.diff(np.append(starts, cs.size))
    pos = np.arange(cs.size) - starts[cs]
    blk = np.full((G * G, int(counts.max())), np.nan)
    blk[cs, pos] = dv[srt]
    share = (np.isfinite(blk).sum(1) / counts).reshape(G, G)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(blk, axis=1).reshape(G, G)
    return np.where(share >= 0.5, med, invalid_value), share


def cmd_graph(a):
    import depth_reliability as DR
    import quicklook as QL
    os.sched_setaffinity(0, {a.core})
    files = sorted(glob.glob(os.path.join(SCRATCH, "*.npz")))
    assert files, "run `forward` first"
    rec = {"core": a.core, "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
           "layers_0idx": LAYERS4, "loadavg_start": loadavg(), "photos": []}
    T = {k: [] for k in ("aff64", "aff32", "cuts3_eigh", "cuts5_eigh", "cuts3_eigsh", "cuts5_eigsh", "pool3", "pool5",
                         "ql_graph_maps_last")}
    agree = {"d3": [], "d5": []}
    leaves_n = {"d3": [], "d5": []}
    ncuts = []
    for f in files:
        z = np.load(f)
        ph = {"file": os.path.basename(f), "layers": {}}
        for li in LAYERS4:
            tok = z[f"tok_L{li+1}"].astype(np.float32)
            A = z[f"attn_L{li+1}"].astype(np.float32)
            pt = tok[1 + NREG:]
            t0 = time.perf_counter(); W64 = affinity(pt, np.float64); T["aff64"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); W32 = affinity(pt, np.float32); T["aff32"].append(time.perf_counter() - t0)
            del W32
            res = {}
            for dep in (3, 5):
                for solver in ("eigh", "eigsh"):
                    t0 = time.perf_counter()
                    lv, sp, ns = nested_cuts(W64, dep, solver)
                    T[f"cuts{dep}_{solver}"].append(time.perf_counter() - t0)
                    res[(dep, solver)] = (lv, sp, ns)
                agree[f"d{dep}"].append(float((res[(dep, 'eigh')][0] == res[(dep, 'eigsh')][0]).mean()))
                leaves_n[f"d{dep}"].append(len(np.unique(res[(dep, "eigh")][0])))
                t0 = time.perf_counter()
                pool_parts(A, res[(dep, "eigh")][0], tok)
                T[f"pool{dep}"].append(time.perf_counter() - t0)
            ncuts += [s["ncut"] for s in res[(5, "eigh")][1]]
            ph["layers"][f"L{li+1}"] = {"leaves_d3": leaves_n["d3"][-1], "leaves_d5": leaves_n["d5"][-1],
                                        "solves_d5": res[(5, "eigh")][2],
                                        "eigsh_vs_eigh_same_leaf_d3": round(agree["d3"][-1], 4),
                                        "eigsh_vs_eigh_same_leaf_d5": round(agree["d5"][-1], 4),
                                        "ncut_first_split": res[(5, "eigh")][1][0]["ncut"]}
            if li == 23:                                      # quicklook's own function, last layer, as a reference
                t0 = time.perf_counter(); QL.graph_maps(pt.astype(np.float64)); T["ql_graph_maps_last"].append(time.perf_counter() - t0)
        rec["photos"].append(ph)
        print(json.dumps(ph), flush=True)
    n_ph = len(files)
    per_layer = {k: q(np.array(v) * 1e3) for k, v in T.items() if v}
    rec["ms_per_layer"] = per_layer
    rec["eigsh_vs_eigh_same_leaf_share"] = {k: q(v) for k, v in agree.items()}
    rec["leaves"] = {k: q(v) for k, v in leaves_n.items()}
    rec["ncut_all_splits_d5"] = q(ncuts)

    def per_photo(keys):
        return round(sum(float(np.mean(T[k])) for k in keys) * len(LAYERS4), 3)
    rec["cpu_s_per_photo_4_layers"] = {
        "quicklook_path_depth3 (aff fp64 + eigh + pooling)": per_photo(["aff64", "cuts3_eigh", "pool3"]),
        "quicklook_path_depth5": per_photo(["aff64", "cuts5_eigh", "pool5"]),
        "lanczos_depth3 (aff fp32 + eigsh + pooling)": per_photo(["aff32", "cuts3_eigsh", "pool3"]),
        "lanczos_depth5": per_photo(["aff32", "cuts5_eigsh", "pool5"]),
        "cuts_only_eigsh_depth5_given_affinity_from_gpu": per_photo(["cuts5_eigsh"]),
        "cuts_only_eigsh_depth3_given_affinity_from_gpu": per_photo(["cuts3_eigsh"]),
    }
    print(json.dumps(rec["cpu_s_per_photo_4_layers"], indent=1), flush=True)

    # ---- extra: node attributes from the saved MoGe-3 outputs (adopted setting), reliability code as is
    dfiles = sorted(glob.glob(os.path.join(DR_OURS, "*.npz")))[: a.n_depth]
    td = {"pool33_loop_depth": [], "pool33_normal_loop": [], "parts_attrs_8parts": [], "pool33_vectorised_depth": []}
    maxdiff = 0.0
    for f in dfiles:
        z = np.load(f)
        j = json.load(open(f.replace(".npz", ".json")))
        prim = j.get("primary_run", "est")
        depth = z[f"depth_{prim}"].astype(np.float64)
        mask = z["mask_primary"]
        nrm = z["normal_primary"].astype(np.float32)
        t0 = time.perf_counter(); pd, _ = DR.pool33(depth, mask, np.inf); td["pool33_loop_depth"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); DR.pool33_normal(nrm, mask); td["pool33_normal_loop"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); pv, _ = pool33_vec(depth, mask, np.inf, DR.EDGES); td["pool33_vectorised_depth"].append(time.perf_counter() - t0)
        both = np.isfinite(pd) & np.isfinite(pv)
        assert (np.isfinite(pd) == np.isfinite(pv)).all()
        maxdiff = max(maxdiff, float(np.abs(pd[both] - pv[both]).max()) if both.any() else 0.0)
        run = {"depth": depth, "mask": mask, "normal": nrm}
        geo = j["geometry"]
        known = geo.get("crop_hfov_deg") is not None
        f_px = geo["f_crop_px"] if known else 259.0
        t0 = time.perf_counter()
        DR.parts_attrs(z["graph_groups"], run, pd, f_px, geo["cx_crop"], geo["cy_crop"],
                       bool(geo.get("level_by_construction")), known)
        td["parts_attrs_8parts"].append(time.perf_counter() - t0)
    rec["depth_attrs_ms"] = {k: q(np.array(v) * 1e3) for k, v in td.items()}
    rec["depth_attrs_n_photos"] = len(dfiles)
    rec["pool33_vectorised_vs_loop_max_abs_diff_m"] = maxdiff
    rec["loadavg_end"] = loadavg()
    rec["n_photos"] = n_ph
    json.dump(rec, open(os.path.join(HERE, "graph_bench_graph.json"), "w"), indent=1)
    print(json.dumps(rec["depth_attrs_ms"], indent=1), flush=True)
    return 0


def cmd_clean(a):
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print("removed", SCRATCH)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("forward"); p.add_argument("stem"); p.add_argument("--n", type=int, default=4)
    p.add_argument("--threads", type=int, default=8); p.set_defaults(fn=cmd_forward)
    p = sub.add_parser("graph"); p.add_argument("--core", type=int, default=20)
    p.add_argument("--n-depth", type=int, default=12); p.set_defaults(fn=cmd_graph)
    p = sub.add_parser("clean"); p.set_defaults(fn=cmd_clean)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
