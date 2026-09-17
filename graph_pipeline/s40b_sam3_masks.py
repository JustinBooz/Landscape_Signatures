#!/usr/bin/env python
"""s40b_sam3_masks — SAM 3 (point/box mode, no text, no exemplar) on the native-decomposition seeds
(`v2/native_decomposition_seeds_prereg.md` §3.9–3.10, §4 stages 4–5, 9, 11).

Seed GROUPS: components of different atoms on the same frame with token-set Jaccard ≥ GROUP_J are merged into one
proto-object and prompted once (box = union bbox, point = mass-weighted centroid); per-atom seeds stay the record and
every mask carries its member atoms. Prompt: Sam3TrackerModel, input_boxes + one positive point, multimask; SAM's
highest predicted-IoU mask kept. Acceptance (a selection rule, counted and reported per atom, never a filter on atoms):
IoU(mask, component token footprint) ≥ 0.2, area ≥ 0.5 × footprint and ≤ 0.75 × frame.

Commands
  battery   rendered shapes on textured ground → masks IoU ≥ 0.9 on ≥ 95 % (GATE); a mis-scaled prompt must fail (GATE)
  pilot     2,000 seeded fit frames (source-stratified), all groups → pilot_report.json (rates, acceptance, sensitivities)
  select    stage-A selection: per core atom ≤ 500 components across ≥ 100 capture sequences, ≤ 2 per sequence, the
            top 100 by mass are the caption draw; + 5,000 control seeds (random frame × random token, 3×3-token box)
  run       masks for the stage-A selection → masks_stageA/ (RLE) + masks.parquet
Refuses without its battery marker and, for pilot/select/run, without NATIVE_SEEDS_FIT_CERTIFIED.marker.
"""
from __future__ import annotations
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s40_native_seeds as S40   # noqa: E402

OUT = S40.OUT
MASK_ROOT = "/media/jubooz/DISK_1/v2_native_seeds"
BATTERY_DIR = S40.BATTERY_DIR
MARKER = os.path.join(BATTERY_DIR, "SAM3_INTERFACE_CERTIFIED.marker")
SAM_ID = "facebook/sam3"
GROUP_J, IOU_MIN, AREA_MIN, AREA_MAX = 0.5, 0.2, 0.5, 0.75
N_PER_ATOM, N_CAPTION, N_CONTROL, MIN_SEQ, PER_SEQ = 500, 100, 5000, 100, 2
G, TOKEN_PX = S40.G, S40.TOKEN_PX


def log(m):
    print(f"[s40b {time.strftime('%H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12]


# ----------------------------------------------------------------------------------------------------------------
def rle_encode(mask):
    m = np.asarray(mask, bool).ravel(); d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1)
    return {"shape": list(mask.shape), "runs": np.stack([starts, ends - starts], 1).astype(np.int32).ravel().tolist()}


def rle_decode(r):
    m = np.zeros(int(np.prod(r["shape"])), bool); a = np.asarray(r["runs"], np.int64).reshape(-1, 2)
    for s, n in a:
        m[s:s + n] = True
    return m.reshape(r["shape"])


def footprint(tokens):
    m = np.zeros((G, G), bool); m.ravel()[np.asarray(tokens, np.int64)] = True
    return np.kron(m, np.ones((16, 16), bool))[:518, :518] if False else _upsample(m)


def _upsample(m):
    """token footprint → 518×518 pixel mask through the crop's geometry (16 px per token of the 528 resize)."""
    yy = np.minimum((np.arange(518) / TOKEN_PX).astype(int), G - 1); xx = yy
    return m[yy][:, xx]


def group_seeds(recs):
    """merge components of different atoms with token-set Jaccard ≥ GROUP_J (union-find); returns list of groups."""
    n = len(recs); parent = list(range(n)); sets = [set(r["tokens"].tolist()) for r in recs]
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if recs[i]["atom"] == recs[j]["atom"]:
                continue
            inter = len(sets[i] & sets[j])
            if inter and inter / len(sets[i] | sets[j]) >= GROUP_J:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        toks = set().union(*(sets[i] for i in members)); rr, cc = S40.TOK_R[list(toks)], S40.TOK_C[list(toks)]
        w = np.array([recs[i]["mass"] for i in members]); px = float((np.array([recs[i]["px"] for i in members]) * w).sum() / w.sum()); py = float((np.array([recs[i]["py"] for i in members]) * w).sum() / w.sum())
        out.append({"members": members, "atoms": [recs[i]["atom"] for i in members], "tokens": np.array(sorted(toks)), "box": [cc.min() * TOKEN_PX, rr.min() * TOKEN_PX, (cc.max() + 1) * TOKEN_PX, (rr.max() + 1) * TOKEN_PX], "point": [px, py]})
    return out


# ----------------------------------------------------------------------------------------------------------------
class Sam3:
    def __init__(self, device=None):
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = Sam3TrackerProcessor.from_pretrained(SAM_ID)
        self.model = Sam3TrackerModel.from_pretrained(SAM_ID, torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32).to(self.device).eval()

    def masks(self, image, boxes, points):
        """image PIL RGB 518×518; boxes [[x0,y0,x1,y1],...]; points [[x,y],...] (one positive point per box).
        Returns list of (mask bool (H,W), predicted iou) — SAM's best of the multimask per prompt."""
        torch = self.torch; out = []
        for box, pt in zip(boxes, points):
            inputs = self.proc(images=image, input_boxes=[[box]], input_points=[[[pt]]], input_labels=[[[1]]], return_tensors="pt").to(self.device)
            if self.device == "cuda":
                inputs = {k: (v.to(torch.bfloat16) if getattr(v, "dtype", None) == torch.float32 else v) for k, v in inputs.items()}
            with torch.no_grad():
                o = self.model(**inputs, multimask_output=True)
            masks = self.proc.post_process_masks(o.pred_masks.float().cpu(), inputs["original_sizes"].cpu())[0]   # (n_prompts, 3, H, W)
            iou = o.iou_scores.float().cpu()[0, 0]                                                               # (3,)
            k = int(iou.argmax()); out.append((masks[0, k].numpy().astype(bool), float(iou[k])))
        return out


def accept(mask, tokens):
    fp = footprint(tokens); inter = (mask & fp).sum(); union = (mask | fp).sum()
    iou = inter / max(union, 1); area = mask.sum(); fa = fp.sum()
    return bool(iou >= IOU_MIN and area >= AREA_MIN * fa and area <= AREA_MAX * 518 * 518), float(iou), int(area)


# ----------------------------------------------------------------------------------------------------------------
def run_battery(a):
    """arm 8: flat shapes on textured ground; seeds derived from the shapes through the rule; SAM masks must match."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(S40.SEED); os.makedirs(BATTERY_DIR, exist_ok=True)
    sam = Sam3(a.device); ious, neg = [], []
    for i in range(a.n):
        img = Image.fromarray((rng.random((518, 518, 3)) * 60 + 90).astype(np.uint8)); d = ImageDraw.Draw(img)
        kind = "rect" if i % 2 == 0 else "ellipse"; x0, y0 = int(rng.integers(40, 300)), int(rng.integers(40, 300)); w, h = int(rng.integers(60, 200)), int(rng.integers(60, 200))
        col = tuple(int(v) for v in rng.integers(0, 255, 3)); (d.rectangle if kind == "rect" else d.ellipse)([x0, y0, x0 + w, y0 + h], fill=col)
        truth = np.array(img)[:, :, 0] != 0; truth = np.zeros((518, 518), bool); tm = Image.new("L", (518, 518), 0); (ImageDraw.Draw(tm).rectangle if kind == "rect" else ImageDraw.Draw(tm).ellipse)([x0, y0, x0 + w, y0 + h], fill=255); truth = np.array(tm) > 0
        tok = np.zeros((G, G), bool)
        for t in range(G * G):
            r, c = divmod(t, G); ys, xs = int(r * TOKEN_PX), int(c * TOKEN_PX)
            tok[r, c] = truth[ys:int((r + 1) * TOKEN_PX), xs:int((c + 1) * TOKEN_PX)].mean() > 0.5
        tokens = np.flatnonzero(tok.ravel()); rr, cc = S40.TOK_R[tokens], S40.TOK_C[tokens]
        box = [cc.min() * TOKEN_PX, rr.min() * TOKEN_PX, (cc.max() + 1) * TOKEN_PX, (rr.max() + 1) * TOKEN_PX]; pt = [(cc.mean() + 0.5) * TOKEN_PX, (rr.mean() + 0.5) * TOKEN_PX]
        (m, piou), = sam.masks(img, [box], [pt]); ious.append((m & truth).sum() / max((m | truth).sum(), 1))
        bad_box = [v * 0.5 for v in box]; (m2, _), = sam.masks(img, [bad_box], [[pt[0] * 0.5, pt[1] * 0.5]]); neg.append((m2 & truth).sum() / max((m2 | truth).sum(), 1))
    res = {"iou_median": float(np.median(ious)), "frac_iou_ge_0.9": float(np.mean(np.asarray(ious) >= 0.9)), "misscaled_iou_median": float(np.median(neg)), "n": a.n, "device": sam.device}
    gates = {"masks": res["frac_iou_ge_0.9"] >= 0.95, "negative_control_fails": res["misscaled_iou_median"] < 0.5}
    ok = all(gates.values())
    json.dump({"pass": ok, "gates": gates, "results": res, "code_sha": code_sha(), "when": time.strftime("%F %H:%M")}, open(os.path.join(BATTERY_DIR, "sam3_battery.json"), "w"), indent=2)
    if ok:
        open(MARKER, "w").write(json.dumps({"code_sha": code_sha(), "when": time.strftime("%F %H:%M")}))
    log(f"SAM 3 interface battery {'PASS' if ok else 'FAIL'}: {res}")
    return 0 if ok else 3


def battery_ok():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("code_sha") == code_sha()


def _refuse():
    if not battery_ok():
        raise SystemExit("[s40b] REFUSE: SAM 3 interface battery marker missing/stale")
    if not os.path.exists(S40.FIT_MARKER):
        raise SystemExit("[s40b] REFUSE: NATIVE_SEEDS_FIT_CERTIFIED.marker missing")


def _load_fit_seeds():
    parts = []
    for p in sorted(glob.glob(os.path.join(S40.FIT_ROOT, "*.seeds.npz"))):
        z = np.load(p); s = pd.DataFrame(z["seeds"]); s["stem"] = os.path.basename(p).split(".seeds")[0]; parts.append(s)
    return pd.concat(parts, ignore_index=True)


def _contrib_index():
    """(fit_idx, atom) -> (tokens, values) from the per-shard contribution files."""
    idx = {}
    for p in sorted(glob.glob(os.path.join(S40.FIT_ROOT, "*.contrib.npy"))):
        for fi, at, toks, vals in np.load(p, allow_pickle=True):
            idx.setdefault((int(fi), int(at)), []).append((toks, vals))
    return idx


def _frame_image(fit_idx, frames, sidecars):
    """decode the fit frame's JPEG from its ViT-L sidecar through the stream's decoder (identity with the pass)."""
    from PIL import Image
    r = frames.iloc[fit_idx]; sc = sidecars.get(r.stem)
    if sc is None:
        import torch
        p = S40._sidecar_path(r.stem); sc = torch.load(p, map_location="cpu", weights_only=False); sidecars[r.stem] = sc
    pos = sc["uids"].index(r.uid); _, arr = S40.X._decode((0, sc["jpeg"][pos]))
    return Image.fromarray(np.ascontiguousarray(arr.transpose(1, 2, 0)))


def _seq_keys(frames):
    import s37b_channel_b_validation as S37B
    seq, hbit, _, _ = S37B.sequence_halves(frames.rename(columns={"uid": "uid"}).assign(source=pd.read_parquet(os.path.join(S40.GATHER, "frames.parquet"), columns=["source"]).source.to_numpy()))
    return seq, hbit


def cmd_select(a):
    _refuse(); seeds = _load_fit_seeds(); frames = pd.read_parquet(os.path.join(S40.GATHER, "frames.parquet"), columns=["uid", "stem", "row", "source"])
    atoms = pd.read_parquet(os.path.join(S40.CFG_DIR, "atoms.parquet")).set_index("atom")
    core = set(atoms.index[atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)].tolist())
    seq, hbit = _seq_keys(frames); seeds["seq"] = seq[seeds.fit_idx.to_numpy()]; seeds["half"] = hbit[seeds.fit_idx.to_numpy()]
    rng = np.random.default_rng(S40.SEED); sel = []
    for at, g in seeds[seeds.atom.isin(core)].groupby("atom"):
        g = g.sort_values("mass", ascending=False); cnt = {}; take = []
        for r in g.itertuples():
            if cnt.get(r.seq, 0) >= PER_SEQ:
                continue
            cnt[r.seq] = cnt.get(r.seq, 0) + 1; take.append(r.Index)
            if len(take) >= N_PER_ATOM:
                break
        s = seeds.loc[take].copy(); s["caption_draw"] = np.arange(len(s)) < N_CAPTION; s["underpowered"] = len(cnt) < MIN_SEQ; sel.append(s)
    sel = pd.concat(sel, ignore_index=True); sel["is_control"] = False
    ctrl_f = rng.choice(len(frames), N_CONTROL, replace=True); ctrl_t = rng.integers(0, G * G, N_CONTROL)
    ctrl = pd.DataFrame({"fit_idx": ctrl_f, "atom": -1, "r0": np.maximum(S40.TOK_R[ctrl_t] - 1, 0), "c0": np.maximum(S40.TOK_C[ctrl_t] - 1, 0), "r1": np.minimum(S40.TOK_R[ctrl_t] + 1, G - 1), "c1": np.minimum(S40.TOK_C[ctrl_t] + 1, G - 1),
                         "px": (S40.TOK_C[ctrl_t] + 0.5) * TOKEN_PX, "py": (S40.TOK_R[ctrl_t] + 0.5) * TOKEN_PX, "n_tokens": 9, "mass": 0.0, "peak": 0.0, "stem": frames.stem.to_numpy()[ctrl_f], "seq": seq[ctrl_f], "half": hbit[ctrl_f], "caption_draw": True, "underpowered": False, "is_control": True})
    sel = pd.concat([sel, ctrl], ignore_index=True); sel["seed_id"] = np.arange(len(sel))
    os.makedirs(OUT, exist_ok=True); sel.to_parquet(os.path.join(OUT, "stageA_selection.parquet"), index=False)
    log(f"stage A: {len(core):,} core atoms, {int((~sel.is_control).sum()):,} component seeds ({int(sel.caption_draw.sum()):,} in the caption draw), {N_CONTROL} controls; underpowered atoms {int(sel[~sel.is_control].groupby('atom').underpowered.first().sum())}")
    return 0


def _run_masks(sel, out_dir, device, tag):
    frames = pd.read_parquet(os.path.join(S40.GATHER, "frames.parquet"), columns=["uid", "stem", "row", "source"]); sidecars = {}
    sam = Sam3(device); cidx = _contrib_index() if not sel.is_control.all() else {}
    os.makedirs(out_dir, exist_ok=True); rows = []; t0 = time.time(); nf = 0
    done = set(); pp = os.path.join(out_dir, "masks.parquet")
    if os.path.exists(pp):
        done = set(pd.read_parquet(pp, columns=["seed_id"]).seed_id.tolist()); rows = pd.read_parquet(pp).to_dict("records")
    for fi, g in sel[~sel.seed_id.isin(done)].groupby("fit_idx"):
        img = _frame_image(int(fi), frames, sidecars)
        recs = []
        for r in g.itertuples():
            if r.is_control:
                toks = np.array([t for t in range(G * G) if r.r0 <= S40.TOK_R[t] <= r.r1 and r.c0 <= S40.TOK_C[t] <= r.c1]); mass = 1.0
            else:
                parts = cidx.get((int(fi), int(r.atom)), []); toks = next((t for t, v in parts if int(S40.TOK_R[t].min()) == r.r0 and int(S40.TOK_C[t].min()) == r.c0 and len(t) == r.n_tokens), parts[0][0] if parts else np.array([], np.int64)); mass = float(r.mass)
            recs.append({"seed_id": int(r.seed_id), "atom": int(r.atom), "tokens": np.asarray(toks, np.int64), "mass": mass, "px": float(r.px), "py": float(r.py)})
        groups = group_seeds(recs) if len(recs) > 1 else [{"members": [0], "atoms": [recs[0]["atom"]], "tokens": recs[0]["tokens"], "box": [recs[0]["tokens"] and S40.TOK_C[recs[0]["tokens"]].min() * TOKEN_PX, S40.TOK_R[recs[0]["tokens"]].min() * TOKEN_PX, (S40.TOK_C[recs[0]["tokens"]].max() + 1) * TOKEN_PX, (S40.TOK_R[recs[0]["tokens"]].max() + 1) * TOKEN_PX], "point": [recs[0]["px"], recs[0]["py"]]}]
        res = sam.masks(img, [gr["box"] for gr in groups], [gr["point"] for gr in groups])
        for gi, (gr, (mask, piou)) in enumerate(zip(groups, res)):
            ok, iou, area = accept(mask, gr["tokens"]); rle = rle_encode(mask)
            mp = os.path.join(out_dir, f"f{int(fi)}_g{gi}.json"); json.dump(rle, open(mp, "w"))
            for mi in gr["members"]:
                rr = recs[mi]; rows.append({"seed_id": rr["seed_id"], "fit_idx": int(fi), "atom": rr["atom"], "group": gi, "n_group_atoms": len(set(gr["atoms"])), "accepted": ok, "iou_footprint": iou, "area_px": area, "sam_iou_pred": piou, "mask_file": os.path.basename(mp),
                             "bbox": [float(v) for v in gr["box"]], "member_atoms": sorted(set(gr["atoms"]))})
        nf += 1
        if nf % 200 == 0:
            pd.DataFrame(rows).to_parquet(pp, index=False); log(f"  {tag}: {nf:,} frames, {len(rows):,} masks, {(time.time() - t0) / 60:.1f} min ({nf / (time.time() - t0):.2f} frames/s)")
    df = pd.DataFrame(rows); df.to_parquet(pp, index=False)
    return df, nf, time.time() - t0


def cmd_pilot(a):
    _refuse(); seeds = _load_fit_seeds(); frames = pd.read_parquet(os.path.join(S40.GATHER, "frames.parquet"), columns=["source"])
    rng = np.random.default_rng(S40.SEED); pick = []
    for src, g in pd.Series(np.arange(len(frames))).groupby(frames.source.to_numpy()):
        pick += list(rng.choice(g.to_numpy(), min(len(g), max(50, int(a.n * len(g) / len(frames)))), replace=False))
    pick = sorted(pick)[: a.n]; sel = seeds[seeds.fit_idx.isin(pick)].copy(); sel["is_control"] = False; sel["seed_id"] = np.arange(len(sel))
    df, nf, secs = _run_masks(sel, os.path.join(MASK_ROOT, "pilot"), a.device, "pilot")
    atoms = pd.read_parquet(os.path.join(S40.CFG_DIR, "atoms.parquet")).set_index("atom")
    df["nuisance"] = atoms.nuisance_suspect.reindex(df.atom).fillna(False).to_numpy(); df["layout"] = atoms.layout.reindex(df.atom).fillna(False).to_numpy() if "layout" in atoms.columns else False
    rep = {"frames": nf, "seeds": int(len(sel)), "groups": int(df.groupby(["fit_idx", "group"]).ngroups), "frames_per_s": nf / secs, "prompts_per_s": df.groupby(["fit_idx", "group"]).ngroups / secs,
           "accept_rate": float(df.accepted.mean()), "accept_rate_nuisance": float(df[df.nuisance].accepted.mean()) if df.nuisance.any() else None,
           "group_size_median": float(df.n_group_atoms.median()), "planned_stageA_hours": float(len(sel) / max(df.groupby(["fit_idx", "group"]).ngroups / secs, 1e-6) / 3600 * (1.0 * N_PER_ATOM * 2071 / max(len(sel), 1))),
           "when": time.strftime("%F %H:%M"), "code_sha": code_sha()}
    json.dump(rep, open(os.path.join(OUT, "pilot_report.json"), "w"), indent=2); log(f"pilot: {rep}")
    return 0


def cmd_run(a):
    _refuse(); sel = pd.read_parquet(os.path.join(OUT, "stageA_selection.parquet"))
    df, nf, secs = _run_masks(sel, os.path.join(MASK_ROOT, "masks_stageA"), a.device, "stageA")
    log(f"stage A masks DONE: {nf:,} frames, {len(df):,} masks, accepted {df.accepted.mean():.1%}, {secs / 3600:.1f} h")
    return 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("battery", "pilot", "select", "run"):
        p = sub.add_parser(c); p.add_argument("--device", default=None); p.add_argument("--n", type=int, default=2000 if c == "pilot" else 20)
    a = ap.parse_args()
    return {"battery": run_battery, "pilot": cmd_pilot, "select": cmd_select, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
